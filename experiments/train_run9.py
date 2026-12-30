"""PPO + MCTS training loop for the Group114514 Hex agent.

    python train_ppo.py --workers 16 --sims 160 --budget-minutes 90

Loop per iteration
------------------
1. broadcast the current weights to every self-play worker
2. every worker plays a couple of games (self-play + versus the opponent
   pool) using MCTS guided by the network, and ships the trajectories back
3. PPO (clipped surrogate + value + entropy + MCTS distillation) updates
4. every ``--eval-every`` iterations each opponent in the pool is played
   with greedy MCTS; win rates are logged and the best model is checkpointed
5. stops when every pool opponent is beaten by ``--target`` (default 0.9)
   or when the time budget runs out
"""

import sys
import os
# Allow this workspace copy to import the project's hex_* / mcts / net / ppo /
# opponents modules (we run from workspace, not from inside Group114514).
_PROJ = r"./Group114514"
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import argparse
import json
import multiprocessing as mp
import os
import queue
import time
from typing import List

import numpy as np
import torch

from hex_rules import RED, BLUE
from mcts import MCTS
from net import HexNet
from opponents import build_pool
from ppo import PPOTrainer, Trajectory
from selfplay import evaluate_match, play_game

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------- #
# worker side
# ---------------------------------------------------------------------- #
_W = {}


def init_worker(cfg: dict):
    torch.set_num_threads(1)
    net = HexNet(cfg["size"], cfg["channels"], cfg["blocks"])
    net.eval()
    _W["net"] = net
    _W["mcts"] = MCTS(net, device="cpu", c_puct=cfg["c_puct"])
    _W["cfg"] = cfg
    _W["rng"] = np.random.default_rng(cfg["seed"] * 7919 + os.getpid())
    _W["pool"] = None
    _W["alphabeta"] = None


def _get_pool(cfg):
    if _W["pool"] is None:
        _W["pool"] = build_pool(cfg["size"], include_alphabeta=False)
    return _W["pool"]


def _get_alphabeta(cfg):
    if _W["alphabeta"] is None:
        from opponents import AlphaBetaOpponent
        try:
            _W["alphabeta"] = AlphaBetaOpponent(cfg["size"])
        except Exception as e:  # pragma: no cover
            print(f"[warn] alphabeta unavailable: {e}")
            _W["alphabeta"] = False
    return _W["alphabeta"] if _W["alphabeta"] is not False else None


def run_task(task: dict) -> dict:
    cfg = _W["cfg"]
    rng = _W["rng"]
    mcts = _W["mcts"]
    kind = task["type"]
    wid = os.getpid()
    t0 = time.time()

    if kind == "weights":
        _W["net"].load_state_dict(task["sd"])
        _W["net"].eval()
        return {"type": "ok", "wid": wid}

    if kind == "play":
        out = []
        for _ in range(task["games"]):
            if task["mode"] == "self":
                traj, winner, nmoves = play_game(
                    mcts, rng, n_sims=cfg["sims"], size=cfg["size"],
                    temperature=1.0, temp_threshold=cfg["temp_threshold"],
                    add_noise=True, c_puct=cfg["c_puct"])
            else:
                opp_name = task["opp"]
                if opp_name == "alphabeta":
                    opp = _get_alphabeta(cfg)
                    if opp is None:
                        opp = _get_pool(cfg)["random"]
                else:
                    opp = _get_pool(cfg)[opp_name]
                my_colour = RED if rng.random() < 0.5 else BLUE
                opp_colour = BLUE if my_colour == RED else RED
                try:
                    opp.reset(opp_colour)
                except Exception:
                    pass
                traj, winner, nmoves = play_game(
                    mcts, rng, n_sims=cfg["sims"], size=cfg["size"],
                    opponent=opp, opponent_colour=opp_colour,
                    temperature=1.0, temp_threshold=cfg["temp_threshold"],
                    add_noise=True, collect_for=my_colour,
                    c_puct=cfg["c_puct"])
            out.append(traj)
        if _W["cfg"].get("verbose_worker"):
            print(f"[w{wid}] play done {len(out)} game(s) in "
                  f"{time.time()-t0:.0f}s", flush=True)
        return {"type": "play", "trajs": out, "wid": wid}

    if kind == "eval":
        res = {}
        for name in task["opps"]:
            if name == "alphabeta":
                opp = _get_alphabeta(cfg)
                if opp is None:
                    continue
            else:
                opp = _get_pool(cfg)[name]
            r = evaluate_match(mcts, opp, rng, n_games=task["games"],
                               size=cfg["size"], n_sims=cfg["eval_sims"],
                               mcts_colour=RED, swap_sides=True,
                               c_puct=cfg["c_puct"])
            res[name] = r
        if _W["cfg"].get("verbose_worker"):
            print(f"[w{wid}] eval done in {time.time()-t0:.0f}s", flush=True)
        return {"type": "eval", "res": res, "wid": wid}

    return {"type": "noop"}


def worker_main(cfg: dict, task_q: mp.Queue, res_q: mp.Queue):
    try:
        init_worker(cfg)
        res_q.put({"type": "ready", "wid": os.getpid()})
        while True:
            task = task_q.get()
            if task is None:
                break
            res_q.put(run_task(task))
    except Exception as e:  # pragma: no cover
        import traceback
        res_q.put({"type": "error", "msg": f"{e}\n{traceback.format_exc()}"})


# ---------------------------------------------------------------------- #
# trainer side
# ---------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=11)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--sims", type=int, default=160)
    ap.add_argument("--eval-sims", type=int, default=240)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--games-per-worker", type=int, default=2)
    ap.add_argument("--vs-opp-ratio", type=float, default=0.35)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--eval-games", type=int, default=4)
    ap.add_argument("--target", type=float, default=0.9,
                    help="win rate required against every pool opponent")
    ap.add_argument("--budget-minutes", type=float, default=90.0)
    ap.add_argument("--max-iters", type=int, default=100000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--mcts-coef", type=float, default=1.0)
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--temp-threshold", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--verbose-worker", dest="verbose_worker",
                    action="store_true", default=True)
    ap.add_argument("--quiet-worker", dest="verbose_worker",
                    action="store_false")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--init", type=str, default=None,
                    help="checkpoint to continue from")
    ap.add_argument("--eval-alphabeta", dest="eval_alphabeta",
                    action="store_true", default=False)
    args = ap.parse_args()

    out_dir = args.out or os.path.join(HERE, "models", "ppo")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_log.json")

    cfg = dict(size=args.size, channels=args.channels, blocks=args.blocks,
               sims=args.sims, eval_sims=args.eval_sims, c_puct=args.c_puct,
               seed=args.seed, temp_threshold=args.temp_threshold,
               verbose_worker=args.verbose_worker)

    torch.set_num_threads(max(4, min(16, os.cpu_count() // 2)))
    net = HexNet(args.size, args.channels, args.blocks)
    if args.init and os.path.exists(args.init):
        net.load_state_dict(torch.load(args.init, map_location="cpu"))
        print(f"[init] loaded {args.init}")
    net.eval()
    trainer = PPOTrainer(net, lr=args.lr, epochs=args.epochs,
                         batch_size=args.batch_size,
                         entropy_coef=args.entropy_coef,
                         mcts_coef=args.mcts_coef, device="cpu")

    # ---- spawn workers -------------------------------------------------
    ctx = mp.get_context("spawn")
    res_q = ctx.Queue()
    task_q = ctx.Queue()          # shared: every worker competes for tasks
    workers = []
    n = max(1, args.workers)
    for i in range(n):
        p = ctx.Process(target=worker_main,
                        args=(cfg, task_q, res_q), daemon=True,
                        name=f"worker-{i}")
        p.start()
        workers.append(p)
    for _ in workers:
        res_q.get(timeout=120)          # wait for "ready"
    print(f"[boot] {n} workers ready | net params: {net.count_parameters():,}",
          flush=True)

    # curriculum: easy -> hard, with the hard one weighted highest
    train_opps = ["random", "bridge", "dijkstra30", "dijkstra60",
                  "dijkstra85", "dijkstra", "dijkstra"]
    eval_opps = ["random", "bridge", "dijkstra"]
    if args.eval_alphabeta:
        eval_opps.append("alphabeta")

    start = time.time()
    budget = args.budget_minutes * 60.0
    history = []
    best_score = -1.0
    it = 0
    consecutive_pass = 0
    sd = {k: v.detach().clone() for k, v in net.state_dict().items()}

    def broadcast():
        sd_local = {k: v.detach().clone() for k, v in net.state_dict().items()}
        for _ in range(n):
            task_q.put({"type": "weights", "sd": sd_local})

    def dispatch_play():
        """Push one play task per game; workers pull from the shared queue."""
        total = n * args.games_per_worker
        for g in range(total):
            if np.random.random() < args.vs_opp_ratio:
                opp = train_opps[np.random.randint(len(train_opps))]
                task_q.put({"type": "play", "mode": "vs", "opp": opp,
                            "games": 1})
            else:
                task_q.put({"type": "play", "mode": "self", "games": 1})

    def collect(expected, want=None, timeout=600, tag=""):
        """Collect ``expected`` results of type ``want`` (None = any)."""
        got = []
        t0 = time.time()
        last = t0
        while len(got) < expected:
            try:
                msg = res_q.get(timeout=5)
            except queue.Empty:
                now = time.time()
                if now - t0 > timeout:
                    print(f"[warn] collect timeout ({tag}): "
                          f"{len(got)}/{expected} after {now-t0:.0f}s",
                          flush=True)
                    break
                if now - last > 60:
                    print(f"[wait] {tag}: {len(got)}/{expected} "
                          f"({now-t0:.0f}s)", flush=True)
                    last = now
                continue
            if msg.get("type") == "error":
                print("[worker error]", msg["msg"], flush=True)
                continue
            if want is not None and msg.get("type") != want:
                continue          # e.g. weight-load acks
            got.append(msg)
        return got

    try:
        while it < args.max_iters:
            elapsed = time.time() - start
            if elapsed > budget:
                print(f"[stop] time budget reached ({elapsed/60:.1f} min)")
                break
            it += 1
            t_it = time.time()

            # 1) push weights + play tasks
            broadcast()
            collect(n, want="ok", timeout=300, tag="weights")
            dispatch_play()
            msgs = collect(n * args.games_per_worker, want="play",
                           timeout=1800, tag="play")

            trajs: List[Trajectory] = []
            n_self = n_vs = 0
            for m in msgs:
                if m.get("type") != "play":
                    continue
                for tr in m.get("trajs", []):
                    trajs.append(tr)
            n_self = sum(1 for t in trajs if len(t.steps) > 30)

            # 2) PPO update
            t_train = time.time()
            stats = trainer.update(trajs)
            train_dt = time.time() - t_train
            net.eval()

            n_steps = sum(len(t.steps) for t in trajs)
            row = {
                "iter": it,
                "games": len(trajs),
                "steps": n_steps,
                "elapsed_min": round((time.time() - start) / 60, 2),
                "iter_sec": round(time.time() - t_it, 1),
                "train_sec": round(train_dt, 1),
            }
            row.update({k: round(v, 4) for k, v in stats.items()
                        if isinstance(v, float)})

            # 3) evaluation
            if it % args.eval_every == 0 or it == 1:
                broadcast()
                collect(n, want="ok", timeout=300, tag="weights")
                for _ in range(n):
                    task_q.put({"type": "eval", "opps": eval_opps,
                                "games": args.eval_games})
                emsgs = collect(n, want="eval", timeout=900, tag="eval")
                agg = {k: {"wins": 0, "games": 0} for k in eval_opps}
                for m in emsgs:
                    if m.get("type") != "eval":
                        continue
                    for k, r in m.get("res", {}).items():
                        agg[k]["wins"] += r["wins"]
                        agg[k]["games"] += r["games"]
                rates = {k: (v["wins"] / v["games"] if v["games"] else 0.0)
                         for k, v in agg.items()}
                row["eval"] = {k: round(v, 3) for k, v in rates.items()}
                row["eval_games"] = {k: v["games"] for k, v in agg.items()}
                score = min(rates.values()) if rates else 0.0
                row["score"] = round(score, 3)
                if score > best_score:
                    best_score = score
                    torch.save(net.state_dict(),
                               os.path.join(out_dir, "best.pth"))
                    row["new_best"] = True
                if score >= args.target:
                    consecutive_pass += 1
                else:
                    consecutive_pass = 0

            torch.save(net.state_dict(), os.path.join(out_dir, "latest.pth"))
            history.append(row)
            with open(log_path, "w", encoding="utf-8") as f:
                json.dump({"args": vars(args), "history": history}, f,
                          indent=1)

            print(f"[{it:04d}] games={row['games']:3d} steps={n_steps:5d} "
                  f"loss_p={row.get('policy', 0):+.3f} "
                  f"loss_v={row.get('value', 0):.3f} "
                  f"ent={row.get('entropy', 0):.3f} "
                  f"mcts={row.get('mcts', 0):.3f} "
                  f"kl={row.get('approx_kl', 0):.4f} "
                  + (f"| eval={row['eval']} score={row['score']:.2f}"
                     if "eval" in row else "")
                  + f" | {row['elapsed_min']:.1f}min")
            import sys
            sys.stdout.flush()

            if consecutive_pass >= 2:
                print(f"[stop] all opponents beaten (min win rate "
                      f"{best_score:.2f} >= {args.target})")
                break
    finally:
        for _ in workers:
            try:
                task_q.put(None)
            except Exception:
                pass
        for p in workers:
            p.join(timeout=10)
        torch.save(net.state_dict(), os.path.join(out_dir, "latest.pth"))
        print(f"[done] iters={it} best_score={best_score:.3f} "
              f"models in {out_dir}")


if __name__ == "__main__":
    main()
