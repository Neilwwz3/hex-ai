"""Run real matches vs the 4 Linux-only ELF opponents inside a Docker
container. The course engine, our PPO agent and the ELF opponents all run on
Linux, so this is the only way to exercise those binaries on Windows.

    py -3.11 run_docker_real.py --games 2
    py -3.11 run_docker_real.py --games 2 --no-build   # reuse existing image

Requires Docker Desktop running (bottom-left shows "Engine running").
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time

ROOT = r"."
WS = os.path.dirname(os.path.abspath(__file__))
IMAGE = "hex-agent"
WEIGHTS = os.path.join(WS, "ppo_ckpt2", "latest.pth")

# Opponent commands run *inside* the container (absolute Linux paths).
AGENTS = {
    "bob":    "/app/agents/TestAgents/bob/bobagent",
    "jimmie": "/app/agents/TestAgents/jimmie/Agentjimmie",
    "alice":  "/app/agents/TestAgents/alice/alice",
    "joni":   "/app/agents/TestAgents/joni/joniagent --agent minimax "
              "--depth 2 --heuristic monte-carlo --num-playouts 500",
}


def build():
    print("[build] docker build -t", IMAGE, WS, flush=True)
    subprocess.run(["docker", "build", "-t", IMAGE, WS], check=True)


def run_one(opp_name, opp_cmd, weights, board=11, our_red=True, timeout=900,
             heur_weight=0.45, heur_scale=4.0, time_limit=8.0, rollout=0,
             heur_prior=0, engine="mcts", ab_scale=4.0, ab_depth=14):
    logs_before = set(glob.glob(os.path.join(ROOT, "logs", "*.csv")))
    # The course engine assigns RED to the first `a=` argument and BLUE to
    # the second.  OUR_SIDE flips their order so we actually play both
    # colours (and exercise the SWAP / pie-rule path).
    our_side = "0" if our_red else "1"
    container_name = f"hexmatch_{opp_name}_{int(time.time() * 1000) % 10000000}"
    cmd = [
        "docker", "run", "--rm", "--name", container_name,
        "-e", f"OUR_SIDE={our_side}",
        "-e", f"ENGINE={engine}",
        "-e", f"HEUR_WEIGHT={heur_weight}",
        "-e", f"HEUR_SCALE={heur_scale}",
        "-e", f"TIME_LIMIT={time_limit}",
        "-e", f"ROLLOUT={rollout}",
        "-e", f"HEUR_PRIOR={heur_prior}",
        "-e", f"AB_SCALE={ab_scale}",
        "-e", f"AB_DEPTH={ab_depth}",
        "-v", f"{ROOT}:/app:rw",
        "-v", os.path.join(WS, "agent_fixed", "agent_docker.py") + ":/agent/agent_docker.py:ro",
        "-v", os.path.join(WS, "agent_fixed", "agent_ab.py") + ":/agent/agent_ab.py:ro",
        "-v", weights + ":/weights/latest.pth:ro",
        "-v", os.path.join(WS, "run_match.sh") + ":/agent/run_match.sh:ro",
        IMAGE, "bash", "/agent/run_match.sh", opp_name, opp_cmd,
    ]
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout)
    except subprocess.TimeoutExpired:
        # subprocess.run kills the docker CLI, NOT the container.  An orphan
        # would keep burning CPU and starve every later game (this is what
        # made the previous batch crawl for 15+ minutes).
        subprocess.run(["docker", "rm", "-f", container_name],
                       capture_output=True, text=True, timeout=30)
        raise
    out = proc.stdout + proc.stderr
    winner = None
    reason = ""
    for lp in set(glob.glob(os.path.join(ROOT, "logs", "*.csv"))) - logs_before:
        try:
            with open(lp, encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if len(row) >= 4 and row[2] == "End":
                        winner, reason = row[1], row[3]
                        break
        except Exception:
            pass
        try:
            os.remove(lp)
        except Exception:
            pass
    if winner is None and ("has won" in out or "has timed out" in out):
        for line in out.splitlines():
            if "Game over." in line:
                winner = line.split("Game over.")[-1].strip()
                reason = winner
                break
    return winner, reason, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--opps", nargs="*", default=list(AGENTS))
    ap.add_argument("--board-size", type=int, default=11)
    ap.add_argument("--start", type=int, default=0,
                    help="0 = we open as RED, 1 = we open as BLUE")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--weights", default=WEIGHTS,
                    help="path to the .pth weights mounted at /weights/latest.pth")
    ap.add_argument("--heur-weight", type=float, default=0.45)
    ap.add_argument("--heur-scale", type=float, default=4.0)
    ap.add_argument("--time-limit", type=float, default=8.0)
    ap.add_argument("--rollout", type=int, default=0,
                    help="rollouts per MCTS leaf for the match agent")
    ap.add_argument("--heur-prior", type=int, default=0,
                    help="1 = use the connection-race heuristic as the MCTS "
                         "prior instead of the network logits")
    ap.add_argument("--engine", choices=["mcts", "ab"], default="mcts",
                    help="which Group114514 agent to run (ab = pure alpha-beta)")
    ap.add_argument("--ab-scale", type=float, default=4.0,
                    help="connection-race tanh scale for the AB engine")
    ap.add_argument("--ab-depth", type=int, default=14,
                    help="max search depth for the AB engine")
    ap.add_argument("--timeout", type=int, default=300,
                    help="per-game docker timeout in seconds (keep short so a "
                         "hung ELF cannot stall the whole batch)")
    args = ap.parse_args()

    if not args.no_build:
        build()

    summary = {}
    for opp in args.opps:
        if opp not in AGENTS:
            print(f"[skip] unknown opponent {opp}")
            continue
        wins = losses = unknown = 0
        for g in range(args.games):
            our_red = ((g + args.start) % 2 == 0)
            t0 = time.time()
            try:
                winner, reason, out = run_one(opp, AGENTS[opp], args.weights,
                                          board=args.board_size,
                                          our_red=our_red,
                                          timeout=args.timeout,
                                          heur_weight=args.heur_weight,
                                          heur_scale=args.heur_scale,
                                          time_limit=args.time_limit,
                                          rollout=args.rollout,
                                          heur_prior=args.heur_prior,
                                          engine=args.engine,
                                          ab_scale=args.ab_scale,
                                          ab_depth=args.ab_depth)
            except subprocess.TimeoutExpired:
                print(f"[{opp}] game {g}: TIMEOUT")
                unknown += 1
                continue
            dt = time.time() - t0
            # keep the full container log for every game; it is the only way
            # to diagnose a later desync / illegal move after the fact
            try:
                with open(os.path.join(WS, f"match_{opp}_{g}.log"), "w",
                          encoding="utf-8", errors="replace") as lf:
                    lf.write(out)
            except Exception:
                pass
            if winner is not None and "OurAgent" in str(winner):
                wins += 1
                res = "WIN "
            elif winner is not None and opp in str(winner):
                losses += 1
                res = "LOSS"
            else:
                unknown += 1
                res = f"??? ({winner})"
            print(f"[{opp:>8s}] game {g} ({'RED' if our_red else 'BLUE'}): "
                  f"{res}  {dt:.0f}s   [{reason}]", flush=True)
            if (res.startswith("???") or "never connected" in out
                    or "timed out" in out.lower()):
                print("---- engine tail ----")
                print("\n".join(out.splitlines()[-14:]))
        summary[opp] = (wins, losses, unknown)
        print(f"== {opp}: {wins}W {losses}L {unknown}? "
              f"({args.games} games)", flush=True)

    print("\n===== summary =====")
    all_ok = True
    for opp, (w, l, u) in summary.items():
        rate = w / max(1, w + l + u)
        flag = "PASS" if (u == 0 and l == 0) else "FAIL"
        if flag == "FAIL":
            all_ok = False
        print(f"{opp:>9s}: {w}/{w + l + u}  ({rate:.0%})  {flag}")
    print("ALL OPPONENTS BEATEN" if all_ok else "not all beaten yet")


if __name__ == "__main__":
    main()
