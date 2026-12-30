"""Evaluate a trained checkpoint against the local opponent pool (parallel).

    py -3.11 eval_model.py --model models/ppo/best.pth --sims 300 --games 6

Prints one line per opponent with wins / draws / losses and the win rate,
split over both colours (first and second move).
"""

import argparse
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

from hex_rules import RED, BLUE
from mcts import MCTS
from net import HexNet
from selfplay import play_game

HERE = os.path.dirname(os.path.abspath(__file__))

_W = {}


def _init(model_path, size, channels, blocks, c_puct, seed,
          heur_weight=0.0, heur_scale=4.0):
    torch.set_num_threads(1)
    net = HexNet(size, channels, blocks)
    if model_path and os.path.exists(model_path):
        net.load_state_dict(torch.load(model_path, map_location="cpu"))
        _W["loaded"] = True
    else:
        _W["loaded"] = False
    net.eval()
    _W["mcts"] = MCTS(net, device="cpu", c_puct=c_puct,
                      heur_weight=heur_weight, heur_scale=heur_scale)
    _W["rng"] = np.random.default_rng(seed + os.getpid() * 31)
    _W["opp_cache"] = {}


def _get_opp(name, size):
    if name in _W["opp_cache"]:
        return _W["opp_cache"][name]
    from opponents import (BridgeGreedy, DijkstraGreedy, RandomOpponent,
                           AlphaBetaOpponent)
    cls = {"random": RandomOpponent, "bridge": BridgeGreedy,
           "dijkstra": DijkstraGreedy}.get(name)
    if cls is None:
        opp = AlphaBetaOpponent(size)
    else:
        opp = cls()
    _W["opp_cache"][name] = opp
    return opp


def _one_game(args):
    opp_name, my_colour, sims, size, seed = args
    opp = _get_opp(opp_name, size)
    opp_colour = BLUE if my_colour == RED else RED
    try:
        opp.reset(opp_colour)
    except Exception:
        pass
    _, winner, nmoves = play_game(
        _W["mcts"], _W["rng"], n_sims=sims, size=size, opponent=opp,
        opponent_colour=opp_colour, temperature=0.0, temp_threshold=0,
        add_noise=False, collect_for=my_colour)
    return opp_name, (1 if winner == my_colour else 0), my_colour, nmoves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--size", type=int, default=11)
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--games", type=int, default=6, help="games per opponent")
    ap.add_argument("--c-puct", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--opps", nargs="*",
                    default=["random", "bridge", "dijkstra", "alphabeta"])
    ap.add_argument("--heur-weight", type=float, default=0.0)
    ap.add_argument("--heur-scale", type=float, default=4.0)
    args = ap.parse_args()

    jobs = []
    for name in args.opps:
        for g in range(args.games):
            colour = RED if g % 2 == 0 else BLUE
            jobs.append((name, colour, args.sims, args.size, args.seed + g))

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init,
                  initargs=(args.model, args.size, args.channels,
                            args.blocks, args.c_puct, args.seed,
                            args.heur_weight, args.heur_scale)) as pool:
        results = pool.map(_one_game, jobs, chunksize=1)

    agg = {n: {"w": 0, "g": 0, "as_red": [0, 0], "as_blue": [0, 0]}
           for n in args.opps}
    for name, win, colour, nmoves in results:
        agg[name]["g"] += 1
        agg[name]["w"] += win
        key = "as_red" if colour == RED else "as_blue"
        agg[name][key][0] += win
        agg[name][key][1] += 1

    print(f"model: {args.model or '(random init)'}  sims: {args.sims} "
          f" heur_weight={args.heur_weight}")
    print(f"{'opponent':>10s} {'win-rate':>9s} {'w/g':>7s}  as RED   as BLUE")
    overall = []
    for n in args.opps:
        a = agg[n]
        if a["g"] == 0:
            continue
        rate = a["w"] / a["g"]
        overall.append(rate)
        print(f"{n:>10s} {rate:8.1%} {a['w']:>3d}/{a['g']:<3d}  "
              f"{a['as_red'][0]}/{a['as_red'][1]}      "
              f"{a['as_blue'][0]}/{a['as_blue'][1]}")
    if overall:
        print(f"{'MIN':>10s} {min(overall):8.1%}  "
              f"{'PASS' if min(overall) >= 0.9 else 'not yet'}")


if __name__ == "__main__":
    main()
