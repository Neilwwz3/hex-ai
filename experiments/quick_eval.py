"""Quick single-process strength profile of the PPO agent vs the local pool.

Uses a modest fixed sim budget (representative of a ~1s/move search) so we can
see the *relative* ranking quickly: is the net above greedy / alphabeta level?
"""
import os
import sys
import time

import numpy as np

PROJ = r"./Group114514"
sys.path.insert(0, PROJ)
os.environ.setdefault("MKL_DEBUG_CPU_TYPE", "5")

import torch
from hex_rules import RED, BLUE
from mcts import MCTS
from net import HexNet
from opponents import (RandomOpponent, BridgeGreedy, DijkstraGreedy,
                       AlphaBetaOpponent)
from selfplay import evaluate_match

SIZE = 11
SIMS = 400
GAMES = 6


def main():
    torch.set_num_threads(max(2, min(16, os.cpu_count() or 4)))
    net = HexNet(SIZE, 32, 3)
    wpath = (sys.argv[1] if len(sys.argv) > 1
             else r"./experiments/ppo_ckpt3/best.pth")
    hw = float(sys.argv[2]) if len(sys.argv) > 2 else 0.45
    hp = bool(int(sys.argv[3])) if len(sys.argv) > 3 else False
    if os.path.exists(wpath):
        net.load_state_dict(torch.load(wpath, map_location="cpu"))
        print(f"[eval] loaded {wpath}  heur_weight={hw} heur_prior={hp}",
              flush=True)
    net.eval()
    mcts = MCTS(net, device="cpu", c_puct=1.5, heur_weight=hw, heur_scale=4.0,
                heur_prior=hp)
    rng = np.random.default_rng(123)

    suite = {
        "random": RandomOpponent(),
        "bridge": BridgeGreedy(),
        "dijkstra": DijkstraGreedy(noise=0.0),
    }
    try:
        suite["alphabeta"] = AlphaBetaOpponent(SIZE, depth=3)
    except Exception as e:
        print(f"[eval] alphabeta unavailable: {e}", flush=True)

    for name, opp in suite.items():
        t0 = time.perf_counter()
        res = evaluate_match(mcts, opp, rng, n_games=GAMES, size=SIZE,
                             n_sims=SIMS, mcts_colour=RED, swap_sides=True)
        dt = time.perf_counter() - t0
        rate = res["wins"] / res["games"]
        print(f"[eval] {name:>10s}: {res['wins']}/{res['games']} "
              f"({rate:.0%})  {dt:.0f}s", flush=True)

    print("[eval] done", flush=True)


if __name__ == "__main__":
    main()
