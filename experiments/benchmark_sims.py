"""Measure MCTS simulation throughput on the AMD CPU with the real net.

This tells us whether the 0% loss against the test agents is a *search-depth*
problem (too few sims per move) or a *policy/value* problem (search is deep
enough but the net guides it poorly).
"""
import os
import sys
import time

import numpy as np

PROJ = r"./Group114514"
sys.path.insert(0, PROJ)

os.environ.setdefault("MKL_DEBUG_CPU_TYPE", "5")  # AMD fix

import torch
from hex_rules import HexState, RED, BLUE
from mcts import MCTS
from net import HexNet

torch.set_num_threads(max(2, min(16, os.cpu_count() or 4)))


def make_midgame(seed=0, plies=40):
    """A plausible mid-game position (about 1/3 of the board filled)."""
    rng = np.random.default_rng(seed)
    s = HexState(11)
    for _ in range(plies):
        lm = s.legal_moves()
        if not lm:
            break
        s.play(int(lm[rng.integers(len(lm))]))
    return s


def main():
    net = HexNet(11, 32, 3)
    wpath = r"./experiments/ppo_ckpt3/best.pth"
    if os.path.exists(wpath):
        net.load_state_dict(torch.load(wpath, map_location="cpu"))
        print(f"[bench] loaded {wpath}")
    net.eval()
    device = torch.device("cpu")

    for hw in (0.0, 0.45):
        mcts = MCTS(net, device=device, c_puct=1.5,
                    heur_weight=hw, heur_scale=4.0)
        s = make_midgame()
        rng = np.random.default_rng(7)
        # warmup
        mcts.search(s, n_sims=200, rng=rng, add_noise=False,
                    temperature=0.0, time_limit=1.0)
        # timed run
        t0 = time.perf_counter()
        budget = 5.0
        visits, action, value, _ = mcts.search(
            s, n_sims=100000, rng=rng, add_noise=False,
            temperature=0.0, time_limit=budget)
        dt = time.perf_counter() - t0
        sims = int(visits.sum())
        print(f"[bench] heur_weight={hw}: {sims} sims in {dt:.2f}s "
              f"= {sims/dt:,.0f} sims/s   chosen={action} value={value:+.3f}")

    # rollout variant
    mcts = MCTS(net, device=device, c_puct=1.5,
                heur_weight=0.0, heur_scale=4.0, rollout=1)
    s = make_midgame()
    rng = np.random.default_rng(7)
    mcts.search(s, n_sims=50, rng=rng, add_noise=False,
                temperature=0.0, time_limit=1.0)
    t0 = time.perf_counter()
    budget = 5.0
    visits, action, value, _ = mcts.search(
        s, n_sims=100000, rng=rng, add_noise=False,
        temperature=0.0, time_limit=budget)
    dt = time.perf_counter() - t0
    sims = int(visits.sum())
    print(f"[bench] rollout=1:   {sims} sims in {dt:.2f}s "
          f"= {sims/dt:,.0f} sims/s   chosen={action} value={value:+.3f}")


if __name__ == "__main__":
    main()
