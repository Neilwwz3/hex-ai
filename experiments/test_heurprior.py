"""Sanity-check the heuristic-prior MCTS: runs, move quality, throughput."""
import os
import sys
import time

import numpy as np

PROJ = r"./Group114514"
sys.path.insert(0, PROJ)
os.environ.setdefault("MKL_DEBUG_CPU_TYPE", "5")

import torch
from hex_rules import HexState, RED, BLUE
from mcts import MCTS
from net import HexNet

torch.set_num_threads(max(2, min(16, os.cpu_count() or 4)))


def make_midgame(seed=0, plies=30):
    rng = np.random.default_rng(seed)
    s = HexState(11)
    for _ in range(plies):
        lm = s.legal_moves()
        s.play(int(lm[rng.integers(len(lm))]))
    return s


def main():
    net = HexNet(11, 32, 3)
    wpath = r"./experiments/ppo_ckpt3/best.pth"
    if os.path.exists(wpath):
        net.load_state_dict(torch.load(wpath, map_location="cpu"))
    net.eval()

    for (hp, hw, ro) in ((False, 0.45, 0), (True, 0.45, 0),
                         (True, 0.0, 0), (True, 0.45, 1)):
        mcts = MCTS(net, device="cpu", c_puct=1.5,
                    heur_weight=hw, heur_scale=4.0, heur_prior=hp,
                    rollout=ro)
        s = make_midgame()
        rng = np.random.default_rng(7)
        # warmup
        mcts.search(s, n_sims=100, rng=rng, add_noise=False,
                    temperature=0.0, time_limit=1.0)
        t0 = time.perf_counter()
        budget = 5.0
        visits, action, value, _ = mcts.search(
            s, n_sims=100000, rng=rng, add_noise=False,
            temperature=0.0, time_limit=budget)
        dt = time.perf_counter() - t0
        sims = int(visits.sum())
        r, c = divmod(int(action), 11)
        print(f"[hp={hp} hw={hw} ro={ro}] {sims} sims in {dt:.2f}s = "
              f"{sims/dt:,.0f} sims/s | move=({r},{c}) value={value:+.3f} "
              f"top5visits="
              f"{sorted(((int(v),int(k)) for k,v in enumerate(visits) if v>0), reverse=True)[:5]}")


if __name__ == "__main__":
    main()
