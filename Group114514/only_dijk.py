"""Focused strength check: corrected-eval AB engine vs 1-ply DijkstraGreedy.

Prints a clean line per game so grep works (no tail buffering issues).
Usage: py -3.11 only_dijk.py [time_per_move=1.5] [games=6]
"""
import sys, time, numpy as np
import opponents as opp
from hex_ab import ABEngine
from test_ab import play_game

tl = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
games = int(sys.argv[2]) if len(sys.argv) > 2 else 6
e = ABEngine(size=11, scale=4.0)
a = opp.DijkstraGreedy(noise=0.0)
rng = np.random.default_rng(3)
w = 0
for g in range(games):
    ri = (g % 2 == 0)
    t0 = time.perf_counter()
    res = play_game(e, a, ri, tl=tl, rng=rng)
    dt = time.perf_counter() - t0
    if res > 0:
        w += 1
    print(f"[eval] dijkstra game {g} red_is_ab={ri} -> AB "
          f"{'WIN' if res > 0 else 'LOSE'} depth={e.last_depth} t={dt:.1f}s",
          flush=True)
print(f"[eval] dijkstra AB win {w}/{games} (tl={tl}s/move)", flush=True)
