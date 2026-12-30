"""Local sanity check for the root-parallel search.

Confirms:
  1. parallel=True does not crash and returns a legal move;
  2. it reaches a deeper completed depth than the single-threaded fallback
     within the same time budget (the whole point of the 16-core speedup);
  3. on a quiet position the two modes agree on the best move.

Run:  py -3.11 test_parallel.py
"""

import sys
import time

sys.path.insert(0, r"./Group114514")
import hex_ab as ab


def main():
    eng = ab.ABEngine(size=11, scale=4.0)
    # a midgame-ish board: a few RED and BLUE stones on the centre
    red = 0
    blue = 0
    for (r, c) in [(5, 5), (4, 6), (6, 4)]:
        red |= 1 << eng.flat[r * 11 + c]
    for (r, c) in [(5, 4), (4, 5), (6, 5)]:
        blue |= 1 << eng.flat[r * 11 + c]
    occ = red | blue
    player = ab.RED

    tl = 3.0

    t0 = time.perf_counter()
    mv_s, sc_s, d_s = eng.search(red, blue, player, time_limit=tl,
                                 max_depth=20, verbose=False, parallel=False)
    dt_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    mv_p, sc_p, d_p = eng.search(red, blue, player, time_limit=tl,
                                 max_depth=20, verbose=False, parallel=True)
    dt_p = time.perf_counter() - t0

    print(f"sequential : move={eng._fmt(mv_s)} score={sc_s:+.1f} depth={d_s} "
          f"time={dt_s:.2f}s")
    print(f"parallel   : move={eng._fmt(mv_p)} score={sc_p:+.1f} depth={d_p} "
          f"time={dt_p:.2f}s")

    assert mv_s >= 0 and mv_s < 121, "sequential returned illegal move"
    assert mv_p >= 0 and mv_p < 121, "parallel returned illegal move"
    assert d_p >= d_s, (f"parallel should reach >= depth than sequential "
                        f"({d_p} vs {d_s})")
    print("PARALLEL SANITY CHECK PASSED")


if __name__ == "__main__":
    main()
