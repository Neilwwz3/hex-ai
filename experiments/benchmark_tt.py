"""Validate the TT+draft engine locally (no writes to the live project).

Compares the draft (TT + eval_tt + dist_tt) against the shipped engine (no
caches), single-threaded, fixed time budgets.  Reports depth, nodes and
nodes/sec to confirm the caches raise effective throughput (hence depth).
"""
import os
import sys
import time

PROJ = r"./Group114514"
WS = r"./experiments"
for p in (PROJ, WS):
    if p not in sys.path:
        sys.path.insert(0, p)

import hex_rules
from hex_rules import HexState, RED, BLUE
import hex_ab                       # shipped engine (no TT)
import hex_ab_tt_draft as draft     # TT draft


def make_position(n_moves):
    st = HexState(11)
    seq = [(5, 5), (4, 6), (5, 4), (6, 5), (4, 4), (6, 6),
           (3, 5), (5, 6), (6, 4), (4, 5), (5, 3), (6, 3), (3, 6), (4, 3)]
    for i in range(n_moves):
        r, c = seq[i % len(seq)]
        try:
            st.play(r, c)
        except Exception:
            break
    return st


def bm(engine_cls, time_limit, depth_cap):
    st = make_position(14)
    eng = engine_cls(size=11, scale=4.0)
    t0 = time.perf_counter()
    mv, sc, d = eng.search(st.red, st.blue, st.player,
                           time_limit=time_limit, max_depth=depth_cap,
                           verbose=False, parallel=False)
    dt = time.perf_counter() - t0
    nps = eng.last_nodes / dt if dt > 0 else 0
    return mv, sc, d, eng.last_nodes, nps, dt


print("=== single-threaded, fixed budgets, depth cap 60 ===")
for tl in (3.0, 6.0, 10.0):
    row = []
    for label, cls in (("SHIPPED", hex_ab.ABEngine),
                       ("DRAFT", draft.ABEngine)):
        mv, sc, d, nodes, nps, dt = bm(cls, tl, 60)
        legal = (0 <= mv < 121)
        row.append(f"{label}: d={d} nodes={nodes} nps={nps:.0f} "
                   f"mv={mv}({'OK' if legal else 'BAD'})")
    print(f"  budget {tl:5.1f}s | " + " | ".join(row))

# Soundness: determinism (draft twice on same position -> same move)
m1 = bm(draft.ABEngine, 4.0, 60)[0]
m2 = bm(draft.ABEngine, 4.0, 60)[0]
print(f"=== determinism: move1={m1} move2={m2} same={m1 == m2} ===")

# Cache sanity: after a search the caches are populated.
eng = draft.ABEngine(size=11)
eng.search(0, (1 << eng.flat[60]), BLUE, time_limit=1.0, max_depth=20,
           verbose=False, parallel=False)
print(f"=== draft caches after search: tt={len(eng.tt)} "
      f"eval_tt={len(eng.eval_tt)} dist_tt={len(eng.dist_tt)} ===")
