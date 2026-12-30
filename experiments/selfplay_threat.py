"""Head-to-head: check-extension engine vs deployed v9 engine.

Fast local validation before spending ~16 min on a Docker run.  Single
threaded (Windows mp.Pool + importlib-loaded modules = spawn problems) and
short budgets, both colours, deterministic opening diversity.
"""
import importlib.util
import random
import sys
import time

import hex_rules

OLD_PATH = r"./Group114514/hex_ab.py"
NEW_PATH = r"./experiments/hex_ab_threat_draft.py"
TIME = 1.2           # seconds per move
N_GAMES = 8


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


old_mod = load("hex_ab_old", OLD_PATH)
new_mod = load("hex_ab_new", NEW_PATH)
e_old = old_mod.ABEngine(11)
e_new = new_mod.ABEngine(11)
N = 11
RED, BLUE = hex_rules.RED, hex_rules.BLUE


def play(new_is_red, opening_seed):
    """Return winner: 'new' | 'old'."""
    rng = random.Random(opening_seed)
    s = hex_rules.HexState(N)
    # 2 deterministic-but-varied opening plies to break mirror symmetry
    openers = [(5, 5), (4, 6), (5, 4), (6, 5), (3, 4), (5, 6)]
    for k in range(2):
        r, c = openers[(opening_seed * 2 + k) % len(openers)]
        f = r * N + c
        if s.winner is None and not ((s.occ >> e_new.flat[f]) & 1):
            s.play(f)
    engines = {RED: (e_new if new_is_red else e_old),
               BLUE: (e_old if new_is_red else e_new)}
    while s.winner is None:
        p = s.player
        eng = engines[p]
        mv, sc, d = eng.search(s.red, s.blue, p, time_limit=TIME,
                               max_depth=30, verbose=False, parallel=False)
        if mv is None or (s.occ >> e_new.flat[int(mv)]) & 1:
            legal = [f for f in range(N * N)
                     if not ((s.occ >> e_new.flat[f]) & 1)]
            if not legal:
                break
            mv = legal[0]
        s.play(int(mv))
    # HexState.winner uses the course convention
    won_red = (s.winner == RED)
    return "new" if (won_red == new_is_red) else "old"


def main():
    # ---- throughput sanity: does the extra threat detection tank speed? ----
    s = hex_rules.HexState(N)
    rng = random.Random(7)
    cells = list(range(N * N))
    rng.shuffle(cells)
    for i in range(24):
        s.play(cells[i])
    for name, eng in (("old", e_old), ("new", e_new)):
        eng.tt.clear(); eng.eval_tt.clear(); eng.dist_tt.clear()
        mv, sc, d = eng.search(s.red, s.blue, s.player, time_limit=1.5,
                               max_depth=30, verbose=False, parallel=False)
        print(f"[{name}] move={divmod(mv, N)} score={sc:+.1f} depth={d} "
              f"nodes={eng.last_nodes}")

    # ---- head to head ----
    score = {"new": 0, "old": 0}
    for g in range(N_GAMES):
        new_red = (g % 2 == 0)
        w = play(new_red, g + 1)
        score[w] += 1
        print(f"game {g}: new as {'RED ' if new_red else 'BLUE'} -> {w} wins "
              f"  (new {score['new']} : {score['old']} old)", flush=True)
    print(f"\nFINAL: new {score['new']} - {score['old']} old")
    if score["new"] >= score["old"]:
        print("RESULT: check-extension engine is NOT weaker (deployable)")
    else:
        print("RESULT: REGRESSION -- do not deploy")


if __name__ == "__main__":
    main()
