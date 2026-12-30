"""Is our centre opening (5,5) costing us games via the pie rule?

11x11 Hex theory: the centre is strong enough that BLUE should SWAP it; RED
then becomes BLUE from a one-stone deficit.  A weak peripheral opening is
"swap-neutral" (if BLUE swaps, BLUE gets the WEAK stone), so RED keeps the
first-move initiative either way.  Our agent already declines to swap
peripheral openings in `_should_swap`, but as RED it always opens centre.

Compare two resulting positions with BOTH sides using the SAME fixed-depth
engine, and measure how often "we" win:

  A (current):   opponent RED owns centre, WE are BLUE to move
                 (position after our centre opening gets swapped)
  B (candidate): WE are RED with a peripheral stone, opponent BLUE to move
                 (position if our weak opening is NOT swapped)

Deterministic diversity comes from varying the candidate width k per game.
"""
import importlib.util
import sys
import time

import hex_rules

ENGINE_PATH = r"./Group114514/hex_ab.py"
N = 11
RED, BLUE = hex_rules.RED, hex_rules.BLUE
INF = float("inf")
DEPTH = 4
GAMES = 6

spec = importlib.util.spec_from_file_location("hex_ab_open", ENGINE_PATH)
base = importlib.util.module_from_spec(spec)
sys.modules["hex_ab_open"] = base
spec.loader.exec_module(base)
eng = base.ABEngine(11)


def best_move(s, depth, k):
    own = s.red if s.player == RED else s.blue
    opp = s.blue if s.player == RED else s.red
    occ = s.red | s.blue
    eng.tt.clear(); eng.eval_tt.clear(); eng.dist_tt.clear()
    eng.nodes = 0; eng.killers.clear()
    cands = eng.candidate_moves(own, opp, occ, s.player, 0, k=k)
    best, bmv = -INF, cands[0]
    deadline = time.perf_counter() + 30.0
    for f in cands:
        pb = eng.flat[f]
        no, nc = own | (1 << pb), occ | (1 << pb)
        if eng.dist(no, opp, s.player) == 0 and eng.connected(no, s.player):
            return f
        try:
            sc = -eng.negamax(opp, no, nc, 3 - s.player, depth - 1,
                              -INF, INF, deadline, 1, eng.max_ply)
        except base._Timeout:
            break
        if sc > best:
            best, bmv = sc, f
    return bmv


def play(first_stone, we_are, k):
    """Play out a full game; first_stone is placed by RED before the loop."""
    s = hex_rules.HexState(N)
    s.play(first_stone[0] * N + first_stone[1])
    while s.winner is None:
        mv = best_move(s, DEPTH, k)
        if (s.occ >> eng.flat[int(mv)]) & 1:
            lm = [f for f in range(N * N)
                  if not ((s.occ >> eng.flat[f]) & 1)]
            if not lm:
                break
            mv = lm[0]
        s.play(int(mv))
    return s.winner == we_are


def run():
    widths = [12, 14, 16, 18, 20, 22]

    wins_a = 0
    for g in range(GAMES):
        if play((5, 5), BLUE, widths[g]):
            wins_a += 1
    print(f"  A  centre-swapped (we BLUE, 1 stone down): "
          f"{wins_a}/{GAMES} wins", flush=True)

    results = []
    for cell in [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (9, 0), (0, 9),
                 (2, 2), (8, 8)]:
        w = 0
        for g in range(GAMES):
            if play(cell, RED, widths[g]):
                w += 1
        results.append((w, cell))
        print(f"  B  open {str(cell):8s} (we RED): {w}/{GAMES} wins",
              flush=True)

    results.sort(reverse=True)
    print(f"\ncurrent A = {wins_a}/{GAMES};  best B = {results[0]}")
    print("VERDICT:", "peripheral opening looks BETTER" if results[0][0] > wins_a
          else "no gain from peripheral opening")


if __name__ == "__main__":
    print(f"fixed depth={DEPTH}, {GAMES} games/setting", flush=True)
    run()
