"""Fixed-depth tournament over move-ORDERING weights (fast, deterministic).

Diagnosis from the v10/v11 loss traces: our own connection distance stalled
at 6 for ~15 moves while the opponent's fell 9 -> 1.  `candidate_moves`
currently ranks by `my_two + op_two + 0.12*centre`, i.e. it values a cell on
the OPPONENT's shortest path exactly as much as one on OUR OWN.  In Hex,
advancing your own connection is usually more valuable than blocking one of
many opponent routes.  Test asymmetric weights.
"""
import importlib.util
import random
import sys
import time

import hex_rules

ENGINE_PATH = r"./Group114514/hex_ab.py"
N = 11
RED, BLUE = hex_rules.RED, hex_rules.BLUE
INF = float("inf")
DEPTH = 5
GAMES = 6

spec = importlib.util.spec_from_file_location("hex_ab_ord", ENGINE_PATH)
base = importlib.util.module_from_spec(spec)
sys.modules["hex_ab_ord"] = base
spec.loader.exec_module(base)
ABEngine = base.ABEngine


def make(weight_my, weight_op, centre_w=0.12):
    class V(ABEngine):
        def candidate_moves(self, own, opp, occ, player, ply,
                            prev_best=None, forced=None, k=16):
            op = 3 - player
            ms = self.dist_array(own, opp, player)
            me = self.dist_array(own, opp, player, from_end=True)
            os_ = self.dist_array(opp, own, op)
            oe = self.dist_array(opp, own, op, from_end=True)
            killers = self.killers.get(ply, ())
            centre = self.centre
            cand = []
            for f in range(self.n):
                if (occ >> self.flat[f]) & 1:
                    continue
                a = ms[f] if ms[f] < 255 else 24
                b = me[f] if me[f] < 255 else 24
                c = os_[f] if os_[f] < 255 else 24
                d = oe[f] if oe[f] < 255 else 24
                key = (weight_my * (a + b) + weight_op * (c + d)
                       + centre_w * centre[f])
                if f == prev_best:
                    key -= 40.0
                elif f in killers:
                    key -= 12.0
                cand.append((key, f))
            cand.sort()
            moves = [f for _, f in cand[:k]]
            if forced:
                for f in forced:
                    if f not in moves:
                        moves.insert(0, f)
            if prev_best is not None and prev_best in moves:
                moves.remove(prev_best)
                moves.insert(0, prev_best)
            return moves
    return V(11)


CFG = {
    "base": (1.0, 1.0),
    "own15": (1.5, 1.0),
    "own20": (2.0, 1.0),
    "own30": (3.0, 1.0),
    "own15c0": (1.5, 1.0, 0.0),
}
eng = {}
for nm, cfg in CFG.items():
    eng[nm] = make(*cfg)


def best_move(e, s, depth=DEPTH, k=16):
    own = s.red if s.player == RED else s.blue
    opp = s.blue if s.player == RED else s.red
    occ = s.red | s.blue
    e.tt.clear(); e.eval_tt.clear(); e.dist_tt.clear()
    e.nodes = 0; e.killers.clear()
    cands = e.candidate_moves(own, opp, occ, s.player, 0, k=k)
    best, bmv = -INF, cands[0]
    deadline = time.perf_counter() + 30.0
    for f in cands:
        pb = e.flat[f]
        no, nc = own | (1 << pb), occ | (1 << pb)
        if e.dist(no, opp, s.player) == 0 and e.connected(no, s.player):
            return f
        try:
            sc = -e.negamax(opp, no, nc, 3 - s.player, depth - 1,
                            -INF, INF, deadline, 1, e.max_ply)
        except base._Timeout:
            break
        if sc > best:
            best, bmv = sc, f
    return bmv


def play(a, b, a_red, seed):
    s = hex_rules.HexState(N)
    op = [(5, 5), (4, 6), (5, 4), (6, 5), (3, 4), (5, 6)]
    for k in range(2):
        r, c = op[(seed * 2 + k) % len(op)]
        f = r * N + c
        if s.winner is None and not ((s.occ >> eng["base"].flat[f]) & 1):
            s.play(f)
    E = {RED: (a if a_red else b), BLUE: (b if a_red else a)}
    while s.winner is None:
        mv = best_move(E[s.player], s)
        if (s.occ >> eng["base"].flat[int(mv)]) & 1:
            lm = [f for f in range(N * N)
                  if not ((s.occ >> eng["base"].flat[f]) & 1)]
            if not lm:
                break
            mv = lm[0]
        s.play(int(mv))
    return "A" if (s.winner == RED) == a_red else "B"


def duel(a, b, games=GAMES):
    wa = wb = 0
    for g in range(games):
        r = play(eng[a], eng[b], g % 2 == 0, g + 31)
        if r == "A":
            wa += 1
        else:
            wb += 1
    return wa, wb


if __name__ == "__main__":
    print(f"fixed depth={DEPTH}, {GAMES} games/duel")
    for c in ("own15", "own20", "own30", "own15c0"):
        wa, wb = duel(c, "base")
        print(f"  {c:8s} vs base : {wa}-{wb} "
              f"{'BETTER' if wa > wb else 'TIE' if wa == wb else 'WORSE'}",
              flush=True)
