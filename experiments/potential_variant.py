"""Two-distance potential evaluation (Hexy / Anshelevich style).

The pure ``dist`` race only measures the SINGLE shortest path.  A Hex
connection is really robust when there are MANY short routes; a single
blocked gap then costs little.  Log evidence (v10 log94, final log104):
our distance stalled at 6 for 15 moves while opponent built a wide wall.

For each side, compute d_start[f] + d_end[f] over all empty cells via
bit-parallel 0-1 BFS (reusing dist_array), then sum a decreasing weight
w(k) = 1/(k+1)^2.  Larger sum = more/broader connection potential.

Validated at fixed depth against the deployed linear+urgency engine.
"""
import importlib.util
import sys
import time

import hex_rules

ENGINE_PATH = r"./Group114514/hex_ab.py"
N = 11
RED, BLUE = hex_rules.RED, hex_rules.BLUE
INF = float("inf")
DEPTH = 5
GAMES = 6

spec = importlib.util.spec_from_file_location("hex_ab_pot", ENGINE_PATH)
base = importlib.util.module_from_spec(spec)
sys.modules["hex_ab_pot"] = base
spec.loader.exec_module(base)
ABEngine = base.ABEngine


class PotentialEngine(ABEngine):
    """Linear urgency eval + a two-distance robustness term."""

    WEIGHT = 300.0

    def _potential(self, own, opp, player, occ):
        s = self.dist_array(own, opp, player)
        e = self.dist_array(own, opp, player, from_end=True)
        pot = 0.0
        for f in range(self.n):
            k = s[f] + e[f]
            if k < 255 and not ((occ >> self.flat[f]) & 1):
                pot += 1.0 / ((k + 1) ** 2)
        return pot

    def evaluate(self, own, opp, player):
        key = (own, opp)
        cached = self.eval_tt.get(key)
        if cached is not None:
            return cached
        occ = own | opp
        d_me = self.dist(own, opp, player)
        if d_me <= 0 and self.connected(own, player):
            sc = base.WIN_SCORE
            self.eval_tt[key] = sc
            return sc
        if d_me >= 255:
            sc = -base.SEALED
            self.eval_tt[key] = sc
            return sc
        d_opp = self.dist(opp, own, 3 - player)
        if d_opp <= 0 and self.connected(opp, 3 - player):
            sc = -base.WIN_SCORE
            self.eval_tt[key] = sc
            return sc
        if d_opp >= 255:
            sc = base.SEALED
            self.eval_tt[key] = sc
            return sc
        # linear + urgency (deployed) + robustness potential
        sc = ((d_opp - d_me) * 25.0
              - max(0, 4 - d_opp) ** 2 * 60.0
              + max(0, 4 - d_me) ** 2 * 60.0
              + self.WEIGHT * (self._potential(own, opp, player, occ)
                               - self._potential(opp, own, 3 - player, occ)))
        self.eval_tt[key] = sc
        return sc


def build():
    return {"base": ABEngine(11),
            "pot100": _with(100.0),
            "pot300": _with(300.0),
            "pot800": _with(800.0)}


def _with(w):
    cls = type("Pot%d" % w, (PotentialEngine,), {"WEIGHT": w})
    return cls(11)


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


def play(a, b, a_red, seed, eng):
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


def duel(eng, a, b, games=GAMES):
    wa = wb = 0
    for g in range(games):
        r = play(eng[a], eng[b], g % 2 == 0, g + 41, eng)
        if r == "A":
            wa += 1
        else:
            wb += 1
    return wa, wb


if __name__ == "__main__":
    eng = build()
    print(f"fixed depth={DEPTH}, {GAMES} games/duel", flush=True)
    for c in ("pot100", "pot300", "pot800"):
        wa, wb = duel(eng, c, "base")
        print(f"  {c:8s} vs base : {wa}-{wb} "
              f"{'BETTER' if wa > wb else 'TIE' if wa == wb else 'WORSE'}",
              flush=True)
