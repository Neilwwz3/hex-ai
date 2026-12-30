"""Empirical eval-variant tournament at FIXED depth (fast, deterministic).

The Chrome log diagnosis: our linear race eval (d_opp - d_me)*25 keeps
reporting a mild +25 / -75 while the opponent's connection closes in, so the
engine never reacts until a proven loss appears.  A nonlinear (urgency) eval
should make small d_opp much more alarming.

Each variant subclasses the deployed ABEngine and overrides ONLY `evaluate`'s
final scoring line.  Games are played at fixed depth via direct negamax calls
(no wall-clock), so results are reproducible and quick.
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
DEPTH = 4
GAMES = 6

spec = importlib.util.spec_from_file_location("hex_ab_base", ENGINE_PATH)
base = importlib.util.module_from_spec(spec)
sys.modules["hex_ab_base"] = base
spec.loader.exec_module(base)
ABEngine = base.ABEngine
WIN_SCORE, SEALED = base.WIN_SCORE, base.SEALED


def make_variant(name):
    class V(ABEngine):
        def evaluate(self, own, opp, player):
            key = (own, opp)
            cached = self.eval_tt.get(key)
            if cached is not None:
                return cached
            d_me = self.dist(own, opp, player)
            if d_me <= 0 and self.connected(own, player):
                sc = WIN_SCORE
            elif d_me >= 255:
                sc = -SEALED
            else:
                d_opp = self.dist(opp, own, 3 - player)
                if d_opp <= 0 and self.connected(opp, 3 - player):
                    sc = -WIN_SCORE
                elif d_opp >= 255:
                    sc = SEALED
                else:
                    sc = self.score_fn(d_me, d_opp)
            self.eval_tt[key] = sc
            return sc
    V.__name__ = name
    return V


def lin(d_me, d_opp):
    return (d_opp - d_me) * 25.0


def recip(d_me, d_opp):
    return (1.0 / (d_me + 1) - 1.0 / (d_opp + 1)) * 1000.0


def mixed(d_me, d_opp):
    return ((d_opp - d_me) * 25.0 +
            (1.0 / (d_me + 1) - 1.0 / (d_opp + 1)) * 400.0)


def urgency(d_me, d_opp):
    return ((d_opp - d_me) * 25.0
            - max(0, 4 - d_opp) ** 2 * 60.0
            + max(0, 4 - d_me) ** 2 * 60.0)


def urgency6(d_me, d_opp):
    # wider radius: start reacting when either side is within 6 of connecting
    return ((d_opp - d_me) * 25.0
            - max(0, 6 - d_opp) ** 2 * 20.0
            + max(0, 6 - d_me) ** 2 * 20.0)


def build_bias(d_me, d_opp):
    # our own connection progress is worth more than delaying the opponent;
    # the loss traces show d_me stalled at 6 for 15 moves
    return (d_opp - 1.6 * d_me) * 25.0


VARIANTS = {"linear": lin, "recip": recip, "mixed": mixed,
            "urgency": urgency, "urgency6": urgency6, "build_bias": build_bias}
engines = {}
for nm, fn in VARIANTS.items():
    cls = make_variant("V_" + nm)
    cls.score_fn = staticmethod(fn)
    engines[nm] = cls(11)


def best_move(eng, s, depth=DEPTH, k=16):
    own = s.red if s.player == RED else s.blue
    opp = s.blue if s.player == RED else s.red
    occ = s.red | s.blue
    eng.tt.clear(); eng.eval_tt.clear(); eng.dist_tt.clear()
    eng.nodes = 0
    eng.killers.clear()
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


def play(e_a, e_b, a_is_red, seed):
    rng = random.Random(seed)
    s = hex_rules.HexState(N)
    openers = [(5, 5), (4, 6), (5, 4), (6, 5), (3, 4), (5, 6)]
    for k in range(2):
        r, c = openers[(seed * 2 + k) % len(openers)]
        f = r * N + c
        if s.winner is None and not ((s.occ >> engines["linear"].flat[f]) & 1):
            s.play(f)
    ea = {RED: e_a, BLUE: e_b} if a_is_red else {RED: e_b, BLUE: e_a}
    while s.winner is None:
        mv = best_move(ea[s.player], s)
        if (s.occ >> engines["linear"].flat[int(mv)]) & 1:
            legal = [f for f in range(N * N)
                     if not ((s.occ >> engines["linear"].flat[f]) & 1)]
            if not legal:
                break
            mv = legal[0]
        s.play(int(mv))
    return "A" if (s.winner == RED) == a_is_red else "B"


def duel(a, b, games=GAMES):
    wa = wb = 0
    for g in range(games):
        r = play(engines[a], engines[b], g % 2 == 0, g + 11)
        if r == "A":
            wa += 1
        else:
            wb += 1
    return wa, wb


def main():
    print(f"fixed depth={DEPTH}, {GAMES} games/duel, both colours")
    for cand in ("recip", "mixed", "urgency"):
        wa, wb = duel(cand, "linear")
        print(f"  {cand:8s} vs linear : {wa}-{wb} "
              f"{'CANDIDATE BETTER' if wa > wb else 'no gain' if wa == wb else 'WORSE'}",
              flush=True)


if __name__ == "__main__":
    main()
