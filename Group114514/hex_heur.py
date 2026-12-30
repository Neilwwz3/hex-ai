"""Fast connection-race evaluation for Hex (bitboard + 0-1 BFS).

``dist_to_win(state, player)`` is the minimum number of empty cells that
still have to be filled to connect ``player``'s two sides (own stones are
free, empty cells cost 1, opponent stones are impassable).  It is the same
quantity the classic "shortest path" Hex heuristic uses, but computed with
a flat neighbour table and a deque instead of dict + heap, which makes it
roughly 5x faster - fast enough to run inside every MCTS simulation.

``race_value(state, player)`` maps the difference of the two distances to
[-1, 1] and can be used as a cheap, dense leaf evaluation:

    +1  -> player is about to connect
    -1  -> the opponent is about to connect

It is deliberately not a win/loss oracle (it ignores tempo and tactics),
so it is blended with the network value rather than replacing it.
"""

import math
import time
from collections import deque

from hex_rules import RED, BLUE, HexState

INF = 10 ** 6
_NB = {}
_TGT = {}


def neighbours(size):
    """Cached neighbour table for a ``size`` x ``size`` hex board."""
    nbs = _NB.get(size)
    if nbs is not None:
        return nbs
    nbs = []
    for f in range(size * size):
        r, c = divmod(f, size)
        out = []
        for dr, dc in ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size:
                out.append(nr * size + nc)
        nbs.append(out)
    _NB[size] = nbs
    return nbs


def _targets(size, player):
    key = (size, player)
    t = _TGT.get(key)
    if t is not None:
        return t
    if player == RED:
        t = frozenset((size - 1) * size + c for c in range(size))
    else:
        t = frozenset(r * size + size - 1 for r in range(size))
    _TGT[key] = t
    return t


def dist_to_win(state, player, nbs=None):
    """Min number of empty cells needed to connect ``player``'s sides."""
    size = state.size
    n = size * size
    if nbs is None:
        nbs = neighbours(size)
    flat = state._idx["flat"]
    own = state.red if player == RED else state.blue
    opp = state.blue if player == RED else state.red

    own_b = 0
    opp_b = 0
    for f in range(n):
        b = flat[f]
        if (own >> b) & 1:
            own_b |= 1 << f
        elif (opp >> b) & 1:
            opp_b |= 1 << f

    dist = bytearray([255]) * n
    dq = deque()
    if player == RED:
        for c in range(size):
            f = c
            if (opp_b >> f) & 1:
                continue
            d = 0 if (own_b >> f) & 1 else 1
            dist[f] = d
            (dq.appendleft if d == 0 else dq.append)(f)
    else:
        for r in range(size):
            f = r * size
            if (opp_b >> f) & 1:
                continue
            d = 0 if (own_b >> f) & 1 else 1
            dist[f] = d
            (dq.appendleft if d == 0 else dq.append)(f)

    targets = _targets(size, player)
    best = INF
    while dq:
        f = dq.popleft()
        d = dist[f]
        if f in targets:            # 0-1 BFS pops in non-decreasing order
            return d
        if d >= best:
            continue
        for g in nbs[f]:
            if (opp_b >> g) & 1:
                continue
            nd = d + (0 if (own_b >> g) & 1 else 1)
            if nd < dist[g]:
                dist[g] = nd
                (dq.appendleft if nd == d else dq.append)(g)
    return best


def dist_to_win_bits(red: int, blue: int, player: int, size: int, nbs, idx):
    """Bitboard variant of :func:`dist_to_win` for fast rollouts.

    Operates directly on ``red``/``blue``/``occ`` bitboards so callers don't
    have to allocate a :class:`HexState` on every playout move.
    """
    n = size * size
    flat = idx["flat"]
    own = red if player == RED else blue
    opp = blue if player == RED else red

    own_b = 0
    opp_b = 0
    for f in range(n):
        b = flat[f]
        if (own >> b) & 1:
            own_b |= 1 << f
        elif (opp >> b) & 1:
            opp_b |= 1 << f

    dist = bytearray([255]) * n
    dq = deque()
    if player == RED:
        for c in range(size):
            f = c
            if (opp_b >> f) & 1:
                continue
            d = 0 if (own_b >> f) & 1 else 1
            dist[f] = d
            (dq.appendleft if d == 0 else dq.append)(f)
    else:
        for r in range(size):
            f = r * size
            if (opp_b >> f) & 1:
                continue
            d = 0 if (own_b >> f) & 1 else 1
            dist[f] = d
            (dq.appendleft if d == 0 else dq.append)(f)

    targets = _targets(size, player)
    best = INF
    while dq:
        f = dq.popleft()
        d = dist[f]
        if f in targets:            # 0-1 BFS pops in non-decreasing order
            return d
        if d >= best:
            continue
        for g in nbs[f]:
            if (opp_b >> g) & 1:
                continue
            nd = d + (0 if (own_b >> g) & 1 else 1)
            if nd < dist[g]:
                dist[g] = nd
                (dq.appendleft if nd == d else dq.append)(g)
    return best


def dist_array_bits(red: int, blue: int, player: int, size: int, nbs, idx,
                    from_end: bool = False):
    """Per-cell shortest-path distance array (bitboard variant of the BFS in
    :func:`dist_to_win`).  ``dist[f]`` is the min number of *empty* cells still
    needed to connect ``player``'s start side to cell ``f`` (with ``f`` itself
    costing 1 if empty, 0 if already owned).  Returning the whole array lets a
    rollout / move prior pick the best candidate in O(1) per move.

    ``from_end`` seeds the BFS from the player's *end* side instead, so
    ``dist[f]`` becomes the distance from cell ``f`` to the end side.  The two
    arrays together (start + end) give the connection cost through each cell:
    ``dStart[f] + dEnd[f]`` is roughly the min empty cells needed to connect
    if the path goes through ``f``.
    """
    n = size * size
    flat = idx["flat"]
    own = red if player == RED else blue
    opp = blue if player == RED else red

    own_b = 0
    opp_b = 0
    for f in range(n):
        b = flat[f]
        if (own >> b) & 1:
            own_b |= 1 << f
        elif (opp >> b) & 1:
            opp_b |= 1 << f

    dist = bytearray([255]) * n
    dq = deque()
    if player == RED:
        if from_end:
            seeds = [(size - 1) * size + c for c in range(size)]
        else:
            seeds = [c for c in range(size)]
    else:
        if from_end:
            seeds = [r * size + (size - 1) for r in range(size)]
        else:
            seeds = [r * size for r in range(size)]
    for f in seeds:
        if (opp_b >> f) & 1:
            continue
        d = 0 if (own_b >> f) & 1 else 1
        dist[f] = d
        (dq.appendleft if d == 0 else dq.append)(f)

    while dq:
        f = dq.popleft()
        d = dist[f]
        for g in nbs[f]:
            if (opp_b >> g) & 1:
                continue
            nd = d + (0 if (own_b >> g) & 1 else 1)
            if nd < dist[g]:
                dist[g] = nd
                (dq.appendleft if nd == d else dq.append)(g)
    return dist


def race_value(state, player, scale=4.0, nbs=None):
    """tanh((opp_distance - my_distance) / scale) from ``player``'s view."""
    mine = dist_to_win(state, player, nbs)
    theirs = dist_to_win(state, BLUE if player == RED else RED, nbs)
    # one side already sealed off  -> the game is over
    if mine >= INF and theirs >= INF:
        return 0.0
    if theirs >= INF:
        return 1.0
    if mine >= INF:
        return -1.0
    return math.tanh((theirs - mine) / scale)


if __name__ == "__main__":
    import random

    rng = random.Random(0)
    s = HexState(11)
    for _ in range(30):
        lm = s.legal_moves()
        s.play(rng.choice(lm))
    nbs = neighbours(11)
    t0 = time.perf_counter()
    N = 400
    for _ in range(N):
        v = race_value(s, s.player, nbs=nbs)
    dt = (time.perf_counter() - t0) / N
    print(f"race_value: {dt * 1e3:.3f} ms  (value={v:+.3f})")

    s2 = HexState(5)
    for r in range(5):
        s2.player = RED
        s2.play(r * 5 + 2)
    print("connected RED value:", round(race_value(s2, RED), 3),
          "dRED", dist_to_win(s2, RED), "dBLUE", dist_to_win(s2, BLUE))

    # cross-check against the slow reference in opponents.py
    import random as _r
    import opponents
    ok = True
    for trial in range(20):
        st = HexState(7)
        rr = _r.Random(trial)
        for _ in range(trial * 3 % 12):
            lm = st.legal_moves()
            st.play(rr.choice(lm))
        for pl in (RED, BLUE):
            a = dist_to_win(st, pl)
            b = opponents.shortest_connection(st, pl)
            a2 = 1e9 if a >= INF else a
            if abs(a2 - b) > 1e-6:
                ok = False
                print("MISMATCH", trial, pl, a, b)
    print("cross-check vs opponents.shortest_connection:", "OK" if ok else "FAIL")
