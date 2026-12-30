"""Local opponent pool.

Everything here takes a :class:`hex_rules.HexState` and returns a flat
action index, so matches can be played in-process (thousands of times
faster than spawning the socket-based course agents).

Pool members
------------
Random          - uniform random legal move (== agents/DefaultAgents/NaiveAgent
                  and == agents/Group888/BestAgent, which are both random)
BridgeGreedy    - bridge / blocking heuristics, a decent club-level player
DijkstraGreedy  - one-ply greedy on "shortest connection distance"
                  (same family of features as the Group6 AlphaBeta eval)
AlphaBetaOpponent - the course project's own Group6 AlphaBeta agent driven
                  in-process (depth 3 + Dijkstra + virtual connections)
"""

import contextlib
import heapq
import random
from typing import Optional

import numpy as np

from hex_rules import HexState, RED, BLUE, EMPTY


# ---------------------------------------------------------------------- #
class Opponent:
    name = "base"

    def select(self, state: HexState, rng) -> int:
        raise NotImplementedError

    def reset(self, colour: int):
        pass


class RandomOpponent(Opponent):
    """Uniform random - identical in strength to NaiveAgent / Group888."""

    name = "random"

    def select(self, state: HexState, rng) -> int:
        lm = state.legal_moves()
        return lm[int(rng.integers(len(lm)))]


# ---------------------------------------------------------------------- #
def _neighbours(r, c, size):
    for dr, dc in ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < size and 0 <= nc < size:
            yield nr, nc


def shortest_connection(state: HexState, player: int) -> float:
    """Dijkstra cost of connecting the player's two sides.

    Cost 0 through own stones, 1 through empty cells, opponent stones are
    very expensive (they can still be "jumped" but are heavily penalised).
    """
    size = state.size
    INF = 1e9
    dist = {}
    pq = []
    if player == RED:
        for c in range(size):
            cell = (0, c)
            if (state.blue >> state._idx["flat"][0 * size + c]) & 1:
                d0 = 40.0
            elif (state.red >> state._idx["flat"][0 * size + c]) & 1:
                d0 = 0.0
            else:
                d0 = 1.0
            dist[cell] = d0
            heapq.heappush(pq, (d0, cell))
        targets = [(size - 1, c) for c in range(size)]
    else:
        for r in range(size):
            cell = (r, 0)
            if (state.red >> state._idx["flat"][r * size + 0]) & 1:
                d0 = 40.0
            elif (state.blue >> state._idx["flat"][r * size + 0]) & 1:
                d0 = 0.0
            else:
                d0 = 1.0
            dist[cell] = d0
            heapq.heappush(pq, (d0, cell))
        targets = [(r, size - 1) for r in range(size)]

    flat = state._idx["flat"]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist.get((r, c), INF):
            continue
        for nr, nc in _neighbours(r, c, size):
            b = flat[nr * size + nc]
            if (state.red >> b) & 1:
                w = 0.0 if player == RED else 40.0
            elif (state.blue >> b) & 1:
                w = 0.0 if player == BLUE else 40.0
            else:
                w = 1.0
            nd = d + w
            if nd < dist.get((nr, nc), INF):
                dist[(nr, nc)] = nd
                heapq.heappush(pq, (nd, (nr, nc)))
    return min(dist.get(t, 400.0) for t in targets)


class DijkstraGreedy(Opponent):
    """Pick the move that most improves our connection / hurts theirs."""

    name = "dijkstra"

    def __init__(self, sample_top: int = 1, noise: float = 0.0):
        self.sample_top = sample_top      # 1 = pure greedy
        self.noise = noise

    def select(self, state: HexState, rng) -> int:
        me = state.player
        op = BLUE if me == RED else RED
        lm = state.legal_moves()
        if len(lm) == 1:
            return lm[0]
        if self.noise > 0.0 and rng.random() < self.noise:
            # deliberately weakened: a random legal move instead of the
            # greedy one.  Gives PPO a smooth difficulty ladder.
            return int(lm[int(rng.integers(len(lm)))])
        base_me = shortest_connection(state, me)
        base_op = shortest_connection(state, op)
        scored = []
        for a in lm:
            s2 = state.copy()
            s2.player = me
            s2.play(a)
            new_me = shortest_connection(s2, me)
            s2.player = op
            new_op = shortest_connection(s2, op)
            # lower own distance is better; raising opponent's distance is good
            score = (base_me - new_me) * 2.0 + (new_op - base_op) * 1.0
            scored.append((score, a))
        scored.sort(reverse=True)
        k = max(1, min(self.sample_top, len(scored)))
        if k == 1:
            return scored[0][1]
        top = scored[:k]
        total = sum(s for s, _ in top)
        r = rng.random() * total
        acc = 0.0
        for s, a in top:
            acc += s
            if r <= acc:
                return a
        return top[-1][1]


class BridgeGreedy(Opponent):
    """Cheap but non-trivial: bridges, blocks and edge proximity."""

    name = "bridge"

    def __init__(self, randomness: float = 0.15):
        self.randomness = randomness

    def select(self, state: HexState, rng) -> int:
        me = state.player
        op = BLUE if me == RED else RED
        lm = state.legal_moves()
        if not lm:
            return -1
        if rng.random() < self.randomness:
            return lm[int(rng.integers(len(lm)))]
        size = state.size
        flat = state._idx["flat"]
        my_bit = state.red if me == RED else state.blue
        op_bit = state.blue if me == RED else state.red
        bridges = set()
        for r in range(size):
            for c in range(size):
                if not (my_bit >> flat[r * size + c]) & 1:
                    continue
                for dr, dc in ((-2, 1), (-1, -1), (-1, 2), (1, -2), (1, 1), (2, -1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < size and 0 <= nc < size and \
                       (my_bit >> flat[nr * size + nc]) & 1:
                        a, b_ = BRIDGE_GAP[(dr, dc)]
                        for cell in (a, b_):
                            gr, gc = r + cell[0], c + cell[1]
                            if 0 <= gr < size and 0 <= gc < size:
                                idx = gr * size + gc
                                if not (state.occ >> flat[idx]) & 1:
                                    bridges.add(idx)
        best, best_score = None, -1e18
        for a in lm:
            r, c = divmod(a, size)
            if me == RED:                      # wants to span rows
                edge_score = -min(r, size - 1 - r)
            else:                              # wants to span columns
                edge_score = -min(c, size - 1 - c)
            score = 0.0
            if a in bridges:
                score += 3.0
            # adjacency to own stones
            own_nb = 0
            op_nb = 0
            for nr, nc in _neighbours(r, c, size):
                b = flat[nr * size + nc]
                if (my_bit >> b) & 1:
                    own_nb += 1
                elif (op_bit >> b) & 1:
                    op_nb += 1
            score += 0.5 * own_nb + 0.4 * op_nb + 0.15 * edge_score
            if score > best_score:
                best_score, best = score, a
        return best if best is not None else lm[0]


# bridge geometry: (dr, dc) -> the two empty cells that complete the bridge
BRIDGE_GAP = {
    (-2, 1): [(-1, 0), (-1, 1)],
    (-1, -1): [(0, -1), (-1, 0)],
    (-1, 2): [(-1, 1), (0, 1)],
    (1, -2): [(0, -1), (1, -1)],
    (1, 1): [(0, 1), (1, 0)],
    (2, -1): [(1, -1), (1, 0)],
}


# ---------------------------------------------------------------------- #
class _FakeSocket:
    """Captures the move the course agent would have sent over the wire."""

    def __init__(self, *a, **k):
        self.sent = None

    def connect(self, *a, **k):
        pass

    def sendall(self, data):
        self.sent = data.decode("utf-8").strip()

    def recv(self, *a, **k):
        return b""

    def close(self, *a, **k):
        pass


@contextlib.contextmanager
def _patched_socket():
    import socket as _sock
    orig = _sock.socket
    _sock.socket = _FakeSocket
    try:
        yield
    finally:
        _sock.socket = orig


class AlphaBetaOpponent(Opponent):
    """Drives agents/Group6/AlphaBetaAgent.py in-process (no sockets)."""

    name = "alphabeta"
    _mod = None

    def __init__(self, board_size: int = 11, depth: int = 3):
        self.board_size = board_size
        self.depth = depth
        self.agent = None
        self._build()

    # -- module loading (patched socket so the agent never touches network) --
    @classmethod
    def _load_module(cls):
        if cls._mod is not None:
            return cls._mod
        import importlib.util
        import os
        import socket as _socket

        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "..", "agents", "Group6", "AlphaBetaAgent.py")
        spec = importlib.util.spec_from_file_location(
            "group6_ab_agent", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls._mod = mod
        return mod

    def _build(self):
        mod = self._load_module()
        with _patched_socket():
            ag = mod.ABAgent(self.board_size)
        ag.depth = self.depth
        ag.board = np.full((self.board_size, self.board_size), '0', dtype='<U1')
        ag.colour = 'R'
        ag.my_moves = []
        ag.opp_moves = []
        ag.my_virtual_connections = {}
        ag.opp_virtual_connections = {}
        ag.opening_moves = ag.get_virtual_neighbours(
            self.board_size // 2, self.board_size // 2)
        ag.inf_board = np.full((self.board_size, self.board_size),
                               ag.INFINITY, dtype=float)
        ag.turn_count = 0
        self.agent = ag

    def reset(self, colour: int):
        self._build()
        self.agent.colour = 'R' if colour == RED else 'B'

    def _sync_board(self, state: HexState):
        g = state.to_char_grid()
        self.agent.board = g.astype('<U1')

    def select(self, state: HexState, rng) -> int:
        ag = self.agent
        ag.colour = 'R' if state.player == RED else 'B'
        self._sync_board(state)
        ag.my_moves = [m for m in self._moves_of(state, state.player)]
        ag.opp_moves = [m for m in self._moves_of(state, None)]
        ag.s.sent = None
        try:
            ag.make_move()
        except Exception:
            lm = state.legal_moves()
            return lm[int(rng.integers(len(lm)))]
        sent = ag.s.sent
        if sent is None or sent.upper() == "SWAP":
            lm = state.legal_moves()
            return lm[int(rng.integers(len(lm)))]
        try:
            r, c = sent.split(",")
            return int(r) * self.board_size + int(c)
        except Exception:
            lm = state.legal_moves()
            return lm[int(rng.integers(len(lm)))]

    @staticmethod
    def _moves_of(state: HexState, player: Optional[int]):
        size = state.size
        flat = state._idx["flat"]
        out = []
        for f in range(size * size):
            b = flat[f]
            if (state.red >> b) & 1:
                if player == RED:
                    out.append(f)
            elif (state.blue >> b) & 1:
                if player == BLUE:
                    out.append(f)
        return out


def build_pool(size: int = 11, include_alphabeta: bool = True) -> dict:
    pool = {
        "random": RandomOpponent(),
        "bridge": BridgeGreedy(),
        "dijkstra30": DijkstraGreedy(noise=0.70),
        "dijkstra60": DijkstraGreedy(noise=0.40),
        "dijkstra85": DijkstraGreedy(noise=0.15),
        "dijkstra": DijkstraGreedy(noise=0.0),
    }
    if include_alphabeta:
        try:
            pool["alphabeta"] = AlphaBetaOpponent(size)
        except Exception as e:  # pragma: no cover
            print(f"[warn] could not load AlphaBeta opponent: {e}")
    return pool


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    size = 11
    import itertools
    results = {}
    pool = build_pool(size)
    names = list(pool)
    for a, b in itertools.combinations(names, 2):
        wins = {a: 0, b: 0}
        for game in range(6):
            for first in (0, 1):
                st = HexState(size)
                mapping = {0: a, 1: b} if first == 0 else {0: b, 1: a}
                while not st.is_terminal():
                    cur = mapping[0] if st.player == RED else mapping[1]
                    act = pool[cur].select(st, rng)
                    if act < 0:
                        break
                    st.play(act)
                w = st.winner
                if w is None:
                    continue
                winner_name = mapping[0] if w == RED else mapping[1]
                wins[winner_name] += 1
        print(f"{a:>10s} vs {b:<10s} {wins[a]}-{wins[b]}")
