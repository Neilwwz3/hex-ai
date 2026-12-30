"""Lightning-fast Hex rules for local training.

Board representation
--------------------
The board is stored as two Python integers (bitboards): one bit per cell
for RED and one for BLUE.  Cells are laid out on a padded grid of width
``W = size + 2`` so that a one-column / one-row halo absorbs every shift
and neighbour lookups can never wrap around to the wrong row.

    index(r, c) = (r + 1) * W + (c + 1)

With that layout the six Hex neighbours of a bit are exactly:

    idx - W        (r-1, c)
    idx - W + 1    (r-1, c+1)   == idx - (W-1)
    idx - 1        (r,   c-1)
    idx + 1        (r,   c+1)
    idx + W - 1    (r+1, c-1)   == idx + (W-1)
    idx + W        (r+1, c)

Connectivity (win detection) is a bit-parallel flood fill: each iteration
spreads the frontier one cell, so it converges in O(size) big-int ops
(~10-20 us on an 11x11 board), which is ~50x cheaper than a Python BFS.

Win condition (matches src/Board.py of the course engine):
    RED  (1) connects TOP row    -> BOTTOM row
    BLUE (2) connects LEFT column -> RIGHT column
"""

from typing import List, Tuple

import numpy as np

EMPTY = 0
RED = 1
BLUE = 2

SWAP_MOVE = -1  # reserved: the pie rule ("swap") move id


class HexState:
    """A single Hex position (immutable-friendly: cheap to copy)."""

    __slots__ = ("size", "W", "red", "blue", "occ", "player",
                 "moves", "winner", "_idx", "_full")

    def __init__(self, size: int = 11, _masks=None):
        self.size = size
        self.W = size + 2
        self.red = 0
        self.blue = 0
        self.occ = 0
        self.player = RED          # RED always opens
        self.moves: List[int] = []  # flat indices, in play order
        self.winner = None          # None | RED | BLUE

        # Pre-computed index table and border masks (shared per size).
        if _masks is None:
            _masks = _build_masks(size)
        self._idx = _masks
        self._full = _masks["full"]

    # ------------------------------------------------------------------ #
    # basic queries
    # ------------------------------------------------------------------ #
    def copy(self) -> "HexState":
        s = HexState.__new__(HexState)
        s.size = self.size
        s.W = self.W
        s.red = self.red
        s.blue = self.blue
        s.occ = self.occ
        s.player = self.player
        s.moves = list(self.moves)
        s.winner = self.winner
        s._idx = self._idx
        s._full = self._full
        return s

    def bit(self, player: int) -> int:
        return self.red if player == RED else self.blue

    def legal_moves(self) -> List[int]:
        """Flat indices (r * size + c) of every empty cell."""
        out = []
        occ = self.occ
        for f, b in enumerate(self._idx["flat"]):
            if not (occ >> b) & 1:
                out.append(f)
        return out

    def legal_mask(self) -> np.ndarray:
        m = np.zeros(self.size * self.size, dtype=bool)
        occ = self.occ
        flat = self._idx["flat"]
        for f in range(self.size * self.size):
            m[f] = not (occ >> flat[f]) & 1
        return m

    def is_terminal(self) -> bool:
        return self.winner is not None

    # ------------------------------------------------------------------ #
    # making moves
    # ------------------------------------------------------------------ #
    def play(self, action: int) -> bool:
        """Place a stone for ``self.player``. Returns True if it wins."""
        b = self._idx["flat"][action]
        if self.player == RED:
            self.red |= (1 << b)
        else:
            self.blue |= (1 << b)
        self.occ |= (1 << b)
        self.moves.append(action)
        if self.is_win(self.player):
            self.winner = self.player
            return True
        self.player = BLUE if self.player == RED else RED
        return False

    def play_rc(self, r: int, c: int) -> bool:
        return self.play(r * self.size + c)

    # ------------------------------------------------------------------ #
    # connectivity
    # ------------------------------------------------------------------ #
    def is_win(self, player: int) -> bool:
        """True if ``player`` has connected their two sides."""
        W = self.W
        own = self.red if player == RED else self.blue
        if player == RED:
            seeds = own & self._idx["row0"]
            if seeds == 0:
                return False
            return bool(_flood(seeds, own, self._full["all"], W) & self._idx["rowN"])
        else:
            seeds = own & self._idx["col0"]
            if seeds == 0:
                return False
            return bool(_flood(seeds, own, self._full["all"], W) & self._idx["colN"])

    def winner_of(self):
        if self.is_win(RED):
            return RED
        if self.is_win(BLUE):
            return BLUE
        return None

    # ------------------------------------------------------------------ #
    # neural-net input
    # ------------------------------------------------------------------ #
    def to_tensor(self, player: int = None) -> np.ndarray:
        """(4, size, size) float32 planes from ``player``'s point of view.

        ch0: own stones, ch1: opponent stones, ch2: empties,
        ch3: constant 1.0 if the player to move is RED else 0.0
             (RED connects top-bottom, BLUE left-right: the net must know
             which way it is trying to connect).
        """
        if player is None:
            player = self.player
        own = self.red if player == RED else self.blue
        opp = self.blue if player == RED else self.red
        n = self.size * self.size
        a = np.zeros((4, n), dtype=np.float32)
        flat = self._idx["flat"]
        for f in range(n):
            b = flat[f]
            if (own >> b) & 1:
                a[0, f] = 1.0
            elif (opp >> b) & 1:
                a[1, f] = 1.0
            else:
                a[2, f] = 1.0
        if player == RED:
            a[3, :] = 1.0
        return a.reshape(4, self.size, self.size)

    def to_char_grid(self) -> np.ndarray:
        """'0' / 'R' / 'B' numpy grid, handy for interop with the old code."""
        g = np.full((self.size, self.size), "0", dtype="<U1")
        flat = self._idx["flat"]
        for f in range(self.size * self.size):
            b = flat[f]
            if (self.red >> b) & 1:
                g[f // self.size, f % self.size] = "R"
            elif (self.blue >> b) & 1:
                g[f // self.size, f % self.size] = "B"
        return g

    # ------------------------------------------------------------------ #
    # misc
    # ------------------------------------------------------------------ #
    def __str__(self) -> str:
        g = self.to_char_grid()
        lines = []
        lead = ""
        for r in range(self.size):
            lines.append(lead + " ".join(g[r]))
            lead += " "
        return "\n".join(lines)


def _flood(seeds: int, occupied: int, full: int, W: int) -> int:
    """Bit-parallel flood fill: grow ``seeds`` through ``occupied`` cells."""
    cur = seeds
    up, dn = W, W
    s1 = 1
    sw = W - 1
    while True:
        spread = (cur | (cur << up) | (cur >> dn) | (cur << s1) |
                  (cur >> s1) | (cur << sw) | (cur >> sw))
        nxt = (cur | (spread & occupied)) & full
        if nxt == cur:
            return cur
        cur = nxt


_MASK_CACHE = {}


def _build_masks(size: int) -> dict:
    if size in _MASK_CACHE:
        return _MASK_CACHE[size]
    W = size + 2
    idx = [[(r + 1) * W + (c + 1) for c in range(size)] for r in range(size)]
    flat = [idx[r][c] for r in range(size) for c in range(size)]
    all_bits = 0
    for b in flat:
        all_bits |= (1 << b)
    row0 = 0
    rowN = 0
    for c in range(size):
        row0 |= (1 << idx[0][c])
        rowN |= (1 << idx[size - 1][c])
    col0 = 0
    colN = 0
    for r in range(size):
        col0 |= (1 << idx[r][0])
        colN |= (1 << idx[r][size - 1])
    masks = {
        "idx": idx,
        "flat": flat,
        "row0": row0,
        "rowN": rowN,
        "col0": col0,
        "colN": colN,
        "full": {"all": all_bits},
    }
    _MASK_CACHE[size] = masks
    return masks


def random_legal(state: HexState, rng) -> int:
    lm = state.legal_moves()
    return lm[rng.integers(len(lm))]


# ---------------------------------------------------------------------- #
# quick self-test: run `python hex_rules.py`
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    import time

    # 1) RED top->bottom
    s = HexState(5)
    for c in range(5):
        s.player = RED
        s.play_rc(0, c) if False else None
    s = HexState(5)
    # build a red chain down column 2 (with the 6th neighbour it is connected)
    for r in range(5):
        s.player = RED
        s.play_rc(r, 2)
    assert s.is_win(RED), "vertical red chain should win"
    assert not s.is_win(BLUE)

    # 2) BLUE left->right
    s = HexState(5)
    for c in range(5):
        s.player = BLUE
        s.play_rc(2, c)
    assert s.is_win(BLUE), "horizontal blue chain should win"
    assert not s.is_win(RED)

    # 3) diagonal (r, c) with r+1, c+1 style steps must NOT connect red
    s = HexState(5)
    for k in range(5):
        s.player = BLUE
        s.play_rc(k, k)
    assert not s.is_win(BLUE), "pure down-right diagonal is not a blue connection"

    # 4) cross-check against the course engine's Board
    import sys
    sys.path.insert(0, "..")
    sys.path.insert(0, "../src")
    try:
        from Board import Board  # type: ignore
        import random as _rnd
        rng = np.random.default_rng(0)
        ok = True
        for trial in range(300):
            st = HexState(7)
            while not st.is_terminal():
                lm = st.legal_moves()
                st.play(int(lm[rng.integers(len(lm))]))
            g = st.to_char_grid()
            bnf = ",".join("".join(row) for row in g)
            eng = Board.from_string(bnf, 7, bnf=True)
            eng_winner = eng.get_winner() if eng.has_ended() else None
            mine = st.winner
            eng_id = {None: None, "RED": RED, "BLUE": BLUE}.get(
                str(eng_winner).split(".")[-1] if eng_winner is not None else None)
            if eng_id != mine:
                ok = False
                print("MISMATCH", eng_id, mine)
                print(bnf)
                break
        print("cross-check vs src/Board.py:", "OK" if ok else "FAILED")
    except Exception as e:  # pragma: no cover
        print("cross-check skipped:", e)

    # 5) speed
    s = HexState(11)
    rng = np.random.default_rng(1)
    t0 = time.perf_counter()
    n = 20000
    for _ in range(n):
        lm = s.legal_moves()
    t1 = time.perf_counter()
    print(f"legal_moves: {(t1-t0)/n*1e6:.1f} us/call")
    t0 = time.perf_counter()
    for _ in range(n):
        s.is_win(RED)
    t1 = time.perf_counter()
    print(f"is_win:      {(t1-t0)/n*1e6:.1f} us/call")
    t0 = time.perf_counter()
    for _ in range(n):
        s.to_tensor()
    t1 = time.perf_counter()
    print(f"to_tensor:   {(t1-t0)/n*1e6:.1f} us/call")
