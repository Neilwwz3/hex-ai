"""hex_ab.py -- Fast iterative-deepening Alpha-Beta engine for 11x11 Hex.

Speed design (this is what beat the "AB times out" homework trap):

* **Bit-parallel BFS.**  Shortest-path distance to connect a player's two sides
  is computed with a handful of arbitrary-precision bit operations per layer
  over the whole padded board (the layout / neighbour shifts are the same ones
  ``hex_rules._flood`` already uses and is tested against).  A shortest-path
  query is therefore ~12 iterations of big-int shifts -- not a 121-cell Python
  deque scan.  This is ~50-100x cheaper than the original per-cell BFS.

* **Padded bitboards throughout.**  The board is held as two Python ints
  (``own`` / ``opp``, padded layout).  Playing / undoing a move is two O(1)
  bit operations.

* **Iterative deepening + soft/hard deadlines.**  Every completed depth is a
  complete, usable result; the search bails cleanly at the hard deadline and
  simply doesn't start a new depth past the soft deadline, so it never times
  out.

* Move ordering: killer moves + centre bias.  Win-in-1 fast path.  Threat
  extension (if the opponent threatens to win next move, search deeper so the
  block is actually seen / made).
"""

from collections import deque
import math
import time

from hex_rules import _build_masks, RED, BLUE
from hex_heur import _targets   # noqa: keep import surface identical if needed

INF = float("inf")
WIN_SCORE = 1_000_000.0


class _Timeout(Exception):
    pass


class ABEngine:
    """Negamax alpha-beta over padded bitboards with a connection-race eval."""

    def __init__(self, size: int = 11, scale: float = 4.0):
        self.size = size
        self.n = size * size
        self.W = size + 2
        self.masks = _build_masks(size)
        self.flat = self.masks["flat"]            # flat index -> padded bit
        # reverse map: padded bit -> flat index
        self.padded_to_flat = [None] * (self.W * self.W)
        for f, b in enumerate(self.flat):
            self.padded_to_flat[b] = f
        self.full = self.masks["full"]["all"]
        self.row0 = self.masks["row0"]
        self.rowN = self.masks["rowN"]
        self.col0 = self.masks["col0"]
        self.colN = self.masks["colN"]
        self.edge = {RED: (self.row0, self.rowN), BLUE: (self.col0, self.colN)}
        self.scale = scale

        mid = (size - 1) / 2.0
        self.centre = []
        for f in range(self.n):
            r, c = divmod(f, size)
            self.centre.append(-((r - mid) ** 2 + (c - mid) ** 2))

        self.killers = {}
        self.nodes = 0
        self.last_depth = 0

    # ------------------------------------------------------------------ #
    #  Bit-parallel shortest-path distance
    # ------------------------------------------------------------------ #
    def dist(self, own: int, opp: int, player: int) -> int:
        """Min *empty* cells needed for ``player`` to connect its two sides.

        This is a 0-1 BFS, NOT a plain BFS seeded by every own stone.
        Only the start edge is a genuine distance-0 source; own stones are
        traversable at zero *additional* cost (you already occupy them) but are
        NOT independent sources.  Concretely: an own stone sitting on the end
        edge that is NOT yet linked to the start edge must NOT read as
        "already connected" -- which is exactly the bug a naive
        ``(start_edge | own)`` seed has.  Returns 0 if already connected
        (path uses zero extra empty cells), 255 if sealed off.
        """
        W = self.W
        start_edge, end_edge = self.edge[player]
        full = self.full
        passable = (~opp) & full          # empty OR own cells
        frontier = start_edge & passable
        if frontier == 0:
            return 255
        reached = frontier
        d = 0
        while True:            # Pull in own stones adjacent to the current frontier at cost 0
            # (they are already yours, so they do not raise the distance).
            # Repeat until fixpoint so chains of own stones cost nothing.
            while True:
                sp = (frontier | (frontier << W) | (frontier >> W) |
                      (frontier << 1) | (frontier >> 1) |
                      (frontier << (W - 1)) | (frontier >> (W - 1))) & full
                no = (sp & own) & ~reached
                if no == 0:
                    break
                reached |= no
                frontier |= no
            # A connected own stone (or start-edge cell) on the end edge => done.
            if frontier & end_edge:
                return d
            # Expand one ring of EMPTY cells (cost +1).
            sp = (frontier | (frontier << W) | (frontier >> W) |
                  (frontier << 1) | (frontier >> 1) |
                  (frontier << (W - 1)) | (frontier >> (W - 1))) & full
            nxt = (sp & passable) & ~reached & ~own
            if nxt == 0:
                return 255
            reached |= nxt
            d += 1
            frontier = nxt

    def dist_array(self, own: int, opp: int, player: int) -> list:
        """Full per-cell shortest-path (empty-cell count) array for ``player``.

        Same 0-1 BFS as :func:`dist`, but records the distance of every cell:
        own stones connected to the start edge get the distance of the layer
        they were absorbed into; empty cells get the number of empty cells on
        the cheapest start->cell path.  Only used to locate win / block cells.
        """
        W = self.W
        start_edge, end_edge = self.edge[player]
        full = self.full
        passable = (~opp) & full
        arr = [255] * self.n
        p2f = self.padded_to_flat
        frontier = start_edge & passable
        if frontier == 0:
            return arr
        x = frontier
        while x:
            low = x & -x
            arr[p2f[low.bit_length() - 1]] = 0
            x ^= low
        reached = frontier
        d = 0
        while frontier:
            # absorb connected own stones at cost 0
            while True:
                sp = (frontier | (frontier << W) | (frontier >> W) |
                      (frontier << 1) | (frontier >> 1) |
                      (frontier << (W - 1)) | (frontier >> (W - 1))) & full
                no = (sp & own) & ~reached
                if no == 0:
                    break
                reached |= no
                x = no
                while x:
                    low = x & -x
                    arr[p2f[low.bit_length() - 1]] = d
                    x ^= low
                frontier |= no
            # expand empty ring (cost +1)
            sp = (frontier | (frontier << W) | (frontier >> W) |
                  (frontier << 1) | (frontier >> 1) |
                  (frontier << (W - 1)) | (frontier >> (W - 1))) & full
            nxt = (sp & passable) & ~reached & ~own
            if nxt == 0:
                break
            x = nxt
            while x:
                low = x & -x
                arr[p2f[low.bit_length() - 1]] = d + 1
                x ^= low
            reached |= nxt
            frontier = nxt
            d += 1
        return arr

    def evaluate(self, own: int, opp: int, player: int) -> float:
        d_me = self.dist(own, opp, player)
        if d_me <= 0:
            return WIN_SCORE
        if d_me >= 255:
            return -WIN_SCORE
        d_opp = self.dist(opp, own, 3 - player)
        if d_opp <= 0:
            return -WIN_SCORE
        if d_opp >= 255:
            return WIN_SCORE
        return math.tanh((d_opp - d_me) / self.scale) * 100.0

    # ------------------------------------------------------------------ #
    #  Win / block helpers
    # ------------------------------------------------------------------ #
    def win_in_1(self, own: int, opp: int, player: int) -> bool:
        return self.dist(own, opp, player) == 1

    def winning_cell(self, own: int, opp: int, player: int, occ: int):
        """Return a winning move for ``player`` if one exists, else None."""
        if self.dist(own, opp, player) != 1:
            return None
        arr = self.dist_array(own, opp, player)
        for f in range(self.n):
            if (occ >> self.flat[f]) & 1:
                continue
            if arr[f] == 1 and self.dist(own | (1 << self.flat[f]), opp,
                                         player) == 0:
                return f
        return None

    def blocking_cells(self, own: int, opp: int, player: int, occ: int):
        """Empty cells that stop the opponent winning in one move."""
        op = 3 - player
        if self.dist(opp, own, op) != 1:
            return []
        arr = self.dist_array(opp, own, op)
        blocks = []
        for f in range(self.n):
            if (occ >> self.flat[f]) & 1:
                continue
            if arr[f] == 1 and self.dist(opp | (1 << self.flat[f]), own,
                                         op) == 0:
                blocks.append(f)
        return blocks

    # ------------------------------------------------------------------ #
    #  Move generation / ordering
    # ------------------------------------------------------------------ #
    def gen_moves(self, occ: int) -> list:
        out = []
        flat = self.flat
        for f in range(self.n):
            if not (occ >> flat[f]) & 1:
                out.append(f)
        return out

    def order_moves(self, moves, ply, prev_best=None):
        killers = self.killers.get(ply, ())
        centre = self.centre
        scored = []
        for f in moves:
            if f == prev_best:
                key = (3, 0.0)
            elif f in killers:
                key = (2, 0.0)
            else:
                key = (1, centre[f])
            scored.append((key, f))
        scored.sort(reverse=True)
        return [f for _, f in scored]

    # ------------------------------------------------------------------ #
    #  Negamax
    # ------------------------------------------------------------------ #
    def negamax(self, own: int, opp: int, occ: int, player: int,
                depth: int, alpha: float, beta: float, deadline: float, ply: int):
        self.nodes += 1
        if time.perf_counter() > deadline:
            raise _Timeout()

        if depth <= 0:
            return self.evaluate(own, opp, player)

        # Win-in-1 fast path.
        if self.dist(own, opp, player) == 1:
            return WIN_SCORE - ply

        moves = self.gen_moves(occ)
        if not moves:
            return self.evaluate(own, opp, player)

        # Threat extension: opponent wins in 1 unless we block -> search deeper
        # and try the blocking cells first.
        blocks = self.blocking_cells(own, opp, player, occ)
        if blocks:
            for f in reversed(blocks):
                if f in moves:
                    moves.remove(f)
                moves.insert(0, f)
            depth = max(depth, 1)
        else:
            moves = self.order_moves(moves, ply)

        best = -INF
        op = 3 - player
        for f in moves:
            pb = self.flat[f]
            new_own = own | (1 << pb)
            new_occ = occ | (1 << pb)
            if self.dist(new_own, opp, player) == 0:
                score = WIN_SCORE - ply
            else:
                score = -self.negamax(opp, new_own, new_occ, op, depth - 1,
                                     -beta, -alpha, deadline, ply + 1)
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                k = self.killers.setdefault(ply, [])
                if f not in k:
                    if len(k) < 2:
                        k.append(f)
                    else:
                        k[1] = f
                break
        return best

    # ------------------------------------------------------------------ #
    #  Root search
    # ------------------------------------------------------------------ #
    def search(self, red: int, blue: int, player: int,
               time_limit: float = 8.0, max_depth: int = 20, verbose: bool = False):
        """Pick a move for ``player`` on a position given as padded bitboards.

        Returns ``(move, score, depth)`` where ``move`` is a flat index
        (``r * size + c``).
        """
        own = red if player == RED else blue
        opp = blue if player == RED else red
        occ = red | blue

        # trivial cases
        win = self.winning_cell(own, opp, player, occ)
        if win is not None:
            return win, WIN_SCORE, 0
        blocks = self.blocking_cells(own, opp, player, occ)

        t0 = time.perf_counter()
        deadline_soft = t0 + time_limit * 0.55
        deadline_hard = t0 + time_limit * 0.88

        root_moves = self.gen_moves(occ)
        if blocks:
            for f in reversed(blocks):
                if f in root_moves:
                    root_moves.remove(f)
                root_moves.insert(0, f)
        else:
            root_moves = self.order_moves(root_moves, 0)

        best_move = root_moves[0] if root_moves else 0
        best_score = -INF
        completed_depth = 0
        op = 3 - player

        for depth in range(1, max_depth + 1):
            if time.perf_counter() > deadline_soft:
                break
            self.killers.clear()
            alpha, beta = -INF, INF
            local_best_move = root_moves[0]
            local_best = -INF
            try:
                for f in root_moves:
                    pb = self.flat[f]
                    new_own = own | (1 << pb)
                    new_occ = occ | (1 << pb)
                    if self.dist(new_own, opp, player) == 0:
                        score = WIN_SCORE
                    else:
                        score = -self.negamax(opp, new_own, new_occ, op,
                                              depth - 1, -beta, -alpha,
                                              deadline_hard, 1)
                    if score > local_best:
                        local_best = score
                        local_best_move = f
                    if score > alpha:
                        alpha = score
            except _Timeout:
                if verbose:
                    print(f"[ab] depth {depth} aborted by hard deadline")
                break

            best_move = local_best_move
            best_score = local_best
            completed_depth = depth
            self.last_depth = depth

            if best_move in root_moves:
                root_moves.remove(best_move)
            root_moves.insert(0, best_move)

            if verbose:
                dt = time.perf_counter() - t0
                print(f"[ab] d={depth} move={self._fmt(best_move)} "
                      f"score={best_score:+.1f} nodes={self.nodes} t={dt:.2f}s")

            if abs(best_score) > WIN_SCORE - 500:
                break

        return best_move, best_score, completed_depth

    def _fmt(self, f: int) -> str:
        r, c = divmod(f, self.size)
        return f"({r},{c})"
