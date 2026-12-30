"""hex_ab.py -- Fast iterative-deepening Alpha-Beta engine for 11x11 Hex.

Design notes (what actually made this engine strong, and the traps avoided):

* **Bit-parallel 0-1 BFS.**  The connection distance (min *empty* cells still
  needed to join a player's two sides) is computed with big-int shifts over
  the whole padded board.  Own stones are traversable at zero extra cost; only
  the start edge is a genuine source.  A naive ``(start_edge | own)`` seed is
  WRONG: a lone own stone on the far edge that is not linked to the start edge
  would read as "already connected" (dist 0) and poison every evaluation.

* **Two-distance move ordering + progressive widening.**  Expanding all 121
  empty cells at every node makes depth-2 search impossible in Python.  For
  each cell f we compute ``d_me[f] + d_op[f]`` (both from one BFS each) and
  only search the K best cells, K shrinking with depth.  This is the classic
  Hex "two-distance" heuristic: cells that are cheap for BOTH sides to reach
  are the ones worth fighting over -- playing there advances our connection
  AND blocks the opponent's.

* **Non-saturating linear leaf score.**  ``tanh((d_op-d_me)/4)*100`` clamps
  almost every leaf to +/-100, so alpha-beta cannot discriminate and pruning
  collapses.  A linear score keeps the leaves spread out.

* **Iterative deepening with soft/hard deadlines.**  Every completed depth is
  a usable move; the search never overruns the clock.
"""

import multiprocessing as mp
import time

from hex_rules import _build_masks, _flood, RED, BLUE

INF = float("inf")
_MAX_PLY = 24                       # hard cap on search ply
WIN_SCORE = 1_000_000.0     # PROVEN win only (authoritative flood fill)
STRONG = 8_000.0            # strong heuristic optimism -- finite on purpose
SEALED = 900_000.0          # used when a side is completely cut off


class _Timeout(Exception):
    pass


class ABEngine:
    """Negamax alpha-beta over padded bitboards with a connection-race eval."""

    def __init__(self, size: int = 11, scale: float = 4.0,
                 topk_root: int = 24, topk_deep: int = 12):
        self.size = size
        self.n = size * size
        self.W = size + 2
        self.masks = _build_masks(size)
        self.flat = self.masks["flat"]
        self.padded_to_flat = [None] * (self.W * self.W)
        for f, b in enumerate(self.flat):
            self.padded_to_flat[b] = f
        self.full = self.masks["full"]["all"]
        self.edge = {
            RED: (self.masks["row0"], self.masks["rowN"]),
            BLUE: (self.masks["col0"], self.masks["colN"]),
        }
        self.scale = scale
        self.topk_root = topk_root
        self.topk_deep = topk_deep

        mid = (size - 1) / 2.0
        self.centre = [((f // size - mid) ** 2 + (f % size - mid) ** 2)
                       for f in range(self.n)]

        self.killers = {}
        self.nodes = 0
        self.max_ply = _MAX_PLY
        self.last_depth = 0
        self.last_nodes = 0

    def connected(self, own: int, player: int) -> bool:
        """AUTHORITATIVE win check (bit-parallel flood fill).

        ``dist()`` is a heuristic: it seeds the whole start edge for free, so
        it can report 0 for a position that is NOT actually connected.  Never
        use dist()==0 to decide the game is over -- that made the engine
        believe it had won from move 9 onwards and stop defending entirely.
        This is exactly the check used by HexState.is_win(), which has been
        cross-validated against the course engine's src/Board.py.
        """
        start_edge, end_edge = self.edge[player]
        seeds = own & start_edge
        if seeds == 0:
            return False
        reached = _flood(seeds, own, self.full, self.W)
        return bool(reached & end_edge)

    # ------------------------------------------------------------------ #
    #  Bit-parallel 0-1 BFS
    # ------------------------------------------------------------------ #
    @staticmethod
    def _spread(x: int, W: int, full: int) -> int:
        return ((x | (x << W) | (x >> W) |
                 (x << 1) | (x >> 1) |
                 (x << (W - 1)) | (x >> (W - 1))) & full)

    def dist(self, own: int, opp: int, player: int) -> int:
        """Min empty cells needed for ``player`` to connect its two sides.

        0-1 BFS: only the start edge is a distance-0 source; own stones are
        traversable at zero extra cost (not independent sources).  0 = already
        connected, 255 = sealed off.  Pure big-int ops.
        """
        W, full = self.W, self.full
        start_edge, end_edge = self.edge[player]
        passable = (~opp) & full
        frontier = start_edge & passable
        if frontier == 0:
            return 255
        reached = frontier
        d = 0
        while True:
            # absorb connected own stones at cost 0 (fixpoint for chains)
            while True:
                sp = self._spread(frontier, W, full)
                no = (sp & own) & ~reached
                if no == 0:
                    break
                reached |= no
                frontier |= no
            if frontier & end_edge:
                return d
            sp = self._spread(frontier, W, full)
            nxt = (sp & passable) & ~reached & ~own
            if nxt == 0:
                return 255
            reached |= nxt
            d += 1
            frontier = nxt

    def dist_array(self, own: int, opp: int, player: int,
                   from_end: bool = False) -> list:
        """Per-cell shortest-path (empty-cell count) array for ``player``.

        ``arr[f]`` = how many empty cells must be crossed to reach cell f
        starting from ``player``'s START edge (or END edge if ``from_end``).
        Seeding from both edges is what makes proper two-distance ordering
        possible: ``d_start[f] + d_end[f]`` is small exactly for cells lying
        on a shortest connecting path.
        """
        W, full = self.W, self.full
        start_edge, end_edge = self.edge[player]
        passable = (~opp) & full
        arr = [255] * self.n
        p2f = self.padded_to_flat
        frontier = (end_edge if from_end else start_edge) & passable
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
            while True:
                sp = self._spread(frontier, W, full)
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
            sp = self._spread(frontier, W, full)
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

    # ------------------------------------------------------------------ #
    #  Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, own: int, opp: int, player: int) -> float:
        """Non-saturating connection-race score from ``player``'s POV."""
        d_me = self.dist(own, opp, player)
        if d_me <= 0 and self.connected(own, player):
            return WIN_SCORE
        if d_me >= 255:
            return -SEALED
        d_opp = self.dist(opp, own, 3 - player)
        if d_opp <= 0 and self.connected(opp, 3 - player):
            return -WIN_SCORE
        if d_opp >= 255:
            return SEALED
        # Linear, NOT tanh: keeps leaf scores spread out so alpha-beta can cut.
        return (d_opp - d_me) * 25.0

    # ------------------------------------------------------------------ #
    #  Win / block helpers (used at the ROOT only -- too costly per node)
    # ------------------------------------------------------------------ #
    def winning_cell(self, own: int, opp: int, player: int, occ: int):
        """A move that wins immediately for ``player``, else None."""
        if self.dist(own, opp, player) != 1:
            return None
        arr = self.dist_array(own, opp, player)
        for f in range(self.n):
            if (occ >> self.flat[f]) & 1:
                continue
            nb = 1 << self.flat[f]
            if arr[f] == 1 and self.dist(own | nb, opp, player) == 0 \
                    and self.connected(own | nb, player):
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
            nb = 1 << self.flat[f]
            if arr[f] == 1 and self.dist(opp | nb, own, op) == 0 \
                    and self.connected(opp | nb, op):
                blocks.append(f)
        return blocks

    # ------------------------------------------------------------------ #
    #  Two-distance move ordering + progressive widening
    # ------------------------------------------------------------------ #
    def candidate_moves(self, own: int, opp: int, occ: int, player: int,
                        ply: int, prev_best=None, forced=None,
                        k: int = 16) -> list:
        """Return the K most promising empty cells, best first.

        Proper Hex two-distance: for cell f, ``d_start[f] + d_end[f]`` is the
        length of the shortest connection path THROUGH f.  Small values mean
        the cell lies on a critical connecting route.  We want cells that are
        critical for us (advance our connection) AND for the opponent (block
        theirs).  Using "my start edge distance + opponent start edge distance"
        instead would be WRONG -- it pulls every move into the corner where
        those two edges meet.
        """
        op = 3 - player
        ms = self.dist_array(own, opp, player)                  # my start edge
        me = self.dist_array(own, opp, player, from_end=True)   # my end edge
        os_ = self.dist_array(opp, own, op)                     # opp start edge
        oe = self.dist_array(opp, own, op, from_end=True)       # opp end edge
        killers = self.killers.get(ply, ())
        centre = self.centre
        cand = []
        for f in range(self.n):
            if (occ >> self.flat[f]) & 1:
                continue
            # clamp unreachable cells so they sort last, not first
            a = ms[f] if ms[f] < 255 else 24
            b = me[f] if me[f] < 255 else 24
            c = os_[f] if os_[f] < 255 else 24
            d = oe[f] if oe[f] < 255 else 24
            my_two = a + b            # critical for MY connection
            op_two = c + d            # critical for THEIR connection
            # both small = a cell worth fighting over right now.
            key = my_two + op_two + 0.12 * centre[f]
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

    # ------------------------------------------------------------------ #
    #  Negamax
    # ------------------------------------------------------------------ #
    def negamax(self, own: int, opp: int, occ: int, player: int,
                depth: int, alpha: float, beta: float, deadline: float,
                ply: int, max_ply: int):
        self.nodes += 1
        # clock check every 256 nodes instead of every node (cheaper)
        if (self.nodes & 255) == 0 and time.perf_counter() > deadline:
            raise _Timeout()

        if self.dist(own, opp, player) == 1:
            # Heuristic optimism, NOT a proven win -- UNLESS a real one-move
            # win exists.  ``dist()`` is a heuristic and undercounts, so it
            # reports "one from winning" for positions that are NOT actually
            # one move away.  Cutting on the raw heuristic injected false
            # optimism that compounded at deeper search and made the engine
            # WEAKER with more time against strong opponents (jimmie/alice
            # went 1/2 -> 0/2 when the per-move budget was raised).  Guarding
            # with winning_cell() keeps the aggression only where it is real.
            if self.winning_cell(own, opp, player, occ) is not None:
                return STRONG - ply
        if depth <= 0 or ply >= max_ply:
            return self.evaluate(own, opp, player)

        k = self.topk_root if ply <= 1 else self.topk_deep
        moves = self.candidate_moves(own, opp, occ, player, ply, k=k)
        if not moves:
            return self.evaluate(own, opp, player)

        best = -INF
        op = 3 - player
        for f in moves:
            pb = self.flat[f]
            new_own = own | (1 << pb)
            new_occ = occ | (1 << pb)
            if self.dist(new_own, opp, player) == 0 and \
                    self.connected(new_own, player):
                score = WIN_SCORE - ply
            else:
                score = -self.negamax(opp, new_own, new_occ, op, depth - 1,
                                      -beta, -alpha, deadline, ply + 1,
                                      max_ply)
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                ks = self.killers.setdefault(ply, [])
                if f not in ks:
                    if len(ks) < 2:
                        ks.append(f)
                    else:
                        ks[1] = f
                break
        return best

    # ------------------------------------------------------------------ #
    #  Root search
    # ------------------------------------------------------------------ #
    def search(self, red: int, blue: int, player: int,
               time_limit: float = 8.0, max_depth: int = 20,
               verbose: bool = False, parallel: bool = True):
        """Return ``(move, score, depth)``; move is a flat index r*size+c."""
        own = red if player == RED else blue
        opp = blue if player == RED else red
        occ = red | blue
        op = 3 - player

        # immediate tactics, computed once at the root
        win = self.winning_cell(own, opp, player, occ)
        if win is not None:
            self.last_depth = 0
            return win, WIN_SCORE, 0
        blocks = self.blocking_cells(own, opp, player, occ)

        t0 = time.perf_counter()
        deadline_soft = t0 + time_limit * 0.75
        deadline_hard = t0 + time_limit * 0.93
        self.nodes = 0
        self.killers.clear()

        root_moves = self.candidate_moves(
            own, opp, occ, player, 0, forced=blocks, k=self.topk_root)
        if not root_moves:
            lm = [f for f in range(self.n) if not (occ >> self.flat[f]) & 1]
            return (lm[len(lm) // 2] if lm else 0), 0.0, 0

        if parallel and mp.cpu_count() > 1:
            return self._search_parallel(
                own, opp, occ, player, op, root_moves,
                t0, deadline_soft, deadline_hard, max_depth, verbose)

        # ---- single-threaded fallback (keep for tests / 1-core hosts) ----
        best_move = root_moves[0]
        best_score = -INF
        completed_depth = 0
        for depth in range(1, max_depth + 1):
            if time.perf_counter() > deadline_soft:
                break
            alpha, beta = -INF, INF
            local_best_move = root_moves[0]
            local_best = -INF
            try:
                for f in root_moves:
                    pb = self.flat[f]
                    new_own = own | (1 << pb)
                    new_occ = occ | (1 << pb)
                    if self.dist(new_own, opp, player) == 0 and \
                            self.connected(new_own, player):
                        score = WIN_SCORE
                    else:
                        score = -self.negamax(opp, new_own, new_occ, op,
                                              depth - 1, -beta, -alpha,
                                              deadline_hard, 1, self.max_ply)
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
            if best_move in root_moves:
                root_moves.remove(best_move)
            root_moves.insert(0, best_move)

            if verbose:
                dt = time.perf_counter() - t0
                print(f"[ab] d={depth} move={self._fmt(best_move)} "
                      f"score={best_score:+.1f} nodes={self.nodes} "
                      f"t={dt:.2f}s")
            if abs(best_score) > WIN_SCORE - 500:
                break

        self.last_depth = completed_depth
        self.last_nodes = self.nodes
        return best_move, best_score, completed_depth

    def _fmt(self, f: int) -> str:
        r, c = divmod(f, self.size)
        return f"({r},{c})"

    def _search_parallel(self, own, opp, occ, player, op, root_moves,
                         t0, deadline_soft, deadline_hard, max_depth, verbose):
        """Root-parallel iterative deepening.

        Split the root moves across N worker processes (one per free core).
        Each worker searches its slice of the root to depth-1 with a full
        alpha/beta window.  We lose root-level pruning between sibling moves,
        but on a 16-core Ryzen that loss is dwarfed by the ~Nx throughput,
        so we reach depths 8-10 where the single-threaded search only managed
        5-6.  Scores from completed depths are carried forward, so even if the
        final (deepest) iteration times out mid-way we still return a fully
        ordered, valid best move.
        """
        nproc = max(2, min(mp.cpu_count() - 2, 14))
        eng_kwargs = dict(size=self.size, scale=self.scale,
                          topk_root=self.topk_root, topk_deep=self.topk_deep)
        prev_scores = {}
        best_move = root_moves[0]
        best_score = -INF
        completed_depth = 0
        pool = None
        try:
            for depth in range(1, max_depth + 1):
                if time.perf_counter() > deadline_soft:
                    break
                chunks = [root_moves[i::nproc] for i in range(nproc)]
                chunks = [c for c in chunks if c]
                payloads = [(own, opp, occ, player, op, depth, ch,
                             deadline_hard, eng_kwargs) for ch in chunks]
                if pool is None:
                    pool = mp.Pool(nproc)
                try:
                    res = pool.map_async(_ab_root_worker, payloads)
                    got = res.get(timeout=max(0.5, deadline_hard -
                                             time.perf_counter()))
                except mp.TimeoutError:
                    # deepest iteration could not finish in budget; keep the
                    # last fully-completed depth and stop.
                    break
                for sub in got:
                    for f, sc in sub:
                        if sc is not None:
                            prev_scores[f] = sc
                if not prev_scores:
                    break
                scored = sorted(((prev_scores.get(f, 0.0), f)
                                for f in root_moves), key=lambda x: -x[0])
                ordered = [f for _, f in scored]
                best_move = ordered[0]
                best_score = prev_scores.get(best_move, 0.0)
                root_moves = ordered
                completed_depth = depth
                if verbose:
                    dt = time.perf_counter() - t0
                    print(f"[ab] d={depth} parallel move={self._fmt(best_move)} "
                          f"score={best_score:+.1f} procs={nproc} t={dt:.2f}s")
                if abs(best_score) > WIN_SCORE - 500:
                    break
        finally:
            if pool is not None:
                pool.terminate()
                pool.join()
        self.last_depth = completed_depth
        self.last_nodes = self.nodes
        return best_move, best_score, completed_depth


def _ab_root_worker(payload):
    """Top-level worker for root-parallel search (fork-safe).

    Receives one chunk of root moves and searches each to depth-1.  Returns
    ``(flat_move, score)``; ``score is None`` means the hard deadline killed
    that move before it finished.  Only imports the engine (never the agent's
    socket), so a forked child is harmless even though it inherits the parent
    process's file descriptors.
    """
    own, opp, occ, player, op, depth, moves, deadline, eng_kwargs = payload
    eng = ABEngine(**eng_kwargs)
    out = []
    for f in moves:
        pb = eng.flat[f]
        new_own = own | (1 << pb)
        new_occ = occ | (1 << pb)
        if eng.dist(new_own, opp, player) == 0 and \
                eng.connected(new_own, player):
            out.append((f, WIN_SCORE))
            continue
        try:
            sc = -eng.negamax(opp, new_own, new_occ, op, depth - 1,
                             -INF, INF, deadline, 1, eng.max_ply)
            out.append((f, sc))
        except _Timeout:
            out.append((f, None))
    return out
