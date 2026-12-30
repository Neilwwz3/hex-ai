"""hex_ab.py -- Fast iterative-deepening Alpha-Beta engine for 11x11 Hex.

DRAFT with caching added (validated locally, then copied into the project
after the in-flight v8 Docker test ended -- its container mounted the project
dir read-write, so edits mid-run would have corrupted it).

Additions vs the shipped engine:
  * ``eval_tt`` -- caches evaluate(own,opp). Ply-independent; identical
    positions recur constantly across Hex's many move orders.
  * ``dist_tt`` -- caches dist(own,opp,player) (the dominant per-node cost in
    evaluate / negamax / win-block helpers).  Pure function of 3 args.
  * ``tt`` -- a negamax transposition table keyed on (own,opp) with
    EXACT/LOWER/UPPER flags, so transpositions and repeated sub-trees are not
    re-expanded.  Tactical (ply-dependent) scores are never stored.

Everything else (bit-parallel 0-1 BFS, two-distance ordering, hierarchical
win check, root parallelism) is unchanged.
"""

import multiprocessing as mp
import time

from hex_rules import _build_masks, _flood, RED, BLUE

INF = float("inf")
_MAX_PLY = 24                       # hard cap on search ply
WIN_SCORE = 1_000_000.0     # PROVEN win only (authoritative flood fill)
STRONG = 8_000.0            # strong heuristic optimism -- finite on purpose
SEALED = 900_000.0          # used when a side is completely cut off

# Scores at/above this magnitude carry ply-dependent tactical meaning
# (STRONG-ply, WIN_SCORE-ply) or are proven terminal -- never cache in tt.
_TT_SKIP = STRONG - 200.0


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
        # ---- caches (cleared at the start of every search call) ----
        self.tt = {}          # negamax TT: (own,opp) -> (depth, score, flag)
        self.eval_tt = {}     # leaf eval cache: (own,opp) -> score
        self.dist_tt = {}     # scalar dist cache: (own,opp,player) -> int

    def connected(self, own: int, player: int) -> bool:
        """AUTHORITATIVE win check (bit-parallel flood fill)."""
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

        0-1 BFS; cached (pure function of the 3 args).  Called from evaluate,
        negamax and the win/block helpers, so the cache is hit constantly.
        """
        key = (own, opp, player)
        c = self.dist_tt.get(key)
        if c is not None:
            return c
        W, full = self.W, self.full
        start_edge, end_edge = self.edge[player]
        passable = (~opp) & full
        frontier = start_edge & passable
        if frontier == 0:
            self.dist_tt[key] = 255
            return 255
        reached = frontier
        d = 0
        while True:
            while True:
                sp = self._spread(frontier, W, full)
                no = (sp & own) & ~reached
                if no == 0:
                    break
                reached |= no
                frontier |= no
            if frontier & end_edge:
                self.dist_tt[key] = d
                return d
            sp = self._spread(frontier, W, full)
            nxt = (sp & passable) & ~reached & ~own
            if nxt == 0:
                self.dist_tt[key] = 255
                return 255
            reached |= nxt
            d += 1
            frontier = nxt

    def dist_array(self, own: int, opp: int, player: int,
                   from_end: bool = False) -> list:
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
    #  Evaluation (with ply-independent leaf cache)
    # ------------------------------------------------------------------ #
    def evaluate(self, own: int, opp: int, player: int) -> float:
        """Non-saturating connection-race score from ``player``'s POV."""
        key = (own, opp)
        cached = self.eval_tt.get(key)
        if cached is not None:
            return cached
        d_me = self.dist(own, opp, player)
        if d_me <= 0 and self.connected(own, player):
            sc = WIN_SCORE
            self.eval_tt[key] = sc
            return sc
        if d_me >= 255:
            sc = -SEALED
            self.eval_tt[key] = sc
            return sc
        d_opp = self.dist(opp, own, 3 - player)
        if d_opp <= 0 and self.connected(opp, 3 - player):
            sc = -WIN_SCORE
            self.eval_tt[key] = sc
            return sc
        if d_opp >= 255:
            sc = SEALED
            self.eval_tt[key] = sc
            return sc
        # Urgency-aware connection race.  The old pure-linear term treated
        # "opponent needs 1 more cell" as only ~100 worse than "needs 5";
        # in Hex that is already a near-forced loss.  A quadratic term for
        # d <= 4 makes the engine commit defensive/attacking tempo about 2-3
        # plies earlier.  Validated in eval_variants.py at fixed depth:
        #   depth 4: 4-2 (6 games), 8-4 (12 games) vs old linear
        #   depth 5: 4-2 (6 games)
        # (a reciprocal 1/(d+1) variant was exactly neutral 6-6, and a
        #  mixed blend was WORSE 2-4 -- both rejected.)
        sc = ((d_opp - d_me) * 25.0
              - max(0, 4 - d_opp) ** 2 * 60.0
              + max(0, 4 - d_me) ** 2 * 60.0)
        self.eval_tt[key] = sc
        return sc

    # ------------------------------------------------------------------ #
    #  Win / block helpers (used at the ROOT only -- too costly per node)
    # ------------------------------------------------------------------ #
    def winning_cell(self, own: int, opp: int, player: int, occ: int):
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

    def cells_of(self, mask: int) -> list:
        """Flat indices of the set padded bits in ``mask``."""
        out = []
        while mask:
            low = mask & -mask
            out.append(self.padded_to_flat[low.bit_length() - 1])
            mask ^= low
        return out

    def win_cells(self, own: int, opp: int, player: int, occ: int) -> int:
        """AUTHORITATIVE bitmask of empty cells that connect ``player`` NOW.

        Bit-parallel, O(1) big-int ops (no per-cell flood fill loop).  Let
        A = own stones connected to the start edge, B = own stones connected
        to the end edge.  An empty cell f wins iff it is adjacent to both A
        and B, or lies on one edge and is adjacent to the other component.

        This is exact (unlike ``dist``, which is an optimistic heuristic and
        can report 0 without a real connection).  ``winning_cell`` /
        ``blocking_cells`` above are the slow O(n*BFS) reference versions.
        """
        W, full = self.W, self.full
        start_edge, end_edge = self.edge[player]
        empty = (~occ) & full
        a = _flood(own & start_edge, own, full, W)
        b = _flood(own & end_edge, own, full, W)
        if a & b:                       # already connected (terminal node)
            return 0
        na = self._spread(a, W, full) & empty
        nb = self._spread(b, W, full) & empty
        return ((na & nb) |
                (start_edge & empty & nb) |
                (end_edge & empty & na)) & ~(own | opp)

    # ------------------------------------------------------------------ #
    #  Two-distance move ordering + progressive widening
    # ------------------------------------------------------------------ #
    def candidate_moves(self, own: int, opp: int, occ: int, player: int,
                        ply: int, prev_best=None, forced=None,
                        k: int = 16) -> list:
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
            my_two = a + b
            op_two = c + d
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
    #  Negamax (with transposition table)
    # ------------------------------------------------------------------ #
    def negamax(self, own: int, opp: int, occ: int, player: int,
                depth: int, alpha: float, beta: float, deadline: float,
                ply: int, max_ply: int, ext_left: int = 6):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > deadline:
            raise _Timeout()

        op = 3 - player

        # ---- Hex "check": authoritative 1-move connection threats ------- #
        # ``dist`` is only an optimistic heuristic, so gate on it (a REAL
        # winning cell always implies dist<=1) and then use the exact
        # bit-parallel ``win_cells`` flood fill.  This is O(1) big-int work,
        # cheap enough to run at every node.
        forced = None
        if self.dist(own, opp, player) <= 1:
            my_wins = self.win_cells(own, opp, player, occ)
            if my_wins:                       # we connect NOW -> proven win
                return WIN_SCORE - ply
        if self.dist(opp, own, op) <= 1:
            opp_wins = self.win_cells(opp, own, op, occ)
            nw = opp_wins.bit_count()
            if nw >= 2:
                # DOUBLE THREAT: one stone can cover only one winning cell,
                # and our stone cannot remove any opponent stone.  Proven
                # loss (we already ruled out an immediate win above).
                return -WIN_SCORE + ply
            if nw == 1:
                low = opp_wins & -opp_wins
                forced = self.padded_to_flat[low.bit_length() - 1]

        # Check extension: never stand pat inside a forced line.  Bounded by
        # ext_left so a long sequence of single threats cannot blow up.
        if forced is not None and depth <= 0 and ext_left > 0:
            depth = 1
            ext_left -= 1

        if depth <= 0 or ply >= max_ply:
            sc = self.evaluate(own, opp, player)
            return sc - 250.0 if forced is not None else sc

        # ---- TT probe (skip in-check nodes: their value depends on the
        #      extension chain, not just (own,opp,depth)) ----
        key = (own, opp)
        e = None
        if forced is None:
            e = self.tt.get(key)
        if e is not None and e[0] >= depth:
            d_, sc, flag = e
            if flag == 0:                      # EXACT
                return sc
            elif flag == 1 and sc > alpha:      # LOWER bound
                alpha = sc
            elif flag == 2 and sc < beta:       # UPPER bound
                beta = sc
            if alpha >= beta:
                return sc

        if forced is not None:
            # Exactly one legal-in-spirit reply: do NOT let progressive
            # widening (topk_deep=12) prune it away.  This was the bug that
            # made the engine report -7997 at ply 43 of v10 game 2: all 12
            # widened candidates lost, but the blocking cell was never in
            # the candidate list at all.
            moves = [forced]
        else:
            k = self.topk_root if ply <= 1 else self.topk_deep
            moves = self.candidate_moves(own, opp, occ, player, ply, k=k)
        if not moves:
            return self.evaluate(own, opp, player)

        best = -INF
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
                                      max_ply, ext_left)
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

        # ---- TT store (skip tactical / terminal / in-check scores) ----
        if forced is None and abs(best) < _TT_SKIP:
            if alpha < best < beta:
                flag = 0
            elif best >= beta:
                flag = 1
            else:
                flag = 2
            self.tt[key] = (depth, best, flag)
        return best

    # ------------------------------------------------------------------ #
    #  Root search
    # ------------------------------------------------------------------ #
    def search(self, red: int, blue: int, player: int,
               time_limit: float = 8.0, max_depth: int = 20,
               verbose: bool = False, parallel: bool = True):
        own = red if player == RED else blue
        opp = blue if player == RED else red
        occ = red | blue
        op = 3 - player

        self.tt.clear()
        self.eval_tt.clear()
        self.dist_tt.clear()

        my_wins = self.win_cells(own, opp, player, occ)
        if my_wins:
            self.last_depth = 0
            return self.cells_of(my_wins)[0], WIN_SCORE, 0
        opp_wins = self.win_cells(opp, own, op, occ)
        blocks = self.cells_of(opp_wins)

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

        # ---- single-threaded fallback ----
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
    """Top-level worker for root-parallel search (fork-safe)."""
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
