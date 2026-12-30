"""PUCT Monte-Carlo Tree Search guided by the actor-critic network.

This is the "search" half of the agent: the network proposes (prior) and
evaluates (value), MCTS improves on it by looking ahead, and the improved
visit-count distribution is fed back to the network as a PPO target.

Only bitboard ints are copied during selection, so a simulation costs one
neural-network forward pass plus a couple of microseconds of Python.
"""

import math
from typing import Optional

import numpy as np
import torch

from hex_rules import HexState, RED, BLUE
from hex_heur import dist_to_win, dist_to_win_bits, dist_array_bits, neighbours, INF


class Node:
    __slots__ = ("parent", "move", "P", "N", "W", "children", "_legal")

    def __init__(self, parent=None, move=-1, prior=0.0):
        self.parent = parent
        self.move = move
        self.P = prior
        self.N = 0
        self.W = 0.0
        self.children = {}

    @property
    def Q(self):
        return self.W / self.N if self.N else 0.0

    def puct(self, c_puct: float, parent_n: int):
        if self.N == 0:
            # first-visit bonus: untried nodes are explored before reuse
            return self.P * math.sqrt(parent_n + 1) * c_puct + 0.0
        u = c_puct * self.P * math.sqrt(parent_n) / (1 + self.N)
        return self.Q + u


class MCTS:
    def __init__(self, net, device="cpu", c_puct: float = 1.5,
                 dirichlet_alpha: float = 0.30, dirichlet_eps: float = 0.25,
                 heur_weight: float = 0.0, heur_scale: float = 4.0,
                 rollout: int = 0, rollout_race: bool = True,
                 heur_prior: bool = False, heur_prior_temp: float = 1.0):
        self.net = net
        self.device = device
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        # how much of the leaf evaluation comes from the connection-race
        # heuristic instead of the (still weak) value head
        self.heur_weight = heur_weight
        self.heur_scale = heur_scale
        # number of shortest-path-guided rollouts used as the leaf evaluation
        # (0 = use the network value head only, like AlphaZero).  Each rollout
        # plays the board out with a greedy + noise connection-race policy, so
        # the MCTS receives a *real* win/lose signal instead of a weak net value.
        self.rollout = rollout
        self.rollout_race = rollout_race
        # use the connection-race distance arrays as the MCTS prior instead of
        # the (possibly weak) network logits.  A strong, zero-training move
        # ordering that converges the search onto sensible Hex moves.
        self.heur_prior = heur_prior
        self.heur_prior_temp = heur_prior_temp
        self._nbs_cache = {}
        self._heur = None

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _eval(self, state: HexState, player: int):
        """Network evaluation of ``state`` from ``player``'s point of view."""
        x = torch.from_numpy(state.to_tensor(player)).unsqueeze(0).to(self.device)
        logits, value = self.net(x)
        logits = logits.squeeze(0)
        # mask illegal moves
        occ = state.occ
        flat = state._idx["flat"]
        n = state.size * state.size
        mask = np.ones(n, dtype=bool)
        for f in range(n):
            if (occ >> flat[f]) & 1:
                mask[f] = False
        m = torch.from_numpy(mask).to(self.device)
        very_neg = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~m, very_neg)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        v = float(value.item())
        if self.heur_weight > 0:
            if self._heur is None:
                from hex_heur import race_value, neighbours
                self._heur = race_value
                self._heur_nb = neighbours
            nbs = self._nbs_cache.get(state.size)
            if nbs is None:
                nbs = self._heur_nb(state.size)
                self._nbs_cache[state.size] = nbs
            h = self._heur(state, player, self.heur_scale, nbs=nbs)
            v = (1.0 - self.heur_weight) * v + self.heur_weight * h
        if self.heur_prior:
            probs = self._heur_prior(state, player, n, flat)
        return probs, v

    # ------------------------------------------------------------------ #
    @staticmethod
    def _heur_prior(state, player, n, flat) -> np.ndarray:
        """Connection-race move prior in O(1) per move.

        For every legal cell ``f`` we score
            score(f) = (dStart_op[f] + dEnd_op[f])      # how useful f is to opp
                    - (dStart_me[f] + dEnd_me[f])       # how useful f is to me
        i.e. we prefer cells that block the opponent's shortest path while
        advancing our own.  The two distance arrays per side are computed once
        (4 BFS total); everything else is O(1).
        """
        from hex_heur import dist_array_bits, neighbours
        nbs = neighbours(state.size)
        opp = BLUE if player == RED else RED
        d_me_s = dist_array_bits(state.red, state.blue, player, state.size,
                                 nbs, state._idx, from_end=False)
        d_me_e = dist_array_bits(state.red, state.blue, player, state.size,
                                 nbs, state._idx, from_end=True)
        d_op_s = dist_array_bits(state.red, state.blue, opp, state.size,
                                 nbs, state._idx, from_end=False)
        d_op_e = dist_array_bits(state.red, state.blue, opp, state.size,
                                 nbs, state._idx, from_end=True)
        temp = max(0.05, 1.0)
        occ = state.occ
        scores = np.full(n, -1e9, dtype=np.float64)
        for f in range(n):
            if (occ >> flat[f]) & 1:
                continue
            my_sum = d_me_s[f] + d_me_e[f]
            op_sum = d_op_s[f] + d_op_e[f]
            scores[f] = (op_sum - my_sum) / temp
        scores -= scores.max()
        probs = np.exp(scores)
        ssum = probs.sum()
        if ssum <= 0:
            legal = scores > -1e8
            probs = legal.astype(np.float64)
            ssum = probs.sum()
        return (probs / ssum).astype(np.float32)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _connected(red: int, blue: int, W: int, idx: dict, full: dict) -> int:
        """Return +1 if RED connected top-bottom, -1 if BLUE connected
        left-right, else 0.  Operates on raw bitboards."""
        # RED connects row0 -> rowN
        seeds = red & idx["row0"]
        if seeds and (_flood(seeds, red, full["all"], W) & idx["rowN"]):
            return +1
        seeds = blue & idx["col0"]
        if seeds and (_flood(seeds, blue, full["all"], W) & idx["colN"]):
            return -1
        return 0

    @staticmethod
    def _rollout(red: int, blue: int, occ: int, player: int,
                size: int, W: int, idx: dict, full: dict, flat, nbs,
                rng: np.random.Generator, race: bool = True,
                max_plies: int = 220, fast: bool = True,
                refresh: int = 6) -> float:
        """Greedy connection-race + noise playout to terminal (vectorised).

        Returns a TRUE outcome from ``player``'s point of view:
        +1 if ``player`` wins, -1 if the opponent wins, 0 if it hits the
        ply cap (treated as a draw).

        The greedy policy scores every cell by ``opp_dist - my_dist`` plus a
        little noise.  We vectorise the per-ply choice with numpy (one noise
        array, a masked argmin, and an incrementally-maintained occupancy
        mask) and only refresh the two BFS distance arrays every ``refresh``
        plies.  This keeps each playout to a few milliseconds, so the MCTS can
        afford a genuine win/loss leaf signal at a usable simulation rate.
        """
        cur = player
        plies = 0
        tmp_red, tmp_blue, tmp_occ = red, blue, occ
        opp = BLUE if cur == RED else RED
        n = size * size
        occ_arr = np.zeros(n, dtype=bool)
        for f in range(n):
            if (tmp_occ >> flat[f]) & 1:
                occ_arr[f] = True
        d_me = dist_array_bits(tmp_red, tmp_blue, cur, size, nbs, idx)
        d_op = dist_array_bits(tmp_red, tmp_blue, opp, size, nbs, idx)
        d_diff = (np.frombuffer(d_op, dtype=np.uint8).astype(np.float32)
                  - np.frombuffer(d_me, dtype=np.uint8).astype(np.float32))
        INF = np.float32(np.inf)
        while plies < max_plies:
            w = MCTS._connected(tmp_red, tmp_blue, W, idx, full)
            if w != 0:
                return 1.0 if (w == 1) == (player == RED) else -1.0
            noise = rng.random(n).astype(np.float32)
            score = d_diff + noise * np.float32(0.6)
            score[occ_arr] = INF
            best = int(np.argmin(score))
            if occ_arr[best]:
                break
            b = flat[best]
            if cur == RED:
                tmp_red |= (1 << b)
            else:
                tmp_blue |= (1 << b)
            tmp_occ |= (1 << b)
            occ_arr[best] = True
            cur = BLUE if cur == RED else RED
            opp = BLUE if cur == RED else RED
            plies += 1
            if fast and (plies % refresh == 0):
                d_me = dist_array_bits(tmp_red, tmp_blue, cur, size, nbs, idx)
                d_op = dist_array_bits(tmp_red, tmp_blue, opp, size, nbs, idx)
                d_diff = (np.frombuffer(d_op, dtype=np.uint8).astype(np.float32)
                          - np.frombuffer(d_me, dtype=np.uint8).astype(np.float32))
        return 0.0

    # ------------------------------------------------------------------ #
    def search(self, state: HexState, n_sims: int, rng: np.random.Generator,
               add_noise: bool = False, temperature: float = 1.0,
               time_limit: Optional[float] = None, c_puct: float = None):
        """Run ``n_sims`` simulations from ``state``.

        Returns (visits, chosen_action, root_value_estimate)
        """
        import time
        c_puct = self.c_puct if c_puct is None else c_puct

        root = Node()
        size = state.size
        n = size * size
        flat = state._idx["flat"]
        W = state.W

        # ---- expand root ----
        probs, root_value = self._eval(state, state.player)
        net_probs = probs                     # clean network prior (no noise)
        if add_noise:
            legal_idx = np.flatnonzero(probs > 0)
            if len(legal_idx) > 1:
                noise = rng.dirichlet([self.dirichlet_alpha] * len(legal_idx))
                p = probs.copy()
                p[legal_idx] = ((1 - self.dirichlet_eps) * p[legal_idx] +
                                self.dirichlet_eps * noise)
                probs = p
        for f in range(n):
            if probs[f] > 0:
                root.children[f] = Node(parent=root, move=f, prior=float(probs[f]))
        if not root.children:
            return np.zeros(n, dtype=np.float32), -1, 0.0, 0.0

        start = time.perf_counter()
        sims = 0
        while sims < n_sims:
            if time_limit is not None and (sims & 7) == 0:
                if time.perf_counter() - start > time_limit:
                    break
            sims += 1

            node = root
            red, blue, occ = state.red, state.blue, state.occ
            player = state.player
            last_mover = None
            path = []

            # ---------------- selection ----------------
            while node.children:
                parent_n = node.N
                best, best_v = None, -1e18
                for mv, ch in node.children.items():
                    v = ch.puct(c_puct, parent_n)
                    if v > best_v:
                        best_v, best = v, ch
                        best_move = mv
                if best is None:
                    break
                b = flat[best.move]
                if player == RED:
                    red |= (1 << b)
                else:
                    blue |= (1 << b)
                occ |= (1 << b)
                last_mover = player
                player = BLUE if player == RED else RED
                path.append(best)
                node = best

            # ---------------- terminal? ----------------
            leaf_value = None
            if last_mover is not None:
                own = red if last_mover == RED else blue
                if last_mover == RED:
                    seeds = own & state._idx["row0"]
                    if seeds and (_flood(seeds, own, state._full["all"], W) &
                                  state._idx["rowN"]):
                        leaf_value = -1.0      # played side already won: we lose
                else:
                    seeds = own & state._idx["col0"]
                    if seeds and (_flood(seeds, own, state._full["all"], W) &
                                  state._idx["colN"]):
                        leaf_value = -1.0

            # ---------------- expansion + evaluation ----------------
            if leaf_value is None:
                tmp = HexState.__new__(HexState)
                tmp.size = size
                tmp.W = W
                tmp.red = red
                tmp.blue = blue
                tmp.occ = occ
                tmp.player = player
                tmp.moves = state.moves
                tmp.winner = None
                tmp._idx = state._idx
                tmp._full = state._full
                probs_l, value_l = self._eval(tmp, player)
                # expand
                for f in range(n):
                    if probs_l[f] > 0:
                        node.children[f] = Node(parent=node, move=f,
                                                prior=float(probs_l[f]))
                if self.rollout > 0:
                    nbs = self._nbs_cache.get(size)
                    if nbs is None:
                        nbs = neighbours(size)
                        self._nbs_cache[size] = nbs
                    flat = state._idx["flat"]
                    acc = 0.0
                    for _ in range(self.rollout):
                        acc += self._rollout(red, blue, occ, player, size,
                                            W, state._idx, state._full, flat,
                                            nbs, rng, self.rollout_race)
                    leaf_value = acc / self.rollout
                else:
                    leaf_value = value_l

            # ---------------- back-propagation ----------------
            # ``leaf_value`` is from the point of view of the side to move at
            # the leaf.  A node's Q is stored from the point of view of the
            # player that chose the move leading into it (its parent's side),
            # so the sign has to be flipped once here and then alternates on
            # the way up.
            # NB: ``node`` is already ``path[-1]`` - it must be updated once,
            # not twice (the old code double-counted it and inverted every
            # ancestor's sign).
            v = -leaf_value
            for ch in reversed(path):
                ch.N += 1
                ch.W += v
                v = -v
            root.N += 1

        # ---- visit distribution ----
        visits = np.zeros(n, dtype=np.float32)
        for mv, ch in root.children.items():
            visits[mv] = ch.N

        if temperature <= 0.01:
            action = max(root.children.items(), key=lambda kv: (kv[1].N, kv[1].Q))[0]
        else:
            vv = visits ** (1.0 / temperature)
            vv_sum = vv.sum()
            if vv_sum <= 0:
                action = int(rng.choice(list(root.children.keys())))
            else:
                p = vv / vv_sum
                action = int(rng.choice(n, p=p))

        root_logp = float(np.log(max(net_probs[action], 1e-12)))
        return visits, action, root_value, root_logp


def _flood(seeds: int, occupied: int, full: int, W: int) -> int:
    cur = seeds
    sw = W - 1
    while True:
        spread = (cur | (cur << W) | (cur >> W) | (cur << 1) |
                  (cur >> 1) | (cur << sw) | (cur >> sw))
        nxt = (cur | (spread & occupied)) & full
        if nxt == cur:
            return cur
        cur = nxt
