"""PPO update for the Hex actor-critic network.

The data flowing in is produced by MCTS self-play / matches versus the
opponent pool.  For every decision point we store

    state          (4, N, N) planes, side-to-move point of view
    action         move actually played (sampled from the MCTS visit dist)
    logp_old       log pi_theta_old(action | state)   <- the *network* policy
    value_old      V_theta_old(state)
    mcts_target    the MCTS visit-count distribution (the improved policy)

and the terminal outcome of the game (+1/-1 for the player who moved last).

Two specialities of a two-player alternating-perspective game:

* the state / value / advantage are always expressed from the point of view
  of the side to move, so bootstrapping has to flip sign:
      delta_t = r_t + gamma * (-V(s_{t+1})) - V(s_t)
* on top of the usual clipped surrogate objective we add a cross-entropy term
  towards the MCTS visit distribution: that is the channel through which the
  search improvement is distilled back into the network.
"""

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Transition:
    state: np.ndarray        # (4, N, N) float32
    action: int
    logp_old: float
    value_old: float
    mcts_target: np.ndarray  # (N*N,) float32
    player: int


@dataclass
class Trajectory:
    steps: List[Transition] = field(default_factory=list)
    winner: int = 0          # RED / BLUE


def compute_gae(values: np.ndarray, players: np.ndarray, winner: int,
                gamma: float = 1.0, lam: float = 0.95):
    """GAE for a trajectory that may or may not alternate perspective.

    * self-play records every move, so consecutive samples belong to
      different players -> bootstrap flips sign:  next_v = -V(s_{t+1})
    * matches against a fixed opponent only record *our* moves, so the
      point of view stays the same -> next_v = +V(s_{t+1})

    The only non-zero reward sits on the last recorded step:
    +1 if its player won the game, -1 otherwise.  The final step is not
    bootstrapped (the game is over).
    """
    T = len(values)
    adv = np.zeros(T, dtype=np.float32)
    rewards = np.zeros(T, dtype=np.float32)
    if T:
        rewards[-1] = 1.0 if winner == players[-1] else -1.0
    gae = 0.0
    for t in range(T - 1, -1, -1):
        if t + 1 < T:
            next_v = -values[t + 1] if players[t + 1] != players[t] \
                else values[t + 1]
        else:
            next_v = 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    returns = adv + values
    return adv, returns


class PPOTrainer:
    def __init__(self, net, lr: float = 3e-4, clip_eps: float = 0.2,
                 value_coef: float = 0.5, entropy_coef: float = 0.01,
                 mcts_coef: float = 1.0, epochs: int = 4,
                 batch_size: int = 256, max_grad_norm: float = 0.5,
                 gamma: float = 1.0, lam: float = 0.95,
                 device="cpu"):
        self.net = net
        self.device = device
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.mcts_coef = mcts_coef
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.gamma = gamma
        self.lam = lam
        self.opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)

    # ------------------------------------------------------------------ #
    def update(self, trajectories: List[Trajectory]) -> dict:
        """Run ``epochs`` PPO passes over the given trajectories."""
        states, actions, logp_old, values_old, mcts_t, advs, rets = \
            self._flatten(trajectories)

        n = len(states)
        if n == 0:
            return {}

        stats = {"policy": 0.0, "value": 0.0, "entropy": 0.0,
                 "mcts": 0.0, "clip_frac": 0.0, "approx_kl": 0.0, "n": n}
        net = self.net
        net.train()
        idx = np.arange(n)
        nb_batches = 0

        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.batch_size):
                sel = idx[start:start + self.batch_size]
                if len(sel) < 2:
                    continue
                nb_batches += 1
                s = torch.from_numpy(states[sel]).to(self.device)
                a = torch.from_numpy(actions[sel]).to(self.device)
                lp_old = torch.from_numpy(logp_old[sel]).to(self.device)
                v_old = torch.from_numpy(values_old[sel]).to(self.device)
                tgt = torch.from_numpy(mcts_t[sel]).to(self.device)
                adv = torch.from_numpy(advs[sel]).to(self.device)
                ret = torch.from_numpy(rets[sel]).to(self.device)

                logits, value = net(s)
                # legal-move mask: channel 2 marks empty cells
                mask = s[:, 2].reshape(s.shape[0], -1) > 0.5
                very_neg = torch.finfo(logits.dtype).min
                logits = logits.masked_fill(~mask, very_neg)
                logp = F.log_softmax(logits, dim=-1)
                logp_a = logp.gather(1, a.unsqueeze(1)).squeeze(1)

                ratio = torch.exp(logp_a - lp_old)
                adv_n = adv
                if adv_n.std() > 1e-8:
                    adv_n = (adv_n - adv_n.mean()) / (adv_n.std() + 1e-8)
                surr1 = ratio * adv_n
                surr2 = torch.clamp(ratio, 1 - self.clip_eps,
                                    1 + self.clip_eps) * adv_n
                policy_loss = -torch.min(surr1, surr2).mean()

                v_clipped = v_old + torch.clamp(value.squeeze(1) - v_old,
                                                -self.clip_eps, self.clip_eps)
                v_loss = 0.5 * torch.max(
                    (value.squeeze(1) - ret) ** 2,
                    (v_clipped - ret) ** 2).mean()

                probs = torch.exp(logp)
                entropy = -(probs * logp).sum(-1).mean()

                # distil the MCTS-improved policy into the network
                mcts_loss = -(tgt * logp).sum(-1).mean()

                loss = (policy_loss + self.value_coef * v_loss
                        - self.entropy_coef * entropy
                        + self.mcts_coef * mcts_loss)

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),
                                               self.max_grad_norm)
                self.opt.step()

                with torch.no_grad():
                    stats["policy"] += float(policy_loss.item())
                    stats["value"] += float(v_loss.item())
                    stats["entropy"] += float(entropy.item())
                    stats["mcts"] += float(mcts_loss.item())
                    stats["clip_frac"] += float(
                        (torch.abs(ratio - 1.0) > self.clip_eps).float().mean().item())
                    stats["approx_kl"] += float(
                        (lp_old - logp_a).mean().item())

        net.eval()
        if nb_batches:
            for k in ("policy", "value", "entropy", "mcts", "clip_frac", "approx_kl"):
                stats[k] /= nb_batches
        return stats

    # ------------------------------------------------------------------ #
    def _flatten(self, trajectories: List[Trajectory]):
        S, A, L, V, M, ADV, RET = [], [], [], [], [], [], []
        for traj in trajectories:
            if not traj.steps:
                continue
            values = np.array([st.value_old for st in traj.steps], dtype=np.float32)
            players = np.array([st.player for st in traj.steps], dtype=np.int64)
            adv, ret = compute_gae(values, players, traj.winner,
                                   self.gamma, self.lam)
            for i, st in enumerate(traj.steps):
                S.append(st.state)
                A.append(st.action)
                L.append(st.logp_old)
                V.append(st.value_old)
                M.append(st.mcts_target)
                ADV.append(adv[i])
                # the value head is tanh-bounded: keep the regression
                # target inside [-1, 1] or long GAE sums blow the loss up
                RET.append(float(np.clip(ret[i], -1.0, 1.0)))
        if not S:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty, empty, empty, empty
        return (np.stack(S).astype(np.float32),
                np.array(A, dtype=np.int64),
                np.array(L, dtype=np.float32),
                np.array(V, dtype=np.float32),
                np.stack(M).astype(np.float32),
                np.array(ADV, dtype=np.float32),
                np.array(RET, dtype=np.float32))
