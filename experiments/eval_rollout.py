"""Quick Windows-side eval: our rollout-MCTS agent vs the programmatic
DijkstraGreedy opponent (no Docker needed).  Reports the win rate so we can
see whether the new rollout search is actually stronger than the old net-MCTS
(which got ~50% here)."""
import os, sys, time
sys.path.insert(0, r"./Group114514")
import numpy as np
from hex_rules import HexState, RED, BLUE
from hex_heur import dist_to_win_bits, dist_array_bits, neighbours, INF
from mcts import MCTS
from net import HexNet
from opponents import DijkstraGreedy

SIZE = 11
WEIGHTS = r"./experiments/ppo_ckpt3/best.pth"
ROLLOUT = 4          # rollouts per MCTS leaf
SIMS_BUDGET = 4000   # cap on simulations
TIME_BUDGET = 8.0    # seconds per move


class RolloutAgent:
    def __init__(self, net, rollout, c_puct=1.5):
        self.mcts = MCTS(net, device="cpu", c_puct=c_puct, rollout=rollout)
        self.net = net

    def choose(self, state, rng):
        st = state.copy()
        visits, action, val, _ = self.mcts.search(
            st, n_sims=SIMS_BUDGET, rng=rng, add_noise=False,
            temperature=0.0, time_limit=TIME_BUDGET)
        return action


def play_game(agent_red, agent_blue, rng):
    st = HexState(SIZE)
    cur = RED
    while True:
        w = st.winner
        if w is not None:
            return w
        if cur == RED:
            mv = agent_red.choose(st, rng)
        else:
            mv = agent_blue.choose(st, rng)
        st.play(mv)
        cur = BLUE if cur == RED else RED


def main():
    net = HexNet(SIZE, 32, 3)
    if os.path.exists(WEIGHTS):
        net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    else:
        print("no weights, random net")
    net.eval()

    rng = np.random.default_rng(1234)
    # our rollout agent as RED and as BLUE; opponent is DijkstraGreedy
    opp = DijkstraGreedy(noise=0.0)
    our = RolloutAgent(net, ROLLOUT)
    from functools import partial

    # DijkstraGreedy.choose(state) -> move (plays for whoever is to move)
    wins = 0
    games = 8
    for g in range(games):
        # alternate sides: g even -> our RED, g odd -> our BLUE
        our_red = (g % 2 == 0)
        st = HexState(SIZE)
        cur = RED
        t0 = time.time()
        while True:
            if st.winner is not None:
                break
            if cur == RED:
                if our_red:
                    mv = our.choose(st, rng)
                else:
                    mv = opp.select(st, rng)
            else:
                if our_red:
                    mv = opp.select(st, rng)
                else:
                    mv = our.choose(st, rng)
            st.play(mv)
            cur = BLUE if cur == RED else RED
        winner = st.winner
        our_won = (winner == RED and our_red) or (winner == BLUE and not our_red)
        wins += 1 if our_won else 0
        side = "RED" if our_red else "BLUE"
        print(f"game {g} (our {side}): {'WIN ' if our_won else 'LOSS'} "
              f"winner={winner} ({time.time()-t0:.0f}s)", flush=True)
    print(f"\n=== rollout={ROLLOUT} vs DijkstraGreedy: {wins}/{games} "
          f"({wins/games:.0%}) ===")


if __name__ == "__main__":
    import torch
    main()
