"""test_ab.py -- play the new AB engine against the local opponent pool.

Usage:
    py -3.11 test_ab.py [games=8] [time_per_move=1.5]
"""

import sys
import time
import numpy as np
from hex_rules import HexState, RED, BLUE, EMPTY
import opponents as opp
from hex_ab import ABEngine


def play_game(engine, opp_agent, red_is_ab, size=11, tl=1.5, rng=None):
    """Return +1 if AB wins, -1 if opponent wins, 0 if draw (shouldn't happen)."""
    if rng is None:
        rng = np.random.default_rng(12345)
    state = HexState(size=size)
    while not state.is_terminal():
        if (state.player == RED and red_is_ab) or \
           (state.player == BLUE and not red_is_ab):
            mv, sc, d = engine.search(state.red, state.blue, state.player,
                                       time_limit=tl, verbose=False)
            if mv is None or mv < 0:
                mv = state.legal_moves()[0]
        else:
            mv = opp_agent.select(state, rng)
            if mv is None or mv < 0:
                mv = state.legal_moves()[0]
        state.play(mv)
    return 1 if (state.winner == RED and red_is_ab) or \
                (state.winner == BLUE and not red_is_ab) else -1


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    tl = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
    engine = ABEngine(size=11, scale=4.0)
    pool = [opp.RandomOpponent(), opp.BridgeGreedy(),
            opp.DijkstraGreedy(noise=0.0), opp.AlphaBetaOpponent(depth=3)]
    rng = np.random.default_rng(7)
    for agent in pool:
        wins = 0
        tot_depth = 0
        tot_t = 0.0
        n_moves = 0
        for g in range(games):
            red_is_ab = (g % 2 == 0)
            t0 = time.perf_counter()
            res = play_game(engine, agent, red_is_ab, tl=tl, rng=rng)
            tot_t += time.perf_counter() - t0
            if res > 0:
                wins += 1
            tot_depth += engine.last_depth
            n_moves += 1
        avg_d = tot_depth / max(1, n_moves)
        print(f"[eval] vs {agent.name:10s} AB win {wins:2d}/{games} "
              f"avgDepth={avg_d:.1f} avgGameTime={tot_t/games:.1f}s "
              f"(tl={tl}s/move)", flush=True)


if __name__ == "__main__":
    main()
