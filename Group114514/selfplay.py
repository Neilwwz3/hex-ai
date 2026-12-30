"""Self-play / match rollout engine shared by the trainer workers."""

from typing import Callable, Optional

import numpy as np

from hex_rules import HexState, RED, BLUE
from mcts import MCTS
from ppo import Transition, Trajectory


def _choose_temperature(n_moves: int, temp_threshold: int, temperature: float):
    return temperature if n_moves < temp_threshold else 0.0


def play_game(mcts: MCTS,
              rng: np.random.Generator,
              n_sims: int,
              size: int = 11,
              opponent: Optional[Callable] = None,
              opponent_colour: int = BLUE,
              temperature: float = 1.0,
              temp_threshold: int = 16,
              add_noise: bool = True,
              collect_for: Optional[int] = None,
              max_moves: int = 200,
              c_puct: float = None,
              max_seconds: float = 600.0):
    """Play one game.

    ``opponent`` is None  -> self-play (both sides use MCTS).
    otherwise             -> MCTS plays ``collect_for`` (or the other colour)
                             and ``opponent`` plays the remaining side.

    Returns (Trajectory, winner, n_moves).
    """
    state = HexState(size)
    traj = Trajectory()
    if collect_for is None:
        collect_for = RED if opponent is not None else None

    import time as _time
    _t0 = _time.perf_counter()
    steps = 0
    while not state.is_terminal() and steps < max_moves:
        if _time.perf_counter() - _t0 > max_seconds:
            break                      # never let one game stall the pool
        steps += 1
        use_mcts = (opponent is None) or (state.player == collect_for)
        if use_mcts:
            temp = _choose_temperature(len(state.moves), temp_threshold, temperature)
            visits, action, value, logp = mcts.search(
                state, n_sims=n_sims, rng=rng, add_noise=add_noise,
                temperature=temp, c_puct=c_puct)
            if action < 0:
                break
            tot = visits.sum()
            target = visits / tot if tot > 0 else visits
            record = (collect_for is None) or (state.player == collect_for)
            if record:
                traj.steps.append(Transition(
                    state=state.to_tensor(state.player),
                    action=int(action),
                    logp_old=float(logp),
                    value_old=float(value),
                    mcts_target=target.astype(np.float32),
                    player=state.player,
                ))
        else:
            action = opponent.select(state, rng)
            if action is None or action < 0:
                break
        action = int(action)
        # guard: never overwrite an occupied cell
        if (state.occ >> state._idx["flat"][action]) & 1:
            lm = state.legal_moves()
            if not lm:
                break
            action = lm[int(rng.integers(len(lm)))]
        state.play(action)

    if state.winner is None:
        # game hit max_moves: fall back to whoever leads (should not happen)
        state.winner = state.winner_of()
    traj.winner = state.winner if state.winner is not None else RED
    return traj, traj.winner, len(state.moves)


def evaluate_match(mcts: MCTS, opponent, rng, n_games: int, size: int = 11,
                   n_sims: int = 200, mcts_colour: int = RED,
                   swap_sides: bool = True, c_puct: float = None,
                   max_moves: int = 400) -> dict:
    """Play ``n_games`` vs one opponent. Returns win / loss / draw counts."""
    wins = losses = 0
    for g in range(n_games):
        my_colour = mcts_colour
        if swap_sides and (g % 2 == 1):
            my_colour = BLUE if mcts_colour == RED else RED
        opp_colour = BLUE if my_colour == RED else RED
        try:
            opponent.reset(opp_colour)
        except Exception:
            pass
        _, winner, _ = play_game(
            mcts, rng, n_sims=n_sims, size=size, opponent=opponent,
            opponent_colour=opp_colour, temperature=0.0, temp_threshold=0,
            add_noise=False, collect_for=my_colour, max_moves=max_moves,
            c_puct=c_puct)
        if winner == my_colour:
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "losses": losses, "games": n_games}
