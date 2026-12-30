"""Regression test for the per-player time-clock fix.

The course engine (src/Game.py) charges each player ONLY its own move times.
The old ABAgent._time_budget budgeted against wall-clock-since-START, which
included the opponent's ~15s/move, and collapsed to a 0.25s blitz by move 11.

This test simulates a full game and asserts:
  * every one of ~24 of OUR moves gets a >= 8s budget (full-strength search),
  * our own cumulative clock never exceeds MAXIMUM_TIME (300s),
  * the old wall-clock formula really would have collapsed (documents the bug).
"""
import ast
import importlib.util
import os
import pathlib
import sys
import types

WS = pathlib.Path(__file__).resolve().parent
PROJ = pathlib.Path(r"./Group114514")

# The agent imports numpy + hex_rules at module load; stub numpy only if the
# real one is unavailable, and put the project dir on sys.path for hex_rules.
sys.path.insert(0, str(PROJ))
try:
    import numpy  # noqa: F401
except ImportError:
    sys.modules["numpy"] = types.ModuleType("numpy")

spec = importlib.util.spec_from_file_location(
    "agent_ab_under_test", WS / "agent_fixed" / "agent_ab.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# Minimal stand-in for HexState: only .size and .moves are read by the budget.
class FakeBoard:
    size = 11

    def __init__(self):
        self.moves = []


def make_agent():
    a = mod.ABAgent(board_size=11, time_limit=18.0, verbose=False)
    a.board = FakeBoard()
    a.my_time_used = 0.0
    return a


def simulate(agent, n_moves, actual_search_fraction=0.82):
    """Play n_moves of OUR moves.  The engine's hard deadline is 0.93*t and
    its soft deadline 0.75*t, so a search consumes ~0.82 of the budget."""
    budgets = []
    for k in range(n_moves):
        b = agent._time_budget()
        budgets.append(b)
        used = b * actual_search_fraction + 0.15   # charge as make_move does
        agent.my_time_used += used
        # two stones appear on the board per full round (mine + opponent's)
        agent.board.moves.extend([0, 0])
    return budgets


def main():
    # ---- syntax check on the real project copy too ----
    src = (WS / "agent_fixed" / "agent_ab.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "my_time_used" in src, "fix not present in agent source"

    agent = make_agent()
    budgets = simulate(agent, 24)

    print("per-move budget over 24 of OUR moves:")
    for i in range(0, 24, 4):
        print(f"  move {i+1:2d}-{i+4:2d}: " +
              " ".join(f"{b:5.2f}s" for b in budgets[i:i + 4]))

    print(f"\nmin budget   = {min(budgets):.2f}s   (old bug: 0.25s)")
    print(f"max budget   = {max(budgets):.2f}s")
    print(f"our own clock= {agent.my_time_used:.1f}s / 300s limit")
    print(f"SAFETY budget= {agent.MATCH_TIME * agent.SAFETY:.1f}s")

    assert min(budgets) >= 8.0, "budget still collapses into a blitz"
    assert agent.my_time_used < 300.0, "would exceed the per-player clock"
    assert all(b <= agent.base_time_limit for b in budgets)

    # ---- document the OLD formula against the same simulated timeline ----
    # wall clock includes opponent ~15s/move before our turn
    old = []
    for k in range(24):
        wall = k * (10.6 + 15.0)          # our + opponent per round
        rem = 300.0 * 0.85 - wall
        old.append(0.25 if rem <= 5 else min(18.0, max(0.35, rem / 10)))
    print(f"\nOLD wall-clock formula: budget from move "
          f"{next(i+1 for i, b in enumerate(old) if b <= 0.25)} onward = "
          f"0.25s (blitz)  <-- root cause of the alice endgame collapse")
    assert min(old) <= 0.25

    # ---- long-game safety: 40 of our moves must still never time out ----
    long_agent = make_agent()
    long_budgets = simulate(long_agent, 40)
    print(f"\n40-move stress: own clock = {long_agent.my_time_used:.1f}s, "
          f"final budget = {long_budgets[-1]:.2f}s")
    assert long_agent.my_time_used < 300.0, "long game would time out"

    print("\nALL TIME-BUDGET ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
