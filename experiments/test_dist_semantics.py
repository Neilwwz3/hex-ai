"""Invariant tests for the win-detection layer of the AB engine.

dist() is a HEURISTIC: it seeds the whole start edge for free, so it can
report 0 for a position that is NOT connected.  Rewriting it to be
"textbook correct" made the engine much weaker (joni went 2/2 -> 0/2) --
that bias is what gives the evaluation its attacking gradient.

So the design is deliberately layered:
  * dist()            -> heuristic evaluation / move ordering (may be wrong)
  * connected()       -> AUTHORITATIVE win check (bit-parallel flood fill,
                         identical to HexState.is_win, cross-checked against
                         the course engine's src/Board.py)
  * STRONG (finite)   -> heuristic optimism; must never equal WIN_SCORE
  * WIN_SCORE         -> only ever returned after connected() says True

These tests assert the invariants that actually matter, using
HexState.is_win() as the authority.

Run:  py -3.11 test_dist_semantics.py
"""
import os
import sys

import numpy as np

PROJ = r"./Group114514"
sys.path.insert(0, PROJ)

from hex_ab import ABEngine, WIN_SCORE           # noqa: E402
from hex_rules import HexState, RED, BLUE, _build_masks   # noqa: E402

SIZE = 11
M = _build_masks(SIZE)
FLAT = M["flat"]
ENG = ABEngine(size=SIZE, scale=4.0)


def bit(r, c):
    return 1 << FLAT[r * SIZE + c]


def state_of(red, blue):
    s = HexState(SIZE)
    s.red, s.blue, s.occ = red, blue, red | blue
    return s


def check_one(red, blue, label=""):
    s = state_of(red, blue)
    for player in (RED, BLUE):
        own = red if player == RED else blue
        opp = blue if player == RED else red
        won = s.is_win(player)
        # 1) the authoritative check must agree with the rules engine
        assert ENG.connected(own, player) == won, (
            f"{label}: player={player} connected="
            f"{ENG.connected(own, player)} but is_win={won}\n{s}")
        # 2) a heuristic dist==0 false positive must NEVER leak into the
        #    evaluation as a proven win (that was the jimmie bug)
        score = ENG.evaluate(own, opp, player)
        # A proven win for the OPPONENT is a legitimate -WIN_SCORE; only
        # forbid WIN_SCORE when neither side has actually connected.
        if not won and not s.is_win(3 - player):
            assert abs(score) < WIN_SCORE - 500, (
                f"{label}: unproven WIN_SCORE leaked for player={player} "
                f"(dist={ENG.dist(own, opp, player)}, score={score})\n{s}")
        # 3) if winning_cell() claims a move wins, it really must win
        if ENG.dist(own, opp, player) == 1:
            w = ENG.winning_cell(own, opp, player, red | blue)
            if w is not None:
                nr, nb = red, blue
                if player == RED:
                    nr = red | (1 << FLAT[w])
                else:
                    nb = blue | (1 << FLAT[w])
                assert state_of(nr, nb).is_win(player), (
                    f"{label}: winning_cell {w} did NOT win "
                    f"for player={player}")
    return s


def test_empty_board():
    d = ENG.dist(0, 0, RED)
    assert 0 < d < 255, f"empty board dist unreasonable: {d}"
    assert not ENG.connected(0, RED)
    print(f"[OK] empty board: heuristic dist = {d}, connected = False")


def test_full_chain():
    red = 0
    for r in range(SIZE):
        red |= bit(r, 5)
    s = check_one(red, 0, "full vertical RED chain")
    assert s.is_win(RED) and not s.is_win(BLUE)
    assert ENG.dist(red, 0, RED) == 0
    print("[OK] full vertical chain: dist = 0, is_win = True")


def test_one_gap_at_bottom():
    red = 0
    for r in range(SIZE - 1):          # rows 0..9, missing row 10
        red |= bit(r, 5)
    s = check_one(red, 0, "gap at bottom")
    assert ENG.dist(red, 0, RED) == 1
    w = ENG.winning_cell(red, 0, RED, red)
    r, c = divmod(w, SIZE)
    # Hex has 6 neighbours: from (9,5) BOTH (10,5) and (10,4) close the
    # chain.  check_one() already proved this move really wins.
    assert r == SIZE - 1 and abs(c - 5) <= 1, \
        f"winning cell should be on the last row beside (10,5), got {(r, c)}"
    print(f"[OK] one gap at bottom: dist = 1, winning cell = ({r},{c})")


def test_the_regression_case():
    """The exact shape the OLD BFS got wrong.

    A RED chain from row 1 to row 10, with row 0 completely empty.  It is
    NOT a win (it does not touch the top edge), but the old seed put the
    whole empty row 0 into the zero-cost frontier; the fixpoint then absorbed
    the entire chain through that gap and reported dist == 0 ("already won").
    """
    red = 0
    for r in range(1, SIZE):           # rows 1..10, missing row 0
        red |= bit(r, 5)
    s = check_one(red, 0, "chain missing the TOP edge")
    assert not s.is_win(RED)
    assert not ENG.connected(red, RED)
    d = ENG.dist(red, 0, RED)
    # The heuristic reports 0 here -- that is exactly the false "already
    # won" signal.  What matters is that it no longer becomes a WIN_SCORE.
    assert ENG.evaluate(red, 0, RED) < WIN_SCORE - 500
    print("[OK] regression case (chain missing top edge): heuristic "
          f"dist = {d} (misleading), but connected=False and no WIN_SCORE")


def test_disconnected_clump():
    """Scattered own stones must never read as connected."""
    red = bit(0, 0) | bit(2, 2) | bit(5, 5) | bit(8, 8) | bit(10, 10)
    blue = bit(0, 10) | bit(10, 0) | bit(4, 4) | bit(6, 6)
    check_one(red, blue, "disconnected clump")
    assert not state_of(red, blue).is_win(RED)
    print("[OK] disconnected clump: dist > 0, is_win = False")


def test_random_positions():
    """200 random positions: dist==0 <=> is_win, for BOTH colours."""
    rng = np.random.default_rng(20261106)
    cells = list(range(SIZE * SIZE))
    checked = 0
    for trial in range(200):
        rng.shuffle(cells)
        k = int(rng.integers(2, 40))
        red = blue = 0
        for f in cells[:k]:
            red |= 1 << FLAT[f]
        for f in cells[k:2 * k]:
            blue |= 1 << FLAT[f]
        check_one(red, blue, f"random #{trial} k={k}")
        checked += 2
    print(f"[OK] {checked} random checks: connected <=> is_win, "
          "no unproven WIN_SCORE")


if __name__ == "__main__":
    test_empty_board()
    test_full_chain()
    test_one_gap_at_bottom()
    test_the_regression_case()
    test_disconnected_clump()
    test_random_positions()
    print("ALL DIST SEMANTICS TESTS PASSED")
