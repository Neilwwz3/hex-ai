"""Validate the bit-parallel win_cells detector + check-extension draft.

win_cells(own, opp, player, occ) must return EXACTLY the set of empty cells f
for which connected(own | 1<<flat[f], player) is True (authoritative flood).
Any false positive would make us block a non-threat; any false negative would
make us miss a real must-block.  Both directions are asserted on thousands of
random positions, plus a few hand-crafted edge cases.
"""
import importlib.util
import random
import sys

import hex_rules

OLD_PATH = r"./Group114514/hex_ab.py"
NEW_PATH = r"./experiments/hex_ab_threat_draft.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


new = load("hex_ab_threat", NEW_PATH)
e = new.ABEngine(11)
n, W, full = 11, e.W, e.full
RED, BLUE = hex_rules.RED, hex_rules.BLUE


def brute_wins(own, opp, player, occ):
    out = 0
    for f in range(n * n):
        b = 1 << e.flat[f]
        if (occ >> e.flat[f]) & 1:
            continue
        if e.connected(own | b, player):
            out |= b
    return out


def check(red, blue, player, tag):
    own = red if player == RED else blue
    opp = blue if player == RED else red
    occ = red | blue
    got = e.win_cells(own, opp, player, occ)
    exp = brute_wins(own, opp, player, occ)
    assert got == exp, (
        f"{tag}: win_cells mismatch player={player}\n"
        f"  got-only={[divmod(e.padded_to_flat[b.bit_length()-1], n) for b in bits(got & ~exp)]}\n"
        f"  exp-only={[divmod(e.padded_to_flat[b.bit_length()-1], n) for b in bits(exp & ~got)]}"
    )
    # every reported cell really wins
    for b in bits(got):
        assert e.connected(own | b, player), f"{tag}: false positive"


def bits(x):
    while x:
        low = x & -x
        yield low
        x ^= low


# ---- hand-crafted edge cases ------------------------------------------- #
def bb(cells):
    v = 0
    for r, c in cells:
        v |= 1 << e.flat[r * n + c]
    return v


# empty board: no cell can connect top-bottom in one move (needs 11 stones)
check(0, 0, RED, "empty board RED")
check(0, 0, BLUE, "empty board BLUE")

# a full vertical chain missing exactly one cell -> that cell must win
chain = [(r, 5) for r in range(n) if r != 4]
check(bb(chain), 0, RED, "one-gap vertical")
# horizontal chain missing one cell -> BLUE wins there
chain_b = [(5, c) for c in range(n) if c != 4]
check(0, bb(chain_b), BLUE, "one-gap horizontal")

# both edges seeded, gap in the middle
check(bb([(0, 3), (1, 3), (2, 3), (4, 3), (5, 3)]), 0, RED, "edge-seeded")

# ---- randomized --------------------------------------------------------- #
random.seed(20261108)
checked = 0
for it in range(3000):
    s = hex_rules.HexState(n)
    cells = list(range(n * n))
    random.shuffle(cells)
    for i in range(random.randint(0, 70)):
        s.play(cells[i])
    # skip positions that already contain a win (terminal)
    if s.winner is not None:
        continue
    check(s.red, s.blue, RED, f"rand{it}-RED")
    check(s.red, s.blue, BLUE, f"rand{it}-BLUE")
    checked += 2

print(f"[OK] win_cells == brute connected() on {checked} random player-views "
      f"+ 5 crafted cases")

# ---- double threat is a PROVEN loss ------------------------------------ #
# Reproduce the v10 game-2 disaster: opponent has 2 independent winning cells.
import csv
f = r".\logs\log94.csv"
red = blue = 0
seq = []
for r in csv.reader(open(f, encoding="utf-8")):
    if len(r) < 5 or r[0] in ("0", "No"):
        continue
    try:
        x, y = int(r[2]), int(r[3])
    except ValueError:
        continue
    seq.append((r[1], x, y))
for who, x, y in seq[:44]:
    b = 1 << e.flat[x * n + y]
    if who == "OurAgent":
        red |= b
    else:
        blue |= b
occ = red | blue
w = e.win_cells(blue, red, BLUE, occ)
cells = [divmod(e.padded_to_flat[b.bit_length() - 1], n) for b in bits(w)]
print(f"[OK] v10 game2 ply-44 opponent winning cells = {cells}")
assert set(cells) == {(1, 10), (2, 10)}, "double threat not reproduced"
print("[OK] double threat (>=2 winning cells) detected -> proven loss")

print("\nALL THREAT-DETECTOR TESTS PASSED")
