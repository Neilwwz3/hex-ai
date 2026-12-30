"""Offline regression test for the course-engine socket protocol.

Reproduces the two bugs found in the Docker logs without starting Docker:

1. log41.csv -- opponent swaps on turn 2, we become BLUE, and our old code
   sent a SECOND "SWAP" -> "Illegal move" loss.
2. TCP framing -- a recv() that splits one protocol line in half must not
   make us parse a truncated message.

Run:  py -3.11 test_protocol.py
"""
import os
import sys

WS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(WS, "agent_fixed"))
# agent_ab.py imports hex_rules / hex_ab from /app/Group114514 in the
# container; locally they live in the course project directory.
sys.path.insert(0, r"./Group114514")

import agent_ab  # noqa: E402


class FakeSocket:
    def __init__(self):
        self.sent = []

    def sendall(self, b):
        self.sent.append(b.decode("utf-8").strip())


class FakeEngine:
    def search(self, red, blue, player, time_limit=None,
               max_depth=None, verbose=False):
        # always answer with an empty central-ish cell, and record which
        # colour the agent believes it is playing
        self.last_player = player
        return 5 * 11 + 6, 0.0, 1


def board_with(*stones):
    """stones: (row, col, 'R'|'B') -> course print_board() string."""
    g = [["0"] * 11 for _ in range(11)]
    for r, c, ch in stones:
        g[r][c] = ch
    return ",".join("".join(row) for row in g)


def make_agent(colour="R"):
    a = agent_ab.ABAgent(board_size=11, time_limit=0.1, verbose=False)
    a.s = FakeSocket()
    a.engine = FakeEngine()
    a.interpret_data(f"START;11;{colour}")
    return a


def test_opponent_swap_no_second_swap():
    a = make_agent("R")
    assert a.s.sent == ["5,6"], a.s.sent          # RED opening move

    # echo of our own move: next player is BLUE, we must NOT move
    a.interpret_data(f"CHANGE;5,6;{board_with((5, 6, 'R'))};B")
    assert len(a.s.sent) == 1, a.s.sent

    # opponent (BLUE) legally swaps on turn 2.  We become BLUE and must
    # answer with a NORMAL move, never another SWAP.
    a.interpret_data(f"CHANGE;SWAP;{board_with((5, 6, 'B'))};B")
    assert a.colour == "B", a.colour
    assert "SWAP" not in a.s.sent, "sent a second SWAP -> Illegal move"
    assert len(a.s.sent) == 2, a.s.sent
    print("[OK] opponent swap: no second SWAP, colour =", a.colour)


def test_we_swap_once():
    a = make_agent("B")
    assert a.s.sent == []                          # BLUE waits for RED
    # RED opens in the centre -> we take the stone
    a.interpret_data(f"CHANGE;5,5;{board_with((5, 5, 'R'))};B")
    assert "SWAP" in a.s.sent, a.s.sent
    assert a.colour == "R", a.colour
    # our own SWAP is echoed back; it must NOT flip us a second time
    a.interpret_data(f"CHANGE;SWAP;{board_with((5, 5, 'B'))};B")
    assert a.colour == "R", a.colour
    print("[OK] our swap: exactly one SWAP, colour stays", a.colour)


def test_board_rebuild_and_no_local_replay():
    a = make_agent("R")
    # authoritative board: 3 red + 3 blue stones
    b = board_with((5, 5, "R"), (4, 5, "R"), (3, 5, "R"),
                   (0, 0, "B"), (0, 1, "B"), (0, 2, "B"))
    a.interpret_data(f"CHANGE;0,2;{b};R")
    assert bin(a.board.red).count("1") == 3
    assert bin(a.board.blue).count("1") == 3
    assert len(a.board.moves) == 6
    assert a.board.winner is None
    # no local replay: making a move must not add a 7th stone
    before = a.board.red | a.board.blue
    a.interpret_data(f"CHANGE;0,3;{b};R")
    assert (a.board.red | a.board.blue) == before
    print("[OK] board rebuild: authoritative stones, zero local replay")


def test_tcp_half_packet():
    """Split one CHANGE line across two recv() chunks."""
    a = agent_ab.ABAgent(board_size=11, time_limit=0.1, verbose=False)
    b = board_with((0, 0, "B"))
    full = f"START;11;R\nCHANGE;0,0;{b};R\n"
    cut = full.index(";0,0;") + 20
    chunks = [full[:cut], full[cut:]]

    # emulate run()'s buffering loop without a real socket
    for chunk in chunks:
        a._buf += chunk
        while "\n" in a._buf:
            line, a._buf = a._buf.split("\n", 1)
            a.s = getattr(a, "s", None) or FakeSocket()
            a.engine = getattr(a, "engine", None) or FakeEngine()
            a.interpret_data(line)
    assert len(a.s.sent) == 2, a.s.sent      # START move + CHANGE move
    print("[OK] TCP half-packet: both complete lines parsed")


if __name__ == "__main__":
    test_opponent_swap_no_second_swap()
    test_we_swap_once()
    test_board_rebuild_and_no_local_replay()
    test_tcp_half_packet()
    print("ALL PROTOCOL TESTS PASSED")
