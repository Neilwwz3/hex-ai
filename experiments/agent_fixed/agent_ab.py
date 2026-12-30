"""Container build of the Group114514 competition agent (AB search engine).

Pure alpha-beta + connection-race heuristic -- no neural net, so it starts
instantly and uses the CPU time budget for *search depth* instead of CNN
inference.  Speaks the same TCP socket protocol as the course engine as the
MCTS agent, so it drops into run_match.sh with no engine changes.

Inside the Docker image:
  * the course project is mounted at /app
  * this script is mounted at /agent/agent_ab.py
  * (no weights needed)
"""

import argparse
import os
import socket
import sys
import time

# Pure-AMD box: not strictly needed without torch, but harmless and keeps the
# BLAS backend honest if numpy uses MKL.
os.environ.setdefault("MKL_DEBUG_CPU_TYPE", "5")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))   # /agent
PROJ = "/app/Group114514"
for _p in (HERE, PROJ):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hex_rules import HexState, RED, BLUE      # noqa: E402
from hex_ab import ABEngine                     # noqa: E402


class ABAgent:
    HOST = "127.0.0.1"
    PORT = 1234
    MATCH_TIME = 5 * 60.0        # engine limit per player, seconds
    SAFETY = 0.85                # never plan to use more than 85% of it

    def __init__(self, board_size=11, time_limit=18.0, scale=4.0,
                 max_depth=14, verbose=True, model_path=None):
        self.board_size = board_size
        self.base_time_limit = float(time_limit)
        self.max_depth = max_depth
        self.verbose = verbose
        self.engine = ABEngine(size=board_size, scale=scale)
        self.colour = None
        self.start_time = time.time()
        self.moves_made = 0
        # Sum of OUR OWN thinking time only.  The course engine keeps a
        # separate cumulative clock for each player (Game._flip_turn adds
        # each move's recv() duration to that player's 'time'); the opponent's
        # thinking never consumes our 300s.  Budgeting against wall-clock
        # since START was the bug: it counted alice's ~15s/move too, so by
        # move ~11 we wrongly believed 255s had elapsed and dropped to a
        # permanent 0.25s blitz -- exactly when the game is decided.
        self.my_time_used = 0.0
        # A real 11x11 game ends after ~24 of MY moves.  Spread our own
        # 255s safety budget evenly -> ~10.6s/move, FULL strength all game.
        self.per_move = self.MATCH_TIME * self.SAFETY / 24.0
        # The course engine broadcasts CHANGE;SWAP to BOTH agents.  When we
        # initiate the swap we already flip locally, so the echoed broadcast
        # must be ignored exactly once (otherwise the colour flips back).
        self._pending_swap = False
        # The pie rule may be used ONCE, on turn 2 only (Move.is_valid_move
        # checks `turn == 2`).  If the opponent swaps we become BLUE with a
        # one-stone board, which used to make us send a SECOND SWAP and get
        # an instant "Illegal move" loss.
        self._can_swap = False
        # TCP is a stream: recv() can split or coalesce protocol lines.
        self._buf = ""

    # ------------------------------------------------------------------ #
    def pid(self, colour=None):
        c = self.colour if colour is None else colour
        return RED if c == "R" else BLUE

    def _log(self, msg):
        try:
            with open(os.path.join(HERE, "agent_err.log"), "a",
                      encoding="utf-8") as f:
                f.write(msg + "\n")
        except Exception:
            pass

    def run(self):
        self.s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.s.connect((self.HOST, self.PORT))
        self._log("connected")
        try:
            while True:
                data = self.s.recv(4096)
                if not data:
                    break
                self._buf += data.decode("utf-8", errors="replace")
                # Only parse COMPLETE lines; a half-message must stay in the
                # buffer until the rest arrives.  A single recv may also hold
                # several messages, so loop until no newline is left.
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    self._log("recv " + repr(line[:200]))
                    try:
                        if self.interpret_data(line):
                            return
                    except Exception:
                        import traceback
                        self._log("EXC " + traceback.format_exc())
                        raise
        finally:
            try:
                self.s.close()
            except Exception:
                pass

    def interpret_data(self, data):
        # `data` is one complete protocol line (see run()).
        messages = [x.split(";") for x in data.strip().split("\n")
                    if x.strip()]
        for s in messages:
            if not s or not s[0]:
                continue
            if s[0] == "START":
                self.board_size = int(s[1])
                self.colour = s[2]
                self.board = HexState(self.board_size)
                self.start_time = time.time()
                self.moves_made = 0
                self.my_time_used = 0.0
                self._pending_swap = False
                self._can_swap = (self.colour == "B")
                if self.verbose:
                    print(f"[ABAgent] start size={self.board_size} "
                          f"colour={self.colour}", flush=True)
                if self.colour == "R":
                    self.make_move()
            elif s[0] == "END":
                return True
            elif s[0] == "CHANGE":
                # Format: CHANGE;<x,y|SWAP>;<board>;<next_player>
                # s[2] is the engine's authoritative board.  Rebuilding from
                # it is strictly safer than replaying moves locally (which
                # breaks on swapped colours and echoed moves).
                if len(s) > 1 and s[1] == "SWAP":
                    # A swap has now been consumed by the game -- NEVER try
                    # to send another one (only turn 2 is legal).
                    self._can_swap = False
                    # CHANGE;SWAP is broadcast to BOTH agents.  If we
                    # initiated it, make_move() already flipped locally --
                    # consume the echo instead of flipping a second time.
                    if self._pending_swap:
                        self._pending_swap = False
                    else:
                        self._apply_swap()   # opponent swapped
                if len(s) > 2 and "," in s[2]:
                    try:
                        self._rebuild_board(s[2])
                    except Exception:
                        import traceback
                        self._log("REBUILD EXC " + traceback.format_exc())
                if len(s) > 3 and s[3] == self.colour:
                    self.make_move()
        return False

    def _apply_swap(self):
        self.colour = self.opp_colour()
        self.board.player = self.pid(self.opp_colour())
        if self.verbose:
            print("[ABAgent] opponent swapped, we are now "
                  f"{self.colour}", flush=True)

    def opp_colour(self):
        return "B" if self.colour == "R" else "R"

    def _rebuild_board(self, board_str: str):
        """Rebuild our bitboards from the engine's AUTHORITATIVE board string.

        CHANGE messages carry ``print_board()`` output: rows joined by ',',
        each char is 'R', 'B' or '0' (see src/Board.py and src/Colour.py).
        Reconstructing from it avoids every state-sync hazard: inferring who
        just moved from next_player, double-applying our own move when the
        engine echoes it back, and swap colour flips.  The board string IS
        the truth; our incremental replay is not.
        """
        red = blue = 0
        flat = self.board._idx["flat"]
        n = self.board_size
        for i, line in enumerate(board_str.split(",")):
            if i >= n:
                break
            for j, ch in enumerate(line):
                if j >= n:
                    break
                if ch == "R":
                    red |= 1 << flat[i * n + j]
                elif ch == "B":
                    blue |= 1 << flat[i * n + j]
        self.board.red = red
        self.board.blue = blue
        self.board.occ = red | blue
        # only the length of `moves` is used (time budget / swap detection)
        self.board.moves = [0] * (bin(red).count("1") + bin(blue).count("1"))
        self.board.winner = None
        self.board.player = self.pid()
        if self.verbose:
            print(f"[ABAgent] sync R={bin(red).count('1')} "
                  f"B={bin(blue).count('1')} "
                  f"ply={len(self.board.moves)} me={self.colour}",
                  flush=True)

    # ------------------------------------------------------------------ #
    def _time_budget(self) -> float:
        """Per-move wall-clock budget, charged ONLY against our own clock.

        The course engine (src/Game.py) keeps a SEPARATE cumulative clock per
        player: ``_flip_turn`` adds that move's ``recv()`` duration to the
        player's own 'time', and ``_get_move`` hands
        ``MAXIMUM_TIME - own_time`` to socket.settimeout().  So the opponent's
        15s/move never consumes any of our 300s.

        The previous implementation used ``time.time() - self.start_time``
        (WALL clock since START, which includes the opponent's thinking).
        By move ~11 that crossed 255s and the budget collapsed to a permanent
        0.25s blitz -- depth 1-2 for the entire ENDGAME, exactly where a
        strong opponent's connection is formed and must be blocked.  That is
        why raising --time-limit (v8 -> v9) changed nothing: it only lifted
        the opening; the decisive endgame stayed at 0.25s.

        Fix: accumulate our OWN measured search time (``my_time_used``) and
        budget against it.  ~24 of my moves per game -> ~10.6s/move at full
        strength for the WHOLE game, with a taper only when the budget really
        runs low.
        """
        remaining = self.MATCH_TIME * self.SAFETY - self.my_time_used
        if remaining <= 2.0:
            return 0.25
        # Flat FULL-strength budget for the whole game (opening AND endgame).
        # Estimating "moves left" from empty cells is unreliable in Hex: a
        # game ends when someone connects, typically with ~60% of the board
        # still empty, so any such estimate needlessly tapers the midgame.
        # Instead spend a constant per_move and taper only when our own clock
        # is genuinely low (reserve enough for 3 more moves).
        budget = min(self.base_time_limit, self.per_move)
        if remaining < 3.0 * budget:
            budget = max(0.35, remaining / 3.0)
        return float(budget)

    def make_move(self):
        if self.board.is_terminal():
            return
        if self._can_swap and len(self.board.moves) == 1:
            self._can_swap = False
            if self._should_swap():
                self.s.sendall(b"SWAP\n")
                self._pending_swap = True
                self._apply_swap()
                self.moves_made += 1
                return

        budget = self._time_budget()
        _t_move = time.time()
        # Derive the side to move from OUR colour, never from a locally
        # replayed HexState.player (that was the desync source).
        action, score, depth = self.engine.search(
            self.board.red, self.board.blue, self.pid(),
            time_limit=budget, max_depth=self.max_depth, verbose=self.verbose)
        if action is None or action < 0:
            lm = self.board.legal_moves()
            action = lm[len(lm) // 2]
        r, c = divmod(int(action), self.board_size)
        dt = time.time() - _t_move
        # Charge OUR OWN thinking time only.  The course measures from its
        # recv() until our answer arrives, so add a small cushion (socket +
        # Python overhead) to keep my_time_used a conservative over-estimate.
        self.my_time_used += dt + 0.15
        if self.verbose:
            print(f"[ABAgent] move {r},{c} score={score:+.1f} depth={depth} "
                  f"budget={budget:.2f}s used={dt:.2f}s", flush=True)
        self.s.sendall(bytes(f"{r},{c}\n", "utf-8"))
        # NO local replay: the next CHANGE carries the authoritative board.
        # Replaying here used to leave `winner` set / `player` flipped and
        # made the engine evaluate the position from the WRONG colour.
        self.moves_made += 1

    def _should_swap(self) -> bool:
        """Swap iff the opponent's opening move is not a weak (peripheral) one.

        Standard Hex rule: BLUE should take RED's stone whenever RED's first
        move is any good (central) cell, and keep the natural advantage only
        if RED blundered into a corner/edge.  We swap unless the move is in
        the outermost ring of the board.

        The board is rebuilt from the engine's authoritative string, so the
        opening stone is read from the bitboard rather than from ``moves``.
        """
        n = self.board_size
        flat = self.board._idx["flat"]
        stones = self.board.red | self.board.blue
        last = -1
        for f in range(n * n):
            if (stones >> flat[f]) & 1:
                last = f
                break
        if last < 0:
            return False
        r, c = divmod(last, n)
        peripheral = (r <= 1 or r >= n - 2 or c <= 1 or c >= n - 2)
        return not peripheral


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None,
                    help="ignored (AB needs no weights)")
    ap.add_argument("--time-limit", type=float, default=18.0)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--max-depth", type=int, default=14)
    ap.add_argument("--board-size", type=int, default=11)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "agent_err.log"), "a", encoding="utf-8") as f:
            f.write("BOOT argv=" + str(sys.argv) + "\n")
    except Exception:
        pass
    a = parse_args()
    agent = ABAgent(board_size=a.board_size, time_limit=a.time_limit,
                    scale=a.scale, max_depth=a.max_depth,
                    verbose=not a.quiet, model_path=a.model)
    agent.run()
