"""Container build of the Group114514 competition agent (PPO net + MCTS).

Inside the Docker image:
  * the course project is mounted at /app
  * this script is mounted at /agent/agent_docker.py
  * the active weights are mounted at /weights/latest.pth
Run by the course engine exactly like the Windows agent (socket protocol).
"""

import argparse
import os
import socket
import sys
import time

# Pure-AMD box: stop Intel MKL from disabling AVX2 optimizations on non-Intel
# CPUs (torch's default BLAS backend would otherwise run 1.5-3x slower).
os.environ.setdefault("MKL_DEBUG_CPU_TYPE", "5")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))   # /agent
PROJ = "/app/Group114514"
for _p in (HERE, PROJ):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hex_rules import HexState, RED, BLUE      # noqa: E402
from mcts import MCTS                          # noqa: E402
from net import HexNet                         # noqa: E402

DEFAULT_MODEL = "/weights/latest.pth"


class PPOAgent:
    HOST = "127.0.0.1"
    PORT = 1234
    MATCH_TIME = 5 * 60.0        # engine limit per player, seconds
    SAFETY = 0.85                # never plan to use more than 85% of it

    def __init__(self, board_size=11, model_path=None, time_limit=2.5,
                 max_sims=100000, c_puct=1.5, channels=32, blocks=3,
                 swap_margin=0.05, verbose=True,
                 heur_weight=0.45, heur_scale=4.0, rollout=0,
                 heur_prior=False):
        self.board_size = board_size
        self.model_path = model_path or DEFAULT_MODEL
        self.base_time_limit = time_limit
        self.max_sims = max_sims
        self.c_puct = c_puct
        self.swap_margin = swap_margin
        self.verbose = verbose
        self.heur_weight = heur_weight
        self.heur_scale = heur_scale
        self.rollout = rollout
        self.heur_prior = heur_prior

        # More threads -> faster CNN forward -> more MCTS sims per time budget.
        torch.set_num_threads(max(2, min(16, os.cpu_count() or 4)))
        self.device = torch.device("cpu")
        self.net = HexNet(board_size, channels, blocks)
        if os.path.exists(self.model_path):
            self.net.load_state_dict(
                torch.load(self.model_path, map_location="cpu"))
            if self.verbose:
                print(f"[PPOAgent] loaded {self.model_path}", flush=True)
        else:
            print(f"[PPOAgent] WARNING: no model at {self.model_path}, "
                  f"running with random weights", flush=True)
        self.net.eval()
        self.mcts = MCTS(self.net, device=self.device, c_puct=c_puct,
                         heur_weight=heur_weight, heur_scale=heur_scale,
                         rollout=rollout, heur_prior=heur_prior)
        with torch.no_grad():
            self.net(torch.zeros(1, 4, board_size, board_size))

        self.colour = None
        self.start_time = time.time()
        self.moves_made = 0

    # ------------------------------------------------------------------ #
    def pid(self, colour=None):
        c = self.colour if colour is None else colour
        return RED if c == "R" else BLUE

    # ------------------------------------------------------------------ #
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
                self._log("recv " + repr(data[:120]))
                try:
                    if self.interpret_data(data):
                        break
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
        messages = data.decode("utf-8").strip().split("\n")
        messages = [x.split(";") for x in messages]
        for s in messages:
            if not s or not s[0]:
                continue
            if s[0] == "START":
                self.board_size = int(s[1])
                self.colour = s[2]
                self.board = HexState(self.board_size)
                self.start_time = time.time()
                self.moves_made = 0
                self.can_swap = (self.colour == "B")
                if self.verbose:
                    print(f"[PPOAgent] start size={self.board_size} "
                          f"colour={self.colour}", flush=True)
                if self.colour == "R":
                    self.make_move()
            elif s[0] == "END":
                return True
            elif s[0] == "CHANGE":
                if len(s) > 1 and s[1] == "SWAP":
                    self._apply_swap()
                elif len(s) > 1 and s[1]:
                    try:
                        x, y = s[1].split(",")
                        mover = "R" if (len(s) > 3 and s[3] == "B") else "B"
                        self.board.player = self.pid(mover)
                        self.board.play(int(x) * self.board_size + int(y))
                    except Exception:
                        pass
                if len(s) > 3 and s[3] == self.colour:
                    self.make_move()
        return False

    def _apply_swap(self):
        self.colour = self.opp_colour()
        self.board.player = self.pid(self.opp_colour())
        if self.verbose:
            print("[PPOAgent] opponent swapped, we are now "
                  f"{self.colour}", flush=True)

    def opp_colour(self):
        return "B" if self.colour == "R" else "R"

    # ------------------------------------------------------------------ #
    def _time_budget(self) -> float:
        empty = self.board.size * self.board.size - len(self.board.moves)
        my_moves_left = max(4, (empty + 1) // 2)
        remaining = self.MATCH_TIME * self.SAFETY - (time.time() -
                                                     self.start_time)
        if remaining <= 5:
            return 0.25
        return float(min(self.base_time_limit,
                         max(0.35, remaining / my_moves_left)))

    def make_move(self):
        if self.board.is_terminal():
            return
        if self.colour == "B" and len(self.board.moves) == 1:
            if self._should_swap():
                self.s.sendall(b"SWAP\n")
                self._apply_swap()
                self.moves_made += 1
                return

        budget = self._time_budget()
        rng = np.random.default_rng(12345 + self.moves_made)
        _t_move = time.time()
        visits, action, value, _ = self.mcts.search(
            self.board, n_sims=self.max_sims, rng=rng, add_noise=False,
            temperature=0.0, time_limit=budget, c_puct=self.c_puct)
        if action < 0:
            lm = self.board.legal_moves()
            action = lm[len(lm) // 2]
        r, c = divmod(int(action), self.board_size)
        if self.verbose:
            print(f"[PPOAgent] move {r},{c}  value={value:+.3f} "
                  f"budget={budget:.2f}s", flush=True)
        self.s.sendall(bytes(f"{r},{c}\n", "utf-8"))
        self.board.player = self.pid()
        self.board.play(int(action))
        self.moves_made += 1

    def _should_swap(self) -> bool:
        try:
            with torch.no_grad():
                x = torch.from_numpy(
                    self.board.to_tensor(self.pid())).unsqueeze(0)
                _, v = self.net(x)
                val = float(v.item())
            if self.heur_weight > 0:
                from hex_heur import race_value
                h = race_value(self.board, self.pid(), self.heur_scale)
                val = ((1.0 - self.heur_weight) * val +
                       self.heur_weight * h)
        except Exception:
            return False
        return (-val) > (val + self.swap_margin)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--time-limit", type=float, default=2.5)
    ap.add_argument("--sims", type=int, default=100000)
    ap.add_argument("--c-puct", type=float, default=1.5)
    # MUST match the trained weights (32x3) -- these are the defaults here.
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--board-size", type=int, default=11)
    ap.add_argument("--heur-weight", type=float, default=0.45)
    ap.add_argument("--heur-scale", type=float, default=4.0)
    ap.add_argument("--rollout", type=int, default=0,
                    help="rollouts per MCTS leaf (0 = net value only)")
    ap.add_argument("--heur-prior", action="store_true",
                    help="use the connection-race heuristic as the MCTS prior "
                         "instead of the network logits")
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
    agent = PPOAgent(board_size=a.board_size, model_path=a.model,
                     time_limit=a.time_limit, max_sims=a.sims,
                     c_puct=a.c_puct, channels=a.channels,
                     blocks=a.blocks, verbose=not a.quiet,
                     heur_weight=a.heur_weight, heur_scale=a.heur_scale,
                     rollout=a.rollout, heur_prior=a.heur_prior)
    agent.run()
