"""Play real matches through the course engine (src/main.py).

    py -3.11 real_matches.py --games 2 --opps group6 group888 naive rita

Our agent is Group114514/PPOAgent.py, every other entry is an agent that
ships with the repository.  The winner is read back from the engine's own
log file (logs/log*.csv -> "0,<name>,End,Win,...").
"""

import argparse
import csv
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = "py -3.11"

AGENTS = {
    # name      : run string (relative to project root)
    "group6":   f"{PY} agents/Group6/AlphaBetaAgent.py",
    "group888": f"{PY} agents/Group888/BestAgent.py",
    "naive":    f"{PY} agents/DefaultAgents/NaiveAgent.py",
    "rita":     "java -jar agents/TestAgents/rita/rita.jar",
    "bob":      "agents/TestAgents/bob/bobagent",
    "jimmie":   "agents/TestAgents/jimmie/Agentjimmie",
    "alice":    "agents/TestAgents/alice/alice",
    "joni":     "agents/TestAgents/joni/joniagent",
    "oldmcts":  f"{PY} Group114514/MCTSAgent.py",
}


def our_cmd(model=None, time_limit=2.0, extra=""):
    cmd = f"{PY} Group114514/PPOAgent.py --time-limit {time_limit}"
    if model:
        cmd += f" --model {model}"
    if extra:
        cmd += f" {extra}"
    return cmd


def run_one(our_cmd_str, opp_cmd_str, opp_name, board_size=11,
            our_is_red=True, timeout=900, verbose=False):
    logs_before = set(glob.glob(os.path.join(ROOT, "logs", "*.csv")))
    p1, p2 = (our_cmd_str, opp_cmd_str) if our_is_red \
        else (opp_cmd_str, our_cmd_str)
    cmd = (f'{PY} src/main.py b={board_size} '
           f'"a=OurAgent;{p1}" "a={opp_name};{p2}"')
    if verbose:
        cmd += " -v"
    else:
        cmd += " -l"          # log to csv so we can read the winner
    proc = subprocess.run(cmd, cwd=ROOT, shell=True, capture_output=True,
                          text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    winner = None
    logs_after = set(glob.glob(os.path.join(ROOT, "logs", "*.csv")))
    new_logs = logs_after - logs_before
    for lp in new_logs:
        try:
            with open(lp, encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if len(row) >= 4 and row[2] == "End":
                        winner = row[1]
                        reason = row[3]
                        break
        except Exception:
            pass
        try:
            os.remove(lp)
        except Exception:
            pass
    if winner is None and ("has won" in out):
        for line in out.splitlines():
            if "has won" in line:
                winner = line.split("Game over.")[-1].split(" has won")[0].strip()
                break
    return winner, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2,
                    help="games per opponent (colours alternate)")
    ap.add_argument("--opps", nargs="*", default=list(AGENTS))
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--time-limit", type=float, default=2.0)
    ap.add_argument("--board-size", type=int, default=11)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=4)
    args = ap.parse_args()

    me = our_cmd(args.model, args.time_limit,
                 extra=f"--channels {args.channels} --blocks {args.blocks}")
    summary = {}
    for opp in args.opps:
        if opp not in AGENTS:
            print(f"[skip] unknown opponent {opp}")
            continue
        wins = losses = unknown = 0
        for g in range(args.games):
            our_red = (g % 2 == 0)
            t0 = time.time()
            try:
                winner, out = run_one(me, AGENTS[opp], opp,
                                      board_size=args.board_size,
                                      our_is_red=our_red,
                                      verbose=args.verbose)
            except subprocess.TimeoutExpired:
                print(f"[{opp}] game {g}: TIMEOUT"); unknown += 1; continue
            dt = time.time() - t0
            if winner == "OurAgent":
                wins += 1
                res = "WIN "
            elif winner == opp:
                losses += 1
                res = "LOSS"
            else:
                unknown += 1
                res = f"??? ({winner})"
            print(f"[{opp:>8s}] game {g} (we are "
                  f"{'RED' if our_red else 'BLUE'}): {res}  {dt:.0f}s",
                  flush=True)
            if res.startswith("???"):
                tail = "\n".join(out.splitlines()[-15:])
                print("---- engine output tail ----\n" + tail)
        summary[opp] = (wins, losses, unknown)
        print(f"== {opp}: {wins}W {losses}L {unknown}? "
              f"({args.games} games)", flush=True)

    print("\n===== summary =====")
    all_ok = True
    for opp, (w, l, u) in summary.items():
        rate = w / max(1, w + l + u)
        flag = "PASS" if (u == 0 and l == 0) else "FAIL"
        if flag == "FAIL":
            all_ok = False
        print(f"{opp:>9s}: {w}/{w+l+u}  ({rate:.0%})  {flag}")
    print("ALL OPPONENTS BEATEN" if all_ok else "not all beaten yet")


if __name__ == "__main__":
    main()
