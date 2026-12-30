"""Play real matches through the course engine using the fixed agent.

    py -3.11 run_real.py --games 2 --opps rita
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time

# Pure-AMD box (Ryzen): Intel MKL deliberately disables AVX2 on non-Intel
# CPUs, slowing every torch matrix op 1.5-3x. This env flag restores it.
os.environ.setdefault("MKL_DEBUG_CPU_TYPE", "5")

ROOT = r"."
WS = os.path.dirname(os.path.abspath(__file__))
PY = "py -3.11"

AGENTS = {
    "group6":   f"{PY} agents/Group6/AlphaBetaAgent.py",
    "group888": f"{PY} agents/Group888/BestAgent.py",
    "naive":    f"{PY} agents/DefaultAgents/NaiveAgent.py",
    "rita":     "java -jar agents/TestAgents/rita/rita.jar",
    "oldmcts":  f"{PY} Group114514/MCTSAgent.py",
    "bob":      "agents/TestAgents/bob/bobagent",
    "jimmie":   "agents/TestAgents/jimmie/Agentjimmie",
    "alice":    "agents/TestAgents/alice/alice",
    "joni":     "agents/TestAgents/joni/joniagent",
}


def our_cmd(time_limit=1.5):
    return (f"{PY} {os.path.join(WS, 'agent_fixed', 'PPOAgent_fixed.py')} "
            f"--time-limit {time_limit} --channels 32 --blocks 3")


def run_one(our_cmd_str, opp_cmd_str, opp_name, board_size=11,
            our_is_red=True, timeout=900):
    logs_before = set(glob.glob(os.path.join(ROOT, "logs", "*.csv")))
    p1, p2 = (our_cmd_str, opp_cmd_str) if our_is_red \
        else (opp_cmd_str, our_cmd_str)
    cmd = (f'{PY} src/main.py b={board_size} '
           f'"a=OurAgent;{p1}" "a={opp_name};{p2}" -l')
    proc = subprocess.run(cmd, cwd=ROOT, shell=True, capture_output=True,
                          text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    winner = None
    reason = ""
    for lp in set(glob.glob(os.path.join(ROOT, "logs", "*.csv"))) - logs_before:
        try:
            with open(lp, encoding="utf-8", errors="ignore") as f:
                for row in csv.reader(f):
                    if len(row) >= 4 and row[2] == "End":
                        winner, reason = row[1], row[3]
                        break
        except Exception:
            pass
        try:
            os.remove(lp)
        except Exception:
            pass
    if winner is None and ("has won" in out or "has timed out" in out):
        for line in out.splitlines():
            if "Game over." in line:
                winner = line.split("Game over.")[-1].strip()
                reason = winner
                break
    return winner, reason, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--opps", nargs="*", default=list(AGENTS))
    ap.add_argument("--time-limit", type=float, default=1.5)
    ap.add_argument("--board-size", type=int, default=11)
    ap.add_argument("--start", type=int, default=0,
                    help="0 = we open as RED, 1 = we open as BLUE")
    args = ap.parse_args()

    me = our_cmd(args.time_limit)
    summary = {}
    for opp in args.opps:
        if opp not in AGENTS:
            print(f"[skip] unknown opponent {opp}")
            continue
        wins = losses = unknown = 0
        for g in range(args.games):
            our_red = ((g + args.start) % 2 == 0)
            t0 = time.time()
            try:
                winner, reason, out = run_one(me, AGENTS[opp], opp,
                                              board_size=args.board_size,
                                              our_is_red=our_red)
            except subprocess.TimeoutExpired:
                print(f"[{opp}] game {g}: TIMEOUT"); unknown += 1; continue
            dt = time.time() - t0
            if winner is not None and "OurAgent" in str(winner):
                wins += 1
                res = "WIN "
            elif winner is not None and opp in str(winner):
                losses += 1
                res = "LOSS"
            else:
                unknown += 1
                res = f"??? ({winner})"
            print(f"[{opp:>8s}] game {g} ({'RED' if our_red else 'BLUE'}): "
                  f"{res}  {dt:.0f}s   [{reason}]", flush=True)
            if res.startswith("???") or "never connected" in out or "timed out" in out.lower():
                print("---- engine tail ----")
                print("\n".join(out.splitlines()[-14:]))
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
