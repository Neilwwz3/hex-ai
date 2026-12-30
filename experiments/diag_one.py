"""Run ONE docker match and dump the full container output for diagnosis.

Usage: py -3.11 diag_one.py [opponent] [engine] [time_limit]
"""
import sys
import run_docker_real as R

args = sys.argv[1:]
opp = args[0] if len(args) > 0 else "joni"
engine = args[1] if len(args) > 1 else "ab"
tl = float(args[2]) if len(args) > 2 else 5.0

winner, reason, out = R.run_one(
    opp, R.AGENTS[opp], R.WEIGHTS,
    engine=engine, time_limit=tl, ab_scale=4.0, ab_depth=16,
    timeout=600,
)
print("=== OPP:", opp, "ENGINE:", engine, "WINNER:", winner,
      "REASON:", reason, "===")
print("=== FULL CONTAINER OUTPUT ===")
for line in out.splitlines():
    if "SAFE_DELETE" in line:
        continue
    print(line)
