#!/bin/bash
# Inside the container: make the Linux ELF opponents executable, then launch
# the course engine. The engine spawns both agents as subprocesses.
#   $1 = opponent name (e.g. bob)
#   $2 = opponent command (may contain spaces, e.g. joni's flags)
#
# Tunables (override via -e when invoking `docker run`):
#   ENGINE     : "mcts" (default) or "ab" -- which Group114514 agent to run
#   HEUR_WEIGHT : 0..1 blend of connection-race heuristic into the leaf value
#   HEUR_SCALE  : scale of the race_value tanh
#   TIME_LIMIT  : per-move search budget in seconds
#   ROLLOUT     : number of shortest-path rollouts per MCTS leaf (0 = net value)
#   HEUR_PRIOR  : "1" to use the connection-race heuristic as the MCTS prior
#   AB_SCALE    : connection-race tanh scale for the AB engine
#   AB_DEPTH    : max search depth for the AB engine
#   OUR_SIDE    : "0" = we are the first a= (RED), "1" = second a= (BLUE).
#                 Swapping the order of the two a= arguments is the ONLY way
#                 to make the course engine give us BLUE (and exercise the
#                 pie-rule / SWAP code path).
chmod -R +x /app/agents/TestAgents 2>/dev/null
cd /app
: "${ENGINE:=mcts}"
: "${HEUR_WEIGHT:=0.45}"
: "${HEUR_SCALE:=4.0}"
: "${TIME_LIMIT:=8.0}"
: "${ROLLOUT:=0}"
: "${HEUR_PRIOR:=0}"
: "${AB_SCALE:=4.0}"
: "${AB_DEPTH:=14}"
: "${OUR_SIDE:=0}"

if [ "${ENGINE}" = "ab" ]; then
  OUR_CMD="python /agent/agent_ab.py --time-limit ${TIME_LIMIT} --scale ${AB_SCALE} --max-depth ${AB_DEPTH}"
else
  HP=""
  if [ "${HEUR_PRIOR}" != "0" ] && [ "${HEUR_PRIOR}" != "" ]; then
    HP="--heur-prior"
  fi
  OUR_CMD="python /agent/agent_docker.py --model /weights/latest.pth --time-limit ${TIME_LIMIT} --heur-weight ${HEUR_WEIGHT} --heur-scale ${HEUR_SCALE} --rollout ${ROLLOUT} ${HP}"
fi

if [ "${OUR_SIDE}" = "1" ]; then
  python /app/src/main.py b=11 \
    "a=$1;$2" \
    "a=OurAgent;${OUR_CMD}" -l
else
  python /app/src/main.py b=11 \
    "a=OurAgent;${OUR_CMD}" \
    "a=$1;$2" -l
fi
