#!/usr/bin/env bash
# The paper's evaluations (Table XIV): a benchmark and a policy with the methods on every task's scene sets, with the
# settings of the reported runs (hacs/sim/commands/reproduce.py lists them). A wrapper around `hacs sim reproduce`.
#
#   scripts/reproduce.sh <calvin|isaac> [dp] [methods] [sets]
#       methods   default "hacs native pacs"      (hacs = HACS; native = the policy alone; pacs = PACS)
#       sets      default "none static moving"    (no obstacle; a static obstacle; the moving ball)
#   PLANNER=<curobo|hermes>   HACS's detour planner (default curobo); HERMES's rows go to their own folder
#   OUT=<folder>   where the rows go (default results/sim/runs/<benchmark>_<policy>[_<planner>]); a set already there is skipped
#   TASKS="a b"    only these tasks        SHARD=K/N   only every N-th scene from the K-th (a quick check)
#   ENVS=<n>       parallel environments (default 11 on CALVIN, 4 on Isaac Lab)
#   SETS='a=1 b="x"'   further hacs/core/spec.py fields for hacs
#
# Example (the HERMES variant): PLANNER=hermes scripts/reproduce.sh calvin dp hacs "static moving"
# Run it inside a GPU allocation (the simulation runs here). The diffusion policies (dp) are the evaluated policies of
# this submission.
set -euo pipefail
cd "$(dirname "$0")/.."
B=${1:?benchmark: calvin or isaac}; P=${2:-dp}; METHODS=${3:-"hacs native pacs"}; KINDS=${4:-"none static moving"}
if [ "$P" != dp ]; then echo "policy '$P': this submission's evaluated policies are the diffusion policies (dp)" >&2; exit 2; fi
X=(--method $METHODS --sets $KINDS --planner "${PLANNER:-curobo}")
[ -n "${OUT:-}" ] && X+=(--out "$OUT")
[ -n "${TASKS:-}" ] && X+=(--tasks $TASKS)
[ -n "${SHARD:-}" ] && X+=(--shard "$SHARD")
[ -n "${ENVS:-}" ] && X+=(--envs "$ENVS")
for s in ${SETS:-}; do X+=(--set "$s"); done
exec python3 -m hacs sim reproduce "$B" "$P" "${X[@]}"
