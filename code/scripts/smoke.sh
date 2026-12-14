#!/usr/bin/env bash
# A quick check that everything runs (about 15 minutes; Table XIV): 2 scenes of one task per benchmark, the three
# methods, with a static obstacle and the moving ball, into a scratch folder. A wrapper around `hacs sim smoke`.
#   scripts/smoke.sh [dp]
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -m hacs sim smoke "${1:-dp}"
