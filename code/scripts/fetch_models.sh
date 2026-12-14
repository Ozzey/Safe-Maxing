#!/usr/bin/env bash
# The evaluated simulation checkpoints from the Hugging Face model repo (Table XIV), checked against their checksums.
# A wrapper around `hacs sim fetch-models`; the repo is HACS_MODELS_REPO (configs/config.env or the environment), or by
# default the public Ali4r3y/hacs-checkpoints. The real robot's BAKU weights and demonstrations: docs/02_checkpoints.md.
#   scripts/fetch_models.sh [--repo USER/NAME] [--hf HF_CLI]
set -euo pipefail
cd "$(dirname "$0")/.."
case " $* " in
  *" --repo"*) exec python3 -m hacs sim fetch-models "$@";;
esac
REPO=$(python3 -c "from hacs import config; print(config.get('HACS_MODELS_REPO') or '')" 2>/dev/null || true)
exec python3 -m hacs sim fetch-models --repo "${REPO:-Ali4r3y/hacs-checkpoints}" "$@"
