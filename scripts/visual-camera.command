#!/bin/bash
set -e
cd "$(dirname "$0")/.."
if [[ ! -x runs/visual/.venv/bin/python ]]; then
  echo "Run bash scripts/setup-visual.sh from the repository first."
  exit 1
fi
exec runs/visual/.venv/bin/python -m opensilence.visual camera "$@"
