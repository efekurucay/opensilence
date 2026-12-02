#!/usr/bin/env bash
set -euo pipefail

root="${1:-runs/visual}"
engine="$root/engine"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$script_dir/visual-runtime.sh"

mkdir -p "$root"
if [[ ! -d "$engine/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/amywork777/lipflow.git "$engine"
fi
if [[ "$(git -C "$engine" rev-parse HEAD)" != "$visual_lipflow_commit" || ! -f "$engine/lipflow/vsr.py" ]]; then
  git -C "$engine" checkout --detach "$visual_lipflow_commit"
fi
visual_install_models "$engine/models"

if [[ ! -x "$root/.venv/bin/python" ]]; then
  uv venv --python 3.12 "$root/.venv"
fi
uv pip install --python "$root/.venv/bin/python" "${visual_wheels[@]}"
