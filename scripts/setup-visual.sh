#!/usr/bin/env bash
set -euo pipefail

root="${1:-runs/visual}"
engine="$root/engine"
lipflow_commit=6104256b884c6237770ead151295b2fceea12786
model_revision=b3d8e4f97e3ea2edc82fc447cfd499c051895ca5
model_url="https://huggingface.co/spaces/mpc001/auto_avsr/resolve/$model_revision/benchmarks/LRS3/models/LRS3_V_WER19.1"

mkdir -p "$root"
if [[ ! -d "$engine/.git" ]]; then
  git clone --filter=blob:none --no-checkout https://github.com/amywork777/lipflow.git "$engine"
fi
if [[ "$(git -C "$engine" rev-parse HEAD)" != "$lipflow_commit" || ! -f "$engine/lipflow/vsr.py" ]]; then
  git -C "$engine" checkout --detach "$lipflow_commit"
fi
mkdir -p "$engine/models/vsr"

fetch() {
  local url="$1" target="$2"
  if [[ ! -s "$target" ]]; then
    curl --fail --location --retry 3 --connect-timeout 15 --max-time 600 "$url" -o "$target.part"
    mv "$target.part" "$target"
  fi
}
fetch "$model_url/model.json" "$engine/models/vsr/model.json"
fetch "$model_url/model.pth" "$engine/models/vsr/model.pth"
fetch "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
  "$engine/models/face_landmarker.task"
(
  cd "$engine/models"
  shasum -a 256 -c <<'HASHES'
e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f  vsr/model.json
e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3  vsr/model.pth
64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff  face_landmarker.task
HASHES
)

if [[ ! -x "$root/.venv/bin/python" ]]; then
  uv venv --python 3.12 "$root/.venv"
fi
uv pip install --python "$root/.venv/bin/python" \
  'numpy==1.26.4' 'mediapipe==0.10.21' 'opencv-contrib-python==4.10.0.84' \
  'torch==2.15.0' 'six==1.17.0'
