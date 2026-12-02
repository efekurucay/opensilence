# Shared model assets and Python wheels for the visual command line and Mac app.
visual_lipflow_commit=6104256b884c6237770ead151295b2fceea12786
visual_lipflow_archive_sha256=c180f1e1eceb15f3b28e4399af9987a4681c3ef229b11ff71bb92e884822e712
visual_wheels=(
  'numpy==1.26.4'
  'mediapipe==0.10.21'
  'opencv-contrib-python==4.10.0.84'
  'torch==2.15.0'
  'six==1.17.0'
)

visual_check_sha256() {
  local file="$1" expected="$2" actual
  [[ -f "$file" ]] || return 1
  actual="$(shasum -a 256 < "$file")" || return 1
  [[ "${actual%% *}" == "$expected" ]]
}

visual_fetch_model() {
  local url="$1" target="$2" expected="$3" description="$4" downloader="${5:-curl}"
  if visual_check_sha256 "$target" "$expected"; then
    return
  fi
  echo "Downloading ${description}…"
  local partial="$target.part"
  # A completed transfer may have been interrupted before the atomic rename.
  if ! visual_check_sha256 "$partial" "$expected"; then
    local download=(--fail --location --silent --show-error --proto '=https'
                    --proto-redir '=https' --retry 3 --connect-timeout 15 --max-time 1800)
    if [[ ! -s "$partial" ]] || ! "$downloader" "${download[@]}" --continue-at - "$url" --output "$partial" \
        || ! visual_check_sha256 "$partial" "$expected"; then
      rm -f "$partial" || return 1
      "$downloader" "${download[@]}" "$url" --output "$partial" || return 1
    fi
  fi
  if ! visual_check_sha256 "$partial" "$expected"; then
    rm -f "$partial"
    echo "Checksum verification failed for ${description}." >&2
    return 1
  fi
  mv -f "$partial" "$target"
}

visual_install_models() {
  local models="$1" downloader="${2:-curl}" revision=b3d8e4f97e3ea2edc82fc447cfd499c051895ca5
  local url="https://huggingface.co/spaces/mpc001/auto_avsr/resolve/$revision/benchmarks/LRS3/models/LRS3_V_WER19.1"
  mkdir -p "$models/vsr" || return 1
  visual_fetch_model "$url/model.json" "$models/vsr/model.json" \
    e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f "the model configuration" "$downloader" || return 1
  visual_fetch_model "$url/model.pth" "$models/vsr/model.pth" \
    e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3 "the English dictation model (1 GB)" "$downloader" || return 1
  visual_fetch_model "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
    "$models/face_landmarker.task" 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff "the face tracker" "$downloader"
}
