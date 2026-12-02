#!/bin/bash
set -euo pipefail
umask 077

resources="$(cd "${1:?Expected the app resources directory}" && pwd -P)"
runtime_arg="${2:?Expected the runtime directory}"
mode="${3:-}"
if [[ -n "$mode" && "$mode" != repair ]]; then
  echo "Unknown runtime installation mode." >&2
  exit 1
fi
mkdir -p "$runtime_arg"
runtime="$(cd "$runtime_arg" && pwd -P)"
uv="$resources/uv"
python_version=3.12.12
models="$runtime/engine/models"

if [[ ! -x "$uv" || ! -f "$resources/engine/lipflow/vsr.py" || ! -f "$resources/visual-runtime.sh" ]]; then
  echo "The app is missing its runtime installer resources." >&2
  exit 1
fi
source "$resources/visual-runtime.sh"

# BSD flock follows the shared open descriptor across child processes.
exec 9>>"$runtime/.install.lock"
/usr/bin/perl -MFcntl=:flock -e '
  open my $lock, ">&=", 9 or die "Could not open the runtime lock: $!\n";
  if (!flock($lock, LOCK_EX | LOCK_NB)) {
    if ($!{EWOULDBLOCK}) {
      print "An OpenSilence runtime installation is already in progress.\n";
      exit 75;
    }
    die "Could not lock the runtime: $!\n";
  }
'

installer_child=
run_child() {
  local status=0
  "$@" &
  installer_child=$!
  wait "$installer_child" || status=$?
  installer_child=
  return "$status"
}

cancel_install() {
  trap '' INT TERM
  if [[ -n "$installer_child" ]]; then
    kill -TERM "$installer_child" 2>/dev/null || true
    wait "$installer_child" 2>/dev/null || true
  fi
  exit "$1"
}
trap 'cancel_install 130' INT
trap 'cancel_install 143' TERM

install_curl() {
  run_child /usr/bin/curl "$@"
}

rm -f "$runtime/.ready"
cd "$runtime"
export UV_PYTHON_INSTALL_DIR="$runtime/.python"
export UV_NO_CONFIG=1 UV_NO_PROGRESS=1 UV_NO_CACHE=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT

echo "Installing the local Python runtime…"
python_options=(--no-bin)
if [[ "$mode" == repair ]]; then
  python_options+=(--reinstall)
fi
run_child "$uv" python install "${python_options[@]}" "$python_version" >&2
python="$("$uv" python find --system --managed-python "$python_version")"
if [[ "$mode" == repair || ! -x "$runtime/.venv/bin/python" ]]; then
  venv_options=(--python "$python")
  if [[ "$mode" == repair ]]; then
    venv_options+=(--clear --force)
  fi
  run_child "$uv" venv "${venv_options[@]}" "$runtime/.venv" >&2
fi

echo "Installing vision and inference libraries…"
run_child "$uv" pip install --only-binary ':all:' --python "$runtime/.venv/bin/python" \
  "${visual_wheels[@]}" >&2

if [[ "$mode" == repair ]]; then
  rm -rf "$runtime/engine/lipflow" "$runtime/engine/espnet"
fi
run_child /usr/bin/ditto "$resources/engine" "$runtime/engine"
visual_install_models "$models" install_curl

echo "Checking the local runtime…"
run_child /usr/bin/env PYTHONPATH="$resources/python:$runtime/engine" "$runtime/.venv/bin/python" -B -c \
  'from lipflow.face import FaceTracker; from lipflow.vsr import LipReader; import opensilence.macos_worker' >&2
printf 'ready\n' > "$runtime/.ready.part"
mv -f "$runtime/.ready.part" "$runtime/.ready"
echo "Local runtime ready"
