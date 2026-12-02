#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd -P)"
source "$root/scripts/visual-runtime.sh"
output="$root/dist/macos"
identity="${OPENSILENCE_SIGN_IDENTITY:--}"
if [[ "$(uname -s)" != Darwin ]]; then
  echo "Build the Mac app on macOS with the Apple developer tools installed." >&2
  exit 1
fi
mkdir -p "$output"
work="$(mktemp -d "$output/.build.XXXXXX")"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/image"
app="$work/image/OpenSilence.app"
resources="$app/Contents/Resources"
mkdir -p "$app/Contents/MacOS" "$resources/python/opensilence" "$resources/engine"

download() {
  local url="$1" expected="$2" target="$3"
  /usr/bin/curl --fail --location --silent --show-error --retry 3 \
    --proto '=https' --proto-redir '=https' --connect-timeout 15 --max-time 300 \
    "$url" --output "$target"
  printf '%s  %s\n' "$expected" "$target" | /usr/bin/shasum -a 256 --check
}

download "https://codeload.github.com/amywork777/lipflow/tar.gz/$visual_lipflow_commit" \
  "$visual_lipflow_archive_sha256" "$work/lipflow.tar.gz"
tar -xzf "$work/lipflow.tar.gz" -C "$work"
upstream="$work/lipflow-$visual_lipflow_commit"
cp -R "$upstream/lipflow" "$upstream/espnet" "$resources/engine/"
cp "$upstream/LICENSE" "$upstream/NOTICE" "$resources/engine/"
download "https://www.apache.org/licenses/LICENSE-2.0.txt" \
  cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 "$resources/engine/LICENSE-Apache-2.0"
cp "$root/opensilence/"*.py "$resources/python/opensilence/"
cp "$root/LICENSE" "$resources/LICENSE"

uv_release=0.13.8
download "https://github.com/astral-sh/uv/releases/download/$uv_release/uv-aarch64-apple-darwin.tar.gz" \
  6b71028a6b904f2ae3340ef52e595512de807d06c0a20eaef2f692581b246558 "$work/uv.tar.gz"
tar -xzf "$work/uv.tar.gz" -C "$work"
cp "$work/uv-aarch64-apple-darwin/uv" "$resources/uv"
download "https://raw.githubusercontent.com/astral-sh/uv/$uv_release/LICENSE-MIT" \
  860e3d7a86b84e6a7012c7a635fc64df475cebc6cce34dfeb73a5982ec58176c "$resources/LICENSE-uv"
cp "$root/macos/install-runtime.sh" "$resources/install-runtime.sh"
cp "$root/scripts/visual-runtime.sh" "$resources/visual-runtime.sh"
chmod 755 "$resources/uv" "$resources/install-runtime.sh"

cp "$root/macos/Info.plist" "$app/Contents/Info.plist"
mkdir -p "$work/AppIcon.iconset"
for edge in 16 32 128 256 512; do
  double=$((edge * 2))
  /usr/bin/sips -z "$edge" "$edge" "$root/site/icon.png" \
    --out "$work/AppIcon.iconset/icon_${edge}x${edge}.png" >/dev/null
  /usr/bin/sips -z "$double" "$double" "$root/site/icon.png" \
    --out "$work/AppIcon.iconset/icon_${edge}x${edge}@2x.png" >/dev/null
done
/usr/bin/iconutil -c icns "$work/AppIcon.iconset" -o "$resources/AppIcon.icns"

/usr/bin/xcrun swiftc -O -target arm64-apple-macos14.0 -swift-version 5 -module-name OpenSilence \
  "$root/macos/"*.swift -o "$app/Contents/MacOS/OpenSilence"

signing=(--force --sign "$identity")
if [[ "$identity" != - ]]; then
  signing+=(--options runtime --timestamp)
fi
/usr/bin/codesign "${signing[@]}" "$resources/uv"
/usr/bin/codesign "${signing[@]}" --entitlements "$root/macos/entitlements.plist" "$app"
/usr/bin/codesign --verify --deep --strict "$app"

ln -s /Applications "$work/image/Applications"
/usr/bin/hdiutil create -volname OpenSilence -srcfolder "$work/image" -format UDZO "$work/OpenSilence.dmg"
if [[ "$identity" != - ]]; then
  /usr/bin/codesign --force --sign "$identity" --timestamp "$work/OpenSilence.dmg"
fi
/usr/bin/hdiutil verify "$work/OpenSilence.dmg"
mv -f "$work/OpenSilence.dmg" "$output/OpenSilence.dmg"
echo "$output/OpenSilence.dmg"
