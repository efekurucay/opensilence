#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd -P)"
output="$root/dist/headphone-motion"
if [[ "$(uname -s)" != Darwin ]]; then
  echo "Build the headphone motion recorder on macOS with the Apple developer tools installed." >&2
  exit 1
fi

mkdir -p "$output"
work="$(mktemp -d "$output/.build.XXXXXX")"
trap 'rm -rf "$work"' EXIT
app="$work/OpenSilenceMotion.app"
mkdir -p "$app/Contents/MacOS"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "https://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>OpenSilenceMotion</string>
  <key>CFBundleIdentifier</key>
  <string>com.efekurucay.opensilence.motion</string>
  <key>CFBundleName</key>
  <string>OpenSilence Motion</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
  <key>NSMotionUsageDescription</key>
  <string>OpenSilence records headphone motion for local sensor experiments.</string>
</dict>
</plist>
PLIST

target="$(uname -m)-apple-macos14.0"
binary="$app/Contents/MacOS/OpenSilenceMotion"
/usr/bin/xcrun swiftc -O -parse-as-library -target "$target" -swift-version 5 \
  "$root/macos/tools/HeadphoneMotion.swift" -o "$binary"
/usr/bin/codesign --force --sign - "$app"
/usr/bin/codesign --verify --strict "$app"

rm -rf "$output/OpenSilenceMotion.app"
mv "$app" "$output/"
echo "$output/OpenSilenceMotion.app/Contents/MacOS/OpenSilenceMotion"
