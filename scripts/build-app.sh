#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT/target/release/Moondive.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
RES_DIR="$APP_DIR/Contents/Resources"

echo "[1/4] Building Rust moondive release binary..."
cargo build --release --manifest-path "$ROOT/Cargo.toml"

echo "[2/4] Assembling $APP_DIR..."
rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RES_DIR"
cp "$ROOT/target/release/moondive" "$MACOS_DIR/moondive"

echo "[3/4] Compiling native Swift macOS 26 HUD + SpeechAnalyzer..."
swiftc -O \
  -target arm64-apple-macosx26.0 \
  -framework AppKit \
  -framework AVFoundation \
  -framework Carbon \
  -framework Speech \
  -framework QuartzCore \
  "$ROOT/macos/MoondiveHUD.swift" \
  -o "$MACOS_DIR/MoondiveHUD"

cat > "$APP_DIR/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>MoondiveHUD</string>
  <key>CFBundleIdentifier</key>
  <string>dev.moondive.app</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Moondive</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.2.0</string>
  <key>CFBundleVersion</key>
  <string>2</string>
  <key>LSMinimumSystemVersion</key>
  <string>26.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Moondive uses the microphone for local on-device voice commands and live steering.</string>
  <key>NSSpeechRecognitionUsageDescription</key>
  <string>Moondive uses on-device Apple SpeechAnalyzer for low-latency voice control.</string>
  <key>NSAppleEventsUsageDescription</key>
  <string>Moondive uses Apple Events to inspect and automate browser tabs and focus windows cleanly.</string>
</dict>
</plist>
EOF

SIGN_ID="${MOONDIVE_SIGN_ID:-$(security find-identity -v -p codesigning 2>/dev/null | awk -F'"' '/Apple Development:/{print $2; exit}')}"
if [[ -n "$SIGN_ID" ]]; then
  echo "[4/4] Signing Moondive.app with \"$SIGN_ID\" (preserves TCC permissions across rebuilds)..."
  codesign --force --sign "$SIGN_ID" "$MACOS_DIR/moondive"
  codesign --force --sign "$SIGN_ID" "$APP_DIR"
else
  echo "[4/4] Ad-hoc signing Moondive.app (no Apple Development cert found)..."
  codesign --force --deep --sign - "$APP_DIR"
fi

echo "Built: $APP_DIR"
ls -lh "$MACOS_DIR/MoondiveHUD" "$MACOS_DIR/moondive"
