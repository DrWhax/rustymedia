#!/usr/bin/env bash
set -euo pipefail

BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"

echo "Building rustymedia (release)..."
cargo build --release

mkdir -p "$BIN_DIR" "$APP_DIR"
install -m 0755 target/release/rustymedia "$BIN_DIR/rustymedia"
install -m 0644 assets/rustymedia.desktop "$APP_DIR/rustymedia.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APP_DIR" || true
fi

echo "Installed $BIN_DIR/rustymedia and $APP_DIR/rustymedia.desktop"
