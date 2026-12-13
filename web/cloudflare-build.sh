#!/bin/sh
# Build command for Cloudflare Pages: install Rust if the build image doesn't have it,
# add the WebAssembly target, then build the demo into www/.
set -e
if ! command -v rustup >/dev/null 2>&1; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  . "$HOME/.cargo/env"
fi
rustup target add wasm32-unknown-unknown
sh "$(dirname "$0")/build.sh"
