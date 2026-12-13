#!/bin/sh
# Build the engine to WebAssembly and copy it next to the page.
# Then serve the page locally with:  python3 -m http.server 8000 --directory www
set -e
cd "$(dirname "$0")"
cargo build --release
cp target/wasm32-unknown-unknown/release/endgame_web.wasm www/endgame.wasm
echo "Built www/endgame.wasm"
