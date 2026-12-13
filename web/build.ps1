# Build the engine to WebAssembly and copy it next to the page.
# Then serve the page locally with:  py -m http.server 8000 --directory www
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    cargo build --release
    Copy-Item target/wasm32-unknown-unknown/release/endgame_web.wasm www/endgame.wasm
    Write-Host "Built www/endgame.wasm"
} finally {
    Pop-Location
}
