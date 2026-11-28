#!/bin/sh
# Builds the playground into web/editor/: the WebAssembly player (pkg/) and
# manim's Python source with the browser helpers (manim-src.zip).
# Serve web/editor/ over HTTP (python -m http.server) and open it in a
# browser with WebGPU.
set -e
cd "$(dirname "$0")/.."
(cd native && cargo build --release --lib --target wasm32-unknown-unknown \
    --no-default-features --features web)
wasm-bindgen --target web --out-dir web/editor/pkg --out-name manim \
    native/target/wasm32-unknown-unknown/release/_native.wasm
rm -f web/editor/manim-src.zip
git ls-files manim | grep -v '\.so$' | zip -q web/editor/manim-src.zip -@
(cd web/py && zip -q ../editor/manim-src.zip browser_shims.py manim_web.py quaternion.py)
