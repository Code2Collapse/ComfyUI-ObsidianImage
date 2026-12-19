#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$(dirname "${PYTHON_BIN:-$(which python3)}"):$PATH"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON_BIN:-$(which python3)}"
cd "$SCRIPT_DIR/rust_core"
"$PY" -m maturin build --release -i "$PY" --out "$SCRIPT_DIR/rust_core/target/wheels"
WHL=$(ls -t "$SCRIPT_DIR/rust_core/target/wheels"/obsidian_image_rs-*.whl | head -n 1)
"$PY" -m pip install --force-reinstall --no-deps "$WHL"
"$PY" -c "import obsidian_image_rs; print('obsidian_image_rs built & loaded:', dir(obsidian_image_rs))"
