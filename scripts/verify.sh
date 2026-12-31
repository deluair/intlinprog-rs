#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print -quit)" ]]; then
  echo "Hosted workflows prohibited" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.DONE)$'; then
  echo "Tracked runner file" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
clang -std=c11 -O3 -Wall -Wextra -Werror benchmarks/reference.c -o target/reference
if [[ -n "${PYTHON:-}" ]]; then
  "$PYTHON" benchmarks/check.py
elif python3 -c 'import numpy, scipy.optimize' 2>/dev/null; then
  python3 benchmarks/check.py
else
  uv run --no-project --with scipy python benchmarks/check.py
fi
