#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -d .github/workflows ]] && [[ -n "$(find .github/workflows \( -name '*.yml' -o -name '*.yaml' \) -print -quit)" ]]; then
  echo "Hosted workflows prohibited" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|[^/]*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
  echo "Tracked runner file or build output" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --all-targets --locked -- -D warnings
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"
cargo test --release --locked
cargo build --release --locked --bins

case "$(uname -m)" in
  arm64|aarch64) cpu=-mcpu=native ;;
  *) cpu=-march=native ;;
esac
export CLANG_FLAGS="-std=c11 -O3 $cpu -pthread -Wall -Wextra -Werror"
clang $CLANG_FLAGS benchmarks/reference.c -o target/reference
if [[ -n "${PYTHON:-}" ]]; then
  python=("$PYTHON")
elif [[ -x /tmp/sota-venv/bin/python ]]; then
  python=(/tmp/sota-venv/bin/python)
elif python3 -c 'import numpy, scipy.optimize' 2>/dev/null; then
  python=(python3)
else
  python=(uv run --no-project --with scipy python)
fi
"${python[@]}" benchmarks/check.py
"${python[@]}" benchmarks/tables.py "$@"
