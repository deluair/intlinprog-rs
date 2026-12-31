# Codebase ledger

## Module map

- [Core](../crates/intlinprog-core/src/lib.rs) defines sparse input, bounds, original-model residual checks, microlp integration, path covering, Clarabel CSC assembly and reusable dispatch breakpoints.
- [MILP](../crates/intlinprog-core/src/mip.rs) owns the root cuts, L1 feasibility pump, warm-started strong branching and incumbent pruning.
- [CLI](../crates/intlinprog-cli/src/main.rs) parses one model and dispatches the four public modes.
- [Verification](../scripts/verify.sh) runs local checks. [Python](../benchmarks/check.py) orchestrates parity and records native [Rust](../benchmarks/kernel.rs) and [C](../benchmarks/reference.c) timings.

## Verified 2026-12-31 UTC

- Release verification exited 0. Formatting and Clippy passed. Two Rust doctests covered continuous and integer optima, Gomory separation and a norm epigraph.
- SciPy parity covered 24 deterministic sparse instances each through simplex, interior LP and MILP. Another 62 path covers matched HiGHS. Eight unit-ball optima matched the analytic support function. A constrained cone minimum matched √2.
- Dedicated cases exercised clique and MIR separation, pump iterations, branch probes, rejection of integer flags in continuous mode, infeasibility and unboundedness.
- Rows require strictly increasing column indices. Bounds default to open. Integer solution coordinates are rounded and rechecked before return. An unbounded relaxation alone does not certify MILP unboundedness.
- [Measurement receipt](../benchmarks/results.json) records nine timed samples per method. Checksums agreed across implementations. No hosted workflows or tracked runner artifacts.

## Open performance issue, 2026-12-31 UTC

Medium severity. On the measured path cover, forced sparse simplex trails HiGHS and the C tableau. The structural path solver handles this case automatically. General performance on large unstructured models remains unverified.
