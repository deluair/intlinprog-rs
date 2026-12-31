# intlinprog-rs

Sparse linear, mixed-integer linear and second-order cone minimization in Rust. The library and JSON CLI share one model. No native solver installation is required.

## Quick start

```sh
cargo build --release --bin intlinprog
echo '{"vars":[{"cost":-1,"lower":0,"upper":4,"integer":true}],"le":[{"terms":[[0,2]],"rhs":5}]}' | target/release/intlinprog intlinprog
```

This minimizes `-x` subject to `2x ≤ 5` and returns `x = 2`. The other CLI modes are `linprog`, `interior` and `coneprog`. Each reads one model on stdin and emits a JSON solution with `x`, `objective` and `stats`. Errors go to stderr with a nonzero exit status.

Use the workspace library with `cargo add --path crates/intlinprog-core` from a consuming project, adjusting the path to the checkout.

```rust
use intlinprog_core::{Model, Row, Var};

let model = Model {
    vars: vec![Var { cost: -1., lower: Some(0.), upper: Some(4.), integer: true }],
    le: vec![Row { terms: vec![(0, 2.)], rhs: 5. }],
    eq: vec![], soc: vec![],
};
let solution = model.intlinprog(100_000).unwrap();
assert_eq!(solution.x, [2.]);
```

Omitted JSON bounds are open. Integer variables require finite bounds with magnitude below 2⁵². Each row lists nonzero `[column, coefficient]` pairs in strictly increasing zero-based order. The `le` and `eq` arrays encode inequalities and equalities. Each `soc` block lists affine slacks `s = rhs − Ax` with the axis first, enforcing `s₀ ≥ ‖s₁:‖₂`. For a convex quadratic bound `‖Fx‖₂² ≤ t`, use slacks `(t+1, 2Fx, t−1)`.

## Methods

- **LP** uses [microlp](https://docs.rs/microlp/0.9.0/microlp/) for presolve and bounded revised simplex with sparse LU updates, dual feasibility restoration and primal optimization. `linprog` recognizes ordered integral path covers `xᵢ + xᵢ₊₁ ≥ dᵢ` with nonnegative costs and variables. It reflects the positive slopes of the prefix value function and backtracks the minimizers. `simplex` bypasses that specialization.
- **Interior LP and SOCP** assemble compressed sparse columns for [Clarabel](https://docs.rs/clarabel/0.11.1/clarabel/). With zero quadratic objective its homogeneous primal-dual embedding reduces to the self-dual linear conic form. Bounds become nonnegative slacks, equalities use a zero cone and norm constraints use Lorentz cones.
- **MILP** starts with a continuous relaxation. The feasibility pump alternates rounding, fixed-integer solves and L1 projection. Root separation uses Chvátal–Gomory rounding, mixed-integer rounding and greedy cliques in a binary conflict graph. For divisor `d` and `f = b mod d`, a scaled MIR integer coefficient is `(d−f) floor(a/d) + max(0, (a mod d)−f)`. Strong branching probes both sides of up to four fractional variables and keeps the selected child bases for depth-first search.

## Measured performance

[Raw timings, checksums and toolchain](benchmarks/results.json) on Apple M5 Max, 2026-12-31 UTC. Each entry is the median of nine in-process runs after one warmup. Rust uses release LTO and C uses Clang `-O3`. The table reports nanoseconds.

| Workload | Rust automatic | Rust forced simplex | C | Python / SciPy | Python / NumPy |
|---|---:|---:|---:|---:|---:|
| Covering LP | 10,000 | 6,332,666 | 3,719,000 | 1,566,250 | N/A |
| Dispatch values | 1,367,083 | N/A | 1,981,000 | 3,452,125 | 6,126,708 |

The covering LP has 1,024 rows and 1,025 columns. All methods returned objective **126334**. Rust exploits path structure, C uses a dense dual tableau and SciPy uses HiGHS dual simplex. Forced general simplex was slower than both references. Timings include solver setup from the input model.

Dispatch evaluates the minimum cost of meeting 262,144 loads from 256 capacity-limited units. Sorted marginal costs give a piecewise-linear value function. Rust and C reuse output buffers. SciPy `PPoly` and NumPy `interp` allocate results. Construction is excluded. All weighted checksums equal **80676318169**. Rust was 1.45× faster than C, 2.53× faster than SciPy and 4.48× faster than NumPy on this batch.

## Verification and limits

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and Python with NumPy and SciPy. Set `PYTHON` to select an interpreter or install uv for automatic dependency resolution. The script regenerates the benchmark file. All checks run locally.

The MILP implementation copies bases for probes and can consume substantial memory. It separates cuts only at the root. Rounding cuts require nonnegative variables and integral row data of magnitude at most 10⁹. The CLI stops at 100,000 processed nodes with `NodeLimit`. Continuous modes reject integer flags. Mixed-integer cones are unsupported. Original primal constraints are checked to absolute tolerance 10⁻⁶. Scale models accordingly. Benchmarks cover two structured LP workloads. Large MILP and SOCP performance remains unverified.
