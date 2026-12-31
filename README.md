# intlinprog-rs

Solve sparse linear, mixed-integer linear and second-order cone minimization problems in Rust. The CLI accepts sparse JSON models and dated return panels. The library exposes the same solvers, a historical expected shortfall builder and a rolling risk kernel. No native solver installation is required.

## Quick start

```sh
cargo build --release --bin intlinprog
echo '{"vars":[{"cost":-1,"lower":0,"upper":4,"integer":true}],"le":[{"terms":[[0,2]],"rhs":5}]}' | target/release/intlinprog intlinprog

panel=data/ff49_daily_2000_2026.csv.gz
target/release/intlinprog cvar "$panel" 338 0.10
target/release/intlinprog rolling "$panel" 200 10 > target/rolling.json
```

The JSON example minimizes `−x` subject to `2x ≤ 5` and returns the integer optimum `x = 2`. Supply a file with `target/release/intlinprog linprog model.json` or omit the path for stdin. Other model modes are `simplex`, `interior`, `intlinprog` and `coneprog`. Success returns JSON with `x`, `objective` and `stats`. Errors go to stderr with a nonzero exit status.

For CSV or CSV.gz, the header starts with `date` followed by unique asset names. Dates must increase lexicographically. Returns use decimal units. Blank cells, dots, NA, NaN, N/A and null cause complete-row omission, reported in `omitted`. Malformed numbers and infinities are errors. Windows count retained observations.

- `cvar FILE K CAP` finds fully invested, long-only weights that minimize the mean of the K largest daily losses with each weight at most CAP. The LP minimizes `t + sum(u)/K` with `u ≥ −Rw − t` and `u ≥ 0`. It reports weights, threshold and expected shortfall (ES) in decimal units.
- `rolling FILE WINDOW K` computes each industry's tail separately. Divide each entry of `loss_sums_bp[asset][window]` by K to get ES in basis points. This fast path requires returns representable in signed 16-bit basis points. Off-grid inputs fail explicitly.

## Empirical results

The [49-industry daily return panel](data/MANIFEST.md) has 6,748 trading days from 2000-01-03 through 2026-10-30. The full sample LP has 6,798 variables. The comparison uses the same days to fit and evaluate the weights. It omits turnover, transaction costs and out-of-sample validation.

The rolling study covers all 330,652 industry returns. Each window solves the capped LP `min rᵀz` with `0 ≤ z ≤ 1` and `sum(z) = K`. Its negative optimum is the sum of the K worst losses expressed as positive losses for down days. A moving histogram tracks the marginal tick and fills ties exactly. Both peak windows occurred in Coal.

<!-- start measurements -->

| Full history, worst 338 days | Mean daily loss |
|---|---:|
| Equal weights | 2.898478% |
| Optimized, 10% cap | 2.101489% |

The absolute objective difference from HiGHS was 3.6e-11 in decimal returns.

| Window / tail | LPs | Mean ES (bp) | Peak ES (bp) | Industry | First peak end |
|---|---:|---:|---:|---|---|
| 200 / 10 | 320,901 | 331.45 | 1604.3 | Coal | 20090302 |
| 500 / 5 | 306,201 | 529.27 | 1753.6 | Coal | 20081201 |

### Same-host timings

Apple M4, 2026-12-31 UTC. Each entry is the median of nine timed runs after one warmup. Speedup is reference time divided by Rust time. Values below 1 favor the reference.

| Workload | Reference | Rust ms | Ref ms | Speedup | Rust objective or checksum | Max abs diff |
|---|---|---:|---:|---:|---:|---:|
| Minimax LP, simplex | scipy_highs-ds | 0.231916 | 0.785750 | 3.39× | 0.01233215811757 | 0 |
| Minimax LP, interior | scipy_highs-ipm | 0.341875 | 0.884750 | 2.59× | 0.01233215811757 | 1.81e-15 |
| Three-industry MILP | scipy_milp | 3.293583 | 18.521333 | 5.62× | 0.01576666666667 | 0 |
| Volatility SOCP | scipy_slsqp | 0.100500 | 0.340417 | 3.39× | 0.008416433758133 | 1.35e-13 |
| 200-day ES | clang | 0.160292 | 0.239000 | 1.49× | 7445411681 | 0 |
| 200-day ES | R | 0.160292 | 80.000000 | 499.09× | 7445411681 | 0 |
| 200-day ES | numpy | 0.160292 | 326.311417 | 2035.73× | 7445411681 | 0 |
| 500-day ES | clang | 0.117125 | 0.129000 | 1.10× | 5672309918 | 0 |
| 500-day ES | R | 0.117125 | 69.000000 | 589.11× | 5672309918 | 0 |
| 500-day ES | numpy | 0.117125 | 692.724625 | 5914.40× | 5672309918 | 0 |

A second nine-run verification reversed the narrow 500-day lead (Rust 0.167792 ms, Clang 0.166000 ms). Treat that case as a tie. The receipt includes this repeat under `verification_repeat`.

<!-- end measurements -->

[Raw samples, checksums, software and hardware](benchmarks/results.json) accompany these tables. All timings are in-process. Input loading, model generation, checksum computation and output serialization are excluded.

- General models use the last 63 trading days and first ten industries. The LP minimizes worst daily loss at a 40% weight cap. The MILP selects three equal-weight industries for the same objective. Exhaustive enumeration checks all 120 triples. The SOCP minimizes sample standard deviation under the LP's weight constraints. SciPy SLSQP solves the equivalent variance QP with a precomputed covariance matrix. Rust includes cone compression and solver setup. Rust interior timings use a 1e-11 convergence target.
- Rust and Clang use four workers, asset-major arrays and reusable output buffers for rolling LPs. Both include thread startup and histogram allocation. Rust uses release fat LTO and native CPU tuning. Clang uses `-O3 -mcpu=native` on this host. Base R uses a compiled R function with a sliding histogram. NumPy partitions overlapping windows and allocates a temporary array. These algorithm and threading differences contribute to the ratios.
- Rolling checksums weight consecutive asset-major loss sums by repeating 1 through 13. Every output is also compared directly to NumPy, with selected windows solved independently by HiGHS. General rows compare optimal objectives in decimal units. The absolute error gate is 1e-10 for the empirical comparisons. The rolling speedups apply only to this structured workload. The general solvers fall short of a uniform 10× speedup against SciPy.

## Library and model

Add `intlinprog-core` by path from your Rust project. For example, run `cargo add --path ../intlinprog-rs/crates/intlinprog-core` from a sibling project.

```rust
use intlinprog_core::risk::Panel;

let panel = Panel::open("data/ff49_daily_2000_2026.csv.gz").unwrap();
let model = panel.cvar(338, 0.10).unwrap();
let solution = model.interior().unwrap();
println!("{}", solution.objective);
```

Omitted JSON bounds are open. Every `le` or `eq` row has a finite `rhs` and strictly increasing zero-based `[column, coefficient]` pairs with nonzero coefficients. Each `soc` block lists affine slacks `s = rhs − Ax`, enforcing `s₀ ≥ ‖s₁:‖₂`. For `‖Fx‖₂² ≤ t`, use slacks `(t+1, 2Fx, t−1)`.

| Method | Algorithm and diagnostics |
|---|---|
| `linprog`, `simplex` | [microlp](https://docs.rs/microlp/0.9.0/microlp/) presolve and bounded revised simplex with dual feasibility restoration and primal optimization. Reports LP iterations, row prices in inequality then equality order and reduced costs. `linprog` can instead use a slope recurrence for ordered integral path covers. `simplex` forces the general solver. |
| `interior`, `coneprog` | [Clarabel](https://docs.rs/clarabel/0.11.1/clarabel/) homogeneous primal-dual embedding with zero quadratic objective, direct CSC assembly, zero/nonnegative/Lorentz cones and QR compression for tall dense cone tails. Reports iterations, dual residual and absolute gap. `coneprog_with_tolerance` sets feasibility and gap targets. |
| `intlinprog` | Root Chvátal–Gomory, mixed-integer rounding, clique and binary knapsack cover cuts. L1 feasibility pump or a feasible `mip_start`, strong branching on up to four candidates and depth-first search. Reports pre/post-cut bounds, cut counts, pump steps, nodes and probes. |

Pivoted QR on scaled augmented equality rows handles small rank-deficient systems. Dropped rows receive zero prices, one possible choice when multipliers are nonunique. Returned solutions are checked against the original bounds, linear rows and cones. The maximum primal violation is reported in original units.

## Local verification and limits

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and Python with NumPy and SciPy. Set `PYTHON` to choose an interpreter. The script also runs base R when `Rscript` is available. It writes fresh measurements to `target/results.json` and checks the committed README tables. Use `./scripts/verify.sh --record` to replace the receipt and tables together. Verification is local only.

- Scale the model for the absolute primal check of 1e-6. Solver tolerances and empirical objective agreement are separate checks. Dense equality QR is capped at 256 rows and 262,144 matrix entries. Larger systems use backend presolve.
- Integer variables need finite bounds of magnitude below 2⁵². Continuous modes reject integer flags. Mixed-integer cones are unsupported. Rounding cuts require integral row data of magnitude at most 10⁹ and nonnegative variables. Cuts are root-only. Branch probes copy bases and may use substantial memory. The CLI returns `NodeLimit` at 100,000 processed nodes.
- The tests exercise small general MILPs and SOCPs. They do not establish performance on large unstructured instances or equivalence to MATLAB's full option set. No MATLAB runtime was timed.
