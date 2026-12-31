# Codebase ledger

## 2026-12-31 · v2

The previous receipt timed a generated path cover and a generated dispatch grid. The covering comparison used a specialized Rust recurrence against a dense C tableau. Those timings have been retired. Both library operations remain available and have regression coverage. The release profile already specified optimization level 3, fat LTO and one codegen unit.

| Location | Responsibility and changes |
|---|---|
| [Model and solvers](../crates/intlinprog-core/src/lib.rs) | Validate sparse input, invoke microlp or Clarabel, and recompute objectives with compensated summation. Two passes populate CSC directly. Solution statistics include maximum original violation, simplex prices and reduced costs or conic gap and dual residual. |
| [Presolve](../crates/intlinprog-core/src/presolve.rs) | Pivoted QR of normalized augmented equalities, with RHS included. Lift prices to original row order. Try the full system if reduction fails. Thin QR of tall dense affine cone tails preserves the constant column and checks the original norm after solving. |
| [Branch and cut](../crates/intlinprog-core/src/mip.rs) | Accept a checked feasible start. New minimal binary covers supplement clique, CG and MIR separation. Move the root basis through successive cuts, reuse coefficient scratch space, avoid cloning the constraint matrix during pump iterations and partially select strong branching candidates. |
| [Risk](../crates/intlinprog-core/src/risk.rs) | Parse CSV and gzip panels, build capped historical CVaR LPs, and solve rolling capped-simplex objectives. Each scoped worker owns a contiguous asset block and reuses one histogram. It tracks mass and sum below the threshold. When exactly K observations are below it, any threshold in the intervening gap is optimal. |
| [CLI](../crates/intlinprog-cli/src/main.rs) | Sparse JSON from files or stdin, decimal panel optimization and exact-tick rolling output. |
| [Data](../data/MANIFEST.md) | Source, sample dates, shape and hashes for the lossless public extract. |
| [Local gate](../scripts/verify.sh) | Reject workflows and tracked runner files. Run formatting, lint, tests, native builds, numerical checks and measurement. The default saves local results under target. The record option refreshes the [receipt](../benchmarks/results.json) and [generated tables](../benchmarks/tables.py). |

## Evidence

- [Rust regression tests](../crates/intlinprog-core/tests/regression.rs) exercise dependent and contradictory equalities, lifted prices, affine cone compression, integer bounds, starts, covers, node limits, missing and malformed observations, histogram ties and extreme ticks, and dispatch boundaries. Two doctests cover basic LP, MILP and SOCP use.
- [Python checks](../benchmarks/check.py) retain 24 generated sparse model families, 62 path covers, analytic cone optima and targeted solver status and mechanism checks. These numerical regressions use solver-scale tolerances. All timed cases use observed returns.
- The empirical gate compares objective values within 1e-10. SciPy uses HiGHS simplex, interior point and MILP, and SLSQP on the equivalent variance objective. All 120 three-asset portfolios are also enumerated. The full-history CVaR objective is checked against both HiGHS and a direct sort of realized losses.
- The [Rust](../benchmarks/kernel.rs), [Clang](../benchmarks/reference.c) and [base R](../benchmarks/reference.R) rolling results match NumPy partition element by element. Both native programs include worker creation in each timed solve. Checksums and IO are outside the timer. The raw receipt records the Apple M4 host, compiler flags, solver versions and nine samples per method.

## Remaining limits

Branch probes still copy bases. Clique construction skips rows over 512 terms. The search separates at the root only and lacks scalable tree memory management. General sparse solver performance beyond the measured models remains open. R and C are rolling references only. The full-history LP is a correctness check outside timing. The observed general SciPy speedups are below 10×. No results for MATLAB or Stata are inferred.
