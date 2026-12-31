"""Render the measured portion of README from the checked receipt."""
import json
import sys
from pathlib import Path

RECEIPT = Path("benchmarks/results.json")
README = Path("README.md")
BEGIN = "<!-- start measurements -->"
END = "<!-- end measurements -->"


def tables(d):
    full = d["full_cvar"]
    cases = d["benchmarks"]
    labels = {"simplex": "Minimax LP, simplex", "interior": "Minimax LP, interior",
              "intlinprog": "Three-industry MILP", "coneprog": "Volatility SOCP",
              "rolling_200": "200-day ES", "rolling_500": "500-day ES"}
    lines = ["| Full history, worst 338 days | Mean daily loss |",
             "|---|---:|",
             f'| Equal weights | {full["equal_weight_es"]:.6%} |',
             f'| Optimized, 10% cap | {full["expected_shortfall"]:.6%} |',
             "", f'The absolute objective difference from HiGHS was {full["abs_diff"]:.3g} in decimal returns.',
             "", "| Window / tail | LPs | Mean ES (bp) | Peak ES (bp) | Industry | First peak end |",
             "|---|---:|---:|---:|---|---|"]
    for case in ("rolling_200", "rolling_500"):
        v = cases[case]
        lines.append(f'| {v["window"]} / {v["tail"]} | {v["problems"]:,} | {v["mean_es_bp"]:.2f} | '
                     f'{v["peak_es_bp"]:.1f} | {v["peak_asset"]} | {v["peak_end"]} |')
    lines += ["", "### Same-host timings", "",
              f'{d["cpu"]}, {d["utc"][:10]} UTC. Each entry is the median of nine timed runs after one warmup. '
              'Speedup is reference time divided by Rust time. Values below 1 favor the reference.',
              "", "| Workload | Reference | Rust ms | Ref ms | Speedup | Rust objective or checksum | Max abs diff |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for case, v in cases.items():
        times = v["median_ms"]
        for ref, ms in times.items():
            if ref != "rust":
                lines.append(f'| {labels[case]} | {ref} | {times["rust"]:.6f} | {ms:.6f} | '
                             f'{v["speedup_vs"][ref]:.2f}× | {v["checksums"]["rust"]:.13g} | '
                             f'{v["max_abs_diff"][ref]:.3g} |')
    if "verification_repeat" in d:
        repeat = d["verification_repeat"]["benchmarks"]["rolling_500"]["median_ms"]
        lines += ["", f'A second nine-run verification reversed the narrow 500-day lead '
                  f'(Rust {repeat["rust"]:.6f} ms, Clang {repeat["clang"]:.6f} ms). '
                  'Treat that case as a tie. The receipt includes this repeat under `verification_repeat`.']
    return "\n".join(lines)


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--record"]):
        raise SystemExit("usage: scripts/verify.sh [--record]")
    record = len(sys.argv) == 2
    raw = (Path("target/results.json") if record else RECEIPT).read_text()
    md = README.read_text()
    prefix, rest = md.split(BEGIN)
    _, suffix = rest.split(END)
    new = prefix + BEGIN + "\n\n" + tables(json.loads(raw)) + "\n\n" + END + suffix
    if record:
        RECEIPT.write_text(raw)
        README.write_text(new)
    elif md != new:
        raise SystemExit("README tables differ from benchmarks/results.json")
