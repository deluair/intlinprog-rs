"""Run from workspace root after compiling both native executables."""
import gzip
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize


def cli(mode, model):
    p = subprocess.run(["target/release/intlinprog", mode], input=json.dumps(model),
                       text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError((p.stderr, model))
    return json.loads(p.stdout)


def mechanisms():
    binary = dict(lower=0, upper=1, cost=-1, integer=True)
    triangle = dict(vars=[binary]*3, le=[
        dict(terms=[[i, 1], [j, 1]], rhs=1) for i, j in [(0, 1), (0, 2), (1, 2)]])
    integer = dict(binary, upper=3)
    mixed = dict(vars=[integer, dict(cost=2, lower=0)],
                 le=[dict(terms=[[0, 2], [1, -1]], rhs=3)])
    fractional = dict(vars=[integer], le=[dict(terms=[[0, 1]], rhs=1.5)])
    for model, key in [(triangle, "clique"), (mixed, "mir"), (fractional, "probes")]:
        result = cli("intlinprog", model)
        assert result["objective"] == -1
        assert result["stats"][key] > 0 and result["stats"]["pump_steps"] > 0
    for model, mode, expected in [
        (dict(vars=[dict(cost=1)]), "linprog", "Unbounded"),
        (dict(vars=[integer], eq=fractional["le"]), "intlinprog", "Infeasible"),
        (triangle, "interior", "InvalidModel"),
        (dict(vars=[dict(cost=1)], soc=[[dict(terms=[], rhs=-1), dict(terms=[], rhs=0)]]),
         "coneprog", "Infeasible"),
    ]:
        p = subprocess.run(["target/release/intlinprog", mode], input=json.dumps(model),
                           text=True, capture_output=True)
        assert p.returncode and f'"{expected}"' in p.stderr, p.stderr


def parity():
    rng = np.random.default_rng(1357)
    for case in range(24):
        a = rng.integers(0, 12, (6, 12))
        a[rng.random(a.shape) < 0.55] = 0
        b = np.maximum(a.sum(axis=1) // 3, 1)
        c = -rng.integers(1, 21, 12)
        flags = np.arange(12) % 3 != 0 if case % 2 else np.ones(12, bool)
        model = dict(vars=[dict(cost=int(t), lower=0, upper=1) for t in c],
                     le=[dict(terms=[[j, int(v)] for j, v in enumerate(row) if v],
                              rhs=int(rhs)) for row, rhs in zip(a, b)])
        ref = linprog(c, A_ub=a, b_ub=b, bounds=(0, 1))
        assert ref.success
        for mode in ["linprog", "interior", "intlinprog"]:
            if mode == "intlinprog":
                for v, flag in zip(model["vars"], flags):
                    v["integer"] = bool(flag)
                ref = milp(c, integrality=flags.astype(int), bounds=Bounds(0, 1),
                           constraints=LinearConstraint(a, -np.inf, b),
                           options={"mip_rel_gap": 0.0})
                assert ref.success
            result = cli(mode, model)
            x = np.array(result["x"])
            assert np.all(a @ x <= b + 1e-6)
            assert x.min() >= -1e-6 and x.max() <= 1 + 1e-6
            if mode == "intlinprog":
                assert np.array_equal(x[flags], np.rint(x[flags]))
            np.testing.assert_allclose([result["objective"], c @ x], ref.fun,
                                       rtol=1e-7, atol=1e-6)
    # Minimize t with x+y=2, x,y>=0, ||(x,y)|| <= t.
    model = dict(vars=[dict(cost=1), dict(cost=0, lower=0), dict(cost=0, lower=0)],
                 eq=[dict(terms=[[1, 1], [2, 1]], rhs=2)],
                 soc=[[dict(terms=[[j, -1]], rhs=0) for j in range(3)]])
    np.testing.assert_allclose(cli("coneprog", model)["x"], [np.sqrt(2), 1, 1], atol=1e-6)
    for k in range(2, 10):
        c = rng.integers(-8, 9, k)
        model = dict(vars=[dict(cost=int(t)) for t in c],
                     soc=[[dict(terms=[], rhs=1)] +
                          [dict(terms=[[j, -1]], rhs=0) for j in range(k)]])
        sol = cli("coneprog", model)
        np.testing.assert_allclose(sol["x"], -c / np.linalg.norm(c), atol=1e-6)
        np.testing.assert_allclose(sol["objective"], -np.linalg.norm(c), atol=1e-6)


def covering():
    rng = np.random.default_rng(37)
    for n in range(2, 64):
        c = rng.integers(0, 21, n)
        b = -rng.integers(0, 101, n-1)
        a = scipy.sparse.diags([-1., -1.], [0, 1], shape=(n-1, n))
        model = dict(vars=[dict(lower=0, cost=int(t)) for t in c],
                     le=[dict(terms=[[i, -1], [i+1, -1]], rhs=int(t))
                         for i, t in enumerate(b)])
        ref = linprog(c, A_ub=a, b_ub=b)
        assert ref.success and cli("linprog", model)["objective"] == ref.fun

DATA = Path("data/ff49_daily_2000_2026.csv.gz")
WORK = Path("target")
KERNEL = WORK / "release/kernel"
THREADS = 4


def output(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def native(*cmd):
    lines = output(*map(str, cmd)).splitlines()
    assert len(lines) == 9
    return [(int(t), float(s)) for t, s in map(str.split, lines)]


def timed(fn, check):
    runs = []
    for i in range(10):
        start = time.perf_counter_ns()
        y = fn()
        elapsed = time.perf_counter_ns() - start
        s = check(y)
        if i:
            runs.append((elapsed, float(s)))
    return runs


def report(samples, **details):
    medians = {k: statistics.median(t for t, _ in v)/1e6 for k, v in samples.items()}
    checksums = {k: runs[0][1] for k, runs in samples.items()}
    errors = {k: max(abs(s-checksums["rust"]) for _, s in runs)
              for k, runs in samples.items()}
    assert all(t > 0 and np.isfinite(s) for runs in samples.values() for t, s in runs)
    assert max(errors.values()) <= 1e-10, (checksums, errors)
    print(medians, checksums, flush=True)
    return dict(**details, median_ms=medians, checksums=checksums, max_abs_diff=errors,
                speedup_vs={k: v/medians["rust"] for k, v in medians.items()},
                samples_ns={k: [t for t, _ in v] for k, v in samples.items()})


def rolling(x, names, dates, w, k):
    # x has contiguous series, stored as signed integer basis points.
    m, n = x.shape
    x.tofile(WORK/"returns.bin")
    windows = np.lib.stride_tricks.sliding_window_view(x, w, axis=1)

    def partition():
        return -np.partition(windows, k-1, axis=2)[:, :, :k].sum(axis=2)

    expected = partition()
    # Solve the underlying LP independently on the first, last and worst windows.
    for j, t in [(0, 0), (m-1, n-w), np.unravel_index(expected.argmax(), expected.shape)]:
        lp = linprog(windows[j, t], A_eq=np.ones((1, w)), b_eq=[k], bounds=(0, 1))
        assert lp.success and -lp.fun == expected[j, t]
    weights = 1 + np.arange(expected.size) % 13

    def check(y):
        np.testing.assert_array_equal(y, expected)
        return int(y.ravel() @ weights)

    samples = {}
    files = {"rust": [KERNEL, "rolling", DATA, WORK/"rust.bin", w, k, THREADS],
             "clang": [WORK/"reference", WORK/"returns.bin", WORK/"clang.bin", n, m, w, k, THREADS]}
    if shutil.which("Rscript"):
        files["R"] = ["Rscript", "--vanilla", "benchmarks/reference.R",
                      WORK/"returns.bin", WORK/"R.bin", n, m, w, k]
    errors = {}
    for name, cmd in files.items():
        samples[name] = native(*cmd)
        y = np.fromfile(WORK/f"{name}.bin", dtype="<i4").reshape(expected.shape)
        assert check(y) == samples[name][0][1]
        errors[name] = int(abs(y-expected).max())
    samples["numpy"] = timed(partition, check)
    j, t = np.unravel_index(expected.argmax(), expected.shape)
    return report(samples, window=w, tail=k, problems=expected.size, max_vector_error_bp=errors,
                  peak_es_bp=float(expected[j, t]/k), peak_asset=names[j],
                  peak_end=dates[t+w-1], mean_es_bp=float(expected.mean()/k))


def row(a, rhs):
    return dict(terms=[[j, float(v)] for j, v in enumerate(a) if v], rhs=rhs)


def portfolio(mode, panel):
    # Last quarter, first ten industries. Minimax loss, or minimum daily volatility.
    r = panel[-63:, :10]
    n = r.shape[1]
    integer = mode == "intlinprog"
    units = 3 if integer else 1
    cap = 1 if integer else 0.4
    c = np.r_[np.zeros(n), 1.]
    budget = np.r_[np.ones(n), 0.]
    bounds = [(0, cap)]*n + [(None, None)]
    model = dict(vars=[dict(cost=0, lower=0, upper=cap, integer=integer)]*n+[dict(cost=1)],
                 eq=[row(budget, units)])
    if mode == "coneprog":
        f = (r-r.mean(axis=0))/np.sqrt(len(r)-1)
        model["soc"] = [[row(-c, 0)] + [row(a, 0) for a in f]]
        # SLSQP solves the equivalent variance QP, scaled to percent squared.
        q = (f.T @ f)*10000
        x0 = np.full(n, 1/n)
        constraint = LinearConstraint(np.ones(n), 1., 1.)

        def reference():
            return minimize(lambda x: x@q@x, x0, jac=lambda x: 2*q@x, method="SLSQP",
                            bounds=bounds[:-1], constraints=constraint, options={"ftol": 1e-14})

        def value(x):
            return np.linalg.norm(f@x)
        engine = "scipy_slsqp"
    else:
        a = np.column_stack((-r/units, -np.ones(len(r))))
        b = np.zeros(len(r))
        model["le"] = [row(v, 0) for v in a]

        def value(x):
            return np.max(-r@x/units)
        if integer:
            constraints = [LinearConstraint(a, -np.inf, b), LinearConstraint(budget, units, units)]
            box = Bounds(np.r_[np.zeros(n), -np.inf], np.r_[np.ones(n), np.inf])

            def reference():
                return milp(c, integrality=budget, bounds=box, constraints=constraints,
                            options={"mip_rel_gap": 0.})
            engine = "scipy_milp"
        else:
            method = "highs-ds" if mode == "simplex" else "highs-ipm"

            def reference():
                return linprog(c, A_ub=a, b_ub=b, A_eq=[budget], b_eq=[1], bounds=bounds,
                               method=method)
            engine = "scipy_"+method

    def feasible(x, obj):
        assert abs(sum(x)-units) <= 1e-8 and min(x) >= -1e-8 and max(x) <= cap+1e-8
        assert not integer or np.max(abs(x-np.rint(x))) < 1e-8
        assert abs(value(x)-obj) <= 1e-10, (mode, value(x), obj)
        return obj

    def check(s):
        assert s.success, s.message
        return feasible(s.x[:n], np.sqrt(s.fun)/100 if mode == "coneprog" else s.fun)

    path = WORK/"portfolio.json"
    path.write_text(json.dumps(model))
    samples = {"rust": native(KERNEL, mode, path, WORK/"solution.json"),
               engine: timed(reference, check)}
    sol = json.loads((WORK/"solution.json").read_text())
    assert samples["rust"][-1][1] == sol["objective"]
    feasible(np.array(sol["x"][:n]), sol["objective"])
    return report(samples, assets=n, days=len(r), weights=[v/units for v in sol["x"][:n]],
                  stats=sol["stats"])


def full_cvar(panel, names):
    m, n = panel.shape
    k = 338
    cap = .1
    sol = json.loads(output("target/release/intlinprog", "cvar", DATA, str(k), str(cap)))
    w = np.array(sol["weights"])
    assert sol["observations"] == m and sol["omitted"] == 0 and sol["assets"] == names
    assert abs(w.sum()-1) <= 1e-10 and w.min() >= -1e-10 and w.max() <= cap+1e-10
    ref = linprog(np.r_[np.zeros(n), 1., np.full(m, 1/k)],
                  A_ub=sparse.hstack([-panel, -np.ones((m, 1)), -sparse.eye(m)]),
                  b_ub=np.zeros(m), A_eq=[np.r_[np.ones(n), np.zeros(1+m)]], b_eq=[1],
                  bounds=[(0, cap)]*n+[(None, None)]+[(0, None)]*m, method="highs-ipm",
                  options={"ipm_optimality_tolerance": 1e-11})
    assert ref.success
    es = np.sort(-panel@w)[-k:].mean()
    diff = abs(ref.fun-sol["expected_shortfall"])
    assert max(diff, abs(es-sol["expected_shortfall"])) <= 1e-10, (es, ref.fun, sol)
    return dict(sol, tail=k, cap=cap, highs=ref.fun, abs_diff=diff, recomputed=es,
                equal_weight_es=np.sort(-panel.mean(axis=1))[-k:].mean())


def run():
    # Exercise both file modes as users invoke them.
    sample = WORK/"missing.csv"
    sample.write_text("date,a,b\n01,.01,.03\n02,NaN,0\n03,-.01,.02\n")
    y = json.loads(output("target/release/intlinprog", "rolling", sample, "2", "1"))
    assert y["omitted"] == 1 and y["loss_sums_bp"] == [[100], [-200]]
    model = WORK/"sparse.json"
    model.write_text('{"vars":[{"lower":3,"cost":2}]}')
    assert json.loads(output("target/release/intlinprog", "linprog", model))["objective"] == 6
    mechanisms()
    parity()
    covering()
    raw = gzip.decompress(DATA.read_bytes())
    hashes = {DATA.name: sha256(DATA.read_bytes()).hexdigest(), DATA.stem: sha256(raw).hexdigest()}
    assert all(h in Path("data/MANIFEST.md").read_text() for h in hashes.values())
    names = raw.splitlines()[0].decode().split(",")[1:]
    data = np.loadtxt(DATA, delimiter=",", skiprows=1)
    dates = data[:, 0].astype(int).tolist()
    panel = data[:, 1:]
    assert panel.shape == (6748, 49) and np.all(np.diff(dates) > 0)
    x = np.ascontiguousarray(np.rint(panel.T*1e4), dtype="<i2")
    np.testing.assert_allclose(x, panel.T*1e4, atol=1e-10, rtol=0)
    # Confirm the special portfolio MILP independently by exhaustive enumeration.
    exhaustive = min(np.max(-panel[-63:, ix].mean(axis=1)) for ix in combinations(range(10), 3))
    cases = {mode: portfolio(mode, panel) for mode in
             ["simplex", "interior", "intlinprog", "coneprog"]}
    assert abs(exhaustive-cases["intlinprog"]["checksums"]["rust"]) <= 1e-10
    cases["intlinprog"]["enumeration"] = float(exhaustive)
    full = full_cvar(panel, names)
    for w, k in [(200, 10), (500, 5)]:
        cases[f"rolling_{w}"] = rolling(x, names, dates, w, k)
    apple = sys.platform == "darwin"
    result = dict(utc=datetime.now(timezone.utc).isoformat(), host=platform.platform(),
                  cpu=output("sysctl", "-n", "machdep.cpu.brand_string") if apple else platform.processor(),
                  logical_cpus=os.cpu_count(),
                  memory_bytes=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES"),
                  python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  R=output("Rscript", "--version") if shutil.which("Rscript") else None,
                  rustc=output("rustc", "-V"), clang=output("clang", "--version").splitlines()[0],
                  clang_flags=os.getenv("CLANG_FLAGS", "external build"), rustflags=os.getenv("RUSTFLAGS", "").strip(),
                  solvers={p["name"]: p["version"] for p in json.loads(output(
                      "cargo", "metadata", "--locked", "--format-version=1"))["packages"]
                           if p["name"] in ("microlp", "clarabel", "nalgebra")},
                  profile="release opt-level=3 lto=fat codegen-units=1", rolling_native_threads=THREADS,
                  data=dict(sha256=hashes, first=dates[0], last=dates[-1], rows=len(panel), assets=len(names)),
                  warmups=1, runs=9, benchmarks=cases, full_cvar=full)
    (WORK/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("parity requires Python assertions")
    run()
