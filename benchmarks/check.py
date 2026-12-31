"""Run from workspace root after compiling both native executables."""
import json
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import PPoly
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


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
    n = 1024
    c = 1 + np.arange(n+1) * 17 % 31
    b = -(1 + np.arange(n) * 19 % 37)
    a = scipy.sparse.diags([-1., -1.], [0, 1], shape=(n, n+1), format="csc")
    samples = {"rust": native("target/release/kernel", "lp"),
               "simplex": native("target/release/kernel", "simplex"),
               "clang": native("target/reference", "lp"), "scipy": []}
    for i in range(10):
        start = time.perf_counter_ns()
        ref = linprog(c, A_ub=a, b_ub=b, method="highs-ds")
        elapsed = time.perf_counter_ns() - start
        assert ref.success
        if i:
            samples["scipy"].append((elapsed, ref.fun))
    assert all(t > 0 and s == ref.fun for runs in samples.values() for t, s in runs)
    medians = {k: statistics.median(t for t, _ in v) for k, v in samples.items()}
    return dict(rows=n, columns=n+1, median_ns=medians,
                checksums={k: v[0][1] for k, v in samples.items()},
                samples_ns={k: [t for t, _ in v] for k, v in samples.items()},
                speedup_vs={k: v / medians["rust"] for k, v in medians.items()},
                simplex_speedup_vs={k: v / medians["simplex"] for k, v in medians.items()})


def native(path, *args):
    lines = subprocess.check_output([path, *args], text=True).splitlines()
    assert len(lines) == 9
    return [(int(t), float(s)) for t, s in map(str.split, lines)]


def run():
    mechanisms()
    parity()
    costs = np.arange(1., 257.)
    caps = 1 + np.arange(256) % 7
    breaks = np.r_[0., caps.cumsum()]
    values = np.r_[0., (caps * costs).cumsum()]
    loads = (np.arange(262144) * 37 % 1019).astype(float)
    weights = 1 + np.arange(loads.size) % 13
    poly = PPoly(np.vstack([costs, values[:-1]]), breaks, extrapolate=False)
    # Independently check the LP value function against HiGHS.
    for d in [0, 1, 111, 333, 798, 1018, breaks[-1]]:
        ref = linprog(costs, A_eq=[np.ones(256)], b_eq=[d],
                      bounds=list(zip(np.zeros(256), caps)))
        assert ref.success and ref.fun == poly(d)
    expected = np.interp(loads, breaks, values)
    checksum = int(np.sum(expected * weights))
    samples = {"rust": native("target/release/kernel"), "clang": native("target/reference")}
    for name, fn in [("numpy", lambda: np.interp(loads, breaks, values)),
                     ("scipy", lambda: poly(loads))]:
        runs = []
        for i in range(10):
            start = time.perf_counter_ns()
            y = fn()
            elapsed = time.perf_counter_ns() - start
            np.testing.assert_array_equal(y, expected)
            if i:
                runs.append((elapsed, int(np.sum(y * weights))))
        samples[name] = runs
    assert all(t > 0 and s == checksum for runs in samples.values() for t, s in runs)
    medians = {k: statistics.median(t for t, _ in v) for k, v in samples.items()}
    result = dict(covering=covering(), utc=datetime.now(timezone.utc).isoformat(), host=platform.platform(),
                  cpu=(subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                               text=True).strip() if sys.platform == "darwin"
                       else platform.processor() or platform.machine()), python=sys.version.split()[0],
                  numpy=np.__version__, scipy=scipy.__version__,
                  rustc=subprocess.check_output(["rustc", "-V"], text=True).strip(),
                  clang=subprocess.check_output(["clang", "--version"], text=True).splitlines()[0],
                  kernel="dispatch value function", units=len(costs), loads=len(loads),
                  warmups=1, runs=9, median_ns=medians,
                  speedup_vs={k: v / medians["rust"] for k, v in medians.items()},
                  checksums={k: v[0][1] for k, v in samples.items()},
                  samples_ns={k: [t for t, _ in v] for k, v in samples.items()})
    Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(medians, checksum)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("parity requires Python assertions")
    run()
