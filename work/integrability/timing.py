"""Time a single 42M log-volume gain estimate after a clean trace.

Run python -B work/integrability/timing.py after fit.py and truth.py.
Both methods receive states, prefix cache, p, q and the same nine directions.
Only the potential uses a precomputed decoder diagonal and fitted coefficients.
Each full evaluation recomputes v0. Separate runs also measure v0 alone and
the two incremental costs when v0 can be reused. No I/O or fitting is timed.
"""
import os

THREADS = 2
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = str(THREADS)

import json
import platform
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from features import (HERE, _drms, _linear, design, load_model, log_potential,
                      panels_with_sources, path_stats, prob, read, rms, volume, window)
from fit import FITS, train_data

SEED = 20261218
WARMUP = 2
REPEATS = 15
BATCH = 8


def fit_correction():
    """Same fixed ridge as analyze.forecast, fitted once on historical data."""
    data = train_data("42M")
    columns, offset = FITS["potential_path"]
    response = data["y"] - data[offset]
    matrix = np.column_stack([data[k] for k in columns])
    center, sd = matrix.mean(0), matrix.std(0)
    sd[sd < 1e-12] = 1.
    z = (matrix-center)/sd
    intercept = response.mean()
    beta = np.linalg.solve(z.T @ z + 3*np.eye(len(columns)), z.T @ (response-intercept))

    def correction(cols):
        x = np.column_stack([cols[k] for k in columns])
        return intercept + ((x-center)/sd) @ beta

    return correction


def estimators(net, path, keys, diagonal, correction):
    """Use immediately, before the next net.trace replaces the prefix cache."""
    i = net.l//2
    x, y = path[:, i], path[:, -1]
    p, q = (prob(_linear(rms(h), net.W)) for h in (x, y))
    rays, _ = design(net, path, keys, "stories")

    def initial():
        return volume(_linear(_drms(x[:, None], rays), net.W), p)

    def potential(v0):
        nx = np.linalg.norm(x, axis=1)
        ratio = np.log(np.linalg.norm(y, axis=1)/nx)
        cols = path_stats(path, i)
        cols.update(norm_ratio=ratio, ln_residual=np.log(nx))
        return correction(cols) + (log_potential(q, diagonal) + (-v0-ratio))

    def ordered(v0):
        tangent = rays
        for layer in range(i, net.l):
            tangent = net.jvp(path[:, layer], tangent, layer)
        return volume(_linear(_drms(y[:, None], tangent), net.W), q) - v0

    cached = initial()
    return dict(v0=initial,
                potential_path=lambda: potential(initial()),
                ordered=lambda: ordered(initial()),
                potential_path_without_v0=lambda: potential(cached),
                ordered_without_v0=lambda: ordered(cached))


def measure(methods, rng):
    """Balance each method's position in a round using shuffled cyclic orders."""
    samples = {k: [] for k in methods}
    for _ in range(WARMUP):
        for name in rng.permutation(list(methods)):
            methods[name]()
    n = len(methods)
    if REPEATS % n:
        raise ValueError("REPEATS must be a multiple of the number of methods")
    for _ in range(REPEATS//n):
        order = rng.permutation(list(methods))
        for shift in rng.permutation(n):
            for name in np.roll(order, shift):
                run = methods[name]
                start = perf_counter_ns()
                run()
                samples[name].append((perf_counter_ns()-start)/1e6)
    return samples


def summarize(samples):
    times = {}
    for name, values in samples.items():
        lo, mid, hi = np.quantile(values, [.25, .5, .75])
        times[name] = dict(q25=lo, median=mid, q75=hi)
    med = {name: row["median"] for name, row in times.items()}
    return dict(ms_per_batch=times,
                ordered_over_potential=med["ordered"]/med["potential_path"],
                ordered_over_potential_without_v0=(
                    med["ordered_without_v0"]/med["potential_path_without_v0"]),
                v0_fraction={k: med["v0"]/med[k] for k in ("potential_path", "ordered")})


def benchmark():
    rng = np.random.default_rng(SEED)
    correction = fit_correction()
    x, p, y = [read(f"{k}_42M_stories.csv") for k in ("X", "P", "Y")]
    data, indices = panels_with_sources()
    net = load_model("42M")
    diagonal = np.sum((net.W-net.W.mean(0))**2, axis=1)
    diagonal /= diagonal.mean()
    cpu = platform.processor() or platform.machine()
    cpuinfo = "/proc/cpuinfo"
    if os.path.isfile(cpuinfo):
        with open(cpuinfo, encoding="utf-8") as f:
            cpu = next((s.split(":", 1)[1].strip() for s in f if s.startswith("model name")), cpu)
    pools = [{k: d[k] for k in ("internal_api", "version", "num_threads")}
             for d in threadpool_info() if d["user_api"] == "blas"]
    if any(d["num_threads"] != THREADS for d in pools):
        raise RuntimeError(f"Unexpected BLAS thread count: {pools}")
    report = dict(model="42M", domain="stories", batch_size=BATCH, threads=THREADS,
                  cpu=cpu, blas=pools, python=platform.python_version(), numpy=np.__version__,
                  seed=SEED, warmup=WARMUP, repeats_per_batch=REPEATS,
                  timing="Wall time after clean trace, p, q, diagonal, rays and ridge fit. "
                         "Ratios use medians of independently timed calls.",
                  batches=[])
    combined, errors = {}, {}
    # First 32 panel rows, grouped by length just as in features.batches.
    for start in (0, 1, 2*BATCH, 2*BATCH+1):
        keys = list(range(start, start+2*BATCH, 2))
        sources = [indices["stories"][k] for k in keys]
        for ref in (x, p, y):
            np.testing.assert_array_equal(ref["id"][keys], keys)
            np.testing.assert_array_equal(ref["source"][keys], sources)
        tokens = np.stack([window(data, "stories", k) for k in keys])
        methods = estimators(net, net.trace(tokens), keys, diagonal, correction)
        refs = dict(v0=y["v0"], potential_path=p["potential_path"], ordered=y["ordered"])
        np.testing.assert_allclose(x["vol"][keys], refs["v0"][keys], rtol=0, atol=1e-9)
        for name, run in methods.items():
            ref = refs[name.removesuffix("_without_v0")][keys]
            actual = run()
            np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-9, err_msg=name)
            errors[name] = max(errors.get(name, 0.), np.max(np.abs(actual-ref)))
        samples = measure(methods, rng)
        for name, values in samples.items():
            combined.setdefault(name, []).extend(values)
        report["batches"].append(dict(ids=keys, tokens=tokens.shape[1], **summarize(samples)))
    report.update(max_abs_error_vs_csv=errors, overall=summarize(combined))
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=THREADS):
        result = benchmark()
    (HERE/"timing.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                    encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
