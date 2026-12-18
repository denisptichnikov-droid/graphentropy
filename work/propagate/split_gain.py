"""Post hoc decomposition of Fisher log-volume change at fixed prefix.

The two intermediate combinations cross the decoder weights p and the derivative
columns at the two endpoints. These are diagnostics, not intervention predictions.
"""
import os
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = os.environ.get("PROBE_THREADS", "2")
import sys
import time
import numpy as np
from blocks import _drms, _linear, prob, rms
from geometry import JOBS, batches, directions, load_model, table
from propagation import spectrum


def score_columns(dz, p):
    return np.sqrt(p[:, None]) * (dz - np.sum(dz*p[:, None], -1, keepdims=True))


def volume(dz, p):
    return spectrum(score_columns(dz, p))[0]


def split(net, path, keys, i, domain):
    x = path[:, i]
    W = net.W
    tangent = np.array([directions(W, s, i, k, domain)[0] for s, k in zip(path, keys)])
    raw0 = spectrum(tangent)[0]
    u0 = _drms(x[:, None], tangent)
    normalized0 = spectrum(u0)[0]
    z0 = _linear(u0, W)
    p0 = prob(_linear(rms(x), W))
    f00 = volume(z0, p0)
    out = []
    for layer in range(i+1, net.l+1):
        tangent = net.jvp(path[:, layer-1], tangent, layer-1)
        if layer not in (i+1, net.l):
            continue
        y = path[:, layer]
        u = _drms(y[:, None], tangent)
        z = _linear(u, W)
        p = prob(_linear(rms(y), W))
        f10, f01, f11 = volume(z, p0), volume(z0, p), volume(z, p)
        raw_gain = spectrum(tangent)[0] - raw0
        norm_gain = spectrum(u)[0] - normalized0
        # Both orders of changing derivative and class weights contribute equally.
        weight = .5 * ((f11-f10) + (f01-f00))
        jac = .5 * ((f10-f00) + (f11-f01))
        assert np.allclose(jac + weight, f11-f00, rtol=0, atol=1e-10)
        values = dict(id=keys, layer=[layer]*len(keys), hidden=raw_gain,
                      rms_effect=norm_gain-raw_gain, normalized=norm_gain,
                      frozen_p=f10-f00, frozen_dz=f01-f00,
                      sensitivity=jac, weighting=weight, total=f11-f00)
        if not np.isfinite(list(values.values())).all():
            raise ValueError("Non-finite term in decomposition")
        out.extend(dict(zip(values, row)) for row in zip(*values.values()))
    return out


def run(tag):
    label, i, domain, n = JOBS[tag]
    net = load_model(label)
    rows = []
    t0 = time.perf_counter()
    for keys, path in batches(net, domain, n):
        rows.extend(split(net, path, keys, i, domain))
    assert len(rows) == 2*n
    table(f"split_{tag}.csv", rows)
    print(tag, "seconds", round(time.perf_counter()-t0, 2), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or JOBS:
        run(tag)
