"""Causal last-token interventions through remaining blocks, with two response checks."""
import os
import sys
import time

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = os.environ.get("PROBE_THREADS", "3")

import numpy as np
from blocks import rms, _drms, _linear, prob
from geometry import K, JOBS, batches, directions, load_model, table

EPS = (1e-4, .01)
SHIFT = .05


def spectrum(A):
    """A is (batch, longitudinal + K transverse, vocab), in 2 sqrt(p) coordinates."""
    ray = A[:, :1]
    ray = ray / np.linalg.norm(ray, axis=-1, keepdims=True)
    B = A[:, 1:] - ray * (A[:, 1:] * ray).sum(axis=-1, keepdims=True)
    eig = np.linalg.eigvalsh(B @ B.swapaxes(-1, -2))
    if not np.all(eig > 0):
        raise ValueError("Degenerate transverse response")
    logs = .5 * np.log(eig)
    return logs.mean(1), logs.std(1), np.ptp(logs, axis=1)


def derivative(net, x, tangent):
    p = prob(_linear(rms(x), net.W))
    dz = _linear(_drms(x[:, None], tangent), net.W)
    a = np.sqrt(p[:, None]) * (dz - (p[:, None]*dz).sum(-1, keepdims=True))
    return p, a


def measure(net, states, keys, i, domain):
    x = states[:, i]
    rays = np.array([directions(net.W, s, i, k, domain)[0]
                     for s, k in zip(states, keys)])
    h = np.concatenate([x[:, None] + t*rays
                        for e in EPS for t in (e, -e)], axis=1)
    jac = rays
    cols = dict(id=keys, residual=np.linalg.norm(x, axis=1))
    depth = []
    for layer in range(i, net.l+1):
        center = states[:, layer]
        p, analytic = derivative(net, center, jac)
        entropy = -np.sum(p * np.log(p), axis=1)
        vol, sd, span = spectrum(analytic)
        if layer == i:
            cols.update(entropy=entropy, peak=p.max(1), vol=vol, sd=sd, span=span)
            true0 = vol
            origins = {}
        if layer == i+1:
            cols["j_first"] = vol - true0
        if layer == net.l:
            cols.update(j_final=vol-true0, sd_final=sd, span_final=span,
                        entropy_final=entropy)
        for j, name in enumerate(("small", "large")):
            if j and layer not in (i, net.l):
                continue
            start = 2*j*(K+1)
            y = h[:, start:start+2*(K+1)]
            ps = prob(_linear(rms(y), net.W))
            a, b = np.split(np.sqrt(ps), 2, axis=1)
            measured = (a-b)/EPS[j]
            fd = spectrum(measured)[0]
            if layer == i:
                origins[name] = fd
            if layer == net.l:
                cols[name] = fd - origins[name]
                cols["flip_"+name] = np.mean(ps.argmax(2) != p.argmax(1)[:, None], 1)
                cols["rel_"+name] = np.max(
                    np.linalg.norm(measured - analytic, axis=-1) /
                    np.linalg.norm(analytic, axis=-1), axis=1)
            if j == 0:
                if layer == i+1:
                    cols["first"] = fd - origins[name]
                for k, key in enumerate(keys):
                    depth.append(dict(id=key, layer=layer, entropy=entropy[k],
                                      vol=fd[k], gain=fd[k]-origins[name][k],
                                      j_gain=vol[k]-true0[k]))
            del ps, measured, a, b
        if layer < net.l:
            jac = net.jvp(center, jac, layer)
            h = net.step(h, layer)
    # A translated pencil, held fixed in residual coordinates as the center moves.
    shifted = []
    for sign in (-1, 1):
        center = x + sign*SHIFT*rays[:, 0]
        jac = rays
        for layer in range(i, net.l):
            jac = net.jvp(center, jac, layer)
            center = net.step(center[:, None], layer)[:, 0]
        shifted.append(spectrum(derivative(net, center, jac)[1])[0])
    cols.update(shift_minus=shifted[0]-vol, shift_plus=shifted[1]-vol,
                even=(shifted[0]+shifted[1])/2-vol)
    assert np.isfinite(np.asarray(list(cols.values()))).all()
    return [dict(zip(cols, row)) for row in zip(*cols.values())], depth


def run(tag):
    label, i, domain, n = JOBS[tag]
    net = load_model(label)
    rows, trajectory = [], []
    t0 = time.perf_counter()
    for keys, states in batches(net, domain, n):
        q, a = measure(net, states, keys, i, domain)
        rows.extend(q)
        trajectory.extend(a)
        print(tag, len(rows), round(time.perf_counter()-t0, 2), flush=True)
    table(f"response_{tag}.csv", rows)
    table(f"depth_{tag}.csv", trajectory)


if __name__ == "__main__":
    for tag in sys.argv[1:] or JOBS:
        run(tag)
