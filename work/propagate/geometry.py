"""Fisher geometry and intervention design. Run from the repo root."""
import csv
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = os.environ.get("PROBE_THREADS", "4")

import numpy as np
from blocks import Blocks, IDS, rms, _drms, prob
import model
from ricci import frame

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(WORK.parent))
from prepare_data import tokenizer, ASSETS, WINDOWS

K = 8
JOBS = {
    "mid42": ("42M", 4, "stories", 128),
    "sh42": ("42M", 4, "plays", 64),
    "early42": ("42M", 2, "stories", 64),
    "mid15": ("15M", 3, "stories", 64),
    "mid110": ("110M", 6, "stories", 64),
}


def load_model(label):
    standard = model.MODELS
    try:
        # Optional second download. Net checks the pinned SHA for either path.
        if label == "42M" and (HERE / "download" / "stories42M.bin").exists():
            model.MODELS = HERE / "download"
        return Blocks(label)
    finally:
        model.MODELS = standard


def inputs(domain, n):
    if domain == "stories":
        assert model.digest(IDS) == WINDOWS[1][-1]
        a = np.load(IDS, allow_pickle=False)
        rows = {i: a[i, :24-i%2] for i in range(48, 48+n)}
    else:
        for f in ("lm15/tokenizer.bin", "lm_data/input.txt"):
            assert model.digest(WORK / f) == ASSETS[f][0]
        encode, _ = tokenizer(WORK / "lm15/tokenizer.bin", 32000)
        raw = (WORK / "lm_data/input.txt").read_text("utf8")
        rows = {}
        for i, start in enumerate(np.linspace(0, len(raw)-256, n, dtype=int)):
            piece = raw[start:start+256].split(maxsplit=1)[1]
            seq = encode(piece)[1:]
            assert len(seq) > 24
            rows[i] = np.asarray(seq[:24])
    assert len({tuple(a) for a in rows.values()}) == n
    return rows


def batches(net, domain, n):
    rows = inputs(domain, n)
    for length in (24, 23):
        keys = [k for k, row in rows.items() if len(row) == length]
        for j in range(0, len(keys), 8):
            ids = keys[j:j+8]
            yield ids, net.trace(np.stack([rows[k] for k in ids]))


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def directions(W, states, i, key, domain):
    x = states[i]
    r = np.linalg.norm(x)
    a = unit(x)
    v = states[i+1] - x
    v = v - a * (a @ v)
    scale = np.linalg.norm(v) / r
    v = r * unit(v)
    p = prob(W @ rms(x))
    dz = W @ _drms(x, v)
    g = _drms(x, W.T @ (p * (dz - p @ dz)))
    b = unit(g - (g @ a)*a)
    rng = np.random.default_rng([41902, key, int(domain == "plays"), len(x)])
    w = rng.normal(size=(K, len(x)))
    w -= np.outer(w @ a, a) + np.outer(w @ b, b)
    return np.vstack([v, r * unit(w)]), scale


def geometry(W, states, i, key, domain):
    x = states[i]
    rays, scale = directions(W, states, i, key, domain)
    p = prob(W @ rms(x))
    s = np.sqrt(p)
    X = (W - p @ W) * s[:, None]
    Y = X @ _drms(x, rays).T
    nu = np.linalg.norm(Y[:, 0])
    v = Y[:, 0] / nu
    E = np.linalg.qr(Y[:, 1:])[0]
    assert np.max(abs(v @ E)) < 1e-8
    # Incoming and outgoing chords in one tangent space, and discrete acceleration.
    left = X @ (rms(x) - rms(states[i-1]))
    right = X @ (rms(states[i+1]) - rms(x))
    cosine = unit(left) @ unit(right)
    Q, _, cond, method = frame(X, s, "chol")
    del X
    speed = (right + left) / 2
    acc = right - left + .5 * Q @ (Q.T @ (speed**2 / s))
    acc -= unit(speed) * (unit(speed) @ acc)
    bend = np.linalg.norm(acc) / np.linalg.norm(speed)**2
    # Full trace of the Jacobi operator in the d-dimensional affine decoder.
    sv = v / s
    T = Q.T @ (Q * sv[:, None])
    tau = Q.T @ (np.einsum("ij,ij->i", Q, Q) / s)
    cvv = Q.T @ (sv * v)
    ric = (np.sum(T*T) - tau @ cvv) / (4*(W.shape[1]-1))
    # Trace on the observed Fisher-orthonormal pencil.
    cve = Q.T @ (sv[:, None] * E)
    cee = Q.T @ (E**2 / s[:, None])
    sections = (np.sum(cve**2, axis=0) - cvv @ cee) / 4
    # Gauss equation, checked separately on each section.
    nvv = sv * v - s - Q @ cvv
    nve = sv[:, None] * E - Q @ cve
    nee = E**2 / s[:, None] - s[:, None] - Q @ cee
    gauss = .25 + (nvv @ nee - (nve**2).sum(0)) / 4
    err = np.max(abs(gauss-sections) / (1 + abs(sections)))
    assert err < 1e-6, (key, err)
    length = scale * nu
    return dict(id=key, scale=scale, length=length, nu=nu,
                turn_cos=cosine, bend=bend, condition=cond, method=method,
                ric=ric, sect=sections.mean(), gauss_err=err,
                score_r=-.5*ric*length**2, score_k=-.5*sections.mean()*length**2)


def table(name, rows):
    rows = sorted(rows, key=lambda a: a["id"])
    with (HERE / name).open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(tag):
    label, i, domain, n = JOBS[tag]
    net = load_model(label)
    rows = []
    t0 = time.perf_counter()
    for keys, states in batches(net, domain, n):
        for key, path in zip(keys, states):
            rows.append(geometry(net.W, path, i, key, domain))
        print(tag, len(rows), round(time.perf_counter()-t0, 2), flush=True)
    table(f"geo_{tag}.csv", rows)


if __name__ == "__main__":
    for tag in sys.argv[1:] or JOBS:
        run(tag)
