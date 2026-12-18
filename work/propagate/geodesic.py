"""Numerical Jacobi control on a five-dimensional slice of the Stories42M head.

Run `python -B work/propagate/geodesic.py` for JSON on stdout or add
`--output work/propagate/geodesic.json` for a file. All 32,000
categories are retained. The Ricci tensor is intrinsic to the chosen slice.
Only the origin and first tangent come from an actual transformer trajectory.
The curves themselves are Levi-Civita geodesics integrated in the slice.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.integrate import solve_ivp

from blocks import Blocks, IDS, prob, rms
import model


def decoder_slice(context=48, seed=42, d=5):
    """Whiten at the origin with a triangular change preserving the first axis."""
    previous = model.MODELS
    fresh = Path(__file__).resolve().parent / "download"
    try:
        if (fresh / "stories42M.bin").exists():
            model.MODELS = fresh
        with contextlib.redirect_stdout(sys.stderr):
            m = Blocks("42M")
    finally:
        model.MODELS = previous
    tokens = np.load(IDS, allow_pickle=False)[context:context+1]
    h = rms(m.trace(tokens)[0])
    start = m.l // 2
    drift = h[start+1] - h[start]
    basis = np.random.default_rng(seed).standard_normal((m.d, d))
    basis[:, 0] = drift
    basis, _ = np.linalg.qr(basis)
    if basis[:, 0] @ drift < 0:
        basis[:, 0] *= -1
    offset = m.W @ h[start]
    p = prob(offset)
    A = m.W @ basis
    A -= p @ A  # only removes a common logit shift
    g = A.T @ (p[:, None] * A)
    A = np.linalg.solve(np.linalg.cholesky(g), A.T).T.copy()
    meta = dict(model="42M", sha256=m.sha, context=context, tokens=tokens.shape[1],
                layer=start, seed=seed, dimension=d, categories=m.V,
                condition_before=float(np.linalg.cond(g)))
    return offset, A, meta


def experiment(offset, A, eta=1e-5, lengths=(.01, .02, .04, .08)):
    """Compare curvature to a central difference of neighboring trajectories.

    The affine softmax connection is Gamma(a,b)=g^{-1} C(a,b,.)/2 where
    C is the centered third moment of the logit features. The initial slope
    of the velocity across the family is -Gamma(v,e), making D_s J(0)=0.
    """
    d = A.shape[1]
    origin = np.zeros(d)
    v, *directions = np.eye(d)
    times = np.asarray(lengths, dtype=float)

    def metric(point):
        p = prob(offset + A @ point)
        X = A - p @ A
        PX = p[:, None] * X
        return X.T @ PX, X, PX

    g, X, PX = metric(origin)
    assert np.max(np.abs(g - np.eye(d))) < 1e-11
    cv = PX.T @ ((X @ v)[:, None] * X)
    # K(v,e) = (|C(v,e,.)|^2 - <C(v,v,.), C(e,e,.)>)/4 at g = I.
    curvatures = [(np.linalg.norm(cv @ e)**2 -
                   (cv @ v) @ (PX.T @ ((X @ e)**2))) / 4 for e in directions]
    k = float(np.mean(curvatures))

    def dynamics(s, y):
        pos, vel = y[:d], y[d:]
        G, features, weighted = metric(pos)
        cubic = weighted.T @ ((features @ vel)**2)
        return np.concatenate((vel, -.5 * np.linalg.solve(G, cubic)))

    def flow(pos, vel, sign):
        result = solve_ivp(dynamics, (0., sign * times[-1]),
                           np.concatenate((pos, vel)), t_eval=sign * times,
                           method="DOP853", rtol=2e-12, atol=2e-14)
        if not result.success:
            raise RuntimeError(result.message)
        return result.y.T

    drift = perpendicular = 0.
    observations = []
    for sign in (-1, 1):
        centre = flow(origin, v, sign)
        fields = []
        for e in directions:
            dv = -.5 * np.linalg.solve(g, cv @ e)
            plus = flow(eta * e, v + eta * dv, sign)
            minus = flow(-eta * e, v - eta * dv, sign)
            fields.append((plus[:, :d] - minus[:, :d]) / (2 * eta))
        logs = []
        for y, J in zip(centre, np.stack(fields, axis=1)):
            G = metric(y[:d])[0]
            velocity = y[d:]
            drift = max(drift, abs(velocity @ G @ velocity - 1))
            perpendicular = max(perpendicular, np.max(abs(J @ G @ velocity)))
            orientation, logdet = np.linalg.slogdet(J @ G @ J.T)
            if orientation <= 0:
                raise ValueError("Degenerate transverse Gram matrix")
            logs.append(logdet / (2 * (d - 1)))
        observations.append(logs)

    # Averaging +/-s cancels the odd orders in log volume.
    measured = np.mean(observations, axis=0)
    predicted = -k * times**2 / 2
    errors = abs(measured / predicted - 1)
    rows = [dict(s=float(s), predicted=float(predicted[i]),
                 minus=float(observations[0][i]), plus=float(observations[1][i]),
                 observed=float(measured[i]), relative_error=float(errors[i]))
            for i, s in enumerate(times)]
    return dict(eta=eta, sectional=[float(x) for x in curvatures],
                ricci_per_direction=k, max_speed_squared_error=float(drift),
                max_longitudinal_component=float(perpendicular), rows=rows)


def simplex_check():
    """A full three-outcome family is a sphere of radius two in 2 sqrt(p)."""
    A = np.array([[1., 1.], [-1., 1.], [0., -2.]]) * np.sqrt([1.5, .5])
    ref = experiment(np.zeros(3), A)
    assert abs(ref["ricci_per_direction"] - .25) < 1e-12
    error = max(abs(row["observed"] - np.log(np.cos(.5 * row["s"])))
                for row in ref["rows"])
    assert error < 1e-8
    return float(error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    z, A, info = decoder_slice()
    info["simplex_max_abs_log_volume_error"] = simplex_check()
    answer = experiment(z, A)
    assert answer["max_speed_squared_error"] < 1e-8
    assert answer["max_longitudinal_component"] < 1e-7
    errors = [row["relative_error"] for row in answer["rows"]]
    assert errors[0] < 1e-3 and errors[0] < errors[-1] / 10
    payload = json.dumps({**info, **answer}, indent=2, allow_nan=False)
    if args.output is None:
        print(payload)
    else:
        args.output.write_text(payload + "\n", encoding="utf-8")
