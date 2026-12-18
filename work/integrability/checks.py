"""Synthetic identities only. Run python -B work/integrability/checks.py.

The potential is a log ratio of moments, up to a constant. These checks do
not assume that a learned transform has independent Gaussian columns.
"""
from itertools import combinations
from math import fsum, prod

import numpy as np

from features import log_potential
from propagation import spectrum


def eigen_reference(p, diagonal, m):
    """Direct symmetric sums of the spectrum on a small alphabet."""
    # C = sum_{i<j} p_i p_j (e_i-e_j)(e_i-e_j)^T. This is equivalent
    # to diag(p)-pp^T but avoids subtracting nearly equal numbers at the peak.
    i, j = np.triu_indices(len(p), k=1)
    eye = np.eye(len(p))
    edges = (eye[i]-eye[j])*np.sqrt(p[i]*p[j])[:, None]
    if diagonal is not None:
        edges *= np.sqrt(diagonal)
    values = np.linalg.eigvalsh(edges.T @ edges)
    # The test distributions have full support and the diagonals are positive.
    if abs(values[0]) > 1e-12*values[-1] or values[1] <= 0:
        raise ArithmeticError("Unexpected rank for categorical covariance")
    positive = values[1:]
    high = fsum(prod(t) for t in combinations(positive, m+1))
    return (np.log(high)-np.log(fsum(positive)))/(2*m)


def check_potential():
    rng = np.random.default_rng(20261218)
    n = 13
    p = rng.dirichlet(np.full(n, 2.), size=5)
    p[0] = 1/n
    p[-1, 0] = 1-1e-10
    p[-1, 1:] = 1e-10*rng.dirichlet(np.full(n-1, 2.))
    d = np.exp(rng.normal(scale=.5, size=n))
    for mode, diagonal in (("unit", None), ("weighted", d)):
        errors = []
        for m in (1, 3, 8, 11):
            phi = log_potential(p, diagonal, m)
            ref = np.array([eigen_reference(row, diagonal, m) for row in p])
            np.testing.assert_allclose(phi, ref, rtol=0, atol=2e-11)
            errors.append(abs(phi-ref))
        print(f"{mode}: max spectral error {np.max(errors):.3g}, "
              f"near-unit peak {np.max(np.asarray(errors)[:, -1]):.3g}")
        # Two different routes through distributions with the same endpoints.
        slopes = []
        for idx in ([0, 1, 2, 4], [0, 3, 4]):
            path = p[idx]
            changes = log_potential(path[1:], diagonal)-log_potential(path[:-1], diagonal)
            slopes.append(fsum(changes))
        endpoint = eigen_reference(p[-1], diagonal, 8)-eigen_reference(p[0], diagonal, 8)
        np.testing.assert_allclose(slopes, endpoint, rtol=0, atol=2e-11)
        np.testing.assert_allclose(slopes[0], slopes[1], rtol=0, atol=2e-13)
    np.testing.assert_allclose(log_potential(p, np.ones(n)), log_potential(p),
                               rtol=0, atol=2e-13)
    np.testing.assert_allclose(log_potential(p, 4*d), log_potential(p,d)+np.log(2),
                               rtol=0, atol=2e-13)
    # Nine supported classes give rank eight, too small for the 9th moment.
    for diagonal in (None, d):
        try:
            log_potential(np.array([[1/9]*9+[0.]*4]), diagonal)
        except ArithmeticError:
            continue
        raise AssertionError("Rank-deficient moment was not rejected")
    print("PASS: telescoping, scale and support")


def check_gram():
    rng = np.random.default_rng(142)
    m = 8
    p = rng.dirichlet(np.ones(32), size=6)[:, None, :]
    z = rng.normal(size=(len(p), m+1, 32))
    a = np.sqrt(p)*(z-(p*z).sum(-1, keepdims=True))
    # The transverse Gram matrix is the Schur complement of the first entry.
    g = a @ a.swapaxes(-1,-2)
    sign, logdet = np.linalg.slogdet(g)
    np.testing.assert_array_equal(sign, np.ones(len(g)))
    ref = (logdet-np.log(g[:, 0, 0]))/(2*m)
    actual = spectrum(a)[0]
    np.testing.assert_allclose(actual, ref, rtol=0, atol=2e-12)
    # Adding a longitudinal component must not affect transverse volume.
    a[:, 1:] += rng.normal(size=(len(a), m, 1))*a[:, :1]
    a[:, 0] *= -3
    np.testing.assert_allclose(spectrum(a)[0], ref, rtol=0, atol=2e-12)
    print(f"PASS: transverse Gram identity, max log error {max(abs(actual-ref)):.3g}")


if __name__ == "__main__":
    check_potential()
    check_gram()
