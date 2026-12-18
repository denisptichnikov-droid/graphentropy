"""Local order dependence of adjacent residual fields at a fixed prefix.

Each block T_i uses its own original prefix keys and values. At x = states[:, i]
both F_i = T_i - I and F_j = T_j - I are evaluated at x, including when j = i+1.
The swap affects only the last token. This tests a local commutativity condition,
not the existence of conserved quantities for the network.
"""
import numpy as np


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _ratio(x, scale):
    return np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)


def measure(net, states, start=4, validate=False):
    """Return one scalar per trace row, averaged across adjacent pairs from start.

    With A = DF_j(x) F_i(x), B = DF_i(x) F_j(x), and s = ||A|| + ||B||,
    bracket_norm, bracket and strength use ||A-B||, ||A-B||/s and ||A-B||/||x||.
    bracket_rms is the RMS of the pairwise normalized brackets. The null_*
    fields replace ||A-B|| by its permutation RMS, conserving both vectors'
    component means. This is an alignment control, not a random network.
    swap measures ||T_j(T_i(x))-T_i(T_j(x))|| / (||F_i(x)|| + ||F_j(x)||).
    Zero-over-zero ratios are defined as zero.

    If validate is true, err_1e{k} is the maximum across pairs of the error
    in the scaled swap at t=10**(-k), measured in units of s.
    """
    if not 0 <= start < net.l - 1:
        raise ValueError("At least two remaining blocks are required")
    if states.ndim != 3 or states.shape[1:] != (net.l+1, net.d):
        raise ValueError("Expected output of net.trace for the current batch")
    pairs = []
    for i in range(start, net.l-1):
        j = i+1
        x = states[:, i]
        nx = _norm(x)
        if np.any(nx == 0):
            raise ValueError("Strength is undefined at a zero residual state")
        # Reuse the two true last-token transitions from the cached trajectory.
        fi = states[:, i+1] - x
        tj = net.step(x[:, None], j)[:, 0]
        fj = tj - x
        a = net.jvp(x, fi[:, None], j)[:, 0] - fi
        b = net.jvp(x, fj[:, None], i)[:, 0] - fj
        bracket = a - b
        size = _norm(bracket)
        na, nb = _norm(a), _norm(b)
        scale = na + nb
        # For independent uniform permutations P,Q, E[(Pa).(Qb)] = d*mean(a)*mean(b).
        cross = net.d * np.mean(a, axis=1) * np.mean(b, axis=1)
        null = np.sqrt(np.maximum(na**2 + nb**2 - 2*cross, 0.))
        reverse = net.step(tj[:, None], i)[:, 0]
        swap = _norm(states[:, i+2]-reverse)
        row = dict(bracket=_ratio(size, scale), strength=size/nx,
                   swap=_ratio(swap, _norm(fi)+_norm(fj)), bracket_norm=size,
                   null_norm=null, null_bracket=_ratio(null, scale), null_strength=null/nx)
        if validate:
            # For T_k^t = I + t F_k, compute (T_j^t T_i^t - T_i^t T_j^t)/t²
            # via differences of increments, avoiding subtraction of two O(1) states.
            ks = (2, 3, 4)
            t = (10.**(-np.asarray(ks, dtype=float)))[None, :, None]
            xi = x[:, None] + t*fi[:, None]
            xj = x[:, None] + t*fj[:, None]
            dfj = net.step(xi, j) - xi - fj[:, None]
            dfi = net.step(xj, i) - xj - fi[:, None]
            defect = _norm((dfj-dfi)/t - bracket[:, None])
            # A zero derivative scale need not imply zero finite-step defect.
            err = defect / np.where(scale > 0, scale, nx)[:, None]
            row.update({f"err_1e{k}": err[:, idx] for idx,k in enumerate(ks)})
        pairs.append(row)
    all_pairs = {key: np.stack([r[key] for r in pairs]) for key in pairs[0]}
    results = {key: (a.max(0) if key.startswith("err_") else a.mean(0))
               for key,a in all_pairs.items()}
    results["bracket_rms"] = np.sqrt(np.mean(all_pairs["bracket"]**2, axis=0))
    if not all(np.isfinite(v).all() for v in results.values()):
        raise ArithmeticError("Nonfinite bracket statistic")
    return results
