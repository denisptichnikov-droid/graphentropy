"""Inductive kNN statistics. Only NumPy, no transport solver or downloads."""
from functools import lru_cache
from time import perf_counter as clock
import numpy as np

K = 8


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)


@lru_cache(maxsize=8)
def steps(k):
    # A state is the set of occupied columns after matching rows 0,...,r-1.
    levels = []
    prev = {0: 0}
    for size in range(1, k+1):
        masks = [v for v in range(1 << k) if v.bit_count() == size]
        cols = np.array([[j for j in range(k) if v & (1 << j)] for v in masks])
        src = np.array([[prev[v ^ (1 << int(j))] for j in js] for v, js in zip(masks, cols)])
        levels.append((src, cols))
        prev = {v: i for i,v in enumerate(masks)}
    return levels


def wasserstein(costs):
    """Exact W1 for two uniform k-atom measures via batched minimum assignments."""
    b, k, n = costs.shape
    assert k == n and 1 <= k <= K
    dp = np.zeros((b,1))
    for r, (src, cols) in enumerate(steps(k)):
        dp = np.min(dp[:, src] + costs[:, r, :][:, cols], axis=2)
    return dp[:, 0] / k


def entropy(prob, denom):
    return -np.sum(prob * np.log(np.maximum(prob, 1.e-30)), axis=-1) / np.log(denom)


def spectral(gram):
    """Entropy of trace-normalized covariance of the k neighbors, rank <= k-1."""
    c = gram - gram.mean(axis=1, keepdims=True)
    c = c - c.mean(axis=2, keepdims=True)
    eig = np.maximum(0., np.linalg.eigvalsh(c))
    total = eig.sum(axis=1, keepdims=True)
    prob = np.divide(eig, total, out=np.zeros_like(eig), where=total > 1e-12)
    return np.clip(entropy(prob, gram.shape[-1]-1), 0., 1.)


def neighbors(sim):
    # Stable tie break by bank row. Query rows never see one another.
    return np.argsort(-sim, axis=1, kind="stable")[:, :K]


def prepare(z, gain):
    """gain contains only out-of-fold 12-vs-current accuracy differences."""
    start = clock()
    u = unit(z)
    sim = np.clip(u @ u.T, -1., 1.)
    dist = np.sqrt(np.maximum(0., 2.-2.*sim))
    np.fill_diagonal(dist, 0.)
    np.fill_diagonal(sim, -np.inf)
    ix = neighbors(sim)
    np.fill_diagonal(sim, 1.)
    assert not np.any(ix == np.arange(len(ix))[:, None])
    w = np.zeros_like(sim)
    w[np.arange(len(ix))[:, None], ix] = 1.
    w = np.maximum(w, w.T)
    p = w / w.sum(1, keepdims=True)
    build_ms = 1000*(clock()-start)
    start = clock()
    system = 1.5*np.eye(len(p))-.5*p
    green = np.linalg.solve(system, gain)
    np.testing.assert_allclose(system @ green, gain, atol=1e-9)
    return (u, sim, dist, ix, gain, green), dict(
        graph_ms=build_ms, solve_ms=1000*(clock()-start))


def ricci(dist, ix, near, lengths):
    # Directed uniform kNN walks. The ground cost is the chord metric, not 1-cos.
    a = np.repeat(near, K, axis=0)
    b = ix[near.reshape(-1)]
    costs = dist[a[:, :, None], b[:, None, :]]
    w = np.concatenate([wasserstein(costs[i:i+512]) for i in range(0,len(costs),512)])
    w = w.reshape(near.shape)
    valid = lengths > 1.e-7
    kappa = np.where(valid, 1.-w/np.maximum(lengths, 1.e-7), 0.)
    return kappa.sum(1)/np.maximum(1, valid.sum(1)), int((~valid).sum())


def query(bank, z, y, pred):
    u, sim, dist, ix, gain, green = bank
    a = clock()
    cross = np.clip(unit(z) @ u.T, -1., 1.)
    near = neighbors(cross)
    lengths = np.sqrt(np.maximum(0., 2.-2.*np.take_along_axis(cross, near, axis=1)))
    out = dict(radius=lengths.mean(1), support=(y[near] == pred[:,None]).mean(1),
               knn=gain[near].mean(1), green=green[near].mean(1))
    b = clock()
    out["spectral"] = spectral(sim[near[:, :, None], near[:, None, :]])
    c = clock()
    out["ricci"], zeros = ricci(dist, ix, near, lengths)
    end = clock()
    assert all(np.isfinite(v).all() for v in out.values())
    return out, dict(n=len(z), neighbors_ms=1000*(b-a), spectral_ms=1000*(c-b),
                     ricci_ms=1000*(end-c), skipped_zero_edges=zeros)
