"""Residual block interventions for the local Stories checkpoints (NumPy).

Run from the project root with Python 3.11+ and NumPy:

    python -B work/propagate/blocks.py 15M 42M 110M

The self-test reads work/lm/contexts15.npy and work/lm15/stories{label}.bin.
The loader in work/tail/model.py checks the SHA-256 of each checkpoint.
With work/propagate on sys.path, a one-block intervention looks like this:

    from blocks import Blocks, IDS, rms
    import numpy as np
    m = Blocks("42M")
    states = m.trace(np.load(IDS)[:4])
    x = states[:, 2]                            # residual after two blocks
    dx = np.random.default_rng(42).normal(size=(4, 3, m.d))
    tangent = m.jvp(x, dx, 2)                  # derivative of the third block
    y = m.step(x[:, None] + 1e-4 * dx, 2)     # three independent alternatives
    for i in range(3, m.l):
        y = m.step(y, i)
    logits = rms(y) @ m.W.T                    # final RMS gain is already in W

Each trace replaces the prefix cache. Keep the same batch and row order in
subsequent calls. Only the last token changes, so causal attention makes all
prefix keys and values independent of the intervention at every later block.
"""
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_var] = "2"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tail"))
from model import IDS, Net, prob, rms


def _linear(x, w):
    """Apply one weight matrix across all contexts and directions."""
    return (x.reshape(-1, w.shape[1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])


def _drms(x, dx):
    s2 = np.mean(x * x, axis=-1, keepdims=True) + 1e-5
    return (dx - x * np.mean(x * dx, axis=-1, keepdims=True) / s2) / np.sqrt(s2)


class Blocks(Net):
    """Block index i maps unnormalised states[:, i] to states[:, i + 1]."""

    def _qkv(self, y, i, rot):
        def split(w, heads, rotate):
            z = _linear(y, w).reshape(*y.shape[:2], heads, self.k)
            if rotate:
                z = (z.view(np.complex128) * rot).view(np.float64)
            if heads != self.a:
                z = np.repeat(z, self.a // heads, axis=2)
            return z.transpose(0, 2, 1, 3)

        return (split(self.Q[i], self.a, True), split(self.K[i], self.b, True),
                split(self.VV[i], self.b, False))

    def _project(self, z, i):
        return _linear(z.transpose(0, 2, 1, 3).reshape(z.shape[0], -1, self.d),
                       self.O[i])

    def _ffn(self, x, i, dx=None):
        y = rms(x) * self.fn[i]
        t = _linear(y, self.gate[i])
        u = _linear(y, self.up[i])
        s = 1.0 / (1.0 + np.exp(-t))
        if dx is None:
            return x + _linear(t * s * u, self.down[i])
        dy = _drms(x, dx) * self.fn[i]
        dt = _linear(dy, self.gate[i])
        du = _linear(dy, self.up[i])
        return dx + _linear(s * (1 + t * (1 - s)) * dt * u + t * s * du,
                            self.down[i])

    def trace(self, ids):
        """Cache prefix K/V and return residuals (batch, layers + 1, d)."""
        ids = np.asarray(ids)
        if (ids.ndim != 2 or not ids.size or ids.shape[1] > self.config["max_context"]
                or not np.issubdtype(ids.dtype, np.integer)
                or np.min(ids) < 0 or np.max(ids) >= self.V):
            raise ValueError("Expected a non-empty (batch, length) array of valid token IDs")
        n = ids.shape[1]
        phase = np.outer(np.arange(n), 10000. ** (-np.arange(0, self.k, 2) / self.k))
        rot = np.exp(1j * phase)[None, :, None, :]
        mask = np.tri(n, dtype=bool)
        x = self.emb[ids]
        self.rot = rot[:, -1:]
        self.cache = []
        self.states = np.empty((len(x), self.l + 1, self.d))
        self.states[:, 0] = x[:, -1]
        for i in range(self.l):
            q, k, v = self._qkv(rms(x) * self.ln[i], i, rot)
            self.cache.append((k[:, :, :-1].copy(), v[:, :, :-1].copy()))
            scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(self.k)
            att = prob(np.where(mask, scores, -np.inf))
            x = self._ffn(x + self._project(att @ v, i), i)
            self.states[:, i + 1] = x[:, -1]
        return self.states

    def _block(self, x, i, dx=None):
        if not hasattr(self, "states"):
            raise RuntimeError("Call trace(ids) before step or jvp")
        if not 0 <= i < self.l:
            raise IndexError("Block index outside [0, layers)")
        for a in ((x,) if dx is None else (x, dx)):
            if a.ndim != 3 or len(a) != len(self.states) or not a.shape[1] or a.shape[2] != self.d:
                raise ValueError("Expected (trace batch, directions, d)")
        kp, vp = self.cache[i]
        kt = kp.swapaxes(-1, -2)
        q, k, v = self._qkv(rms(x) * self.ln[i], i, self.rot)
        # Each direction has its own final key/value and no access to the others.
        last = np.sum(q * k, axis=-1, keepdims=True)
        att = prob(np.concatenate((q @ kt, last), axis=-1) / np.sqrt(self.k))
        z = att[..., :-1] @ vp + att[..., -1:] * v
        h = x + self._project(z, i)
        if dx is None:
            return self._ffn(h, i)
        dq, dk, dv = self._qkv(_drms(x, dx) * self.ln[i], i, self.rot)
        dlast = np.sum(dq * k + q * dk, axis=-1, keepdims=True)
        ds = np.concatenate((dq @ kt, dlast), axis=-1) / np.sqrt(self.k)
        da = att * (ds - np.sum(att * ds, axis=-1, keepdims=True))
        dz = da[..., :-1] @ vp + da[..., -1:] * v + att[..., -1:] * dv
        dh = dx + self._project(dz, i)
        return self._ffn(h, i, dh)

    def step(self, x, layer):
        """Advance each (batch, directions, d) alternative by one real block."""
        return self._block(np.asarray(x, dtype=np.float64), layer)

    def jvp(self, x, dx, layer):
        """Evaluate D block(x) dx at x (batch, d) for dx (batch, directions, d)."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("Expected x with shape (trace batch, d)")
        return self._block(x[:, None], layer, np.asarray(dx, dtype=np.float64))


def check(label):
    """Check all blocks on two contexts and three directions per context."""
    m = Blocks(label)
    ids = np.load(IDS, allow_pickle=False)[:2]
    states = m.trace(ids)
    ref = m.forward(ids)
    err_trace = np.max(np.abs(rms(states[:, -1]) - ref))
    rng = np.random.default_rng(813)
    err_step = err_jvp = 0.0
    # A full substitution checks the cached path away from the original states.
    new_ids = ids.copy()
    new_ids[:, -1] = ids[:, -2]
    y = m.emb[new_ids[:, -1]][:, None]
    for i in range(m.l):
        y = m.step(y, i)
        x = states[:, i]
        out = m.step(x[:, None], i)[:, 0]
        err_step = max(err_step, np.max(np.abs(out - states[:, i + 1])))
        dx = rng.standard_normal((len(x), 3, m.d))
        eps = 1e-5 * np.sqrt(np.mean(x ** 2, axis=1))[:, None, None]
        fd = (m.step(x[:, None] + eps * dx, i)
              - m.step(x[:, None] - eps * dx, i)) / (2 * eps)
        jac = m.jvp(x, dx, i)
        rel = np.linalg.norm(fd - jac, axis=-1) / np.linalg.norm(jac, axis=-1)
        if not np.all(np.isfinite(rel)):
            raise AssertionError(f"Nonfinite derivative error at layer {i}")
        err_jvp = max(err_jvp, rel.max())
    err_swap = np.max(np.abs(rms(y[:, 0]) - m.forward(new_ids)))
    print(f"{label} max abs trace={err_trace:.3g} step={err_step:.3g} "
          f"swap={err_swap:.3g} max rel L2 JVP={err_jvp:.3g}", flush=True)
    if not (err_trace < 1e-9 and err_step < 1e-9 and err_swap < 1e-9 and err_jvp < 1e-6):
        raise AssertionError(f"{label}: residual block check failed")


if __name__ == "__main__":
    for label in sys.argv[1:] or ("15M", "42M", "110M"):
        check(label)
