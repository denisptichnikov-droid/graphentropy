"""Train-only graph, validation-only ridge choice, independent unlabeled calibration."""
from time import perf_counter as clock
import numpy as np
import torch
from torch.nn import functional as F
from samples import N, M, START, basis
from engine import GATES, LAYERS, STATIC

K = 8
BUDGET = .30
GRID = (.15, BUDGET, .45)


def graph(z, y, lam=.5):
    """Undirected union kNN, row stochastic random walk, screened Green response."""
    unit = basis.normrow(z.astype(np.float64))
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    ix = np.argpartition(-sim, K-1, axis=1)[:, :K]
    a = np.zeros_like(sim)
    a[np.arange(len(ix))[:, None], ix] = 1.
    a = np.maximum(a, a.T)
    p = a / a.sum(axis=1, keepdims=True)
    labels = np.eye(int(y.max())+1)[y]
    green = np.linalg.solve((1+lam)*np.eye(len(z))-lam*p, labels)
    assert np.min(green) > -1e-8
    np.testing.assert_allclose(green.sum(1), 1., atol=1e-8)
    return unit.astype("f"), labels.astype("f"), green.astype("f")


def fit(features, y):
    assert len(y) == len(features) == N+M
    fitted, info = {}, {}
    for j, depth in enumerate(LAYERS):
        x = features[:, j]
        start = clock()
        desc, (mu, sd, bias, w) = basis.train_head(x, y[N:], y)
        model = dict(mu=mu, sd=sd, bias=bias, w=w)
        desc["fit_ms"] = 1000*(clock()-start)
        if depth != 12:
            start = clock()
            u, raw, green = graph((x[:N]-mu)/sd, y[:N])
            model.update(u=u, KNN=raw, Green=green,
                         Permuted=green[np.random.default_rng(413+depth).permutation(N)])
            desc["graph_ms"] = 1000*(clock()-start)
        fitted[depth], info[depth] = model, desc
    return fitted, info


class Head:
    def __init__(self, par, device):
        self.p = {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=device)
                  for k, v in par.items()}

    def standardize(self, x):
        return (x - self.p["mu"]) / self.p["sd"]

    def logits(self, z):
        return z @ self.p["w"] + self.p["bias"]

    def predict(self, x):
        return self.logits(self.standardize(x)).argmax(1)

    def score(self, x, mode):
        z = self.standardize(x)
        logits = self.logits(z)
        best = logits.topk(2, dim=1).values
        pred = logits.argmax(1)
        gap = best[:, 0]-best[:, 1]
        if mode == "Margin":
            return pred, gap
        near = (F.normalize(z, dim=1) @ self.p["u"].T).topk(K, dim=1).indices
        prob = self.p[mode][near].mean(dim=1)
        support = prob.gather(1, pred[:, None]).squeeze(1)
        return pred, gap*(.25+.75*support)


def mount(fitted, device):
    return {d: Head(model, device) for d, model in fitted.items()}


def calibrate(heads, calibration, budget=BUDGET):
    """Target budget at 6 and the same absolute share at 9, among survivors."""
    assert len(calibration) == START-N-M and 0 < budget < .5
    cuts = {}
    for mode in GATES:
        active = np.ones(len(calibration), dtype=bool)
        target = round(budget * len(calibration))
        cuts[mode] = {}
        for j, depth in enumerate(LAYERS[:2]):
            x = torch.from_numpy(calibration[:, j])
            score = heads[depth].score(x, mode)[1].numpy()
            v = np.sort(score[active])
            assert len(v) > target and np.isfinite(v).all()
            lo, hi = float(v[-target-1]), float(v[-target])
            threshold = .5*(lo+hi)
            # If a tied boundary would exit too many examples, retain the tie.
            if lo == hi:
                threshold = float(np.nextafter(np.float32(hi), np.float32(np.inf)))
            cuts[mode][depth] = threshold
            active &= score < threshold
    return cuts


def replay(heads, features, cuts):
    """Counterfactual depth sweep only. This function never provides speed measurements."""
    views = [torch.from_numpy(features[:, j]) for j in range(3)]
    result = {}
    for name, d in STATIC.items():
        p = heads[d].predict(views[LAYERS.index(d)]).numpy()
        result[name] = np.stack((p, np.full_like(p, d)))
    for mode in GATES:
        out = result["Full"].copy()
        for j in (1, 0):
            d = LAYERS[j]
            y, s = heads[d].score(views[j], mode)
            take = s.numpy() >= cuts[mode][d]
            out[0, take], out[1, take] = y.numpy()[take], d
        result[mode] = out
    return result
