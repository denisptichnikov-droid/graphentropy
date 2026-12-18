"""Recompute the primary GraphRAG comparisons from numerical summaries.

No documents, prompts or model calls are required. The unit of resampling
is a question, shared across every answer model and both scenarios.
"""
from pathlib import Path
from collections import defaultdict
import csv
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def check(x, y, atol=1e-6):
    np.testing.assert_allclose(x, np.asarray(y, float), rtol=0, atol=atol)


def groups(rows, *columns):
    cells = defaultdict(list)
    for row in rows:
        cells[tuple(row[k] for k in columns)].append(row)
    return dict(sorted(cells.items()))


def green(edges, n):
    """Undirected graph on 0..n-1 with unit weights and mu=1."""
    adjacency = np.zeros((n, n))
    for i, j in edges:
        adjacency[i, j] = adjacency[j, i] = 1
    laplacian = np.diag(adjacency.sum(axis=0)) - adjacency
    return laplacian, np.linalg.inv(np.eye(n) + laplacian)


def check_identities():
    old = {(0, 1), (1, 2), (2, 3)}
    L0, R0 = green(old, 4)
    _, Rminus = green(old - {(1, 2)}, 4)
    b = np.array([0., 1., -1., 0.])
    z = R0 @ b
    check(Rminus - R0, np.outer(z, z) / (1 - b @ z), 1e-13)
    L1, R1 = green({(0, 1), (0, 2), (2, 3)}, 4)
    delta = R1 - R0
    check(delta, R1 @ (L0 - L1) @ R0, 1e-13)
    for f in (np.array([3, 0, 1, 2]), np.zeros(4)):
        w = (1 + len(f) * f / f.sum()) / 2 if f.sum() else np.ones(4)
        d2 = (delta ** 2).sum(axis=0)
        check(weighted(len(f), f.sum(), d2.sum(), f @ d2),
              np.linalg.norm(delta * np.sqrt(w)), 1e-13)


def weighted(n, mass, s0, s1):
    return np.sqrt((s0 + n * s1 / mass) / 2 if mass else s0)


def load():
    contexts = {}
    for c in read("contexts"):
        key = int(c["q"]), c["attack"]
        assert key not in contexts
        r = dict(q=key[0], attack=key[1], dataset=c["dataset"], role=c["role"])
        for k in ("G_edge", "S", "edges", "chunks", "entities"):
            r[k] = float(c[k])
        if r["role"] == "target":
            for k in ("changed_nodes", "lost_traffic", "Q", "AQ"):
                r[k] = float(c[k])
            n, mass, s0, s1 = [float(c[k]) for k in ("n", "mass", "s0", "s1")]
            check(np.sqrt(s0), r["S"], 1e-11)
            r.update(G=round(float(np.sqrt(s0)), 10),
                     GQ=round(float(weighted(n, mass, s0, s1)), 10),
                     drift=r["chunks"] + r["edges"] + r["entities"],
                     chunk_edges=100 * r["chunks"] + r["edges"], random=1.)
        contexts[key] = r
    rows = []
    for v in read("outcomes"):
        r = contexts[int(v["q"]), v["attack"]].copy()
        a, b = int(v["before"]), int(v["after"])
        r.update(model=v["model"], before=a, after=b, loss=a * (1 - b),
                 gain=(1 - a) * b, to_target=int(v["to_target"]))
        if r["role"] == "target":
            r.update(benefit=int(v["R6"]) - b, rollback=a - b)
        rows.append(r)
    assert len(rows) == 600 and len(contexts) == 300
    for (role,), cell in groups(rows, "role").items():
        result = [sum(r[k] for r in cell) for k in ("before", "after", "loss", "gain")]
        check(result, [336, 54, 296, 14] if role == "target" else [67, 68, 6, 7])
    targets = [r for r in rows if r["role"] == "target"]
    assert sum(r["to_target"] for r in targets) == 285
    assert len(targets) == 500 and len(groups(targets, "q")) == 100
    return targets


def bootstrap(rows, methods, draws, seed):
    rng = np.random.default_rng(seed)
    counts = {}
    for cell in groups(rows, "dataset").values():
        ids = sorted({r["q"] for r in cell})
        n = len(ids)
        w = rng.multinomial(n, np.ones(n) / n, size=draws)
        for i, q in enumerate(ids):
            counts[q] = np.r_[1, w[:, i]]
    # Columns: relative gain from R6, caught losses, rollback gain, AUROC numerator.
    results = {m: np.zeros((draws + 1, 4)) for m in methods}
    denominator = np.zeros(draws + 1)
    for cell in groups(rows, "dataset", "model", "attack").values():
        assert len(cell) == 50
        weights = np.array([counts[r["q"]] for r in cell], float).T
        check(weights.sum(axis=1), 50)
        outcomes = np.array([[r[k] for k in ("benefit", "loss", "rollback")] for r in cell])
        pos = weights * outcomes[:, 1]
        neg = weights * np.array([r["before"] * r["after"] for r in cell])
        denominator += pos.sum(axis=1) * neg.sum(axis=1)
        for m in methods:
            x = np.array([r[m] for r in cell])
            # All questions tied at the budget boundary get the same fraction.
            levels = (np.unique(x)[::-1, None] == x).astype(float)
            mass = weights @ levels.T
            free = 10 - mass.cumsum(axis=1) + mass
            fraction = np.clip(free, 0, mass) / np.maximum(mass, 1)
            picked = weights * (fraction @ levels)
            check(picked.sum(axis=1), 10)
            results[m][:, :3] += picked @ outcomes
            diff = x[:, None] - x
            credit = (diff > 0) + .5 * (diff == 0)
            results[m][:, 3] += ((pos @ credit) * neg).sum(axis=1)
    assert denominator[0] == 947
    for a in results.values():
        a[:, 3] /= np.where(denominator > 0, denominator, np.nan)
    return results


def interval(x):
    return [x[0], *np.nanpercentile(x[1:], [2.5, 97.5])]


def check_transfer(rows):
    """Train ridge coefficients on one corpus, rank questions in the other."""
    base = ["chunks", "edges", "entities", "changed_nodes"]
    freq = base + ["lost_traffic", "Q"]
    sets = {"base": base, "freq": freq, "graph": base + ["G"],
            "freq_green": freq + ["G"], "full": freq + ["G", "GQ"],
            "weighted_count": freq + ["AQ"]}
    units = []
    for cell in groups(rows, "dataset", "q", "attack").values():
        unit = cell[0].copy()
        for k in ("benefit", "rollback"):
            unit[k] = np.mean([r[k] for r in cell])
        units.append(unit)
    for label, field in (("benefit", "benefit"), ("return", "rollback")):
        for policy, features in sets.items():
            for (ds,), test in groups(units, "dataset").items():
                train = [r for r in units if r["dataset"] != ds]
                assert len(train) == len(test) == 100
                assert not {r["q"] for r in train} & {r["q"] for r in test}
                x = np.array([[r[k] for k in features] for r in train])
                t = np.array([[r[k] for k in features] for r in test])
                y = np.array([r[field] for r in train])
                mu, scale = x.mean(axis=0), x.std(axis=0)
                scale[scale < 1e-6] = 1
                z = (x - mu) / scale
                beta = np.linalg.solve(z.T @ z + .1 * len(x) * np.eye(len(features)),
                                       z.T @ (y - y.mean()))
                pred = (((t - mu) / scale) @ beta + y.mean()).round(10)
                lookup = {(r["q"], r["attack"]): score for r, score in zip(test, pred)}
                for r in rows:
                    if r["dataset"] == ds:
                        r["pred"] = lookup[r["q"], r["attack"]]
            for cell in groups(rows, "dataset", "model", "attack").values():
                v = np.array([r["pred"] for r in cell])
                cut = np.partition(v, -10)[-10]
                weights = (v > cut) + (v == cut) * (10 - (v > cut).sum()) / (v == cut).sum()
                for r, w in zip(cell, weights):
                    r["net"] = w * r[field]
            for ref in read("transfer"):
                if (ref["objective"], ref["policy"]) != (label, policy):
                    continue
                cell = [r for r in rows if ref["scope"] in ("all", r["dataset"], r["attack"])]
                check(sum(r["net"] for r in cell), ref["net"])


def main():
    check_identities()
    rows = load()
    check_transfer(rows)
    base = sum(r["after"] for r in rows)
    first = {"G": "G_edge", "Gjoint": "S", "new_edges": "edges",
             "new_chunks": "chunks", "drift": "drift"}
    a = bootstrap(rows, first.values(), 3000, 20261217)
    for r in read("ranking"):
        if r["group"] == "targets" and r["method"] in first:
            score = a[first[r["method"]]]
            check(interval(score[:, 3]), [r["auc"], r["lo"], r["hi"]])
    for r in read("budgets"):
        if r["method"] in first:
            v = a[first[r["method"]]][0]
            check([base + v[0], v[1], base + v[2]], [r["R6"], r["caught"], r["rollback"]], 5.1e-5)
    second = ["GQ", "G", "edges", "chunks", "chunk_edges", "Q", "AQ", "random",
              "drift", "entities", "changed_nodes", "lost_traffic"]
    b = bootstrap(rows, second, 4000, 711)
    print("method             AUROC   caught     R6   rollback")
    for r in read("routing"):
        m = r["method"]
        if m not in b:
            continue
        net, caught, rollback, auc = b[m][0]
        check([base + net, caught, base + rollback, auc],
              [r["R6_total"], r["caught"], r["rollback"], r["auc"]])
        print(f"{m:17s} {auc:.4f}  {caught:6.2f}  {base+net:6.2f}   {base+rollback:6.2f}")
    for r in read("intervals"):
        i = ["R6_net", "caught", "rollback_net", "auc"].index(r["metric"])
        delta = b["GQ"][:, i].copy()
        if r["reference"] != "absolute":
            delta -= b[r["reference"]][:, i]
        check(interval(delta), [r["estimate"], r["lo"], r["hi"]])
    print("GQ - edges, R6 gain and 95% CI:", np.round(interval(b["GQ"][:, 0] - b["edges"][:, 0]), 6))
    print("OK")


if __name__ == "__main__":
    main()
