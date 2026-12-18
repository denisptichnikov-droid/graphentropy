"""Class-aware metrics and paired conditional bootstrap. Does not tune any policy."""
import numpy as np


def metrics(y, out, classes):
    pred, depth = out
    assert y.shape == pred.shape and np.isin(depth, [6, 9, 12]).all()
    assert pred.min() >= 0 and pred.max() < classes
    m = np.bincount(classes*y+pred, minlength=classes**2).reshape(classes, classes)
    support = m.sum(1)
    f = 2*np.diag(m)/np.maximum(1, support+m.sum(0))
    return dict(n=len(y), acc=float(np.mean(y == pred)), macro_f1=float(f.mean()),
                matrix=m.tolist(), recall=[float(m[i,i]/n) if n else None
                                            for i,n in enumerate(support)],
                depths=[int(np.sum(depth == i)) for i in (6, 9, 12)],
                mean_depth=float(depth.mean()), block_saving=float(1-depth.mean()/12))


def interval(y, out, ref, seed, draws=5000):
    # Resampling the paired wins/ties/losses is exact for paired accuracy differences.
    diff = (y == out[0]).astype(int) - (y == ref[0]).astype(int)
    hist = np.bincount(diff+1, minlength=3)
    count = np.random.default_rng(seed).multinomial(len(y), hist/len(y), size=draws)
    samples = (count[:, 2]-count[:, 0])*(100./len(y))
    lo, lower, hi = np.quantile(samples, [.025, .05, .975])
    return dict(change_pp=float(diff.mean()*100), lower95_pp=float(lower),
                ci95_pp=[float(lo), float(hi)], wins=int(hist[2]), losses=int(hist[0]))


def report(y, outputs, classes, seed):
    table = {k: metrics(y, v, classes) for k,v in outputs.items()}
    for k in ("Margin", "KNN", "Permuted", "Green", "D6", "D9"):
        if k in outputs:
            refs = ("Full", "Margin", "KNN", "Permuted", "D9") if k == "Green" else ("Full",)
            table[k]["vs"] = {r: interval(y, outputs[k], outputs[r], seed)
                              for r in refs if r in outputs}
    return table


def summarize(tasks):
    """Primary quality comes from actual batch-32 inference on the new holdout."""
    rows = {}
    devices = list(next(iter(tasks.values()))["live"])
    for device in devices:
        live = [t["live"][device] for t in tasks.values()]
        quality = [d["quality"] for d in live]
        modes = list(quality[0])
        detail = {}
        for mode in modes:
            a = dict(accuracy_pct=100*float(np.mean([q[mode]["acc"] for q in quality])),
                     macro_f1_pct=100*float(np.mean([q[mode]["macro_f1"] for q in quality])),
                     mean_depth=float(np.mean([q[mode]["mean_depth"] for q in quality])))
            a["timing"] = {}
            for size in live[0]["times"]:
                def elapsed(k):
                    return float(sum(np.median(t["times"][size][k]["seconds"]) for t in live))
                seconds = elapsed(mode)
                a["timing"][size] = dict(seconds=seconds,
                    texts_per_second=sum(d["times"][size][mode]["n"] for d in live)/seconds,
                    saved_vs_full_pct=100*(1-seconds/elapsed("Full")),
                    saved_vs_margin_pct=100*(1-seconds/elapsed("Margin")))
            detail[mode] = a
        passes = {}
        for mode in ("Margin", "KNN", "Green"):
            lower = [q[mode]["vs"]["Full"]["lower95_pp"] for q in quality]
            times = detail[mode]["timing"]
            passes[mode] = dict(min_lower95_pp=min(lower), quality=bool(min(lower)>-1),
                                primary_b32=bool(min(lower)>-1 and times["32"]["saved_vs_full_pct"]>=10))
        rows[device] = dict(methods=detail, checks=passes)
    return rows
