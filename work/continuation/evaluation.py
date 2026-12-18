"""Replay and diagnostics. Higher estimated gain should route to deeper blocks."""
import numpy as np
from value import MODELS, gains

BUDGET = .30
COMPARE = ("Full","Margin","KNN","Green","Simple","Local","LocalKNN","LocalGreen",
           "Ricci","Entropy","GeoNoGreen","GeoNoRicci","GeoNoEntropy")
N_DRAWS = 5000


def threshold(a, n):
    # For tied scores the online rule is conservative. Exact quotas use row-order ties.
    b = np.sort(a)
    if n <= 0:
        return None
    if n >= len(b):
        return float(b[-1])
    if b[n-1] == b[n]:
        return float(np.nextafter(float(b[n]),-np.inf))
    return (float(b[n-1])+float(b[n]))/2


def calibrate(pair, budget=BUDGET):
    a,b = (np.asarray(z, dtype=float) for z in pair)
    n = round(budget*len(a))
    first = threshold(a,n)
    second = threshold(b[a > first],n)
    return first,second


def routing(pair, cuts=None, budget=BUDGET):
    a,b = (np.asarray(z, dtype=float) for z in pair)
    if cuts is None:
        # Exact-budget diagnostic, not an online policy. No labels in either ranking.
        n = round(len(a)*budget)
        early = np.zeros(len(a),bool)
        early[np.argsort(a,kind="stable")[:n]] = True
        rest = np.flatnonzero(~early)
        middle = np.zeros_like(early)
        middle[rest[np.argsort(b[rest],kind="stable")[:n]]] = True
    else:
        early = a <= cuts[0]
        middle = (~early) & (b <= cuts[1])
    return np.where(early,6,np.where(middle,9,12))


def quality(y, pred, depth, classes):
    m = np.bincount(classes*y+pred,minlength=classes**2).reshape(classes,classes)
    support = m.sum(1)
    f = 2*np.diag(m)/np.maximum(1,support+m.sum(0))
    return dict(accuracy_pct=100*float((pred==y).mean()), macro_f1_pct=100*float(f.mean()),
                matrix=m.tolist(), recall=[float(m[i,i]/n) if n else None
                                            for i,n in enumerate(support)],
                depths=[int((depth==d).sum()) for d in (6,9,12)],
                mean_depth=float(depth.mean()))


def auc(x, y):
    pos, neg = x[y==1],x[y==-1]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)).mean())


def diagnostic(values, target, mask):
    b = target[mask]
    table = {}
    for m, score in values.items():
        a = score[mask]
        row = dict(auc_fix_vs_harm=auc(a,b))
        if m in MODELS or m in ("GreenValue","KNNValue"):
            row["mse"] = float(np.mean((a-b)**2))
        table[m] = row
    return dict(harm_tie_fix=np.bincount(b.astype(int)+1,minlength=3).tolist(),
                zero_mse=float(np.mean(b**2)), scores=table)


def evaluate(y, pred, cal, test, classes):
    n = len(y)
    methods = tuple(test[0])
    rows = np.arange(n)
    out = {}
    for scheme in ("at9_quota","at9_calibrated","both_quota","both_calibrated"):
        fixed = scheme.startswith("at9")
        online = scheme.endswith("calibrated")
        policies = {"D6": np.full(n,6), "D9": np.full(n,9), "Full": np.full(n,12)}
        cuts = {}
        for m in methods:
            start = "Margin" if fixed else m
            pair = (test[0][start],test[1][m])
            if online:
                cuts[m] = calibrate((cal[0][start],cal[1][m]))
            policies[m] = routing(pair, cuts.get(m))
        if fixed:
            assert all(np.array_equal(policies[m]==6,policies["Margin"]==6) for m in methods)
        if not online:
            assert len({tuple(np.bincount(policies[m],minlength=13)) for m in methods}) == 1
        table = {}
        for m,d in policies.items():
            p = pred[rows,d//3-2]
            table[m] = quality(y,p,d,classes)
            table[m]["prediction"] = p.tolist()
            table[m]["depth"] = d.tolist()
        out[scheme] = dict(policies=table,thresholds=cuts)
    b = gains(pred,y)
    active = np.array(out["at9_quota"]["policies"]["Margin"]["depth"]) != 6
    out["diagnostics"] = dict(all6=diagnostic(test[0],b[:,0],np.ones(n,bool)),
                              all9=diagnostic(test[1],b[:,1],np.ones(n,bool)),
                              survivors9=diagnostic(test[1],b[:,1],active))
    out["truth"] = y.tolist()
    return out


def paired(splits, scheme, left, right, seed=812):
    # Stratify by task. Scores are conditional on fixed fitted policies and quotas.
    rng = np.random.default_rng(seed)
    boot = np.zeros(N_DRAWS)
    pairs = []
    for split in splits:
        y = np.asarray(split["truth"])
        p = split[scheme]["policies"]
        d = (np.asarray(p[left]["prediction"])==y).astype(int)-(np.asarray(p[right]["prediction"])==y).astype(int)
        h = np.bincount(d+1,minlength=3)
        samples = rng.multinomial(len(y),h/len(y),size=N_DRAWS)
        boot += 100*(samples[:,2]-samples[:,0])/len(y)/len(splits)
        pairs.append((int(h[2]),int(h[0]),100*float(d.mean())))
    return dict(change_pp=float(np.mean([z[2] for z in pairs])),
                ci95_pp=np.quantile(boot,[.025,.975]).tolist(),lower95_pp=float(np.quantile(boot,.05)),
                wins=sum(z[0] for z in pairs),losses=sum(z[1] for z in pairs))


def value_contrast(tasks, split):
    """Paired difference in squared prediction error among common layer-9 survivors."""
    rng = np.random.default_rng(1287)
    sample = np.zeros(N_DRAWS)
    by_task = {}
    for task, result in tasks.items():
        data = result[split]
        p = data["at9_quota"]["policies"]
        y = np.array(data["truth"])
        gain = (np.array(p["Full"]["prediction"]) == y).astype(int) - (np.array(p["D9"]["prediction"]) == y).astype(int)
        idx = np.array(p["Margin"]["depth"]) != 6
        score = result["scores"][1]
        # The score bank is calibration, fresh, previous, in that order.
        begin = len(score["Geo"]) - (2 if split=="fresh" else 1)*len(y)
        vs = [np.asarray(score[m][begin:begin+len(y)])[idx] for m in ("Geo","LocalKNN")]
        diff = (vs[0]-gain[idx])**2 - (vs[1]-gain[idx])**2
        by_task[task] = float(diff.mean())
        for lo in range(0,N_DRAWS,100):
            draw = rng.integers(len(diff),size=(min(100,N_DRAWS-lo),len(diff)))
            sample[lo:lo+len(draw)] += diff[draw].mean(axis=1)/len(tasks)
    return dict(by_task=by_task,mean=float(np.mean(list(by_task.values()))),
                ci95=np.quantile(sample,[.025,.975]).tolist())


def summarize(tasks):
    result = {}
    for split in ("fresh","previous"):
        parts = [v[split] for v in tasks.values()]
        result[split] = {"mse_geo_minus_local_knn":value_contrast(tasks,split)}
        for scheme in ("at9_quota","at9_calibrated","both_quota","both_calibrated"):
            modes = parts[0][scheme]["policies"]
            avg = {m:{k:float(np.mean([p[scheme]["policies"][m][k] for p in parts]))
                      for k in ("accuracy_pct","macro_f1_pct","mean_depth")} for m in modes}
            refs = [("LocalGreen","LocalKNN"),("GreenValue","KNNValue"),
                     ("Ricci","LocalKNN"),("Entropy","LocalKNN"),("Geo","KNNValue")]
            refs += [("Geo",b) for b in COMPARE]
            diffs = {a+"-"+b: paired(parts,scheme,a,b) for a,b in refs}
            per_task = {t:{a+"-"+b:paired([v[split]],scheme,a,b) for a,b in refs}
                        for t,v in tasks.items()}
            result[split][scheme] = dict(means=avg,comparisons=diffs,per_task=per_task)
    return result
