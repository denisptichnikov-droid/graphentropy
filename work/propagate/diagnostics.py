"""Exploratory diagnostics only. Inputs are saved tables, never model weights."""
import json
import numpy as np
from scipy.stats import rankdata, spearmanr
from analyze import HERE, BASE, RIC, SHAPE, DIRECT, TAGS, panel, read, forecast, compare


def classify(score, y):
    truth = y > 0
    predicted = score > 0
    npos, nneg = int(sum(truth)), int(sum(~truth))
    tp = int(sum(truth & predicted))
    fp = int(sum(~truth & predicted))
    out = dict(n_pos=npos, n_neg=nneg, tp=tp, fp=fp, correct=tp+nneg-fp,
               precision=tp/(tp+fp) if tp+fp else None, auroc=None)
    if npos and nneg:
        out["auroc"] = float((rankdata(score)[truth].sum()-npos*(npos+1)/2)/(npos*nneg))
    return out


def attach(tag):
    data = panel(tag)
    paired = read(f"split_{tag}.csv")
    for layer, ref in [(min(paired["layer"]), "j_first"), (max(paired["layer"]), "j_final")]:
        mask = paired["layer"] == layer
        assert np.array_equal(data["id"], paired["id"][mask])
        np.testing.assert_allclose(data[ref], paired["total"][mask], rtol=0, atol=1e-8)
    for k in list(paired)[2:]:
        data[k] = paired[k][mask]
    np.testing.assert_allclose(data["sensitivity"]+data["weighting"], data["total"], atol=1e-10)
    return data


def diagnostics(tag, data, train):
    n = len(data["id"])
    picks = np.random.default_rng(20261218).integers(n, size=(10000, n))
    y = data["small"]
    forecasts = read(f"pred_{tag}.csv")
    assert np.array_equal(data["id"], forecasts["id"])
    assert np.allclose(forecasts["observed"], y)
    metrics = {k: classify(data[k], y) for k in ["score_r", "score_k", "frozen_dz"]}
    for k in ["base", "ric", "j1"]:
        metrics[k] = classify(forecasts[k], y)
    means = {}
    for k in ("hidden", "rms_effect", "normalized", "frozen_p", "frozen_dz",
              "sensitivity", "weighting", "total"):
        x = data[k]
        means[k] = dict(avg=x.mean(), median=np.median(x), positive=int(sum(x>0)),
                        ci=np.quantile(x[picks].mean(1), [.025, .975]).tolist())
    # No final statistics are allowed in the prospective forecasts.
    # Retrospective approximations use a single clean forward pass through all layers.
    joint = BASE+SHAPE+DIRECT
    clean = BASE+["entropy_final"]
    specs = {"joint": joint, "joint_ric": joint+RIC, "entropy": clean,
             "weight": BASE+["frozen_dz"], "both": clean+["frozen_dz"],
             "both_ric": clean+["frozen_dz"]+RIC}
    errors = {"base": abs(forecasts["base"]-y), "frozen": abs(data["frozen_dz"]-y)}
    extra = {}
    for name, features in specs.items():
        prediction = forecast(train, data, features, "small")
        errors[name] = abs(prediction-y)
        extra[name] = classify(prediction, y)
    evals = {}
    for name in errors:
        if name != "base":
            # Use explicit reference for every conditional improvement.
            ref = {"both_ric": "both", "joint_ric": "joint"}.get(name, "base")
            evals[name] = dict(reference=ref, **compare(errors[ref], errors[name], picks))
    evals["weight_given_entropy"] = dict(reference="entropy",
        **compare(errors["entropy"], errors["both"], picks))
    return dict(counts=metrics, means=means, test=evals, extra_counts=extra,
                rho_frozen=float(spearmanr(data["frozen_dz"], y).statistic),
                rho_reweight_entropy=float(spearmanr(data["weighting"],
                                               data["entropy_final"]-data["entropy"]).statistic),
                discrepancy=float(abs(data["total"]-data["j_final"]).max()))


def main():
    report = {}
    primary = attach("mid42")
    for tag in TAGS:
        v = primary if tag=="mid42" else attach(tag)
        r = diagnostics(tag, v, primary if tag=="sh42" else v)
        report[tag] = r
        print(tag, "expansions", r["counts"]["score_r"]["n_pos"],
              "mean log gain", round(r["means"]["total"]["avg"], 4))
    (HERE/"diagnostics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n","utf8")


if __name__ == "__main__":
    main()
