"""Reproduce the forecast comparison from CSV files, without checkpoints."""
from pathlib import Path
import csv
import json
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
TAGS = ["mid42", "sh42", "early42", "mid15", "mid110"]
BASE = ["vol", "sd", "span", "entropy", "peak", "ln_residual",
        "ln_scale", "ln_nu", "as_length2"]
RIC = ["as_ric", "as_score_r"]
SEC = ["as_sect", "as_score_k"]
DIRECT = ["j_first"]
SHAPE = ["turn_cos", "as_bend"]
SPECTRUM = ["j_final", "sd_final", "span_final"]
TARGETS = {"small": BASE, "large": BASE, "first": BASE, "even": BASE + SPECTRUM}


def read(name):
    with (HERE/name).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return {col: np.array([float(row[col]) for row in rows])
            for col in rows[0] if col != "method"}


def panel(tag):
    data = read("response_"+tag+".csv")
    g = read("geo_"+tag+".csv")
    keys = g["id"]
    assert np.array_equal(keys, data["id"]) and np.all(np.diff(keys) == 1)
    assert len(keys) == (128 if tag == "mid42" else 64)
    data.update(g)
    data["length2"] = data["length"]**2
    for name in ("ric", "score_r", "sect", "score_k", "length2", "bend"):
        data["as_"+name] = np.arcsinh(data[name])
    # Translated centers use their own displacement, independent of the block stride.
    data["shift_length2"] = (.05 * data["nu"])**2
    data["as_shift_length2"] = np.arcsinh(data["shift_length2"])
    for suffix, curvature in (("r", "ric"), ("k", "sect")):
        name = "shift_score_" + suffix
        data[name] = -.5 * data[curvature] * data["shift_length2"]
        data["as_"+name] = np.arcsinh(data[name])
    for name in ("residual", "scale", "nu"):
        data["ln_"+name] = np.log(data[name])
    assert np.all(np.isfinite(list(data.values())))
    return data


def forecast(train, test, features, target):
    """Fixed ridge, training-only standardization. Split consecutive rows by text."""
    A = np.column_stack([train[k] for k in features])
    B = np.column_stack([test[k] for k in features])
    y = train[target]
    out = np.empty(len(B))
    ix = np.arange(len(A))
    folds = np.array_split(ix, 8) if train is test else [np.arange(len(B))]
    for hold in folds:
        keep = np.setdiff1d(ix, hold) if train is test else ix
        x, t = A[keep], y[keep]
        center, sd = x.mean(0), x.std(0)
        sd[sd < 1e-12] = 1
        z = (x-center) / sd
        beta = np.linalg.solve(z.T @ z + 3*np.eye(len(features)), z.T @ (t-t.mean()))
        out[hold] = t.mean() + ((B[hold]-center) / sd) @ beta
    return out


def compare(err0, err1, picks):
    avg = 100*(1-err1.mean()/err0.mean())
    sampled = 100*(1-err1[picks].mean(1)/err0[picks].mean(1))
    return dict(pct=avg, ci=np.quantile(sampled, [.025, .975]).tolist(),
                mae=err1.mean(), win_rate=np.mean(err1 < err0))


def raw(data, target, score):
    x, y = data[score], data[target]
    return dict(rho=float(spearmanr(x, y).statistic),
                sign=np.mean(np.sign(x)==np.sign(y)),
                positive_pred=np.mean(x>0), positive=np.mean(y>0),
                majority=max(np.mean(y>0), np.mean(y<0)),
                median_pred=np.median(x), median=np.median(y),
                direct_mae=np.mean(abs(x-y)), zero_mae=np.mean(abs(y)))


def analyze(tag, data, train):
    n = len(data["id"])
    picks = np.random.default_rng(20261218).integers(n, size=(10000, n))
    result = dict(n=n, transfer=train is not data)
    pred = dict(id=data["id"].astype(int))
    for target, base in TARGETS.items():
        y = data[target]
        prefix = "shift_" if target == "even" else ""
        if prefix:
            base = base + ["as_shift_length2"]
        rc = ["as_ric", "as_shift_score_r"] if prefix else RIC
        sc = ["as_sect", "as_shift_score_k"] if prefix else SEC
        fits = {"base": base, "ric": base+rc, "sect": base+sc,
                "bend": base+SHAPE, "bend_ric": base+SHAPE+rc}
        if target != "first":
            fits.update(j1=base+DIRECT, j1_ric=base+DIRECT+rc,
                        j1_sect=base+DIRECT+sc)
        predictions = {key: forecast(train, data, features, target)
                       for key, features in fits.items()}
        err = {key: abs(f-y) for key, f in predictions.items()}
        if target == "small":
            pred.update(observed=y, **predictions)
        s = dict(base_mae=err["base"].mean(), sd=y.std(),
                 raw_ric=raw(data, target, prefix+"score_r"),
                 raw_sect=raw(data, target, prefix+"score_k"))
        for col in fits:
            if col == "base":
                continue
            ref = col.split("_")[0] if "_" in col else "base"
            s[col] = compare(err[ref], err[col], picks)
        result[target] = s
    med = ["ric", "sect", "turn_cos", "bend", "length", "score_r", "score_k",
           "vol", "entropy", "entropy_final", "condition", "rel_small", "rel_large"]
    result["median"] = {key: np.median(data[key]) for key in med}
    result["checks"] = {
        "max_gauss_error": data["gauss_err"].max(),
        "max_rel_jvp_small": data["rel_small"].max(),
        "max_condition": data["condition"].max(),
        "small_j_mae": np.mean(abs(data["small"]-data["j_final"])),
        "small_j_max": np.max(abs(data["small"]-data["j_final"])),
        "large_j_mae": np.mean(abs(data["large"]-data["j_final"])),
        "flip_small": data["flip_small"].mean(),
        "flip_large": data["flip_large"].mean(),
        "rho_first_final": float(spearmanr(data["first"], data["small"]).statistic),
        "rho_ric_sect": float(spearmanr(data["ric"], data["sect"]).statistic),
        "rho_entropy_gain": float(spearmanr(data["entropy"], data["small"]).statistic),
        "changed_sign": np.mean(np.sign(data["small"]) != np.sign(data["large"])),
        "median_gain_factor": np.median(np.exp(data["small"]))}
    depth = read("depth_"+tag+".csv")
    result["layers"] = []
    for layer in np.unique(depth["layer"]):
        take = depth["layer"] == layer
        assert np.array_equal(depth["id"][take], data["id"])
        result["layers"].append(dict(layer=int(layer),
            entropy=np.median(depth["entropy"][take]),
            gain=np.quantile(depth["gain"][take], [.25, .50, .75]).tolist()))
    assert np.allclose(depth["gain"][take], data["small"])
    assert np.max(abs(depth["j_gain"][take]-data["j_final"])) < 1e-10
    with (HERE/f"pred_{tag}.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(pred)
        writer.writerows(zip(*pred.values()))
    return result


def main():
    report = {}
    primary = panel("mid42")
    for tag in TAGS:
        data = primary if tag == "mid42" else panel(tag)
        result = analyze(tag, data, primary if tag == "sh42" else data)
        report[tag] = result
        print(tag, "baseline", result["small"]["base_mae"],
              "extra Ricci", result["small"]["ric"])
    (HERE/"comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
