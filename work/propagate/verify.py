"""Read-only reproduction of reported errors and ridge forecasts without weights."""
import json
from pathlib import Path
import numpy as np
from analyze import read, TAGS, BASE, RIC
from mass_control import panel_data, CUTS

ROOT = Path(__file__).resolve().parent


def fit(train, test, cols, same):
    a = np.stack([train[c] for c in cols],axis=1)
    b = np.stack([test[c] for c in cols],axis=1)
    y = train["small"]
    result = np.empty(len(b))
    groups = np.array_split(np.arange(len(b)),8) if same else [np.arange(len(b))]
    lam = np.eye(len(cols)+1)*np.sqrt(3)
    lam[0,0] = 0
    for g in groups:
        take = np.ones(len(a),bool)
        if same:
            take[g] = False
        x = a[take]
        mu = x.mean(axis=0)
        sd = x.std(axis=0)
        sd[sd<1e-12] = 1
        z = np.column_stack((np.ones(len(x)),(x-mu)/sd))
        beta = np.linalg.lstsq(np.vstack((z,lam)), np.r_[y[take],np.zeros(len(lam))],
                               rcond=None)[0]
        result[g] = beta[0]+((b[g]-mu)/sd)@beta[1:]
    return result


def near(x, y):
    np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-9)


def main():
    report = json.loads((ROOT/"comparison.json").read_text("utf8"))
    follow = json.loads((ROOT/"holdout.json").read_text("utf8"))
    mass = json.loads((ROOT/"mass_control.json").read_text("utf8"))
    for tag in TAGS:
        d=read(f"response_{tag}.csv")
        g=read(f"geo_{tag}.csv")
        v=read(f"depth_{tag}.csv")
        f=read(f"pred_{tag}.csv")
        n=128 if tag=="mid42" else 64
        start=0 if tag=="sh42" else 48
        for a in (d,g,f):
            near(a["id"],np.arange(start,start+n))
        d.update(g)
        for k in ("residual","scale","nu"):
            d["ln_"+k] = np.log(d[k])
        d["as_length2"] = np.arcsinh((d["scale"]*d["nu"])**2)
        d["as_ric"] = np.arcsinh(d["ric"])
        d["as_score_r"] = np.arcsinh(-d["ric"]*d["length"]**2/2)
        near(f["observed"],v["vol"][v["layer"]==max(v["layer"])] -
             v["vol"][v["layer"]==min(v["layer"])])
        near(f["observed"],d["small"])
        if tag=="mid42":
            primary=d
        for name,cols in [("base",BASE),("ric",BASE+RIC),("j1",BASE+["j_first"])]:
            p=fit(primary if tag=="sh42" else d,d,cols,tag!="sh42")
            near(f[name],p)
            s=report[tag]["small"]
            near(abs(p-f["observed"]).mean(),s["base_mae"] if name=="base" else s[name]["mae"])
        if max(abs(d["small"]-d["j_final"]))>1e-6 or max(g["gauss_err"])>1e-6:
            raise ValueError(f"{tag}: derivative or curvature consistency failure")
        print(tag, n, "PASS")
    train = panel_data("train")
    strong=BASE+["final_entropy","final_peak","collision","norm_ratio"]
    tail=strong+[f"{s}_{k}" for s in ("initial","last") for k in CUTS]
    for tag in ["test","plays"]:
        d=panel_data(tag)
        if tag=="test":
            assert not set(d["id"]).intersection(train["id"])
        predictions=read(f"clean_predictions_{tag}.csv")
        near(d["small"],predictions["observed"])
        for name,cols in [("strong",strong),("fixed",strong+["weight"]),
                          ("independent",strong+["independent"]),("tail",tail),
                          ("tail_fixed",tail+["weight"])]:
            p=fit(train,d,cols,False)
            mae=abs(p-d["small"]).mean()
            if name in predictions:
                near(predictions[name],p)
                near(mae,follow[tag+"_all"]["mae"][name])
            if name in mass[tag]["mae"]:
                near(mae,mass[tag]["mae"][name])
        print(tag, len(d["id"]), "PASS")


if __name__=="__main__":
    main()
