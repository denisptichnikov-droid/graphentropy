"""Post hoc check against a small set of top-k probability mass statistics."""
import os
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = os.environ.get("PROBE_THREADS", "3")
import sys
import json
import numpy as np
from analyze import HERE, BASE, read, compare, forecast
from geometry import load_model, table
from holdout import blocks
from blocks import _linear, prob, rms

PANELS = ("train","test","plays")
CUTS = (1,4,8,16,32)


def features():
    net = load_model("42M")
    for panel in PANELS:
        rows = []
        for ids, states in blocks(net,panel):
            cols = dict(id=ids)
            for label,i in (("initial",4),("last",8)):
                p = prob(_linear(rms(states[:,i]),net.W))
                sums = np.cumsum(np.sort(p,axis=1),axis=1)
                for k in CUTS:
                    cols[f"{label}_{k}"] = np.log(sums[:, -k-1])
            rows.extend(dict(zip(cols,t)) for t in zip(*cols.values()))
        table(f"mass_{panel}.csv",rows)


def panel_data(panel):
    a = read(f"clean_{panel}.csv")
    m = read(f"mass_{panel}.csv")
    labels = read({"train":"response_mid42.csv","test":"clean_outcomes.csv",
                   "plays":"response_sh42.csv"}[panel])
    assert np.array_equal(a["id"],m["id"]) and np.array_equal(a["id"],labels["id"])
    a.update(m)
    a["small"] = labels["small"]
    return a


def score():
    data = {tag:panel_data(tag) for tag in PANELS}
    strong = BASE+["final_entropy","final_peak","collision","norm_ratio"]
    tail = strong+[f"{s}_{k}" for s in ("initial","last") for k in CUTS]
    out = {}
    for tag in ("test","plays"):
        a = data[tag]
        n = len(a["id"])
        picks = np.random.default_rng(20261218).integers(n,size=(10000,n))
        errors = {}
        for label, cols in (("strong",strong), ("fixed",strong+["weight"]),
                            ("tail",tail), ("tail_fixed",tail+["weight"]),
                            ("tail_independent",tail+["independent"])):
            pred = forecast(data["train"],a,cols,"small")
            errors[label] = abs(pred-a["small"])
        out[tag] = dict(mae={k:v.mean() for k,v in errors.items()},
                        fixed_vs_tail=compare(errors["tail"],errors["fixed"],picks),
                        added_to_tail=compare(errors["tail"],errors["tail_fixed"],picks),
                        independent_added=compare(errors["tail"],errors["tail_independent"],picks))
    (HERE/"mass_control.json").write_text(json.dumps(out, indent=2, allow_nan=False)+"\n","utf8")
    print(out)


if __name__=="__main__":
    if "--score-only" not in sys.argv:
        features()
    score()
