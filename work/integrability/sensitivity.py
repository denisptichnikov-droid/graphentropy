"""Descriptive sensitivity to the calibration subset, at fixed final windows."""
import json
import numpy as np
from features import HERE, SIZES, read
from transfer import METHODS


def analyze(label):
    old=read(f"P_{label}_plays.csv")
    target=read(f"Y_{label}_plays.csv")["small"]
    future=read(f"P_{label}_extra.csv")
    y=read(f"Y_{label}_extra.csv")["small"]
    rng=np.random.default_rng(411)
    picks=np.array([rng.choice(len(target),size=16,replace=False) for _ in range(5000)])
    errors={}
    for name in METHODS:
        if name=="correlated_path":
            continue
        shifts=np.mean((target-old[name])[picks],axis=1)
        errors[name]=np.abs(future[name]-y+shifts[:,None]).mean(1)
    raw=np.mean(abs(future["potential_path"]-y))
    new=errors["potential_path"]
    return dict(raw=raw,improves=float(np.mean(new<raw)),
                summaries={k:dict(mae_p10_p50_p90=np.quantile(t,[.1,.5,.9]).tolist(),
                                  fraction_potential_better=float(np.mean(new<t)))
                           for k,t in errors.items()})


if __name__=="__main__":
    result={label:analyze(label) for label in SIZES}
    (HERE/"sensitivity.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n","utf8")
    for label,row in result.items():
        print(label,row["improves"])
        for name in ("potential_path","top_independent","matched_top"):
            print(name,row["summaries"][name])
