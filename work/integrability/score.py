"""Evaluate the frozen forecasts from the three numeric tables for each panel."""
import json
import numpy as np
from scipy.stats import spearmanr
from features import HERE, SIZES, COUNTS, compare, read

REF="top_independent"
NEW="potential_path"


def panel(label,domain,n):
    x,p,y=[read(f"{k}_{label}_{domain}.csv") for k in ("X","P","Y")]
    for d in (x,p,y):
        assert np.array_equal(d["id"],np.arange(n))
        assert np.array_equal(x["source"],d["source"])
    assert np.allclose(y["v0"],x["vol"],rtol=0,atol=1e-9)
    target=y["small"]
    preds={k:v for k,v in p.items() if k not in ("id","source")}
    preds.update(ordered=y["ordered"],reverse=y["reverse"],zero=np.zeros(n))
    errors={k:abs(v-target) for k,v in preds.items()}
    picks=np.random.default_rng(20261218).integers(n,size=(10000,n))
    # Reuse resampled means for comparisons at fixed paired predictions.
    samples={k:v[picks].mean(1) for k,v in errors.items()}
    def gain(a,b):
        values=100*(1-samples[b]/samples[a])
        return dict(pct=100*(1-errors[b].mean()/errors[a].mean()),
                    ci=np.quantile(values,[.025,.975]).tolist(),
                    wins=np.mean(errors[b]<errors[a]))
    def metrics(k):
        a=preds[k]
        v=errors[k]
        return dict(mae=v.mean(),rmse=np.sqrt(np.mean(v**2)),q95=np.quantile(v,.95),
                    bias=(a-target).mean(),median=np.median(v),max=v.max(),
                    sign=np.mean(np.sign(a)==np.sign(target)),
                    rho=float(spearmanr(a,target).statistic) if a.std()>0 else None)
    order={k:np.mean(x[k]) for k in ("bracket","strength","swap","null_bracket",
                                     "err_1e2","err_1e3","err_1e4")}
    order["median_relative_reverse"]=np.median(y["rel_reverse"])
    order["max_relative_fd"]=np.max(y["rel_fd"])
    order["median_abs_reorder"]=np.median(abs(y["ordered"]-y["reverse"]))
    order["rho_strength_reorder"]=float(spearmanr(x["strength"],abs(y["ordered"]-y["reverse"])).statistic)
    g=gain(REF,NEW)
    assert g["ci"]==compare(errors[REF],errors[NEW],picks)["ci"]
    return dict(n=n,primary=g,positive=np.mean(target>0),metrics={k:metrics(k) for k in preds},
                improvement_over={k:gain(k,NEW) for k in preds if k!=NEW},
                additional={k:gain(NEW,k) for k in preds if k.startswith("plus_")},
                alignment=gain("plus_null","plus_bracket"),order=order)


def main():
    summary={}
    for label in SIZES:
        for domain,n in zip(("stories","plays"),COUNTS[label]):
            key=f"{label}_{domain}"
            a=panel(label,domain,n)
            summary[key]=a
            print(key,n,*(f"{a['metrics'][k]['mae']:.5f}" for k in (REF,NEW)),a["primary"])
    (HERE/"scores.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
