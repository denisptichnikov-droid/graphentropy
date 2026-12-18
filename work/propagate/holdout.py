"""A clean-forward test of frozen logit derivatives on unused intervention windows.

The main forecast study in analyze.py does not use any of these extra features.
Run with 'features', then 'targets', then 'score'. Only 'score' uses no weights.
"""
import os
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = os.environ.get("PROBE_THREADS", "3")
import sys
import json
import numpy as np
from analyze import HERE, BASE, read, compare, forecast
from geometry import load_model, inputs, table, directions
from propagation import measure, spectrum
from blocks import _drms, _linear, prob, rms
from split_gain import volume


def blocks(net, panel):
    if panel == "plays":
        records = inputs(panel, 64)
    else:
        all_rows = inputs("stories", 208)
        records = {k: row for k,row in all_rows.items() if (k >= 176) == (panel == "test")}
    for size in (23,24):
        keys = [k for k in records if len(records[k])==size]
        for j in range(0,len(keys),8):
            ids = keys[j:j+8]
            yield ids, net.trace(np.stack([records[k] for k in ids]))


def features(net, panel):
    domain = "plays" if panel=="plays" else "stories"
    rows = []
    for ids, states in blocks(net,panel):
        x, y = states[:,4], states[:,8]
        W = net.W
        p = prob(_linear(rms(x), W))
        q = prob(_linear(rms(y), W))
        nx = np.linalg.norm(x, axis=-1)
        cols = dict(id=ids, entropy=-(p*np.log(p)).sum(1), peak=p.max(1),
                    ln_residual=np.log(nx), final_entropy=-(q*np.log(q)).sum(1),
                    final_peak=q.max(1), collision=np.log((q*q).sum(1)),
                    norm_ratio=np.log(np.linalg.norm(y,axis=-1)/nx))
        for offset, key in [(0,"weight"), (900000,"independent")]:
            pairs = [directions(W,s,4,k+offset,domain) for k,s in zip(ids,states)]
            rays = np.array([a for a,_ in pairs])
            z = _linear(_drms(x[:,None],rays),W)
            a = np.sqrt(p[:,None])*(z-(z*p[:,None]).sum(-1, keepdims=True))
            vol,sd,span = spectrum(a)
            if offset == 0:
                scale = np.array([b for _,b in pairs])
                nu = np.linalg.norm(a[:,0],axis=1)
                cols.update(vol=vol, sd=sd, span=span, ln_scale=np.log(scale), ln_nu=np.log(nu),
                            as_length2=np.arcsinh((scale*nu)**2))
            cols[key] = volume(z,q)-vol
        rows.extend(dict(zip(cols,t)) for t in zip(*cols.values()))
    table(f"clean_{panel}.csv",rows)
    print("Features",panel,len(rows),flush=True)


def targets(net):
    rows = []
    for ids, states in blocks(net,"test"):
        responses, _ = measure(net, states, ids, 4, "stories")
        rows.extend(dict(id=r["id"],small=r["small"],large=r["large"],j_final=r["j_final"])
                    for r in responses)
    table("clean_outcomes.csv",rows)
    print("Outcomes",len(rows),flush=True)


def score():
    data = {}
    for panel, source in [("train","mid42"),("plays","sh42"),("test",None)]:
        a = read(f"clean_{panel}.csv")
        results = read(f"response_{source}.csv" if source else "clean_outcomes.csv")
        assert np.array_equal(a["id"],results["id"])
        if source:
            orig = read(f"split_{source}.csv")
            np.testing.assert_allclose(a["weight"],orig["frozen_dz"][orig["layer"]==8],atol=1e-8)
        a["small"] = results["small"]
        data[panel]=a
    train = data["train"]
    assert np.array_equal(train["id"],np.arange(48,176))
    assert np.array_equal(data["test"]["id"],np.arange(176,256))
    assert np.array_equal(data["plays"]["id"],np.arange(64))
    strong = BASE + ["final_entropy","final_peak","collision","norm_ratio"]
    models = {"original":BASE, "strong":strong, "fixed":strong+["weight"],
              "independent":strong+["independent"], "calibrated":BASE+["weight"]}
    out = {}
    for panel in ["test","plays"]:
        a = data[panel]
        estimates = {k:forecast(train,a,cols,"small") for k,cols in models.items()}
        estimates["direct"]=a["weight"]
        if panel=="plays":
            np.testing.assert_allclose(estimates["original"],read("pred_sh42.csv")["base"],atol=1e-8)
        table(f"clean_predictions_{panel}.csv",[
            dict(id=int(k),observed=a["small"][j],**{m:pred[j] for m,pred in estimates.items()})
            for j,k in enumerate(a["id"])])
        for group in (["all","period","trimmed"] if panel=="test" else ["all"]):
            select = np.ones(len(a["id"]),bool) if group=="all" else a["id"]%2==int(group=="trimmed")
            n = int(select.sum())
            picks = np.random.default_rng(20261218).integers(n,size=(10000,n))
            errors = {k:abs(p[select]-a["small"][select]) for k,p in estimates.items()}
            out[panel+"_"+group] = dict(n=n,mae={k:e.mean() for k,e in errors.items()},
                fixed_vs_strong=compare(errors["strong"],errors["fixed"],picks),
                independent_vs_strong=compare(errors["strong"],errors["independent"],picks),
                fixed_vs_independent=compare(errors["independent"],errors["fixed"],picks))
    raw = read("clean_outcomes.csv")
    out["test_max_linear_discrepancy"]=float(np.max(abs(raw["small"]-raw["j_final"])))
    path = HERE/"holdout.json"
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n","utf8")
    print(out["test_all"]["fixed_vs_strong"])


if __name__=="__main__":
    for action in sys.argv[1:] or ("features","targets","score"):
        if action=="features":
            net = load_model("42M")
            for panel in ("train","test","plays"):
                features(net,panel)
            del net
        elif action=="targets":
            targets(load_model("42M"))
        elif action=="score":
            score()
        else:
            raise SystemExit("Expected features, targets or score")
