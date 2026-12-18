"""Follow-up after observing the first transfer panels. Stages run separately."""
import sys
import json
import numpy as np
from features import (HERE, SIZES, load_model, batches, read, table, prob, rms, _linear,
                      panels_with_sources, clean, forecast, compare)
from fit import FITS, PATH, SCALE, train_data, features
from transfer_windows import additional
from correlated import potential

METHODS=("potential_path","top_independent","matched_top","top","top_frozen","frozen",
         "both_path","isotropic_path","correlated_path")
N=128
KEY=10000


def store(name,cols):
    assert np.isfinite(list(cols.values())).all()
    table(name,[dict(zip(cols,row)) for row in zip(*cols.values())])


def new_batches(net,tokens,starts):
    for i in range(0,N,8):
        ix=np.arange(i,i+8)
        yield ix,starts[ix],net.trace(tokens[ix])


def trace(net,label,panels,extra):
    w=net.W-net.W.mean(0)
    w/=np.sqrt(np.mean(np.sum(w*w,1)))
    d=np.sum(w*w,1)
    def phi(path):
        q=prob(_linear(rms(path[:,-1]),net.W))
        return potential(q,w,d,k=64)
    for tag in ("train","plays"):
        rows=[]
        for keys,sources,path in batches(net,tag,panels,label):
            rows.extend(dict(id=k,source=s,phi64=v) for k,s,v in zip(keys,sources,phi(path)))
        table(f"K_{label}_{tag}.csv",rows)
    rows=[]
    for ix,src,path in new_batches(net,*extra):
        cols=dict(id=ix,source=src,phi64=phi(path))
        cols.update(clean(net,path,ix+KEY,"plays",d))
        rows.extend(dict(zip(cols,r)) for r in zip(*cols.values()))
    table(f"X_{label}_extra.csv",rows)
    print(label,"clean features complete",flush=True)


def fit(label):
    a=train_data(label)
    b=features(label,"plays")
    c=features(label,"extra")
    y=read(f"Y_{label}_plays.csv")
    assert np.array_equal(b["source"],y["source"])
    ix=np.linspace(0,len(b["id"])-1,16,dtype=int)
    for data,tag in ((a,"train"),(b,"plays"),(c,"extra")):
        if tag!="extra":
            k=read(f"K_{label}_{tag}.csv")
            for col in ("id","source"):
                assert np.array_equal(data[col],k[col])
            data["phi64"]=k["phi64"]
        data["block"]=data["normalizer"]+data["phi64"]
    out=dict(id=c["id"].astype(int),source=c["source"].astype(int))
    previous=read(f"P_{label}_plays.csv")
    for name in METHODS:
        cols,off=(PATH+SCALE,"block") if name=="correlated_path" else FITS[name]
        a["residual"]=a["y"]-(a[off] if off else 0)
        def run(test):
            return forecast(a,test,cols,"residual")+(test[off] if off else 0)
        prior=run(b)
        if name in previous:
            np.testing.assert_allclose(previous[name],prior,rtol=0,atol=1e-10)
        out[name]=run(c)
        out["cal_"+name]=out[name]+np.mean(y["small"][ix]-prior[ix])
    store(f"P_{label}_extra.csv",out)


def measure(net,label,extra):
    import truth
    p=read(f"P_{label}_extra.csv")
    x=read(f"X_{label}_extra.csv")
    rows=[]
    for ix,src,path in new_batches(net,*extra):
        assert np.array_equal(p["source"][ix],src)
        cols=dict(id=ix,source=src)
        cols.update(truth.measure(net,path,ix+KEY,"plays"))
        np.testing.assert_allclose(cols["v0"],x["vol"][ix],rtol=0,atol=1e-9)
        rows.extend(dict(zip(cols,r)) for r in zip(*cols.values()))
    table(f"Y_{label}_extra.csv",rows)
    print(label,"interventions complete",flush=True)


def score(label):
    p=read(f"P_{label}_extra.csv")
    y=read(f"Y_{label}_extra.csv")
    assert np.array_equal(p["source"],y["source"])
    assert np.array_equal(p["id"],y["id"]) and len(y["id"])==N
    picks=np.random.default_rng(20261218).integers(N,size=(10000,N))
    err={k:abs(v-y["small"]) for k,v in p.items() if k not in ("id","source")}
    out={}
    for name in METHODS:
        cal="cal_"+name
        out[name]=dict(raw=err[name].mean(),bias=np.mean(p[name]-y["small"]),
                     shift=np.mean(p[cal]-p[name]),calibrated=err[cal].mean(),
                     calibration_effect=compare(err[name],err[cal],picks),
                     potential_vs_this=compare(err["cal_"+name],err["cal_potential_path"],picks),
                     correlated_vs_this=compare(err["cal_"+name],err["cal_correlated_path"],picks))
    return out


if __name__=="__main__":
    stage=sys.argv[1]
    if stage in ("trace","measure"):
        extra=additional()
        panels=panels_with_sources() if stage=="trace" else None
        for label in sys.argv[2:] or SIZES:
            net=load_model(label)
            if stage=="trace":
                trace(net,label,panels,extra)
            else:
                measure(net,label,extra)
            del net
    elif stage=="fit":
        for label in SIZES:
            fit(label)
    elif stage=="score":
        results={label:score(label) for label in SIZES}
        (HERE/"transfer.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n","utf8")
    else:
        raise ValueError("Choose trace, fit, measure or score")
