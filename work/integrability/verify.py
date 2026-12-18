"""Audit published forecasts with an independent augmented least-squares fit."""
import json
import numpy as np
from features import HERE, SIZES, COUNTS, read
from fit import FITS, PATH, SCALE, train_data, features
from transfer import METHODS


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-9,rtol=1e-10)


def ridge(a,b,name):
    f,u=(PATH+SCALE,"block") if name=="correlated_path" else FITS[name]
    x=np.stack([a[j] for j in f],axis=1)
    z=np.stack([b[j] for j in f],axis=1)
    y=a["y"]-(a[u] if u else 0)
    sigma=x.std(0)
    sigma[sigma<1e-12]=1.
    def design(m):
        return np.column_stack([np.ones(len(m)),(m-x.mean(0))/sigma])
    penalty=np.sqrt(3)*np.eye(len(f)+1)[1:]
    coeff=np.linalg.lstsq(np.vstack([design(x),penalty]),np.r_[y,np.zeros(len(f))],rcond=None)[0]
    return design(z)@coeff+(b[u] if u else 0)


def load(label,tag,n):
    b=features(label,tag)
    p=read(f"P_{label}_{tag}.csv")
    y=read(f"Y_{label}_{tag}.csv")
    for d in (b,p,y):
        assert np.array_equal(d["id"],np.arange(n))
        assert np.array_equal(b["source"],d["source"])
    assert len(set(b["source"]))==n
    close(b["vol"],y["v0"])
    assert np.max(abs(y["ordered"]-y["small"]))<1e-5
    return b,p,y["small"]


def attach(a,label,tag):
    k=read(f"K_{label}_{tag}.csv")
    close(k["id"],a["id"])
    close(k["source"],a["source"])
    a["block"]=k["phi64"]+a["normalizer"]


def verify(label):
    summary=json.loads((HERE/"scores.json").read_text())
    transfer=json.loads((HERE/"transfer.json").read_text())[label]
    train=train_data(label)
    attach(train,label,"train")
    for tag,n in zip(("stories","plays"),COUNTS[label]):
        b,p,y=load(label,tag,n)
        report=summary[label+"_"+tag]
        for name in FITS:
            close(ridge(train,b,name),p[name])
        for name in set(p)-{"id","source"}:
            close(abs(p[name]-y).mean(),report["metrics"][name]["mae"])
        if tag=="stories":
            assert not set(b["source"]) & set(train["source"])
        else:
            cal,observed=b,y
    attach(cal,label,"plays")
    extra,p,y=load(label,"extra",128)
    extra["block"]=extra["phi64"]+extra["normalizer"]
    assert np.min(np.diff(np.sort(np.r_[extra["source"],cal["source"]])))>=256
    ix=np.linspace(0,len(observed)-1,16,dtype=int)
    for name in METHODS:
        v=ridge(train,extra,name)
        shift=(observed[ix]-ridge(train,cal,name)[ix]).mean()
        close(v,p[name])
        close(v+shift,p["cal_"+name])
        close(shift,transfer[name]["shift"])
        close(abs(v-y).mean(),transfer[name]["raw"])
        close(abs(v+shift-y).mean(),transfer[name]["calibrated"])
    print(label,"PASS: joins, JVP, ridge forecasts, MAEs, calibrated transfer")


if __name__=="__main__":
    for size in SIZES:
        verify(size)
