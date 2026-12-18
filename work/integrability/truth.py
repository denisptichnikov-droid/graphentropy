"""Evaluate the fixed small perturbations after predictions are frozen."""
import sys
import time
import numpy as np
from features import (SIZES, load_model, batches, design, panels_with_sources,
                      read, table, prob, _linear, rms, spectrum)
from propagation import derivative

EPS=1e-4


def central(net,h):
    p=prob(_linear(rms(h),net.W))
    a,b=np.split(np.sqrt(p),2,axis=1)
    return (a-b)/EPS


def measure(net,path,keys,domain):
    i=net.l//2
    x=path[:,i]
    rays,_=design(net,path,keys,domain)
    h=np.concatenate([x[:,None]+sign*EPS*rays for sign in (1,-1)],axis=1)
    start=spectrum(central(net,h))[0]
    v0=spectrum(derivative(net,x,rays)[1])[0]
    ordered=rays
    reverse=rays
    for j in range(i,net.l):
        k=net.l-1-(j-i)
        ordered=net.jvp(path[:,j],ordered,j)
        reverse=net.jvp(path[:,k],reverse,k)
        h=net.step(h,j)
    true=central(net,h)
    a=derivative(net,path[:,-1],ordered)[1]
    b=derivative(net,path[:,-1],reverse)[1]
    def rel(d):
        return np.linalg.norm(d,axis=(1,2))/np.linalg.norm(a,axis=(1,2))
    return dict(v0=v0,small=spectrum(true)[0]-start,ordered=spectrum(a)[0]-v0,
                reverse=spectrum(b)[0]-v0,rel_fd=rel(true-a),rel_reverse=rel(b-a))


def run(net,label,domain,panels):
    pred=read(f"P_{label}_{domain}.csv")
    x=read(f"X_{label}_{domain}.csv")
    rows=[]
    t=time.perf_counter()
    for keys,src,path in batches(net,domain,panels,label):
        assert np.array_equal(pred["id"][keys],keys)
        assert np.array_equal(pred["source"][keys],src)
        cols=dict(id=keys,source=src)
        cols.update(measure(net,path,keys,domain))
        assert np.isfinite(list(cols.values())).all()
        assert np.allclose(cols["v0"],x["vol"][keys],rtol=0,atol=1e-9)
        rows.extend(dict(zip(cols,r)) for r in zip(*cols.values()))
    assert len(rows)==len(pred["id"])
    table(f"Y_{label}_{domain}.csv",rows)
    print(label,domain,len(rows),round(time.perf_counter()-t,1),"s",flush=True)


if __name__=="__main__":
    panels=panels_with_sources()
    for label in sys.argv[1:] or SIZES:
        model=load_model(label)
        for tag in ("stories","plays"):
            run(model,label,tag,panels)
        del model
