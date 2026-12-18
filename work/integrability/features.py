"""Features available from a single clean trace plus separate order diagnostics."""
from pathlib import Path
import sys
import csv
import time

import numpy as np
from windows import panels_with_sources, window
import brackets

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"propagate"))
from geometry import load_model, inputs, directions
from blocks import _drms, _linear, prob, rms
from propagation import spectrum
from split_gain import volume
from analyze import BASE, compare, forecast

CUTS=(1,4,8,16,32)
SIZES=("42M","15M","110M")
COUNTS={"42M":(384,96),"15M":(96,48),"110M":(96,48)}


def table(path,rows):
    rows=sorted(rows,key=lambda a:a["id"])
    if not rows or len(set(r["id"] for r in rows))!=len(rows):
        raise ValueError("Invalid ids")
    with (HERE/path).open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with (HERE/path).open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    out={k:np.asarray([float(r[k]) for r in rows]) for k in rows[0]}
    if not np.all(np.isfinite(list(out.values()))):
        raise ValueError(path)
    return out


def batches(net,tag,panels,label):
    if tag=="train":
        seq=inputs("stories",208 if label=="42M" else 64)
        sources={i:i+1 for i in seq}
    else:
        data,indices=panels
        n=COUNTS[label][int(tag=="plays")]
        seq={i:window(data,tag,i) for i in range(n)}
        sources=indices[tag]
    for length in (24,23):
        subset=[k for k,a in seq.items() if len(a)==length]
        for j in range(0,len(subset),8):
            keys=subset[j:j+8]
            yield keys,[sources[k] for k in keys],net.trace(np.stack([seq[k] for k in keys]))


def design(net,path,keys,tag,offset=0):
    i=net.l//2
    mode="plays" if tag=="plays" else "stories"
    salt=0 if tag=="train" else 200000
    pairs=[directions(net.W,s,i,k+salt+offset,mode) for s,k in zip(path,keys)]
    return np.stack([r for r,_ in pairs]), np.array([a for _,a in pairs])


def cumulative_exclusive(x):
    a=np.cumsum(x,axis=1)
    return np.pad(a[:,:-1],((0,0),(1,0)))


def log_potential(p,diagonal=None,m=8):
    """log(e_{m+1}(D^1/2 C D^1/2)/e_1(...)) divided by 2m.

    C = diag(p)-pp'. Positive elementary symmetric sums, no eigendecomposition.
    The Gaussian factorial constant is immaterial in a potential difference.
    """
    if diagonal is None:
        a=p
        for k in range(2,m+3):
            a=p*cumulative_exclusive(a)
            if k==2:
                trace=2*a.sum(1)
        high=(m+2)*a.sum(1)
    else:
        w=p*diagonal
        # A is the ordinary weighted product. B removes one diagonal factor.
        a,b=w,p
        for k in range(2,m+3):
            prev=cumulative_exclusive(a)
            b=w*cumulative_exclusive(b)+p*prev
            a=w*prev
            if k==2:
                trace=b.sum(1)
        high=b.sum(1)
    if np.min(high)<=0 or np.min(trace)<=0:
        raise ArithmeticError("Ill-conditioned moment")
    return (np.log(high)-np.log(trace))/(2*m)


def path_stats(path,i):
    a=path[:,i:-1]
    b=path[:,i+1:]
    sq=np.sum(a*a,-1)
    u=b-a
    parallel=np.sum(a*u,-1)/sq
    rel=np.sum(u*u,-1)/sq
    transverse=np.maximum(rel-parallel**2,0.)
    angle=np.sum(a*b,-1)/np.sqrt(sq*np.sum(b*b,-1))
    return dict(energy=.5*np.log1p(rel).sum(1),
                shear=.5*np.log1p(transverse).sum(1),
                length=np.arccos(np.clip(angle,-1.,1.)).sum(1),
                radial=parallel.sum(1))


def clean(net,path,keys,tag,diagonal):
    i=net.l//2
    x,y=path[:,i],path[:,-1]
    W=net.W
    p,q=prob(_linear(rms(x),W)),prob(_linear(rms(y),W))
    nx=np.linalg.norm(x,axis=-1)
    cols=dict(entropy=-(p*np.log(p)).sum(1),peak=p.max(1),
              ln_residual=np.log(nx),final_entropy=-(q*np.log(q)).sum(1),
              final_peak=q.max(1),collision=np.log((q*q).sum(1)),
              norm_ratio=np.log(np.linalg.norm(y,axis=-1)/nx))
    for offset,key in [(0,"weight"),(900000,"independent")]:
        rays,scale=design(net,path,keys,tag,offset)
        z=_linear(_drms(x[:,None],rays),W)
        a=np.sqrt(p[:,None])*(z-(z*p[:,None]).sum(-1,keepdims=True))
        vol,sd,span=spectrum(a)
        if offset==0:
            nu=np.linalg.norm(a[:,0],axis=1)
            cols.update(vol=vol,sd=sd,span=span,ln_scale=np.log(scale),ln_nu=np.log(nu),
                        as_length2=np.arcsinh((scale*nu)**2))
        cols[key]=volume(z,q)-vol
    for label,r in (("initial",p),("last",q)):
        mass=np.cumsum(np.sort(r,axis=1),axis=1)
        for k in CUTS:
            cols[f"{label}_{k}"]=np.log(mass[:,-k-1])
        cols[f"{label}_phi"]=log_potential(r)
        cols[f"{label}_diag"]=log_potential(r,diagonal)
    cols.update(path_stats(path,i))
    return cols


def run(net,label,tag,panels,diagnose=True):
    rows=[]
    t=time.perf_counter()
    W=net.W
    d=np.sum((W-W.mean(0))**2,1)
    d/=np.mean(d)
    for keys,sources,path in batches(net,tag,panels,label):
        cols=dict(id=keys,source=sources)
        cols.update(clean(net,path,keys,tag,d))
        if diagnose:
            cols.update(brackets.measure(net,path,start=net.l//2,validate=True))
        if not np.all(np.isfinite(list(cols.values()))):
            raise ArithmeticError("Nonfinite feature")
        rows.extend(dict(zip(cols,r)) for r in zip(*cols.values()))
    table(f"X_{label}_{tag}.csv",rows)
    print(label,tag,len(rows),round(time.perf_counter()-t,1),"s",flush=True)


if __name__=="__main__":
    labels=sys.argv[1:] or SIZES
    train_only="train" in labels
    panels=None if train_only else panels_with_sources()
    for label in labels:
        if label=="train":
            continue
        model=load_model(label)
        for tag in (("train",) if train_only else ("train","stories","plays")):
            run(model,label,tag,panels)
        del model
