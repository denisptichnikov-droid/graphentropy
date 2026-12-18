"""Shared graph, PCA and last-block LoRA on five distinct classification tasks."""
import json
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[var]="2"
os.environ["TOKENIZERS_PARALLELISM"]="false"
import sys
import platform
from time import perf_counter as clock
import numpy as np
from data import N,M,prepare,extract,HERE
import basis
import adapter

REPS=7
OPTIM=("AdamHead","LoRA")
ORDER=(*basis.METHODS,*OPTIM)


def evaluate(y,p):
    scores=[]
    for c in np.unique(y):
        a,b=p==c,y==c
        scores.append(2*np.sum(a&b)/(a.sum()+b.sum()))
    return dict(acc=float(np.mean(y==p)),macroF1=float(np.mean(scores)))


def logrecord(name,record):
    data=json.dumps(record,separators=(",",":"),allow_nan=False)
    for i in range(0,len(data),3000):
        print("SHARED",name,i,data[i:i+3000],flush=True)


def linear_scores(datasets):
    # First warm up the necessary BLAS paths, then randomize benchmark order.
    rng=np.random.default_rng(411)
    for method in basis.METHODS:
        basis.run(method,datasets)
    results={}
    for _ in range(REPS):
        for method in rng.permutation(basis.METHODS):
            t=clock()
            heads,init,detail=basis.run(method,datasets)
            duration=clock()-t
            out=results.setdefault(str(method),dict(seconds=[],setup=[],costs={},tasks={}))
            out["seconds"].append(duration)
            out["setup"].append(init)
            for key,parts in detail.items():
                out["costs"].setdefault(key,[]).append(parts)
            if not out["tasks"]:
                for key,d in datasets.items():
                    mapping,desc,(m,s,b,w)=heads[key]
                    test=basis.input_X(d,slice(N+M,None))
                    p=(((mapping(test)-m)/s)@w+b).argmax(1)
                    out["tasks"][key]=dict(desc,**evaluate(d["y"][N+M:],p),pred=pack(p))
    for k,out in results.items():
        logrecord(k,out)
    return results


def pack(v):
    assert np.min(v)>=0 and np.max(v)<10
    return "".join(str(int(x)) for x in v)


def iterative_scores(datasets):
    results={}
    for method in OPTIM:
        adapter.train(next(iter(datasets.values())),method=="LoRA",99)
    for i,seed in enumerate(adapter.SEEDS):
        for method in (OPTIM if i%2==0 else OPTIM[::-1]):
            a=method=="LoRA"
            out=results.setdefault(method,dict(seconds=[],costs={},tasks={}))
            total=0.
            for task,d in datasets.items():
                start=clock()
                desc,f,best=adapter.train(d,a,seed)
                duration=clock()-start
                total+=duration
                out["costs"].setdefault(task,[]).append(duration)
                p=adapter.logits(d["x"][N+M:],d["h"][N+M:] if a else None,f,best).argmax(1)
                out["tasks"].setdefault(task,[]).append(dict(desc,**evaluate(d["y"][N+M:],p),pred=pack(p)))
            out["seconds"].append(total)
            print("trained",method,seed,round(total,3),flush=True)
    for k,out in results.items():
        logrecord(k,out)
    return results


def main():
    np.seterr(over="raise",invalid="raise",divide="raise")
    adapter.check()
    print("LoRA gradient and merge checks pass",flush=True)
    start=clock()
    datasets=extract(prepare())
    meta=dict(python=sys.version.split()[0],platform=platform.machine(),numpy=np.__version__,threads=2,
              data={k:dict(d["meta"],gold=pack(d["y"][N+M:])) for k,d in datasets.items()})
    logrecord("meta",meta)
    result=dict(meta=meta,**linear_scores(datasets),**iterative_scores(datasets))
    (HERE/"measurements.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n","utf8")
    print("seconds",round(clock()-start,1),flush=True)


if __name__=="__main__":
    main()
