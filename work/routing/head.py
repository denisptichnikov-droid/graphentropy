"""Frozen GPT-2 block 6. Direct linear probes with and without graph structure."""
import numpy as np
import json
import time

# Three prefixes per story. No period-based selection or subsequent tokens in X.
POS=np.array([8,13,18])
LAMS=(.001,.01,.1,1.,10.,100.)
METHODS=("full","laplace","rewired","pca16","pca32","pca64","pca128",
         "random16","random32","random64","smooth16","smooth32","smooth64")


def representation(x):
    # All fitting, including the graph and axes, occurs within one training fold.
    n,d=x.shape
    m=x.mean(0)
    sd=x.std(0)
    sd[sd<1.e-10]=1.
    z=(x-m)/sd
    gram=z.T@z/n
    eig,U=np.linalg.eigh(gram)
    U=U[:,-128:][:,::-1]
    lam=eig[-128:][::-1]
    assert lam.min()>0.
    zunit=z/np.linalg.norm(z,axis=1,keepdims=True)
    dist=np.maximum(0.,2.-2.*zunit@zunit.T)
    np.fill_diagonal(dist,np.inf)
    # Avoid connecting two positions of the same training story.
    dist[np.arange(n)[:,None]//3==np.arange(n)[None,:]//3]=np.inf
    ids=np.argsort(dist,axis=1)[:,:8]
    a=np.zeros((n,n))
    a[np.arange(n)[:,None],ids]=1.
    a=.5*(a+a.T)
    L=(np.diag(a.sum(1))-a)/8.
    perm=np.random.default_rng(411).permutation(n)
    white=U/np.sqrt(lam)
    h=z@white
    _,R=np.linalg.eigh(h.T@L@h/n)
    smooth=white@R
    random=np.linalg.qr(np.random.default_rng(804).normal(size=(d,64)))[0]
    # Unit variance for all retained coordinates.
    axes={"pca":U,"smooth":smooth,"random":random}
    mats={k:v/np.maximum((z@v).std(0),1e-10) for k,v in axes.items()}
    def view(t,method):
        b=(t-m)/sd
        for k,M in mats.items():
            if method.startswith(k):
                return b@M[:,:int(method[len(k):])]
        return b
    return view,{"laplace":L,"rewired":L[perm][:,perm]}


def predict(a,t,y,L,mu):
    # Centering the features and the Laplacian zero row sum leave a free intercept.
    n=len(a)
    M=a.T@a/n
    if mu:
        M+=mu*a.T@(L@a)/n
    e,V=np.linalg.eigh(M)
    rhs=V.T@(a.T@(y-y.mean())/n)
    coef=V@(rhs[:,None]/(np.maximum(e[:,None],0)+np.array(LAMS)))
    return t@coef+y.mean()


def ap(p,y):
    rank=np.argsort(-p,kind="stable")
    v=y[rank]
    return float((v*np.cumsum(v)/np.arange(1,len(v)+1)).sum()/v.sum())


def fit_and_score(x,y):
    n=208*3
    configs=[(method,mu) for method in METHODS for mu in
             ((.1,1.,10.) if method in ("laplace","rewired") else (0.,))]
    losses={pair:np.zeros(len(LAMS)) for pair in configs}
    for hold in np.array_split(np.arange(n),4):
        keep=np.setdiff1d(np.arange(n),hold)
        view,graph=representation(x[keep])
        for method,mu in configs:
            p=predict(view(x[keep],method),view(x[hold],method),y[keep],graph.get(method),mu)
            losses[method,mu]+=((np.clip(p,0.,1.)-y[hold,None])**2).mean(0)/4
    view,graph=representation(x[:n])
    yt=y[n:]
    summary={"prior":float(y[:n].mean()),"test_rate":float(yt.mean()),
             "constant":float(((yt-y[:n].mean())**2).mean())}
    preds={}
    for method in METHODS:
        val,mu,k=min((float(losses[m,r][j]),r,j) for m,r in configs if m==method for j in range(len(LAMS)))
        p=predict(view(x[:n],method),view(x[n:],method),y[:n],graph.get(method),mu)[:,k]
        pred=np.clip(p,0,1)
        preds[method]=pred
        summary[method]=dict(mu=mu,lam=LAMS[k],cv=val,
                             brier=float(np.mean((pred-yt)**2)),ap=ap(p,yt))
    idx=np.random.default_rng(723).integers(0,len(yt)//3,size=(5000,len(yt)//3))
    def scores(method):
        return ((preds[method]-yt)**2).reshape(-1,3).mean(1)[idx].mean(1)
    for m in METHODS:
        ref="pca"+m[6:] if m.startswith("smooth") else "full"
        if m!="full":
            summary[m]["vs_"+ref]=np.quantile(100*(1-scores(m)/scores(ref)),[.025,.975]).tolist()
    summary["smooth32_vs_full"]=np.quantile(100*(1-scores("smooth32")/scores("full")),[.025,.975]).tolist()
    return summary,yt,preds


def probe(net,aux,tok,here):
    t0=time.perf_counter()
    x=[]
    y=[]
    for start in range(48,640,16):
        ids=np.asarray([aux[k] for k in range(start,start+16)])
        state=net.w["wte.weight"][ids[:,:19]]+net.w["wpe.weight"][:19]
        for j in range(6):
            state=net.layer(state,j)
        x.append(state[:,POS].reshape(-1,768))
        for token in ids[:,POS+1].ravel():
            s=tok.decode([int(token)]).lstrip()
            y.append(float(bool(s) and s[0] in ".,!?;:"))
    out,yt,pred=fit_and_score(np.concatenate(x),np.asarray(y))
    print("HEAD_RESULT",json.dumps(out,allow_nan=False),flush=True)
    (here/"head_result.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("head seconds",time.perf_counter()-t0)
