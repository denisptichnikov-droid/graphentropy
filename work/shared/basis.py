"""Frozen shared projections and deterministic multiclass ridge heads."""
import numpy as np
from data import N,M,norm

METHODS=("Full","Random64","P32","P64","P128","FastP64","G32","G64","G128","Rewire64",
         "Anchor64","LocalP64","LocalG64")
PENALTIES=np.array([.0001,.001,.01,.1,1.,10.,100.])


def standardize(a):
    s=a.std(0)
    return a.mean(0),np.maximum(s,max(1.e-7,float(np.median(s))*.01))


def normrow(u):
    return u/np.maximum(np.linalg.norm(u,axis=1,keepdims=True),1.e-10)


def neighbors(z):
    unit=normrow(z)
    dist=2.-2.*(unit@unit.T)
    np.fill_diagonal(dist,np.inf)
    return np.argpartition(dist,7,axis=1)[:,:8]


def landmarks(z,Q):
    # Right stochastic graph linking each sample to eight of the landmarks.
    a=normrow(z)@Q.T
    ix=np.argpartition(-a,7,axis=1)[:,:8]
    ids=np.arange(len(a))[:,None]
    d=np.maximum(0.,2.-2.*a[ids,ix])
    v=np.exp(-d/np.maximum(d.max(1,keepdims=True),1.e-8))
    b=np.zeros_like(a)
    b[ids,ix]=v/v.sum(1,keepdims=True)
    return b


def make(name,a):
    # Only training embeddings are passed. The returned mapping is inductive.
    if name=="Full": return lambda t:t
    kind=name.replace("Local","")
    k=int("".join(c for c in kind if c.isdigit()))
    rng=np.random.default_rng(411)
    m,s=standardize(a)
    z=(a-m)/s
    if kind=="Anchor64":
        Q=normrow(z[rng.choice(len(z),160,replace=False)])
        b=landmarks(z,Q)
        scale=1./np.sqrt(np.maximum(b.sum(0),1.e-10))
        c=b*scale
        l,V=np.linalg.eigh(c.T@c)
        sel=np.arange(-2,-k-2,-1)
        proj=scale[:,None]*V[:,sel]*np.sqrt(np.maximum(l[sel],0.))
        return lambda t:landmarks((t-m)/s,Q)@proj
    if kind=="Random64":
        U=np.linalg.qr(rng.normal(size=(a.shape[1],k)).astype("f"))[0]
    elif kind=="FastP64":
        # Gaussian range finder with 16 extra columns and two power steps.
        B=rng.normal(size=(a.shape[1],k+16)).astype("f")
        U=np.linalg.qr(z@B)[0]
        for _ in range(2):
            U=np.linalg.qr(z@(z.T@U))[0]
        _,_,vh=np.linalg.svd(U.T@z,full_matrices=False)
        U=vh[:k].T
    else:
        vals,vecs=np.linalg.eigh(z.T@z/len(z))
        if kind.startswith("P"):
            U=vecs[:,-k:][:,::-1]
        else:
            width=2*k
            W=vecs[:,-width:]/np.sqrt(np.maximum(vals[-width:],1.e-6))
            h=z@W
            ix=neighbors(z)
            if kind=="Rewire64":
                # Equivalent to conjugating the graph by one permutation.
                hp=h[rng.permutation(len(h))]
            else:
                hp=h
            diff=(hp[:,None,:]-hp[ix]).reshape(-1,width)
            _,R=np.linalg.eigh(diff.T@diff/len(diff))
            U=W@R[:,:k]
    U=np.ascontiguousarray(U)
    return lambda t:((t-m)/s)@U


def train_head(f,v,y):
    # One spectral solve for all penalties with a free intercept.
    train=f[:N]
    val=f[N:]
    m,s=standardize(train)
    z=((train-m)/s).astype(np.float64)
    t=((val-m)/s).astype(np.float64)
    target=np.eye(int(y[:N].max()+1))[y[:N]]
    b=target.mean(0)
    if z.shape[1]>N:
        l,u=np.linalg.eigh(z@z.T/N)
        right=u.T@(target-b)/N
        basis=z.T@u
    else:
        l,basis=np.linalg.eigh(z.T@z/N)
        right=basis.T@(z.T@(target-b)/N)
    grid=right[:,:,None]/(np.maximum(l[:,None,None],0)+PENALTIES)
    weights=(basis@grid.reshape(len(grid),-1)).reshape(z.shape[1],len(b),-1)
    pred=(t@weights.reshape(z.shape[1],-1)).reshape(len(t),len(b),-1)+b[None,:,None]
    acc=(pred.argmax(1)==v[:,None]).mean(0)
    k=int(acc.argmax())
    assert np.isfinite(weights).all()
    return dict(penalty=float(PENALTIES[k]),val=float(acc[k]),params=int((len(m)+1)*len(b))), (m,s,b,weights[:,:,k])


def input_X(d,which):
    return norm(d["x"][which])*d["gamma"]+d["beta"]


def run(method,datasets):
    # Timing boundaries explicitly exclude every test transform.
    from time import perf_counter as clock
    x={}
    prep={}
    for key,d in datasets.items():
        t=clock()
        x[key]=input_X(d,slice(0,N+M))
        prep[key]=clock()-t
    tasks=list(x)
    t=clock()
    mapper=None
    if not method.startswith("Local"):
        mapper=make(method,None if method=="Full" else np.concatenate([x[k][:N] for k in tasks[:2]]))
    init=clock()-t
    heads={}
    costs={}
    for task in tasks:
        start=clock()
        mapping=mapper or make(method,x[task][:N])
        f=mapping(x[task])
        pr=clock()
        y=datasets[task]["y"][:N+M]
        desc,head=train_head(f,y[N:],y)
        end=clock()
        costs[task]=[pr-start+prep[task],end-pr]
        heads[task]=(mapping,desc,head)
    return heads,init,costs
