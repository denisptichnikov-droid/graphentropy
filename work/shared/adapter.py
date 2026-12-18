"""Train both low-rank factors inside the last GPT-2 MLP projection."""
import numpy as np
from data import N,M,norm,softmax

RANK=8
SEEDS=(123,456,789)
RATES=(.001,.003)
EPOCHS=12
BS=64


def setup(x,g,b,n):
    out=norm(x[:n])*g+b
    center=out.mean(0)
    scale=out.std(0)
    return g,b,center,np.maximum(scale,max(1e-6,float(np.median(scale))*.01))


def design(x,f):
    g,b,c,s=f
    return (norm(x)*g+b-c)/s


def logits(x,h,f,params):
    w,b,*ab=params
    if ab:
        A,B=ab
        x=x+(h@A)@B
    return design(x,f)@w+b


def lossgrad(x,h,y,f,params):
    w,b,*ab=params
    if ab:
        A,B=ab
        ha=h@A
        x=x+ha@B
    feat=design(x,f)
    prob=softmax(feat@w+b)
    k=np.arange(len(y))
    loss=-np.log(np.maximum(prob[k,y],1.e-30)).mean()
    prob[k,y]-=1
    prob/=len(y)
    grads=[feat.T@prob,prob.sum(0)]
    if ab:
        gamma,_,_,scale=f
        u=(prob@w.T)*(gamma/scale)
        a=x-x.mean(1,keepdims=True)
        s2=(a*a).mean(1,keepdims=True)+1e-5
        dx=(u-u.mean(1,keepdims=True)-a*(a*u).mean(1,keepdims=True)/s2)/np.sqrt(s2)
        grads.extend([h.T@(dx@B.T),ha.T@dx])
    return loss,grads


def check():
    rng=np.random.default_rng(99)
    x=rng.normal(size=(8,7))
    h=rng.normal(size=(8,13))
    y=np.arange(8)%3
    f=setup(x,np.ones(7),np.zeros(7),8)
    base=rng.normal(size=(13,7))
    residual=x-h@base
    params=[rng.normal(size=s)*.1 for s in ((7,3),(3,),(13,2),(2,7))]
    w,b,A,B=params
    np.testing.assert_allclose(logits(x,h,f,params),design(residual+h@(base+A@B),f)@w+b,atol=1.e-12)
    _,grads=lossgrad(x,h,y,f,params)
    for i,g in enumerate(grads):
        a=rng.normal(size=g.shape)
        def fn(sign):
            p=params.copy()
            p[i]=p[i]+sign*1.e-5*a
            return lossgrad(x,h,y,f,p)[0]
        np.testing.assert_allclose((fn(1)-fn(-1))/2.e-5,(a*g).sum(),atol=1.e-7)


def train(d,adapt,seed):
    x,h,y=d["x"][:N+M],d["h"][:N+M],d["y"][:N+M]
    f=setup(x,d["gamma"],d["beta"],N)
    classes=int(y[:N].max()+1)
    best=None
    for lr in RATES:
        rng=np.random.default_rng(seed)
        W=(rng.normal(size=(x.shape[1],classes))*.001).astype("f")
        params=[W,np.zeros(classes,"f")]
        # In row-vector convention we learn Delta W = A B, alpha/r=1.
        if adapt:
            a=np.random.default_rng(seed+11).uniform(-1,1,size=(h.shape[1],RANK))/np.sqrt(h.shape[1])
            params.extend([a.astype("f"),np.zeros((RANK,x.shape[1]),"f")])
        m=[np.zeros_like(p) for p in params]
        v=[np.zeros_like(p) for p in params]
        step=0
        for epoch in range(1,EPOCHS+1):
            for ix in rng.permutation(N).reshape(-1,BS):
                step+=1
                _,grad=lossgrad(x[ix],h[ix] if adapt else None,y[ix],f,params)
                for p,g,u,z in zip(params,grad,m,v):
                    u*=.9
                    u+=.1*g
                    z*=.999
                    z+=.001*g*g
                    p-=(lr/(1.-.9**step))*u/(np.sqrt(z/(1.-.999**step))+1.e-8)
            val=logits(x[N:],h[N:] if adapt else None,f,params)
            assert np.isfinite(val).all()
            acc=float(np.mean(val.argmax(1)==y[N:]))
            if best is None or acc>best[0]:
                best=(acc,lr,epoch,[p.copy() for p in params])
    acc,lr,epoch,params=best
    if adapt:
        assert np.linalg.norm(params[3])>0 and np.isfinite(params[2]).all()
    return dict(seed=seed,lr=lr,epoch=epoch,val=acc,params=int(sum(p.size for p in params))),f,params
