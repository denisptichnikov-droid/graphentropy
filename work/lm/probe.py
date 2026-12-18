from net import *
from cloud import measure
# Lock the split for all restarts. An evaluation example is never used for training or building its geometry.
def pull(which,n,seed):
    a=which
    x,y=inputs(a,n,seed)
    r=np.random.default_rng(seed+1)
    j=r.integers(T-7,T-1,size=len(x))
    replace=data[r.integers(int(len(data)*.75),size=len(x))]
    ids=np.arange(len(x))
    while np.any(replace==x[ids,j]):
        mask=replace==x[ids,j]
        replace[mask]=data[r.integers(int(len(data)*.75),size=mask.sum())]
    altered=x.copy();altered[ids,j]=replace
    return x,y,altered
def kld(z,w):
    def lp(a):
        s=a-a.max(-1,keepdims=True)
        return s-np.log(np.exp(s).sum(-1,keepdims=True))
    a,b=lp(z),lp(w)
    return (np.exp(a)*(a-b)).sum(-1)
def evaluate(p,batch):
    x,y,other=batch
    a=np.concatenate([forward(p,u)[0] for u in np.array_split(np.concatenate([x,other]),len(x)//32)])
    a,b=np.split(a,2)
    return nll(a,y),float(kld(a[:,-1].astype(float),b[:,-1].astype(float)).mean()),float(np.mean(a[:,-1].argmax(1)==y[:,-1]))
def jacobian(p,x):
    # For one context, d channels of the last residual vs ALL earlier token embeddings.
    assert x.shape==(1,T)
    _,_,memory=forward(p,x)
    g=np.zeros((d,T,d),dtype=p['tok'].dtype);g[:,-1]=np.eye(d)
    for j in reversed(range(L)):
        g=backblock(p,j,memory[j],g)
    return g[:,:-1].reshape(d,-1)
def spectral(J):
    ev=np.linalg.eigvalsh(J@J.T).clip(min=0)
    weights=ev/max(float(ev.sum()),1.e-30)
    entropy=-(weights*np.log(weights.clip(min=1.e-30))).sum()
    return np.sqrt(ev.sum()),np.sqrt(ev[-1]),entropy,np.exp(entropy)
def jac_test():
    x,y=inputs(probe,1,118)
    p=init(881,'float64')
    J=jacobian(p,x)
    perturb=np.random.default_rng(42).normal(size=(1,T,d));perturb[:,-1]=0
    eps=1.e-6
    m=[forward(p,x,(0,s*eps*perturb))[1][-1][0,-1] for s in (1,-1)]
    err=np.max(abs((m[0]-m[1])/(2*eps)-J@perturb[0,:-1].ravel()))
    print('jacobian max error',err)
    assert err<1.e-6
def observations(seeds):
    validation=pull(valid,192,800)
    holdout=pull(test,384,100)
    space=lookup[' ']
    contexts=probe[probe[:,T-1]==space]
    cloud,_=inputs(contexts,112,735)
    assert len(set(map(tuple,cloud)))==112
    jac_x=inputs(probe,12,910)[0]
    rows=[];geometry=[]
    t0=time.time()
    for sd in seeds:
        for reg in ['wide','small']:
            tx,ty=inputs(subset(reg),192,1200)
            for i in range(0,801,80):
                with np.load(C/f'{sd}_{reg}'/f'{i}.npz') as raw:p=dict(raw)
                tloss=nll(forward(p,tx)[0],ty)
                a,b,c=evaluate(p,validation)
                e,f,g=evaluate(p,holdout)
                p={k:v.astype(float) for k,v in p.items()}
                sp=np.array([spectral(jacobian(p,xx[None,:])) for xx in jac_x]).mean(0)
                stem=dict(seed=sd,regime=reg,step=i)
                states=forward(p,cloud)[1]
                for layer in range(1,L+1):
                    geom=measure(states[layer][:,-1],k=6)
                    geometry.append(dict(**stem,layer=layer,**geom))
                row=dict(**stem,train=tloss,val=a,val_kl=b,val_acc=c,test=e,test_kl=f,test_acc=g,
                         fro=sp[0],smax=sp[1],entropy=sp[2],erank=sp[3],**geom)
                rows.append(row)
            print(sd,reg,round(time.time()-t0,1),flush=True)
    write('evolution.csv',rows)
    write('layers.csv',geometry)
if __name__=='__main__':
    jac_test()
    observations(range(101,113))
