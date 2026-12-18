"""Local read-only llama2.c inference. No model code loaded from the network."""
import hashlib, struct, json, time, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
MODELS=ROOT.parent/'lm15'
IDS=ROOT.parent/'lm'/'contexts15.npy'
SHA={'15M':'cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a',
     '42M':'9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b',
     '110M':'515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24'}
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rms(x):
    return x/np.sqrt(np.mean(x*x,-1,keepdims=True)+1e-5)
def prob(z):
    p=np.exp(z-z.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)
class Net:
    def __init__(self,label):
        path=MODELS/f'stories{label}.bin'
        self.sha=digest(path)
        assert self.sha==SHA[label], (path,self.sha)
        with open(path,'rb') as f:
            d,h,l,a,b,V,t=struct.unpack('<7i',f.read(28))
        print(label,d,h,l,a,b,V,t,flush=True)
        self.d,self.l,self.a,self.b,self.k,self.V=d,l,a,b,d//a,V
        assert d%a==0 and a%b==0 and V==32000 and t>=24
        src=np.memmap(path,mode='r',dtype='<f4',offset=28)
        start=0
        def get(*shape):
            nonlocal start
            n=int(np.prod(shape))
            z=src[start:start+n].reshape(shape).astype(np.float64)
            start+=n
            assert np.all(np.isfinite(z))
            return z
        self.emb=get(V,d)
        self.ln=get(l,d)
        self.Q=get(l,d,d)
        self.K=get(l,b*self.k,d)
        self.VV=get(l,b*self.k,d)
        self.O=get(l,d,d)
        self.fn=get(l,d)
        self.gate=get(l,h,d)
        self.down=get(l,d,h)
        self.up=get(l,h,d)
        self.gain=get(d)
        self.W=self.emb*self.gain
        self.nparams=start
        assert len(src)==start+t*self.k
        self.config=dict(d=d,hidden=h,layers=l,heads=a,kvheads=b,vocab=V,max_context=t,parameters=start,sha256=self.sha)
    def forward(self,ids):
        x=self.emb[ids];nb,n,d=x.shape
        mask=np.tril(np.ones((n,n),dtype=bool))
        phase=np.outer(np.arange(n),10000.**(-np.arange(0,self.k,2)/self.k))
        rot=np.exp(1j*phase)[None,:,None,:]
        def split(z,a,rope):
            t=np.ascontiguousarray(z).reshape(nb,n,a,self.k)
            if rope:t=(t.view(np.complex128)*rot).view(np.float64)
            return np.repeat(t,self.a//a,axis=2).transpose(0,2,1,3)
        for i in range(self.l):
            y=rms(x)*self.ln[i]
            q=split(y@self.Q[i].T,self.a,True)
            k=split(y@self.K[i].T,self.b,True)
            v=split(y@self.VV[i].T,self.b,False)
            att=prob(np.where(mask,(q@k.swapaxes(-1,-2))/np.sqrt(self.k),-np.inf))
            x=x+(att@v).transpose(0,2,1,3).reshape(nb,n,d)@self.O[i].T
            f=rms(x)*self.fn[i]
            t=f@self.gate[i].T
            x=x+((t/(1.+np.exp(-t)))*(f@self.up[i].T))@self.down[i].T
        return rms(x[:,-1])
def generate(label,n=48):
    m=Net(label);ids=np.load(IDS)
    assert ids.shape==(256,24) and np.all(ids[:,-1]==29889)
    U=np.zeros((n,m.d))
    t0=time.time()
    for parity in [0,1]:
        idx=np.arange(parity,n,2)
        for start in range(0,len(idx),8):
            ix=idx[start:start+8]
            U[ix]=m.forward(ids[ix,:24-parity])
    Z=U@m.W.T
    gap=np.max(abs(m.forward(ids[:1])@m.W.T-Z[0]))
    assert gap<1.e-9
    P=prob(Z)
    print(label,'time',round(time.time()-t0,2),'maximum batch logit error',gap,flush=True)
    stats=dict(**m.config,sha256_contexts=digest(IDS),max_batch_logit_error=gap,
         median_peak=float(np.median(P.max(1))),median_entropy=float(np.median((-P*np.log(P)).sum(1))))
    (ROOT/f'model_{label}.json').write_text(json.dumps(stats,indent=2),'utf8')
    np.savez(ROOT/f'states_{label}.npz',U=U,Z=Z,ids=np.arange(n),tokens=ids[:n])
    return m.W,U,Z
def data(label,n=48):
    if label=='260K':
        sys.path.insert(0,str(ROOT.parent/'lm_pretrain'))
        from stories import Story
        m=Story()
        ids=np.load(ROOT.parent/'lm'/'contexts.npy')[:n]
        assert ids.shape==(n,24)
        U=np.empty((n,m.dim))
        for i in [0,1]:
            U[i::2]=rms(m.forward(ids[i::2,:24-i])[1][-1][:,-1])
        W=m.emb*m.final_norm
        return W,U,U@W.T
    if label in SHA:
        name=ROOT/f'states_{label}.npz'
        if not name.exists():return generate(label,n)
        a=np.load(name)
        w=Net(label).W
    else:
        folder={'Smol':'smol','GPT2':'gpt2mini'}[label]
        a=np.load(ROOT.parent/folder/'pair.npz',allow_pickle=False)
        w=a['W'].astype(float)
    U=a['U'].astype(float);Z=a['Z'].astype(float)
    assert len(U)>=n and np.array_equal(a['ids'][:n],np.arange(n))
    bias=a['bias'] if label=='GPT2' else 0
    assert np.max(abs(U@w.T+bias-Z))<1e-9
    return w,U,Z
if __name__=='__main__':generate(sys.argv[1])
