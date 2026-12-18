"""Deeper replication on the 15M TinyStories checkpoint. Exact token-to-token Jacobians by forward AD."""
from depth import *
import struct,hashlib
from stories import rms
from compare import points
WEIGHTS=D.parent/'lm15'
def blob(name,sha):
    b=(WEIGHTS/name).read_bytes()
    assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==sha
    return b
class Large(Story):
    def __init__(self):
        raw=blob('stories15M.bin','a84ed9f6c29346c958a09bfecf9b468750842b72')
        d,h,l,a,b,v,t=struct.unpack_from('<7i',raw)
        assert (d,h,l,a,b,v,t)==(288,768,6,6,6,32000,256),(d,h,l,a,b,v,t)
        self.dim,self.hidden_dim,self.n_layers,self.n_heads,self.n_kv_heads,self.vocab_size,self.max_seq_len=d,h,l,a,b,v,t
        self.head_dim=hd=d//a
        weights=np.frombuffer(raw,dtype='<f4',offset=28).astype(float)
        at=0
        def take(*shape):
            nonlocal at
            n=int(np.prod(shape))
            at+=n
            return weights[at-n:at].reshape(shape)
        self.emb=take(v,d);self.att_norm=take(l,d)
        self.wq=take(l,d,d);self.wk=take(l,b*hd,d);self.wv=take(l,b*hd,d);self.wo=take(l,d,d)
        self.ff_norm=take(l,d);self.w1=take(l,h,d);self.w2=take(l,d,h);self.w3=take(l,h,d);self.final_norm=take(d)
        self.n_parameters=at
        assert at+t*hd==len(weights) and np.isfinite(weights).all()
        phase=np.arange(t)[:,None]*(10000.**(-np.arange(0,hd,2)/hd))[None,:]
        self.cos=np.cos(phase);self.sin=np.sin(phase)
        self.mask=np.triu(np.ones((t,t),dtype=bool),k=1)
        raw=blob('tokenizer.bin','e6c1b23ec0c18ebfd7162ef838a77d559b7e3316')
        at=4;self.vocab=[];self.scores=[]
        for _ in range(v):
            score,n=struct.unpack_from('<fi',raw,at)
            at+=8;self.vocab.append(raw[at:at+n]);self.scores.append(score);at+=n
        assert at==len(raw)
        self.lookup={s:i for i,s in enumerate(self.vocab) if i>=259}
    def block(self,x,i):
        return dual(self,i,x,None)[0]
    def forward(self,ids,inject=None): # logits only for the final token
        x=self.emb[np.asarray(ids)]
        if inject is not None:
            assert inject[0]==0
            x=x+inject[1]
        states=[x]
        for i in range(self.n_layers):
            x=self.block(x,i);states.append(x)
        return self.readout(x[:,[-1]]),states
def drms(x,u,w):
    r=(np.mean(x*x,-1,keepdims=True)+1.e-5)**-.5
    return w*r*(u-x*r*r*np.mean(x*u,-1,keepdims=True))
def dual(s,i,x,u):
    # u [directions, suffix_len, d]. Prefix tangent vanishes by causal ordering.
    B,T,D=x.shape;h=s.n_heads;k=s.n_kv_heads;d=s.head_dim
    def att(y,weight,n,rot=True):
        t=y.shape[1];m=(y@weight.T).reshape(len(y),t,n,d)
        if rot:
            c=s.cos[T-t:T,None,:];b=s.sin[T-t:T,None,:]
            v=np.empty_like(m)
            v[...,0::2]=m[...,0::2]*c-m[...,1::2]*b
            v[...,1::2]=m[...,1::2]*c+m[...,0::2]*b
            m=v
        m=m.transpose(0,2,1,3)
        return np.repeat(m,h//n,axis=1) if h!=n else m
    def merge(y):
        return y.transpose(0,2,1,3).reshape(len(y),y.shape[2],D)
    n=rms(x,s.att_norm[i])
    Q=att(n,s.wq[i],h);K=att(n,s.wk[i],k);V=att(n,s.wv[i],k,False)
    scores=np.where(s.mask[:T,:T],-np.inf,(Q@K.swapaxes(-1,-2))/np.sqrt(d))
    P=np.exp(scores-scores.max(-1,keepdims=True));P/=P.sum(-1,keepdims=True)
    y=x+merge(P@V)@s.wo[i].T
    v=rms(y,s.ff_norm[i]);gate=v@s.w1[i].T;m=v@s.w3[i].T;sig=1/(1+np.exp(-gate))
    z=y+(m*gate*sig)@s.w2[i].T
    if u is None:return z,None
    assert len(x)==1
    t=u.shape[1]
    dn=drms(x[:,-t:],u,s.att_norm[i])
    dq=att(dn,s.wq[i],h);dk=att(dn,s.wk[i],k);dv=att(dn,s.wv[i],k,False)
    ds=dq@K.swapaxes(-1,-2)
    ds[:,:,:,-t:]+=Q[:,:,-t:]@dk.swapaxes(-1,-2)
    ds/=np.sqrt(d)
    p=P[:,:,-t:]
    dp=p*(ds-(p*ds).sum(-1,keepdims=True))
    dy=u+merge(dp@V+p[:,:,:,-t:]@dv)@s.wo[i].T
    dv=drms(y[:,-t:],dy,s.ff_norm[i])
    dm=dv@s.w3[i].T;dg=dv@s.w1[i].T
    g=gate[:,-t:];f=sig[:,-t:]
    dz=dy+(dm*g*f+dg*m[:,-t:]*f*(1+g*(1-f)))@s.w2[i].T
    return z,dz
def jac(s,ids,t=4):
    x=s.emb[ids[None,:]]
    u=np.zeros((s.dim,t,s.dim));u[:,0]=np.eye(s.dim)
    out=[]
    for i in range(s.n_layers):
        x,u=dual(s,i,x,u)
        out.append(u[:,-1].T.copy())
    return np.array(out)
def check(s,seq):
    x=s.emb[seq[None,:]];rng=np.random.default_rng(42)
    for i in range(s.n_layers):
        x0=s.block(x,i)
        z,u=dual(s,i,x,rng.normal(size=(1,4,s.dim)))
        np.testing.assert_allclose(x0,z,rtol=1.e-10,atol=1.e-10);x=x0
    J=jac(s,seq)
    v=rng.normal(size=s.dim)
    eps=1.e-6
    m=np.zeros((2,len(seq),s.dim));m[0,-4]=v*eps;m[1]=-m[0]
    states=s.forward(np.tile(seq,(2,1)),(0,m))[1][1:]
    rel=[]
    for j,x in zip(J,states):
        diff=(x[0,-1]-x[1,-1])/(2*eps)
        rel.append(np.linalg.norm(diff-j@v)/np.linalg.norm(diff))
    print('finite difference',s.dim,max(rel));assert max(rel)<1e-5
def ids15(s):
    p=D/'contexts15.npy'
    if p.exists():return np.load(p,allow_pickle=False)
    r=[]
    for line in (D.parent/'lm_data'/'stories_validation.jsonl').read_text('utf8').splitlines():
        toks=s.encode(json.loads(line)['text'][:320])
        target=s.lookup[b'.']
        if target in toks[23:-2]:
            t=toks.index(target,23,len(toks)-2)
            r.append(toks[t-23:t+1])
    ids=np.array(r)
    print('n',len(ids))
    assert len(ids)>=192
    np.save(p,ids)
    return ids
def run():
    base=Story()
    check(base,windows_story(base)[0])
    s=Large()
    ids=ids15(s)
    print('model',s.n_parameters,s.greedy("Once upon a time",12))
    check(s,ids[0])
    r,g=points(s,ids,'period15')
    write('control15.csv',r)
    (D/'clouds15.json').write_text(json.dumps(dict(graphs=g),ensure_ascii=False,separators=(',',':')),encoding='utf8')
    rng=np.random.default_rng(630)
    rows=[];chk=[];svs=[];t0=time.time()
    for i,seq in enumerate(ids[:64]):
        J=jac(s,seq)
        for l,j in enumerate(J,1):
            fro,top,ent,rk=spectral(j)
            rows.append(dict(case=i,layer=l,fro=fro,top=top,entropy=ent,erank=rk,top_share=(top/fro)**2))
        _,ss,vt=np.linalg.svd(J[-1],full_matrices=False)
        svs.append(np.linalg.svd(J,compute_uv=False))
        directions=np.vstack([vt[0],unit(rng.normal(size=(8,s.dim)))])
        b=np.zeros((19,24,s.dim))
        eps=.01*np.linalg.norm(s.emb[seq[-4]])
        b[1:10,-4]=directions*eps;b[10:,-4]=-directions*eps
        zz,h=s.forward(np.tile(seq,(19,1)),(0,b))
        kl=kld(zz[:1,-1],zz[1:,-1]).reshape(2,9).mean(0)
        hd=(h[-1][1:10,-1]-h[-1][10:,-1])/(2*eps)
        pred=directions@J[-1].T
        rel=np.linalg.norm(hd-pred)/max(np.linalg.norm(pred),1.e-12)
        chk.append(dict(case=i,amp=eps,kl_top=kl[0],kl_random=kl[1:].mean(),
                           ratio=kl[0]/max(kl[1:].mean(),1.e-30),linear_err=rel,
                           hidden_top=np.linalg.norm(hd[0]),hidden_random=np.linalg.norm(hd[1:],axis=-1).mean()))
        if (i+1)%8==0:print('interventions',i+1,round(time.time()-t0,1),flush=True)
    write('response15.csv',rows)
    write('intervention15.csv',chk)
    np.save(D/'singular15.npy',np.array(svs))
if __name__=='__main__':run()
