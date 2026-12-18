"""CPU GPT-2 small Fisher response benchmark. Use verified public weights only."""
from pathlib import Path
import csv
import hashlib
import time
import tempfile
import urllib.request
import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer
from head import probe

HERE=Path(__file__).resolve().parent
WORK=HERE.parent
CACHE=Path(tempfile.gettempdir())/"graphentropy-gpt2-small-r1"
CACHE.mkdir(exist_ok=True)
URL="https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/"
SHA="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
D=768
N=50257
OUT=HERE/"gpt2.csv"


def get(name,limit,sha=None):
    """Read pinned GPT-2 assets with SHA verification for the tensor file."""
    f=CACHE/name
    for attempt in range(3):
        try:
            if not f.exists() or attempt:
                with urllib.request.urlopen(URL+name+("?download=true" if attempt==0 else ""),timeout=75) as r, f.open("wb") as w:
                    while True:
                        block=r.read(1024**2)
                        if not block: break
                        w.write(block)
                        assert w.tell()<=limit
            with f.open("rb") as h:
                digest=hashlib.file_digest(h,"sha256").hexdigest()
            if sha is not None: assert digest==sha
            print(name,f.stat().st_size,digest,flush=True)
            return str(f)
        except Exception as exc:
            print("asset attempt",name,attempt+1,type(exc).__name__,getattr(exc,"code",None))
            if attempt==2: raise RuntimeError("Could not verify "+name) from None
            time.sleep(2**attempt)


def centered(x):
    return x-x.mean(-1,keepdims=True)


def norm(x):
    a=centered(x)
    return a/np.sqrt((a*a).mean(-1,keepdims=True)+1e-5)


def dn(x,r):
    a=centered(x)
    s2=(a*a).mean(-1,keepdims=True)+1e-5
    return (centered(r)-a*((a*r).mean(-1,keepdims=True)/s2))/np.sqrt(s2)


def softmax(x):
    a=np.exp(x-x.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)


def linear(x,w):
    return (x.reshape(-1,x.shape[-1])@w).reshape(*x.shape[:-1],w.shape[1])


class Net:
    def __init__(self):
        raw=load_file(get("model.safetensors",548105171,SHA))
        self.w={k.removeprefix("transformer."):v.astype(np.float64)
                for k,v in raw.items() if not k.endswith(".attn.bias") and not k.endswith("masked_bias")}
        emb=self.w["wte.weight"]
        assert emb.shape==(N,D)
        self.W=emb*self.w["ln_f.weight"]
        self.bias=emb@self.w["ln_f.bias"]
        self.diag=np.sum((self.W-self.W.mean(0))**2,axis=1)
        self.diag/=self.diag.mean()

    def read(self,x):
        return softmax(linear(norm(x),self.W.T)+self.bias)

    def layer(self,x,j,prefix=None):
        def aff(y,name):
            key=f"h.{j}."+name
            return linear(y,self.w[key+".weight"])+self.w[key+".bias"]
        def ln(y,i):
            key=f"h.{j}.ln_{i}"
            return norm(y)*self.w[key+".weight"]+self.w[key+".bias"]
        b,t,_=x.shape
        q,k,v=aff(ln(x,1),"attn.c_attn").reshape(b,t,3,12,64).transpose(2,0,3,1,4)
        if prefix is None:
            mask=np.triu(np.ones((t,t),bool),k=1)
            wt=softmax(np.where(mask,-np.inf,(q@k.swapaxes(-1,-2))*.125))
            mix=wt@v
            self.cache[j]=(k[:,:,:-1].copy(),v[:,:,:-1].copy())
        else:
            kp,vp=prefix
            last=(q*k).sum(-1,keepdims=True)
            wt=softmax(np.concatenate((q@kp.swapaxes(-1,-2),last),axis=-1)*.125)
            mix=wt[:,:,:,:-1]@vp+wt[:,:,:,-1:]*v
        x=x+aff(mix.transpose(0,2,1,3).reshape(b,t,D),"attn.c_proj")
        h=aff(ln(x,2),"mlp.c_fc")
        g=.5*h*(1+np.tanh(np.sqrt(2/np.pi)*h*(1+.044715*h*h)))
        return x+aff(g,"mlp.c_proj")

    def trace(self,ids):
        self.cache={}
        x=self.w["wte.weight"][ids]+self.w["wpe.weight"][:ids.shape[1]]
        states=[]
        for j in range(12):
            x=self.layer(x,j)
            if j==5: self.mid=x.copy()
            if j>=5: states.append(x[:,-1].copy())
        return np.stack(states,axis=1)


def spectrum(a):
    t=a[:,:1]/np.linalg.norm(a[:,:1],axis=2,keepdims=True)
    b=a[:,1:]-t*(t*a[:,1:]).sum(-1,keepdims=True)
    v=.5*np.log(np.linalg.eigvalsh(b@b.swapaxes(-1,-2)))
    return v.mean(1),v.std(1),np.ptp(v,axis=1)


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


def directions(net,path,keys,p):
    x=path[:,0]
    a=unit(centered(x))
    radius=np.linalg.norm(centered(x),axis=-1,keepdims=True)
    def proj(v):
        return centered(v)-a*(a*v).sum(-1,keepdims=True)
    f=radius*unit(proj(path[:,1]-x))
    dz=dn(x,f)@net.W.T
    grad=dn(x,(p*(dz-(p*dz).sum(-1,keepdims=True)))@net.W)
    b=unit(proj(grad))
    z=np.stack([np.random.default_rng([41902,int(k),17,768]).normal(size=(8,D)) for k in keys])
    z=centered(z)
    for u in (a[:,None],b[:,None]):
        z-=u*(u*z).sum(-1,keepdims=True)
    rays=np.concatenate([f[:,None],radius[:,None]*unit(z)],axis=1)
    dz=linear(dn(x[:,None],rays),net.W.T)
    A=np.sqrt(p[:,None])*(dz-(dz*p[:,None]).sum(-1,keepdims=True))
    assert np.max(abs((unit(A[:,:1])*unit(A[:,1:])).sum(-1)))<1e-7
    return rays,spectrum(A)


def target(net,path,rays,eps):
    x=path[:,0,None]
    h=np.concatenate([x+eps*rays,x-eps*rays],axis=1)
    def volume(u):
        a,b=np.split(np.sqrt(net.read(u)),2,axis=1)
        return spectrum((a-b)/eps)[0]
    v0=volume(h)
    for j in range(6,12):
        h=net.layer(h,j,net.cache[j])
    return volume(h)-v0,v0


def stats(path):
    s=centered(path)
    a,b=s[:,:-1],s[:,1:]
    sq=(a*a).sum(-1)
    step=b-a
    par=(a*step).sum(-1)/sq
    rel=(step*step).sum(-1)/sq
    angle=(a*b).sum(-1)/np.sqrt(sq*(b*b).sum(-1))
    logs=np.log(np.linalg.norm(s,axis=2))
    return dict(energy=.5*np.log1p(rel).sum(1),
                shear=.5*np.log1p(np.maximum(0,rel-par**2)).sum(1),
                length=np.arccos(np.clip(angle,-1.,1.)).sum(1),
                radial=par.sum(1),norm_ratio=logs[:,-1]-logs[:,0],ln_residual=logs[:,0])


def main(timing_only=False):
    t0=time.perf_counter()
    tok=Tokenizer.from_file(get("tokenizer.json",4_000_000,"8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"))
    assert tok.get_vocab_size()==N
    net=Net()
    raw=(WORK/"lm_data"/"TinyStoriesV2-GPT4-valid.txt").read_text("utf8")
    texts=raw.split("<|endoftext|>")[1:-1]
    ids={}
    aux={}
    # A separate fixed prefix for the linear head, independent of punctuation.
    for i in range(48,640):
        seq=tok.encode(texts[i].strip(),add_special_tokens=False).ids
        if len(seq)<25: seq=seq+[50256]*(25-len(seq))
        aux[i]=seq[:25]
        idx=next((k for k in range(23,len(seq)-1) if seq[k]==13),23)
        ids[i]=seq[idx-23:idx+1-i%2]
    assert not {tuple(ids[k][:23]) for k in range(48,256)} & {tuple(ids[k][:23]) for k in range(256,640)}
    print("prepared",len(ids),"windows")
    if timing_only:
        with (CACHE/"q.bin").open("wb") as f:
            net.diag.astype("<f8").tofile(f)
            for rem in (0,1):
                for start in range(256+rem,640,16):
                    keys=list(range(start,min(640,start+16),2))
                    path=net.trace(np.array([ids[k] for k in keys]))
                    net.read(path[:,-1]).astype("<f8").tofile(f)
        return
    rows=[]
    maxdiff=0.
    with (CACHE/"q.bin").open("wb") as f:
        net.diag.astype("<f8").tofile(f)
        for tag,lo,hi in (("train",48,256),("test",256,640)):
            for rem in (0,1):
                for start in range(lo+rem,hi,16):
                    keys=list(range(start,min(hi,start+16),2))
                    path=net.trace(np.array([ids[k] for k in keys]))
                    for j in range(6,12):
                        a=net.layer(path[:,j-6:j-5],j,net.cache[j])[:,0]
                        np.testing.assert_allclose(a,path[:,j-5],rtol=1e-8,atol=1e-8)
                    p=net.read(path[:,0])
                    q=net.read(path[:,-1])
                    if tag=="test": q.astype("<f8").tofile(f)
                    rays,(v,sd,span)=directions(net,path,keys,p)
                    truth,fd=target(net,path,rays,1.e-4)
                    assert np.max(abs(fd-v))<1e-4
                    if start==lo+rem:
                        check=target(net,path,rays,5.e-5)[0]
                        maxdiff=max(maxdiff,float(np.max(abs(truth-check))))
                        assert maxdiff<1e-3
                    # Exact e9 moment, same recurrence as features.py.
                    a=q*net.diag
                    b=q.copy()
                    w=a.copy()
                    def prefix(u):
                        return np.pad(np.cumsum(u,axis=1)[:,:-1],((0,0),(1,0)))
                    for degree in range(2,11):
                        a,b=w*prefix(a),w*prefix(b)+q*prefix(a)
                        if degree==2: tr=b.sum(1)
                    phi=np.log(b.sum(1)/tr)/16
                    tails=np.cumsum(np.sort(q,axis=1),axis=1)
                    cols=dict(id=keys,vol=v,sd=sd,span=span,**stats(path),
                              final_entropy=-(q*np.log(q)).sum(1),final_peak=q.max(1),
                              collision=np.log((q*q).sum(1)),last_diag=phi,y=truth)
                    for k in (1,4,8,16,32):
                        cols[f"last_{k}"]=np.log(tails[:,-k-1])
                    assert np.isfinite(list(cols.values())).all()
                    rows.extend(dict(zip(cols,r)) for r in zip(*cols.values()))
                    if len(rows)%64==0: print("measured",len(rows),round(time.perf_counter()-t0,1))
    print("FD convergence",maxdiff)
    with OUT.open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Fisher data ready",time.perf_counter()-t0)
    return net,aux,tok


if __name__=="__main__":
    import subprocess
    import sys
    if "--timing-only" in sys.argv:
        main(timing_only=True)
        subprocess.run(["node",str(HERE/"gpt2_eval.js"),str(CACHE/"q.bin")],check=True)
        sys.exit(0)
    net,aux,tok=main()
    try:
        job=subprocess.run(["node",str(HERE/"gpt2_eval.js"),str(CACHE/"q.bin")])
        probe(net,aux,tok,HERE)
        job.check_returncode()
    finally:
        print("DATA_BEGIN",flush=True)
        for line in OUT.read_text().splitlines():print("RECORD",line)
        print("DATA_END",flush=True)
