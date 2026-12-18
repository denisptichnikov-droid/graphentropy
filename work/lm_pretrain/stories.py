"""Local float64 inference for Karpathy's stories260K checkpoint (legacy llama2.c).
The six saved residual states are embedding output and post-block states 1..5.
Only NumPy and Python's standard library are required. No model code is loaded.
"""
from pathlib import Path
import struct
import numpy as np
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
DIGESTS = {
    "stories260K.bin": "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
    "tok512.bin": "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312",
}

def read(name):
    data = (ROOT / name).read_bytes()
    if sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError(f"Bad digest for {name}")
    return data

def rms(x, gain):
    return x * (1.0 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1.e-5)) * gain

class Story:
    bos, eos = 1, 2

    def __init__(self):
        raw = read("stories260K.bin")
        d,h,l,a,b,v,t = struct.unpack_from("<7i",raw,0)
        if (d,h,l,a,b,v,t) != (64,172,5,8,4,512,512):
            raise ValueError("Unexpected checkpoint header")
        self.dim,self.hidden_dim,self.n_layers,self.n_heads,self.n_kv_heads,self.vocab_size,self.max_seq_len=d,h,l,a,b,v,t
        self.head_dim=hd=d//a
        weights=np.frombuffer(raw, dtype="<f4", offset=28).astype(np.float64)
        at=0
        def take(*shape):
            nonlocal at
            n=int(np.prod(shape))
            at+=n
            return weights[at-n:at].reshape(shape)
        self.emb=take(v,d)
        self.att_norm=take(l,d)
        self.wq=take(l,d,d)
        self.wk=take(l,b*hd,d)
        self.wv=take(l,b*hd,d)
        self.wo=take(l,d,d)
        self.ff_norm=take(l,d)
        self.w1=take(l,h,d)
        self.w2=take(l,d,h)
        self.w3=take(l,h,d)
        self.final_norm=take(d)
        self.n_parameters=at
        if at+t*hd != len(weights) or not np.isfinite(weights).all():
            raise ValueError("Corrupt checkpoint")
        # Last 4096 values are legacy positional tables. Recompute phases at float64.
        phase=np.arange(t)[:,None]*(10000.**(-np.arange(0,hd,2)/hd))[None,:]
        self.cos=np.cos(phase)
        self.sin=np.sin(phase)
        self.mask=np.triu(np.ones((t,t),dtype=bool),k=1)
        data=read("tok512.bin")
        at=4
        self.vocab=[]; self.scores=[]
        for _ in range(v):
            score,n=struct.unpack_from("<fi",data,at)
            at+=8
            self.vocab.append(data[at:at+n]); self.scores.append(score)
            at+=n
        if at!=len(data):
            raise ValueError("Corrupt tokenizer")
        self.lookup={s:i for i,s in enumerate(self.vocab) if i>=259}

    def encode(self,text,bos=True,eos=False):
        # llama2.c BPE: prepend one space to a nonempty prompt, then merge
        # the highest-scoring pair. Ties resolve left to right.
        ids=[]
        if text:
            for c in " "+text:
                b=c.encode("utf8")
                if b in self.lookup: ids.append(self.lookup[b])
                else: ids.extend(3+i for i in b)
        while len(ids)>1:
            best=-np.inf
            at=None
            for i,(l,r) in enumerate(zip(ids,ids[1:])):
                code=self.lookup.get(self.vocab[l]+self.vocab[r])
                if code is not None and self.scores[code]>best:
                    best=self.scores[code]; at=i; joined=code
            if at is None:break
            ids[at:at+2]=[joined]
        return ([self.bos] if bos else []) + ids + ([self.eos] if eos else [])

    def decode(self,ids):
        ids=[int(t) for t in ids]
        if any(t<0 or t>=self.vocab_size for t in ids):
            raise ValueError("Invalid token")
        data=b''.join(bytes([t-3]) if 3<=t<259 else self.vocab[t] for t in ids if t not in (self.bos,self.eos))
        if ids and ids[0]==self.bos and data.startswith(b" "):data=data[1:]
        return data.decode('utf8',errors='replace')

    def _rope(self,x):
        T=x.shape[1]; c=self.cos[:T,None,:]; s=self.sin[:T,None,:]
        y=np.empty_like(x)
        y[...,0::2]=x[...,0::2]*c-x[...,1::2]*s
        y[...,1::2]=x[...,0::2]*s+x[...,1::2]*c
        return y

    def block(self,x,i):
        B,T,D=x.shape
        y=rms(x,self.att_norm[i])
        q=self._rope((y@self.wq[i].T).reshape(B,T,8,8)).transpose(0,2,1,3)
        k=self._rope((y@self.wk[i].T).reshape(B,T,4,8)).transpose(0,2,1,3)
        v=(y@self.wv[i].T).reshape(B,T,4,8).transpose(0,2,1,3)
        att=(q@np.repeat(k,2,axis=1).swapaxes(-2,-1))/np.sqrt(8.)
        att=np.where(self.mask[:T,:T],-np.inf,att)
        att=np.exp(att-att.max(-1,keepdims=True))
        att/=att.sum(-1,keepdims=True)
        a=(att@np.repeat(v,2,axis=1)).transpose(0,2,1,3).reshape(B,T,D)
        x=x+a@self.wo[i].T
        y=rms(x,self.ff_norm[i])
        gate=y@self.w1[i].T
        return x+((gate/(1.0+np.exp(-gate)))*(y@self.w3[i].T))@self.w2[i].T

    def readout(self,x):
        return rms(x,self.final_norm)@self.emb.T

    def forward(self,ids,inject=None):
        ids=np.asarray(ids)
        if ids.ndim!=2 or ids.dtype.kind not in 'iu' or not (1<=ids.shape[1]<=self.max_seq_len):
            raise ValueError("Expected integer [batch, length] with 1 <= length <= 512")
        if np.any((ids<0)|(ids>=self.vocab_size)):
            raise ValueError("Invalid token")
        layer,delta=(-1,None) if inject is None else inject
        if inject is not None and (layer not in range(6) or np.shape(delta)!=(*ids.shape,64)):
            raise ValueError("inject must be (0..5, delta[B,T,64])")
        x=self.emb[ids]
        states=[]
        for i in range(6):
            if i==layer:x=x+np.asarray(delta,dtype=np.float64)
            states.append(x)
            if i<5:x=self.block(x,i)
        return self.readout(x),states

    def greedy(self,text="",steps=24):
        ids=self.encode(text)
        for _ in range(steps):
            z,_=self.forward([ids])
            token=int(z[0,-1].argmax())
            if token in (self.bos,self.eos):break
            ids.append(token)
        return self.decode(ids)
