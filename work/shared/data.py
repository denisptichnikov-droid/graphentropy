"""Read the pinned text data, cache only the two required GPT-2 states."""
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request
import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"routing"))
from gpt2 import get,SHA,Net,norm,linear,softmax

REVS={
    "sst2": "00ea8ccb7a54b4e3780a3e51aa3f80361ff849c0",
    "ag_news": "ca5ba619eb034211db5f70932b6702efd21e7c73",
    "subj": "f3c1162e678417f664d76b21864fdb87b0615fcf",
    "emotion": "6c362e04d016f6b6a9377e85c3b944140f0b96c9",
    "amazon_counterfactual_en": "bb7e3bd207c48e2c4046f0c16107beda80c91342"
}
N=384
M=128
T=768
TOKEN_SHA="8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"


def source(task,split):
    url="https://huggingface.co/datasets/SetFit/"+task+"/resolve/"+REVS[task]+"/"+split+".jsonl"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url+("?download=true" if attempt==0 else ""),timeout=55) as resp:
                data=resp.read(48000001)
            assert len(data)<48000001
            rows=[json.loads(line) for line in data.splitlines() if line.strip()]
            assert rows and "text" in rows[0] and "label" in rows[0]
            print("asset",task,split,len(rows),flush=True)
            return rows,hashlib.sha256(data).hexdigest()
        except Exception as exc:
            print("retry",task,split,type(exc).__name__,getattr(exc,"code",None),flush=True)
            if attempt==2: raise RuntimeError("unavailable "+task+" "+split) from None
            time.sleep(2**attempt)


def prepare():
    tok=Tokenizer.from_file(get("tokenizer.json",4000000,TOKEN_SHA))
    assert tok.get_vocab_size()==50257
    used=set()
    out={}
    for i,task in enumerate(REVS):
        start=time.perf_counter()
        rng=np.random.default_rng(20261218+i)
        samples=[]
        digests=[]
        seconds=0.
        for split,n in [("train",N+M),("dev" if task=="sst2" else "test",T)]:
            data,digest=source(task,split)
            digests.append(digest)
            t=time.perf_counter()
            sel=[]
            for j in rng.permutation(len(data)):
                a=data[j]
                if not a["text"].strip() or str(a["label"])=="-1": continue
                ids=tuple(tok.encode(a["text"],add_special_tokens=False).ids[:47])+(50256,)
                if len(ids)<2 or ids in used: continue
                used.add(ids)
                sel.append((int(j),ids,str(a["label"])))
                if len(sel)==n: break
            if split=="train": seconds+=time.perf_counter()-t
            assert len(sel)==n or (split!="train" and len(sel)>=400), (task,split,len(sel))
            samples.extend(sel)
        labels=sorted(set(r[2] for r in samples[:N]))
        assert 1<len(labels)<=20,task
        y=np.array([labels.index(a[2]) for a in samples],dtype=int)
        idx=[a[0] for a in samples]
        meta=dict(name=task,source_sha=digests,index_sha=hashlib.sha256(
            np.asarray(idx,dtype="<i8").tobytes()).hexdigest(),encode_s=seconds,
            counts=[np.bincount(y[s],minlength=len(labels)).tolist()
                for s in (slice(0,N),slice(N,N+M),slice(N+M,None))])
        out[task]=dict(ids=[a[1] for a in samples],y=y,meta=meta)
        print("selected",task,len(y),len(labels),round(time.perf_counter()-start,2),flush=True)
    return out


class Cached(Net):
    def __init__(self):
        raw=load_file(get("model.safetensors",548105171,SHA))
        self.w={k.removeprefix("transformer."):v.astype(np.float32,copy=False)
                for k,v in raw.items() if not k.endswith(".attn.bias") and not k.endswith("masked_bias")}
        self.gamma=self.w["ln_f.weight"]
        self.beta=self.w["ln_f.bias"]
        self.cache={}
        assert self.w["wte.weight"].shape==(50257,768)

    def last(self,ids,lengths,check=False):
        x=self.w["wte.weight"][ids]+self.w["wpe.weight"][:ids.shape[1]]
        for j in range(11):
            x=self.layer(x,j).astype(np.float32,copy=False)
            self.cache.clear()
        # Last query only. Right padding cannot attend backward into the selected token.
        b,t,_=x.shape
        rows=np.arange(b)
        w=self.w
        def affine(u,k):
            return linear(u,w["h.11."+k+".weight"])+w["h.11."+k+".bias"]
        def ln(u,k):
            return norm(u)*w["h.11."+k+".weight"]+w["h.11."+k+".bias"]
        q,k,v=affine(ln(x,"ln_1"),"attn.c_attn").reshape(b,t,3,12,64).transpose(2,0,1,3,4)
        scores=np.sum(q[rows,lengths-1][:,None]*k,axis=-1)*.125
        mask=np.arange(t)[None,:]>=lengths[:,None]
        scores=np.where(mask[:,:,None],-np.inf,scores)
        att=softmax(scores.transpose(0,2,1)).transpose(0,2,1)
        mix=np.sum(att[:,:,:,None]*v,axis=1).reshape(b,768)
        a=x[rows,lengths-1]+affine(mix,"attn.c_proj")
        h=affine(ln(a,"ln_2"),"mlp.c_fc")
        g=.5*h*(1+np.tanh(np.float32(np.sqrt(2/np.pi))*h*(1+.044715*h*h)))
        y=a+affine(g,"mlp.c_proj")
        if check:
            ref=self.layer(x,11)[rows,lengths-1]
            np.testing.assert_allclose(y,ref,rtol=3e-4,atol=.002)
            self.cache.clear()
            print("max last-block error",float(np.max(np.abs(y-ref))),flush=True)
        return y,g

    def extract(self,seq):
        n=len(seq)
        h=np.empty((n,3072),np.float32)
        x=np.empty((n,768),np.float32)
        lengths=np.array(list(map(len,seq)))
        order=np.argsort(lengths,kind="stable")
        for start in range(0,n,24):
            ix=order[start:start+24]
            m=int(lengths[ix].max())
            ids=np.zeros((len(ix),m),dtype=np.int64)
            for i,j in enumerate(ix): ids[i,:lengths[j]]=seq[j]
            x[ix],h[ix]=self.last(ids,lengths[ix])
        assert np.isfinite(x).all() and np.isfinite(h).all()
        return x,h


def extract(datasets):
    net=Cached()
    net.last(np.array([[123,987,50256,0],[22,77,18,50256]]),np.array([3,4]),check=True)
    for task,d in datasets.items():
        t=time.perf_counter()
        x,h=net.extract(d["ids"][:N+M])
        d["meta"]["extract_s"]=time.perf_counter()-t
        xt,ht=net.extract(d["ids"][N+M:])
        d.update(x=np.vstack([x,xt]),h=np.vstack([h,ht]),gamma=net.gamma,beta=net.beta)
        d.pop("ids")
        print("extracted",task,round(d["meta"]["extract_s"],2),round(time.perf_counter()-t,2),flush=True)
    return datasets
