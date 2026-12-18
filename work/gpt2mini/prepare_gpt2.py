"""Reproduce the local GPT-2 int8 auxiliary control, without executing any repository code.
Usage: python -B prepare_gpt2.py [--fetch] [--check-data] [--probe] [--samples 48]
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key]='1'

import argparse, base64, hashlib, json, math, re, sys, time, unicodedata, zlib
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
SOURCE=ROOT.parent/'lm_data'/'stories_validation.jsonl'
REV='cc124cd4c4ca2452cbe25f8f77c6d0471897d68b'
URL='https://raw.githubusercontent.com/magni-hq/readme-lm/'+REV+'/gpt2/'
MANIFEST='950f4fb03dea06e934fc3c1a67b18ddd1083b495'
INPUT_HASH='5213e1040428f2043ec704e6e4e3eb3bac69ee67e04774a9db20e8d9b2ef573b'
D=768
N=50257
FENCE=bytes([96,96,96])
EXPECTED=json.loads((ROOT/'files.json').read_text('utf-8')) if (ROOT/'files.json').is_file() else {}
seen={}
def check(ok, *info):
    if not ok:
        raise ValueError(info)
def sha256(data): return hashlib.sha256(data).hexdigest()
def gitsha(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode('ascii')+data).hexdigest()

def origin(kind,index):
    return f'{kind}/part-{index:04d}.md' if kind!='manifest' else 'manifest.md'
def source_file(remote, fetch):
    path=DATA/remote.replace('/','_')
    packed=path.with_suffix('.txt')
    source_sha=None
    if path.is_file():
        raw=path.read_bytes()
    elif packed.is_file() and remote.startswith('weights/'):
        index=int(path.stem.split('-')[-1])
        checksum,row=packed.read_bytes().splitlines()
        source_sha=checksum.decode('ascii')
        check(0<len(row)<=440000,remote)
        line=f'# GPT-2 small (124M) int8 weights shard {index+1}/339\n\nBase64 of a zlib stream; shards concatenate in order.\n\n'.encode('ascii')
        raw=line+FENCE+b'\n'+b'\n'.join(row[q:q+120] for q in range(0,len(row),120))+b'\n'+FENCE+b'\n'
    elif fetch:
        from urllib.request import urlopen
        check(remote in EXPECTED,'Only fetch files having a pinned reference checksum',remote)
        DATA.mkdir(exist_ok=True)
        with urlopen(URL+remote,timeout=60) as h:
            raw=h.read(500001)
        check(len(raw)<500001 and sha256(raw)==EXPECTED[remote]['sha256'],remote)
        path.write_bytes(raw)
    else:
        raise FileNotFoundError(str(path))
    meta=dict(sha256=sha256(raw),git_sha1=gitsha(raw))
    if source_sha:check(meta['git_sha1']==source_sha,remote,'git sha')
    if EXPECTED:check(EXPECTED.get(remote)==meta,remote,'checksum')
    seen[remote]=meta
    return raw

def manifest(fetch):
    raw=source_file('manifest.md',fetch)
    check(gitsha(raw)==MANIFEST,'manifest digest')
    m=json.loads(raw.split(FENCE+b'json\n')[1].split(FENCE)[0])
    check(m['weights_shards']==339 and m['tokenizer_shards']==2 and len(m['tensors'])==148,'manifest structure')
    return m['tensors']

def inflate(kind, count, limit, fetch=False):
    chunks=bytearray()
    alg=zlib.decompressobj()
    for i in range(count):
        raw=source_file(origin(kind,i),fetch)
        fields=raw.split(FENCE+b'\n')
        check(len(fields)==3 and fields[2]==b'',kind,i,'malformed shard')
        encoded=fields[1].replace(b'\n',b'')
        check(0<len(encoded)<=440000 and (i+1==count or len(encoded)==440000),kind,i)
        chunks+=alg.decompress(base64.b64decode(encoded,validate=True),limit+1-len(chunks))
        check(len(chunks)<=limit and not alg.unconsumed_tail and not alg.unused_data,kind,i,'size')
    check(alg.eof,kind,'incomplete zlib stream')
    return chunks

class Text:
    def __init__(self,fetch=False):
        data=inflate('tokenizer',2,3_000_000,fetch)
        self.sha=sha256(data)
        t=json.loads(data)
        self.v=t['vocab']
        check(len(self.v)==N and len(t['merges'])==50000,'GPT-2 vocabulary')
        self.pair={tuple(s.split(' ')):r for r,s in enumerate(t['merges'])}
        self.sym={i:c for c,i in self.v.items()}
        check(set(self.sym)==set(range(N)), 'vocab counts')
        safe={*range(33,127),*range(161,173),*range(174,256)}
        self.mapper={i:chr(i) for i in safe}
        self.mapper.update({x:chr(256+k) for k,x in enumerate(sorted(set(range(256))-safe))})
        self.rev={v:k for k,v in self.mapper.items()}
        self.memo={}
    def word(self,token):
        if token not in self.memo:
            pieces=[self.mapper[x] for x in token.encode('utf-8')]
            while len(pieces)>1:
                cand=[(self.pair.get(ab,50000),ab) for ab in zip(pieces,pieces[1:])]
                r,ab=min(cand)
                if r==50000:break
                seq=[];at=0
                while at<len(pieces):
                    if tuple(pieces[at:at+2])==ab:
                        seq.append(''.join(ab));at+=2
                    else:
                        seq.append(pieces[at]);at+=1
                pieces=seq
            self.memo[token]=[self.v[z] for z in pieces]
        return self.memo[token]
    def encode(self,txt):
        # Standard GPT-2 pretokenization. Specialize Unicode L/N to this exact input alphabet.
        letters=''.join(sorted(x for x in set(txt) if unicodedata.category(x).startswith('L')))
        nums=''.join(sorted(x for x in set(txt) if unicodedata.category(x).startswith('N')))
        ls=re.escape(letters or 'a');ns=re.escape(nums or '0')
        patt=rf"'(?:s|t|re|ve|m|ll|d)| ?[{ls}]+| ?[{ns}]+| ?[^\s{ls}{ns}]+|\s+(?!\S)|\s+"
        tokens=re.findall(patt,txt)
        check(''.join(tokens)==txt,'pretokenization incomplete')
        return [i for t in tokens for i in self.word(t)]
    def decode(self,ids):
        return bytes(self.rev[c] for t in ids for c in self.sym[t]).decode('utf-8',errors='replace')

def tensors(spec,fetch):
    n=sum(t['nbytes'] for t in spec)
    check(n<126_000_000)
    buf=inflate('weights',339,n,fetch)
    check(len(buf)==n,'wrong length')
    params={}
    pos=0
    for t in spec:
        shape=tuple(t['shape'])
        size=math.prod(shape)
        end=pos+t['nbytes']
        axis=t['q']
        if axis is None:
            check(end-pos==4*size)
            a=np.frombuffer(buf,dtype='<f4',count=size,offset=pos).reshape(shape).astype(float)
        else:
            check(axis in (0,1) and len(shape)==2)
            scales=shape[1-axis]
            check(end-pos==size+scales*2)
            arr=np.frombuffer(buf,dtype=np.int8,count=size,offset=pos).reshape(shape)
            factor=np.frombuffer(buf,dtype='<f2',count=scales,offset=pos+size).astype(float)
            a=arr*np.expand_dims(factor,axis)
        check(np.isfinite(a).all(),t['name'])
        params[t['name']]=a
        pos=end
    check(pos==n)
    return params,sha256(buf)

def center(x):
    r=x-x.mean(axis=-1,keepdims=True)
    return r/np.sqrt(np.mean(r*r,axis=-1,keepdims=True)+1e-5)
def network(P, ids):
    batch,length=ids.shape
    x=P['wte'][ids]+P['wpe'][:length]
    forbidden=np.triu(np.ones((length,length),bool),k=1)
    for layer in range(12):
        prefix=f'h.{layer}.'
        def norm(y,key):
            return center(y)*P[prefix+key+'.g']+P[prefix+key+'.b']
        def affine(h,key):
            return (h.reshape(-1,h.shape[-1])@P[prefix+key+'.w']+P[prefix+key+'.b']).reshape(batch,length,-1)
        packed=affine(norm(x,'ln1'),'attn').reshape(batch,length,3,12,64)
        q,k,v=packed.transpose(2,0,3,1,4)
        scores=(q@k.swapaxes(-1,-2))*.125
        scores[...,forbidden]=-np.inf
        alpha=np.exp(scores-scores.max(axis=-1,keepdims=True))
        alpha/=alpha.sum(axis=-1,keepdims=True)
        att=(alpha@v).transpose(0,2,1,3)
        x+=affine(att.reshape(batch,length,D),'proj')
        h=affine(norm(x,'ln2'),'fc')
        x+=affine(.5*h*(1+np.tanh(np.sqrt(2/np.pi)*h*(1+.044715*h*h))),'mp')
    return center(x[:,-1])

def sequential(P, ids):
    # Independent single-sequence decoder. No attention masks are used.
    keys=np.empty((12,len(ids),12,64))
    values=np.empty_like(keys)
    for index,tok in enumerate(ids):
        x=P['wte'][tok]+P['wpe'][index]
        for j in range(12):
            def par(k):return P[f'h.{j}.'+k]
            z=(x-x.mean())/np.sqrt(x.var()+1e-5)
            y=(z*par('ln1.g')+par('ln1.b'))@par('attn.w')+par('attn.b')
            q,keys[j,index],values[j,index]=y.reshape(3,12,64)
            a=np.einsum('hd,lhd->lh',q,keys[j,:index+1])/8
            a=np.exp(a-a.max(axis=0))
            mix=np.einsum('lh,lhd->hd',a/a.sum(axis=0),values[j,:index+1])
            x=x+mix.ravel()@par('proj.w')+par('proj.b')
            z=(x-x.mean())/np.sqrt(x.var()+1e-5)
            h=(z*par('ln2.g')+par('ln2.b'))@par('fc.w')+par('fc.b')
            f=h*.5*(1+np.tanh(.7978845608028654*(h+.044715*h**3)))
            x=x+f@par('mp.w')+par('mp.b')
    z=(x-x.mean())/np.sqrt(x.var()+1e-5)
    return P['wte']@(z*P['lnf.g']+P['lnf.b'])

def frame(d=D):
    # A Householder reflector maps the last standard basis vector to the normal.
    normal=np.full(d,1/math.sqrt(d))
    u=normal.copy()
    u[-1]-=1
    B=(np.eye(d)-2*np.outer(u,u)/(u@u))[:,:-1]
    check(abs(B.T@B-np.eye(d-1)).max()<1e-12 and abs(normal@B).max()<1e-12,'orthogonality')
    return B

def inputs(tok,n):
    raw=SOURCE.read_bytes()
    check(sha256(raw)==INPUT_HASH,'Unexpected input file')
    records=[json.loads(line)['text'] for line in raw.splitlines()[:n]]
    check(len(records)==n and n>=1)
    ids=[]
    for txt in records:
        full=tok.encode(txt)
        check(len(full)>=25 and tok.decode(full)==txt,'BPE roundtrip')
        ids.append(full[:25])
    check(tok.encode('Hello, world!')==[15496,11,995,0] and tok.encode('Hello world')==[15496,995],'tokenizer test')
    x=np.asarray(ids,dtype=np.int64)
    return x[:,:-1],x[:,-1]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true',help='Retrieve missing public Markdown shards using the pinned SHA256 list.')
    parser.add_argument('--check-data',action='store_true',help='Verify all shards without running inference.')
    parser.add_argument('--probe',action='store_true',help='Require only tokenizer, manifest, and the sample texts.')
    parser.add_argument('--samples',type=int,default=48)
    opts=parser.parse_args()
    t=time.monotonic()
    spec=manifest(opts.fetch)
    tok=Text(opts.fetch)
    ids,y=inputs(tok,opts.samples)
    print('Tokenizer SHA-256',tok.sha, 'input shape',ids.shape,'example',ids[0].tolist(),flush=True)
    if opts.probe:
        available=0
        for i in range(339):
            try:source_file(origin('weights',i),False);available+=1
            except FileNotFoundError:pass
        print('Verified local shards:',available)
        return
    P,whash=tensors(spec,opts.fetch)
    if not EXPECTED:
        (ROOT/'files.json').write_text(json.dumps(seen,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    npar=sum(v.size for v in P.values())
    check(npar==124439808,'number of weights',npar)
    print(f'Loaded {npar} parameters. Weights SHA-256 {whash}',flush=True)
    if opts.check_data:return
    B=frame()
    states=network(P,ids)
    baseline=(states*P['lnf.g']+P['lnf.b'])@P['wte'].T
    seqerr=float(np.max(np.abs(baseline[0]-sequential(P,ids[0]))))
    W=(P['wte']*P['lnf.g'])@B
    U=states@B
    bias=P['wte']@P['lnf.b']
    projected=U@W.T+bias
    err=float(np.max(np.abs(projected-baseline)))
    check(seqerr<1e-8 and err<1e-8,seqerr,err)
    # Strict equality of the projected logits up to rounding is tested above.
    # Preserve the direct logits separately from their projected reconstruction.
    probs=np.exp(baseline-baseline.max(axis=1,keepdims=True))
    probs/=probs.sum(axis=1,keepdims=True)
    ix=np.arange(len(y))
    nll=float(-np.log(probs[ix,y]).mean())
    acc=float(np.mean(baseline.argmax(axis=1)==y))
    out=ROOT/'pair.npz'
    np.savez(out,W=W,U=U,Z=baseline,bias=bias,ids=ix,context=ids,target=y)
    info=dict(origin=URL,revision=REV,input_sha256=INPUT_HASH,weights_sha256=whash,
              tokenizer_sha256=tok.sha,num_parameters=npar,hidden=D,dimension=D-1,vocab=N,
              samples=len(y),length=ids.shape[1],projection_max_error=err,causal_max_error=seqerr,
              nll_nats=nll,top1=acc,median_nll_nats=float(np.median(-np.log(probs[ix,y]))),
              top5=[tok.decode([j]) for j in np.argsort(-probs[0])[:5]],
              shapes={k:list(a.shape) for k,a in dict(W=W,U=U,Z=baseline,bias=bias).items()},
              seconds=round(time.monotonic()-t,3),numpy=np.__version__,python=sys.version.split()[0])
    with out.open('rb') as f:info['npz_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    report=json.dumps(info,indent=2)
    (ROOT/'inference.json').write_text(report+'\n',encoding='utf-8')
    print(report)
if __name__=='__main__':main()
