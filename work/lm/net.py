"""Small decoder-only transformer in NumPy. No downloaded executable code."""
import os
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[t]='1'
from pathlib import Path
import numpy as np
import sys,time,csv,json
D=Path(__file__).resolve().parent
C=D/'states'
text=(D.parent/'lm_data'/'input.txt').read_text('utf8')
alphabet=sorted(set(text));lookup={s:i for i,s in enumerate(alphabet)}
data=np.array([lookup[c] for c in text],dtype=np.int32)
V=len(alphabet); H=4; d=32; L=3; T=24; B=12
ATT=np.triu(np.ones((T,T),bool),1)
def write(fn,rows):
    with open(D/fn,'w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def read(fn):
    with open(D/fn,encoding='utf8') as f:return list(csv.DictReader(f))
def init(seed,dtype='float32'):
    r=np.random.default_rng(seed)
    def w(m,n,s=1.):return (r.normal(size=(m,n))*(s/np.sqrt(m))).astype(dtype)
    p={'tok':w(V,d,1.3),'pos':w(T,d,.42),'out':w(d,V,.55)}
    for j in range(L):
        p.update({f'q{j}':w(d,d*3,.65),f'o{j}':w(d,d,.42),f'a{j}':w(d,3*d,.8),f'b{j}':w(3*d,d,.5)})
    return p
def norm(x):return x*(np.mean(x*x,-1,keepdims=True)+1.e-5)**-.5
def norm_grad(x,g):
    r=(np.mean(x*x,-1,keepdims=True)+1.e-5)**-.5;t=x*r
    return (g-t*np.mean(g*t,-1,keepdims=True))*r
def softmax(x):
    z=np.exp(x-x.max(-1,keepdims=True));return z/z.sum(-1,keepdims=True)
def trans(x):return x.swapaxes(-2,-1)
def heads(x):
    b,t,_=x.shape
    return x.reshape(b,t,H,d//H).transpose(0,2,1,3)
def join(x):return x.transpose(0,2,1,3).reshape(x.shape[0],x.shape[2],d)
def forward(p,ids,inject=None):
    t=ids.shape[1];x=p['tok'][ids]+p['pos'][:t]
    if inject is not None and inject[0]==0:x=x+inject[1]
    memory=[];states=[x]
    for j in range(L):
        u=norm(x)
        q,k,v=map(heads,np.split(u@p[f'q{j}'],3,-1))
        att=softmax(np.where(ATT[:t,:t],-np.inf,(q@trans(k))*(d//H)**-.5))
        z=join(att@v)
        y=x+z@p[f'o{j}']
        h=norm(y)
        f=h@p[f'a{j}'];s=1/(1+np.exp(-f));a=f*s
        memory.append((x,u,q,k,v,att,z,y,h,f,s,a))
        x=y+a@p[f'b{j}']
        if inject is not None and inject[0]==j+1:x=x+inject[1]
        states.append(x)
    return norm(x)@p['out'],states,memory
def prod(x,g):
    return x.reshape(-1,x.shape[-1]).T@g.reshape(-1,g.shape[-1])
def backblock(p,j,cache,g,r=None):
    x,u,q,k,v,att,z,y,h,f,s,a=cache
    df=(g@p[f'b{j}'].T)*(s+f*s*(1-s))
    gy=g+norm_grad(y,df@p[f'a{j}'].T)
    gz=heads(gy@p[f'o{j}'].T)
    da=gz@trans(v)
    ds=(att*(da-(att*da).sum(-1,keepdims=True)))*(d//H)**-.5
    dqkv=np.concatenate([join(ds@k),join(trans(ds)@q),join(trans(att)@gz)],axis=-1)
    if r is not None:
        r[f'b{j}']=prod(a,g);r[f'a{j}']=prod(h,df);r[f'o{j}']=prod(z,gy);r[f'q{j}']=prod(u,dqkv)
    return gy+norm_grad(x,dqkv@p[f'q{j}'].T)
def nll(logits,ys):
    prob=softmax(logits)
    return float(-np.log(np.take_along_axis(prob,ys[...,None],-1)).mean())
def trainstep(p,x,ys):
    logits,states,memory=forward(p,x)
    probs=softmax(logits)
    a=np.arange(ys.size)
    view=probs.reshape(-1,V)
    loss=-np.log(view[a,ys.ravel()]).mean()
    view[a,ys.ravel()]-=1
    probs/=ys.size
    r={'out':prod(norm(states[-1]),probs)}
    g=norm_grad(states[-1],probs@p['out'].T)
    for j in reversed(range(L)):g=backblock(p,j,memory[j],g,r)
    r['tok']=np.zeros_like(p['tok']);np.add.at(r['tok'],x.ravel(),g.reshape(-1,d))
    r['pos']=g.sum(0)
    return loss,r,g
def windows(x):
    x=x[:len(x)//(T+1)*(T+1)]
    return x.reshape(-1,T+1)
# Disjoint ranges, equal-size training schedule across two data regimes
n=len(data)
train=windows(data[:int(n*.75)])
probe=windows(data[int(n*.75):int(n*.83)])
valid=windows(data[int(n*.83):int(n*.90)])
test=windows(data[int(n*.90):])
def subset(which):
    return train if which=='wide' else train[np.random.default_rng(411).choice(len(train),192,replace=False)]
def inputs(a,n,seed):
    r=np.random.default_rng(seed);batch=a[r.choice(len(a),n,False)]
    return batch[:,:T],batch[:,1:]
def run(seed,regime,steps,interval):
    rng=np.random.default_rng(seed+80000)
    p=init(seed);m={k:np.zeros_like(p[k]) for k in p};v={k:u.copy() for k,u in m.items()}
    pool=subset(regime)
    save=C/f'{seed}_{regime}';save.mkdir(exist_ok=True,parents=True)
    t0=time.time();losses=[]
    for i in range(steps+1):
        if i%interval==0:
            np.savez(save/f'{i}.npz',**p)
            if losses and (i==steps or i%(5*interval)==0):
                print(seed,regime,i,round(float(np.mean(losses[-interval:])),4),round(time.time()-t0,1),flush=True)
        if i==steps:break
        z=pool[rng.integers(len(pool),size=B)]
        loss,gr,_=trainstep(p,z[:,:-1],z[:,1:]);losses.append(loss)
        lr=.003*min((i+1)/25,1.)
        for k in p:
            g=gr[k];m[k]=.9*m[k]+.1*g;v[k]=.98*v[k]+.02*g*g
            p[k]-=lr*((m[k]/(1-.9**(i+1)))/(np.sqrt(v[k]/(1-.98**(i+1)))+1e-8)+.02*p[k])
    assert np.isfinite(losses).all()
def verify():
    r=np.random.default_rng(320)
    p=init(2,'float64')
    x,y=inputs(test,3,452)
    loss,rp,g=trainstep(p,x,y)
    assert abs(loss-nll(forward(p,x)[0],y))<1e-12
    errors=[]
    for k in p:
        z=r.normal(size=p[k].shape)
        h=1e-6
        vals=[nll(forward({**p,k:p[k]+sign*h*z},x)[0],y) for sign in [1,-1]]
        errors.append(abs((vals[0]-vals[1])/(2*h)-np.sum(rp[k]*z)))
    assert max(errors)<1e-6
    t=x.copy();t[:,8:]=0
    assert np.max(abs(forward(p,x)[0][:,:8]-forward(p,t)[0][:,:8]))<1e-12
    print('gradient check',max(errors),'n_params',sum(a.size for a in p.values()),len(train),len(probe),len(valid),len(test))
if __name__=='__main__':
    verify()
    for sd in map(int,sys.argv[1:]):
        for regime in ('wide','small'):run(sd,regime,800,80)
