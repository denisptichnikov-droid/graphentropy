"""Natural-direction tests. One paired panel per story, repeated donors are averaged within a story."""
from large_tensors import *
N=12
def lengths(X):return np.linalg.norm(X,axis=-1,keepdims=True)
def unit(X):return X/lengths(X)
def form(X,R):return np.sum((X@R)*X,axis=-1)
def compare(lam,E,R,u,rng,actual):
    root=np.sqrt(lam);d=len(u)
    # Row-vector form of the coordinate conversion to an orthonormal Fisher frame.
    T=E*root[None,:]
    V=rng.normal(size=(1024,d))
    isoF=form(unit(V),R);isoU=form(unit(V*root),R)
    diag=np.diag(R)
    sign=(rng.integers(0,2,size=(256,d),dtype=np.int8)*2-1)
    out=dict(isoF_pos=(isoF>0).mean(),isoU_pos=(isoU>0).mean(),isoF_med=np.median(isoF),isoU_med=np.median(isoU),
             neg_modes=np.mean(np.linalg.eigvalsh(R)<0),mineiggap=np.min(np.diff(lam)/lam[1:]))
    batch={k:unit(v@T) for k,v in actual.items()}
    Jnoise=form(batch['randomJ'],R)
    for k,X in batch.items():
        y=form(X,R)
        baseline=(X*X)@diag
        out[k]=np.mean(y)
        out[k+'_pos']=np.mean(y>0)
        out[k+'_expected']=baseline.mean()
        out[k+'_excess']=np.mean(y-baseline)
        out[k+'_vs_u']=np.mean(y[:,None]>isoU)
        out[k+'_vs_f']=np.mean(y[:,None]>isoF)
        if k not in ('randomJ',):
            s=sign if k=='grad' else sign[:64]
            signs=form((X[:,None,:]*s[None,:,:]).reshape(-1,d),R).reshape(len(X),len(s))
            out[k+'_rank']=np.mean(y[:,None]>signs)
            out[k+'_sign_pos']=np.mean(signs>0)
            out[k+'_vs_J']=np.mean(y[:,None]>Jnoise)
    return out
def one(m,W,ids,i,cond,checkpoint=None):
    rng=np.random.default_rng(954870+int(i))
    seq=ids[i].copy()
    # Restrict donor choice to the other half. Use distinct possible token replacements.
    pool=np.unique(ids[:128,-4] if i>=128 else ids[128:,-4])
    tok=rng.choice(pool[pool!=seq[-4]],N,replace=False)
    changes=np.tile(seq,(1+N,1));changes[1:,-4]=tok
    _,S=m.forward(changes);h=S[-1][0,-1];u=norm(h)
    p=softmax(W@u)
    if checkpoint is None:lam,E,R,info=tensor(W,u,block=512)
    else:
        with np.load(checkpoint) as w:
            lam,E,R=w['lam'],w['E'],w['R']
            info={k:float(w[k]) for k in ('grad','scalar','ortho','asym','cond','err')}
            np.testing.assert_allclose(w['u'],u,atol=1.e-10)
    sec=norm(S[-1][1:,-1])-u
    delta=m.emb[tok]-m.emb[seq[-4]]
    d=len(u)
    directions=np.vstack((delta,rng.normal(size=(96,d))))
    dx=np.zeros((len(directions),4,d));dx[:,0]=directions
    for l in range(m.n_layers):
        _,dx=dual(m,l,S[l][:1],dx)
    D=dx[:,-1];du=(D-np.outer(D@u,u)/d)/np.sqrt((h*h).mean()+1.e-5)
    cand={'grad':-u[None,:],'linear':du[:N],'sec':sec,'randomJ':du[N:]}
    stats=compare(lam,E,R,u,rng,cand)
    np.testing.assert_allclose(stats['grad'],info['grad'],atol=1.e-8)
    # Difference check for one true replacement direction in the continuous extension.
    eps=1.e-5
    noise=np.zeros((2,len(seq),d));noise[0,-4]=eps*delta[0];noise[1]=-noise[0]
    v=norm(m.forward(np.tile(seq,(2,1)),(0,noise))[1][-1][:,-1])
    err=np.linalg.norm((v[0]-v[1])/(2*eps)-du[0])/np.linalg.norm(du[0])
    assert err<1.e-5
    return dict(case=i,cond_name=cond,last=int(seq[-1]),H=H(p),jacerr=err,
                rms_radial_fraction=1-u@u/d,**{**info,**stats})
def run(tag):
    big=tag=='15M';m=Large() if big else Story();W=m.emb*m.final_norm
    ids=np.load(D/('contexts15.npy' if big else 'contexts.npy'))
    rows=[];tic=time.time()
    for j,i in enumerate(CASES if big else np.arange(256)):
        for cond,x in [('period',ids),('cut',ids[:,:-1])]:
            file=OUT/'operators'/f'{i}_{cond}.npz' if big else None
            if big:
                while not file.exists() or file.stat().st_size<1300000:
                    if time.time()-tic>1200:raise TimeoutError(str(file))
                    time.sleep(2.)
                time.sleep(.15)
            rows.append(one(m,W,x,i,cond,file))
        if big or j%32==31:
            table('natural_'+tag+'.csv',rows)
            print(tag,j+1,round(time.time()-tic,2),flush=True)
    table('natural_'+tag+'.csv',rows)
if __name__=='__main__':run(sys.argv[1])
