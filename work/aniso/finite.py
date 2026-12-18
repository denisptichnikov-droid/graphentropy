"""Held-out finite KL on readout chords. Uses only previous local checkpoints.

Primary analysis: MAE in nats on half-chords, fourth-order controls vs
the same controls plus the directional normalized Ricci contraction.
All ordered non-self pairs within the first half fit the correction,
all within the second half score it. Contexts never cross that split.
No hyperparameter search. The other fractions and control lists are secondary.

This tests local summaries of a known affine displacement, not a way to
avoid a second transformer pass when the destination state is unknown.
"""
import os
for env in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[env]='1'
import csv, json, sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'fisher'))
from fisher import D,np,H,calc,norm,softmax
from depth import Story,kld

STEPS=(.5,.1,.25,1.)
N=128
BOOT=10000
LAMBDA=.01

def save(name,rows):
    with (OUT/('finite_'+name+'.csv')).open('w',encoding='utf8',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def panel(s,ids):
    W=s.emb*s.final_norm
    logits,states=s.forward(ids)
    U=norm(states[-1][:,-1])
    np.testing.assert_allclose(U@W.T,logits[:,-1],atol=1.e-11)
    assert np.max(np.linalg.norm(U,axis=1))<np.sqrt(s.dim)
    out={k:[] for k in ('src','dst','Q','K3','K4','length','H','peak','r','scalar')}
    labels={a:[] for a in STEPS}
    checks=[]
    for i,u in enumerate(U):
        js=np.delete(np.arange(N),i)
        delta=U[js]-u
        z=W@u
        p=softmax(z)
        g,info,ric=calc(p,W,u,return_tensor=True)
        # Whitening L L^T = g, v = L^T delta in column notation.
        V=delta@np.linalg.cholesky(g)
        sq=np.sum(V*V,axis=1)
        R=np.sum(V*(V@ric),axis=1)/sq
        x=delta@W.T
        xc=x-(x@p)[:,None]
        c2=(xc**2)@p
        c3=(xc**3)@p
        c4=(xc**4)@p-3*c2**2
        np.testing.assert_allclose(c2,sq,rtol=1.e-10,atol=1.e-13)
        assert c2.min()>1.e-12
        repeat=lambda v:np.full(N-1,v)
        for k,b in dict(src=repeat(i),dst=js,Q=c2/2,K3=c3/6,K4=c4/24,
                        length=np.linalg.norm(delta,axis=1),H=repeat(H(p)),
                        peak=repeat(p.max()),r=R,scalar=repeat(info['scal_norm'])).items():
            out[k].append(b)
        for a in STEPS:
            # One-sided KL against the distribution at the interpolated endpoint.
            actual=kld(z[None,:],(u+a*delta)@W.T)
            assert actual.min()>0
            labels[a].append(actual)
            checks.append(np.max(np.abs(actual-np.log1p(np.expm1(a*xc)@p))))
    assert max(checks)<1.e-10
    return ({k:np.concatenate(v) for k,v in out.items()},
            {a:np.concatenate(v) for a,v in labels.items()},float(max(checks)))

def features(data,a):
    q=data['Q']*a*a
    return dict(logQ=np.log(q),length=data['length']*a,H=data['H'],peak=data['peak'],
                cubic=data['K3']*a**3/q,quartic=data['K4']*a**4/q,
                ric=np.arcsinh(data['r']),scalar=np.arcsinh(data['scalar']))

def ridge(x,y,z):
    # Means, scales and coefficients estimated on the fitting split only.
    def std(x,z):
        m=x.mean(axis=0)
        sd=x.std(axis=0)
        return (x-m)/sd,(z-m)/sd
    x,z=std(x,z)
    i,j=np.triu_indices(x.shape[1])
    x,z=std(np.c_[x,x[:,i]*x[:,j]],np.c_[z,z[:,i]*z[:,j]])
    coef=np.linalg.solve(x.T@x+len(x)*LAMBDA*np.eye(x.shape[1]),x.T@(y-y.mean()))
    return y.mean()+z@coef

def predictors(train,train_y,test,a):
    x=features(train,a)
    z=features(test,a)
    q=test['Q']*a**2
    exact3=q+test['K3']*a**3
    pred=dict(Q=q,T3=exact3,T4=exact3+test['K4']*a**4)
    y=np.log(train_y[a]/(train['Q']*a**2))
    for n in (2,3,4):
        keys=['logQ','length','H','peak']+['cubic','quartic'][:n-2]
        for suffix,extra in [('',[]),('_Ric',['ric']),('_scalar',['scalar'])]:
            design=lambda t:np.column_stack([t[k] for k in keys+extra])
            value=ridge(design(x),y,design(z))
            pred['fit'+str(n)+suffix]=q*np.exp(value)
    assert np.all(np.isfinite(list(pred.values())))
    return pred

def boot(tallies,ct):
    # Same resampled counts for a given context whether source or donor.
    # Zero diagonal makes denominator n² minus count squares, excluding self-pairs.
    b=ct@(tallies+tallies.T)*.5
    return (b*ct).sum(axis=1)/(N*N-(ct*ct).sum(axis=1))

def summarize(d,pred,y,a,ct):
    rows=[];summary=[];err={}
    for name,q in pred.items():
        e=np.abs(q-y)
        m=np.zeros((N,N))
        m[d['src'],d['dst']]=e
        err[name]=m
        summary.append(dict(alpha=a,method=name,mae=e.mean(),rmse=np.sqrt(np.mean(e**2)),
                            med_abs_rel=np.median(e/y),negative=int((q<0).sum())))
    models=[('fit'+str(n)+suffix,'fit'+str(n)) for n in (2,3,4) for suffix in ('_Ric','_scalar')]
    for model,base in models+[('fit4','fit3'),('fit3','fit2'),('fit4','Q'),('T3','Q'),('T4','T3')]:
        spread=err[model]-err[base]
        val=spread.sum()/(N*(N-1))
        lo,hi=np.percentile(boot(spread,ct),[2.5,97.5])
        rows.append(dict(alpha=a,method=model,base=base,delta_MAE=val,lo=lo,hi=hi,
                         pct_improvement=-100*spread.sum()/err[base].sum(),
                         winning_sources=int((spread.sum(axis=1)<0).sum())))
    return summary,rows

def main():
    s=Story()
    ids=np.load(D/'contexts.npy',allow_pickle=False)
    assert ids.shape==(2*N,24) and len(np.unique(ids,axis=0))==len(ids)
    assert len(set(ids[:,-1]))==1
    train,train_y,check1=panel(s,ids[:N])
    test,test_y,check2=panel(s,ids[N:])
    ct=np.random.default_rng(74471).multinomial(N,np.full(N,1/N),size=BOOT).astype(float)
    stats=[];intervals=[]
    for a in STEPS:
        pred=predictors(train,train_y,test,a)
        summary,rows=summarize(test,pred,test_y[a],a,ct)
        stats.extend(summary)
        intervals.extend(rows)
        print(a,[(q['method'],round(q['mae'],7)) for q in summary],flush=True)
        if a==.5:
            print(rows[4],flush=True)
            pairs=[]
            for i,value in enumerate(test_y[a]):
                pairs.append(dict(source=N+test['src'][i],destination=N+test['dst'][i],alpha=a,
                                  KL=value,ric=test['r'][i],**{k:v[i] for k,v in pred.items()}))
            save('pairs',pairs)
    save('summary',stats)
    save('intervals',intervals)
    info=dict(model='Stories260K',train_contexts=[0,N-1],test_contexts=[N,2*N-1],
              directed_pairs_per_split=N*(N-1),bootstrap_repeats=BOOT,
              bootstrap='paired context resampling (same context counts for sources and donors), fixed fit',
              ridge_penalty_factor=LAMBDA,primary='alpha=0.5, MAE(fit4_Ric)-MAE(fit4), in nats',
              max_absolute_KL_identity_error=max(check1,check2))
    (OUT/'finite_checks.json').write_text(json.dumps(info,indent=2),encoding='utf8')
if __name__=='__main__':main()
