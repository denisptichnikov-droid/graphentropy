"""Affine invariance check on the most ill-conditioned contexts of a full panel.
Replace raw W with an orthonormal basis for its centered columns and reverse
the token order. Keep the actual logits, including any per-token biases.
"""
from run import ROOT,read,write,np,data,sys,prob,tail_len,evaluate

def verify(lab):
    src=ROOT/f'external_{lab}.csv'
    raw=read(src) if src.exists() else [r for f in ROOT.glob(f'results_{lab}_*.csv') for r in read(f)]
    W,U,Z=data(lab)
    q,r=np.linalg.qr(W-W.mean(axis=0))
    assert np.linalg.cond(r)<1e10
    q=np.ascontiguousarray(q);del W
    rows=[]
    for trial in ['orig','main']:
        B=[r for r in raw if r['trial']==trial]
        assert len(B)==48
        rec=max(B,key=lambda r:float(r['cond']))
        i=int(rec['index'])
        order=np.argsort(-Z[i],kind='stable')[::-1]
        z=Z[i,order].copy()
        if trial=='main':
            k=int(rec['head'])
            assert k==len(z)-tail_len(prob(z[::-1]),1.e-3)
            z[:len(z)-k]-=7
        check=evaluate(q[order],z,z,False,'chol',False)[0]
        base=float(rec['RH'])
        err=abs(base-check['RH'])/(1+abs(base))
        assert err<1.e-6,(lab,i,err)
        rows.append(dict(model=lab,index=i,trial=trial,old_cond=rec['cond'],
            new_cond=check['cond'],old_RH=base,new_RH=check['RH'],normalized_error=err))
        print(lab,i,trial,err,flush=True)
    write(rows,ROOT/f'reframe_{lab}.csv')
if __name__=='__main__':
    for label in sys.argv[1:]:verify(label)
