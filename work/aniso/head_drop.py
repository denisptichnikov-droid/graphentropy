"""Static local vocabulary restriction. Keep u, W and the selected logits fixed.
Use python -B aniso/head_drop.py after unpacking the local experiment.
"""
from head_null import D, OUT, np, norm, Story, softmax, ricci, H, csv, json
from time import perf_counter

SEED=31648
REPS=3
NBOOT=10000

def save(label,rows):
    with open(OUT/('head_drop_'+label+'.csv'),'w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def geometry(W,p,z,validate):
    # QR of [sqrt(p), sqrt(p)W] produces a Fisher-orthonormal score frame.
    # No ridge, smoothing or change of u. We omit curvature if rank deficient.
    k,d=W.shape
    s=np.sqrt(p)[:,None]
    X=s*(W-p@W)
    sv=np.linalg.svd(X,compute_uv=False)
    rank=int(np.sum(sv>sv[0]*max(k,d)*np.finfo(float).eps))
    if rank<d:
        return dict(rank=rank,condition_g='',K='',R_H='',positive_modes='',gauss_err='',err_Q='')
    codim=k-d-1
    complete=codim<=16 or validate
    Q,_=np.linalg.qr(np.column_stack([s,X]),mode='complete' if complete else 'reduced')
    U=Q[:,1:d+1]
    y=s.ravel()*(z-p@z)
    v=U.T@y;v/=np.linalg.norm(v)
    err_Q=np.linalg.norm(U@(U.T@y)-y)/np.linalg.norm(y)
    assert err_Q<1.e-7
    # In a low-codimension simplex use the Gauss equation with an explicit
    # sphere-normal basis. At codimension 0 intrinsic Ricci/(d-1)=I/4 exactly.
    R=None;err=''
    if complete and (codim<=16 or validate):
        ns=Q[:,d+1:]
        R=np.eye(d)*.25
        for t in ns.T:
            B=U.T@((t/s.ravel())[:,None]*U)
            R+=(np.trace(B)*B-B@B)/(4*(d-1))
    if R is None or validate or codim<=16:
        C=ricci(U/s,p)
        if R is not None:
            err=np.linalg.norm(C-R)/(1+np.linalg.norm(R))
            assert err<1.e-5,(k,err)
        else:R=C
    return dict(rank=rank,condition_g=(sv[0]/sv[-1])**2,K=np.trace(R)/d,R_H=v@R@v,
                positive_modes=np.mean(np.linalg.eigvalsh(R)>0),gauss_err=err,err_Q=err_Q)

def case(U,W,i):
    u=U[i];z=W@u;p=softmax(z);order=np.argsort(-p,kind='stable')
    n=len(p);h=H(p)
    # TV(p,p conditioned on S) equals total removed mass exactly.
    def trial(ix,condition,kid,rep=0):
        q=softmax(z[ix]);qfull=np.zeros_like(p);qfull[ix]=q
        tv=abs(qfull-p).sum()/2
        np.testing.assert_allclose(tv,1-p[ix].sum(),atol=1.e-12,rtol=0.)
        js=H((p+qfull)*.5)-.5*(h+H(q))
        res=geometry(W[ix],q,z[ix],validate=(i==0 and rep==0))
        return dict(case=i,condition=condition,rule=kid,rep=rep,kept=len(ix),tv=tv,js=max(0.,js),
                    delta_H=H(q)-h,H=H(q),**res)
    baseline=trial(np.arange(n),'full','all')
    yield baseline
    nt=int((p>=1.e-6).sum())
    core=n-int(np.floor(.85*n))
    rng=np.random.default_rng(np.random.SeedSequence([SEED,i]))
    # Keep top 77 tokens in every random control. If fewer than 77 tokens
    # are kept under the target rule, such a matched random control is impossible.
    for k in (384,256,128,96,80,72,66,65,'p1e-6'):
        nk=nt if k=='p1e-6' else k
        yield trial(order[:nk],'threshold' if k=='p1e-6' else 'top',k)
        if k in (384,256,128,'p1e-6') and nk>=core:
            for j in range(REPS):
                ix=np.r_[order[:core],rng.choice(order[core:],size=nk-core,replace=False)]
                yield trial(ix,'random_bottom85',k,j)

def summarize(rows):
    groups={}
    for r in rows:groups.setdefault((r['condition'],r['rule']),{}).setdefault(r['case'],[]).append(r)
    results=[];summary=[]
    base=groups['full','all']
    for (cond,rule),cases in groups.items():
        local=[]
        for i,rs in cases.items():
            n=len(rs)
            line=dict(case=i,condition=cond,rule=rule,kept=rs[0]['kept'],rank=rs[0]['rank'],reps=n)
            for k in ('tv','js','delta_H','K','R_H','positive_modes','condition_g'):
                vals=[r[k] for r in rs if r[k]!='']
                line[k]=float(np.median(vals)) if vals else ''
            line['delta_K']=line['K']-base[i][0]['K'] if line['K']!='' else ''
            line['delta_R']=line['R_H']-base[i][0]['R_H'] if line['R_H']!='' else ''
            local.append(line)
        results.extend(local)
        z=[r for r in local if r['K']!='']
        agg=dict(condition=cond,rule=rule,n=len(local),rank64=len(z),condition_max=max([r['condition_g'] for r in z],default=''),
                 positive_K=sum(r['K']>0 for r in z),positive_R_H=sum(r['R_H']>0 for r in z),
                 split=sum(r['R_H']>0>r['K'] for r in z))
        for key in ('kept','tv','delta_H','js','K','R_H','delta_K','delta_R','positive_modes'):
            x=np.array([r[key] for r in local if r[key]!=''])
            if len(x):
                agg[key]=np.median(x)
                ids=np.random.default_rng(SEED+1).integers(len(x),size=(NBOOT,len(x)))
                agg[key+'_lo'],agg[key+'_hi']=np.percentile(np.median(x[ids],axis=1),[2.5,97.5])
            else:agg[key]=agg[key+'_lo']=agg[key+'_hi']=''
        summary.append(agg)
        print(cond,rule,*[round(float(agg[k]),7) for k in ('n','rank64','positive_K','positive_R_H','tv','delta_H','K','R_H')])
    return results,summary

def main():
    s=Story();W=s.emb*s.final_norm
    ids=np.load(D/'contexts.npy')
    h=s.forward(ids)[1][-1][:,-1]
    U=norm(h)
    rows=[];t=perf_counter()
    for i in range(len(ids)):
        rows.extend(case(U,W,i))
        if (i+1)%64==0:print('Computed',i+1,round(perf_counter()-t,1),flush=True)
    save('raw',rows)
    results,summary=summarize(rows)
    save('contexts',results);save('summary',summary)
    checks=dict(seed=SEED,random_reps=REPS,bootstrap=NBOOT,max_err_Q=max(r['err_Q'] for r in rows if r['err_Q']!=''),
        max_err_cumulant_vs_gauss=max(r['gauss_err'] for r in rows if r['gauss_err']!=''),
        note='Same u and original head, fixed support near each point, no differentiation through selection. '
             'After selecting the support, probabilities are renormalized. TV is removed mass. '
             'Median of contextwise medians, bootstrap entire contexts. K and R_H only for 64-dimensional regular cases. '
             'random_bottom85 keeps top 77 tokens, removes the requested count uniformly from the remaining 435. '
             'No equal-count random control possible when fewer than 77 tokens are kept. K at 65 is exact by the sphere formula.')
    (OUT/'head_drop_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
if __name__=='__main__':main()
