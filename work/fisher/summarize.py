from fisher import *
from scipy.stats import spearmanr,rankdata
def a(rows,k):return np.array([float(w[k]) for w in rows])
def f(rows,**kw):return [r for r in rows if all(str(v)==r[k] for k,v in kw.items())]
def summarize():
    t=load('weighted_training.csv')
    curves=[]
    for reg in ('wide','small'):
        for step in range(0,801,80):
            z=f(t,regime=reg,step=step)
            curves.append(dict(regime=reg,step=step,**{k:a(z,k).mean() for k in z[0] if k not in ('regime','seed','step')}))
    save('curves.csv',curves)
    tmp=[]
    for fname in ('temperature','calibration'):
        z=load(fname+'.csv')
        for step in (160,400,800):
            b=f(z,step=step)
            groups=[[f(b,regime=reg,seed=sd) for sd in range(101,113)] for reg in ('wide','small')]
            for k in ('H','matchedH','scal','match_scal','shell','match_shell','beta','frac_H_tangent','tangent_part'):
                w,s=np.array([[np.median(a(z,k)) for z in g] for g in groups])
                d=s-w
                lo,hi=np.percentile(np.random.default_rng(42).choice(d,size=(20000,12)).mean(1),[2.5,97.5])
                tmp.append(dict(protocol=fname,step=step,metric=k,wide=w.mean(),small=s.mean(),delta=d.mean(),lo=lo,hi=hi,positive_seeds=(d>0).sum()))
    save('confidence.csv',tmp)
    summary=[];replacement=[]
    for tag in ('260K','15M'):
        z=load('depth_'+tag+'.csv');s=load('through_'+tag+'.csv')
        n=128 if tag=='260K' else 64
        assert len(z)==len(s)==n*(5 if n==128 else 6)
        for g in f(load('graphs_'+tag+'.csv'),k=6):
            b=f(z,layer=g['layer']);c=f(s,layer=g['layer'])
            assert len(b)==len(c)==n
            keys=['old_ent','f_ent','f_share','ric_grad','condition']+(['scal_norm'] if n==128 else [])
            st={k:np.median(a(b,k)) for k in keys}
            if n==64:st['scal_norm']=''
            st.update({k:np.median(a(c,k)) for k in ('S_lens','S_true','S_path','true_rms','lens_rms','lens_to_real')})
            if int(g['layer'])==(5 if n==128 else 6):
                np.testing.assert_allclose(a(b,'f_ent'),a(c,'S_path'),atol=1.e-10)
            summary.append({**g,**st})
        cases=load('replace_'+tag+'.csv')
        rng=np.random.default_rng(3128);inds=rng.integers(0,n,(10000,n))
        y=a(cases,'kl')
        def ranks(x):
            r=rankdata(x[inds],axis=1);r-=r.mean(axis=1,keepdims=True)
            return r/np.linalg.norm(r,axis=1,keepdims=True)
        ry=ranks(y);base=(ranks(a(cases,'pred_h'))*ry).sum(1)
        for k in ('input','pred_h','q_input','observed_h','q_residual','q_logits'):
            x=a(cases,k);rho=spearmanr(x,y).statistic
            sims=(ranks(x)*ry).sum(1);lo,hi=np.percentile(sims,[2.5,97.5])
            dl,dh=np.percentile(sims-base,[2.5,97.5])
            err=np.median(abs(x/y-1)) if k.startswith('q_') else ''
            replacement.append(dict(model=tag,n=n,metric=k,rho=rho,lo=lo,hi=hi,vs_predH_lo=dl,vs_predH_hi=dh,med_abs_rel=err))
    save('layers_summary.csv',summary);save('replace_summary.csv',replacement)
    z=load('along.csv')
    assert len(z)==16*129
    assert (a(z,'scal_norm')<0).all() and (a(z,'ric_grad')>0).all()
    print('positive tangents',int((a(z,'ric_tangent')>0).sum()),len(z))
    for k in ('260K','15M'):
        x=f(summary,model=k)[-1]
        print(k,'r_eff old and new',np.exp([x['old_ent'],x['f_ent']]))
    print('predictions across both targets',len(load('predictions.csv')))
if __name__=='__main__':summarize()
