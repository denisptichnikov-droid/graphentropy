"""Aggregate committed tables from the rare-token study without downloading weights.
Example: python -B work/tail/comparison.py
"""
from pathlib import Path
import numpy as np
import csv, json,sys
ROOT=Path(__file__).resolve().parent
ALL=('260K','15M','42M','110M','Smol','GPT2')
def read(p):
    with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(path)
def median(x):
    return float(np.median(x)) if len(x) else None
def ci(x):
    rng=np.random.default_rng(1161)
    return list(map(float,np.percentile(np.median(x[rng.integers(len(x),size=(12000,len(x)))],axis=1),[2.5,97.5])))
def effect(v,b):
    e=abs(v-b)
    return dict(n=len(v),abs=median(e),ci=ci(e),mean=float(np.mean(e)),signed=median(v-b),
        sign=int(sum(v*b<0)),p2n=int(sum((b>0)&(v<0))),n2p=int(sum((b<0)&(v>0))),
        stable_flips=int(sum((v*b<0)&(np.minimum(abs(b),abs(v))>1.e-4))))
def scalars(t):
    x=np.array([float(i['K1'])/float(i['K0']) for i in t])
    return dict(n=len(t),ratio=median(abs(x)),ratios=list(map(float,abs(x))),flips=int(sum(x<0)))
def collect(lab):
    ext=lab in ('Smol','GPT2')
    raw=read(ROOT/f'external_{lab}.csv') if ext else [
        r for f in ROOT.glob(f'results_{lab}_*.csv') for r in read(f)]
    dct={(int(r['index']),r['trial']):r for r in raw}
    assert len(dct)==len(raw) and {i for i,t in dct}==set(range(48))
    if not ext:
        controls=read(ROOT/f'control_{lab}.csv')
        assert len(controls)==len({(r['index'],r['trial']) for r in controls})==96
        dct.update({(int(r['index']),r['trial']):r for r in controls})
    def a(tr,field='RH',ids=range(48)):
        return np.array([float(dct[i,tr][field]) for i in ids])
    b=a('orig');q=a('main');c=a('top');w=a('weak')
    tv=a('main','TV');k=a('main','head');d=int(a('main','d')[0])
    mass=a('main','mass' if ext else 'mass001')
    lev=a('main','oldlev')
    assert np.max(abs(a('top','TV')-tv))<1e-10
    assert np.max(mass)<=.00100000001 and np.all(mass>0)
    assert np.allclose(mass-mass*np.exp(-7)/(1+mass*np.expm1(-7)),tv,atol=2e-12,rtol=0)
    assert np.all((lev+1e-7)>=(d+1-k-mass)/d)
    assert np.all(np.isfinite([b,q,c,w]))
    assert np.max(a('main','gauss_err'))<1e-6
    den=k<=d
    delta=abs(q-b);gap=delta-abs(c-b)
    tied=k==1
    assert np.allclose(q[tied],c[tied],rtol=1.e-6,atol=1.e-6)
    gap[tied]=0.
    s=dict(model=lab,d=d,median_head=median(k),rank_short=int(sum(den)),
        lever=median(lev),tv=median(tv),H=median(a('orig','H')),main=effect(q,b),top=effect(c,b),
        weak=effect(w,b),stronger=int(sum(gap>0)),equal_by_design=int(sum(tied)),
        nontrivial_flips=int(sum((b*q<0)&~tied)),nontrivial_top_flips=int(sum((b*c<0)&~tied)),
        nontrivial_delta=median(delta[~tied]),paired_gap=median(gap),paired_ci=ci(gap),
        low_delta=median(delta[den]),large_delta=median(delta[~den]),
        max_check=float(max(a('main','gauss_err'))))
    if not ext:
        assert max(abs(a('sameKL','KL')-a('sameKL','KL_main')))<1e-9
        s.update(fixed=effect(a('main','Rfix'),b),kl=effect(a('sameKL'),b),
                 tiny=effect(a('tiny'),b),wide=effect(a('wide'),b))
        single=read(ROOT/f'single_{lab}.csv')
        for variant in ['influential','match']:
            sel=[x for x in single if x['trial']==variant]
            s[variant]=dict(n=len(sel),K_rel=median([float(r['K_rel']) for r in sel]),
                         RH_abs=median([float(r['diffRH']) for r in sel]))
    else:
        s['half']=effect(a('half_rank',ids=range(8)),b[:8])
        s['half_tv']=median(a('half_rank','TV',range(8)))
    rr=[dict(index=i,K0=dct[i,'orig']['K'],K1=dct[i,'main']['K'],group='low' if den[i] else 'full')
        for i in range(48 if ext else 8) if dct[i,'orig']['K'] and dct[i,'main']['K']]
    if not ext:
        assert len(rr)==8
        s['first8']=scalars(rr)
        rr=read(ROOT/f'support_{lab}.csv')
    for group in ('low','full'):
        s[group]=scalars([r for r in rr if r['group']==group])
    rows=[dict(model=lab,index=i,d=d,k=int(k[i]),ratio=k[i]/d,H=a('orig','H')[i],
          peak=a('orig','peak')[i],mass=mass[i],leverage=lev[i],cond=a('orig','cond')[i],lmin=a('orig','lmin')[i],
          TV=tv[i],before=b[i],main=q[i],weak=w[i],top=c[i],fixed='' if ext else a('main','Rfix')[i],
          delta=delta[i],change=int(q[i]*b[i]<0)) for i in range(48)]
    return s,rows

def predictability(rows):
    """Exploratory within-model CV, six contiguous held-out sets of eight contexts.
    Regress log10 of absolute RH change, with ridge penalty 1 in standardized units.
    """
    def v(k):return np.array([float(r[k]) for r in rows])
    y=np.log10(v('delta')+1.e-6)
    simple=[v('H'),np.log(1-v('peak')),np.log(v('mass'))]
    count=simple+[np.log(v('ratio'))]
    designs=dict(prob=simple,count=count,plus_leverage=count+[v('leverage')],
                 plus_spectrum=count+[v('leverage'),np.log(v('cond')),np.log(v('lmin'))])
    ans={}
    for name,features in designs.items():
        X=np.array(features).T;pred=np.empty(len(y))
        for fold in range(6):
            test=np.arange(len(y))//8==fold
            xt=X[~test];yt=y[~test]
            Z=(X-xt.mean(0))/np.maximum(xt.std(0),1e-10)
            A=Z[~test]
            weight=np.linalg.solve(A.T@A+np.eye(len(features)),A.T@(yt-yt.mean()))
            pred[test]=yt.mean()+Z[test]@weight
        ans[name]=float(np.mean(abs(y-pred)))
        for r,vv in zip(rows,pred):r['cv_'+name]=vv
    return ans
def forecast_score(fx,rows):
    selected=[]
    for f in fx:
        x=rows[int(f['index'])]
        assert x['k']==int(f['k'])
        actual=x['main'];pred=float(f['pred']);old=x['before']
        selected.append(dict(model=x['model'],index=x['index'],k=x['k'],pred=pred,actual=actual,
            abs_err=abs(actual-pred),abs_change=abs(actual-old),
            sign=int(pred*actual>0),correct_change=int(((pred-old)*(actual-old))>0),
            fixed_err=abs(x['fixed']-float(f['pred_fixed'])) if x['fixed']!='' else ''))
    assert len(selected)==len(set(x['index'] for x in selected))
    if not selected:return None,[]
    s=dict(n=len(selected),sign=sum(x['sign'] for x in selected),
        positive=sum(int(x['actual']>0) for x in selected),
        change=sum(x['correct_change'] for x in selected),
        med_error=median([x['abs_err'] for x in selected]),
        mean_error=float(np.mean([x['abs_err'] for x in selected])),
        max_error=max(x['abs_err'] for x in selected),
        med_change=median([x['abs_change'] for x in selected]),
        fixed_err=median([x['fixed_err'] for x in selected if x['fixed_err']!='']))
    return s,selected

def doses(lab,fx):
    a={int(r['index']):r for r in fx}
    out=[]
    for r in read(ROOT/f'limit_{lab}.csv'):
        i=int(r['index'])
        if i not in a:continue
        f=a[i];beta=float(r['beta'])
        L=float(f['logodds0'])-beta
        pred=sum(float(f['c'+str(j)])*L**j for j in range(3))
        y=float(r['RH'])
        out.append(dict(model=lab,index=i,beta=beta,actual=y,pred=pred,abs_err=abs(y-pred)))
    assert len(out)==4*len(fx)
    return out

def build(labels):
    out={};pairs=[];predictions=[];dose_rows=[]
    for lab in labels:
        result,rows=collect(lab)
        result['cv']=predictability(rows)
        f=ROOT/f'quadratic_{lab}.csv'
        if lab=='110M': f=ROOT/'forecast_110M.csv'
        if f.exists():
            result['forecast'],one=forecast_score(read(f),rows)
            predictions.extend(one)
            if lab not in ('Smol','GPT2'):
                dose_rows.extend(doses(lab,read(f)))
        if lab=='110M':
            f=ROOT/'forecast_110M_48.csv'
            if f.exists():
                fx=read(f)
                assert [int(r['index']) for r in fx]==[r['index'] for r in rows if 2<=r['k']<=r['d']]
                result['extension'],one=forecast_score([r for r in fx if int(r['index'])>=8],rows)
                predictions.extend(one)
        print(lab,'median',result['main']['abs'],'flips',result['main']['sign'],'wins',result['stronger'],flush=True)
        out[lab]=result
        pairs+=rows
    write(ROOT/'pairs.csv',pairs)
    if predictions:write(ROOT/'prediction_checks.csv',predictions)
    if dose_rows:write(ROOT/'prediction_doses.csv',dose_rows)
    leaders=ROOT/'one_leader.csv'
    if leaders.exists():
        for r in read(leaders):
            if r['model'] not in out:continue
            x=next(x for x in pairs if x['model']==r['model'] and x['index']==int(r['index']))
            assert x['k']==1
            out[x['model']]['singleton']=dict(index=x['index'],RH=x['main'],
                predicted=float(r['pred']),top=x['top'],base=x['before'],
                fixed=x['fixed'],pred_fixed=float(r['pred_fixed']))
    (ROOT/'comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf8')
    return out
if __name__=='__main__':build(sys.argv[1:] or ALL)
