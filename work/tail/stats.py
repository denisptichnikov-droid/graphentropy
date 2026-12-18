from run import *
def med(x):return float(np.median(x))
def medianCI(x):
    rng=np.random.default_rng(1161)
    x=np.array(x)
    return list(map(float,np.percentile(np.median(x[rng.integers(len(x),size=(12000,len(x)))],axis=1),[2.5,97.5])))
def panel(lab,n=48):
    rows=[r for p in ROOT.glob(f'results_{lab}_*.csv') for r in read(p)]
    allx={(int(r['index']),r['trial']):r for r in rows}
    assert len(rows)==len(allx) and all((i,t) in allx for i in range(n) for t in ('orig','main','tiny','top','wide','rank'))
    orig='orig';summary=[]
    for trial in ['main','top','tiny','wide','rank','hard']:
        I=[i for i in range(n) if (i,trial) in allx]
        if not I:continue
        def get(a,b,j=I):return np.array([float(allx[i,a][b]) for i in j])
        h=get(trial,'head001');d=get(trial,'d')
        if trial=='main':
            assert np.allclose(get('main','TV'),get('top','TV'),atol=2e-12,rtol=0)
            assert np.all(get('main','oldlev')>=(d+1-h-get('main','mass001'))/d-1e-8)
        J=[i for i in I if allx[i,trial]['K'] and allx[i,'orig']['K'] and i<8]
        b=get(orig,'RH');r=get(trial,'RH');delta=abs(r-b)
        top=abs(get('top','RH')-b)
        a=get(orig,'K',J);k=get(trial,'K',J)
        t1=get(trial,'TV');dc=delta-top
        if trial=='main':
            # With one retained token the baseline is the identical distribution.
            dc[h==1]=0.
        def sub(x):return med(x) if len(x) else None
        fix=abs(get(trial,'Rfix')-b) if allx[I[0],trial]['Rfix'] else np.array([])
        out=dict(model=lab,trial=trial,n=len(I),d=int(d[0]),V=int(get(trial,'V')[0]),
              tv=med(t1),head=med(get(trial,'head')),peak=med(get(orig,'peak')),
              count_low=int((get(trial,'head')<=d).sum()),oldlev=med(get(trial,'oldlev')),
              newlev=med(get(trial,'newlev')),share=med(get(trial,'RHshare')),
              Hdiff=med(abs(get(trial,'H')-get(orig,'oldH'))),
              RH0=med(b),RH1=med(r),absdiff=med(delta),ci=medianCI(delta),signed=med(r-b),
              sign=int((b*r<0).sum()),pos2neg=int(((b>0)&(r<0)).sum()),
              neg2pos=int(((b<0)&(r>0)).sum()),pos0=int((b>0).sum()),pos1=int((r>0).sum()),
              excess=med(dc),excessCI=medianCI(dc),win=int((dc>0).sum()),
              equal_by_design=int(sum(h==1)) if trial=='main' else 0,
              fixed=sub(fix),angle=med(get(trial,'angle')) if len(fix) else None,
              cond0=med(get(orig,'cond')),cond1=med(get(trial,'cond')),
              condmax=max(get(trial,'cond')),ortho_max=max(get(trial,'orth')),
              errmax=max(get(trial,'gauss_err')),k_n=len(J),K0=sub(a),K1=sub(k),
              kratio=sub(abs(k/a)),ratios=list(abs(k/a)),kflip=int((a*k<0).sum()),
              klower=int((k<a).sum()),kabsrel=sub(abs((k-a)/a)),
              dd_half=[dict(n=len(x),median=med(x)) for x in (delta[::2],delta[1::2]) if len(x)],
              qs=[float(y) for y in np.quantile(delta,[.1,.9])],
              small=[int((h<=d).sum()),sub(delta[h<=d]),sub(delta[h>d])])
        summary.append(out)
    f=ROOT/f'limit_{lab}.csv'
    extra={}
    if f.exists():
        z=read(f)
        for beta in sorted(set(float(r['beta']) for r in z)):
            ss=[r for r in z if float(r['beta'])==beta]
            a=[float(r['err']) for r in ss if r['err']!='']
            extra[f'{beta:.3f}']=dict(kratio=med([float(r['ratio']) for r in ss]),
                dRH=med([float(r['absRdiff']) for r in ss]),err=med(a) if a else None,
                errmax=max(a or [None]),n=len(ss),nerr=len(a))
    single={}
    f=ROOT/f'single_{lab}.csv'
    if f.exists():
        rows=read(f)
        for k in ['influential','match']:
            sel=[r for r in rows if r['trial']==k]
            single[k]={j:med([float(r[j]) for r in sel]) for j in ('p','lev','TV','K_rel','diffRH')}
            single[k].update(n=len(sel),deltaRHmax=max(float(r['diffRH']) for r in sel),deltaKmax=max(float(r['K_rel']) for r in sel))
    return dict(main=summary,limit=extra,single=single)
if __name__=='__main__':
    data0={}
    for lab in sys.argv[1:]:
        data0[lab]=panel(lab)
        for row in data0[lab]['main']:
            print(lab,row['trial'],row['n'],*[f"{row[k]:.4g}" if row[k]!=None else '-' for k in ('tv','head','oldlev','absdiff','sign','win','fixed','k_n','kratio','kflip')])
        print(data0[lab]['limit'],data0[lab]['single'].get('influential'))
    (ROOT/'summary.json').write_text(json.dumps(data0,indent=2,allow_nan=False),'utf8')
