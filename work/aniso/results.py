from kernel import *
def sub(z,**kw):return [r for r in z if all(str(v)==r[k] for k,v in kw.items())]
def arr(z,k):return np.array([float(w[k]) for w in z])
def stat(x,idx,med=False):
    method=np.median if med else np.mean
    v=method(x)
    a,b=np.percentile(method(x[idx],axis=1),[2.5,97.5])
    return dict(n=len(x),method='median' if med else 'mean',value=v,lo=a,hi=b)
def summary():
    rng=np.random.default_rng(3116)
    out=[];end=[];packed=[]
    for tag in ('260K','15M'):
        p=read('natural_'+tag+'.csv');n=len(p)//2
        assert n==(256 if tag=='260K' else 16)
        idx=rng.integers(n,size=(10000,n))
        y={}
        for c in ('period','cut'):
            panel=sub(p,cond_name=c)
            y[c]=panel
            for k in ('scalar','grad','grad_pos','grad_rank','grad_sign_pos','isoU_pos','isoF_pos','neg_modes',
                      'linear_rank','linear_pos','linear_vs_J','sec_rank','sec_pos','sec_vs_J','randomJ_pos','rms_radial_fraction'):
                out.append(dict(model=tag,end=c,key=k,**stat(arr(panel,k),idx,k in ('scalar','grad','rms_radial_fraction'))))
        ends=[r for i in range(0,256,16) for r in read('ends/'+tag+'_'+str(i)+'.csv')]
        assert len(ends)==768
        packed.extend(ends)
        idx=rng.integers(256,size=(10000,256));values={}
        for c in ('period','short','cut'):
            panel=sorted(sub(ends,ending=c),key=lambda r:int(r['id']))
            assert np.array_equal(arr(panel,'id'),np.arange(256))
            v=arr(panel,'RH');values[c]=v
            if c in y:
                direct=arr(y[c],'grad');check=v[arr(y[c],'case').astype(int)]
                np.testing.assert_allclose(check,direct,atol=2.e-7,rtol=2.e-7)
            for k,x,med in [('positive',(v>0)*1.,False),('RH',v,True),('H',arr(panel,'H'),True)]:
                end.append(dict(model=tag,end=c,key=k,**stat(x,idx,med)))
        for c in ('short','period'):
            for k,x,med in [('positive',(values['cut']>0)*1.-(values[c]>0),False),('RH',values['cut']-values[c],True)]:
                end.append(dict(model=tag,end='cut-'+c,key=k,**stat(x,idx,med)))
    table('directions.csv',out);table('end_summary.csv',end);table('end_all.csv',packed)
    for r in end:
        if r['key']=='positive':print(r)
    bundle=read('bundle.csv');rates=[]
    for s in sorted(set(x['s'] for x in bundle)):
        z=sub(bundle,kind='260K',s=s)
        assert len(z)==16
        pred=arr(z,'Ric');val=arr(z,'estimate')
        rates.append(dict(s=s,n=len(z),Ric=np.median(pred),recovered=np.median(val),
                      median_error=np.median(abs(pred-val)),relative=np.median(abs(pred/val-1)),
                      log_volume_per_axis=np.median(arr(z,'logrel')),
                      sign=np.sum(pred*val>0)))
    table('bundle_summary.csv',rates)
if __name__=='__main__':summary()
