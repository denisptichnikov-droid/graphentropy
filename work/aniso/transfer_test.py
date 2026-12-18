from kernel import *
import forecast as F
def old():
    idx=lambda r:(r['regime'],r['seed'],r['step'])
    stages={idx(r):r for r in read('tstage_seeds.csv') if r['panel']=='all' and r['regime']!='small_cal'}
    data=[]
    for r in F.read('disjoint_evolution.csv'):
        z=stages[idx(r)]
        data.append(dict(**r,size=33461 if r['regime']=='wide' else 192,H48=z['H'],rank=z['grad_vs_sign'],rad=z['grad'],scalar=z['scalar']))
    return sorted(data,key=lambda x:(int(x['seed']),x['regime'],int(x['step'])))
def feature(rows,names):
    def val(k):return np.array([float(w[k]) for w in rows]).reshape(-1,11)
    assert (val('step')==np.arange(0,801,80)).all()
    out=[]
    for k in names:
        if k=='size':
            out.append(np.log(val('size')[:,1:-1]));continue
        x=val(k)
        out.extend([x[:,1:-1],np.diff(x,axis=1)[:,:-1]])
    return np.stack(out,axis=-1)
def run():
    train=old();test=[w for sd in range(501,509) for w in read(f'runs_{sd}.csv')]
    assert len(test)==352 and len(train)==264
    b=['train','val','val_kl']
    groups={'history':b,'historyRank':b+['rank'],'histH':b+['H48'],'histHRank':b+['H48','rank'],
           'base':b+['H48','size'],'rank':b+['H48','size','rank'],'rad':b+['H48','size','rad'],
           'scalar':b+['H48','size','scalar'],'baseSize':b+['size'],'rankSize':b+['size','rank']}
    rows=[];diff=[];metrics=[]
    for target in ['test','test_kl']:
        delta=lambda z,k:np.diff(F.values(z,k).reshape(-1,11),axis=1)[:,1:]
        y=delta(train,'cal_'+target);truth=delta(test,target)
        averages=y.mean(0)
        estimates={}
        for name,keys in groups.items():
            X=feature(train,keys);Z=feature(test,keys)
            centered=X.mean(0)
            a=(X-centered).reshape(-1,X.shape[-1]);c=(Z-centered).reshape(-1,Z.shape[-1])
            estimates[name]=averages+F.fit(a,(y-averages).ravel(),c).reshape(-1,9)
        for j in range(len(truth)):
            for t in range(9):
                r=test[j*11+t+1]
                rows.append(dict(target=target,seed=r['seed'],size=r['size'],step=r['step'],actual=truth[j,t],
                                **{k:v[j,t] for k,v in estimates.items()}))
        rng=np.random.default_rng(9453)
        reps=rng.multinomial(8,[1/8]*8,20000)/8
        for size in ('all',384,768,1536,3072):
            mask=np.array([size=='all' or int(r['size'])==size for r in test[::11]])
            scores={}
            for name,v in estimates.items():
                err=abs(v[mask]-truth[mask]);scores[name]=err.reshape(8,-1).mean(1)
                metrics.append(dict(target=target,size=size,method=name,mae=err.mean(),rmse=np.sqrt(np.mean(err**2))))
            for candidate,base in [('rank','base'),('rad','base'),('scalar','base'),('historyRank','history'),
                                   ('histHRank','histH'),('rankSize','baseSize'),('base','history')]:
                dif=scores[candidate]-scores[base];lo,hi=np.percentile(reps@dif,[2.5,97.5])
                diff.append(dict(target=target,size=size,candidate=candidate,base=base,delta=dif.mean(),
                    gain=-100*dif.mean()/scores[base].mean(),lo=lo,hi=hi,wins=np.sum(dif<0)))
    table('transfer_predictions.csv',rows);table('transfer_deltas.csv',diff);table('transfer_metrics.csv',metrics)
    for r in diff:
        if r['candidate']=='rank':print(r)
if __name__=='__main__':run()
