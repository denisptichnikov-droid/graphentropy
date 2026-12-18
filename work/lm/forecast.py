from net import D,np,read,write
from collections import defaultdict
def values(rows,key):return np.array([float(r[key]) for r in rows])
names={'history':['train','val','val_kl'],'simple':['pr','clustering','degree_cv'],'ricci':['or_mean','or_std'],'spectrum':['lfro','lsmax'],'entropy':['entropy']}
configs={'zero':[], 'step_mean':[], 'history':['history'], 'simple':['history','simple'],
         'ricci':['history','ricci'],'spectrum':['history','spectrum'],'entropy':['history','entropy'],
         'response':['history','spectrum','entropy'],'trio':['history','ricci','spectrum','entropy'],
         'all':list(names),'geometry_only':['ricci','spectrum','entropy'],
         'centered_history':['history'],'centered_trio':['history','ricci','spectrum','entropy'],
         'centered_all':list(names),'centered_simple':['history','simple']}
def fit(X,y,Z):
    mean=X.mean(0);sd=X.std(0)
    sd=np.where(sd>1.e-10,sd,1.)
    a=(X-mean)/sd;b=(Z-mean)/sd
    beta=np.linalg.solve(a.T@a+.1*len(X)*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return y.mean()+b@beta
def predict(z,regime,disjoint=False):
    a=sorted([r for r in z if r['regime']==regime],key=lambda r:(int(r['seed']),int(r['step'])))
    assert len(a)==132
    for r in a:r.update(lfro=np.log(float(r['fro'])),lsmax=np.log(float(r['smax'])))
    array=lambda k:values(a,k).reshape(12,11)
    times=array('step')[:,1:-1]
    sel=np.arange(12)
    out=[]
    for target in ['test','test_kl']:
        delta=np.diff(array(target),axis=1)[:,1:]
        labels=np.diff(array('cal_'+target),axis=1)[:,1:] if disjoint else delta
        methods={}
        for m,blocks in configs.items():
            features=[times,np.log(times)]
            for block in blocks:
                for k in names[block]:features.extend([array(k)[:,1:-1],np.diff(array(k),axis=1)[:,:-1]])
            data=np.stack(features,axis=2)
            result=[]
            for j in sel:
                X=data[sel!=j];Y=labels[sel!=j];Z=data[j]
                assert len(X)==11
                if m=='zero':hat=np.zeros_like(Y[0])
                elif m=='step_mean':hat=Y.mean(0)
                elif m.startswith('centered_'):
                    mx=X.mean(0);my=Y.mean(0)
                    hat=my+fit((X-mx).reshape(-1,X.shape[-1]),(Y-my).ravel(),Z-mx)
                else:hat=fit(X.reshape(-1,X.shape[-1]),Y.ravel(),Z)
                result.append(hat)
            methods[m]=np.array(result)
        for j in sel:
            for t in range(9):
                out.append(dict(regime=regime,seed=101+j,step=int(times[j,t]),target=target,delta=delta[j,t],**{m:arr[j,t] for m,arr in methods.items()}))
    return out
def analyze(disjoint=False):
    pre='disjoint_' if disjoint else ''
    z=read(pre+'evolution.csv')
    preds=predict(z,'wide',disjoint)+predict(z,'small',disjoint)
    write(pre+'predictions.csv',preds)
    results=[];diff=[]
    rng=np.random.default_rng(7447)
    weights=rng.multinomial(12,[1/12]*12,size=6000)/12
    for reg in ['wide','small','both']:
        for target in ['test','test_kl']:
            rows=sorted([r for r in preds if (reg=='both' or reg==r['regime']) and r['target']==target],key=lambda r:r['seed'])
            y=values(rows,'delta')
            byseed={}
            for m in configs:
                f=values(rows,m)
                err=abs(f-y)
                byseed[m]=err.reshape(12,-1).mean(1)
                results.append(dict(regime=reg,target=target,model=m,mae=err.mean(),rmse=np.sqrt(((f-y)**2).mean()),sign_accuracy=((np.sign(f)==np.sign(y)).mean() if m!='zero' else '')))
            for m,base in [('trio','history'),('trio','response'),('trio','simple'),('trio','step_mean'),('all','simple'),('centered_trio','centered_history'),('centered_trio','step_mean'),('centered_all','centered_simple')]:
                dif=byseed[m]-byseed[base]
                lo,hi=np.percentile(weights@dif,[2.5,97.5])
                diff.append(dict(regime=reg,target=target,model=m,baseline=base,difference=dif.mean(),lo=lo,hi=hi,better_seeds=int((dif<0).sum()),percent_reduction=-100*dif.mean()/byseed[base].mean()))
            print(reg,target,' '.join(m+' %.5f'%byseed[m].mean() for m in ['step_mean','history','simple','response','trio','centered_history','centered_trio']))
    write(pre+'forecast.csv',results);write(pre+'differences.csv',diff)
    if disjoint:return
    sums=[]
    for reg in ['wide','small']:
        for step in range(0,801,80):
            w=[r for r in z if r['regime']==reg and int(r['step'])==step]
            assert len(w)==12
            sums.append(dict(regime=reg,step=step,**{k:values(w,k).mean() for k in w[0] if k not in ['regime','step','seed']}))
    write('mean_curves.csv',sums)
if __name__=='__main__':analyze()
