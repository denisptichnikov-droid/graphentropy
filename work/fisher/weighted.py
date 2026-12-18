"""Exploratory directional Ricci statistic weighted by perturbation energy."""
from fisher import *
from net import C,inputs,probe,forward
from probe import jacobian
import forecast as F
def run():
    data=load('training.csv');rows=[]
    source=inputs(probe,12,910)[0]
    for r in data:
        with np.load(C/(r['seed']+'_'+r['regime'])/(r['step']+'.npz')) as file:
            pars={k:v.astype(float) for k,v in file.items()}
        W=pars['out'].T
        hs=forward(pars,source)[1][-1][:,-1];d=W.shape[1]
        point=[]
        for i,x in enumerate(source):
            h=hs[i];u=norm(h);p=softmax(W@u)
            g,rr,R=calc(p,W,u,return_tensor=True)
            L=np.linalg.cholesky(g)
            U=(np.eye(d)-np.outer(u,u)/d)/np.sqrt((h*h).mean()+1.e-5)
            A=L.T@U
            B=A@jacobian(pars,x[None,:])
            def wric(M):
                T=M@M.T
                return np.sum(T*R)/np.trace(T)
            val=dict(scalar12=rr['scal_norm'],input_ric=wric(B),hidden_ric=wric(A))
            point.append(val)
            rows.append(dict(seed=r['seed'],regime=r['regime'],step=r['step'],case=i,**val))
        for k in point[0]:
            a,b,c=quant([j[k] for j in point]);r[k]=b;r[k+'_iqr']=c-a
    save('weighted_points.csv',rows)
    save('weighted_training.csv',data)
    F.names.update(fs=['lf_fro','lf_top','f_ent'],sc=['scal_norm','scal_norm_iqr'])
    groups={'fisher':['sc','fs'],'fresponse':['fs'],'history':[]}
    for k in point[0]:
        F.names[k]=[k,k+'_iqr']
        groups[k]=[k,'fs']
    F.configs={prefix+m:['history']+b for prefix in ('','centered_') for m,b in groups.items()}
    predictions=F.predict(data,'wide',True)+F.predict(data,'small',True)
    save('weighted_predictions.csv',predictions)
    res=[]
    for target in ['test','test_kl']:
        rows=sorted([r for r in predictions if r['target']==target],key=lambda r:r['seed'])
        y=F.values(rows,'delta')
        for m in F.configs:
            base=('centered_' if m.startswith('centered_') else '')+'fresponse'
            err=abs(F.values(rows,m)-y)
            diff=(err-abs(F.values(rows,base)-y)).reshape(12,-1).mean(1)
            lo,hi=np.percentile(np.random.default_rng(7447).choice(diff,(20000,12)).mean(1),[2.5,97.5])
            res.append(dict(target=target,model=m,mae=err.mean(),base=base,diff=diff.mean(),lo=lo,hi=hi))
    save('weighted_forecast.csv',res)
if __name__=='__main__':run()
