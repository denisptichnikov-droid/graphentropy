from fisher import *
import forecast as F
def run():
    data=load('training.csv')
    F.names.update(fs=['lf_fro','lf_top'],fe=['f_ent'],frnet=['fr_or','fr_std'],
                   scal=['scal_norm','scal_norm_iqr'],rad=['ric_grad','ric_grad_iqr'],
                   shannon=['Hmean','H_iqr'],dist=['fr_pair','edge_fr'])
    trio=['ricci','spectrum','entropy']
    groups={'history':[],'trio':trio,'simple':['simple'],'shannon':['shannon'],
        'smooth':['scal'],'radial':['rad'],'fresponse':['fs','fe'],'fr_graph':['frnet'],
        'fisher':['scal','fs','fe'],'graph_trio':['frnet','fs','fe'],'combined':trio+['scal','fs','fe'],
        'old_plus_H':trio+['shannon'],'fisher_plus_H':['scal','fs','fe','shannon'],
        'H_response':['fs','fe','shannon'],'distances':['dist'],'old_response':['spectrum','entropy'],
        'old_smooth':['scal','spectrum','entropy'],'fisher_no_ent':['scal','fs'],
        'rich':['scal','rad','frnet','fs','fe','shannon','dist']}
    F.configs={'zero':[],'step_mean':[],**{prefix+m:['history']+b for prefix in ('','centered_') for m,b in groups.items()}}
    preds=F.predict(data,'wide',True)+F.predict(data,'small',True)
    save('predictions.csv',preds)
    prev=read('disjoint_predictions.csv')
    for k in ('delta','history','trio','step_mean','centered_history','centered_trio'):
        np.testing.assert_allclose(F.values(preds,k),F.values(prev,k),atol=1.e-11,rtol=1.e-11)
    rng=np.random.default_rng(7447)
    weights=rng.multinomial(12,[1/12]*12,size=20000)/12
    res=[];diff=[];fold=[]
    for reg in ['wide','small','both']:
        for target in ['test','test_kl']:
            rows=sorted([r for r in preds if (reg=='both' or reg==r['regime']) and r['target']==target],key=lambda r:r['seed'])
            y=F.values(rows,'delta')
            byseed={}
            for m in F.configs:
                f=F.values(rows,m)
                err=abs(f-y)
                byseed[m]=err.reshape(12,-1).mean(1)
                res.append(dict(regime=reg,target=target,model=m,mae=err.mean(),rmse=np.sqrt(((f-y)**2).mean()),sign_accuracy=((np.sign(f)==np.sign(y)).mean() if m!='zero' else '')))
                for j,a in enumerate(byseed[m]):fold.append(dict(regime=reg,target=target,model=m,seed=101+j,mae=a))
            for m in F.configs:
                pre='centered_' if m.startswith('centered_') else ''
                for base in ('step_mean',*[pre+s for s in ('history','trio','fresponse','shannon','fisher','old_plus_H','simple','old_response')]):
                    if m==base:continue
                    dif=byseed[m]-byseed[base]
                    lo,hi=np.percentile(weights@dif,[2.5,97.5])
                    diff.append(dict(regime=reg,target=target,model=m,baseline=base,difference=dif.mean(),lo=lo,hi=hi,better_seeds=int((dif<0).sum()),percent_reduction=-100*dif.mean()/byseed[base].mean()))
    save('forecast.csv',res);save('deltas.csv',diff);save('folds.csv',fold)
    for m in F.configs:print(m,*[round(r['mae'],6) for r in res if r['regime']=='both' and r['model']==m])
if __name__=='__main__':run()
