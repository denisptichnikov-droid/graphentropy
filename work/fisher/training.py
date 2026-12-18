from fisher import *
from net import T,C,probe,lookup,inputs,forward
from probe import jacobian,spectral
from time import time
def train():
    cloud=inputs(probe[probe[:,T-1]==lookup[' ']],112,735)[0]
    source=inputs(probe,12,910)[0]
    hist=read('disjoint_evolution.csv')
    measures=[];local=[];tic=time()
    for r in hist:
        key={k:r[k] for k in ('seed','regime','step')}
        with np.load(C/(r['seed']+'_'+r['regime'])/(r['step']+'.npz')) as file:
            pars={k:v.astype(float) for k,v in file.items()}
        W=pars['out'].T
        h=forward(pars,cloud)[1][-1][:,-1]
        U=norm(h);P=softmax(U@W.T)
        feats=fisher_graph(h,P)
        stats=[]
        for i,(u,p) in enumerate(zip(U,P)):
            g,rr=calc(p,W,u,full=True,validate=True)
            a=dict(**key,case=i,H=H(p),**rr)
            stats.append(a);local.append(a)
        for k in ['scal_norm','ric_grad','neg_modes','gradH','condition','H','ric_min','ric_max']:
            a,b,c=quant([z[k] for z in stats])
            feats[k]=b;feats[k+'_iqr']=c-a
        feats['Hmean']=H(P).mean()
        hs=forward(pars,source)[1][-1][:,-1];raw=[];spec=[]
        for i,x in enumerate(source):
            J=jacobian(pars,x[None,:]);raw.append(spectral(J))
            h=hs[i];p=softmax(W@norm(h));g=get_g(p,W)[1]
            spec.append(response(g,h,J))
        np.testing.assert_allclose(np.mean(raw,0)[:3],[float(r[k]) for k in ('fro','smax','entropy')],atol=1.e-9)
        for k in spec[0]:feats[k]=np.mean([w[k] for w in spec])
        feats['lf_fro']=np.log(feats['f_fro']);feats['lf_top']=np.log(feats['f_top'])
        measures.append({**r,**feats})
        if len(measures)%22==0:print(r['seed'],round(time()-tic,1),flush=True)
    save('training.csv',measures);save('pointwise.csv',local)
if __name__=='__main__':train()
