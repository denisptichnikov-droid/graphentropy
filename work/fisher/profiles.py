from fisher import *
from large import Story,Large,jac
from probe import spectral
from time import time
def run(big):
    tag='15M' if big else '260K'
    s=Large() if big else Story()
    ids=np.load(D/('contexts15.npy' if big else 'contexts.npy'))[:128]
    W=s.emb*s.final_norm
    z,hist=s.forward(ids)
    old=read('response15.csv' if big else 'stories_response.csv')
    ctrl=read('control15.csv' if big else 'control.csv')
    start=time()
    n=64 if big else 128
    states=np.stack([m[:,-1].copy() for m in hist[1:]],0)
    del hist
    P=[softmax(norm(h)@W.T) for h in states]
    np.testing.assert_allclose(softmax(z[:,-1]),P[-1],atol=2.e-12)
    edges=[]
    for l,h in enumerate(states):
        for k in (4,6,10):
            base=ollivier(_unit_sample_public(h,k))[2].mean()
            if k==6:
                original=next(r for r in ctrl if r['panel']==('period15' if big else 'period') and int(r['layer'])==l+1 and r['ctrl']=='0')
                np.testing.assert_allclose(base,float(original['or_mean']),atol=1.e-10)
            edges.append(dict(model=tag,layer=l+1,k=k,old_or=base,entropy_p=H(P[l]).mean(),
                              **fisher_graph(h,P[l],k)))
    save('graphs_'+tag+'.csv',edges)
    rows=[]
    for i,seq in enumerate(ids[:n]):
        J=jac(s,seq)
        for l,h in enumerate(states[:,i]):
            p=P[l][i]
            g,rr=calc(p,W,norm(h),full=not big,validate=True)
            st=spectral(J[l])
            base=old[i*s.n_layers+l]
            assert int(base['case'])==i and int(base['layer'])==l+1
            np.testing.assert_allclose(st[2],float(base['entropy']),atol=1.e-5)
            rows.append(dict(model=tag,case=i,layer=l+1,H=H(p),old_ent=st[2],old_top=(st[1]/st[0])**2,
                             **rr,**response(g,h,J[l])))
        if (i+1)%8==0:
            print(tag,i+1,round(time()-start,1),flush=True);save('depth_'+tag+'.csv',rows)
    save('depth_'+tag+'.csv',rows)
from cloud import _unit_sample
def _unit_sample_public(h,k):return _unit_sample(h,k)[1]
if __name__=='__main__':run(sys.argv[1]=='15M')
