"""Exploratory controls at matched forward KL and a weaker perturbation.
The head is preselected using the original distribution. Reuse earlier mild rows."""
from run import *
from scipy.optimize import brentq
def compare(label):
    W,U,Z=data(label);d=W.shape[1];V=len(W)
    cache={(int(r['index']),r['trial']):r for f in ROOT.glob(f'results_{label}_*.csv') for r in read(f)}
    out=ROOT/f'control_{label}.csv'
    old=ROOT/f'limit_{label}.csv'
    mild={int(r['index']):r for r in read(old) if np.isclose(float(r['beta']),np.log(2))} if old.exists() else {}
    rows=read(out) if out.exists() else []
    for i in range(48):
        if any(int(r['index'])==i for r in rows):continue
        k=int(cache[i,'main']['head'])
        o=np.argsort(-Z[i]);w=W[o];z=Z[i,o];p=prob(z)
        t=p[k:].sum()
        target=np.log1p(t*np.expm1(-7))+7*t
        def gap(x):
            return np.logaddexp(np.log1p(-p[0]),np.log(p[0])+x)-p[0]*x-target
        x=brentq(gap,0,20) if target>1.e-14 else 0
        base=float(cache[i,'orig']['RH'])
        for typ in ['weak','sameKL']:
            qz=z.copy()
            if typ=='weak':qz[k:]-=np.log(2)
            else:qz[0]+=x
            pp=prob(qz);kl=p@(np.log(p)-np.log(pp))
            if typ=='sameKL':assert abs(kl-target)<1.e-10
            if typ=='weak' and i in mild:rh=float(mild[i]['RH'])
            else:rh=evaluate(w,qz,z,False,savedir=False)[0]['RH']
            rows.append(dict(model=label,index=i,trial=typ,head=k,KL_main=target,KL=kl,
                             shift=x if typ=='sameKL' else -np.log(2),
                             TV=abs(pp-p).sum()/2,RH=rh,baseRH=base,diffRH=abs(rh-base),
                             main_abs=abs(float(cache[i,'main']['RH'])-base),flip=int(rh*base<0)))
        write(rows,out)
        if i%6==5: print(label,i,flush=True)
if __name__=='__main__':compare(sys.argv[1])
