"""Only untouched logits and W enter this prediction. No intervention tables are read."""
from quadratic import prediction,poly
from run import ROOT, np, data, prob, tail_len, write, read
import sys
from math import log,log1p

def forecast(label='110M',count=8):
    W,U,Z=data(label)
    V,d=W.shape
    if not 1<=count<=len(Z): raise ValueError('Invalid context count')
    out=ROOT/(f'forecast_{label}.csv' if count==8 else f'forecast_{label}_{count}.csv')
    rows=read(out) if out.exists() else []
    initial=ROOT/f'forecast_{label}.csv'
    if not rows and count>8 and initial.exists():
        rows=read(initial)
    done=set(int(r['index']) for r in rows)
    for i in range(count):
        if i in done: continue
        order=np.argsort(-Z[i],kind='stable')
        z=Z[i,order];p=prob(z)
        k=V-tail_len(p,.001)
        if not (2<=k<=d):continue
        L=log(p[k:].sum())-log1p(-p[k:].sum())
        c,N=prediction(W[order],z,k)
        rows.append(dict(model=label,index=i,k=k,N2=N,c0=c[0],c1=c[1],c2=c[2],
                    logodds0=L,pred=poly(c,L-7),pred_fixed=poly(c,L)))
        write(rows,out)
        print(label,i,k,rows[-1]['pred'],flush=True)
if __name__=='__main__':forecast(*sys.argv[1:2],*[int(q) for q in sys.argv[2:]])
