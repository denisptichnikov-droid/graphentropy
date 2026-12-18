"""Post hoc stress test. Exact scalar update when just one logit is lowered.
H_ij = 1 + x_i dot x_j after Fisher whitening; the augmented second moment is I.
"""
from run import *
def setup(W,z):
    p=prob(z);s=np.sqrt(p)
    Q,lo,cond,_=frame(s[:,None]*(W-p@W),s,'qr')
    Y=np.column_stack([s,Q])
    a=np.einsum('ij,ij->i',Y,Y)/p
    return p,s,Y,a,(Y@(Y.T@(s*a)))/s
def correction(params,j,beta,K):
    p,s,Y,a,e=params
    n,d=Y.shape;d-=1
    delta=-np.expm1(-beta)*p[j]
    scale=1-delta
    gamma=delta/(1-delta*a[j])
    h=(Y@Y[j])/(s*s[j])
    B=Y.T@(h[:,None]*Y)
    m2=Y.T@(s*h**2);m3=p@(h**3);u=p@(h*a)
    F1=3*np.sum(B*B)-u*u-2*(p*h*h)@e
    F2=2*(m2@m2-m3*u)
    row0=m3-a[j]*u
    F=gamma*F1+gamma**2*F2-2*delta*(1+gamma*a[j])**2*row0
    return .25+scale*(K-.25+F/(4*d*(d-1)))
def selftest():
    rng=np.random.default_rng(42)
    err=0
    for d in [2,3,8,36,64]:
        for n in (d+1,d+2,3*d+5,509):
            W=rng.normal(size=(n,d))
            z=rng.normal(0,1.5,n);params=setup(W,z)
            K=evaluate(W,z,z,True,'qr')[0]['K']
            for j in [0,np.argmax(z),np.argmin(z)]:
                for beta in [.6,3.,7.]:
                    K1=correction(params,j,beta,K)
                    zz=z.copy();zz[j]-=beta
                    ref=evaluate(W,zz,z,True,'qr')[0]['K']
                    err=max(err,abs(K1-ref)/(1+abs(ref)))
    print('max normalized err',err)
    assert err<2.e-7
    return err
def single(label,count=8):
    W,U,Z=data(label)
    sources=[r for p in ROOT.glob(f'results_{label}_*.csv') for r in read(p) if r['trial']=='orig' and r['K']]
    src={int(r['index']):r for r in sources}
    out=ROOT/f'single_{label}.csv';rows=[]
    for i in range(count):
        r=src[i];k=int(r['head001'])
        if len(W)-k<2:continue
        order=np.argsort(-Z[i]);w=W[order];z=Z[i,order]
        pars=setup(w,z)
        p,s,Y,a,e=pars
        leverage=(a-1)*p
        j=np.argmax(leverage[k:])+k
        diff=abs(z-z[j]);diff[:k]=np.inf;diff[j]=np.inf
        c=int(diff.argmin())
        orig=float(r['K']);rold=float(r['RH'])
        for trial,tok in [('influential',j),('match',c)]:
            zz=z.copy();zz[tok]-=7
            q=prob(zz)
            score=correction(pars,tok,7,orig)
            exact=i==0
            geo,_,_=evaluate(w,zz,z,exact,mode='qr',savedir=False)
            check=abs(geo['K']-score)/(1+abs(score)) if exact else ''
            if exact:assert check<1.e-6,check
            rows.append(dict(model=label,index=i,trial=trial,token=order[tok],rank=tok+1,
                 p=p[tok],lev=leverage[tok],TV=abs(p-q).sum()/2,K=score,baseK=orig,
                 K_rel=abs(score-orig)/max(abs(orig),1e-12),RH=geo['RH'],baseRH=rold,
                 diffRH=abs(geo['RH']-rold),check=check))
        write(rows,out)
        print(label,i,rows[-2]['K_rel'],rows[-1]['K_rel'],flush=True)
if __name__=='__main__':
    if len(sys.argv)==1: selftest()
    else:single(sys.argv[1])
