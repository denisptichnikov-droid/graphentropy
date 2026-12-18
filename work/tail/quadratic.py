"""Directional Ricci asymptotics. No fit to curvature values. See docs/Directional.md."""
from run import ROOT, np, read, write, data, evaluate, prob, sys
from scipy.linalg import solve_triangular
from math import log, log1p

def prediction(W,z,k):
    """Return polynomial coefficients in ascending order in log odds.
    Requires a simplex of k head rows, positive variance of head log mass,
    and k <= d. Only 2 vectors are interpolated on the head.
    """
    n,d=W.shape
    if not 2<=k<=d: raise ValueError('Need 2 <= k <= d')
    a=prob(z[:k]); b=prob(z[k:]); s=np.sqrt(b)
    ua=np.log(a); mean=a@ua; u=ua-mean; N2=a@u**2
    if N2<=1e-20: raise ValueError('Degenerate entropy gradient on head')
    Y=W[k:]-W[0]
    # QR of transposed independent head differences. First k-1 columns span
    # the affine tangent space; the rest describe missing directions.
    A,R=np.linalg.qr((W[1:k]-W[0]).T,mode='complete')
    T=R[:k-1]
    assert np.linalg.cond(T)<1e10
    head=np.column_stack([u,u*u])
    coeff=A[:,:k-1]@solve_triangular(T.T,head[1:]-head[0],lower=True)
    F=Y@coeff+head[0]
    Q,R=np.linalg.qr(s[:,None]*(Y@A[:,k-1:]))
    assert np.linalg.cond(R)<1e10
    Q=np.ascontiguousarray(Q)
    # Q = diag(s) Z where E_b zz^T=I without centering within tail.
    ell=np.einsum('ij,ij->i',Q,Q)
    rho_s=Q@(Q.T@(ell/s))
    g0=F[:,0]+(Q@(Q.T@(s*(np.log(b)-mean-F[:,0]))))/s
    g1=(Q@(Q.T@s))/s
    A0=Q.T@(Q*g0[:,None]);A1=Q.T@(Q*g1[:,None])
    rho_b=s*rho_s
    c0=(k-2)*N2+np.sum(A0*A0)-ell@(F[:,1]-N2)-rho_b@(g0*g0-F[:,1])
    c1=2*(np.sum(A0*A1)-rho_b@(g0*g1))
    c2=np.sum(A1*A1)-rho_b@(g1*g1)
    return np.array([c0,c1,c2])/(4*(d-1)*N2), N2

def poly(c,l):
    return c[0]+l*(c[1]+l*c[2])

def tests():
    rng=np.random.default_rng(8142)
    rows=[]
    for d in [2,3,7,13,22]:
        for k in sorted({2,max(d//2,2),d-1,d}-{1}):
            for rep in range(3):
                n=4*d+5; W=rng.normal(size=(n,d))
                z=W@rng.normal(size=d)/np.sqrt(d)
                z[k:]-=2
                c,_=prediction(W,z,k)
                a=prob(z[:k]);b=prob(z[k:])
                for L in [-10.,-20.,-32.]:
                    zz=np.r_[np.log(a),np.log(b)+L]
                    actual=evaluate(W,zz,z,False,'qr',False)[0]['RH']
                    approx=poly(c,L)
                    rows.append(dict(d=d,k=k,rep=rep,logodds=L,exact=actual,approx=approx,
                                     error=abs(approx-actual)/(1+abs(actual))))
    for C,ref,ref0 in [(-.5,1/(24*log(2)**2),1/12),(1,-1/(6*log(2)**2),-1/24)]:
        W=np.array([[0,0,0],[1,0,0],[12,1,0],[12,0,1],[12,C,C]],dtype=float)
        z=-log(2)*W[:,0]
        c,N=prediction(W,z,2)
        assert abs(c[2]-ref)<1e-10
        t=np.exp(-27.)
        zz=np.log(np.r_[(1-t)*np.array([.5,.5]),[t/3]*3])
        actual=evaluate(W,zz,z,False,'qr',False)[0]['RH']
        assert abs(t*actual-ref0)<1e-7
    worst={str(L):max(x['error'] for x in rows if x['logodds']==L) for L in [-10,-20,-32]}
    print(len(rows),worst,flush=True)
    assert worst['-32']<1e-4
    write(rows,ROOT/'quadratic_checks.csv')

def study(label):
    W,U,Z=data(label);d=W.shape[1]
    table=[r for p in ROOT.glob(f'results_{label}_*.csv') for r in read(p)]
    if not table:table=read(ROOT/f'external_{label}.csv')
    db={(int(r['index']),r['trial']):r for r in table}
    path=ROOT/f'quadratic_{label}.csv'
    rows=read(path) if path.exists() else []
    done=set(int(x['index']) for x in rows)
    # Fixed first 8 examples per model. Never choose by error or sign.
    for i in range(8):
        if i in done: continue
        r=db[i,'main'];k=int(r['head'])
        if not (2<=k<=d): continue
        order=np.argsort(-Z[i],kind='stable')
        z=Z[i,order];w=W[order]
        p=prob(z);tail=p[k:].sum();L=log(tail)-log1p(-tail)
        c,N=prediction(w,z,k)
        obs=float(r['RH']);orig=float(db[i,'orig']['RH'])
        pred=poly(c,L-7);pred0=poly(c,L)
        fixed=r['Rfix']
        rows.append(dict(model=label,index=i,k=k,N2=N,c0=c[0],c1=c[1],c2=c[2],logodds0=L,
                         orig=orig,RH=obs,pred=pred,fixed=fixed,pred_fixed=pred0,
                         abs_err=abs(pred-obs),err=abs(pred-obs)/(1+abs(obs)),
                         fixed_err=abs(pred0-float(fixed)) if fixed else '',
                         abs_change=abs(obs-orig),sign_agrees=int(pred*obs>0)))
        write(rows,path)
        print(label,i,k,obs,pred,rows[-1]['err'],flush=True)
    print(label,'eligible',len(rows),flush=True)

if __name__=='__main__':
    if len(sys.argv)==1: tests()
    for lab in sys.argv[1:]:study(lab)
