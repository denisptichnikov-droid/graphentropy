"""Control confidence on the same contexts across matched initializations.
No token labels. Only the readout changes. Compare curvatures before/after
per-context temperature matching. Also restrict to a constant-norm shell.
"""
from fisher import *
from net import T,C,probe,lookup,inputs,forward
from time import time
def shell(W,u,p):
    d=len(u)
    x,g=get_g(p,W)
    L=np.linalg.cholesky(g)
    R=solve_triangular(L,np.eye(d),lower=True)
    A=x@R.T
    B=A@A.T
    M=B**2*p[:,None]*p[None,:]
    ric=(A.T@(M@A)-A.T@((p*(B@(p*np.diag(B))))[:,None]*A))*.25
    # Unit normal of the level set f=||u||²/2, in the Fisher orthonormal frame.
    n=R@u;den=np.linalg.norm(n);n/=den
    proj=np.eye(d)-np.outer(n,n)
    # Hess_g f/||grad f||, restricted to tangent directions.
    II=proj@((R@R.T)/den-.5*A.T@((p*(A@n))[:,None]*A))@proj
    tang=np.trace(ric)-2*n@ric@n
    sc=(tang+np.trace(II)**2-np.sum(II**2))/((d-1)*(d-2))
    entdir=L.T@u
    return dict(scal=np.trace(ric)/(d*(d-1)),shell=sc,
                tangent_part=tang/((d-1)*(d-2)),frac_H_tangent=1-(entdir@n)**2/(entdir@entdir))
def run():
    cloud=inputs(probe[probe[:,T-1]==lookup[' ']],112,735)[0]
    rows=[];tic=time()
    for sd in range(101,113):
        for step in (0,160,400,800):
            models=[]
            for reg in ('wide','small'):
                with np.load(C/f'{sd}_{reg}'/f'{step}.npz') as raw:
                    pars={k:v.astype(float) for k,v in raw.items()}
                h=forward(pars,cloud)[1][-1][:,-1]
                W=pars['out'].T
                U=norm(h);Z=U@W.T;P=softmax(Z)
                models.append((reg,U,W,Z,P))
            target=np.maximum(*[H(q[-1]) for q in models])
            for reg,U,W,Z,P in models:
                lo=np.zeros((len(U),1));hi=np.ones_like(lo)
                for _ in range(42):
                    mid=(lo+hi)*.5
                    hot=(H(softmax(mid*Z))>target)[:,None]
                    lo=np.where(hot,mid,lo);hi=np.where(hot,hi,mid)
                beta=(lo+hi)*.5
                beta[H(P)>=target]=1
                Q=softmax(Z*beta)
                np.testing.assert_allclose(H(Q),target,atol=1.e-10,rtol=0.)
                for i,(u,p,q,b) in enumerate(zip(U,P,Q,beta[:,0])):
                    before=shell(W,u,p)
                    after=shell(W,b*u,q) if b<1 else before
                    rows.append(dict(seed=sd,regime=reg,step=step,case=i,beta=b,H=H(p),matchedH=H(q),
                                     **before,**{'match_'+k:v for k,v in after.items()}))
        print(sd,round(time()-tic,1),flush=True)
    save('temperature.csv',rows)
if __name__=='__main__':run()
