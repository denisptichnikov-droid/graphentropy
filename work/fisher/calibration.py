"""Temperature controls on held-out contexts and numerical checks of the shell geometry."""
from temperature import *
from scipy.optimize import brentq
from scipy.linalg import null_space
def check_shell(W,u,p):
    # Independent trace of Gauss curvature from 2 sqrt(p) in Euclidean space.
    # Tangent vectors T satisfy u.T T=0, T.T g T=I. Along the shell chart,
    # d²u_ij = -u (T.T T)_ij / ||u||² at chart origin.
    d=len(u)
    x,g=get_g(p,W)
    T=null_space(u[None,:])
    L=np.linalg.cholesky(T.T@g@T)
    T=T@np.linalg.inv(L.T)
    A=x@T;Q=A*np.sqrt(p[:,None])
    b=(.5*(A[:,:,None]*A[:,None,:])-np.eye(d-1)[None,:,:]
         -(x@u)[:,None,None]*(T.T@T)[None,:,:]/(u@u))*np.sqrt(p[:,None,None])
    b=b.reshape(len(p),-1)
    b=(b-Q@(Q.T@b)).reshape(len(p),d-1,d-1)
    return (np.sum(np.trace(b,axis1=1,axis2=2)**2)-np.sum(b**2))/((d-1)*(d-2))
def run_cross():
    cloud=inputs(probe[probe[:,T-1]==lookup[' ']],112,735)[0]
    rows=[];err=[]
    for sd in range(101,113):
        for step in (160,400,800):
            models=[]
            for reg in ('wide','small'):
                with np.load(C/f'{sd}_{reg}'/f'{step}.npz') as raw:
                    pars={k:v.astype(float) for k,v in raw.items()}
                h=forward(pars,cloud)[1][-1][:,-1]
                W=pars['out'].T
                U=norm(h);Z=U@W.T;P=softmax(Z)
                models.append((reg,U,W,Z,P))
            for fold in [0,1]:
                test=(np.arange(112)%2==fold)
                target=H(models[0][-1][~test]).mean()
                for reg,U,W,Z,P in models:
                    beta=1. if reg=='wide' else brentq(lambda b:H(softmax(b*Z[~test])).mean()-target,.001,8.)
                    Q=softmax(beta*Z)
                    assert (P.argmax(1)==Q.argmax(1)).all()
                    for i in np.where(test)[0]:
                        # Changing W to beta W is a single temperature for all held-out examples.
                        before=shell(W,U[i],P[i]);after=shell(beta*W,U[i],Q[i]) if beta!=1 else before
                        if i<2:
                            truth=check_shell(beta*W,U[i],Q[i])
                            e=abs(after['shell']-truth)/(1+abs(truth))
                            assert e<1.e-7;err.append(e)
                        rows.append(dict(seed=sd,regime=reg,step=step,case=i,fold=fold,beta=beta,
                               H=H(P[i]),matchedH=H(Q[i]),**before,**{'match_'+k:v for k,v in after.items()}))
    save('calibration.csv',rows)
    (HERE/'shell_test.json').write_text(json.dumps(dict(tests=len(err),max_error=max(err))))
    print('shell',len(err),max(err))
if __name__=='__main__':run_cross()
