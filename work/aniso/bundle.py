"""Geodesic spread in the output family. Differentiate the geodesic ODE itself."""
from kernel import *
from scipy.integrate import solve_ivp
from scipy.linalg import null_space
def flow(W,u,v,variation):
    p=softmax(W@u);x=W-p@W;Y=p[:,None]*x
    g=x.T@Y;y=x@v;y2=y*y
    a=-.5*np.linalg.solve(g,Y.T@y2)
    if not variation:return a
    gv=g@v
    # a=-g^{-1} C(v,v)/2. D_u C(v,v) is the contracted fourth cumulant.
    K=x.T@((.5*y2+x@a)[:,None]*Y)-.5*(v@gv)*g-np.outer(gv,gv)
    Cv=x.T@(y[:,None]*Y)
    A,B=np.split(-np.linalg.solve(g,np.hstack([K,Cv])),2,axis=1)
    return a,A,B
def experiment(W,u,v,case,kind,fd):
    g,r,R=calc(softmax(W@u),W,u,return_tensor=True)
    d=len(u)
    v=v/np.sqrt(v@g@v)
    L=np.linalg.cholesky(g)
    q=L.T@v
    V=np.linalg.solve(L.T,null_space(q[None,:]))
    np.testing.assert_allclose(V.T@g@V,np.eye(d-1),atol=1.e-7)
    Ric=q@R@q
    def rhs(s,y):
        X,Y=y.reshape(2,d,d)
        a,A,B=flow(W,X[:,0],Y[:,0],True)
        return np.vstack([Y,np.column_stack([a,A@X[:,1:]+B@Y[:,1:]])]).ravel()
    def edge(s,y):return d-np.sum(y[:d*d].reshape(d,d)[:,0]**2)
    edge.terminal=True;edge.direction=-1
    y0=np.vstack([np.column_stack([u,np.zeros_like(V)]),np.column_stack([v,V])])
    times=np.array([.002,.005,.01,.025,.05,.1,.2,.4])
    sol=solve_ivp(rhs,[0,.4],y0.ravel(),rtol=2.e-10,atol=2.e-12,method='DOP853',t_eval=times,events=edge)
    assert sol.success
    if len(sol.t)==0:return []
    rows=[]
    for s,y in zip(sol.t,sol.y.T):
        X,Y=y.reshape(2,d,d);x=X[:,0];w=Y[:,0]
        G=get_g(softmax(W@x),W)[1]
        J=X[:,1:]/s
        gram=J.T@G@J
        sign,logdet=np.linalg.slogdet(gram)
        assert sign>0 and x@x<d
        logrel=logdet*.5/(d-1)
        # Per-dimension logarithm of transverse volume relative to flat space.
        estimated=-6*logrel/s**2
        delta=abs(estimated-Ric)
        rows.append(dict(kind=kind,case=case,s=s,Ric=Ric,logrel=logrel,predicted=-Ric*s*s/6,
                  estimate=estimated,abs_err=delta,speed_error=abs(w@G@w-1),orth_err=max(abs(J.T@G@w)),
                  radius=np.linalg.norm(x),fd_error=''))
    if fd:
        # Hold initial point fixed and perturb a single initial angle. Independent finite differences.
        t=sol.t[-1];delta=1.e-5
        def single(s,y):return np.r_[y[d:],flow(W,y[:d],y[d:],False)]
        end=[]
        for sign in (-1,1):
            w=np.cos(delta)*v+sign*np.sin(delta)*V[:,0]
            m=solve_ivp(single,[0,t],np.r_[u,w],method='DOP853',rtol=1.e-12,atol=1.e-13)
            assert m.success
            end.append(m.y[:d,-1])
        diff=(end[1]-end[0])/(2*delta)
        exact=sol.y[:d*d,-1].reshape(d,d)[:,1]
        err=np.linalg.norm(diff-exact)/np.linalg.norm(exact)
        rows[-1]['fd_error']=err;assert err<2.e-4,err
    return rows
def run():
    from pair_example import head
    from large_tensors import CASES
    rows=[]
    for i in [0,1]:
        rows+=experiment(head(i),np.array([1.,0.]),np.array([-1.,0.]),i,'toy',True)
    m=Story();W=m.emb*m.final_norm
    seq=np.load(D/'contexts.npy')[CASES]
    U=norm(m.forward(seq)[1][-1][:,-1])
    for i,u in zip(CASES,U):
        a=experiment(W,u,-u,int(i),'260K',True)
        print(i,len(a),a[-1]['fd_error'] if a else None,flush=True)
        rows+=a
    table('bundle.csv',rows)
if __name__=='__main__':run()
