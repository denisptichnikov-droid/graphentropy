"""Fisher geometry of the normalized, bias-free readout in the previous local lab."""
from pathlib import Path
import os,sys,csv,json
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[t]='1'
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'lm'))
from net import D,np,norm,softmax,read
from cloud import ollivier,_unit_sample
from scipy.linalg import solve_triangular
from scipy.special import entr
def save(name,rows):
    with open(HERE/name,'w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def load(name):
    with open(HERE/name,encoding='utf8') as f:return list(csv.DictReader(f))
def H(p):return entr(p).sum(-1)
def quant(x):return np.percentile(x,[25,50,75])
def fisher_graph(h,p,k=6):
    # Ordering by Euclidean chord is the same as by spherical angle.
    S=np.sqrt(p)
    gram=S@S.T
    dist=2*np.arccos(gram.clip(0,1))
    np.fill_diagonal(dist,np.inf)
    near=np.argsort(dist,axis=1,kind='stable')[:,:k]
    A=np.zeros_like(dist,dtype=bool);A[np.arange(len(h))[:,None],near]=True
    A|=A.T.copy()
    _,old,_=_unit_sample(h,k)
    i,j,r=ollivier(A)
    return dict(fr_or=r.mean(),fr_std=r.std(),fr_negative=(r<-1.e-12).mean(),
                jaccard=(old&A).sum()/(old|A).sum(),edge_fr=dist[i,j].mean(),
                fr_pair=np.median(dist[np.triu_indices(len(h),1)]))
def get_g(p,W):
    x=W-p@W
    return x,x.T@(p[:,None]*x)
def response(g,h,J):
    # J is the derivative of the last residual with respect to the input intervention.
    u=norm(h); d=len(u)
    dj=(J-u[:,None]*(u@J)[None,:]/d)/np.sqrt((h*h).mean()+1.e-5)
    F=np.linalg.cholesky(g).T@dj
    ev=np.linalg.eigvalsh(F@F.T).clip(min=0)
    return dict(f_fro=np.sqrt(ev.sum()),f_top=np.sqrt(ev[-1]),f_ent=H(ev/ev.sum()),f_share=ev[-1]/ev.sum())
def calc(p,W,u,full=True,validate=False,return_tensor=False):
    """Normalized Ricci along grad_F H, optionally the complete Ricci eigenspectrum.
    The whitened covectors A satisfy A.T diag(p) A = I. No regularization.
    """
    d=len(u)
    x,g=get_g(p,W)
    lam=np.linalg.eigvalsh(g)
    cond=lam[-1]/lam[0]
    assert 1<=cond<1.e12,cond
    L=np.linalg.cholesky(g)
    A=solve_triangular(L,x.T,lower=True,check_finite=False).T
    v=L.T@u
    scale=np.linalg.norm(v)
    v/=scale
    # The radial vector v is opposite to the Fisher gradient of H.
    if full:
        B=A@A.T
        M=(B*B)*p[:,None]*p[None,:]
        ric=(A.T@(M@A)-A.T@((p*(B@(p*np.diag(B))))[:,None]*A))/(4*(d-1))
        eig=np.linalg.eigvalsh((ric+ric.T)*.5)
        direction=v@ric@v
    if not full or validate:
        # Exact contraction Ric(v,v) without forming the rank-three cumulant.
        y=(x@u)/scale
        t=A.T@(p*np.einsum('ij,ij->i',A,A))
        K=A.T@((p*y)[:,None]*A)
        direct=(np.sum(K*K)-t@(A.T@(p*y**2)))/(4*(d-1))
        if full:np.testing.assert_allclose(direct,direction,rtol=1.e-6,atol=2.e-8)
        else:direction=direct
    out=dict(condition=cond,ric_grad=direction,gradH=scale)
    if full:out.update(scal_norm=eig.mean(),ric_min=eig[0],ric_max=eig[-1],neg_modes=np.mean(eig<0))
    if validate:
        # Gauss equation in R^V for the immersion 2 sqrt(p). Orthogonal tangent columns Q.
        Q=np.sqrt(p)[:,None]*A
        ortho=abs(Q.T@Q-np.eye(d)).max()
        def second(i,j):
            b=np.sqrt(p)*(.5*A[:,i]*A[:,j]-(i==j))
            return b-Q@(Q.T@b)
        a,b,c=second(0,0),second(1,1),second(0,1)
        Kemb=a@b-c@c
        def C(i,j):return A.T@(p*A[:,i]*A[:,j])
        Kcum=(np.sum(C(0,1)**2)-C(0,0)@C(1,1))*.25
        err=abs(Kemb-Kcum)/(1+abs(Kcum))
        assert err<1.e-5 and ortho<1.e-5,(err,ortho)
        out.update(gauss_err=err,ortho=ortho)
    if return_tensor:
        assert full
        return g,out,ric
    return g,out
def sanity():
    rng=np.random.default_rng(16);res=[]
    for d in [2,3,7,32,64]:
        W=np.vstack([np.eye(d),np.zeros(d)])
        for i in range(4):
            u=rng.normal(size=d)*.5;p=softmax(W@u)
            g,rr=calc(p,W,u,True,True)
            err=max(abs(rr[k]-.25) for k in ('ric_min','ric_max','ric_grad','scal_norm'))
            assert err<1.e-9,err
            res.append(dict(dim=d,rep=i,err=err,**rr))
    save('sphere_tests.csv',res)
    print('sphere max error',max(r['err'] for r in res))
if __name__=='__main__':sanity()
