"""Exact full Ricci tensor of an affine categorical family, with vocabulary blocking."""
from pathlib import Path
import sys,os,time,csv,json
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'fisher'))
from fisher import np,calc,get_g,softmax,norm,solve_triangular,H,D
from large import Large,Story,dual
def table(fn,rows):
    with open(OUT/fn,'w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def read(fn):
    with open(OUT/fn,encoding='utf-8') as f:return list(csv.DictReader(f))
def tensor(W,u,block=1024,check=True):
    p=softmax(W@u);x,g=get_g(p,W)
    lam,E=np.linalg.eigh(g)
    assert lam[0]>0
    d=g.shape[0]
    # Eigenbasis with A.T diag(p) A = I_d, unit direction z = sqrt(lam) * (E.T @ delta).
    A=(x@E)/np.sqrt(lam)
    Q=np.ascontiguousarray(A*np.sqrt(p[:,None]))
    ortho=abs(Q.T@Q-np.eye(d)).max()
    assert ortho<1.e-5
    # M_ab=p_a p_b (A_a . A_b)^2. Only compute upper rectangles, use symmetry.
    n=len(p)
    T=np.zeros_like(A)
    for i in range(0,n,block):
        sl=slice(i,min(i+block,n))
        q=Q[sl]
        B=q@Q[i:].T
        np.square(B,out=B)
        T[sl]+=B@A[i:]
        if i+block<n:
            T[i+block:]+=B[:,block:].T@A[sl]
        del B
    t=A.T@np.einsum('ij,ij->i',Q,Q)
    R=(A.T@T-Q.T@((A@t)[:,None]*Q))/(4*(d-1))
    asym=abs(R-R.T).max()/(1+abs(R).max())
    assert asym<1.e-7
    R=(R+R.T)/2
    v=E.T@u*np.sqrt(lam);v/=np.linalg.norm(v)
    errors=[]
    if check:
        for a in (v,np.random.default_rng(451).standard_normal(d)):
            a=a/np.linalg.norm(a);y=A@a
            B=Q.T@(y[:,None]*Q)
            exact=((B*B).sum()-t@(A.T@(p*y**2)))/(4*(d-1))
            approx=a@R@a
            errors.append(abs(exact-approx)/(1+abs(exact)))
        assert max(errors)<1.e-5,errors
    return lam,E,R,dict(grad=v@R@v,scalar=np.trace(R)/d,cond=lam[-1]/lam[0],ortho=ortho,asym=asym,err=max(errors or [0.]))
def sanity():
    rng=np.random.default_rng(383)
    for n,d in [(6,5),(21,8),(512,64)]:
        W=rng.normal(size=(n,d));u=rng.normal(size=d)/np.sqrt(d)
        g,base,r0=calc(softmax(W@u),W,u,return_tensor=True)
        for block in (17,96,1024):
            lam,E,R,s=tensor(W,u,block)
            np.testing.assert_allclose(s['scalar'],base['scal_norm'],atol=1.e-10)
            np.testing.assert_allclose(np.linalg.eigvalsh(R),np.linalg.eigvalsh(r0),atol=1.e-8)
            if n==d+1:np.testing.assert_allclose(R,.25*np.eye(d),atol=1.e-9)
    print('Exact block contraction validated')
if __name__=='__main__':sanity()
