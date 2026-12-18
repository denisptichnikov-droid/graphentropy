"""Exact float64 contractions of the Ricci tensor of an affine categorical family.
Directions are in the hidden coordinates, not logits. Unit sphere convention K>0.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular, eigvalsh
from model import prob
def frame(X,s,mode):
    n,d=X.shape
    if mode=='svd':
        Q,a,_=np.linalg.svd(X,full_matrices=False)
        assert a[-1]>a[0]*max(n,d)*np.finfo(float).eps
        return Q,a[-1]**2,(a[0]/a[-1])**2,mode
    if mode=='chol':
        g=X.T@X
        ev=eigvalsh(g,check_finite=False)
        if ev[0]>ev[-1]*1.e-8:
            L=cholesky(g,lower=True,check_finite=False)
            Q=solve_triangular(L,X.T,lower=True,check_finite=False,overwrite_b=False).T
            return Q,ev[0],ev[-1]/ev[0],mode
    # Householder QR, retaining the constant column to fix centering.
    q,R=np.linalg.qr(np.column_stack((s,X)))
    sv=np.linalg.svd(R[1:,1:],compute_uv=False)
    assert sv[-1]>sv[0]*max(n,d)*np.finfo(float).eps,(n,d,sv[-1]/sv[0])
    return np.ascontiguousarray(q[:,1:]),sv[-1]**2,(sv[0]/sv[-1])**2,'qr'
def scalar(Q,s,t,bs=768):
    # ||C||^2 = sum_ij (Q_i dot Q_j)^3 / sqrt(p_i p_j).
    # Bounded tile memory, symmetric triangular contraction without sampling.
    n,d=Q.shape
    inv=1/s;acc=0.
    for i in range(0,n,bs):
        j=min(n,i+bs);x=Q[i:j]
        a=x@x.T
        acc+=np.einsum('ij,ij,ij,j->i',a,a,a,inv[i:j])@inv[i:j]
        del a
        for k in range(j,n,4*bs):
            sl=slice(k,k+4*bs)
            a=x@Q[sl].T
            acc+=2*(np.einsum('ij,ij,ij,j->i',a,a,a,inv[sl])@inv[i:j])
            del a
    return (acc-t@t)/(4*d*(d-1))
def evaluate(W,z,zorig,full=False,mode='chol',savedir=True):
    n,d=W.shape
    assert n>d and len(z)==n
    p=prob(z)
    assert np.isfinite(p).all() and p.min()>0
    s=np.sqrt(p)
    X=(W-p@W)*s[:,None]
    Q,lo,cond,method=frame(X,s,mode)
    del X
    err=max(np.max(abs(Q.T@Q-np.eye(d))),np.max(abs(s@Q)))
    assert err<1.e-6,err
    lev=np.einsum('ij,ij->i',Q,Q)
    t=Q.T@(lev/s)
    out=dict(method=method,lmin=lo,cond=cond,orth=err,K=scalar(Q,s,t) if full else '')
    for label,logits in [('RH',z),('Rfix',zorig)]:
        if label=='Rfix' and np.array_equal(z,zorig):
            out['Rfix']=out['RH'];out['angle']=0.
            break
        if label=='Rfix' and not savedir:
            out['Rfix']=out['angle']=''
            break
        # Fisher representative of gradient (sign cancels) projected to score space.
        r=(logits-p@logits)*s
        v=Q.T@r
        v/=np.linalg.norm(v)
        if label=='RH':base=v
        else:out['angle']=np.rad2deg(np.arccos(np.clip(abs(base@v),0.,1.)))
        b=Q@v;y=b/s
        T=Q.T@(Q*y[:,None])
        val=(np.einsum('ij,ij',T,T)-t@(Q.T@(b*y)))/(4*(d-1))
        out[label]=val
        if label=='RH':
            # Independent Gauss decomposition, sums to RH - 1/4.
            D=Q*y[:,None]-s[:,None]*v-Q@T
            h=lev/s-d*s-Q@t
            share=(h*(D@v)-np.einsum('ij,ij->i',D,D))/(4*(d-1))
            del D
            out['gauss_err']=abs(.25+share.sum()-val)/(1+abs(val))
            assert out['gauss_err']<1e-6
    return out,lev,share
def tail_len(p,mass):
    # p sorted high-to-low. No fractional token.
    return int(np.searchsorted(np.cumsum(p[::-1]),mass,side='right'))
def branches(z,d):
    p=prob(z)
    assert np.all(np.diff(p)<=0)
    n=len(p)
    yield 'orig',n,z
    for target,lab in [(1e-4,'tiny'),(1e-3,'main'),(1e-2,'wide'),(None,'rank')]:
        k=n-tail_len(p,target) if target else d+2
        q=z.copy();q[k:]-=7
        yield lab,k,q
        if lab=='main':
            tv=np.abs(prob(q)-p).sum()/2
            # Identical total variation by raising just the top logit.
            c=z.copy()
            c[0]+=np.log1p(tv/p[0])-np.log1p(-tv/(1-p[0]))
            assert abs(np.abs(prob(c)-p).sum()/2-tv)<1e-11
            yield 'top',1,c
            if k>d:yield 'hard',k,z[:k]
