"""Spectral moment with a dense leading decoder Gram block and diagonal tail."""
import numpy as np
from features import cumulative_exclusive, log_potential


def potential(q,w,diag,k=64,m=8):
    """For B=sqrt(q) K sqrt(q), use eigenvalues and squared components of sqrt(q).

    K has the full Gram block of the k most probable rows of w. Its remaining
    off-diagonals vanish. w is centered and normalized, diag=(w*w).sum(1).
    """
    top=np.argpartition(-q,k-1,axis=1)[:,:k]
    rows=np.arange(len(q))[:,None]
    u=np.sqrt(q[rows,top])
    weights=w[top]*u[:,:,None]
    eig,U=np.linalg.eigh(weights @ weights.transpose(0,2,1))
    if eig.min() < -1e-10:
        raise ArithmeticError("Gram is not positive semidefinite")
    lam=q*diag
    alpha=q.copy()
    lam[rows,top]=np.maximum(eig,0.)
    alpha[rows,top]=np.einsum("bij,bi->bj",U,u)**2
    # e_r(P B P) = sum_{|S|=r} prod(lambda_i,i in S) sum(alpha_j,j outside S).
    a,b=lam,alpha
    for degree in range(2,m+3):
        prev=cumulative_exclusive(a)
        b=lam*cumulative_exclusive(b)+alpha*prev
        a=lam*prev
        if degree==2:
            trace=b.sum(1)
    high=b.sum(1)
    if np.min(high)<=0 or np.min(trace)<=0:
        raise ArithmeticError("Insufficient rank or numerical range")
    return (np.log(high)-np.log(trace))/(2*m)


def check():
    from itertools import combinations
    rng=np.random.default_rng(411)
    w=rng.normal(size=(13,11))
    w-=w.mean(0)
    diag=(w*w).sum(1)
    probs=rng.dirichlet(np.ones(len(w)),size=8)
    np.testing.assert_allclose(potential(probs,w,diag,1),log_potential(probs,diag),atol=1e-11,rtol=0.)
    for k in (3,8,13):
        for q,value in zip(probs,potential(probs,w,diag,k)):
            ix=np.argsort(-q)[:k]
            K=np.diag(diag)
            K[np.ix_(ix,ix)]=w[ix]@w[ix].T
            u=np.sqrt(q)
            P=np.eye(len(q))-np.outer(u,u)
            eig=np.linalg.eigvalsh(P@(K*np.outer(u,u))@P)
            ref=np.log(sum(np.prod(s) for s in combinations(eig,9))/eig.sum())/16
            np.testing.assert_allclose(value,ref,rtol=0,atol=1e-11)
    print("PASS: projected spectral moments")


if __name__=="__main__":
    check()
