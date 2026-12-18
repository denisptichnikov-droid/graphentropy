"""Independent LP cross-checks and control geometry. Run with python -B test_cloud.py."""
import time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from cloud import ollivier, measure, sanity


def oracle(A):
    A = np.asarray(A,dtype=bool)
    D = shortest_path(A.astype(float), directed=False, unweighted=True)
    deg = A.sum(1)
    p = .5*np.eye(len(A))+.5*A/np.maximum(deg[:,None],1)
    for i,j in zip(*np.nonzero(np.triu(A,1))):
        x,y = np.flatnonzero(p[i]),np.flatnonzero(p[j])
        c = D[np.ix_(x,y)]
        # Primal transport on the two full closed neighborhoods. No common-
        # mass reduction or reuse of the production max-flow construction.
        constraints = np.vstack((np.kron(np.eye(len(x)),np.ones((1,len(y)))),
                                 np.kron(np.ones((1,len(x))),np.eye(len(y)))))
        masses = np.r_[p[i,x],p[j,y]]
        sol = linprog(c.ravel(), A_eq=constraints,b_eq=masses,method='highs')
        assert sol.success
        yield i,j,1.-sol.fun


def test_transport():
    rng = np.random.default_rng(128129)
    cases = []
    for n in (2,4,6,9,13,16):
        for density in (.12,.34,.65,.90):
            a = np.triu(rng.random((n,n))<density,1)
            cases.append(a|a.T)
    for n in (2,7,12):
        cases.append(~np.eye(n,dtype=bool))
        a=np.zeros((n,n),dtype=bool)
        a[0,1:]=True
        cases.append(a|a.T)
        a=np.eye(n,k=1,dtype=bool)
        cases.append(a|a.T)
        a[0,-1]=True
        cases.append(a|a.T)
    count=0
    worst=0.
    for a in cases:
        u,v,k=ollivier(a)
        exact=dict(((i,j),val) for i,j,val in oracle(a))
        assert len(k)==len(exact)
        for i,j,r in zip(u,v,k):
            err=abs(r-exact[i,j])
            assert err < 2.e-10,(a,i,j,r,exact[i,j])
            worst=max(err,worst)
            count+=1
    print('Independent LP checks', count, 'edges in',len(cases),'graphs. Max error',worst)


def test_geometry():
    ctl = sanity()
    a,b,c = ctl.values()
    assert abs(a['local_alignment']-1.)<1.e-10
    assert a['pr']<b['pr']<c['pr'] and a['pca90']==3 and b['pca90']==4
    assert a['local_alignment']>b['local_alignment']>c['local_alignment']
    assert a['or_mean']>b['or_mean']>c['or_mean']
    assert c['pr']>25.
    print('Controls',ctl)
    rng=np.random.default_rng(123)
    x=rng.normal(size=(96,48))
    t=np.linalg.qr(rng.normal(size=(48,48)))[0]
    perm=rng.permutation(len(x))
    w=measure(x)
    w2=measure((x[perm]@t)*rng.uniform(.1,2,size=(96,1)))
    assert all(abs(w[k]-w2[k])<1.e-9 for k in w)
    # Disconnected components, duplicates and flat support.
    y=np.r_[x[:1].repeat(12,axis=0),-x[:1].repeat(12,axis=0)]
    same = measure(y)
    assert same['components']==2 and same['local_pr']==0 and same['local_alignment']==0
    try:
        measure(np.zeros((12,8)))
    except ValueError:
        pass
    else:
        raise AssertionError('zero vectors must be rejected')


if __name__=='__main__':
    test_transport()
    test_geometry()
    rng=np.random.default_rng(2026)
    for n in (96,128):
        x=rng.normal(size=(n,48))
        start=time.perf_counter()
        for i in range(20):
            measure(x)
        print('Seconds/cloud N',n,(time.perf_counter()-start)/20)
