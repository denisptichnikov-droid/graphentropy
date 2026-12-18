"""Light numerical checks independent of weights and text downloads."""
import numpy as np
import adapter
from data import N,M
import basis


def smoke():
    adapter.check()
    rng=np.random.default_rng(411)
    train=rng.normal(size=(N,320)).astype("f")
    hold=rng.normal(size=(M,320)).astype("f")
    ids=np.arange(N+M)%3
    for name in basis.METHODS:
        phi=basis.make(name,train)
        combined=phi(np.vstack([train,hold]))
        assert np.isfinite(combined).all()
        np.testing.assert_allclose(combined[N:],phi(hold),atol=2.e-4,rtol=2.e-4)
        head,_=basis.train_head(combined,ids[N:],ids)
        assert 0<=head["val"]<=1
    # Compare the dual ridge path with the direct primal solve.
    data=rng.normal(size=(N+M,440))
    desc,(m,s,b,w)=basis.train_head(data,ids[N:],ids)
    z=(data[:N]-m)/s
    v=np.linalg.solve(z.T@z+N*desc["penalty"]*np.eye(z.shape[1]),z.T@(np.eye(3)[ids[:N]]-b))
    np.testing.assert_allclose(w,v,rtol=1.e-7,atol=1.e-9)
    print("PASS: gradients, merging, out-of-sample transforms, ridge normal equations")


if __name__=="__main__":
    smoke()
