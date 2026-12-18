"""Light numerical checks independent of weights and text downloads."""
import numpy as np
import adapter
from data import N,M
import basis
from types import SimpleNamespace
from unittest.mock import patch
import data


def check_prepare():
    """Exercise all split selection and progress reporting without network access."""
    seen=[]
    def source(task,split):
        seen.append((task,split))
        base=len(seen)*2000
        n=N+M if split=="train" else data.T
        rows=[{"text":str(base+i),"label":i%2} for i in range(n)]
        return rows,"synthetic"
    tokenizer=SimpleNamespace(
        get_vocab_size=lambda:50257,
        encode=lambda text,add_special_tokens:SimpleNamespace(ids=[int(text)]))
    with patch.object(data,"get",return_value="mock"), \
         patch.object(data,"Tokenizer",SimpleNamespace(from_file=lambda _:tokenizer)), \
         patch.object(data,"source",source):
        datasets=data.prepare()
    assert seen==[(k,s) for k in data.REVS for s in ("train","dev" if k=="sst2" else "test")]
    assert list(datasets)==list(data.REVS)
    ids=[seq for d in datasets.values() for seq in d["ids"]]
    assert len(set(ids))==len(ids)==len(data.REVS)*(N+M+data.T)
    for d in datasets.values():
        assert list(map(sum,d["meta"]["counts"]))==[N,M,data.T]
        assert all(seq[-1]==50256 for seq in d["ids"])


def smoke():
    check_prepare()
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
    print("PASS: split selection, gradients, merging, out-of-sample transforms, ridge normal equations")


if __name__=="__main__":
    smoke()
