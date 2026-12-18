"""Offline test of transport, spectral quantities, OOF fitting and complete policy replay."""
import os
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[env] = "2"
from itertools import permutations
import json
import numpy as np
from geometry import wasserstein, prepare, query, spectral
from value import train_models, fit_heads, describe, apply, predictions, gains
from evaluation import routing, calibrate, evaluate, summarize, auc


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    rng = np.random.default_rng(42)
    for k in (3,5,8):
        costs = rng.random((2,k,k))
        truth = [min(sum(a[r,p[r]] for r in range(k))/k for p in permutations(range(k)))
                 for a in costs]
        np.testing.assert_allclose(wasserstein(costs),truth,atol=1.e-12)
    np.testing.assert_allclose(spectral(np.stack([np.eye(8), np.ones((8,8))])),[1.,0.],atol=1e-10)
    # A query and eight nearest reference points form a regular 9-point simplex.
    # The query has all eight as neighbors. Each bank point uses the other seven
    # and one extra vertex. Transport cost is exactly sqrt(2)/8.
    bank,_ = prepare(np.eye(10)[1:],np.ones(9))
    f,_ = query(bank,np.eye(10)[:1],np.zeros(9,int),np.zeros(1,int))
    np.testing.assert_allclose(f["green"],1.)
    np.testing.assert_allclose(f["ricci"],.875)
    np.testing.assert_allclose(f["spectral"],1.)
    np.testing.assert_array_equal(gains(np.array([[0,1,1],[0,1,0]]),np.array([1,1])),
                                  np.array([[1,0],[0,-1]]))
    assert auc(np.array([1.,0.,-1.]),np.array([1,0,-1])) == 1.
    tied = (np.zeros(20),np.zeros(20))
    assert np.all(routing(tied,calibrate(tied))==12)
    np.testing.assert_array_equal(np.unique(routing(tied),return_counts=True)[1],[6,6,8])
    x = rng.normal(size=(48,3,56)).astype("f")
    y = np.arange(48)%3
    dev = rng.normal(size=(12,3,56)).astype("f")
    v = np.arange(12)%3
    models, delta, assignment = train_models(x,y,dev,v,42)
    assert set(assignment)==set(range(4)) and delta.shape==(48,2)
    heads = fit_heads(x,y,dev,v)
    hold = rng.normal(size=(60,3,56)).astype("f")
    rules = []
    for j in (0,1):
        a,_ = describe(j,heads,x,y,delta,hold[:,:j+1])
        part,_ = describe(j,heads,x,y,delta,hold[:6,:j+1])
        for name,val in a.items():
            np.testing.assert_allclose(val[:6],part[name],rtol=1e-4,atol=1e-5)
        score = apply(models[j],a)
        score.update(KNN=score["Margin"],Green=score["Margin"])
        rules.append(score)
    def take(section):
        return [{m:v[section] for m,v in group.items()} for group in rules]
    p = predictions(heads,hold[20:40])
    truth = np.arange(20)%3
    args = take(slice(0,20)),take(slice(20,40)),3
    a = evaluate(truth,p,*args)
    # Changing reference labels and future predictions must not change any exit depth.
    flipped = p.copy()
    flipped[:,2] = (flipped[:,2]+1)%3
    b = evaluate((truth+1)%3,flipped,*args)
    for regime in ("at9_quota","both_quota","at9_calibrated","both_calibrated"):
        for name,d in a[regime]["policies"].items():
            assert d["depth"] == b[regime]["policies"][name]["depth"]
    toy = dict(fresh=a,previous=a,scores=[{m:s.tolist() for m,s in z.items()} for z in rules])
    summary = summarize({"toy":toy})
    json.dumps([a,summary],allow_nan=False)
    assert "Geo-LocalKNN" in summary["fresh"]["at9_quota"]["comparisons"]
    print("PASS transport, entropy, curvature, Green, nested folds, quotas, non-leakage, summaries")


if __name__ == "__main__":
    check()
