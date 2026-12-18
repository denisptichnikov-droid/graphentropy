"""Nested cross-fitting of the realized benefit of continuing to block 12."""
import numpy as np
from geometry import entropy, prepare, query

PENALTIES = np.array([.0001,.001,.01,.1,1.,10.,100.])
BASIC = ("gap", "gap2", "top", "soft_h", "label", "history")
LOCAL = BASIC + ("radius", "support")
MODELS = {
    "Simple": BASIC,
    "Local": LOCAL,
    "LocalKNN": LOCAL+("knn",),
    "LocalGreen": LOCAL+("green",),
    "Ricci": LOCAL+("knn","ricci"),
    "Entropy": LOCAL+("knn","spectral"),
    "GeoNoGreen": LOCAL+("knn","ricci","spectral"),
    "GeoNoRicci": LOCAL+("green","spectral"),
    "GeoNoEntropy": LOCAL+("green","ricci"),
    "Geo": LOCAL+("green","ricci","spectral"),
}


def folds(y, count, seed):
    rng = np.random.default_rng(seed)
    held = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == c))
        assert len(ids) >= count, "Too few examples for stratified cross-fitting"
        held[ids] = (np.arange(len(ids)) + int(c)) % count
    for j in range(count):
        yield np.flatnonzero(held != j), np.flatnonzero(held == j)


def fit_head(x, y, dev, dev_y):
    """Same dual ridge search as shared/basis.py with variable train size."""
    n = len(y)
    mu = x.mean(0)
    s = x.std(0)
    sd = np.maximum(s, max(1e-7, float(np.median(s))*.01))
    z = ((x-mu)/sd).astype("d")
    t = ((dev-mu)/sd).astype("d")
    target = np.eye(int(y.max())+1)[y]
    bias = target.mean(0)
    l,u = np.linalg.eigh(z@z.T/n)
    right = u.T@(target-bias)/n
    grid = right[:,:,None]/(np.maximum(l[:,None,None],0)+PENALTIES)
    weights = ((z.T@u)@grid.reshape(n,-1)).reshape(z.shape[1],len(bias),-1)
    scores = (t@weights.reshape(z.shape[1],-1)).reshape(len(t),len(bias),-1)+bias[None,:,None]
    k = int((scores.argmax(1) == dev_y[:,None]).mean(0).argmax())
    return dict(mu=mu, sd=sd, bias=bias.astype("f"), w=weights[:,:,k].astype("f"),
                penalty=float(PENALTIES[k]))


def fit_heads(x, y, dev, dev_y):
    return [fit_head(x[:,i],y,dev[:,i],dev_y) for i in range(3)]


def predict(head, x):
    z = (x-head["mu"])/head["sd"]
    logits = z @ head["w"] + head["bias"]
    return z, logits, logits.argmax(1)


def predictions(heads, x):
    return np.column_stack([predict(h,x[:,j])[2] for j,h in enumerate(heads)])


def gains(pred, y):
    hit = (pred == y[:,None]).astype("d")
    return hit[:,2:3]-hit[:,:2]


def inner_values(x, y, dev, dev_y, seed):
    out = np.full((len(y),3),-1,dtype=int)
    for train, held in folds(y, 3, seed):
        h = fit_heads(x[train],y[train],dev,dev_y)
        out[held] = predictions(h, x[held])
    assert (out >= 0).all()
    return gains(out, y)


def gap_of(logits):
    top = np.sort(logits,axis=1)
    return top[:,-1]-top[:,-2]


def describe(j, heads, bank_x, bank_y, bank_gain, prefix):
    """Only prefix ending at j enters this query. No held-out future activations."""
    assert j in (0,1) and prefix.shape[1] == j+1
    h = heads[j]
    z, logits, p = predict(h,prefix[:,j])
    gap = gap_of(logits)
    proba = np.exp(logits.astype("d")-logits.max(1,keepdims=True))
    proba /= proba.sum(1,keepdims=True)
    # This entropy is a score-based control, distinct from spectral entropy.
    history = np.empty((len(z),0))
    if j == 1:
        _, previous, p6 = predict(heads[0],prefix[:,0])
        history = np.column_stack((p6 == p, gap_of(previous)))
    features = dict(gap=gap, gap2=gap**2, top=logits.max(1), label=np.eye(logits.shape[1])[p],
                    soft_h=entropy(proba,logits.shape[1]), history=history)
    bank, setup = prepare((bank_x[:,j]-h["mu"])/h["sd"], bank_gain[:,j])
    local, cost = query(bank,z,bank_y,p)
    features.update(local)
    return features, {**setup, **cost}


def crossfit(x, y, dev, dev_y, seed):
    """Meta-training rows exclude their entire outer fold, including its response labels."""
    storage = [{},{}]
    pred = np.full((len(y),3),-1,dtype=int)
    assignments = np.full(len(y),-1,dtype=int)
    for k,(train,held) in enumerate(folds(y,4,seed)):
        assert not np.intersect1d(train,held).size
        inside = inner_values(x[train], y[train], dev, dev_y, seed+99+k)
        heads = fit_heads(x[train],y[train],dev,dev_y)
        for j in (0,1):
            f,_ = describe(j,heads,x[train],y[train],inside,x[held,:j+1])
            for name,v in f.items():
                if name not in storage[j]:
                    storage[j][name] = np.full((len(y),)+v.shape[1:],np.nan)
                storage[j][name][held] = v
        pred[held] = predictions(heads,x[held])
        assignments[held] = k
    assert (pred >= 0).all() and (assignments >= 0).all()
    assert all(np.isfinite(v).all() for d in storage for v in d.values())
    return storage, gains(pred,y), assignments


def regression(f, target, cols):
    x = np.column_stack([f[k] for k in cols]).astype("d")
    mean = x.mean(0)
    scale = np.maximum(x.std(0),1e-6)
    z = (x-mean)/scale
    b = float(target.mean())
    w = np.linalg.solve(z.T@z/len(x)+.1*np.eye(z.shape[1]), z.T@(target-b)/len(x))
    return mean,scale,w,b


def train_models(x, y, dev, dev_y, seed):
    train, delta, assignment = crossfit(x,y,dev,dev_y,seed)
    models = [{m:regression(train[j],delta[:,j],cols) for m,cols in MODELS.items()}
              for j in (0,1)]
    return models, delta, assignment


def apply(models, features):
    # Larger scores always mean that going deeper is more attractive.
    f = features
    result = {"Margin":-f["gap"], "ScoreEntropy":f["soft_h"],
              "KNNValue":f["knn"], "GreenValue":f["green"]}
    for m,cols in MODELS.items():
        a,s,w,b = models[m]
        z = np.column_stack([f[k] for k in cols]).astype("d")
        result[m] = np.clip(((z-a)/s)@w + b, -1., 1.)
    assert all(np.isfinite(v).all() for v in result.values())
    return result
