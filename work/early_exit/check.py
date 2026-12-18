"""Fast checks with a randomly initialized 12-block toy model. No network calls."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "2"
import numpy as np
import torch
from engine import Engine, LAYERS, predict, collect
from samples import N, M, CAL
from gates import fit, graph, mount, calibrate, replay
from scores import metrics, interval


def toy(rng, d=16):
    w = {}
    def matrix(shape):
        return (.04*rng.normal(size=shape)).astype("f")
    def norm(k):
        w[k+".weight"] = np.ones(d, dtype="f")
        w[k+".bias"] = np.zeros(d, dtype="f")
    w["wte.weight"] = matrix((64,d))
    w["wpe.weight"] = matrix((16,d))
    norm("ln_f")
    for j in range(12):
        pre = f"h.{j}."
        for name in ("ln_1","ln_2"):
            norm(pre+name)
        for name,r,c in (("attn.c_attn",d,3*d), ("attn.c_proj",d,d),
                         ("mlp.c_fc",d,4*d), ("mlp.c_proj",4*d,d)):
            w[pre+name+".weight"] = matrix((r,c))
            w[pre+name+".bias"] = matrix((c,))
    return w


@torch.inference_mode()
def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    rng = np.random.default_rng(411)
    net = Engine(toy(rng), "cpu", heads=2)
    torch.set_num_threads(2)
    x = rng.integers(0, 64, (17, 15), dtype=np.int64)
    lengths = rng.integers(2, 16, len(x), dtype=np.int64)
    features = collect(net, x, lengths)
    for i, size in enumerate(lengths):
        u = net.embed(torch.from_numpy(x[i:i+1, :size]))
        for j in range(12):
            u = net.block(u, j)
            if j+1 in LAYERS:
                np.testing.assert_allclose(net.read(u[:, -1])[0].numpy(),
                    features[i, LAYERS.index(j+1)], atol=2e-5, rtol=2e-5)
    train = rng.normal(size=(N+M, 3, 16)).astype("f")
    y = np.arange(N+M)%3
    fitted, _ = fit(train, y)
    heads = mount(fitted, "cpu")
    _, raw, unsmoothed = graph(train[:N, 0], y[:N], lam=0.)
    np.testing.assert_allclose(raw, unsmoothed)
    cuts = calibrate(heads, rng.normal(size=(CAL,3,16)).astype("f"))
    expected = replay(heads, features, cuts)
    for mode in expected:
        pred = predict(net, x, lengths, 5, heads, mode, cuts.get(mode, {}))
        np.testing.assert_array_equal(expected[mode], pred)
    for mode, cut in (("Full", {6:np.inf,9:np.inf}), ("D6",{6:-np.inf,9:np.inf}),
                      ("D9",{6:np.inf,9:-np.inf})):
        np.testing.assert_array_equal(expected[mode],
            predict(net, x, lengths, 5, heads, "Green", cut))
    # Force mixed exits, including partially retained right-padded batches.
    mixed = {}
    rem = np.ones(len(x), bool)
    for j,d in enumerate((6,9)):
        scores = heads[d].score(torch.from_numpy(features[:, j]), "Green")[1].numpy()
        values = np.unique(scores[rem])
        # Do not place a comparison exactly on the score of a toy example.
        assert len(values) >= 2
        k = len(values)//2
        mixed[d] = .5*(float(values[k-1])+float(values[k]))
        rem &= scores < mixed[d]
    test = predict(net, x, lengths, 17, heads, "Green", mixed)
    np.testing.assert_array_equal(test, replay(heads, features, {"Green":mixed})["Green"])
    assert set(test[1]) == set(LAYERS)
    assert metrics(y[:17], test, 3)["n"] == 17
    assert interval(y[:17], test, test, 7)["lower95_pp"] == 0.
    print("PASS toy: EOS, padding, graph, forced exits, compaction, paired accuracy", flush=True)


if __name__ == "__main__":
    check()
