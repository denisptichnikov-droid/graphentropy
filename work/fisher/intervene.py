"""Out-of-sample, finite-amplitude intervention test at the final residual.

Run as python -B intervene.py. The two legacy models and split are loaded locally.
Relative amplitudes multiply the query residual norm, not the reference norm.
Only the prediction q(delta)=delta^T F delta / 2 uses the first derivative.
Targets are exact mean KL(p(h)||p(h +/- delta)) over both signs.
"""
import os
for env_key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env_key] = '1'
import csv, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
LM = HERE.parent / 'lm'
sys.path.insert(0, str(LM))
from tangent import basis, cdist, unit, kld, Story, np
from large import Large
from scipy.special import softmax
from scipy.stats import rankdata

AMPS = np.array([.001, .01, .05, .1, .25, .5])
SIZE = 128
GROUP = {'local': 3, 'global_pca': 3, 'perp': 6, 'random': 12,
         'local_eig': 3, 'source_eig': 3, 'average_eig': 3}
SLICES = {}
i = 0
for group, count in GROUP.items():
    SLICES[group] = slice(i, i + count)
    i += count
K = i
MODELS = ('local_F', 'average_F', 'source_F', 'uniform_p', 'isotropic_F')

def save(name, rows):
    with (HERE / ('inter_' + name + '.csv')).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def residuals(s, name):
    ids = np.load(LM / name, allow_pickle=False)
    assert ids.shape == (2*SIZE, 24) and len(set(ids[:, -1])) == 1
    return np.concatenate([s.forward(block)[1][-1][:, -1].copy()
                           for block in np.array_split(ids, 16)])

def metric(h, W):
    """Pull back categorical Fisher to all d pre-RMS residual coordinates."""
    d = len(h)
    rms = np.sqrt(np.mean(h*h) + 1.e-5)
    u = h / rms
    z = W @ u
    p = softmax(z)
    X = W - (p @ W)
    X *= np.sqrt(p[:, None])
    norm_jac = (np.eye(d) - np.outer(u, u)/d)/rms
    G = norm_jac @ (X.T @ X) @ norm_jac
    return (G + G.T)/2, z, p, rms

def top(metric, hhat):
    # Project every metric to the same Euclidean unit tangent plane before ranking.
    P = np.eye(len(hhat)) - np.outer(hhat, hhat)
    return np.linalg.eigh(P @ metric @ P)[1][:, -3:][:, ::-1].T

def directions(hhat, ref, indices, rng, rr, local, source, average):
    # The first twelve directions deliberately reproduce tangent.py exactly.
    loc = basis(ref[indices], hhat)
    glob = basis(ref, hhat)
    z = rng.normal(size=(6, len(hhat)))
    z -= np.outer(z@hhat, hhat)
    z -= (z@loc.T)@loc
    perp = np.linalg.qr(z.T)[0].T
    z = rr.normal(size=(12, len(hhat)))
    random = unit(z - np.outer(z@hhat, hhat))
    result = np.vstack([loc, glob, perp, random, top(local, hhat), top(source, hhat),
                        top(average, hhat)])
    assert result.shape == (K, len(hhat))
    assert np.abs(result@hhat).max() < 1.e-9
    assert np.abs(np.linalg.norm(result, axis=1)-1).max() < 1.e-9
    return result

def exact_kl(h, W, V, rms, z, p, s, check):
    # V is tangent, so ||h +/- eps ||h|| v||^2 = (1 + eps^2) ||h||^2.
    # This identity evaluates both complete shifted heads via one logits matmul.
    n = np.linalg.norm(h)
    d = len(h)
    dz = (n/rms) * (V @ W.T)
    centered = dz - (dz @ p)[:, None]
    zc = z - z @ p
    results = []
    for eps in AMPS:
        a = (1 + eps**2 * n*n/(d*rms**2))**-.5
        # log E exp(delta_z - E delta_z) = KL(p || p_shifted).
        signs = []
        for b in (-eps, eps):
            delta = (a*b) * centered + (a - 1)*zc
            signs.append(np.log1p(np.expm1(delta) @ p))
        kl = np.mean(signs, axis=0)
        if check:
            shifted = h + (eps*n)*np.vstack([-V, V])
            actual = kld(s.readout(h[None]), s.readout(shifted)).reshape(2, K).mean(0)
            np.testing.assert_allclose(kl, actual, rtol=2.e-8, atol=1.e-13)
        results.append(kl)
    return np.array(results)

def run(s, panel, idsfile, oldfile):
    t0 = time.perf_counter()
    h = residuals(s, idsfile)
    with (LM / oldfile).open(encoding='utf8') as f:
        legacy = [r for r in csv.DictReader(f) if r['panel'] == panel]
    assert len(legacy) == SIZE
    ref, query = np.split(unit(h), 2)
    nearest = np.argsort(cdist(query, ref), axis=1)[:, :16]
    W = s.emb * s.final_norm
    Wc = W - W.mean(axis=0)
    uniform = (Wc.T @ Wc) / len(W)
    del Wc
    reference = np.array([metric(x, W)[0] for x in h[:SIZE]])
    average = reference.mean(axis=0)
    print(panel, 'reference metrics ready', round(time.perf_counter()-t0, 2), flush=True)
    rng = np.random.default_rng(1168)
    rr = np.random.default_rng(2719)
    pred = np.empty((len(MODELS), SIZE, K))
    kl = np.empty((len(AMPS), SIZE, K))
    err = []
    for j, (hhat, indices) in enumerate(zip(query, nearest)):
        base = h[SIZE+j]
        G, z, p, rms = metric(base, W)
        V = directions(hhat, ref, indices, rng, rr, G, reference[j], average)
        n2 = base @ base
        for k, F in enumerate([G, average, reference[j], uniform / rms**2]):
            pred[k, j] = (.5*n2) * np.sum(V * (V@F), axis=1)
        # Direction-independent trace baseline knows the exact local RMS and mean gain.
        pred[4, j] = (.5*n2) * (np.trace(G) - hhat@G@hhat)/(len(hhat)-1)
        kl[:, j] = exact_kl(base, W, V, rms, z, p, s, check=(j in (0, 64, 127)))
        for group in ('local', 'global_pca', 'perp'):
            err.append(abs(kl[1, j, SLICES[group]].mean()/float(legacy[j][group])-1))
        if (j+1)%32 == 0:
            print(panel, 'cases', j+1, 'seconds', round(time.perf_counter()-t0, 2), flush=True)
    assert np.all(kl > 0) and np.all(pred > 0) and np.isfinite(kl).all() and np.isfinite(pred).all()
    assert max(err) < 1.e-7, max(err)
    print(panel, 'old KL agreement max relative', max(err))
    return pred, kl, float(max(err))

def summarize(panel, pred, kl, raw, rows, ratios):
    def correlation(a, b):
        x, y = rankdata(a, axis=1), rankdata(b, axis=1)
        x -= x.mean(axis=1, keepdims=True)
        y -= y.mean(axis=1, keepdims=True)
        return (unit(x)*unit(y)).sum(axis=1)
    for idx, eps in enumerate(AMPS):
        q = pred * eps**2
        t = kl[idx]
        for cases in range(SIZE):
            for group, sl in SLICES.items():
                for rank, ix in enumerate(range(sl.start, sl.stop), 1):
                    raw.append(dict(panel=panel, amp=eps, case=cases, group=group, axis=rank,
                                    kl=t[cases, ix], **dict(zip(MODELS, q[:, cases, ix]))))
        for pool, sl in [('legacy', slice(0, 12)), ('random', SLICES['random']),
                         ('eig', slice(24, K))]:
            y = t[:, sl]
            for m, predictor in enumerate(MODELS):
                x = q[m, :, sl]
                rankable = predictor != 'isotropic_F'
                ratio = x/y
                ae = np.abs(ratio - 1)
                rows.append(dict(panel=panel, amp=eps, pool=pool, predictor=predictor,
                                 n_contexts=SIZE, n_directions=y.shape[1],
                                 median_case_spearman=np.median(correlation(x, y)) if rankable else '',
                                 correct_max=int(np.sum(x.argmax(1) == y.argmax(1))) if rankable else '',
                                 median_abs_rel=np.median(ae), p90_abs_rel=np.percentile(ae, 90),
                                 median_pred_over_actual=np.median(ratio),
                                 mean_abs_error=np.mean(np.abs(x-y)),
                                 median_case_median_abs_rel=np.median(np.median(ae, axis=1))))
        response = {g: t[:, sl].mean(axis=-1) for g, sl in SLICES.items()}
        response['local_eig_1'] = t[:, SLICES['local_eig'].start]
        for a, b in [('local', 'perp'), ('local', 'global_pca'), ('local_eig', 'global_pca'),
                     ('local_eig', 'random'), ('local_eig_1', 'random'),
                     ('source_eig', 'random'), ('average_eig', 'random'),
                     ('source_eig', 'global_pca'), ('average_eig', 'global_pca'),
                     ('local_eig', 'source_eig'), ('local_eig', 'average_eig')]:
            r = response[a] / response[b]
            ratios.append(dict(panel=panel, amp=eps, numerator=a, denominator=b,
                               median_ratio=np.median(r), wins=int(np.sum(r>1)), n=SIZE,
                               median_num=np.median(response[a]), median_den=np.median(response[b])))

def intervals():
    """Conditional on fixed reference contexts and directions. Bootstrap whole test contexts."""
    with (HERE/'inter_raw.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    ci = []
    rng = np.random.default_rng(349)
    sample = rng.integers(0, SIZE, size=(10000, SIZE))
    for tag in ('period', 'period15'):
        values = [row for row in rows if row['panel']==tag]
        assert len(values)==SIZE*K*len(AMPS)
        t = np.array([float(row['kl']) for row in values]).reshape(len(AMPS), SIZE, K)
        for i, eps in enumerate(AMPS):
            effect = {g:t[i,:,sl].mean(axis=-1) for g,sl in SLICES.items()}
            for a,b in [('average_eig', 'global_pca'), ('average_eig', 'random'),
                        ('local_eig', 'global_pca'), ('local_eig', 'average_eig'),
                        ('local', 'perp'), ('local', 'global_pca')]:
                r = effect[a] / effect[b]
                lo, hi = np.percentile(np.median(r[sample],axis=1),[2.5,97.5])
                ci.append(dict(panel=tag,amp=eps,numerator=a,denominator=b,
                               median_ratio=np.median(r),lo95=lo,hi95=hi,
                               n_test=SIZE,n_boot=len(sample)))
    save('ci', ci)

def main():
    raw, rows, ratios, checks = [], [], [], {}
    for model, tag, ids, old in [(Story, 'period', 'contexts.npy', 'tangent.csv'),
                                 (Large, 'period15', 'contexts15.npy', 'tangent15.csv')]:
        pred, truth, err = run(model(), tag, ids, old)
        checks[tag] = err
        summarize(tag, pred, truth, raw, rows, ratios)
    save('raw', raw)
    save('scores', rows)
    save('ratios', ratios)
    intervals()
    (HERE/'inter_checks.json').write_text(json.dumps(dict(
        legacy_max_abs_relative_error=checks, direct_head_check_cases=[0,64,127],
        direct_head_rtol=2.e-8, direct_head_atol=1.e-13, amplitudes=AMPS.tolist(),
        description='128 reference + 128 held-out contexts for each model, final residual, '
                    'symmetric signs, forward KL in nats. Scores pool directions within a panel. '
                    'Spearman computed within each context then median across contexts. '
                    'Ranks undefined for isotropic baseline. Keys period=260K, period15=15M.'),
        indent=2), encoding='utf8')

if __name__ == '__main__':
    if sys.argv[1:] == ['--intervals']:
        intervals()
    else:
        main()
