"""Transfer from period-final to period-removed contexts, with fixed reference tensors.

python -B transfer_f.py
The three test conditions contain the same 128 held-out stories per checkpoint.
All five sets of reference statistics are obtained once on 128 disjoint period
windows. Projection to the tangent plane uses the test residual only.
"""
import os
for env_key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[env_key] = '1'
import csv, json, time
from intervene import HERE, LM, SIZE, Story, Large, np, metric, top, unit, kld, basis

AMPS = np.array([.01, .10])
METHODS = ('average_F', 'uniform_W', 'source_F', 'global_pca', 'pooled_p')
RANK = 3

def save(name, rows):
    with (HERE / ('transf_' + name + '.csv')).open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def load_states(s, ids):
    return np.concatenate([s.forward(block)[1][-1][:, -1].copy()
                           for block in np.array_split(ids, 8)])

def cov(W, p):
    X = W - (p @ W)
    X *= np.sqrt(p[:, None])
    return X.T @ X

def previous(panel):
    old = {}
    with (HERE/'inter_raw.csv').open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            if r['panel'] != panel or float(r['amp']) not in AMPS:
                continue
            old[int(r['case']), float(r['amp']), r['group'], int(r['axis'])] = float(r['kl'])
    return old

def run(s, panel, idsfile, raw):
    t0 = time.perf_counter()
    ids = np.load(LM / idsfile, allow_pickle=False)
    assert ids.shape == (2*SIZE, 24) and len(set(ids[:, -1])) == 1
    r = load_states(s, ids[:SIZE])
    W = s.emb * s.final_norm
    pbar = np.zeros(len(W))
    sources = []
    for h in r:
        F, _, p, _ = metric(h, W)
        pbar += p / SIZE
        sources.append(F)
    avg = np.mean(sources, axis=0)
    ref = unit(r)
    # The normalized derivative on the tangent plane is a scalar times I.
    # Constant multipliers have no effect on eigenvectors at fixed h.
    uniform = cov(W, np.full(len(W), 1./len(W)))
    pooled = cov(W, pbar)
    print(panel, 'reference fixed', round(time.perf_counter()-t0, 2), flush=True)
    old = previous(panel)
    rel = []
    out = {}
    for condition, test in [('period', ids[SIZE:]), ('removed', ids[SIZE:, :-1]),
                            ('short_period', ids[SIZE:, 1:])]:
        residuals = load_states(s, test)
        ntypes = len(set(test[:, -1]))
        assert ntypes > 1 if condition == 'removed' else ntypes == 1
        results = np.empty((len(AMPS), SIZE, len(METHODS), RANK))
        for i, h in enumerate(residuals):
            hhat = unit(h)
            V = np.vstack([top(avg, hhat), top(uniform, hhat), top(sources[i], hhat),
                           basis(ref, hhat), top(pooled, hhat)])
            assert V.shape == (len(METHODS)*RANK, s.dim)
            assert abs(V@hhat).max() < 1.e-9
            assert abs(np.linalg.norm(V, axis=1)-1.).max() < 1.e-9
            for block in np.split(V,len(METHODS)):
                assert abs(block@block.T - np.eye(RANK)).max() < 1.e-9
            # Complete RMS normalization and output head, both signs and amplitudes.
            shift = (np.array([-1.,1.])[None,:,None,None] *
                     AMPS[:,None,None,None] * np.linalg.norm(h) * V)
            z = s.readout(np.vstack([h[None], (h+shift).reshape(-1,s.dim)]))
            y = kld(z[:1],z[1:]).reshape(len(AMPS),2,len(METHODS),RANK).mean(axis=1)
            assert np.all(y>0) and np.isfinite(y).all()
            results[:,i] = y
            for a, amp in enumerate(AMPS):
                for m, method in enumerate(METHODS):
                    raw.append(dict(panel=panel,condition=condition,amp=amp,case=i,
                                    last_token=int(test[i,-1]),method=method,
                                    kl_1=y[a,m,0], kl_2=y[a,m,1], kl_3=y[a,m,2],
                                    mean_kl=y[a,m].mean()))
                    group = dict(average_F='average_eig', source_F='source_eig',
                                 global_pca='global_pca').get(method)
                    if condition == 'period' and group is not None:
                        legacy = [old[i,amp,group,j+1] for j in range(RANK)]
                        rel.append(abs(y[a,m].mean()/np.mean(legacy)-1))
        print(panel, condition, ntypes, 'last token types',
              'seconds', round(time.perf_counter()-t0,2), flush=True)
        out[condition] = results.mean(axis=-1)
    assert max(rel) < 1.e-7, max(rel)
    return out, dict(max_inter_relative_error=float(max(rel)),
                     ntypes_period=len(set(ids[SIZE:,-1])),
                     ntypes_removed=len(set(ids[SIZE:,-2])),
                     ntypes_short_period=len(set(ids[SIZE:,1:][:,-1])),
                     unique_short_period=len(np.unique(ids[SIZE:,1:],axis=0)),
                     unique_removed=len(np.unique(ids[SIZE:,:-1],axis=0)))

def summarize(panel, out, rows, paired, lengths):
    samples = np.random.default_rng(349).integers(0,SIZE,size=(10000,SIZE))
    def ci(a):
        med = np.median(a)
        lo, hi = np.percentile(np.median(a[samples],axis=1),[2.5,97.5])
        return dict(median_ratio=med, lo95=lo, hi95=hi, wins=int(np.sum(a>1)),
                    n=SIZE, n_boot=len(samples))
    for a, amp in enumerate(AMPS):
        for m, other in enumerate(METHODS[1:], 1):
            relative = {}
            for condition, y in out.items():
                num, den = y[a,:,0], y[a,:,m]
                ratio = num / den
                relative[condition] = ratio
                rows.append(dict(panel=panel, amp=amp, condition=condition,
                                 numerator='average_F', denominator=other,
                                 **ci(ratio), median_num=np.median(num), median_den=np.median(den)))
            paired.append(dict(panel=panel, amp=amp,
                               numerator='average_F', denominator=other,
                               **ci(relative['removed'] / relative['period'])))
            for first, second in [('removed','short_period'),('short_period','period')]:
                lengths.append(dict(panel=panel, amp=amp, first=first, second=second,
                                    numerator='average_F', denominator=other,
                                    **ci(relative[first]/relative[second])))

def main():
    raw, rows, paired, lengths, checks = [], [], [], [], {}
    for cls, tag, file in [(Story, 'period', 'contexts.npy'),
                           (Large, 'period15', 'contexts15.npy')]:
        out, checks[tag] = run(cls(), tag, file, raw)
        summarize(tag, out, rows, paired, lengths)
    save('raw', raw)
    save('ratios', rows)
    save('change', paired)
    save('length', lengths)
    checks['design'] = {
        'description': 'Averages forward KL over both signs and three unit tangent axes. '
                       'Ratios use averages within test context. Bootstrap 128 whole paired '
                       'test contexts, conditional on fixed reference contexts and directions. '
                       'transf_change is (average_F / control)_removed / (average_F / control)_period. '
                       'transf_length is (average_F / control)_first / (average_F / control)_second.',
        'period': '260K', 'period15': '15M',
        'average_F': 'mean of 128 raw residual Fisher matrices at period-final reference contexts',
        'uniform_W': 'covariance of gain-scaled head weights under uniform token probabilities',
        'source_F': 'one reference residual Fisher matrix, paired by reference/test index',
        'global_pca': 'PCA on 128 normalized residuals from period-final reference contexts',
        'pooled_p': 'covariance of gain-scaled head weights under mean reference prediction',
        'projection': 'Euclidean tangent to the query residual sphere, then top three axes',
        'removed': 'same held-out stories with only final token (period) removed, no refit',
        'short_period': 'same held-out stories with only first token removed, retain period, no refit'
    }
    (HERE/'transf_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')

if __name__ == '__main__':
    main()
