"""Quick verification from saved tables. Read-only."""
from summarize import *
import ast
def verify():
    for path in HERE.glob('*.py'):ast.parse(path.read_text('utf8'))
    assert len(list((D/'states').glob('*/*.npz')))==264
    for name,n in [('pointwise',29568),('training',264),('weighted_points',3168),('predictions',432),
                   ('geo_paths',2064),('along',2064),('depth_260K',640),('depth_15M',384),
                   ('replace_260K',128),('replace_15M',64),('inter_raw',50688)]:
        rows=load(name+'.csv')
        assert len(rows)==n,(name,len(rows))
        assert not any(str(v).lower() in {'nan','inf','-inf'} for r in rows for v in r.values())
    paths=load('geo_pairs.csv')
    assert (a(paths,'L_opt_upper')>=a(paths,'L_opt')).all()
    assert (a(paths,'L_opt')>=a(paths,'d_FR')).all()
    assert (a(paths,'H_bump')>.01).sum()==15
    assert (a(paths,'logit_residual_mid')>.07).all()
    assert np.max(a(paths,'certified_gap_rel'))<.000196
    z=load('along.csv')
    assert (a(z,'ric_tangent')>0).sum()==1919
    assert (a(z,'scal_norm')<0).all() and (a(z,'ric_grad')>0).all()
    z=load('calibration.csv')
    tmp=f(z,step=800)
    from net import inputs,probe,lookup,T,C,forward
    cloud=inputs(probe[probe[:,T-1]==lookup[' ']],112,735)[0]
    for seed in range(101,113):
        with np.load(C/f'{seed}_small'/'800.npz') as raw:
            pars={k:v.astype(float) for k,v in raw.items()}
        logits=forward(pars,cloud)[0][:,-1]
        for fold in (0,1):
            fit=f(tmp,seed=seed,fold=fold,regime='small')
            assert len(fit)==56 and np.std(a(fit,'beta'))<1.e-10
            other=f(tmp,seed=seed,fold=1-fold)
            pred=f(other,regime='small')
            target=f(other,regime='wide')
            assert not ({x['case'] for x in fit}&{x['case'] for x in pred})
            beta=float(fit[0]['beta'])
            ix=a(pred,'case').astype(int)
            np.testing.assert_allclose(H(softmax(logits[ix]*beta)).mean(),a(target,'H').mean(),atol=1.e-10,rtol=0.)
            ix=a(fit,'case').astype(int)
            np.testing.assert_allclose(H(softmax(logits[ix]*beta)),a(fit,'matchedH'),atol=1.e-10,rtol=0.)
        b=f(tmp,seed=seed,regime='small');c=f(tmp,seed=seed,regime='wide')
        assert np.median(a(b,'scal'))<np.median(a(c,'scal'))
        assert np.median(a(b,'match_scal'))>np.median(a(c,'match_scal'))
    z=load('predictions.csv');old=read('disjoint_predictions.csv')
    for k in ('delta','trio','history','centered_trio','centered_history'):
        np.testing.assert_allclose(a(z,k),a(old,k),atol=1.e-10)
    for r in f(load('forecast.csv'),regime='both'):
        cases=f(z,target=r['target'])
        np.testing.assert_allclose(abs(a(cases,r['model'])-a(cases,'delta')).mean(),float(r['mae']),atol=1.e-12)
    z=load('transf_ratios.csv')
    for m in ['period','period15']:
        ratios=f(z,panel=m,amp=.01,denominator='uniform_W')
        assert float(f(ratios,condition='short_period')[0]['median_ratio'])>3
        assert float(f(ratios,condition='removed')[0]['median_ratio'])<.7
    assert max(a(load('sphere_tests.csv'),'err'))<1.e-9
    assert json.loads((HERE/'shell_test.json').read_text('utf8'))['max_error']<1.e-8
    for tag in ('260K','15M'):
        z=load('depth_'+tag+'.csv')
        assert max(a(z,'gauss_err'))<1.e-7
        assert max(a(z,'ortho'))<1.e-6
    print('OK: models, tables, Fisher curvature tests, paths, training controls, transfer and prior forecasts')
if __name__=='__main__':verify()
