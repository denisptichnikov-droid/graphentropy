"""Read-only integrity tests. Run with python -B aniso/check.py."""
import ast
from results import *
from kernel import sanity
from large_tensors import CASES
from pair_example import head
def verify():
    for path in OUT.glob('*.py'):ast.parse(path.read_text('utf8'))
    sanity()
    for name,n in [('tstage_points',264*48),('tstage_cal_points',36*48),('gpath_nodes',16*129),
                ('end_all',256*3*2),('natural_15M',32),('natural_260K',512),
                ('transfer_predictions',576),('pair_example',281),('finite_pairs',128*127),
                ('rare',256*6),('bundle',18*8),('head_null_raw',256*(1+4*16))]:
        z=read(name+'.csv')
        assert len(z)==n,(name,len(z),n)
        assert not any(str(v).lower() in ('nan','inf','-inf') for r in z for v in r.values())
    A,B=head(0),head(1);u=np.array([1.,0.])
    np.testing.assert_array_equal(A@u,B@u)
    np.testing.assert_allclose(get_g(softmax(A@u),A)[1],get_g(softmax(B@u),B)[1],atol=1.e-13)
    for W,y in [(A,7/64),(B,-9/64)]:np.testing.assert_allclose(tensor(W,u,block=3)[3]['scalar'],y,atol=1.e-12)
    z=read('gpath_nodes.csv')
    assert (arr(z,'grad')>0).all() and (arr(z,'scal')<0).all() and np.sum(arr(z,'tan')>0)==1919
    full=read('natural_15M.csv')
    for i in CASES:
        for c in ('period','cut'):
            row=sub(full,case=i,cond_name=c)[0]
            with np.load(OUT/'operators'/f'{i}_{c}.npz') as raw:
                R=raw['R'];q=np.sqrt(raw['lam'])*(raw['E'].T@raw['u'])
                np.testing.assert_allclose(q@R@q/(q@q),float(row['grad']),atol=1.e-9)
                np.testing.assert_allclose(np.trace(R)/288,float(row['scalar']),atol=1.e-8)
                assert np.all(raw['lam']>0) and float(raw['err'])<1.e-7
    z=read('entropy_control.csv')
    for tag in ('260K','15M'):
        p=read('natural_'+tag+'.csv')
        assert max(arr(p,'jacerr'))<1.e-6
        m=[r for path in OUT.glob('match_'+tag+'_*.csv') for r in read(path)]
        assert len(m)==256
        for cond in ('cut','short'):
            for mode,tail in [('original',''),('matched','_match')]:
                r=sub(z,model=tag,mode=mode,key='positive')[0]
                assert np.sum(arr(m,cond+tail)>0)==int(r[cond+'_positive'])
    trial=read('transfer_predictions.csv')
    for r in read('transfer_metrics.csv'):
        p=sub(trial,target=r['target'])
        if r['size']!='all':p=sub(p,size=r['size'])
        np.testing.assert_allclose(np.mean(abs(arr(p,'actual')-arr(p,r['method']))),float(r['mae']),atol=1.e-12)
    for seed in range(501,509):
        z=read(f'runs_{seed}.csv');assert len(z)==44
        for size in (384,768,1536,3072):
            x=sub(z,size=size)
            for t in ('test','test_kl'):
                np.testing.assert_allclose(np.diff(arr(x,t))[1:],arr(sub(trial,target=t,size=size,seed=seed),'actual'))
    assert np.all(arr(sub(read('head_null_raw.csv'),mode='gaussian'),'K')<0)
    assert np.all(arr(sub(read('head_null_raw.csv'),mode='gaussian'),'R_H')>0)
    assert np.sum(arr(sub(read('rare.csv'),top=66,beta=7),'K')>0)==13
    print('OK: analytical controls, exact tensors, paths, sign controls, finite KL, endings, 32 trials, forecasts')
if __name__=='__main__':verify()
