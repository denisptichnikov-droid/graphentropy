"""The learned predictor gets labels on separate texts of other models, never the final test windows."""
from probe import *
from forecast import analyze
r=np.random.default_rng(800)
used=r.choice(len(valid),192,False)
pool=np.delete(valid,used,axis=0)
a=pull(pool,384,655)
b=pull(test,384,100)
c=pull(valid,192,800)
assert not set(map(tuple,a[0])) & (set(map(tuple,b[0]))|set(map(tuple,c[0])))
z=read('evolution.csv')
for row in z:
    with np.load(C/(row['seed']+'_'+row['regime'])/(row['step']+'.npz')) as file:
        p=dict(file)
    row['cal_test'],row['cal_test_kl'],_ = evaluate(p,a)
write('disjoint_evolution.csv',z)
analyze(True)
