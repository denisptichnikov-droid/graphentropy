"""Audit the archived forecast against the later interventions without loading a model."""
from comparison import ROOT,read,forecast_score,write
from math import isclose,exp,log,log1p

def check():
    raw=[r for p in ROOT.glob('results_110M_*.csv') for r in read(p)]
    db={(int(r['index']),r['trial']):r for r in raw}
    assert len(db)==len(raw)==48*6+3
    rows=[dict(model='110M',index=i,k=int(db[i,'main']['head']),main=float(db[i,'main']['RH']),
            fixed=float(db[i,'main']['Rfix']),before=float(db[i,'orig']['RH'])) for i in range(48)]
    fx=read(ROOT/'forecast_110M_48.csv')
    assert fx[:8]==read(ROOT/'forecast_110M.csv')
    assert [int(r['index']) for r in fx]==[r['index'] for r in rows if 2<=r['k']<=768]
    for r in fx:
        i=int(r['index'])
        t=float(db[i,'main']['mass001'])
        L=log(t)-log1p(-t)
        assert isclose(L,float(r['logodds0']),abs_tol=1e-10)
        for key,x in [('pred',L-7),('pred_fixed',L)]:
            p=sum(float(r['c'+str(j)])*x**j for j in range(3))
            assert abs(float(r[key])-p)<1.e-10
    for part in (fx[:8],fx[8:],fx):
        score,out=forecast_score(part,rows)
        print(score)
    assert score['n']==44 and score['sign']==44 and score['change']==44
    assert score['max_error']<.0033 and score['med_error']<.00015
    write(ROOT/'validation_110M.csv',out)
    return score
if __name__=='__main__':check()
