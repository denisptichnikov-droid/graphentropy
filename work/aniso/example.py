"""Analytic control: W made of positive and negative basis vectors, no training."""
from kernel import *
def example(d,t):
    n=d-1;c=np.cosh(t);s=np.sinh(t)
    W=np.vstack((np.eye(d),-np.eye(d)))
    u=np.zeros(d);u[0]=t
    assert u@u<d
    l,E,R,info=tensor(W,u,block=9)
    radial=s**2*(n*n-1)/(4*(1+n*c)**2)
    cross=-s**2/(4*(1+n*c))
    scalar=(2*radial+(d-2)*cross)/d
    np.testing.assert_allclose([info['grad'],info['scalar']],[radial,scalar],rtol=1.e-9,atol=1.e-9)
    return dict(d=d,t=t,cosh=c,radial=radial,cross=cross,scalar=scalar,error=max(abs(radial-info['grad']),abs(scalar-info['scalar'])))
if __name__=='__main__':
    rows=[example(d,t) for d in (3,4,8,32,64,288) for t in np.linspace(.05,min(np.sqrt(d)*.99,4.),24)]
    rows.append(example(4,np.arccosh(3.)))
    table('analytic.csv',rows)
    print(rows[-1],len(rows),max(r['error'] for r in rows))
