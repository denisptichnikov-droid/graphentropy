"""Two heads, identical intrinsic distances along an axis, different curvatures."""
from kernel import *
def head(kind):
    a=np.log(2)
    b,c=np.sqrt((9/8,1/2) if kind==0 else (5/8,5/2))
    return np.array([[a,b],[a,-b],[-a,c],[-a,-c]])
def curvature(W,u):
    lam,E,R,info=tensor(W,u,block=3)
    g=(E*lam)@E.T
    return g,info['scalar']
def run():
    A,B=head(0),head(1);x=np.array([1.,0.]);a=np.log(2.)
    g,k=curvature(A,x);z,m=curvature(B,x)
    np.testing.assert_allclose(g,z,atol=1.e-14)
    np.testing.assert_allclose(g,np.diag([16*a*a/25,1.]),atol=1.e-14)
    np.testing.assert_allclose([k,m],[7/64,-9/64],atol=1.e-14)
    rows=[]
    for s in np.linspace(-1.4,1.4,281):
        u=s*x;p=softmax(A@u);q=softmax(B@u)
        np.testing.assert_array_equal(p,q)
        y,c=curvature(A,u);w,e=curvature(B,u)
        np.testing.assert_allclose([y[0,0],w[0,0]],(a/np.cosh(a*s))**2,atol=2.e-14)
        arclength=np.arctan(np.sinh(a*s))
        fr=4*np.arcsin(np.linalg.norm(np.sqrt(p)-.5)/2)
        assert abs(fr-abs(arclength))<1.e-12
        shift=.1
        def kld(W):return p@(np.log(p)-np.log(softmax(W@(u+np.array([0,shift])))))
        rows.append(dict(s=s,p1=p[0],p2=p[1],p3=p[2],p4=p[3],H=H(p),ell=arclength,
                         K_A=c,K_B=e,g11=y[0,0],g22_A=y[1,1],g22_B=w[1,1],transverse_A=kld(A),transverse_B=kld(B)))
    table('pair_example.csv',rows)
    print(g,k,m)
if __name__=='__main__':run()
