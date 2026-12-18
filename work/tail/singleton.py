"""One retained token. The matched-TV intervention is identical up to a constant."""
from run import ROOT, np, data, prob, tail_len, write, sys
from math import log,log1p

def forecast(W,z):
    # The leader has row 0 after translation. On the tail E_b zz^T = I.
    d=W.shape[1];b=prob(z[1:]);s=np.sqrt(b)
    Q,R=np.linalg.qr(s[:,None]*(W[1:]-W[0]))
    assert np.linalg.cond(R)<1e10
    Q=np.ascontiguousarray(Q)
    h=Q.T@(np.einsum('ij,ij->i',Q,Q)/s)
    mu=Q.T@s;nu=Q.T@(s*np.log(b))
    def scaled(v):
        assert np.linalg.norm(v)>1e-14
        v=v/np.linalg.norm(v)
        r=Q@v;A=Q.T@(Q*(r/s)[:,None])
        return (np.sum(A*A)-h@(Q.T@(r*r/s)))/(4*(d-1))
    t0=prob(z)[1:].sum()
    L0=log(t0)-log1p(-t0)
    L=L0-7;t=1/(1+np.exp(-L))
    return dict(mass=t0,mass_after=t,norm_mu=np.linalg.norm(mu),leading=scaled(mu),
                pred=scaled(mu*L+nu)/t,pred_fixed=scaled(mu*L0+nu)/t)
def main(labels):
    out=[]
    for lab in labels:
        W,U,Z=data(lab)
        for i,z in enumerate(Z):
            j=z.argmax()
            if prob(z)[j]<.999:continue
            o=np.argsort(-z)
            assert len(z)-tail_len(prob(z[o]),.001)==1
            r=forecast(W[o],z[o]);out.append(dict(model=lab,index=i,**r))
            print(lab,i,r,flush=True)
    if out:write(out,ROOT/'one_leader.csv')
if __name__=='__main__':main(sys.argv[1:] or ['42M','110M'])
