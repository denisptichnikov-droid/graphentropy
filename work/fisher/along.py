from fisher import *
from large import Story
def run():
    s=Story();W=s.emb*s.final_norm
    knots=np.array(json.loads((HERE/'geo_knots.json').read_text('utf8')))
    assert knots.shape==(16,129,64)
    rows=[]
    for j,path in enumerate(knots):
        probs=softmax(path@W.T)
        increments=np.sqrt(np.sum(np.diff(probs,axis=0)*(np.diff(path,axis=0)@W.T),axis=1))
        l=np.r_[0,np.cumsum(increments)]
        tangent=np.gradient(path,l,axis=0,edge_order=2)
        for i,(u,p,v) in enumerate(zip(path,probs,tangent)):
            g,rr=calc(p,W,u,True)
            x=W-p@W
            v=v/np.sqrt(v@g@v)
            A=solve_triangular(np.linalg.cholesky(g),x.T,lower=True,check_finite=False).T
            y=x@v
            M=A.T@((p*y)[:,None]*A)
            t=A.T@(p*np.einsum('ij,ij->i',A,A))
            along=(np.sum(M*M)-t@(A.T@(p*y**2)))/(4*(len(u)-1))
            rows.append(dict(pair=j,i=i,fraction=l[i]/l[-1],H=H(p),ric_tangent=along,
                D_H=-v@g@u,Hess_H=-1-.5*np.sum(p*y**2*(x@u)),**rr))
    save('along.csv',rows)
if __name__=='__main__':run()
