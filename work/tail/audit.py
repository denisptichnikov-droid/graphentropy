from run import *
from ricci import frame
def audit(label):
    W,U,Z=data(label)
    allrows=[r for p in ROOT.glob(f'results_{label}_*.csv') for r in read(p)]
    out=ROOT/f'audit_frames_{label}.csv'
    rows=[]
    for trial in ['orig','main']:
        selected=[r for r in allrows if r['trial']==trial and r['K']]
        assert selected
        src=max(selected,key=lambda r:float(r['cond']))
        i=int(src['index']);k=int(src['head'])
        # Reverse the sort order and use SVD on the centered weighted matrix.
        order=np.argsort(-Z[i],kind='stable')
        z=Z[i].copy()
        z[order[k:]]-=7
        order=order[::-1];p=prob(z[order]);w=W[order]
        s=np.sqrt(p);n,d=w.shape
        Q,lo,cond,_=frame(s[:,None]*(w-p@w),s,'svd')
        Q=np.ascontiguousarray(Q)
        lev=(Q*Q).sum(1)
        v=Q.T@(s*(z[order]-p@z[order]));v/=np.linalg.norm(v)
        b=lev/s;b-=s*(s@b)+Q@(Q.T@b)
        a=Q*((Q@v)/s)[:,None]
        a-=s[:,None]*(s@a)[None,:]+Q@(Q.T@a)
        RH=.25+(b@(a@v)-(a*a).sum())/(4*(d-1))
        # Gauss inside the radius-two sphere. N=I-ss^T-P, P=QQ^T.
        norm=0.
        block=768
        for j in range(0,n,block):
            sl=slice(j,j+block)
            for l in range(j,n,block):
                col=slice(l,l+block)
                P=Q[sl]@Q[col].T
                N=-P-np.outer(s[sl],s[col])
                if l==j: N.flat[::(N.shape[1]+1)]+=1
                norm+=(1 if l==j else 2)*np.einsum('ij,ij,ij,j->i',P,P,N,1/s[col])@(1/s[sl])
        K=.25+(b@b-norm)/(4*d*(d-1))
        row=dict(model=label,index=i,trial=trial,cond=cond,K=K,RH=RH,
                 K_err=abs(K-float(src['K']))/(1+abs(K)),
                 RH_err=abs(RH-float(src['RH']))/(1+abs(RH)))
        print(row,flush=True)
        assert max(row['K_err'],row['RH_err'])<1e-5
        rows.append(row)
    write(rows,out)
if __name__=='__main__':audit(sys.argv[1])
