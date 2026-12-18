"""Post hoc illustration, no tokens removed. Only a fixed output bias changes.
At this *single* context, choose the set once, then fix throughout the family
p_beta(u)=softmax(Wu-beta*1_tail). The Fisher gradient of H now requires
projecting the centered log probabilities onto the score tangent space.
"""
from head_null import D,np,norm,softmax,Story,H,ricci,OUT,csv
def main():
    s=Story();W=s.emb*s.final_norm
    ids=np.load(D/'contexts.npy')
    i=23
    u=norm(s.forward(ids[i:i+1])[1][-1][0,-1])
    z=W@u;p=softmax(z)
    tail=np.ones(len(p));tail[np.argsort(-p,kind='stable')[:66]]=0.
    rows=[]
    for beta in [0,.5,1.,2.,3.,4.,5.,6.,7.,8.,9.,10.,11.,12.,13.,14.,16.,18.,20.,24.]:
        zb=z-beta*tail;q=softmax(zb);scale=np.sqrt(q)[:,None]
        assert np.min(q)>0 and (np.argsort(-q)==np.argsort(-p)).all()
        X=scale*(W-q@W)
        Q=np.linalg.qr(np.column_stack([scale,X]),mode='reduced')[0][:,1:]
        y=scale.ravel()*(zb-q@zb)
        v=Q.T@y
        v/=np.linalg.norm(v)
        R=ricci(Q/scale,q)
        d=len(u)
        # Independent check via the second fundamental form in the sphere.
        A=Q/scale
        B=scale*(A[:,:,None]*A[:,None,:]).reshape(len(p),d*d)
        B-=scale@np.eye(d).reshape(1,-1)
        B-=Q@(Q.T@B)
        B=B.reshape(len(p),d,d)
        tr=np.trace(B,axis1=1,axis2=2)
        K2=.25+(tr@tr-np.sum(B**2))/(4*d*(d-1))
        Hv=B@v
        R2=.25+(tr@(Hv@v)-np.sum(Hv**2))/(4*(d-1))
        K=np.trace(R)/d;rh=v@R@v
        assert np.isclose(K,K2,rtol=1.e-7,atol=1.e-8)
        assert np.isclose(rh,R2,rtol=1.e-7,atol=1.e-8)
        rows.append(dict(case=i,vocab=len(p),rank=np.linalg.matrix_rank(X),beta=beta,factor=np.exp(-beta),
                         tail_mass=q@tail,min_p=q.min(),TV=abs(q-p).sum()/2,delta_H=H(q)-H(p),
                         K=K,R_H=rh,gauss_K=K2,gauss_R_H=R2,condition_g=np.linalg.cond(X)**2))
        print(beta,round(K,5),round(rh,5),round(abs(q-p).sum()/2,10))
    with open(OUT/'head_drop_soft.csv','w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
