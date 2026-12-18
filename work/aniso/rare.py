from kernel import *
from head_null import ricci
def run():
    m=Story();W=m.emb*m.final_norm
    U=norm(m.forward(np.load(D/'contexts.npy'))[1][-1][:,-1])
    rows=[]
    for j,u in enumerate(U):
        z=W@u;p=softmax(z);inds=np.argsort(-p)
        for k,beta in [(512,0),(128,7),(66,7),(66,12),(65,7),(65,12)]:
            zb=z.copy();zb[inds[k:]]-=beta
            q=softmax(zb);assert q.min()>0 and np.array_equal(np.argsort(-q),inds)
            s=np.sqrt(q)[:,None];x=s*(W-q@W)
            sv=np.linalg.svd(x,compute_uv=False)
            assert sv[-1]/sv[0]>1.e-10
            Q=np.linalg.qr(np.column_stack([s,x]),mode='reduced')[0][:,1:]
            v=Q.T@(s[:,0]*(zb-q@zb));v/=np.linalg.norm(v)
            R=ricci(Q/s,q)
            K=np.trace(R)/len(u)
            rows.append(dict(case=j,top=k,beta=beta,TV=abs(p-q).sum()/2,Hdiff=H(q)-H(p),K=K,RH=v@R@v,cond=(sv[0]/sv[-1])**2))
    table('rare.csv',rows)
    for k,b in ((512,0),(128,7),(66,7),(66,12),(65,7),(65,12)):
        z=[r for r in rows if r['top']==k and r['beta']==b]
        print(k,b,sum(w['K']>0 for w in z),[round(np.median([w[t] for w in z]),9) for t in ('TV','Hdiff','K','RH')])
if __name__=='__main__':run()
