"""Asymptotic prediction from tail-only data, excluding the head's affine span."""
from run import *
from ricci import scalar
from scipy.linalg import null_space
def predict(W,p,k):
    n,d=W.shape
    if not (1<=k<n):return 0,0.
    if k==1:B=np.eye(d)
    elif k>d:
        assert np.linalg.matrix_rank(W[1:k]-W[0])==d
        return 0,0.
    else:B=null_space(W[1:k]-W[0])
    m=B.shape[1]
    if m<2:return m,0.
    b=p[k:]/p[k:].sum()
    Y=(W[k:]-W[0])@B
    s=np.sqrt(b)
    Q,R=np.linalg.qr(s[:,None]*Y)
    Q=np.ascontiguousarray(Q)
    assert np.linalg.cond(R)<1e8
    # Deliberately do not subtract the conditional mean of Y on the tail.
    t=Q.T@(np.einsum('ij,ij->i',Q,Q)/s)
    coef=scalar(Q,s,t)*m*(m-1)/(d*(d-1))
    return m,coef
def trial(label,count=8):
    W,U,Z=data(label)
    sources=[r for p in ROOT.glob(f'results_{label}_*.csv') for r in read(p) if r['trial'] in ('orig','main') and r['K']]
    src={(int(r['index']),r['trial']):r for r in sources}
    out=ROOT/f'limit_{label}.csv'
    rows=read(out) if out.exists() else [];done=set(int(r['index']) for r in rows)
    for i in range(count):
        if i in done:continue
        order=np.argsort(-Z[i]);w=W[order];z=Z[i,order]
        p=prob(z)
        k=int(src[i,'main']['head'])
        t0=time.time()
        m,c=predict(w,p,k)
        for beta in (0,np.log(2),np.log(10),7):
            zz=z.copy();zz[k:]-=beta
            q=prob(zz);tail=q[k:].sum()
            if beta in (0,7):
                r=src[i,('orig' if beta==0 else 'main')]
            else:
                r=evaluate(w,zz,z,full=True,mode='qr',savedir=False)[0]
            K=float(r['K']);RH=float(r['RH'])
            pred=c/tail if tail>0 and m>=2 else ''
            rows.append(dict(model=label,index=i,k=k,m=m,c=c,beta=beta,
               qtail=tail,tv=abs(p-q).sum()/2,K=K,RH=RH,Kpred=pred,
               err=abs(pred-K)/abs(K) if pred!='' and abs(K)>0 else '',
               absRdiff=abs(RH-float(src[i,'orig']['RH'])),
               ratio=abs(K/float(src[i,'orig']['K']))))
        print(label,i,k,m,round(time.time()-t0,1),[r['err'] for r in rows[-4:]],flush=True)
        write(rows,out)
def proof_test():
    import sympy as sp
    t=sp.symbols('t',positive=True)
    p=sp.Matrix([1-t,t/3,t/3,t/3]);answers=[]
    for c in (-1,1):
        W=sp.Matrix([[0,0],[1,0],[0,1],[c,c]])
        X=W-sp.ones(4,1)*(p.T*W)
        G=X.T*sp.diag(*p)*X
        L=X*G.inv()*X.T
        K=sp.factor(sum(p[i]*p[j]*(L[i,j]**3-L[i,j]*L[i,i]*L[j,j]) for i in range(4) for j in range(4))/8)
        answers.append((str(K),str(sp.limit(K*t,t,0))))
    assert [a[1] for a in answers]==['1/4','-1/12']
    rng=np.random.default_rng(815)
    rows=[]
    for d in (3,5,8,13):
        for k in (1,2,d-1,d,d+1,d+3):
            n=d*3+9
            W=rng.normal(size=(n,d));p=prob(W@rng.normal(size=d)/np.sqrt(d))
            m,c=predict(W,p,k)
            for beta in (5,10,15,20):
                z=np.log(p);z[k:]-=beta
                tail=prob(z)[k:].sum()
                K=evaluate(W,z,z,True,'qr')[0]['K']
                rows.append(dict(d=d,k=k,m=m,beta=beta,t=tail,scaled=K*tail,c=c,err=abs(tail*K-c)))
    write(rows,ROOT/'limit_checks.csv')
    err=max(row['err'] for row in rows if row['beta']==20)
    assert err<1.e-4
    (ROOT/'limit_checks.json').write_text(json.dumps(dict(examples=answers,max_abs_err_scaled=err),indent=2),'utf8')
    print(answers,err)
if __name__=='__main__':
    if len(sys.argv)==1:proof_test()
    else:trial(sys.argv[1])
