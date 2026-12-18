"""Additional pretrained families. No Rfix for GPT-2 due to its logit bias.
Run from the tail folder. The first 2 cases per rank group are selected using
only original probabilities, before measuring their scalar curvature.
"""
from run import ROOT,read,write,data,prob,tail_len,evaluate,np,sys,time

def measure(label,n=48):
    W,U,Z=data(label,n)
    V,d=W.shape
    orders=np.argsort(-Z[:n],axis=1,kind='stable')
    ks=np.array([V-tail_len(prob(z[o]),1e-3) for z,o in zip(Z[:n],orders)])
    panel=set(int(i) for mask in [ks<=d,ks>d] for i in np.flatnonzero(mask)[:2])
    path=ROOT/f'external_{label}.csv'
    rows=read(path) if path.is_file() else []
    done=set(int(r['index']) for r in rows)
    print(label,'scalar subset',sorted(panel),flush=True)
    for i in range(n):
        if i in done: continue
        st=time.perf_counter()
        o=orders[i];z=Z[i,o];w=W[o];p=prob(z)
        k=ks[i];tail=p[k:].sum()
        main=z.copy();main[k:]-=7
        weak=z.copy();weak[k:]-=np.log(2)
        tv=abs(prob(main)-p).sum()/2
        top=z.copy();top[0]+=np.log1p(tv/p[0])-np.log1p(-tv/(1-p[0]))
        assert abs(abs(prob(top)-p).sum()/2-tv)<1e-11
        tests=[('orig',z),('main',main),('top',top),('weak',weak)]
        if i<8:
            extra=z.copy();extra[d//2:]-=7
            tests.append(('half_rank',extra))
        rank=''
        if i in panel:
            rank=int(np.linalg.matrix_rank(w[1:k]-w[0])) if k>1 else 0
            assert rank==min(k-1,d)
        scores=[]
        for trial,zz in tests:
            q=prob(zz)
            full=i in panel and trial in ('orig','main')
            geo,l,_=evaluate(w,zz,z,full=full,savedir=False)
            scores.append(geo['RH'])
            j=k if trial!='half_rank' else d//2
            if trial=='orig':lev=l.copy()
            rows.append(dict(model=label,index=i,d=d,V=V,trial=trial,head=j,rank=rank if j==k else '',
                 mass=p[j:].sum(),mass1=q[j:].sum(),oldlev=lev[j:].sum()/d,
                 TV=abs(p-q).sum()/2,KL=p@(np.log(p)-np.log(q)),
                 H=-q@np.log(q),peak=q.max(),**geo))
        write(rows,path)
        print(label,i,k,*[round(x,6) for x in scores],round(time.perf_counter()-st,2),flush=True)

if __name__=='__main__':
    for model in sys.argv[1:]:
        assert model in ('Smol','GPT2')
        measure(model)
