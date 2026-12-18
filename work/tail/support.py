"""Exploratory design. Look at up to four full-rank and four low-rank heads.
Selection uses only number of retained tokens, not curvature values."""
from run import *
def check(label):
    W,U,Z=data(label);d=W.shape[1];V=len(W)
    cache={(int(r['index']),r['trial']):r for f in ROOT.glob(f'results_{label}_*.csv') for r in read(f)}
    out=ROOT/f'support_{label}.csv'
    rows=read(out) if out.exists() else []
    for group in ('low','full'):
        indices=[i for i in range(48) if (int(cache[i,'main']['head'])>d)==(group=='full')][:4]
        for i in indices:
            if any(int(r['index'])==i for r in rows):continue
            k=int(cache[i,'main']['head'])
            o=np.argsort(-Z[i]);w=W[o];z=Z[i,o]
            rank=int(np.linalg.matrix_rank(w[1:k]-w[0])) if k>1 else 0
            assert rank==min(k-1,d)
            Ks={}
            for tr,k0,zz in branches(z,d):
                if tr not in ('orig','main','hard'):continue
                r=cache[i,tr]
                Ks[tr]=float(r['K']) if r['K'] else evaluate(w[:len(zz)],zz,z[:len(zz)],True,'qr',savedir=False)[0]['K']
            rows.append(dict(group=group,index=i,head=k,d=d,rank=rank,K0=Ks['orig'],K1=Ks['main'],
                          ratio=abs(Ks['main']/Ks['orig']),hard=Ks.get('hard','')))
            write(rows,out)
            print(label,i,k,rows[-1]['ratio'],flush=True)
if __name__=='__main__':check(sys.argv[1])
