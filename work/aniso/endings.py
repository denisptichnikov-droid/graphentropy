"""Exact radial contraction at all endings. Draw no directions, omit full tensor for extra points."""
from kernel import *
def run(tag,job=0,jobs=1):
    big=tag=='15M';m=Large() if big else Story();W=m.emb*m.final_norm
    ids=np.load(D/('contexts15.npy' if big else 'contexts.npy'))
    path=OUT/'ends';path.mkdir(exist_ok=True)
    t0=time.time()
    for start in range(job*16,len(ids),16*jobs):
        file=path/f'{tag}_{start}.csv'
        if file.exists():continue
        rows=[]
        for cond,panel in [('period',ids),('short',ids[:,1:]),('cut',ids[:,:-1])]:
            seq=panel[start:start+16]
            z,hs=m.forward(seq)
            for i,h in enumerate(hs[-1][:,-1]):
                p=softmax(z[i,-1]);u=norm(h)
                _,r=calc(p,W,u,full=False,validate=False)
                rows.append(dict(model=tag,id=start+i,ending=cond,last=int(seq[i,-1]),H=H(p),pmax=p.max(),
                          RH=r['ric_grad'],gradH=r['gradH'],cond=r['condition']))
        table(file,rows);print(tag,start,round(time.time()-t0,1),flush=True)
if __name__=='__main__':run(sys.argv[1],*[int(x) for x in sys.argv[2:]])
