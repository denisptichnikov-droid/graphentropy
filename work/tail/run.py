from model import *
from ricci import *
import csv,os
def write(rows,dest):
    tmp=dest.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    os.replace(tmp,dest)
def read(dest):
    with dest.open(encoding='utf-8') as f:return list(csv.DictReader(f))
def run(label,n=48,sc=8,part=0,parts=1):
    W,U,Z=data(label,n)
    V,d=W.shape
    out=ROOT/f'results_{label}_{part}.csv'
    rows=read(out) if out.exists() else []
    done=set(int(r['index']) for r in rows)
    t0=time.time()
    for i in range(part,n,parts):
        if i in done: continue
        order=np.argsort(-Z[i],kind='stable')
        z=Z[i,order]
        p=prob(z)
        w=W[order]
        k0=V-tail_len(p,.001)
        scores=''
        for name,k,zz in branches(z,d):
            n1=len(zz)
            q=prob(zz)
            assert np.all(np.diff(zz)<=0)
            tv=(abs(p[:n1]-q).sum()+p[n1:].sum())/2
            start=time.time()
            full=i<sc and name in ('orig','main','top','tiny','rank','hard')
            # The fixed original direction is the hidden vector -u iff no logit bias.
            stat,lev,partRH=evaluate(w[:n1],zz,z[:n1],full=full,savedir=label!='GPT2')
            if name=='orig':
                lev0=lev
                RH0=partRH
            j=k if name!='top' else k0
            meta=dict(model=label,index=i,period=(int(i%2==0) if label in SHA or label=='260K' else -1),d=d,V=V,trial=name,
                n1=n1,head=k,base_tail=p[j:].sum(),mass001=p[k0:].sum(),head001=k0,TV=tv,
                oldH=-p@np.log(p),H=-q@np.log(q),peak=q.max(),pmax_tail=p[j] if j<V else 0.,
                oldlev=lev0[j:].sum()/d,newlev=lev[j:].sum()/d,
                RHshare=abs(RH0[j:]).sum()/abs(RH0).sum(),RHsigned=RH0[j:].sum(),
                min_keep=int(j<=d),seconds=time.time()-start)
            rows.append({**meta,**stat})
            if name in ('orig','main','top'):
                scores+=f" {name} {stat['RH']:.4g} / "+(f"{stat['K']:.4g}" if full else '-')
        write(rows,out)
        print(label,i,k0,scores,f" {time.time()-t0:.2f} s",flush=True)
if __name__=='__main__':run(sys.argv[1],*[int(x) for x in sys.argv[2:]])
