"""Independent training runs on four intermediate pool sizes. Never write into the old lab."""
from kernel import *
import net,probe
from tstage import contexts
def evalset():
    used=np.random.default_rng(100).choice(len(net.test),384,False)
    held=probe.pull(np.delete(net.test,used,axis=0),384,50201)
    assert not set(map(tuple,held[0])) & set(map(tuple,net.test[used,:-1]))
    return held
def features(pars,x,sign):
    p={k:v.astype(float) for k,v in pars.items()}
    z,hs,_=net.forward(p,x)
    probs=softmax(z[:,-1]);W=p['out'].T
    ranks=[];rad=[];scale=[]
    for j,(u,q) in enumerate(zip(norm(hs[-1][:,-1]),probs)):
        g,s,R=calc(q,W,u,return_tensor=True)
        lam,E=np.linalg.eigh(g)
        O=np.linalg.cholesky(g).T@E/np.sqrt(lam)
        B=O.T@R@O;B=.5*(B+B.T)
        y=np.sqrt(lam)*(E.T@u)
        y=y/np.linalg.norm(y)
        yy=sign[j]*y
        val=y@B@y
        z1=np.sum(yy*(yy@B),axis=1)
        ranks.append(np.mean(z1<val)+.5*np.mean(z1==val))
        rad.append(s['ric_grad']);scale.append(s['scal_norm'])
    return dict(H48=np.median(H(probs)),rank=np.mean(ranks),rad=np.median(rad),scalar=np.median(scale))
def run(job=0,jobs=1):
    test=evalset()
    val=probe.pull(net.valid,192,800)
    x,_=contexts()
    rng=np.random.default_rng(413852)
    rng.normal(size=(len(x),256,net.d))
    sign=rng.choice([-1.,1.],size=(len(x),256,net.d))
    start=time.time()
    for sd in range(501+job,509,jobs):
        order=np.random.default_rng(sd+90000).permutation(net.train)
        rows=[]
        for size in (384,768,1536,3072):
            pool=order[:size]
            tx,ty=net.inputs(pool,192,1200)
            p=net.init(sd);rng=np.random.default_rng(sd+80000)
            m={k:np.zeros_like(v) for k,v in p.items()};b={k:v.copy() for k,v in m.items()}
            for i in range(801):
                if i%80==0:
                    tl=net.nll(net.forward(p,tx)[0],ty)
                    a,v,_=probe.evaluate(p,val);y,w,_=probe.evaluate(p,test)
                    rows.append(dict(seed=sd,size=size,step=i,train=tl,val=a,val_kl=v,test=y,test_kl=w,**features(p,x,sign)))
                if i==800:break
                z=pool[rng.integers(len(pool),size=net.B)]
                loss,gr,_=net.trainstep(p,z[:,:-1],z[:,1:]);lr=.003*min((i+1)/25,1.)
                for k in p:
                    g=gr[k];m[k]=.9*m[k]+.1*g;b[k]=.98*b[k]+.02*g*g
                    p[k]-=lr*((m[k]/(1-.9**(i+1)))/(np.sqrt(b[k]/(1-.98**(i+1)))+1e-8)+.02*p[k])
            print(sd,size,round(time.time()-start,1),flush=True)
        table('runs_'+str(sd)+'.csv',rows)
if __name__=='__main__':run(*[int(x) for x in sys.argv[1:]])
