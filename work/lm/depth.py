from net import D,np,sys,json,write,read,time
from probe import kld,spectral
from cloud import measure
from scipy.spatial.distance import cdist
sys.path.insert(0,str(D.parent/'lm_pretrain'))
from stories import Story
def unit(X):return X/np.maximum(np.linalg.norm(X,axis=-1,keepdims=True),1.e-16)
def windows_story(s):
    p=D/'contexts.npy'
    if p.exists():return np.load(p,allow_pickle=False)
    records=[json.loads(line)['text'] for line in (D.parent/'lm_data'/'stories_validation.jsonl').read_text('utf8').splitlines()]
    periods=s.lookup[b'.'];x=[]
    for r in records:
        a=s.encode(r[:230])
        j=a.index(periods,23,len(a)-2)
        x.append(a[j-23:j+1])
    ids=np.array(x)
    assert ids.shape==(256,24) and len(set(ids[:,-1]))==1
    print('Unique',len(np.unique(ids,axis=0)))
    np.save(p,ids)
    return ids
def reconstruct(X): # compare local vs global tangent approximation on fresh points 
    X=unit(X);tr=X[:128];test=X[128:]
    near=np.argsort(cdist(test,tr),axis=1)[:,:16]
    def residual(Z):
        a=Z.mean(1,keepdims=True)
        directions=np.linalg.svd(Z-a,full_matrices=False)[2][:,:3]
        v=test-a[:,0]
        proj=np.einsum('bij,bj->bi',directions,v)
        return float(((v*v).sum(1)-(proj*proj).sum(1)).mean())
    return dict(local_mse=residual(tr[near]),global_mse=residual(tr[None]))
def shuffle(x,rng):
    # Random left rotation in the subspace orthogonal to the all-ones vector.
    c=x.mean(0)
    _,s,r=np.linalg.svd(x-c,full_matrices=False)
    rank=min(len(x)-1,x.shape[1])
    z=rng.normal(size=(len(x),rank));q=np.linalg.qr(z-z.mean(0))[0]
    v=c+(q*s[:rank])@r[:rank]
    assert np.allclose((v-c).T@(v-c),(x-c).T@(x-c))
    return v
def geometry(s,ids):
    rng=np.random.default_rng(1081)
    _,st=s.forward(ids)
    rows=[]
    for layer,x in enumerate(st[1:],1):
        orig=unit(x[:,-1])
        for j in range(21):
            matrix=orig if j==0 else shuffle(orig,rng)
            st0=reconstruct(matrix)
            for k in ([4,6,10] if j==0 else [6]):
                r=measure(matrix[:128],k)
                rows.append(dict(layer=layer,kind='data' if j==0 else 'rotated',control=j,k=k,**r,**st0))
        print('layer',layer,flush=True)
    write('stories_geometry.csv',rows)
def sensitivity(s,ids):
    d=s.dim;T=ids.shape[1];m=5;rng=np.random.default_rng(630)
    rows=[];checks=[];svs=[];t0=time.time()
    for i,seq in enumerate(ids[:128]):
        step=1.e-5
        a=np.zeros((2*d,T,d))
        a[:d,-4]=np.eye(d)*step
        a[d:]=-a[:d]
        z,hs=s.forward(np.tile(seq,(2*d,1)),(0,a))
        J=np.array([((h[:d,-1]-h[d:,-1])/(2*step)).T for h in hs[1:]])
        for l,j in enumerate(J,1):
            fro,top,ent,rk=spectral(j)
            rows.append(dict(case=i,layer=l,fro=fro,top=top,entropy=ent,erank=rk,top_share=(top/fro)**2))
        _,ss,vt=np.linalg.svd(J[-1],full_matrices=False)
        svs.append(np.linalg.svd(J,compute_uv=False))
        directions=np.vstack([vt[0],unit(rng.normal(size=(8,d)))])
        b=np.zeros((len(directions)*2+1,T,d))
        eps=.01*np.linalg.norm(s.emb[seq[-4]])
        b[1:10,-4]=directions*eps;b[10:,-4]=-directions*eps
        zz,h=s.forward(np.tile(seq,(len(b),1)),(0,b))
        kl=kld(zz[:1,-1],zz[1:,-1]).reshape(2,9).mean(0)
        hd=(h[-1][1:10,-1]-h[-1][10:,-1])/(2*eps)
        pred=directions@J[-1].T
        rel=np.linalg.norm(hd-pred)/max(np.linalg.norm(pred),1.e-12)
        checks.append(dict(case=i,amp=eps,kl_top=kl[0],kl_random=kl[1:].mean(),
                           ratio=kl[0]/max(kl[1:].mean(),1.e-30),linear_err=rel,
                           hidden_top=np.linalg.norm(hd[0]),hidden_random=np.linalg.norm(hd[1:],axis=-1).mean()))
        if (i+1)%32==0:print('interventions',i+1,round(time.time()-t0,1),flush=True)
    write('stories_response.csv',rows)
    write('intervention.csv',checks)
    np.save(D/'singular.npy',np.array(svs))
if __name__=='__main__':
    s=Story()
    ids=windows_story(s)
    geometry(s,ids)
    sensitivity(s,ids)
