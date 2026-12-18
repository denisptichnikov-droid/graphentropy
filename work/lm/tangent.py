"""Exploratory: transfer of empirical tangent spaces from independent reference contexts."""
from depth import *
from compare import the_ids
from scipy.spatial.distance import cdist
def basis(data,h):
    # Project onto the tangent hyperplane of the unit sphere first. Then fit 3D plane.
    a=data-data.mean(0)
    proj=a-(a@h[:,None])*h[None,:]
    return np.linalg.svd(proj,full_matrices=False)[2][:3]
def trial(s,ids,kind):
    states=s.forward(ids)[1]
    raw=states[-1][:,-1]
    ref=unit(raw[:128]);query=unit(raw[128:])
    nearest=np.argsort(cdist(query,ref),axis=1)[:,:16]
    rng=np.random.default_rng(1168)
    rows=[]
    for i,(h,indices) in enumerate(zip(query,nearest)):
        loc=basis(ref[indices],h);glob=basis(ref,h)
        z=rng.normal(size=(6,len(h)))
        z-=np.outer(z@h,h)
        z-=(z@loc.T)@loc
        perp=np.linalg.qr(z.T)[0].T
        assert np.max(abs(perp@loc.T))<1.e-10
        assert np.max(abs(np.r_[loc,glob,perp]@h))<1.e-8
        directions=np.concatenate([loc,glob,perp],axis=0)
        # 12 real directions. Symmetric changes normalized by residual length.
        base=raw[128+i]
        e=.01*np.linalg.norm(base)
        batch=base[None]+np.concatenate([np.zeros((1,len(h))),e*directions,-e*directions])
        scores=s.readout(batch)
        kl=kld(scores[:1],scores[1:]).reshape(2,12).mean(0)
        a,b,c=kl[:3].mean(),kl[3:6].mean(),kl[6:].mean()
        rows.append(dict(panel=kind,case=i,local=a,global_pca=b,perp=c,local_perp=a/c,local_global=a/b))
    return rows
def stats(rows):
    for k in ('local','global_pca','perp','local_perp','local_global'):
        a=np.array([r[k] for r in rows])
        print(rows[0]['panel'],k,np.median(a),sum(a>1),len(a))
if __name__=='__main__':
    s=Story()
    a=trial(s,windows_story(s),'period')
    b=trial(s,the_ids(s),'the')
    stats(a);stats(b)
    write('tangent.csv',a+b)
    if (D/'contexts15.npy').exists():
        from large import Large,ids15
        s=Large()
        c=trial(s,ids15(s),'period15')
        stats(c);write('tangent15.csv',c)
