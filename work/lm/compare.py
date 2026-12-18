from depth import *
from cloud import _unit_sample,ollivier
def the_ids(s):
    path=D/'the.npy'
    if path.exists():return np.load(path,allow_pickle=False)
    out=[]
    for line in (D.parent/'lm_data'/'stories_validation.jsonl').read_text('utf8').splitlines():
        toks=s.encode(json.loads(line)['text'][:250])
        target=s.lookup[b' the']
        if target in toks[23:-2]:
            t=toks.index(target,23,len(toks)-2)
            out.append(toks[t-23:t+1])
    ids=np.array(out[:192]);assert len(np.unique(ids,axis=0))==len(ids)==192
    np.save(path,ids)
    return ids
def points(s,ids,kind):
    rows=[];graphs=[]
    _,states=s.forward(ids)
    rng=np.random.default_rng(540)
    for layer,x in enumerate(states[1:],1):
        orig=x[:,-1]
        for j in range(11):
            a=orig if j==0 else shuffle(unit(orig),rng)
            rec=reconstruct(a)
            g=measure(a[:128],6)
            rows.append(dict(panel=kind,layer=layer,ctrl=j,**rec,**g))
            if j>0:continue
            u,A,nbr=_unit_sample(a[:128],6)
            e,f,r=ollivier(A)
            counts=np.bincount(np.r_[e,f])
            nodecurv=np.bincount(np.r_[e,f],weights=np.r_[r,r])/counts
            xc=u-u.mean(0)
            b,singular,v=np.linalg.svd(xc,full_matrices=False)
            xy=b[:,:2]*singular[:2]
            # Deterministic signs. The k-NN graph is computed in the full 64-dimensional space.
            for c in range(2):
                if xy[abs(xy[:,c]).argmax(),c]<0:xy[:,c]*=-1
            graphs.append(dict(layer=layer,points=xy.round(8).tolist(),fraction=float((singular[:2]**2).sum()/(singular**2).sum()),
                            edges=np.stack([e,f,r],1).round(6).tolist(),node=nodecurv.round(6).tolist(),neigh=nbr.tolist()))
    return rows,graphs
def response_transfer(s,ids):
    # Source directions from the first 128 original contexts are re-used on paired fresh contexts.
    n=64;eps=1.e-5
    vv=[]
    for seq in ids[:128]:
        v=np.zeros((128,24,64));v[:64,-4]=np.eye(64)*eps;v[64:]=-v[:64]
        last=s.forward(np.tile(seq,(128,1)),(0,v))[1][-1][:,-1]
        J=((last[:n]-last[n:])/(2*eps)).T
        vv.append(np.linalg.svd(J,full_matrices=False)[2][0])
    rows=[]
    rng=np.random.default_rng(811)
    for i,seq in enumerate(ids[128:]):
        z=np.vstack([vv[i],unit(rng.normal(size=(8,n)))])
        b=np.zeros((19,24,64));b[1:10,-4]=z*.01*np.linalg.norm(s.emb[seq[-4]]);b[10:]=-b[1:10]
        logits,_=s.forward(np.tile(seq,(19,1)),(0,b))
        kl=kld(logits[:1,-1],logits[1:,-1]).reshape(2,9).mean(0)
        rows.append(dict(case=i,kl_transfer=kl[0],kl_random=kl[1:].mean(),ratio=kl[0]/kl[1:].mean()))
    write('transfer.csv',rows)
if __name__=='__main__':
    s=Story()
    a=windows_story(s);b=the_ids(s)
    r,g=points(s,a,'period');u,h=points(s,b,'the')
    write('control.csv',r+u)
    (D/'clouds.json').write_text(json.dumps({tag:dict(graphs=v) for tag,v in [('period',g),('the',h)]},ensure_ascii=False,separators=(',',':')),encoding='utf8')
    for t in (r,u):
        for j in range(1,6):
            sel=[v for v in t if v['layer']==j]
            print(sel[0]['panel'],j,[(key,round(sel[0][key],4),round(np.mean([x[key] for x in sel[1:]]),4)) for key in ['or_mean','local_alignment','pr','local_mse','global_mse']])
    response_transfer(s,a)
