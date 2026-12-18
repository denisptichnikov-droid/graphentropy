from results import *
from scipy.optimize import brentq
def run(tag,job=0,jobs=1):
    m=Large() if tag=='15M' else Story();W=m.emb*m.final_norm
    ids=np.load(D/('contexts15.npy' if tag=='15M' else 'contexts.npy'))
    old=sub(read('end_all.csv'),model=tag)
    res=[];t0=time.time()
    for start in range(job*16,len(ids),jobs*16):
        batch=ids[start:start+16]
        U=norm(m.forward(np.vstack([batch[:,1:],batch[:,:-1]]))[1][-1][:,-1])
        for j in range(16):
            pair=['short','cut']
            src=[sub(old,id=start+j,ending=key)[0] for key in pair]
            ent=arr(src,'H')
            target=max(ent);k=int(np.argmin(ent))
            u=U[j+16*k];logits=W@u
            np.testing.assert_allclose(H(softmax(logits)),min(ent),atol=1.e-10)
            beta=brentq(lambda a:H(softmax(a*logits))-target,1.e-6,1.)
            p=softmax(beta*logits)
            assert np.argmax(p)==np.argmax(logits)
            _,r=calc(p,W,u*beta,full=False)
            np.testing.assert_allclose(H(p),target,atol=1.e-10)
            RH=arr(src,'RH')
            new=RH.copy();new[k]=r['ric_grad']
            res.append(dict(model=tag,id=start+j,target=target,changed=pair[k],beta=beta,
                        short=RH[0],cut=RH[1],short_match=new[0],cut_match=new[1]))
        print(tag,start,round(time.time()-t0,1),flush=True)
    table('match_'+tag+'_'+str(job)+'.csv',res)
def collect():
    rows=[];rng=np.random.default_rng(3116)
    for tag in ('260K','15M'):
        z=sorted([r for f in OUT.glob('match_'+tag+'_*.csv') for r in read(f)],key=lambda r:int(r['id']))
        assert np.array_equal(arr(z,'id'),np.arange(256))
        idx=rng.integers(256,size=(10000,256))
        for mode,tail in [('original',''),('matched','_match')]:
            x=arr(z,'short'+tail);y=arr(z,'cut'+tail)
            for k,val in [('RH',y-x),('positive',(y>0)*1.-(x>0))]:
                rows.append(dict(model=tag,mode=mode,key=k,short_positive=int(sum(x>0)),cut_positive=int(sum(y>0)),
                      short_median=np.median(x),cut_median=np.median(y),**stat(val,idx,k=='RH')))
    table('entropy_control.csv',rows)
if __name__=='__main__':
    if len(sys.argv)==1:collect()
    else:run(sys.argv[1],*[int(x) for x in sys.argv[2:]])
