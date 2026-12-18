"""Point-conditioned controls at the same logits AND Fisher metric, Stories260K.

Run locally with python -B aniso/head_null.py. The independent sampling unit
is a context. Null heads are separately generated at each point, not globally
valid shared replacements for all readouts. No model parameters are changed.
"""
from pathlib import Path
import sys, csv, json, time, os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'fisher'))
from fisher import D,np,norm,softmax,calc,get_g,solve_triangular,H,load
from large import Story

SEED=31647
REPS=16
NDIR=256
NBOOT=10000
MODES=['actual','permuted','gaussian','haar_F','bins_F']
METRICS=['K','R_H','positive_modes','fraction_F','fraction_u','fraction_u_raw','rms_ratio','max_row_ratio','deviation_g','gap']
def save(name,rows):
    with open(OUT/('head_null_'+name+'.csv'),'w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def frame(p,W,u):
    x,g=get_g(p,W)
    L=np.linalg.cholesky(g)
    a=solve_triangular(L,x.T,lower=True,check_finite=False).T
    v=L.T@u
    return a,L,v/np.linalg.norm(v)

def align(a0,v0,v):
    # Right-multiply by an orthogonal O taking v to v0.
    h=v-v0
    if np.linalg.norm(h)<1.e-14:return a0.copy()
    h/=np.linalg.norm(h)
    return a0-2*np.outer(a0@h,h)

def bin_blocks(z,p):
    # Each bucket has max(p)/min(p) < e. Split very large bins in sorted order.
    # A weighted orthogonal transformation fixing 1 and z in each bucket
    # preserves that group's p-weighted first and second moments, including
    # cross moments with the logits. This avoids global Haar tail inflation.
    bucket=np.floor(z.max()-z).astype(int)
    for k in np.unique(bucket):
        i=np.where(bucket==k)[0]; i=i[np.argsort(z[i])]
        for b in np.array_split(i,int(np.ceil(len(i)/64))):
            if len(b)<=2 or np.std(z[b])<1.e-10:continue
            S=np.sqrt(p[b]);B=np.column_stack([S,S*(z[b]-z[b].mean())])
            yield b,np.linalg.qr(B,mode='complete')[0][:,2:]
def random_heads(rng,W,u,z,p,mu,a,L,v,blocks):
    # Matching logits sets the radial components and standardizes v.W.
    d=W.shape[1];r=u/np.linalg.norm(u)
    parallel=np.outer(z/np.linalg.norm(u),r)
    perp=W-parallel
    shuffle=parallel+perp[rng.permutation(len(W))]
    G=rng.normal(size=W.shape)
    gaussian=parallel+(G-np.outer(G@r,r))*(np.linalg.norm(perp)/np.linalg.norm(G))
    for mode,raw in [('permuted',shuffle),('gaussian',gaussian)]:
        a0,L0,v0=frame(p,raw,u)
        # A local affine change of coordinates leaves intrinsic Ricci and
        # its radial contraction invariant. It also matches mean and g exactly.
        match=mu+align(a0,v0,v)@L.T
        yield mode,match,raw,(L0,v0)
    # A Haar-random orthonormal basis of the weighted score complement.
    # This null can blow up on tiny-probability rows. Record the distortion.
    s=np.sqrt(p);y=s*(a@v);anchors=np.column_stack([s,y])
    G=rng.normal(size=(len(W),d-1))
    G-=anchors@(anchors.T@G)
    Q,R=np.linalg.qr(G,mode='reduced')
    Q*=np.sign(np.diag(R))[None,:]
    e0=np.zeros(d);e0[0]=1.
    U=align(np.column_stack([y,Q]),e0,v)
    yield 'haar_F',mu+(U/s[:,None])@L.T,None,None
    Y=(W-mu)*s[:,None]
    for b,X in blocks:
        m=X.shape[1]
        O,R=np.linalg.qr(rng.normal(size=(m,m)))
        O*=np.sign(np.diag(R))[None,:]
        Y[b]+=X@((O-np.eye(m))@(X.T@Y[b]))
    yield 'bins_F',mu+Y/s[:,None],None,None

def ricci(A,p):
    # A are standardized centered readout rows, A.T @ diag(p) @ A = I.
    B=A@A.T
    c=p*(B@(p*np.diag(B)))
    B*=B
    B*=p[:,None];B*=p[None,:]
    R=(A.T@(B@A)-A.T@(c[:,None]*A))/(4*(A.shape[1]-1))
    return (R+R.T)/2

def score(W,u,case,reps=REPS):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,case]))
    z=W@u;p=softmax(z);mu=p@W
    a,L,v=frame(p,W,u)
    g=L@L.T;d=len(v)
    F=rng.normal(size=(NDIR,d));F/=np.linalg.norm(F,axis=1)[:,None]
    E=F@L;E/=np.linalg.norm(E,axis=1)[:,None]
    nr=np.linalg.norm(W-mu);mx=np.linalg.norm(W-mu,axis=1).max()
    blocks=list(bin_blocks(z,p))
    def trial(mode,M,raw,j,basis=None):
        X=M-mu
        err_z=np.max(abs(M@u-z))
        err_p=np.max(abs(softmax(M@u)-p))
        err_g=np.linalg.norm(X.T@(p[:,None]*X)-g)/np.linalg.norm(g)
        err_mu=np.linalg.norm(p@M-mu)
        assert err_z<2.e-5 and err_p<1.e-10 and err_g<1.e-8 and err_mu<1.e-8,(mode,err_z,err_p,err_g,err_mu)
        A=solve_triangular(L,X.T,lower=True,check_finite=False).T
        check=np.max(abs(A.T@(p[:,None]*A)-np.eye(d)))
        assert check<2.e-7,check
        R=ricci(A,p);ev=np.linalg.eigvalsh(R);K=ev.mean();R_H=v@R@v
        # Compare with previous implementation, and test representation
        # invariance against original unmatched null heads.
        equiv_err=0.
        if (j==0 and case<12) or mode=='actual':
            _,info=calc(p,M if raw is None else raw,u,full=True,validate=(case<12 and mode!='haar_F'))
            equiv_err=max(abs(K-info['scal_norm'])/(1+abs(K)),abs(R_H-info['ric_grad'])/(1+abs(R_H)))
            assert equiv_err<1.e-4,(mode,equiv_err)
        if basis is not None:
            L0,v0=basis
            E0=align(F@L0,v0,v)
        else:E0=E
        return dict(case=case,mode=mode,rep=j,H=H(p),K=K,R_H=R_H,gap=R_H-K,split=int(R_H>0>K),
                    positive_modes=np.mean(ev>0),fraction_F=np.mean(np.sum((F@R)*F,axis=1)>0),
                    fraction_u=np.mean(np.sum((E@R)*E,axis=1)>0),
                    fraction_u_raw=np.mean(np.sum((E0@R)*E0,axis=1)>0),
                    rms_ratio=np.linalg.norm(X)/nr,max_row_ratio=np.linalg.norm(X,axis=1).max()/mx,
                    deviation_g=np.sqrt(np.sum((X-W+mu)**2*p[:,None])/np.trace(g)),
                    err_z=err_z,err_p=err_p,err_g=err_g,err_mu=err_mu,err_white=check,err_equiv=equiv_err)
    yield trial('actual',W,None,0)
    for j in range(reps):
        for mode,M,raw,basis in random_heads(rng,W,u,z,p,mu,a,L,v,blocks):
            yield trial(mode,M,raw,j,basis)

def ci(z,indices,agg=np.median):
    return [float(agg(z)),*np.percentile(agg(z[indices],axis=1),[2.5,97.5]).tolist()]
def summarize(rows,n):
    idx=np.random.default_rng(SEED+1).integers(n,size=(NBOOT,n));summaries=[];contexts=[]
    base={}
    for mode in MODES:
        group=[r for r in rows if r['mode']==mode]
        per=[]
        for key in METRICS+['split','pos_grad','neg_scalar']:
            if key=='pos_grad':arr=np.array([r['R_H']>0 for r in group],float)
            elif key=='neg_scalar':arr=np.array([r['K']<0 for r in group],float)
            else:arr=np.array([r[key] for r in group])
            arr=arr.reshape(n,-1)
            mean=key in ('fraction_F','fraction_u','fraction_u_raw','positive_modes','split','pos_grad','neg_scalar')
            agg=np.mean if mean else np.median
            z=agg(arr,axis=1);per.append((key,z))
            if mode=='actual':base[key]=z
            central,lo,hi=ci(z,idx,agg)
            diff,dlo,dhi=ci(z-base[key],idx,agg)
            summaries.append(dict(mode=mode,metric=key,aggregate='mean' if mean else 'median',value=central,
                             lo=lo,hi=hi,delta_vs_actual=diff,delta_lo=dlo,delta_hi=dhi,
                             gt_actual=int(np.sum(z>base[key])),n_cases=n,draws_per_case=arr.shape[1]))
        contexts.extend([dict(mode=mode,case=i,**{k:z[i] for k,z in per}) for i in range(n)])
    return summaries,contexts
def decompose(W,U):
    """Gauss equation in the sphere. The rowwise terms sum to K - 1/4 and
    R_grad - 1/4. They are a decomposition, not causal effects of deletion.
    In Fisher-orthonormal coordinates A, Q=diag(sqrt(p))A, s=sqrt(p),
    N=I-ss.T-QQ.T and B_ij=N diag(s) A_i A_j (twice the normal second form).
    """
    rows=[];details=[];d=W.shape[1]
    for i,u in enumerate(U):
        p=softmax(W@u)
        A,L,v=frame(p,W,u)
        R=ricci(A,p)
        s=np.sqrt(p)[:,None];Q=A*s
        ell=np.sum(Q*Q,axis=1)
        B=s*(A[:,:,None]*A[:,None,:]).reshape(len(p),d*d)
        B-=s@np.eye(d).reshape(1,-1)
        B-=Q@(Q.T@B)
        B=B.reshape(len(p),d,d)
        tr=np.trace(B,axis1=1,axis2=2)
        H1=B@v
        z=4*(d-1)
        kr=tr**2/(z*d);km=np.einsum('ijk,ijk->i',B,B)/(z*d)
        rr=tr*(H1@v)/z;rm=np.sum(H1**2,axis=1)/z
        K=kr-km;Rh=rr-rm
        errK=abs(K.sum()+.25-np.trace(R)/d)/(1+abs(np.trace(R)/d))
        errH=abs(Rh.sum()+.25-v@R@v)/(1+abs(v@R@v))
        assert errK<1.e-6 and errH<1.e-6
        details.append(dict(case=i,K=K.sum()+.25,K_trace=kr.sum(),K_norm=km.sum(),
                            R_H=Rh.sum()+.25,R_trace=rr.sum(),R_norm=rm.sum(),errK=errK,errH=errH))
        for threshold in (1.e-7,1.e-6,1.e-5,1.e-4,1.e-3):
            mask=p<threshold
            rows.append(dict(case=i,threshold=threshold,n=int(mask.sum()),mass=p[mask].sum(),
                      leverage=ell[mask].sum()/d,K_signed=K[mask].sum(),R_signed=Rh[mask].sum(),
                      K_abs_share=np.abs(K[mask]).sum()/np.abs(K).sum(),R_abs_share=np.abs(Rh[mask]).sum()/np.abs(Rh).sum()))
    save('gauss',details);save('tail',rows)
def main():
    s=Story();W=s.emb*s.final_norm
    ids=np.load(D/'contexts.npy')
    assert ids.shape==(256,24) and len(np.unique(ids,axis=0))==len(ids)
    h=s.forward(ids)[1][-1][:,-1]
    u=norm(h)
    decompose(W,u)
    if '--gauss-only' in sys.argv:return
    rows=[];t0=time.perf_counter()
    for i,x in enumerate(u):
        rows.extend(score(W,x,i))
        if (i+1)%32==0:print('Computed',i+1,round(time.perf_counter()-t0,1),flush=True)
    truth=[r for r in load('depth_260K.csv') if r['layer']=='5']
    act=[r for r in rows if r['mode']=='actual']
    for k,j in [('K','scal_norm'),('R_H','ric_grad')]:
        np.testing.assert_allclose([r[k] for r in act[:128]],[float(r[j]) for r in truth],atol=1.e-7,rtol=1.e-7)
    save('raw',rows)
    summary,contexts=summarize(rows,len(u))
    save('summary',summary);save('contexts',contexts)
    checks={m:{k:float(max(r[k] for r in rows if r['mode']==m)) for k in rows[0] if k.startswith('err_')} for m in MODES}
    checks['design']=dict(seed=SEED,contexts=len(ids),draws=REPS,random_directions=NDIR,bootstrap=NBOOT,
              endpoint='final block of Stories260K, 24 tokens ending in period',
              K='Scal/(d*(d-1))',R_H='Ric(grad H,grad H)/((d-1)*norm_F(grad H)^2)',
              modes='actual, permuted transverse rows, Gaussian transverse rows, weighted Haar tangent space, Haar within bins of <1 nat spread (up to 64 rows each)',
              matching='All controls are local, conditioned separately on the logits, readout mean and Fisher g at each point. Input embeddings unchanged.',
              fractions='fraction_F is Haar uniform in the Fisher sphere. fraction_u is Euclidean-isotropic in u after aligning the metric, fraction_u_raw before alignment. Same iid Gaussian base reused within context.',
              intervals='Resample whole contexts retaining all heads and directions. Median of per-context medians for scalar values, arithmetic means for proportions.',
              warning='Haar_F can amplify rare-token weights dramatically. It is an identifiability control, not a realistic head.')
    (OUT/'head_null_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
    for r in summary:
        if r['metric'] in ('K','R_H','split','fraction_F','fraction_u','positive_modes','max_row_ratio'):
            print(r['mode'],r['metric'],r['value'],r['lo'],r['hi'])
if __name__=='__main__':main()
