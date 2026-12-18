"""Training evolution of directional Ricci in the 32-channel character model.
Uses paired state files and existing panels. All output stays next to this file.
"""
from pathlib import Path
import os,sys,time,json,csv
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'fisher'))
from fisher import calc,H
from net import d,T,C,lookup,probe,inputs,forward,norm,softmax,read,np
from probe import kld,jacobian
REPS=256
def save(name,rows):
    with open(OUT/('tstage_'+name+'.csv'),'w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def contexts():
    x0=inputs(probe,12,910)[0]
    cloud=inputs(probe[probe[:,T-1]==lookup[' ']],112,735)[0]
    keep=set(map(tuple,x0))|set(map(tuple,cloud))
    pool=[]
    for r in np.random.default_rng(413851).permutation(probe[:,:T]):
        if tuple(r) not in keep:
            keep.add(tuple(r));pool.append(r)
        if len(pool)==36:break
    x=np.concatenate([x0,np.array(pool)])
    assert len(set(map(tuple,x)))==48
    y=x.copy()
    # Deterministic replacement from the corresponding position in another example.
    for i in range(len(x)):
        y[i,-4]=next(x[(i+j)%len(x),-4] for j in range(1,len(x)) if x[(i+j)%len(x),-4]!=x[i,-4])
    assert np.all((x!=y).sum(1)==1)
    return x,y
def qform(X,R):
    return np.einsum('ij,ij->i',X@R,X)/np.einsum('ij,ij->i',X,X)
def calc_point(x,y,pars,h,h2,random,sign,check):
    W=pars['out'].T
    u=norm(h);delta_u=norm(h2)-u
    g,rr,R=calc(softmax(W@u),W,u,return_tensor=True)
    # Rotate orthonormal Fisher coordinates into the eigenbasis of g in u coordinates.
    lam,E=np.linalg.eigh(g)
    L=np.linalg.cholesky(g)
    O=(L.T@E)/np.sqrt(lam)
    B=O.T@R@O;B=.5*(B+B.T)
    A=np.sqrt(lam)[:,None]*E.T
    assert np.max(abs(O.T@O-np.eye(d)))<1.e-7
    # Block of d h_last / d x_prev where the source is the fourth-to-last position.
    J=jacobian(pars,x[None,:]).reshape(d,T-1,d)[:,T-4,:]
    dx=pars['tok'][y[-4]]-pars['tok'][x[-4]]
    U=(np.eye(d)-np.outer(u,u)/d)/np.sqrt(np.mean(h*h)+1.e-5)
    F=A@U@J
    if check:
        pert=np.zeros((2,T,d));eps=1.e-5
        pert[0,-4]=eps*dx;pert[1,-4]=-eps*dx
        t=norm(forward(pars,np.repeat(x[None,:],2,axis=0),(0,pert))[1][-1][:,-1])
        err=np.linalg.norm((t[0]-t[1])/(2*eps)-U@J@dx)/np.linalg.norm(U@J@dx)
        assert err<1.e-4,err
    else:err=None
    Q=np.array([-A@u,F@dx,A@delta_u])
    qnorm=np.linalg.norm(Q,axis=1)
    assert (qnorm>0).all()
    Q/=qnorm[:,None]
    vals=qform(Q,B)
    assert abs(vals[0]-rr['ric_grad'])<1.e-7
    assert abs(np.trace(B)/d-rr['scal_norm'])<1.e-7
    # Uniform on the Fisher sphere, uniform in u, projected to the
    # Euclidean tangent of the current norm shell, and propagated input noise.
    nulls={'fish':qform(random,B),'eu':qform(random@A.T,B),
           'tang':qform((random-(random@u)[:,None]*u/(u@u))@A.T,B),
           'prop':qform(random@F.T,B)}
    # Independent random signs keep every squared coefficient at that eigenvalue unchanged.
    # The conditional expectation is exact, with rank and positive fraction estimated by Monte Carlo.
    sg=qform((sign[None,:,:]*Q[:,None,:]).reshape(-1,d),B).reshape(3,-1)
    exact=(Q*Q)@np.diag(B)
    out=dict(H=H(softmax(W@u)),scalar=rr['scal_norm'],fraction_neg=rr['neg_modes'],
             cond=rr['condition'],grad_scale=qnorm[0],linear_length=qnorm[1],
             secant_length=qnorm[2],cos_linear_secant=Q[1]@Q[2])
    for k,z in nulls.items():
        out[k+'_median']=np.median(z);out[k+'_positive']=np.mean(z>0)
    for j,key in enumerate(('grad','linear','secant')):
        out[key]=vals[j]
        out[key+'_positive']=float(vals[j]>0)
        out[key+'_signmean']=exact[j]
        out[key+'_signpositive']=np.mean(sg[j]>0)
        out[key+'_excess']=vals[j]-exact[j]
        for k,z in {**nulls,'sign':sg[j]}.items():
            out[key+'_vs_'+k]=np.mean(vals[j]>z)+.5*np.mean(vals[j]==z)
    return out,err
def run(calibrate=False):
    from scipy.optimize import brentq
    x,y=contexts()
    rng=np.random.default_rng(413852)
    # Common draws couple times and seeds, distinct sets for each control context.
    random=rng.normal(size=(len(x),REPS,d))
    signs=rng.choice([-1.,1.],size=random.shape)
    rows=[];errs=[];start=time.time()
    for item in read('disjoint_evolution.csv'):
        key={k:item[k] for k in ('seed','regime','step')}
        if calibrate and (key['step'] not in ('160','400','800') or key['regime']!='small'):continue
        with np.load(C/(key['seed']+'_'+key['regime'])/(key['step']+'.npz')) as file:
            pars={k:v.astype(float) for k,v in file.items()}
        z,hs,_=forward(pars,np.concatenate([x,y]))
        h0,h1=np.split(hs[-1][:,-1],2)
        beta=np.ones(len(x))
        if calibrate:
            with np.load(C/(key['seed']+'_wide')/(key['step']+'.npz')) as file:
                wide={k:v.astype(float) for k,v in file.items()}
            target=H(softmax(forward(wide,x)[0][:,-1]))
            for fold in (0,1):
                fit=np.arange(len(x))%2!=fold
                beta[~fit]=brentq(lambda u:H(softmax(z[:len(x),-1][fit]*u)).mean()-target[fit].mean(),.001,8.)
            key['regime']='small_cal'
        kl=kld(z[:len(x),-1]*beta[:,None],z[len(x):,-1]*beta[:,None])
        for i,(a,b) in enumerate(zip(x,y)):
            par={**pars,'out':pars['out']*beta[i]} if calibrate else pars
            out,err=calc_point(a,b,par,h0[i],h1[i],random[i],signs[i],check=(i==0))
            if calibrate:out['beta']=beta[i]
            if err is not None:errs.append(err)
            rows.append(dict(**key,case=i,old=a[-4],new=b[-4],kl=kl[i],**out))
        if key['regime']=='small' and key['step']=='800':print(key['seed'],round(time.time()-start,1),flush=True)
    if calibrate:
        assert len(rows)==36*48
        save('cal_points',rows)
        return
    assert len(rows)==264*48
    save('points',rows)
    summary(rows)
    diagnostics={'nrows':len(rows),'n_context':len(x),'draws_per_point':REPS,'fd_checks':len(errs),'fd_max_rel':max(errs),
                 'orig12_selection':910,'extra36_selection':413851,'direction_rng':413852,
                 'x':x.tolist(),'replacement':y[:,-4].tolist()}
    (OUT/'tstage_checks.json').write_text(json.dumps(diagnostics),encoding='utf8')
def summary(rows):
    byseed=[];stats=[];diff=[]
    # Check that all of the original 12-point panel curvatures agree with the prior lab.
    with open(OUT.parent/'fisher'/'weighted_points.csv',encoding='utf8') as f:
        legacy={(r['seed'],r['regime'],r['step'],int(r['case'])):float(r['scalar12']) for r in csv.DictReader(f)}
    same=[r for r in rows if int(r['case'])<12]
    assert len(legacy)==len(same)==264*12
    before=[legacy[(str(r['seed']),r['regime'],str(r['step']),int(r['case']))] for r in same]
    np.testing.assert_allclose(before,[float(r['scalar']) for r in same],atol=1.e-8,rtol=1.e-8)
    for r in rows:
        for key in ('grad','linear','secant'):
            r[key+'_delta_pos']=float(r[key+'_positive'])-float(r[key+'_signpositive'])
        r['beta']=1.
    with open(OUT/'tstage_cal_points.csv',encoding='utf8') as f:extended=list(csv.DictReader(f))
    for r in extended:
        for key in ('grad','linear','secant'):
            r[key+'_delta_pos']=float(r[key+'_positive'])-float(r[key+'_signpositive'])
    rows+=extended
    # Within each seed use medians for directional curvature and exact sign-null contrasts,
    # use arithmetic means for ranks, and fractions of positive curvature.
    keys=list(rows[0])[6:]
    for panel,cut in [('all',slice(None)),('legacy',slice(0,12)),('fresh',slice(12,48))]:
        for idx in range(0,len(rows),48):
            group=rows[idx:idx+48][cut]
            row0=group[0]
            vals=np.array([[float(r[k]) for k in keys] for r in group])
            med=np.median(vals,axis=0);avg=np.mean(vals,axis=0)
            m={k:avg[i] if '_vs_' in k or k.endswith(('positive','_delta_pos')) or k=='fraction_neg' else med[i] for i,k in enumerate(keys)}
            byseed.append(dict(panel=panel,seed=row0['seed'],regime=row0['regime'],step=row0['step'],**m))
    save('seeds',byseed)
    w=np.random.default_rng(413853).multinomial(12,[1/12]*12,size=20000)/12
    for panel in ('all','legacy','fresh'):
        for step in range(0,801,80):
            groups={}
            for reg in (('wide','small','small_cal') if step in (160,400,800) else ('wide','small')):
                g=[r for r in byseed if r['panel']==panel and r['regime']==reg and int(r['step'])==step]
                g=sorted(g,key=lambda r:int(r['seed']))
                assert len(g)==12
                m=np.array([[r[k] for k in keys] for r in g])
                groups[reg]=m
                stats.append(dict(panel=panel,regime=reg,step=step,**dict(zip(keys,m.mean(0)))))
            groups['small-minus-wide']=groups['small']-groups['wide']
            if 'small_cal' in groups:groups['small_cal-minus-wide']=groups['small_cal']-groups['wide']
            if step==0:assert np.allclose(groups['small-minus-wide'],0,atol=1.e-11)
            if step==0:
                initial=groups['wide'].copy()
            else:
                for reg in ('wide','small'):
                    groups[reg+'-minus-initial']=groups[reg]-initial
            for reg,m in groups.items():
                lo,hi=np.percentile(w@m,[2.5,97.5],axis=0)
                for i,k in enumerate(keys):
                    ref=.5 if '_vs_' in k and reg in ('small','wide','small_cal') else 0
                    diff.append(dict(panel=panel,regime=reg,step=step,metric=k,mean=m[:,i].mean(),lo=lo[i],hi=hi[i],reference=ref,above=(m[:,i]>ref).sum()))
    save('summary',stats);save('intervals',diff)
if __name__=='__main__':
    if '--calibrate' in sys.argv:run(True)
    elif '--summarize' in sys.argv:
        with open(OUT/'tstage_points.csv',encoding='utf8') as f:summary(list(csv.DictReader(f)))
    else:
        run(True)
        run()
