"""Directional controls on each of the 16 optimized Fisher paths from the previous lab.

Run directly. All inputs are read from ../fisher and ../lm.
Each observation for uncertainty is a whole path (16 disjoint endpoint pairs).
"""
import os
for t in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[t]='1'
import sys, csv, json, time
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'fisher'))
from fisher import np,softmax,calc,load,HERE
from large import Story
from scipy.stats import binomtest
N=1024
SEED=98121
NBOOT=20000

def save(name,rows):
    with (OUT/('gpath_'+name+'.csv')).open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)

def diag(X,R):
    return np.einsum('ij,ij->i',X@R,X)

def normalize(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True)

def point(rng,p,W,u,v,chord):
    g,rr,R0=calc(p,W,u,full=True,return_tensor=True)
    # g=B diag(lam) B', L L'=g. Columns of Q are the Fisher-orthonormal
    # eigenvectors of g in the original Cholesky orthonormal frame.
    lam,B=np.linalg.eigh(g)
    root=np.sqrt(lam)
    Q=np.linalg.cholesky(g).T@B/root[None,:]
    R=Q.T@((R0+R0.T)*.5)@Q
    observed=normalize((np.vstack([v,-u,chord])@B)*root)
    obs=diag(observed,R)
    o=dict(scal=rr['scal_norm'],neg_modes=rr['neg_modes'],
           relgap_g=np.min(np.diff(lam)/lam[1:]),
           trace_error=abs(rr['scal_norm']-np.trace(R)/len(u)),
           Q_error=np.max(np.abs(Q.T@Q-np.eye(len(u)))))
    # The same random unit-sphere draw is used for both isotropy conventions.
    A=rng.normal(size=(N,len(u)))
    rf=diag(normalize(A),R)
    ru=diag(normalize(A*root),R)
    for label,z in [('iso_f',rf),('iso_u',ru)]:
        o[label+'_median']=np.median(z)
        o[label+'_positive']=np.mean(z>0)
    signs=(2*rng.integers(0,2,size=A.shape,dtype=np.int8)-1)
    for nm,x,y in zip(('tan','grad','chord'),observed,obs):
        # Multiplication by signs commutes with diagonal sqrt(g).
        # Sign randomization preserves the individual squared components in
        # both the Fisher and the Euclidean metric, with exact conditional mean.
        rs=diag(signs*x,R)
        expected=(x*x)@np.diag(R)
        o[nm]=y
        o[nm+'_positive']=int(y>0)
        o[nm+'_sign_mean']=expected
        o[nm+'_minus_sign']=y-expected
        o[nm+'_sign_positive']=np.mean(rs>0)
        o[nm+'_minus_sign_positive']=int(y>0)-np.mean(rs>0)
        o[nm+'_sign_median']=np.median(rs)
        for lab,z in [('iso_f',rf),('iso_u',ru),('sign',rs)]:
            rank=(z<y)+.5*(z==y)
            o[nm+'_rank_'+lab]=rank.mean()
            o[nm+'_half_'+lab]=rank[:N//2].mean()-rank[N//2:].mean()
    o['tan_minus_chord']=obs[0]-obs[2]
    o['tan_gt_chord']=float(obs[0]>obs[2])
    o['tan_minus_grad']=obs[0]-obs[1]
    o['abs_cos_tan_grad']=abs(observed[0]@observed[1])
    o['abs_cos_tan_chord']=abs(observed[0]@observed[2])
    return o

def aggregate(rows):
    ids=range(16)
    paths=[];stats=[]
    idx=np.random.default_rng(SEED+1).integers(0,16,size=(NBOOT,16))
    for subset,condition in [
            ('all',lambda i:True),('interior',lambda i:0<i<128),
            ('central_half',lambda i:32<=i<=96),('endpoints',lambda i:i in (0,128))]:
        one=[]
        for j in ids:
            group=[r for r in rows if r['pair']==j and condition(r['i'])]
            avg={key:np.mean([r[key] for r in group]) for key in group[0] if key not in ('pair','i')}
            one.append(dict(subset=subset,pair=j,n=len(group),**avg))
        paths+=one
        for key in avg:
            x=np.array([r[key] for r in one])
            lo,hi=np.percentile(x[idx].mean(axis=1),[2.5,97.5])
            # Two-sided sign test for the direction of the paired difference.
            ref=.5 if '_rank_' in key or key=='tan_gt_chord' else 0
            plus=int((x>ref).sum()); minus=int((x<ref).sum())
            prob=binomtest(plus,plus+minus,.5).pvalue if plus+minus>0 else 1.
            if not ('_rank_' in key or '_minus_' in key or key=='tan_gt_chord'):
                ref=plus=minus=prob=''
            stats.append(dict(subset=subset,metric=key,mean=x.mean(),lo=lo,hi=hi,
                              median=x.mean() if len(x)==1 else np.median(x),minimum=x.min(),maximum=x.max(),
                              reference=ref,paths_above=plus,paths_below=minus,p_sign=prob))
    save('paths',paths);save('summary',stats)

def run():
    tic=time.perf_counter();rng=np.random.default_rng(SEED)
    old=load('along.csv')
    pairs=load('geo_pairs.csv')
    assert len({int(r[k]) for r in pairs for k in ('index_a','index_b')})==32
    knots=np.array(json.loads((HERE/'geo_knots.json').read_text('utf8')))
    assert knots.shape==(16,129,64)
    s=Story();W=s.emb*s.final_norm
    rows=[];dt=[];dg=[];ds=[]
    for j,path in enumerate(knots):
        p=softmax(path@W.T)
        inc=np.sqrt(np.sum(np.diff(p,axis=0)*(np.diff(path,axis=0)@W.T),axis=1))
        l=np.r_[0,np.cumsum(inc)]
        tangent=np.gradient(path,l,axis=0,edge_order=2)
        for i,u in enumerate(path):
            prev=old[len(rows)]
            assert j==int(prev['pair']) and i==int(prev['i'])
            r=point(rng,p[i],W,u,tangent[i],path[-1]-path[0])
            dt.append(abs(r['tan']-float(prev['ric_tangent'])))
            dg.append(abs(r['grad']-float(prev['ric_grad'])))
            ds.append(abs(r['scal']-float(prev['scal_norm'])))
            rows.append(dict(pair=j,i=i,**r))
        print('pair',j,'time',round(time.perf_counter()-tic,1),flush=True)
    v=lambda k:np.array([r[k] for r in rows])
    checks=dict(N=N,seed=SEED,bootstrap=NBOOT,max_err_tangent=max(dt),max_err_grad=max(dg),
                max_err_scalar=max(ds),max_orth_error=max(v('Q_error')),
                max_trace_err=max(v('trace_error')),min_relative_g_eigen_gap=min(v('relgap_g')),
                positive_tan=int(sum(v('tan_positive'))),positive_grad=int(sum(v('grad_positive'))),
                negative_scal=int(sum(v('scal')<0)),positive_chord=int(sum(v('chord')>0)),
                max_MC_half_difference=max(abs(v(k).mean()) for k in r if '_half_' in k))
    assert max(max(dt),max(dg),max(ds),checks['max_orth_error'],checks['max_trace_err'])<1.e-6
    assert checks['positive_tan']==1919 and checks['positive_grad']==checks['negative_scal']==2064
    save('nodes',rows);aggregate(rows)
    print(checks)
    (OUT/'gpath_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')

def robustness():
    """Direct derivative at segment midpoints, weighted by Fisher speed.

    Check whether one-sided endpoint derivatives or normative constraints on
    the path create the result. All three path variants use the original
    ambient readout Ric, including the path with constrained pre-RMS norms.
    No projection of Ric onto the shell as a new intrinsic metric is assumed.
    """
    s=Story();W=s.emb*s.final_norm
    free=np.array(json.loads((HERE/'geo_knots.json').read_text('utf8')))
    shell=np.array(json.loads((HERE/'geo_shell_knots.json').read_text('utf8')))
    assert free.shape==shell.shape==(16,129,64)
    np.testing.assert_allclose(free[:,[0,-1]],shell[:,[0,-1]],atol=1.e-10)
    rows=[];stats=[]
    idx=np.random.default_rng(SEED+1).integers(0,16,size=(NBOOT,16))
    for mode in ('free','constrained','line'):
        for j in range(len(free)):
            path=free[j]
            if mode=='constrained':path=shell[j]
            if mode=='line':path=np.linspace(path[0],path[-1],len(path))
            u=(path[:-1]+path[1:])*.5
            v=np.diff(path,axis=0)
            if mode=='constrained':
                d=path.shape[1]
                norms=np.linalg.norm(path,axis=-1,keepdims=True)
                h=norms*np.sqrt(1.e-5/(1-norms**2/d))
                h=np.linspace(h[0],h[-1],len(path))
                hmid=(h[1:]+h[:-1])*.5
                rms=np.sqrt(1.e-5+hmid**2/d)
                x=path/norms;dx=np.diff(x,axis=0)
                x=(x[1:]+x[:-1])*.5
                magnitude=np.linalg.norm(x,axis=-1,keepdims=True)
                x=x/magnitude
                dx=(dx-x*np.sum(x*dx,axis=1,keepdims=True))/magnitude
                u=x*hmid/rms
                v=dx*hmid/rms+x*1.e-5*np.diff(h,axis=0)/rms**3
            props=softmax(u@W.T)
            chord=path[-1]-path[0]
            for i,(p,a,b) in enumerate(zip(props,u,v)):
                g,rr,R=calc(p,W,a,full=True,return_tensor=True)
                L=np.linalg.cholesky(g)
                Z=np.vstack([b,-a,chord])@L
                t,h,c=diag(normalize(Z),R)
                if mode=='line':
                    # The secant is identically parallel to the derivative.
                    # Avoid interpreting the sign of floating-point noise.
                    assert abs(t-c)<1.e-10
                    t=c
                rows.append(dict(mode=mode,pair=j,segment=i,speed=np.linalg.norm(Z[0]),
                                 tangent=t,grad=h,chord=c,scal=rr['scal_norm']))
        subset=[r for r in rows if r['mode']==mode]
        for metric in ('tangent','grad','chord','scal','tangent_minus_chord'):
            get=lambda k:np.array([r[k] for r in subset]).reshape(16,-1)
            speed=get('speed')
            weights=speed/speed.sum(1,keepdims=True)
            value=get(metric) if metric!='tangent_minus_chord' else get('tangent')-get('chord')
            x=(value*weights).sum(1)
            frac=((value>0)*weights).sum(1)
            lo,hi=np.percentile(x[idx].mean(axis=1),[2.5,97.5])
            l,h=np.percentile(frac[idx].mean(axis=1),[2.5,97.5])
            stats.append(dict(mode=mode,metric=metric,mean=x.mean(),lo=lo,hi=hi,
                              fraction_positive=frac.mean(),lo_frac=l,hi_frac=h,
                              n_paths_above_zero=int((x>0).sum())))
        print('checked',mode,flush=True)
    save('midpoints',rows);save('robustness',stats)

if __name__=='__main__':
    if '--midpoints-only' not in sys.argv:run()
    robustness()
