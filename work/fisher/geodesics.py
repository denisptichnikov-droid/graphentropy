"""Fisher geodesic bounds on a 64-dimensional softmax readout.

Run python -B geodesics.py. Requires only NumPy, SciPy, the local Story model
and ../lm/contexts.npy. No changes to previous results. All logs are natural.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'

from pathlib import Path
import sys, csv, json
from time import perf_counter
import numpy as np
from scipy.special import softmax
from scipy.linalg import solveh_banded
from numpy.polynomial.legendre import leggauss

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'lm_pretrain'))
from stories import Story

SEED=2781
NPAIRS=16
# Choose a strictly interior feasible set for the (variable) knots.
R=8.-1.e-6

def read_pairs():
    ids=np.load(D.parent/'lm'/'contexts.npy',allow_pickle=False)
    pairs=np.random.default_rng(SEED).choice(np.arange(128,256),size=(NPAIRS,2),replace=False)
    s=Story()
    w=s.emb*s.final_norm
    z,h=s.forward(ids[pairs.ravel()])
    x=h[-1][:,-1]
    u=x/np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1.e-5)
    assert np.max(np.linalg.norm(u,axis=1))<R
    assert np.max(np.abs(z[:,-1]-u@w.T))<1.e-11
    return pairs,w,u.reshape(NPAIRS,2,-1)

def energy(u,w,tau=0.,order=2):
    """Fixed knots in u coordinates, connected by straight segments.
    The energy integrated along each segment is the symmetric KL, exactly.
    Hessian blocks follow by differentiating the softmax covariance.
    """
    n,d=len(u)-1,u.shape[1]
    v=u[1:-1]
    slack=R**2-np.sum(v*v,axis=1)
    if np.min(slack)<=0:
        if order!=0: raise ValueError('infeasible')
        return np.inf
    z=u@w.T
    p=softmax(z,axis=1)
    E=n*np.sum(np.diff(p,axis=0)*np.diff(z,axis=0))-tau*np.log(slack).sum()
    if order==0:return E
    dz=np.diff(z,n=2,axis=0)
    weights=p[1:-1]*(dz-(p[1:-1]*dz).sum(1,keepdims=True))
    g=-n*((np.diff(p,n=2,axis=0)+weights)@w)+(2*tau/slack)[:,None]*v
    if order==1:return E,g
    m=p@w
    cov=w.T@(p[:,:,None]*w)-m[:,:,None]*m[:,None,:]
    u3=weights@w
    third=w.T@(weights[:,:,None]*w)-m[1:-1,:,None]*u3[:,None,:]-u3[:,:,None]*m[1:-1,None,:]
    diag=n*(4*cov[1:-1]-third)
    diag+=(2*tau/slack)[:,None,None]*np.eye(d)+(4*tau/slack**2)[:,None,None]*v[:,:,None]*v[:,None,:]
    off=-n*(cov[1:-2]+cov[2:-1])
    return E,g,diag,off

def banded(diag,off):
    """Lower storage of a symmetric block tridiagonal Hessian."""
    n,d=diag.shape[:2]
    band=np.zeros((2*d,n*d))
    i,j=np.tril_indices(d)
    offsets=np.arange(n)[:,None]*d
    band[i-j,offsets+j]=diag[:,i,j]
    i,j=np.indices((d,d)).reshape(2,-1)
    band[d+i-j,offsets[:-1]+j]=off[:,i,j]
    return band

def optimize(u,w):
    """Damped Newton continuation with a decreasing log barrier."""
    n,d=len(u)-1,u.shape[1]
    u=u.copy()
    steps=0
    trace=[]
    for t in (1.e-4,1.e-6,1.e-8,1.e-10):
        tau=t/(n-1)
        damping=0.
        for _ in range(90):
            val,g,diag,off=energy(u,w,tau)
            B=banded(diag,off)
            orig=B[0].copy()
            for tries in range(25):
                B[0]=orig+damping
                try:
                    move=solveh_banded(B,-g.ravel(),lower=True,check_finite=False).reshape(-1,d)
                    break
                except np.linalg.LinAlgError:
                    damping=max(1.e-6,damping*5.)
            else:raise ArithmeticError('Newton step failed')
            decrement=-np.sum(move*g)
            if decrement<max(2.e-13,t*1.e-4):break
            alpha=1.
            trial=u.copy()
            for tries in range(50):
                trial[1:-1]=u[1:-1]+alpha*move
                nextval=energy(trial,w,tau,0)
                if nextval<=val-.01*alpha*decrement:break
                alpha*=.5
            else:raise ArithmeticError('Backtracking failed')
            u=trial
            damping=damping*.3 if alpha>.015 else damping
            steps+=1
        trace.append((steps,float(decrement),float(energy(u,w,0.,0)),float(np.max(np.linalg.norm(u[1:-1],axis=1)))))
    return u,trace

def length(u,w,nq=16):
    """Fisher arc length along linearly interpolated u, by Gaussian quadrature."""
    z=u@w.T
    nodes,q=leggauss(nq)
    dz=np.diff(z,axis=0)
    out=np.zeros(len(dz))
    for f,weight in zip(.5*(nodes+1),.5*q):
        prob=softmax(z[:-1]+f*dz,axis=1)
        out+=weight*np.sqrt(np.sum(prob*(dz-np.sum(prob*dz,axis=1,keepdims=True))**2,axis=1))
    return out

def arc(p,q,t):
    a,b=np.sqrt(p),np.sqrt(q)
    theta=np.arccos(np.clip(a@b,-1.,1.))
    return 2*theta,((np.sin(theta*(1-t[:,None]))*a+np.sin(theta*t[:,None])*b)/np.sin(theta))**2

def entropy(p):
    return -np.sum(p*np.log(p),axis=-1)

def interpolate(u,n):
    t=np.linspace(0.,1.,n+1)
    s=np.linspace(0.,1.,len(u))
    return np.stack([np.interp(t,s,c) for c in u.T],axis=1)

def test():
    _,w,pts=read_pairs()
    u=interpolate(pts[0],8)
    E,g,diag,off=energy(u,w,1.e-4)
    B=banded(diag,off)
    X=np.random.default_rng(SEED).normal(size=u.shape)
    X[[0,-1]]=0.
    h=1.e-6
    ep,gp=energy(u+h*X,w,1.e-4,1)
    em,gm=energy(u-h*X,w,1.e-4,1)
    gd=(ep-em)/(2*h)
    hd=(gp-gm).ravel()/(2*h)
    H=np.zeros((g.size,g.size))
    for k,b in enumerate(B):
        H+=np.diag(b[:g.size-k],-k)
    H+=np.tril(H,-1).T
    return float(abs(gd-np.sum(g*X[1:-1]))/abs(gd)),float(np.linalg.norm(hd-H@X[1:-1].ravel())/np.linalg.norm(hd))

def at_length(u,w,t):
    """Match paths by fraction of Fisher arc length, using local inversion."""
    lens=length(u,w)
    a=np.r_[0.,np.cumsum(lens)]
    y=t*a[-1]
    i=np.clip(np.searchsorted(a,y)-1,0,len(lens)-1)
    target=y-a[i]
    step=u[i+1]-u[i]
    f=target/lens[i]
    z=u[i]@w.T
    dz=step@w.T
    def speed(frac):
        p=softmax(z+frac[:,None]*dz,axis=1)
        return np.sqrt(np.sum(p*(dz-np.sum(p*dz,axis=1,keepdims=True))**2,axis=1))
    nodes,q=leggauss(10)
    for _ in range(5):
        d=f*sum(.5*weight*speed(f*.5*(1+x)) for x,weight in zip(nodes,q))
        f=np.clip(f+(target-d)/speed(f),0.,1.)
    assert np.max(np.abs(target-d))<1.e-10
    return u[i]+f[:,None]*step

def residual_norm(u):
    r=np.linalg.norm(u,axis=1)
    return r*np.sqrt(1.e-5/(1.-r*r/u.shape[1]))

def distance(p,q):
    return 4.*np.arcsin(.5*np.linalg.norm(np.sqrt(p)-np.sqrt(q),axis=-1))

def bounds(u,w,subdiv=8):
    """Lower and upper bounds on length of THIS path. The whole family's
    intrinsic distance has the sphere distance as a separate lower bound."""
    z=interpolate(u,(len(u)-1)*subdiv)@w.T
    p=softmax(z,axis=1)
    d=np.sum(distance(p[1:],p[:-1]))
    a=np.sum(np.sqrt(np.sum(np.diff(p,axis=0)*np.diff(z,axis=0),axis=1)))
    return d,a

def write_csv(name,rows):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows,keys):
    return {k:{name:float(fun([r[k] for r in rows])) for name,fun in
                [('min',np.min),('median',np.median),('max',np.max)]} for k in keys}

def main():
    t0=perf_counter()
    derivative=test()
    assert max(derivative)<1.e-6
    pairs,w,pts=read_pairs()
    ts=np.linspace(0.,1.,129)
    mesh=(8,16,32,64,128)
    rows=[]; paths=[]; convergence=[]; knots=[]
    design=np.column_stack([np.ones(len(w)),w])
    Q=np.linalg.qr(design,mode='reduced')[0]
    for i,ends in enumerate(pts):
        dfr,a=arc(*softmax(ends@w.T,axis=1),ts)
        step_err=np.max(abs(distance(a[1:],a[:-1])-dfr/(len(ts)-1)))
        assert step_err<1.e-12
        h_arc=entropy(a)
        logmid=np.log(a[len(ts)//2])
        logit_resid=np.sqrt(np.mean((logmid-Q@(Q.T@logmid))**2))
        uline=interpolate(ends,128)
        dline=length(uline,w).sum()
        line=at_length(uline,w,ts)
        b=softmax(line@w.T,axis=1)
        h_line=entropy(b)
        prev=np.nan; u=ends
        for n in mesh:
            u,trace=optimize(interpolate(u,n),w)
            lopt=length(u,w).sum()
            norm_interior=np.max(np.linalg.norm(u[1:-1],axis=1))
            step_change=abs(lopt-prev)/dfr if np.isfinite(prev) else None
            prev=lopt
            assert np.all(u[[0,-1]]==ends)
            assert norm_interior<R and dfr-1.e-11<=lopt<=dline+1.e-11
            convergence.append(dict(pair=i,n=n,steps=trace[-1][0],newton_decrement=trace[-1][1],
                energy=trace[-1][2],max_interior_radius=norm_interior,L_opt=lopt,
                gap_rel=lopt/dfr-1,change_rel=step_change))
        low,high=bounds(u,w)
        assert low<=lopt+1.e-11 and high>=lopt-1.e-11
        opt=at_length(u,w,ts)
        c=softmax(opt@w.T,axis=1)
        h_opt=entropy(c)
        d_ac=distance(a,c)
        d_ab=distance(a,b)
        opt_h=residual_norm(opt)
        line_h=residual_norm(line)
        for j,t in enumerate(ts):
            paths.append(dict(pair=i,t=t,H_arc=h_arc[j],H_line=h_line[j],H_opt=h_opt[j],
                 d_arc_opt=d_ac[j],d_arc_line=d_ab[j],norm_u_opt=np.linalg.norm(opt[j]),
                 norm_h_opt=opt_h[j],norm_h_line=line_h[j],norm_u_line=np.linalg.norm(line[j]),
                 top_arc=a[j].argmax(),top_opt=c[j].argmax(),top_line=b[j].argmax()))
        rows.append(dict(pair=i,index_a=pairs[i,0],index_b=pairs[i,1],d_FR=dfr,L_line=dline,L_opt=lopt,
             L_opt_lower=low,L_opt_upper=high,line_excess_rel=dline/dfr-1,opt_excess_rel=lopt/dfr-1,
             certified_gap_rel=high/dfr-1,saving_rel=1.-lopt/dline,change_rel=step_change,
             quadrature_bracket=high-low,logit_residual_mid=logit_resid,arc_step_error=step_err,
             max_d_arc_opt=d_ac.max(),max_d_arc_line=d_ab.max(),
             max_H_arc_opt=np.max(np.abs(h_opt-h_arc)),max_H_arc_line=np.max(np.abs(h_line-h_arc)),
             H0=h_arc[0],H1=h_arc[-1],H_arc_max=h_arc.max(),H_opt_max=h_opt.max(),
             H_line_max=h_line.max(),H_bump=h_opt.max()-max(h_opt[0],h_opt[-1]),
             h_norm_endpoint=np.mean(opt_h[[0,-1]]),h_norm_mid=opt_h[len(ts)//2],
             h_norm_ratio_mid=opt_h[len(ts)//2]/np.mean(opt_h[[0,-1]]),max_radius=norm_interior))
        knots.append(u.tolist())
        print(i,round(perf_counter()-t0,1),round(dfr,5),round(lopt,5),round(dline,5),
              'upper gap, ppm',round((high/dfr-1)*1.e6,1),flush=True)
    stats=summarize(rows,list(rows[0])[3:])
    stats['checks']={'gradient_error':derivative[0],'hessian_error':derivative[1],
        'max_newton_decrement':max(r['newton_decrement'] for r in convergence),
        'max_interior_radius_all_meshes':float(max(r['max_interior_radius'] for r in convergence))}
    stats['meshes']={n:summarize([r for r in convergence if r['n']==n],['gap_rel']) for n in mesh}
    stats['n_pairs']=len(rows)
    stats['seed']=SEED
    stats['n_peak_above_endpoints_0p01']=int(sum(r['H_bump']>.01 for r in rows))
    write_csv('geo_pairs.csv',rows)
    write_csv('geo_convergence.csv',convergence)
    write_csv('geo_paths.csv',paths)
    (D/'geo_summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
    (D/'geo_knots.json').write_text(json.dumps(knots,separators=(',',':'),allow_nan=False),encoding='utf8')

def shell_radius(ends,n):
    """Fix the norm of the pre-RMS residual at all path parameters."""
    raw=np.linspace(*residual_norm(ends),n+1)
    return raw/np.sqrt(raw**2/ends.shape[1]+1.e-5)

def shell_knots(u,radii):
    v=u*(radii/np.linalg.norm(u,axis=1))[:,None]
    v[[0,-1]]=u[[0,-1]]
    return v

def shell_optimize(u,w):
    """Newton iteration on a product of spheres. The discrete energy is a
    surrogate with straight u segments. The reported length uses spherical
    projection between knots as well, constrained at every point."""
    n,d=len(u)-1,u.shape[1]
    radii=shell_radius(u[[0,-1]],n)
    u=shell_knots(u,radii)
    damping=0.
    I=np.eye(d)
    for it in range(60):
        val,g,diag,off=energy(u,w)
        unit=u[1:-1]/radii[1:-1,None]
        v=unit.copy()
        v[:,-1]+=np.sign(v[:,-1]+1.e-16)
        T=I[:,:-1]-(2./np.sum(v*v,axis=1))[:,None,None]*v[:,:,None]*v[:,None,:-1]
        TT=T.transpose(0,2,1)
        diag=TT@diag@T-((g*unit).sum(1)/radii[1:-1])[:,None,None]*I[:-1,:-1]
        off=TT[1:]@off@T[:-1]
        tg=(TT@g[:,:,None])[:,:,0]
        B=banded(diag,off)
        orig=B[0].copy()
        for tries in range(25):
            B[0]=orig+damping
            try:
                move=solveh_banded(B,-tg.ravel(),lower=True,check_finite=False).reshape(-1,d-1)
                break
            except np.linalg.LinAlgError:
                damping=max(1.e-6,damping*5.)
        else:raise ArithmeticError('Newton step failed')
        decrement=-np.sum(move*tg)
        if decrement<2.e-12:break
        alpha=1.
        dx=(T@move[:,:,None])[:,:,0]
        trial=u.copy()
        for tries in range(50):
            trial[1:-1]=u[1:-1]+alpha*dx
            v=shell_knots(trial,radii)
            nextval=energy(v,w,0.,0)
            if nextval<=val-.01*alpha*decrement:break
            alpha*=.5
        else:raise ArithmeticError('Backtracking failed')
        u=v
        damping=damping*.15
    return u,it+1,decrement

def shell_length(u,w,nq=16):
    """Integrate the Fisher length of a piecewise normalized interpolation.
    The norm in h varies linearly over the complete path, also within each
    interval, staying between the two recorded endpoint norms."""
    nodes,q=leggauss(nq)
    norm=np.linalg.norm(u,axis=1,keepdims=True)
    s=u/norm
    ds=np.diff(s,axis=0)
    h=np.linspace(*residual_norm(u[[0,-1]]),len(u))[:,None]
    dh=np.diff(h,axis=0)
    result=0.
    for f,weight in zip(.5*(nodes+1),.5*q):
        x=s[:-1]+f*ds
        xn=np.linalg.norm(x,axis=1,keepdims=True)
        a=x/xn
        da=(ds-a*np.sum(a*ds,axis=1,keepdims=True))/xn
        b=h[:-1]+f*dh
        rms=np.sqrt(1.e-5+b*b/u.shape[1])
        radius=b/rms
        dr=1.e-5*dh/rms**3
        v=a*radius
        dv=a*dr+da*radius
        assert np.max(abs(residual_norm(v)-b.ravel()))<1.e-7
        p=softmax(v@w.T,axis=1)
        dz=dv@w.T
        speed=np.sqrt(np.sum(p*(dz-(dz*p).sum(1,keepdims=True))**2,axis=1))
        result+=weight*speed.sum()
    return float(result)

def shell():
    """Additional control with linearly constrained pre-RMS norms."""
    t0=perf_counter()
    pairs,w,pts=read_pairs()
    rows=[]; convergence=[]; knots=[]
    for i,ends in enumerate(pts):
        dfr=distance(*softmax(ends@w.T,axis=1))
        naive=shell_length(ends,w,64)
        u=ends
        prev=None
        for n in (8,16,32,64,128):
            u,it,dec=shell_optimize(interpolate(u,n),w)
            ell=shell_length(u,w,16)
            qerr=abs(ell-shell_length(u,w,8))
            assert dfr<=ell<=naive and qerr<1.e-9
            change=abs(ell-prev)/dfr if prev is not None else None
            convergence.append(dict(pair=i,n=n,iterations=it,decrement=dec,L_shell=ell,
                                    rel_gap=ell/dfr-1,change_rel=change,quadrature_error=qerr))
            prev=ell
        lo,hi=sorted(residual_norm(ends))
        rows.append(dict(pair=i,index_a=pairs[i,0],index_b=pairs[i,1],d_FR=dfr,L_shell_naive=naive,
                         L_shell=ell,gap_naive=naive/dfr-1,gap_shell=ell/dfr-1,
                         change_rel=change,quadrature_error=qerr,h_min=lo,h_max=hi))
        knots.append(u.tolist())
        print('shell',i,round(perf_counter()-t0,1),round((ell/dfr-1)*1.e6,1),'ppm',flush=True)
    stats=summarize(rows,list(rows[0])[3:])
    stats['max_final_decrement']=float(max(r['decrement'] for r in convergence if r['n']==128))
    stats['max_iterations']=int(max(r['iterations'] for r in convergence))
    write_csv('geo_shell.csv',rows)
    write_csv('geo_shell_convergence.csv',convergence)
    (D/'geo_shell_summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False),encoding='utf8')
    (D/'geo_shell_knots.json').write_text(json.dumps(knots,separators=(',',':'),allow_nan=False),encoding='utf8')

if __name__=='__main__':
    if '--shell' not in sys.argv:
        main()
    if '--base' not in sys.argv:
        shell()
