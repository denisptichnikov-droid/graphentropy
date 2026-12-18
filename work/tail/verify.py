"""Independent symbolic and small/mid-size numerical regression tests."""
from model import *
from ricci import evaluate,frame
from run import write,read
import sympy as sp

def symbolic():
    # Coordinates are (group probability, slope), not natural coordinates.
    q,y,c=sp.symbols('q y c',positive=True)
    r=2*sp.exp(2*y)/(1+2*sp.exp(2*y))
    u=2*sp.exp(4*y)/(c+2*sp.exp(4*y))
    p=sp.Matrix([q*r,q*(1-r),(1-q)*u,(1-q)*(1-u)])
    J=p.jacobian([q,y])
    g=(J.T*sp.diag(*[1/pi for pi in p])*J).applyfunc(sp.factor)
    assert g[0,1]==0 and sp.simplify(g[0,0]-1/q/(1-q))==0
    E,G=g[0,0],g[1,1]
    # Orthogonal-coordinate Gaussian curvature, no use of third moments.
    expr=(-sp.diff(G,q,2)/2+sp.diff(E,q)*sp.diff(G,q)/(4*E)+sp.diff(G,q)**2/(4*G))/(E*G)
    K=sp.factor(expr.subs(y,0))
    v1=sp.Rational(8,9);v2=32*c/(2+c)**2
    assert sp.simplify(K-sp.Rational(1,4)+v1*v2/(4*(q*v1+(1-q)*v2)**2))==0
    limits=[sp.limit(K.subs(c,v),q,1,dir='-') for v in (1,sp.Rational(1,16))]
    assert limits==[-sp.Rational(3,4),sp.Rational(57,484)]
    x1,x2=sp.symbols('x1 x2',positive=True)
    h=q*x1+(1-q)*x2
    k=(-sp.diff(h,q,2)/2+sp.diff(E,q)*sp.diff(h,q)/(4*E)+sp.diff(h,q)**2/(4*h))/(E*h)
    pair=[sp.factor(k.subs({q:sp.Rational(4,5),x1:a,x2:b})) for a,b in
          [(sp.Rational(9,8),sp.Rational(1,2)),(sp.Rational(5,8),sp.Rational(5,2))]]
    assert pair==[sp.Rational(7,64),-sp.Rational(9,64)]
    count=0
    for m in range(1,25):
        for a in range(m+2):
            for b in range(m+2):
                if a+b<m:continue
                k=max(m-zeros-ones for zeros in range(m+1) for ones in range(m+1-zeros)
                      if m-zeros<=a and m-ones<=b)
                assert k==min(m,a,b,a+b-m)
                count+=1
    return dict(limits=list(map(str,limits)),example=list(map(str,pair)),rank_cases=count)

def old260():
    sys.path.insert(0,str(ROOT.parent/'lm_pretrain'))
    from stories import Story
    m=Story()
    w=m.emb*m.final_norm
    ids=np.load(ROOT.parent/'lm'/'contexts.npy')
    # Original 6 soft settings, plus two hard rank-boundary settings.
    if (ROOT/'reference_260K.csv').exists():
        records=read(ROOT/'reference_260K.csv')
    else:
        old=read(ROOT.parent/'aniso'/'rare.csv')
        hard=read(ROOT.parent/'aniso'/'head_drop_contexts.csv')
        hard=[r for r in hard if int(r['kept']) in (65,66) and r['condition']=='top']
        records=old+[dict(case=r['case'],top=r['kept'],beta=-1,K=r['K'],RH=r['R_H']) for r in hard]
    assert len(records)==len({(r['case'],r['top'],r['beta']) for r in records})==2048
    U=rms(m.forward(ids)[1][-1][:,-1])
    rows=[]
    for r in records:
        i=int(r['case']);k=int(r['top']);beta=int(r['beta'])
        z=w@U[i];o=np.argsort(-z);z=z[o];W=w[o]
        if beta==-1:z=z[:k];W=W[:k]
        else:z[k:]-=beta
        # Gauss inside the sphere, SVD, no use of scalar contraction.
        p=prob(z);s=np.sqrt(p);n,d=W.shape
        Q,a,_=np.linalg.svd(s[:,None]*(W-p@W),full_matrices=False)
        v=Q.T@(s*(z-p@z));v/=np.linalg.norm(v)
        P=Q@Q.T;N=np.eye(len(p))-P-np.outer(s,s)
        b=N@(P.diagonal()/s)
        D=N@(((Q@v)/s)[:,None]*Q)
        K=.25+(b@b-np.einsum('ij,ij,ij,i,j',N,P,P,1/s,1/s))/(4*d*(d-1))
        RH=.25+(b@(D@v)-(D*D).sum())/(4*(d-1))
        rows.append(dict(index=i,k=k,beta=beta,K=K,RH=RH,
              errK=abs(K-float(r['K']))/(1+abs(float(r['K']))),
              errRH=abs(RH-float(r['RH']))/(1+abs(float(r['RH'])))))
    write(rows,ROOT/'audit_260K.csv')
    assert max(max(r['errK'],r['errRH']) for r in rows)<1e-6
    return dict(n260K=len(rows),max_err_K=max(r['errK'] for r in rows),max_err_RH=max(r['errRH'] for r in rows))
def old15():
    m=Net('15M')
    ids=np.load(IDS)
    rows=[]
    paths=sorted((ROOT.parent/'aniso'/'operators').glob('*.npz'))
    if len(paths)!=32:
        for r in read(ROOT/'reference_15M.csv'):
            i=int(r['index']);trial=r['trial']
            u=m.forward(ids[i:i+1,:24 if trial=='period' else 23])[0]
            old=np.array(json.loads(r['u']))
            rows.append(dict(index=i,trial=trial,max_u=abs(old-u).max(),RH=r['RH'],K=r['K']))
    for path in paths if len(paths)==32 else []:
        ni,trial=path.stem.split('_');i=int(ni)
        u=m.forward(ids[i:i+1,:24 if trial=='period' else 23])[0]
        a=np.load(path)
        # Re-project the full stored tensor on its entropy direction.
        v=a['E'].T@u*np.sqrt(a['lam']);v/=np.linalg.norm(v)
        rows.append(dict(index=i,trial=trial,max_u=abs(a['u']-u).max(),RH=v@a['R']@v,K=np.trace(a['R'])/len(u)))
    assert len(rows)==len({(r['index'],r['trial']) for r in rows})==32
    assert max(r['max_u'] for r in rows)<1e-9
    write(rows,ROOT/'audit_15M.csv')
    return dict(n15M=len(rows),max_state_error=max(r['max_u'] for r in rows),tensor_reprojection=len(paths)==32)
if __name__=='__main__':
    out=symbolic();print(out,flush=True)
    out.update(old260());print(out,flush=True)
    out.update(old15());print(out,flush=True)
    (ROOT/'math_checks.json').write_text(json.dumps(out,indent=2),'utf8')
