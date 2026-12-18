"""True downstream effect of the last-position residual and one discrete token replacement."""
from fisher import *
from large import Story,Large,dual,jac
from probe import spectral,kld
from time import time
def trace(tag):
    big=tag=='15M';s=Large() if big else Story()
    W=s.emb*s.final_norm
    ids=np.load(D/('contexts15.npy' if big else 'contexts.npy'))
    n=64 if big else 128
    test=ids[:n]
    shift=test.copy()
    # Deterministic matched source of replacement tokens, other half of the same panel.
    for i,seq in enumerate(test):
        shift[i,-4]=next(ids[128+(i+j)%128,-4] for j in range(128) if ids[128+(i+j)%128,-4]!=seq[-4])
    z,hs=s.forward(test);w,other=s.forward(shift)
    truth=kld(z[:,-1],w[:,-1]);prob=softmax(z[:,-1])
    rows=[];examples=[];tic=time()
    for i,seq in enumerate(test):
        h=hs[-1][i,-1];p=prob[i];u=norm(h)
        g=get_g(p,W)[1]
        A=np.linalg.cholesky(g).T@((np.eye(s.dim)-np.outer(u,u)/s.dim)/np.sqrt((h*h).mean()+1.e-5))
        J=jac(s,seq)
        dx=s.emb[shift[i,-4]]-s.emb[seq[-4]]
        dh=other[-1][i,-1]-h
        q=lambda x:.5*np.dot(x,x)
        delta=w[i,-1]-z[i,-1]
        examples.append(dict(model=tag,case=i,old=int(seq[-4]),new=int(shift[i,-4]),kl=truth[i],
                        input=np.linalg.norm(dx),pred_h=np.linalg.norm(J[-1]@dx),q_input=q(A@(J[-1]@dx)),
                        observed_h=np.linalg.norm(dh),q_residual=q(A@dh),
                        q_logits=.5*p@(delta-p@delta)**2))
        B=np.eye(s.dim)
        for l in range(s.n_layers,0,-1):
            # B = d final residual / d current residual with other positions fixed.
            Y=A@B
            st=spectral(Y);sj=spectral(Y@J[l-1])
            v=hs[l][i,-1];c=np.linalg.norm(v)
            lp=softmax(W@norm(v));lg=get_g(lp,W)[1]
            lens=response(lg,v,np.eye(s.dim))
            err=''
            if i<2:
                vec=np.random.default_rng(l+127).normal(size=s.dim);vec/=np.linalg.norm(vec)
                x=np.repeat(hs[l][i:i+1],2,axis=0);eps=1.e-5
                x[0,-1]+=eps*vec;x[1,-1]-=eps*vec
                for ll in range(l,s.n_layers):x=s.block(x,ll)
                diff=(x[0,-1]-x[1,-1])/(2*eps)
                err=float(np.linalg.norm(diff-B@vec)/np.linalg.norm(diff));assert err<1.e-5
            rows.append(dict(model=tag,case=i,layer=l,H_lens=H(lp),lens_to_real=kld(z[i,-1],W@norm(v)),
                         S_true=st[2],S_lens=lens['f_ent'],true_rms=st[0]*c/np.sqrt(s.dim),
                         lens_rms=lens['f_fro']*c/np.sqrt(s.dim),S_path=sj[2],F_path=sj[0],
                         jac_err=err))
            if l>1:
                a=dual(s,l-1,hs[l-1][i:i+1],np.eye(s.dim)[:,None,:])[1]
                B=B@a[:,0].T
        if (i+1)%8==0:print(tag,i+1,round(time()-tic,1),flush=True)
    save('through_'+tag+'.csv',rows)
    save('replace_'+tag+'.csv',examples)
if __name__=='__main__':trace('260K');trace('15M')
