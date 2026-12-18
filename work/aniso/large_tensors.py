from kernel import *
CASES=np.random.default_rng(69279).choice(np.arange(128,256),size=16,replace=False)
def calculate(job=0,jobs=1):
    m=Large()
    ids=np.load(D/'contexts15.npy')
    W=m.emb*m.final_norm
    folder=OUT/'operators';folder.mkdir(exist_ok=True)
    t0=time.time()
    for i,ix in enumerate(CASES):
        if i%jobs!=job:continue
        for cond in ('period','cut'):
            name=folder/f'{ix}_{cond}.npz'
            if name.exists():continue
            seq=ids[ix:ix+1,:24 if cond=='period' else 23]
            h=m.forward(seq)[1][-1][0,-1];u=norm(h)
            lam,E,R,info=tensor(W,u,block=1024)
            np.savez(name,lam=lam,E=E,R=R,u=u,**info)
            print(ix,cond,round(time.time()-t0,1),round(info['scalar'],4),round(info['grad'],4),flush=True)
if __name__=='__main__':calculate(*[int(x) for x in sys.argv[1:]])
