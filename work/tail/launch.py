"""Orchestrate the local measurements. Only reads already downloaded files."""
from pathlib import Path
import os,subprocess,sys,time,concurrent.futures as cf
ROOT=Path(__file__).resolve().parent
def run(label,which='all',jobs=2,threads=3,n=48,sc=8):
    def call(args):
        import subprocess
        env={**os.environ,'OPENBLAS_NUM_THREADS':str(threads),'MKL_NUM_THREADS':str(threads),'OMP_NUM_THREADS':str(threads)}
        cmd=[sys.executable,'-B',*map(str,args)]
        print('Start',args,flush=True)
        with (ROOT/('_'+'_'.join(map(str,args))+'.log')).open('a',encoding='utf-8') as f:
            p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(('failed',args,p.returncode))
        print('Finish',args,flush=True)
    if which in ['all','base']:
        if label in ['15M','42M','110M']:call(['model.py',label])
        with cf.ThreadPoolExecutor(jobs) as ex:
            list(ex.map(call,[['run.py',label,n,sc,i,jobs] for i in range(jobs)]))
    if which in ['all','extra']:
        with cf.ThreadPoolExecutor(2) as ex:
            list(ex.map(call,[['single.py',label],['limit.py',label],['support.py',label],['control.py',label]]))
        call(['audit.py',label])
if __name__=='__main__':run(*sys.argv[1:3],*[int(x) for x in sys.argv[3:]])
