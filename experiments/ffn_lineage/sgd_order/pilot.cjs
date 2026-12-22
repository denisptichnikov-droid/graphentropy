// Graphentropy FFN provenance, 2026-12-22, Node >=18, no npm.
// Adapted from ../lineage.cjs at 7364330. Split RNG can now be decoupled from example-order RNG.
// Fisher, Iris, doi:10.24432/C56C76. Aeberhard and Forina, Wine, doi:10.24432/C5PC7J.
// Charytanowicz et al., Seeds, doi:10.24432/C5H30K. UCI, CC BY 4.0. Train-only z-score.
'use strict';
function fitNet(kind,seed,suite,source,activation='relu',epochsN=18,L=8,initSeed=seed,splitSeed=seed){
 const att=kind==='Transformer',D=att?6:8,J=att?8:12,N=att?3:1,K=3,S=.45;
 const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)),vec=n=>new Float64Array(n);
 function rand(s){return ()=>{let t=s+=0x6D2B79F5;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
 const r=rand(77113+initSeed),mix=rand(89323+seed),split=splitSeed===seed?mix:rand(89323+splitSeed);
 const P=source[0].length-1,train=[],test=[];
 for(let c=0;c<3;c++){
  const g=source.filter(a=>a[P]===c).map(a=>a.slice());
  for(let i=g.length-1;i>0;i--){let j=Math.floor(split()*(i+1));[g[i],g[j]]=[g[j],g[i]]}
  const k=Math.round(.8*g.length);train.push(...g.slice(0,k));test.push(...g.slice(k))
 }
 for(let i=0;i<P;i++){
  const mu=train.reduce((z,a)=>z+a[i],0)/train.length;
  const sd=Math.sqrt(train.reduce((z,a)=>z+(a[i]-mu)**2,0)/train.length);
  for(let a of train.concat(test))a[i]=(a[i]-mu)/sd
 }
 const params=[];
 function init(n,scale){let pos=params.length;for(let i=0;i<n;i++)params.push((2*r()-1)*scale);return pos}
 const stem=init(D*(N+P),Math.sqrt(1.5/P)),A=att?4*K*D:0;
 const block=arr(L,()=>{
   let pos=params.length;
   if(att){init(3*K*D,Math.sqrt(3/D));init(K*D,Math.sqrt(1/K))}
   init(J*D,Math.sqrt(4/D));init(J*D,Math.sqrt(1/J));return pos
 });
 const head=init(3*D,Math.sqrt(3/D)),w=Float64Array.from(params),g=vec(w.length),m=vec(w.length),v=vec(w.length);
 const size=N*D,cache=arr(L,()=>({x:vec(size),q:vec(N*3*K),p:vec(N*N),mix:vec(N*K),r:vec(size),u:vec(N*J),dh:vec(N*J),a:vec(N),b:vec(N)}));
 const state=vec(size),grad=vec(size),logit=vec(3),tmp=vec(size),du=vec(N*J),dm=vec(N*K),dq=vec(N*3*K),dp=vec(N);
 function linear(x,a,I,O,y,times=N){
  for(let b=0;b<times;b++)for(let j=0;j<O;j++){
   let l=0,k=a+j*I;
   for(let i=0;i<I;i++)l+=x[b*I+i]*w[k+i];
   y[b*O+j]=l
  }
 }
 function back(x,a,I,O,dy,dx,times=N){
  dx.fill(0);
  for(let b=0;b<times;b++)for(let j=0;j<O;j++){
    const t=dy[b*O+j]; if(t===0)continue;
    let k=a+j*I;
    for(let i=0;i<I;i++){g[k+i]+=(a===head?1:S)*t*x[b*I+i];dx[b*I+i]+=t*w[k+i]}
  }
 }
 function norm(y,inv){
  for(let b=0;b<N;b++){
    let d=0;
    for(let i=b*D;i<(b+1)*D;i++)d+=state[i]*state[i];
    const c=inv[b]=1/Math.sqrt(1e-5+d/D);
    for(let i=b*D;i<(b+1)*D;i++)y[i]=state[i]*c;
  }
 }
 function resGrad(x,inv){
  for(let b=0;b<N;b++){
    let dot=0;
    for(let i=b*D;i<(b+1)*D;i++)dot+=x[i]*tmp[i];
    const c=inv[b];
    for(let i=b*D;i<(b+1)*D;i++)grad[i]+=S*c*(tmp[i]-x[i]*dot/D)
  }
 }
 const temp=1/Math.sqrt(K);
 function attention(c,pos){
  norm(c.x,c.a);
  const q=c.q,p=c.p,h=c.mix;linear(c.x,pos,D,3*K,q);h.fill(0);
  for(let b=0;b<N;b++){
   let mx=-Infinity,total=0;
   for(let j=0;j<N;j++){
     let z=0;
     for(let k=0;k<K;k++)z+=q[3*b*K+k]*q[(3*j+1)*K+k];
     p[b*N+j]=z*temp;mx=Math.max(mx,z*temp)
   }
   for(let j=0;j<N;j++)total+=p[b*N+j]=Math.exp(p[b*N+j]-mx);
   for(let j=0;j<N;j++){
     let a=p[b*N+j]/=total;
     for(let k=0;k<K;k++)h[b*K+k]+=a*q[(3*j+2)*K+k]
   }
  }
  linear(h,pos+3*K*D,K,D,tmp);
  for(let i=0;i<size;i++)state[i]+=S*tmp[i]
 }
 function attback(c,pos){
  back(c.mix,pos+3*K*D,K,D,grad,dm);dq.fill(0);
  let q=c.q,p=c.p;
  for(let b=0;b<N;b++){
   let sum=0;
   for(let j=0;j<N;j++){
    let d=0;
    for(let k=0;k<K;k++){
     d+=dm[b*K+k]*q[(3*j+2)*K+k];
     dq[(3*j+2)*K+k]+=p[b*N+j]*dm[b*K+k];
    }
    dp[j]=d;sum+=d*p[b*N+j]
   }
   for(let j=0;j<N;j++){
    const z=(dp[j]-sum)*p[b*N+j]*temp;
    for(let k=0;k<K;k++){
     dq[3*b*K+k]+=z*q[(3*j+1)*K+k];dq[(3*j+1)*K+k]+=z*q[3*b*K+k]
    }
   }
  }
  back(c.x,pos,D,3*K,dq,tmp);resGrad(c.x,c.a)
 }
 function input(a){
   for(let p=0;p<N;p++)for(let i=0;i<D;i++)state[p*D+i]=w[p*D+i];
   for(let f=0;f<P;f++){
     let k=(att?1+(f%2):0)*D;
     for(let i=0;i<D;i++)state[k+i]+=a[f]*w[(f+N)*D+i]
   }
 }
 function step(j,skipAtt=false){
   let c=cache[j],pos=block[j];
   if(att&&!skipAtt)attention(c,pos);
   norm(c.r,c.b);linear(c.r,pos+A,D,J,c.u);
   for(let i=0;i<c.u.length;i++){
       let x=c.u[i],s=activation==='relu'?+(x>0):1/(1+Math.exp(-x));
       c.u[i]=activation==='relu'?Math.max(0,x):x/(1+Math.exp(-x));c.dh[i]=activation==='relu'?s:s*(1+x*(1-s))
   }
   linear(c.u,pos+A+J*D,J,D,tmp);
   for(let i=0;i<size;i++)state[i]+=S*tmp[i];
 }
 function read(){linear(state,head,D,3,logit,1);return logit}
 const all=(1<<L)-1;
 function forward(a,mask=all,skipAtt=false){
  input(a);
  for(let j=0;j<L;j++)if(mask&(1<<j))step(j,skipAtt);
  return read();
 }
 const ygrad=vec(3);
 function backward(a){
   let m=Math.max(...logit),sum=0;for(let i=0;i<3;i++)sum+=ygrad[i]=Math.exp(logit[i]-m);
   for(let i=0;i<3;i++)ygrad[i]=ygrad[i]/sum-+(i===a[P]);
   back(state,head,D,3,ygrad,grad,1);
   for(let j=L-1;j>=0;j--){
     let c=cache[j],pos=block[j];
     back(c.u,pos+A+J*D,J,D,grad,du);
     for(let i=0;i<c.u.length;i++)du[i]*=c.dh[i];
     back(c.r,pos+A,D,J,du,tmp);resGrad(c.r,c.b);
     if(att)attback(c,pos)
   }
   for(let i=0;i<size;i++)g[i]+=grad[i];
   for(let f=0;f<P;f++)for(let i=0;i<D;i++)g[(N+f)*D+i]+=a[f]*grad[(att?1+f%2:0)*D+i];
 }
 function gradientCheck(){
   const a=train[17],eps=1e-5;let max=0,failed=0;
   const obj=()=>{let z=forward(a);return Math.log(z.reduce((s,x)=>s+Math.exp(x),0))-z[a[P]]};
   g.fill(0);forward(a);backward(a);
   let count=0;
   for(let i=0;i<w.length;i+=7){
    const val=w[i];w[i]=val+eps;let plus=obj();w[i]=val-eps;let minus=obj();w[i]=val;
    let err=Math.abs((plus-minus)/(2*eps)-g[i]);max=Math.max(max,err);count++;if(err>1e-5)failed++
   }
   return {count,max,failed}
 }
 function fit(epochs=epochsN){
  const frames={},batch=16;let it=0;
  for(let e=1;e<=epochs;e++){
   for(let n=train.length-1;n>0;n--){let j=Math.floor(mix()*(n+1));[train[n],train[j]]=[train[j],train[n]]}
   for(let start=0;start<train.length;start+=batch){
    g.fill(0);
    for(let n=start;n<Math.min(train.length,start+batch);n++){forward(train[n]);backward(train[n])}
    it++;
    const lr=(att ? .007 : .009)*Math.min(1,it/20)*(.1+.9*(1+Math.cos(Math.PI*it/(epochs*Math.ceil(train.length/batch))))/2);
    const p=1-.9**it,q=1-.999**it;
    for(let j=0;j<w.length;j++){
     let d=g[j]/Math.min(batch,train.length-start);
     m[j]=.9*m[j]+.1*d;v[j]=.999*v[j]+.001*d*d;
     w[j]-=lr*(m[j]/p)/(Math.sqrt(v[j]/q)+1e-8)
    }
   }
   if(e===1||e%3===0)frames[e]=Array.from(w);
  }
  if(!w.every(Number.isFinite))throw Error('non-finite');
  return frames
 }

 function score(){let ok=0;for(let a of test){let v=forward(a);if(v.indexOf(Math.max(...v))===a[P])ok++}return {ok,n:test.length}}
 const start=j=>block[j]+A,get=j=>Array.from(w.slice(start(j),start(j)+2*D*J)),set=(j,t)=>w.set(t,start(j));
 function batch(x,b,rate){
   w.set(x);g.fill(0);for(const a of b){forward(a);backward(a)}
   let z=vec(w.length);for(let i=0;i<z.length;i++)z[i]=-rate*g[i]/b.length;return z
 }
 return {get,set,gradientCheck,fit,score,w,batch,train,head}
}
function parseSet(kind,text){
 const data=text.trim().split(/\r?\n/).filter(x=>x.trim()).map(line=>{
   let a=line.trim().split(/[\s,]+/);
   let label=kind==='wine'?Number(a.shift())-1:kind==='iris'?['Iris-setosa','Iris-versicolor','Iris-virginica'].indexOf(a.pop()):Number(a.pop())-1;
   return [...a.map(Number),label]
 });
 let [n,p]=({iris:[150,4],seeds:[210,7],wine:[178,13]})[kind];
 if(data.length!==n||data.some(x=>x.length!==p+1||!x.every(Number.isFinite)||![0,1,2].includes(x[p])))throw Error('UCI dataset mismatch '+kind);
 return data;
}
function rng(s){return ()=>{let t=s+=0x6D2B79F5;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function vec(n){return new Float64Array(n)}
function arr(n,f){return Array.from({length:n},(_,i)=>f(i))}
function dot(x,y){let s=0;for(let i=0;i<x.length;i++)s+=x[i]*y[i];return s}
function norm(x){return Math.sqrt(dot(x,x))}

function add(x,y,t=1){let z=vec(x.length);for(let i=0;i<z.length;i++)z[i]=x[i]+t*y[i];return z}
function scale(x,a){let z=vec(x.length);for(let i=0;i<z.length;i++)z[i]=x[i]*a;return z}
function perm(n,r){return shuffle(arr(n,i=>i),r)}
function rank(x){let y=arr(x.length,i=>0);x.forEach((v,i)=>y[v]=i);return y}
function order(score){return arr(score.length,i=>i).sort((a,b)=>score[b]-score[a]||a-b)}
function errs(p,q){let y=rank(q),e=0;for(let i=0;i<p.length;i++)for(let j=0;j<i;j++)if(y[p[j]]>y[p[i]])e++;return e}
function makeCase(data,key,K=12,lr=.003,L=4,bsize=4,warm=0){
 const kind=key%2?'Transformer':'ResMLP',act=key%4<2?'silu':'relu',task=['iris','wine','seeds','tae'][Math.floor(key/4)%4],seed=1600000+key*233;
 const n=fitNet(kind,seed,task,data[task],act,18,L);
 if(warm)n.fit(warm);
 const T=shuffle(n.train.slice(),rng(seed+39));
 if(T.length<K*bsize)throw Error('short data');
 const bs=arr(K,i=>T.slice(i*bsize,(i+1)*bsize)),x=n.w.slice();
 const step=(w,i)=>n.batch(w,bs[i],lr);
 function sim(p){let w=x;for(let i of p)w=add(w,step(w,i));return w}
 return {kind,act,task,seed,key,K,lr,L,bsize,warm,x,step,sim,net:n,bs}
}
function inverseGram(B,reg){
 const m=B.length,R=arr(m,()=>vec(m));let t=0;
 for(let i=0;i<m;i++)for(let j=0;j<=i;j++){let v=dot(B[i],B[j]);R[i][j]=v;R[j][i]=v;if(i===j)t+=v}
 t=Math.max(1e-32,t/m);
 let L=arr(m,()=>vec(m));
 for(let i=0;i<m;i++)for(let j=0;j<=i;j++){
   let x=R[i][j];for(let k=0;k<j;k++)x-=L[i][k]*L[j][k];
   L[i][j]=i===j?Math.sqrt(Math.max(x+t*reg,t*1e-13)):x/L[j][j]
 }
 return y=>{
   const z=vec(m);
   for(let i=0;i<m;i++){let x=y[i];for(let j=0;j<i;j++)x-=L[i][j]*z[j];z[i]=x/L[i][i]}
   for(let i=m-1;i>=0;i--){let x=z[i];for(let j=i+1;j<m;j++)x-=L[j][i]*z[j];z[i]=x/L[i][i]}
   return z
 }
}
function dictionary(c,y,point=.5){
 const {x,K,step,sim}=c;
 let w=add(x,add(y,x,-1),point),f=arr(K,i=>step(w,i)),B=[],pairs=[];
 for(let i=0;i<K;i++)for(let j=i+1;j<K;j++){
   let u=add(step(add(w,f[i]),j),f[j],-1),v=add(step(add(w,f[j]),i),f[i],-1);
   B.push(scale(add(u,v,-1),.5));pairs.push([i,j])
 }
 const init=arr(K,i=>i),a=sim(init),b=sim(init.slice().reverse()),z=scale(add(a,b),.5);
 function encode(p){let t=rank(p);return Float64Array.from(pairs,([i,j])=>t[i]<t[j]?1:-1)}
 function positions(u){let h=vec(K);pairs.forEach(([i,j],k)=>{h[i]+=u[k];h[j]-=u[k]});return h}
 function project(d){return Float64Array.from(B,v=>dot(v,d))}
 return {B,pairs,encode,positions,project,z,f}
}
function tryOne(c,p,point=.5){
 const {x,K,step,sim}=c,y=sim(p),a=dictionary(c,y,point),d=add(y,a.z,-1),r=a.project(d);
 const out=[];
 for(let reg of [1e-6,.0001,.01,.1]){
   let inv=inverseGram(a.B,reg),s=inv(r),g=order(a.positions(s)),h=order(a.positions(s.map(Math.sign)));
   let e=errs(g,p),u=[e,errs(h,p)];
   for(let i=0;i<5;i++){
     let w=sim(g),t=add(y,w,-1);if(norm(t)<1e-13)break;
     s=add(a.encode(g),inv(a.project(t)));let q=order(a.positions(s));if(!errs(q,g))break;g=q;
   }
   out.push([...u,errs(g,p)])
 }
 return [errs(order(a.positions(r)),p),out]
}
async function pilot(opts){
 const fs=require('node:fs'),path=require('node:path');
 const local=opts.find(o=>o.startsWith('--data=')),data={};
 for(const [k,url] of Object.entries({iris:'iris/iris.data',wine:'wine/wine.data',seeds:'00236/seeds_dataset.txt',tae:'tae/tae.data'})){
  let text;
  if(local)text=fs.readFileSync(path.join(local.slice(7),url.split('/').pop()),'utf8');
  else {const r=await fetch('https://archive.ics.uci.edu/ml/machine-learning-databases/'+url);if(!r.ok)throw Error('UCI');text=await r.text()}
  if(k!=='tae'){data[k]=parseSet(k,text);continue}
  const map=new Map();
  for(let l of text.trim().split(/\r?\n/)){
    const row=l.split(',').map(Number),label=row.pop()-1,q=row.join(',');
    if(!map.has(q))map.set(q,new Set());map.get(q).add(label)
  }
  data.tae=[...map].filter(([q,s])=>s.size===1).map(([q,s])=>q.split(',').map(Number).concat([...s]));
 }
 let out=[];
 for(let rate of [.0003,.003,.01])for(let k=4;k<16;k++){
   let c=makeCase(data,k,12,rate),p=perm(12,rng(889+k));
   out.push([k,rate,tryOne(c,p)])
 }
 return out
}
module.exports={run:pilot};
if(require.main===module)pilot(process.argv.slice(2)).then(o=>console.log(JSON.stringify(o))).catch(e=>{console.error(e);process.exitCode=1});
