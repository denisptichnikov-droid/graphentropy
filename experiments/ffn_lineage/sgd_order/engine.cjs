// Adapted from ../open_set/model.cjs at 059a097, see README for attribution.
'use strict';
function fitNet(kind,seed,suite,source,activation='relu',epochsN=18,L=8,initSeed=seed,splitSeed=seed){
 const C=suite==='digits'?10:2;
 const att=kind==='Transformer',D=att?6:8,J=att?8:12,N=att?2:1,K=3,S=.45;
 const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)),vec=n=>new Float64Array(n);
 function rand(s){return ()=>{let t=s+=0x6D2B79F5;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
 const r=rand(77113+initSeed),mix=rand(89323+seed),split=splitSeed===seed?mix:rand(89323+splitSeed);
 const P=source[0].length-1,train=[],test=[];
 for(let c=0;c<C;c++){
  const g=source.filter(a=>a[P]===c).map(a=>a.slice());
  for(let i=g.length-1;i>0;i--){let j=Math.floor(split()*(i+1));[g[i],g[j]]=[g[j],g[i]]}
  const k=Math.round(.8*g.length);train.push(...g.slice(0,k));test.push(...g.slice(k))
 }
 for(let i=0;i<P;i++){
  const mu=train.reduce((z,a)=>z+a[i],0)/train.length;
  const sd=Math.sqrt(train.reduce((z,a)=>z+(a[i]-mu)**2,0)/train.length)||1;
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
 const head=init(C*D,Math.sqrt(3/D)),w=Float64Array.from(params),g=vec(w.length),m=vec(w.length),v=vec(w.length);
 const size=N*D,cache=arr(L,()=>({x:vec(size),q:vec(N*3*K),p:vec(N*N),mix:vec(N*K),r:vec(size),u:vec(N*J),dh:vec(N*J),a:vec(N),b:vec(N)}));
 const state=vec(size),grad=vec(size),logit=vec(C),tmp=vec(size),du=vec(N*J),dm=vec(N*K),dq=vec(N*3*K),dp=vec(N);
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
     let k=(att?1:0)*D;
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
 function read(){linear(state,head,D,C,logit,1);return logit}
 const all=(1<<L)-1;
 function forward(a,mask=all,skipAtt=false){
  input(a);
  for(let j=0;j<L;j++)if(mask&(1<<j))step(j,skipAtt);
  return read();
 }
 const ygrad=vec(C);
 function backward(a){
   let m=Math.max(...logit),sum=0;for(let i=0;i<C;i++)sum+=ygrad[i]=Math.exp(logit[i]-m);
   for(let i=0;i<C;i++)ygrad[i]=ygrad[i]/sum-+(i===a[P]);
   back(state,head,D,C,ygrad,grad,1);
   for(let j=L-1;j>=0;j--){
     let c=cache[j],pos=block[j];
     back(c.u,pos+A+J*D,J,D,grad,du);
     for(let i=0;i<c.u.length;i++)du[i]*=c.dh[i];
     back(c.r,pos+A,D,J,du,tmp);resGrad(c.r,c.b);
     if(att)attback(c,pos)
   }
   for(let i=0;i<size;i++)g[i]+=grad[i];
   for(let f=0;f<P;f++)for(let i=0;i<D;i++)g[(N+f)*D+i]+=a[f]*grad[(att?1:0)*D+i];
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
 function score(){let ok=0;for(let a of test){let v=forward(a);if(v.indexOf(Math.max(...v))===a[P])ok++}return {ok,n:test.length}}
 function batch(x,b,rate){
   w.set(x);g.fill(0);for(const a of b){forward(a);backward(a)}
   let z=vec(w.length);for(let i=0;i<z.length;i++)z[i]=-rate*g[i]/b.length;return z
 }
 return {gradientCheck,score,w,batch,train,D,N,P}
}
function rng(s){return ()=>{let t=s+=0x6D2B79F5;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}return a}
function vec(n){return new Float64Array(n)}
function arr(n,f){return Array.from({length:n},(_,i)=>f(i))}
function id(d){return arr(d,i=>{let v=vec(d);v[i]=1;return v})}
function dot(x,y){let s=0;for(let i=0;i<x.length;i++)s+=x[i]*y[i];return s}
function norm(x){return Math.sqrt(dot(x,x))}

const sources={sonar:['undocumented/connectionist-bench/sonar/sonar.all-data',208,60],iono:['ionosphere/ionosphere.data',351,34],wdbc:['breast-cancer-wisconsin/wdbc.data',569,30],digits:['optdigits/optdigits.tra',600,64]};
function parseData(k,s){
 const [url,count,p]=sources[k];
 const a=s.trim().split(/\r?\n/).filter(x=>x.trim()).slice(0,count).map(x=>{
   let row=x.trim().split(','),y;
   if(k==='wdbc'){row.shift();y=['B','M'].indexOf(row.shift())}
   else if(k==='digits')y=+row.pop();
   else y=(k==='iono'?['b','g']:['R','M']).indexOf(row.pop());
   return [...row.map(Number),y]
 });
 if(a.length!==count||a.some(x=>x.length!==p+1||!x.every(Number.isFinite)||x[p]<0||x[p]>=(k==='digits'?10:2)))throw Error('dataset '+k);
 return a
}
function plus(x,y,s=1){let a=vec(x.length);for(let i=0;i<x.length;i++)a[i]=x[i]+s*y[i];return a}
function perm(n,r){return shuffle(arr(n,i=>i),r)}
function rank(p){let a=Array(p.length);p.forEach((v,i)=>a[v]=i);return a}
function errors(p,q){
 const r=rank(q);let cnt=0;
 for(let i=0;i<p.length;i++)for(let j=0;j<i;j++)if(r[p[j]]>r[p[i]])cnt++;
 return cnt
}
function sample(data,key,K=12,b=2,depth=4,lr=.003,mu=0){
 const suite=Object.keys(sources)[(key>>2)%4],kind=key%2?'Transformer':'ResMLP',act=key%4<2?'silu':'relu',seed=5110000+key*127;
 const model=fitNet(kind,seed,suite,data[suite],act,1,depth),{D,N,P}=model;
 const rows=shuffle(model.train.slice(),rng(seed+35));
 if(rows.length<(K+4)*b)throw Error('insufficient data');
 const groups=arr(K+4,i=>rows.slice(b*i,b*i+b)),x=model.w.slice();
 function run(state,i,mom=mu){
   const u=model.batch(state.w,groups[i],lr),v=mom?plus(u,state.v,mom):u;
   return {w:plus(state.w,v),v}
 }
 function initial(pre){
   let st={w:x,v:vec(x.length)};
   for(let id of pre)st=run(st,id,0);
   return {w:st.w,v:vec(x.length)}
 }
 const warm=perm(4,rng(seed+65)).map(i=>K+i),origin=initial(warm);
 const step=(s,i)=>run(s,i),simulate=(p,s=origin)=>p.reduce((t,i)=>step(t,i),s);
 return {K,b,lr,mu,depth,kind,act,suite,key,D,P,N,model,origin,initial,warm,inputs:groups.slice(0,K).map(g=>g.map(x=>x.slice(0,P))),step,simulate}
}
function sketch(P,d,seed){
 if(d===P)return id(d);
 let r=rng(seed);
 return arr(d,()=>Float64Array.from(arr(P,()=>(2*r()-1)*Math.sqrt(3/P))))
}
function observeCase(c,d,channels=1){
 const {D,N,P,key,inputs}=c,S=sketch(P,d,321099+19*key);
 const measure=w=>arr(channels,j=>{
   let r=vec(P);for(let f=0;f<P;f++)r[f]=w[(N+f)*D+j];
   return Float64Array.from(S,u=>dot(r,u))
 });
 return {measure,X:inputs.map(b=>b.map(x=>Float64Array.from(S,u=>dot(x,u)))),d}
}
function basis(X,d){
 const u=[];
 for(let a of X){
   if(u.length===d)break;
   let v=a.slice();
   for(let rep=0;rep<2;rep++)for(let t of u){let q=dot(t,v);for(let j=0;j<d;j++)v[j]-=q*t[j]}
   let z=norm(v);if(z<1e-10*Math.max(1,norm(a)))continue;
   for(let j=0;j<d;j++)v[j]/=z;u.push(v)
 }
 return u
}
function residualNorm(x,U){
 let v=x.slice();
 for(let t of U){let s=dot(v,t);for(let j=0;j<v.length;j++)v[j]-=s*t[j]}
 return norm(v)
}
function predictedMeasure(state,n,mu,obs){
 let s=mu?mu*(1-mu**n)/(1-mu):0;
 return obs.measure(s?plus(state.w,state.v,s):state.w)
}
function decode(c,obs,target,eps,maxDepth=3,origin=c.origin,compare=false){
 const {K,b,mu,step}=c,{d,X}=obs;
 let R=arr(K,i=>i),s=origin,order=[],cost=0,minGap=Infinity,maxTrue=0,stages=[],viable0=0,raw=[];
 while(R.length){
   const k=Math.max(1,R.length-Math.ceil(d/b)+1);
   if(k>maxDepth)return {status:'rank',cost,order};
   let best=Infinity,second=Infinity,save=null,passed=0;
   let localBest=Infinity,localRaw=null;
   const memo=new Map();
   function walk(t,q,left){
     if(q.length<k){
       for(let id of left){cost++;walk(step(t,id),q.concat(id),left.filter(x=>x!==id))}
       return
     }
     let code=left.join(','),U=memo.get(code);
     if(!U){U=basis(left.flatMap(i=>X[i]),d);memo.set(code,U)}
     let y=predictedMeasure(t,left.length,mu,obs),r=y.map((w,j)=>plus(w,target[j],-1));
     let z=Math.sqrt(r.reduce((a,x)=>a+residualNorm(x,U)**2,0));
     if(!Number.isFinite(z))throw Error('invalid residual');
     if(compare){let v=r.reduce((a,x)=>a+dot(x,x),0);if(v<localBest){localBest=v;localRaw=q}}
     if(z<=eps)passed++;
     if(z<best){second=best;best=z;save={q,t,left}}else if(z<second)second=z
   }
   walk(s,[],R);
   if(!order.length)viable0=passed;
   if(passed!==1)return {status:passed?'ambiguous':'reject',order,cost,viable0,passed,at:R.length};
   if(compare)raw.push(localRaw.join()===save.q.join());
   maxTrue=Math.max(maxTrue,best);minGap=Math.min(minGap,second);
   stages.push(k);s=save.t;order.push(...save.q);R=save.left
 }
 const error=Math.sqrt(obs.measure(s.w).reduce((a,v,i)=>a+distVec(v,target[i]),0));
 if(error>eps)throw Error('replay failed');
 return {status:'unique',order,cost,viable0,minGap,maxTrue,error,stages,rawAll:compare?raw.every(Boolean):null,rawFirst:compare?raw[0]:null}
}
function distVec(x,y){let s=0;for(let i=0;i<x.length;i++)s+=(x[i]-y[i])**2;return s}


function makeTask(data,key,K,mu=0){
 const lr=(Math.floor(key/16)%2)?.01:.003;
 const c=sample(data,key,K,2,4,lr,mu);
 const p=perm(K,rng(274540021+key*8371)),end=c.simulate(p);
 return {c,p,end}
}
function singleTest(data,key,K,d,mu=0,controls=false){
 const {c,p,end}=makeTask(data,key,K,mu),obs=observeCase(c,d);
 const {kind,act,suite,lr,D,P}=c;
 const y=obs.measure(end.w),eps=1e-9;
 const a=decode(c,obs,y,eps,3,c.origin,true);
 function judge(v){
   v.ok=v.status==='unique'&&!errors(v.order,p);
   if(v.status==='unique')v.fullReplay=norm(plus(c.simulate(v.order).w,end.w,-1));
   return v
 }
 let all=basis(obs.X.flat(),d),r0=obs.measure(c.origin.w);
 const out={key,kind,act,suite,K,d,mu,lr,D,P,nWeights:c.origin.w.length,p,rank:all.length,
   basicResidual:residualNorm(plus(y[0],r0[0],-1),all),test:judge(a)};
 if(controls){
   const single=y.map(z=>z.map(Math.fround)),tol=eps+1e-7*norm(single[0]);
   out.rounded=judge(decode(c,obs,single,tol));
   out.tol=tol;
   const q=c.warm.slice();[q[2],q[3]]=[q[3],q[2]];
   const alt=c.initial(q);
   out.other=decode(c,obs,y,eps,3,alt);
   out.otherDistance=norm(plus(alt.w,c.origin.w,-1));
   out.otherBasicResidual=residualNorm(plus(y[0],obs.measure(alt.w)[0],-1),all);
 }
 return out
}
function runKey(data,key){
 if(key>=160&&key<320)return [singleTest(data,key,12,22,0,true)];
 if(key>=320&&key<384)return [singleTest(data,key,12,22,.8)];
 if(key>=384&&key<448&&[0,3].includes((key>>2)%4))return [singleTest(data,key,24,47)];
 if(key>=448&&key<480)return [15,14,12].map(d=>singleTest(data,key,8,d));
 throw Error('key outside registered design')
}

function exhaustive(data,key){
 const {c,p,end}=makeTask(data,key,5),a=observeCase(c,8),s=observeCase(c,1);
 const y=a.measure(end.w),target=s.measure(end.w)[0][0],eps=1e-9;
 const found=decode(c,a,y,eps),list=[],scalar=[];
 let best=Infinity,alt=Infinity,count=0;
 function travel(st,order,remaining){
   if(!remaining.length){
     let z=norm(plus(a.measure(st.w)[0],y[0],-1)),u=s.measure(st.w)[0][0];
     if(z<=eps)list.push(order);
     if(errors(p,order)){best=Math.min(best,z);alt=Math.min(alt,Math.abs(u-target))}
     scalar.push(u);return
   }
   for(let id of remaining){count++;travel(c.step(st,id),order.concat(id),remaining.filter(k=>k!==id))}
 }
 travel(c.origin,[],arr(5,i=>i));scalar.sort((a,b)=>a-b);
 const gap=Math.min(...scalar.slice(1).map((v,i)=>v-scalar[i]));
 return {key,p,found,list,count,best,alt,gap,scalarCount:new Set(scalar).size,scalarF32:new Set(scalar.map(Math.fround)).size,
    agrees:found.status==='unique'&&list.length===1&&!errors(found.order,list[0])&&!errors(p,found.order)}
}
function negativeTests(){
 const v=vec(4);
 let X=id(4).map(u=>[u]),labels=[1,2,3,4],origin={w:v,v};
 function step(state,i){
   let u=X[i][0];
   return {w:plus(state.w,u,.1*(labels[i]-dot(u,state.w))),v}
 }
 let c={K:4,b:1,mu:0,origin,step};
 function check(){
   let a=[0,1,2,3].reduce(step,origin),b=[1,0,2,3].reduce(step,origin);
   const v=decode(c,{d:4,X,measure:w=>[w]},[a.w],1e-9);
   if(v.status!=='ambiguous'||distVec(a.w,b.w)!==0)throw Error('commuting steps');
   return v
 }
 const commute=check();X[1]=X[0];labels[1]=labels[0];const duplicate=check();
 return {commute,duplicate}
}
function checkAll(data){
 let checks=arr(16,i=>sample(data,800+i).model.gradientCheck());
 if(checks.some(r=>r.failed))throw Error('finite differences');
 return {checks,negative:negativeTests(),exhaustive:arr(32,i=>exhaustive(data,512+i))}
}


const asCount=(a,f)=>a.filter(f).length;
function countRows(a,name='test'){
 const z=a.map(x=>x[name]),ok=z.filter(v=>v.ok);
 return {n:a.length,ok:ok.length,wrong:asCount(z,v=>v.status==='unique'&&!v.ok),
   rejected:asCount(z,v=>v.status==='reject'),ambiguous:asCount(z,v=>v.status==='ambiguous'),
   closest:asCount(z,v=>v.rawAll),firstClosest:asCount(z,v=>v.rawFirst),
   cost:[Math.min(...z.map(v=>v.cost)),Math.max(...z.map(v=>v.cost))],
   minGap:Math.min(...ok.map(v=>v.minGap)),maxResidual:Math.max(...ok.map(v=>v.maxTrue)),
   maxReplay:Math.max(...ok.map(v=>v.fullReplay)),fullRank:asCount(a,v=>v.rank===v.d)}
}
function audit(a,v){
 const primary=a.filter(x=>x.key<320),momentum=a.filter(x=>x.mu),large=a.filter(x=>x.K===24),transition=a.filter(x=>x.K===8);
 if(primary.length!==160||momentum.length!==64||large.length!==32||transition.length!==96||new Set(a.map(x=>x.key+'/'+x.d)).size!==352)throw Error('coverage');
 for(const x of a){
   if(new Set(x.p).size!==x.K||Math.min(...x.p)!==0||Math.max(...x.p)!==x.K-1)throw Error('permutation');
   for(const v of [x.test,x.rounded].filter(Boolean)){
     const ok=v.status==='unique'&&JSON.stringify(v.order)===JSON.stringify(x.p);
     if(ok!==v.ok||ok&&v.fullReplay!==0)throw Error('verification')
   }
 }
 const cells=arr(16,i=>{let b=primary.filter(x=>x.key%16===i);if(b.length!==10)throw Error('cell');return {suite:b[0].suite,kind:b[0].kind,act:b[0].act,correct:asCount(b,x=>x.test.ok),round:asCount(b,x=>x.rounded.ok)}});
 const all=countRows(primary),others={reject:asCount(primary,x=>x.other.status==='reject'),
   false:asCount(primary,x=>x.other.status==='unique'),ambiguous:asCount(primary,x=>x.other.status==='ambiguous'),
   spanPass:asCount(primary,x=>x.otherBasicResidual<=1e-9),minDistance:Math.min(...primary.map(x=>x.otherDistance))};
 const exhaustive={n:v.exhaustive.length,agree:asCount(v.exhaustive,x=>x.agrees),minGap:Math.min(...v.exhaustive.map(x=>x.gap)),
   allDistinct:asCount(v.exhaustive,x=>x.scalarCount===120),allDistinctF32:asCount(v.exhaustive,x=>x.scalarF32===120)};
 const pass=all.ok>=152&&all.wrong===0&&cells.every(c=>c.correct>=9)&&all.ok-all.closest>=80&&all.cost[1]<=199&&exhaustive.n===32&&exhaustive.agree===32&&others.false===0;
 return {pass,all,cells,rounded:countRows(primary,'rounded'),others,momentum:countRows(momentum),large:countRows(large),
  transition:[15,14,12].map(d=>({d,...countRows(transition.filter(x=>x.d===d))})),exhaustive}
}

module.exports={sources,parseData,arr,vec,perm,plus,norm,dot,basis,residualNorm,rng,sample,makeTask,observeCase,decode,errors,runKey,audit,checkAll};
