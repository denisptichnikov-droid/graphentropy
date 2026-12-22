// Graphentropy: FFN geometry, ancestry and signed matching, 22 December 2026.
// Node >=18, no npm. Run from this directory. No model or data uploads.
// --verify (default) verifies recorded results, offline.
// --check runs finite difference checks. --replay repeats 8 first families and the sign challenge.
// --main reruns all 120 primary and rounded families for graph, profile, swap, assign, local.
// --siblings reruns 24 identical-start controls + post-training sign stress.
// Original results predate reconstruction. --main and --replay recompute all primary controls.
// Designs differ in numerical details, notably independent basis choice in the unaligned control.
// --data=DIR to use local copies of iris.data, wine.data and seeds_dataset.txt.
// UCI Iris: R.A. Fisher, doi:10.24432/C56C76. Wine: Aeberhard and Forina, doi:10.24432/C5PC7J.
// Seeds: Charytanowicz et al., doi:10.24432/C5H30K. CC BY 4.0. Stratified split, train z-score.
// All model operations on locally generated models. No access to external models.
'use strict';
function fitNet(kind,seed,suite,source,activation='relu',epochsN=18,L=8,initSeed=seed){
 const att=kind==='Transformer',D=att?6:8,J=att?8:12,N=att?3:1,K=3,S=.45;
 const arr=(n,f)=>Array.from({length:n},(_,i)=>f(i)),vec=n=>new Float64Array(n);
 function rand(s){return ()=>{let t=s+=0x6D2B79F5;t=Math.imul(t^(t>>>15),t|1);t^=t+Math.imul(t^(t>>>7),t|61);return ((t^(t>>>14))>>>0)/4294967296}}
 const r=rand(77113+initSeed),mix=rand(89323+seed);
 const P=source[0].length-1,train=[],test=[];
 for(let c=0;c<3;c++){
  const g=source.filter(a=>a[P]===c).map(a=>a.slice());
  for(let i=g.length-1;i>0;i--){let j=Math.floor(mix()*(i+1));[g[i],g[j]]=[g[j],g[i]]}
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
 return {get,set,gradientCheck,fit,score}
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
function createTrial(data,kind,g,activation='relu',epochs=18,late=false){
 const r=rng(371+g*97),sets=['iris','wine','seeds'],idx=[0,1,2,3,4,5,6,7];
 let donors=sets.map((s,i)=>fitNet(kind,300000+g*10+i,s,data[s],activation,epochs));
 function finish(net){net.fit();return {score:net.score(),ff:idx.map(net.get)}}
 let starts=donors.map(d=>idx.map(d.get)),parents=donors.map(finish);
 let children=sets.map((s,c)=>{
    let net=fitNet(kind,300000+g*10+4+c,s,data[s],activation,epochs);
    let list=[...idx.map(j=>8*((c+1)%3)+j),...idx.map(j=>8*((c+2)%3)+j)];
    let labels=shuffle([...shuffle(list.slice(0,8),r).slice(0,3),...shuffle(list.slice(8),r).slice(0,3),-1,-1],r);
    labels.forEach((v,j)=>{if(v>=0){let a=v>>3,b=v%8;net.set(j,late?parents[a].ff[b]:starts[a][b])}});
    let out=finish(net);return {...out,labels,list}
 });
 return {g,kind,activation,epochs,late,parents,children}
}


// 24 identical-start parents. Split and example order vary. 16 are revealed to the classifier.
// id >=16 means withheld. id=-1 means the original initialization before parent training.
function makeSibling(data,kind,g){
 const sets=['iris','wine','seeds'],parent=sets[g%3],child=sets[(g+1+Math.floor(g/3)%2)%3],root=4100000+g*60;
 const act=g>=516?'silu':'relu',idx=[0,1,2,3,4,5,6,7],stats=[],trng=rng(root+50000);
 let initial;
 function train(i,students,origin){
   let task=students?child:parent;
   let model=fitNet(kind,root+i,task,data[task],act,18,8,students?root+i:root);
   if(i===0)initial=idx.map(model.get);
   if(students)idx.forEach(j=>model.set(j,origin[j]));
   model.fit();stats.push(model.score());
   return idx.map(model.get)
 }
 let donors=Array.from({length:24},(_,i)=>train(i,false));
 let labels=shuffle([...shuffle(Array.from({length:16},(_,i)=>i),trng).slice(0,8),...idx.map(i=>16+i),-1,-1,-1,-1],trng);
 let targets=labels.map((z,i)=>train(i+24,true,z<0?initial:donors[z]));
 return {kind,g,act,parent,child,stats,labels,models:[...donors.slice(0,16),...targets]}
}


function vec(n){return new Float64Array(n)}
function arr(n,f){return Array.from({length:n},(_,i)=>f(i))}
function id(d){return arr(d,i=>{let v=vec(d);v[i]=1;return v})}
function dot(x,y){let s=0;for(let i=0;i<x.length;i++)s+=x[i]*y[i];return s}
function norm(x){return Math.sqrt(dot(x,x))}
function unit(x){let z=norm(x);return x.map(t=>t/(z+1e-14))}
function mv(A,x){return Float64Array.from(A,r=>dot(r,x))}
function tr(A){return arr(A[0].length,i=>Float64Array.from(A,r=>r[i]))}
function mm(A,B){let C=tr(B);return A.map(row=>mv(C,row))}
function merge(A,B,b=1){return A.map((r,i)=>r.map((v,j)=>v+b*B[i][j]))}
function fnorm(A){return Math.sqrt(A.reduce((s,r)=>s+dot(r,r),0))}
function dist(x,y){let v=0;for(let i=0;i<x.length;i++)v+=(x[i]-y[i])**2;return v}
function orth(d,r){
 const v=[];for(let i=0;i<d;i++){
    let a=Float64Array.from(arr(d,()=>2*r()-1));
    for(let b of v){let m=dot(a,b);for(let j=0;j<d;j++)a[j]-=m*b[j]}
    let l=norm(a);v.push(a.map(t=>t/l));
 }return v
}
function solve(M,b){
 const n=b.length,A=M.map(x=>x.slice()),v=Array.from(b);
 for(let i=0;i<n;i++){
   let k=i;for(let j=i+1;j<n;j++)if(Math.abs(A[j][i])>Math.abs(A[k][i]))k=j;
   if(Math.abs(A[k][i])<1e-22)throw Error('singular');
   [A[k],A[i]]=[A[i],A[k]];[v[k],v[i]]=[v[i],v[k]];
   for(let j=i+1;j<n;j++){
     let f=A[j][i]/A[i][i];for(let z=i+1;z<n;z++)A[j][z]-=f*A[i][z];
     v[j]-=f*v[i];
   }
 }
 for(let i=n-1;i>=0;i--){
   for(let j=i+1;j<n;j++)v[i]-=v[j]*A[i][j];
   v[i]/=A[i][i]
 }
 return Float64Array.from(v)
}
function eig(A){
 let n=A.length,M=A.map(r=>r.slice()),V=id(n);
 for(let rep=0;rep<60;rep++){
  let max=0;
  for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){
   let b=M[i][j];max=Math.max(max,Math.abs(b));if(Math.abs(b)<1e-15)continue;
   let t=.5*Math.atan2(2*b,M[i][i]-M[j][j]),c=Math.cos(t),s=Math.sin(t);
   for(let R of [M,V])for(let k=0;k<n;k++){
     let x=R[i][k],y=R[j][k];R[i][k]=c*x+s*y;R[j][k]=-s*x+c*y
   }
   for(let k=0;k<n;k++){let x=M[k][i],y=M[k][j];M[k][i]=c*x+s*y;M[k][j]=-s*x+c*y}
  }
  if(max<1e-13)break;
 }
 let ord=arr(n,i=>i).sort((a,b)=>M[b][b]-M[a][a]);return {v:ord.map(i=>V[i]),d:ord.map(i=>M[i][i])}
}
function instrument(ff,d,act,Q,rounded){
 let J=ff.length/d/2,qt=tr(Q),u=vec(J),v=vec(d),calls=0;
 function probe(x){
    ++calls;
    const a=mv(qt,x),h=1/Math.sqrt(1e-5+dot(a,a)/d);
    for(let i=0;i<J;i++){
      let z=0;for(let k=0;k<d;k++)z+=ff[i*d+k]*a[k];z*=h;
      u[i]=act==='relu'?Math.max(z,0):z/(1+Math.exp(-z));
    }
    for(let j=0;j<d;j++){
      let z=0;for(let k=0;k<J;k++)z+=ff[d*J+j*J+k]*u[k];v[j]=.45*z
    }
    let y=mv(Q,v);return rounded?y.map(Math.fround):y
 }
 return {probe,count:()=>calls}
}
function matrixOdd(o,d){
 return tr(id(d).map(x=>{
   let a=o.probe(x),b=o.probe(x.map(z=>-z));return a.map((v,i)=>(v-b[i])*Math.sqrt(1e-5+1/d)/.45)
 }))
}
function orient(atoms,M){
 let n=atoms.length,C=arr(n,i=>Float64Array.from(atoms,([a,b])=>dot(atoms[i][0],a)*dot(atoms[i][1],b)));
 let coef=solve(C,atoms.map(([u,v])=>dot(v,mv(M,u))));
 let units=atoms.map(([u,v],i)=>[coef[i]>0?u:u.map(x=>-x),v,Math.abs(coef[i])]);
 let rec=mm(tr(units.map(([u,v,l])=>v.map(t=>t*l))),units.map(([u])=>u));
 return {units,err:fnorm(merge(M,rec,-1))/fnorm(M)}
}
function reluTom(o,d,n,r,round){
 let M=matrixOdd(o,d);
 function evaluate(x){
   let y=o.probe(x),z=Math.sqrt(1e-5+dot(x,x)/d)/.45;
   return y.map(v=>v*z)
 }
 for(let trial=0;trial<(round?20:6);trial++){
   let [a,b]=orth(d,r),m=round?128:128<<trial;
   function circle(j){let p=Math.PI*j/m,c=Math.cos(p),s=Math.sin(p);return a.map((v,k)=>v*c+b[k]*s)}
   let F=arr(2*m+1,i=>evaluate(circle(i*.5))),crosses=[],w=1/(2*Math.cos(Math.PI/(2*m)));
   for(let j=0;j<m;j++){
     let err=0;for(let k=0;k<d;k++)err+=Math.abs(F[2*j+1][k]-w*(F[2*j][k]+F[2*j+2][k]));
     if(err>(round?1e-6:1e-11))crosses.push(j)
   }
   if(crosses.length!==n)continue;
   let J=arr(n+1,i=>{
     let lo=i?crosses[i-1]+1:0,hi=i<n?crosses[i]:m,x=circle((lo+hi)*.5),eps=round?(trial%2===0?5e-4:1.5e-4):2e-6,f=evaluate(x);
     return tr(arr(d,j=>{let y=x.slice();y[j]+=eps;return evaluate(y).map((v,k)=>(v-f[k])/eps)}))
   });
   let atoms=arr(n,i=>{
      let diff=merge(J[i+1],J[i],-1),v=unit(mv(diff,circle(crosses[i]+.5+m/2))),u=unit(mv(tr(diff),v));
      return [u,v]
   });
   let rec=orient(atoms,M);if(rec.err<(round ? .002:1e-6))return rec
 }
 throw Error('relu fit')
}


function cheb(count=16,degree=6,maximum=1.18){
 let nodes=arr(count,i=>((1+Math.cos(Math.PI*(i+.5)/count))*.5*.98+.02)*maximum**2);
 let U=[],coef=[];
 for(let j=0;j<=degree;j++){
  let a=Float64Array.from(nodes,x=>x*Math.cos(j*Math.acos(2*x/(maximum**2)-1)));
  let c=(j===0?0:(j%2?1:-1)*j*j*2/(maximum**2));
  for(let k=0;k<j;k++){
    let w=dot(a,U[k]);c-=w*coef[k];for(let i=0;i<count;i++)a[i]-=w*U[k][i]
  }
  let f=norm(a);U.push(a.map(t=>t/f));coef.push(c/f);
 }
 let w=arr(count,i=>-24/.45*U.reduce((q,u,j)=>q+u[i]*coef[j],0));
 return {nodes,w}
}
function pencil(A,B,t,out){
 let c=Math.cos(t),s=Math.sin(t);
 for(let i=0;i<A.length;i++)for(let j=0;j<A.length;j++)out[i][j]=c*A[i][j]+s*B[i][j];return out
}
function signDet(M){
 let s=1,n=M.length;
 for(let i=0;i<n;i++){
   let k=i;for(let j=i+1;j<n;j++)if(Math.abs(M[j][i])>Math.abs(M[k][i]))k=j;
   if(k!==i){[M[k],M[i]]=[M[i],M[k]];s=-s}
   if(!M[i][i])return 0;
   if(M[i][i]<0)s=-s;
   for(let j=i+1;j<n;j++){
     let f=M[j][i]/M[i][i];for(let z=i+1;z<n;z++)M[j][z]-=f*M[i][z];
   }
 }
 return s
}
function siluTom(o,d,n,r,round){
 let M=matrixOdd(o,d),eps=1e-5;
 let nodes=[.42,.325,.251,.19,.141,.096,.061].map(x=>x*x);
 let w=nodes.map((z,i)=>{
   let p=1,h=0;nodes.forEach((v,j)=>{if(j!==i){p*=v/(v-z);h+=1/v}});return 24*p*h/(.45*z)
 });
 if(round)({nodes,w}=cheb());
 function fourth(x){
   let len=norm(x),f=vec(d);
   for(let i=0;i<nodes.length;i++){
     let t=Math.sqrt(eps*nodes[i]/(1-nodes[i]/d))/len;
     let y=o.probe(x.map(v=>v*t)),u=o.probe(x.map(v=>-v*t));
     for(let l=0;l<d;l++)f[l]+=w[i]*(y[l]+u[l])
   }
   return f.map(v=>v*len**4)
 }
 let randomUnit=()=>unit(Float64Array.from(arr(d,()=>r()*2-1)));
 for(let attempt=0;attempt<(round?3:5);attempt++){
   let p=round?2*d+3:n,X=id(d).concat(arr(p-d,randomUnit)),full=arr(d,()=>arr(p,()=>vec(p))),Z=X.map(fourth);
   for(let i=0;i<p;i++){
     for(let k=0;k<d;k++)full[k][i][i]=Z[i][k];
     for(let j=0;j<i;j++){
       let plus=fourth(X[i].map((v,k)=>v+X[j][k])),minus=fourth(X[i].map((v,k)=>v-X[j][k]));
       for(let k=0;k<d;k++)full[k][i][j]=full[k][j][i]=(plus[k]+minus[k]-2*(Z[i][k]+Z[j][k]))/12;
     }
   }
   let U=id(n),Y=full;
   if(round){
     let gram=arr(p,()=>vec(p));
     for(let G of full)for(let i=0;i<p;i++)for(let j=0;j<p;j++)gram[i][j]+=dot(G[i],G[j]);
     U=eig(gram).v.slice(0,n);Y=full.map(A=>mm(mm(U,A),tr(U)));
   }
   function contract(x){
     let A=arr(n,()=>vec(n));
     for(let k=0;k<d;k++)for(let i=0;i<n;i++)for(let j=0;j<n;j++)A[i][j]+=Y[k][i][j]*x[k];
     return A
   }
   let Mtmp=id(n);
   for(let turn=0;turn<(round?3:4);turn++){
     let A=contract(randomUnit()),B=contract(randomUnit()),grid=128<<turn,sig=t=>signDet(pencil(A,B,t,Mtmp));
     let start=sig(0),idx=[];
     for(let j=1;j<=grid;j++){
       let next=sig(j*Math.PI/grid);
       if(next!==start)idx.push(j);start=next
     }
     if(idx.length!==n)continue;
     try{
       let atoms=idx.map(j=>{
          let lo=(j-1)*Math.PI/grid,hi=j*Math.PI/grid,left=sig(lo);
          for(let t=0;t<(round?27:38);t++){
            let mid=(lo+hi)/2;if(sig(mid)===left)lo=mid;else hi=mid;
          }
          let V=pencil(A,B,(lo+hi)/2+1e-10,Mtmp),z=unit(solve(V,arr(n,()=>r()-.5)));
          z=unit(solve(V,z));
          let b=unit(Float64Array.from(Y,y=>dot(z,mv(y,z))));
          let coords=mv(tr(U),mv(contract(b),z)),total=0;
          for(let i=0;i<d;i++)total+=coords[i];
          coords=coords.map(v=>v/total);
          let best=Infinity,chosen=null,tmp=vec(d);
          for(let mask=0;mask<1<<(d-1);mask++){
            for(let i=0;i<d;i++)tmp[i]=Math.sqrt(Math.max(0,coords[i]))*((mask>>i)&1?-1:1);
            let e=0;for(let i=d;i<p;i++)e+=(dot(X[i],tmp)**2-coords[i])**2;
            if(e<best){best=e;chosen=tmp.slice()}
          }
          return [unit(chosen),b]
       });
       if(round){
         let V=atoms.map(([u])=>Float64Array.from(X,x=>dot(x,u)**2));
         let H=arr(n,i=>Float64Array.from(V,z=>dot(V[i],z)**2));
         let coeff=tr(full.map(T=>solve(H,V.map(v=>dot(v,mv(T,v))))));
         for(let i=0;i<n;i++)atoms[i][1]=unit(coeff[i]);
       }
       let rec=orient(atoms,M);
       if(rec.err<(round ? .035 : 1e-4))return rec
     }catch(e){if(e.message!=='singular')throw e}
   }
 }
 throw Error('silu fit')
}
function rawGraph(ff,d){
 let n=ff.length/d/2,units=[];
 for(let i=0;i<n;i++){
   let x=Float64Array.from(ff.slice(i*d,(i+1)*d)),y=Float64Array.from(arr(d,j=>ff[n*d+n*j+i]));
   units.push([unit(x),unit(y),norm(x)*norm(y)])
 }
 return makeGraph(units)
}
function makeGraph(units){
 let n=units.length,D=n*n,M=vec(4*D),lens=vec(n),profile=[];
 for(let i=0;i<n;i++){
   let [u,v,l]=units[i];lens[i]=l;
   for(let j=0;j<n;j++){
     let [x,y]=units[j],k=4*(i*n+j);M[k]=dot(u,x);M[k+1]=dot(v,y);M[k+2]=dot(u,y);M[k+3]=dot(v,x)
   }
   let p=[dot(u,v),l];for(let b=0;b<4;b++)p.push(...arr(n,j=>M[4*(i*n+j)+b]).sort((a,b)=>a-b));profile.push(p)
 }
 return {M,lens,profile,n}
}
function hung(C,n){
 const u=vec(n+1),v=vec(n+1),P=new Int32Array(n+1),Q=P.slice();
 for(let i=1;i<=n;i++){
  P[0]=i;let j=0,used=new Uint8Array(n+1),M=vec(n+1).fill(Infinity);
  do{
   used[j]=1;let r=P[j]-1,z=Infinity,next=0;
   for(let k=1;k<=n;k++)if(!used[k]){
      let h=C[r*n+k-1]-u[r+1]-v[k];
      if(h<M[k]){M[k]=h;Q[k]=j}
      if(M[k]<z){z=M[k];next=k}
   }
   if(!next)throw Error('assignment not finite');
   for(let k=0;k<=n;k++)if(used[k]){u[P[k]]+=z;v[k]-=z}else M[k]-=z;
   j=next
  }while(P[j]);
  do{let k=Q[j];P[j]=P[k];j=k}while(j);
 }
 let perm=new Int32Array(n);for(let i=1;i<=n;i++)perm[P[i]-1]=i-1;return perm
}


function matchGraph(a,b,trial=6){
 let n=a.n,A=a.M,B=b.M,tot=n*n,H=vec(tot),V=vec(tot),C=vec(tot),Z=vec(tot),L=vec(tot*tot);
 for(let i=0;i<n;i++)for(let j=0;j<n;j++){
   let z=i*n+j;H[z]=dist(a.profile[i],b.profile[j]);V[z]=(a.lens[i]-b.lens[j])**2+(A[4*(i*n+i)+2]-B[4*(j*n+j)+2])**2;
   let off=z*tot;
   for(let k=0;k<n;k++)for(let l=0;l<n;l++){
     let p=4*(i*n+k),q=4*(j*n+l);
     L[off+k*n+l]=(A[p]-B[q])**2+(A[p+1]-B[q+1])**2+(A[p+2]-B[q+2])**2+(A[p+3]-B[q+3])**2;
   }
 }
 function total(x){let v=0;for(let i=0;i<n;i++){
   let z=i*n+x[i];v+=2*V[z];for(let j=0;j<i;j++)v+=L[z*tot+j*n+x[j]]
 }return v}
 function improve(x){
   for(let iter=0;iter<24;iter++){
     let gain=1e-10,u=-1,v=-1;
     for(let i=0;i<n;i++)for(let j=0;j<i;j++){
       let a=i*n+x[i],b=j*n+x[j],aa=i*n+x[j],bb=j*n+x[i],g=2*(V[a]+V[b]-V[aa]-V[bb])+L[a*tot+b]-L[aa*tot+bb];
       for(let k=0;k<n;k++)if(k!==i&&k!==j){
         let z=k*n+x[k];g+=L[a*tot+z]+L[b*tot+z]-L[aa*tot+z]-L[bb*tot+z];
       }
       if(g>gain){gain=g;u=i;v=j}
     }
     if(u<0)break;
     let t=x[u];x[u]=x[v];x[v]=t;
   }
   return total(x)
 }
 let x=hung(H,n),profile=0;for(let i=0;i<n;i++)profile+=H[i*n+x[i]];
 let plain=total(x),greedy=improve(x),best=greedy;
 for(let z=0;z<tot;z++){
   let offset=z*tot,sum=0;
   for(let i=0;i<n;i++)if(i!==Math.floor(z/n)){
    let m=1e9;for(let j=0;j<n;j++)if(j!==z%n)m=Math.min(m,L[offset+i*n+j]+.35*V[i*n+j]);
    sum+=m;
   }
   for(let j=0;j<n;j++)if(j!==z%n){
    let m=1e9;for(let i=0;i<n;i++)if(i!==Math.floor(z/n))m=Math.min(m,L[offset+i*n+j]+.35*V[i*n+j]);
    sum+=m;
   }
   C[z]=sum*.5+V[z]+.15*H[z];
 }
 let x1=hung(C,n),star=0;for(let i=0;i<n;i++)star+=C[i*n+x1[i]];
 best=Math.min(best,improve(x1));
 let anchors=arr(tot,i=>i).sort((i,j)=>C[i]-C[j]);
 for(let q=0;q<trial;q++){
   let f=anchors[q];
   for(let z=0;z<tot;z++)Z[z]=.14*C[z]+L[f*tot+z]+.25*V[z];
   best=Math.min(best,improve(hung(Z,n)));
 }
 return [profile/n,plain/n/2/(n-1),greedy/n/2/(n-1),star/n/4/(n-1),best/n/2/(n-1)]
}
function reader(kind,act,g,round,privileged=false){
 let d=kind==='Transformer'?6:8,J=d===6?8:12,rr=rng(180148+g*33),meta=[];
 function gather(ff){
   if(privileged)return rawGraph(ff,d);
   let Q=orth(d,rr),r=rng(908523+g*47+meta.length),o=instrument(ff,d,act,Q,round);
   try{
     let p=(act==='relu'?reluTom:siluTom)(o,d,J,r,round);
     meta.push([o.count(),p.err]);return makeGraph(p.units)
   }catch(e){if(!/fit|singular/.test(e.message))throw e;meta.push([o.count(),null]);return null}
 }
 return {meta,gather}
}
function repeat(t,round){
 let {gather,meta}=reader(t.kind,t.activation,t.g,round);
 let parents=t.parents.flatMap(x=>x.ff.map(gather)),records=[];
 t.children.forEach((v,c)=>v.ff.forEach((ff,j)=>{
   let a=gather(ff),label=v.list.indexOf(v.labels[j]);
   let scores=v.list.map(k=>a&&parents[k]?matchGraph(a,parents[k]):[99,99,99,99,99]);
   let best=arr(5,h=>{let u=scores.map(v=>v[h]),m=Math.min(...u);return m>=90?-1:u.indexOf(m)});
   records.push({c,j,label,best,graph:scores.map(x=>x[4])})
 }));
 return {kind:t.kind,g:t.g,act:t.activation,late:t.late,quality:[...t.parents,...t.children].map(x=>x.score),meta,records}
}
function compare(rep,old){
 let delta=0,different=0,threshold=0,other=0,labels=0;
 rep.records.forEach((r,j)=>{
   let o=old.records[j];different+=+(r.best[4]!==o.best[4]);labels+=+(r.label!==o.label);
   other+=r.best.slice(0,4).filter((v,i)=>v!==o.best[i]).length;
   threshold+=+((Math.min(...r.graph)<=.125)!==(Math.min(...o.graph)<=.125));
   for(let k=0;k<16;k++)delta=Math.max(delta,Math.abs(r.graph[k]-o.graph[k]));
 });
 return {delta,different,threshold,other,labels,quality:JSON.stringify(rep.quality)===JSON.stringify(old.quality),failed:rep.meta.filter(x=>x[1]===null).length}
}


function edge(G,i,j){
 let p=4*(i*G.n+j);return G.M.subarray(p,p+4)
}
function profiles(G){
 return arr(G.n,i=>{
   let x=[2*G.lens[i],2*edge(G,i,i)[2]];
   for(let p=0;p<4;p++)x.push(...arr(G.n,j=>j===i?null:Math.abs(edge(G,i,j)[p])).filter(v=>v!==null).sort((a,b)=>a-b));
   return x
 })
}
function lowerBound(G){
 let n=G.n,y=profiles(G),delta2=Infinity,best=Infinity,worst=0,W=[];
 for(let i=0;i<n;i++)for(let j=0;j<i;j++){
   delta2=Math.min(delta2,dist(y[i],y[j]));
   let e=edge(G,i,j);W.push([i,j,dot(e,e)])
 }
 // Each nonempty cut once. No scaling claims for this enumerator.
 for(let mask=1;mask<(1<<(n-1));mask++){
   let c=0;
   for(let [i,j,w] of W)if(((mask>>i)^(mask>>j))&1)c+=w;
   if(c<best){best=c;worst=mask}
 }
 return {mincut:best,delta2,lb:Math.sqrt(Math.min(4*best,delta2)/(2*n*(n-1))),worst}
}
function switchCost(A,B,mask,perm){
 let n=A.n,val=0;
 for(let i=0;i<n;i++){
   let p=perm[i];val+=2*((A.lens[i]-B.lens[p])**2+(edge(A,i,i)[2]-edge(B,p,p)[2])**2);
   for(let j=0;j<i;j++){
     let e=edge(A,i,j),f=edge(B,p,perm[j]),sign=(((mask>>i)^(mask>>j))&1)?-1:1;
     for(let k=0;k<4;k++)val+=(sign*e[k]-f[k])**2
   }
 }
 return Math.sqrt(val/(2*n*(n-1)))
}
function decode(A,B){
 let n=A.n,pa=profiles(A),pb=profiles(B),C=vec(n*n);
 for(let i=0;i<n;i++)for(let j=0;j<n;j++)C[i*n+j]=dist(pa[i],pb[j]);
 let perm=hung(C,n),visited=new Set([n-1]),mask=0;
 while(visited.size<n){
   let best=-1,p,q,sgn;
   for(let i of visited)for(let j=0;j<n;j++)if(!visited.has(j)){
     let dotprod=dot(edge(A,i,j),edge(B,perm[i],perm[j]));
     if(Math.abs(dotprod)>best){best=Math.abs(dotprod);p=i;q=j;sgn=+(dotprod<0)}
   }
   if(q===undefined)throw Error('non-finite tree');
   mask|=(((mask>>p)&1)^sgn)<<q;visited.add(q)
 }
 let cost=switchCost(A,B,mask,perm);
 return {mask,cost,perm:Array.from(perm),post:certificate(A,B,mask,perm,cost,C)}
}
function signChallenge(t){
 let d=t.kind==='Transformer'?6:8,J=d===6?8:12,act=t.activation,r=rng(939030+t.g);
 return t.parents.concat(t.children).flatMap((m,i)=>[0,7].map(j=>{
   let w=m.ff[j],G=rawGraph(w,d),b=lowerBound(G),tests=[];
   for(let mask of [b.worst,1+Math.floor(r()*((1<<(J-1))-1))]){
     let order=shuffle(arr(J,i=>i),r),ff=w.slice();
     for(let i=0;i<J;i++)for(let k=0;k<d;k++){
        let ix=order[i],s=((mask>>ix)&1)?-1:1;
        ff[i*d+k]=w[ix*d+k]*s;
        ff[d*J+k*J+i]=w[d*J+k*J+ix]*s;
     }
     let Q=orth(d,r),sd=Math.floor(r()*1e8);
     for(let round of [false,true]){
       let o=instrument(ff,d,act,Q,round);
       try{
         let p=(act==='relu'?reluTom:siluTom)(o,d,J,rng(sd),round);
         let res=decode(G,makeGraph(p.units));
         tests.push({mask,round,guess:res.mask,cost:res.cost,post:res.post,certified:2*res.cost<b.lb,calls:o.count()})
       }catch(e){if(!/fit|singular/.test(e.message))throw e;tests.push({mask,round,error:e.message,calls:o.count()})}
     }
   }
   return {i,j,...b,tests}
 }))
}
// Exhaust all different sign pairs, modulo global reversal, and all node permutations for J=4.
function exhaustive(){
 let r=rng(14913),count=0,ratio=Infinity;
 for(let d of [3,6,8])for(let t=0;t<12;t++){
   let n=4,w=arr(2*d*n,()=>r()*2-1),G=rawGraph(w,d),b=lowerBound(G);
   for(let a=0;a<8;a++)for(let h=0;h<a;h++){
      let W=w.map((v,k)=>v*((h>>(k<n*d?Math.floor(k/d):k%n))&1?-1:1)),H=rawGraph(W,d);
      function visit(perm){
        if(perm.length===4){
         let val=switchCost(G,H,a,perm);
         if(val+1e-12<b.lb)throw Error('bound violated');
         ratio=Math.min(ratio,val/b.lb);count++;return
        }
        for(let i=0;i<4;i++)if(!perm.includes(i))visit([...perm,i]);
      }
      visit([])
   }
 }
 return {count,ratio}
}

// Lower bound over all other permutations via assignment, and over all sign alternatives
// via the least eigenvalue of a grounded, signed Laplacian. This uses the measured graph.
// Pair the entire incident edges for a tighter bound if component sorting is inconclusive.
function certificate(A,B,mask,perm,cost,profileCost){
 let n=A.n,candidate=cost*cost*2*n*(n-1),L=arr(n-1,()=>vec(n-1));
 for(let i=0;i<n;i++)for(let j=0;j<i;j++){
   let f=(((mask>>i)^(mask>>j))&1)?-1:1;
   let w=f*dot(edge(A,i,j),edge(B,perm[i],perm[j]));
   L[j][j]+=w;
   if(i<n-1){L[i][i]+=w;L[i][j]-=w;L[j][i]-=w}
 }
 let lambda=eig(L).d.at(-1);
 function alternative(C){
    let best=Infinity,barrier=1+C.reduce((a,b)=>a+b,0);
    for(let i=0;i<n;i++){
      let k=i*n+perm[i],v=C[k];C[k]=barrier;
      let p=hung(C,n);C[k]=v;
      if(p[i]===perm[i])throw Error('forbidden edge chosen');
      let cost=0;for(let j=0;j<n;j++)cost+=C[j*n+p[j]];
      best=Math.min(cost,best);
    }
    return best-candidate;
 }
 let initial=alternative(profileCost.map(x=>.5*x)),gap=initial;
 if(gap<=1e-8){
   let C=vec(n*n);
   for(let i=0;i<n;i++)for(let h=0;h<n;h++){
     let D=vec((n-1)**2),ix=0;
     for(let j=0;j<n;j++)if(j!==i)for(let k=0;k<n;k++)if(k!==h){
       let x=edge(A,i,j),y=edge(B,h,k);
       D[ix++]=Math.max(0,dot(x,x)+dot(y,y)-2*Math.abs(dot(x,y)))
     }
     let p=hung(D,n-1),s=0;
     for(let j=0;j<n-1;j++)s+=D[j*(n-1)+p[j]];
     C[i*n+h]=2*((A.lens[i]-B.lens[h])**2+(edge(A,i,i)[2]-edge(B,h,h)[2])**2)+.5*s;
   }
   gap=Math.max(initial,alternative(C))
 }
 return {initial,gap,lambda,pass:Math.min(gap,4*lambda)>1e-8}
}


function siblingScores(v,privileged=false){
 let {kind,act,g,models,labels,stats,parent,child}=v;
 let {gather,meta}=reader(kind,act,g,false,privileged),G=models.map(m=>m.map(gather));
 let rows=labels.map((z,i)=>{
   let layer=arr(8,j=>arr(16,k=>{
     let a=G[16+i][j],b=G[k][j],x=a&&b?matchGraph(a,b):[99,99,99,99,99];
     return [x[4],x[2],x[0],dist(models[16+i][j],models[k][j])]
   }));
   let agg=arr(4,h=>arr(16,k=>layer.reduce((t,L)=>t+L[k][h],0)/8));
   return {z,agg,graph:layer.map(L=>L.map(v=>v[0]))}
 });
 return {kind,act,g,stats,parent,child,rows,meta,privileged}
}
function assessKin(groups){
 let out={};const sum=a=>a.reduce((x,y)=>x+y,0);
 for(let key of ['known','hidden','reset']){
  let x=groups.flatMap(g=>g.rows).filter(r=>key==='known'?r.z>=0&&r.z<16:key==='hidden'?r.z>=16:r.z===-1);
  let total=x.length,win=arr(4,()=>0),a=0,good=0,layer=0,lp=0,close=0,unavailable=0,ratios=[];
  for(let {z,agg,graph} of x){
    for(let i=0;i<16;i++){
      let m=sum(graph.map(l=>l[i]))/8;
      if(!Number.isFinite(m)||m!==agg[0][i])throw Error('aggregate mismatch');
    }
    for(let v of graph){
      let lo=Math.min(...v);
      if(lo>=90)unavailable++;
      if(lo<=.125)lp++;
      if(lo<90&&v.indexOf(lo)===z)layer++;
    }
    let picks=agg.map(l=>l.indexOf(Math.min(...l)));
    for(let i=0;i<4;i++)win[i]+=+(picks[i]===z);
    let [first,next]=agg[0].slice().sort((x,y)=>x-y),ratio=first/next;
    ratios.push(ratio);
    if(first<=.125)close++;
    if(first<=.125&&ratio<=.80){a++;good+=+(picks[0]===z)}
  }
  out[key]={total,win,layer,lp,close,a,good,unavailable,ratios};
 }
 let positive=out.known.ratios,negative=out.hidden.ratios;
 out.au=sum(positive.map(v=>sum(negative.map(w=>+(v<w)+.5*(v===w)))))/(positive.length*negative.length);
 for(let key in out)if(out[key]&&typeof out[key]==='object')delete out[key].ratios;
 out.failed=groups.flatMap(g=>g.meta).filter(z=>z[1]===null).length;
 return out
}

function adaptationStress(v){
 const d=v.kind==='Transformer'?6:8,J=d===6?8:12,r=rng(391117+v.g),out=[];
 const references=v.models.slice(0,16).map(row=>row.map(w=>rawGraph(w,d)));
 v.labels.forEach((source,h)=>{
  if(source<0||source>=16)return;
  for(let j=0;j<8;j++){
    const order=shuffle(arr(J,i=>i),r),mask=1+Math.floor(r()*((1<<(J-1))-1));
    let w=v.models[16+h][j],ff=w.slice();
    for(let i=0;i<J;i++)for(let k=0;k<d;k++){
        let ix=order[i],s=((mask>>ix)&1)?-1:1;
        ff[i*d+k]=w[ix*d+k]*s;
        ff[d*J+k*J+i]=w[d*J+k*J+ix]*s;
    }
    const B=rawGraph(ff,d);
    let estimates=[source,(source+1)%16].map(k=>{
      let p=decode(references[k][j],B);
      return [p.mask,p.perm.filter((x,i)=>order[x]===i).length,p.post.pass,p.cost]
    });
    out.push({h,j,source,J,mask,estimates})
  }
 });
 return out
}
function stressSummary(raw){
 return [0,1].map(k=>{
   let x=Object.values(raw).flat(),n=x.length;
   let t={n,mask:0,permutation:0,both:0,certified:0,certifiedWrong:0};
   for(let q of x){
     let [guess,ncor,pass]=q.estimates[k],J=q.J;
     let ok=guess===q.mask,pm=ncor===J;
     t.mask+=+ok;t.permutation+=+pm;t.both+=+(ok&&pm);t.certified+=+pass;
     t.certifiedWrong+=+(pass&&!(ok&&pm))
   }
   return t
 })
}

function nextScores(graph){
 const med=v=>{let s=v.slice().sort((x,y)=>x-y);return (s[(s.length-1)>>1]+s[s.length>>1])/2};
 const mad=v=>{let m=med(v);return Math.max(1.4826*med(v.map(x=>Math.abs(x-m))),1e-12)};
 const a=vec(16),b=vec(16),c=vec(16);
 for(let L of graph)for(let j=0;j<16;j++){
   let bg=L.filter((_,k)=>k!==j);
   const p=(med(bg)-L[j])/mad(bg);
   a[j]+=Math.max(-4,Math.min(p,4));
   b[j]-=Math.log(1+bg.filter(x=>x<L[j]).length);
   c[j]-=L[j];
 }
 const inspect=(x,mode)=>{
   let s=x.slice().sort((l,r)=>r-l),j=x.indexOf(s[0]);
   let value=mode===0?(s[0]-s[1])/mad(x):mode===1?s[0]:mode===2?(s[0]-s[1])/(-s[1]+1e-12):(s[0]-med(x))/mad(x);
   return [j,value];
 };
 return [inspect(a,0),inspect(b,1),inspect(c,2),inspect(c,3)];
}
function secondary(groups){
 const labelled=gs=>gs.flatMap(g=>g.rows.map(r=>{
    const others=g.rows.filter(q=>q!==r);
    const centered=r.graph.map((L,j)=>L.map((v,k)=>v-others.reduce((a,q)=>a+q.graph[j][k],0)/others.length));
    const a=nextScores(centered);
    return {z:r.z,res:[...nextScores(r.graph),a[0],a[1],a[3]]};
 }));
 let bins=Object.values(groups),cal=labelled(bins.map(b=>b[0])),test=labelled(bins.flatMap(b=>b.slice(1)));
 function measure(records,i,h){
   let known=records.filter(x=>x.z>=0&&x.z<16),hid=records.filter(x=>x.z>=16),reset=records.filter(x=>x.z<0);
   let count=(q,f)=>q.filter(x=>f(x.res[i][1],x.res[i][0],x.z)).length;
   let all=known.reduce((r,x)=>r+hid.reduce((s,y)=>s+(x.res[i][1]>y.res[i][1]?1:x.res[i][1]===y.res[i][1] ? .5 : 0),0),0);
   return {N:known.length,H:hid.length,R:reset.length,top:count(known,(v,j,z)=>j===z),correct:count(known,(v,j,z)=>j===z&&v>h),wrong:count(known,(v,j,z)=>j!==z&&v>h),fpHidden:count(hid,v=>v>h),fpReset:count(reset,v=>v>h),aucHidden:all/(known.length*hid.length)};
 }
 let summary={};
 ['madGap','rankProduct','ratio','standardized','batchGap','batchRank','batchStandardized'].forEach((key,i)=>{
   let upper=q=>q.map(r=>r.res[i][1]).sort((a,b)=>a-b)[Math.ceil(.95*q.length)-1];
   let h=Math.max(upper(cal.filter(x=>x.z<0)),upper(cal.filter(x=>x.z>=16)));
   summary[key]={h,all:measure(test,i,h),cells:Object.fromEntries(Object.entries(groups).map(([k,b])=>[k,measure(labelled(b.slice(1)),i,h)]))};
 });
 return summary
}
function verifyPrimary(D){
 let out={};
 for(let [key,groups] of Object.entries(D.groups)){
   let s=D.summary[key],names=Object.keys(s.results),win=names.map(()=>0);
   let N=0,M=0,accepted=0,correct=0,fp=0,fail=0;
   for(let g of groups){
     if(g.meta.length!==48||g.records.length!==24)throw Error('group shape');
     for(let q of g.records){
       let score=Math.min(...q.graph),pick=score>=90?-1:q.graph.indexOf(score);
       if(pick!==q.best[4]||q.graph.length!==16||!q.graph.every(Number.isFinite))throw Error('graph argmin');
       if(pick<0)fail++;
       if(q.label===-1){M++;fp+=+(score<=D.threshold);continue}
       N++;if(score<=D.threshold){accepted++;correct+=+(q.label===pick)}
       for(let i=0;i<win.length;i++)win[i]+=+(q.best[i]===q.label);
     }
   }
   if(win.some((v,i)=>v!==s.results[names[i]].win)||s.N!==N||s.M!==M||s.accepted!==accepted||s.successes!==correct||s.fp!==fp||s.fail!==fail)throw Error('summary mismatch '+key);
   out[key]={N,M,win,accepted,correct,fp,fail}
 }
 return out
}
function signSummary(signs){
 let all=Object.values(signs).flat(),lbs=all.map(v=>v.lb).sort((a,b)=>a-b);
 if(!lbs.length||!(lbs[0]>0))throw Error('no gap');
 let out={base:all.length,lb:[lbs[0],lbs[lbs.length>>1],lbs.at(-1)]};
 for(let round of [false,true]){
   let rows=all.flatMap(v=>v.tests.map(x=>({...x,lb:v.lb}))).filter(t=>t.round===round);
   if(rows.some(x=>x.cost!=null&&x.certified!==(2*x.cost<x.lb)))throw Error('incorrect certificate flag');
   out[round?'rounded':'double']={n:rows.length,correct:rows.filter(t=>t.guess===t.mask).length,certified:rows.filter(t=>t.certified).length,incorrectCertified:rows.filter(t=>t.certified&&t.guess!==t.mask).length,failed:rows.filter(t=>t.error).length};
 }
 return out
}
function verifyExtra(D){
 const summary=Object.fromEntries(Object.entries(D.groups).map(([k,g])=>[k,assessKin(g)])),extra=secondary(D.groups),proof=signSummary(D.signs);
 for(let [k,obj] of Object.entries({summary,extra,proof}))if(JSON.stringify(obj)!==JSON.stringify(D[k]))throw Error('verify '+k);
 return {summary,secondary:Object.fromEntries(Object.entries(extra).map(([k,v])=>[k,v.all])),proof}
}

const keys=['ResMLP','Transformer'],regimes=[100,200,300,400];
// Descriptive depth sweep. Choosing the best subset on test labels is not a deployable policy.
function depthSweep(groups){
 const rows=Object.values(groups).flat().flatMap(g=>g.rows).filter(r=>r.z>=0&&r.z<16);
 let report=[];
 for(let i=1;i<=8;i++){
   let hits=[];
   for(let mask=1;mask<256;mask++)if(mask.toString(2).replaceAll("0","").length===i){
     let win=0;
     for(let q of rows){
       let d=Array(16).fill(0);
       for(let j=0;j<8;j++)if(mask>>j&1)for(let k=0;k<16;k++)d[k]+=q.graph[j][k];
       win+=+(d.indexOf(Math.min(...d))===q.z)
     }
     hits.push(win)
   }
   report.push([i,hits.length,Math.min(...hits),hits.reduce((a,b)=>a+b)/hits.length,Math.max(...hits)])
 }
 return report
}
function extraCheck(D){
 let stats=stressSummary(D.stress);
 if(JSON.stringify(stats)!==JSON.stringify(D.stressSummary))throw Error('stress discrepancy');
 let trials=Object.values(D.signs).flat().flatMap(v=>v.tests);
 let post=trials.filter(t=>t.post?.pass);
 let equalCoverage=[0,1].map((k)=>{
   let a=Object.values(D.stress).flat().sort((x,y)=>x.estimates[k][3]-y.estimates[k][3]);
   return a.slice(0,stats[k].certified).filter(v=>v.estimates[k][0]!==v.mask||v.estimates[k][1]!==v.J).length
 });
 let gains=Object.values(D.groups).flat().map(x=>{
   let rows=x.rows.filter(r=>r.z>=0&&r.z<16);
   let f=(v,z)=>+(v.indexOf(Math.min(...v))===z);
   return rows.reduce((a,r)=>a+f(r.agg[0],r.z)-r.graph.reduce((s,u)=>s+f(u,r.z),0)/8,0)/8
 });
 return {sweep:depthSweep(D.groups),stats,passed:post.length,wrong:post.filter(t=>t.guess!==t.mask).length,equalCoverageErrors:equalCoverage,groupsImproved:gains.filter(x=>x>0).length,minGain:Math.min(...gains),meanGain:gains.reduce((a,b)=>a+b)/gains.length}
}
function verifyAll(primary,D){
 let ev=exhaustive();
 if(ev.count!==D.exhaustive.count||Math.abs(ev.ratio-D.exhaustive.ratio)>1e-8)throw Error('small exhaustive');
 return {primary:verifyPrimary(primary),checks:verifyExtra(D),extended:extraCheck(D),exhaustive:ev}
}

function scale(A,s){return A.map(r=>r.map(x=>s*x))}
function normalized(A){return scale(A,1/(fnorm(A)+1e-12))}
function sv(A){return eig(mm(tr(A),A)).d.map(x=>Math.sqrt(Math.max(0,x)))}
function describe(ff,d,act,Q){
 const oracle=instrument(ff,d,act,Q);
 let f=x=>oracle.probe(x.map(z=>z*Math.sqrt(d))),basis=id(d);
 let M=tr(basis.map(x=>{let a=f(x),b=f(x.map(t=>-t));return a.map((v,i)=>v-b[i])}));
 let T=tr(M),right=eig(mm(T,M)),spectrum=right.d.map(x=>Math.sqrt(Math.max(0,x)));
 let dirs=right.v,even=x=>{let a=f(x),b=f(x.map(y=>-y));return a.map((v,i)=>v+b[i])};
 let E=dirs.map(even),dx=E.slice();
 for(let i=0;i<d;i++)for(let j=0;j<i;j++)for(let s of [-1,1])dx.push(even(dirs[i].map((x,k)=>(x+s*dirs[j][k])*Math.SQRT1_2)));
 let m=vec(d);for(let x of dx)for(let j=0;j<d;j++)m[j]+=x[j]/dx.length;
 let C=dx.map(x=>x.map((v,j)=>v-m[j])),H=scale(mm(tr(C),C),1/dx.length);
 let S=scale(merge(M,T),.5),K=scale(merge(M,T,-1),.5);
 let base=[spectrum,eig(S).d,sv(K),sv(mm(M,M)).map(Math.sqrt)];
 let ext=[...base,eig(H).d.map(x=>Math.sqrt(Math.max(x,0))),[norm(m)]];
 let xs=[m,mv(M,m),mv(T,m),mv(H,m)];
 for(let t=0;t<3;t++){
   let p=unit(xs[t+1]);xs.push(mv(M,p),mv(T,p),mv(H,p),even(p));
 }
 let U=xs.map(unit),ops=[normalized(S),normalized(K),scale(normalized(H),.6)];
 let G=scale(id(d),.025);
 for(let op of ops)G=merge(G,mm(op,tr(op)));
 let q={M,H,m,S,K,U,base,ext,ops,G,calls:oracle.count()};
 q.self=green(q,q).response;return q
}
function spectral(a,b){
 let s=0;for(let j=0;j<a.length;j++)s+=dist(a[j],b[j])/(dot(a[j],a[j])+dot(b[j],b[j])+1e-12);
 return s/a.length
}
function green(a,b,iterations=20){
 let n=a.M.length,N=n*n,Y=vec(N),r=vec(N),dir=vec(N),z=vec(N),tmp=vec(N),anchor=vec(N);
 for(let i=0;i<n;i++)for(let j=0;j<n;j++){
   let k=n*i+j;dir[k]=r[k]=anchor[k]=a.U[0][i]*b.U[0][j]
 }
 let rr=dot(r,r);
 function apply(p){
  let A=a.G,B=b.G;
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    let q=0;for(let k=0;k<n;k++)q+=A[i][k]*p[k*n+j]+p[i*n+k]*B[j][k];
    z[i*n+j]=q
  }
  for(let t=0;t<3;t++){
   let A=a.ops[t],B=b.ops[t];
   for(let i=0;i<n;i++)for(let j=0;j<n;j++){
     let q=0;for(let k=0;k<n;k++)q+=A[i][k]*p[k*n+j];tmp[i*n+j]=q
   }
   for(let i=0;i<n;i++)for(let j=0;j<n;j++){
     let q=0;for(let k=0;k<n;k++)q+=tmp[i*n+k]*B[j][k];z[i*n+j]-=2*q
   }
  }
 }
 for(let step=0;step<iterations&&rr>1e-20;step++){
   apply(dir);let alpha=rr/dot(dir,z);
   for(let i=0;i<N;i++){Y[i]+=alpha*dir[i];r[i]-=alpha*z[i]}
   let rr2=dot(r,r),beta=rr2/rr;
   for(let i=0;i<N;i++)dir[i]=r[i]+beta*dir[i];rr=rr2
 }
 let response=dot(anchor,Y),defect=(response/dot(Y,Y)-.05);
 return {response,defect}
}
function controls(t){
 let d=t.kind==='Transformer'?6:8,rr=rng(180148+t.g*33);
 function gather(ff){
   let a=describe(ff,d,t.activation,orth(d,rr)),r=rng(79041),vec=[];
   for(let i=0;i<96;i++){
     let x=unit(Float64Array.from(arr(d,()=>2*r()-1)));vec.push(...a.M.map(row=>dot(row,x)))
   }
   a.sketch=unit(vec);a.ff=ff;return a
 }
 let p=t.parents.flatMap(x=>x.ff.map(gather)),records=[];
 t.children.forEach((v,c)=>v.ff.forEach((ff,j)=>{
   let a=gather(ff),scores=v.list.map(k=>{
     let b=p[k],g=green(a,b),gr=1-g.response/Math.sqrt(a.self*b.self),s=spectral(a.ext,b.ext);
     return [spectral([a.base[0]],[b.base[0]]),spectral(a.base,b.base),s,gr,gr+g.defect+3*s,1-dot(a.sketch,b.sketch),dist(a.ff,b.ff)]
   });
   records.push(scores)
 }));
 return records
}
function attachControls(t,rep,original){
 const extra=controls(t);let mismatch=arr(7,()=>0);
 for(let i=0;i<extra.length;i++){
    let q=rep.records[i];
    q.controls=extra[i];
    for(let j=0;j<7;j++){
      let m=extra[i].map(u=>u[j]),z=m.indexOf(Math.min(...m));
      q.best.push(z);mismatch[j]+=+(z!==original.records[i].best[5+j]);
    }
 }
 return mismatch
}

async function main(){
 const opts=process.argv.slice(2),has=name=>opts.includes('--'+name),local=opts.find(v=>v.startsWith('--data=')),data={};
 const fs=require('node:fs'),path=require('node:path');
 const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',k+'.json'),'utf8'));
 if(!opts.length||has('verify')){
    const D=read('audit');D.groups={};
    for(let k of Object.keys(D.summary))D.groups[k]=read(k);
    return verifyAll(read('primary'),D);
 }
 const files={iris:'iris/iris.data',wine:'wine/wine.data',seeds:'00236/seeds_dataset.txt'};
 for(let [k,u] of Object.entries(files)){
   let s;
   if(local)s=fs.readFileSync(path.join(local.slice(7),u.split('/')[1]),'utf8');
   else{
     const r=await fetch('https://archive.ics.uci.edu/ml/machine-learning-databases/'+u);
     if(!r.ok)throw Error('UCI request '+r.status);s=await r.text();
   }
   data[k]=parseSet(k,s)
 }
 let out={};
 if(has('check')){
    for(let k of keys)out[k]=['relu','silu'].map(a=>fitNet(k,9904,'wine',data.wine,a).gradientCheck());
    if(Object.values(out).flat().some(x=>x.failed))throw Error('gradient failure');return out
 }
 if(has('siblings')){
   let groups={},stress={};
   for(let kind of keys)for(let start of [510,516]){
     let k=kind+(start===510?'relu':'silu');
     groups[k]=arr(6,i=>{
       let g=start+i;console.error(kind,g);
       let v=makeSibling(data,kind,g);
       stress[kind+g]=adaptationStress(v);
       return siblingScores(v)
     });
   }
   return {groups,summary:Object.fromEntries(Object.entries(groups).map(([k,b])=>[k,assessKin(b)])),extra:secondary(groups),stress,stressSummary:stressSummary(stress)}
 }
 if(has('main')||has('replay')){
   let original=read('primary'),signs={};
   for(let k of keys)for(let z of regimes){
      const key=k+z,count=has('main')?(z>=300?6:24):1;
      out[key]=arr(count,i=>{
         let g=z+i;console.error(k,g);
         let t=createTrial(data,k,g,[200,400].includes(z)?'silu':'relu',18,[200,300].includes(z));
         let rep=repeat(t,z>=300);
         if(!i)signs[key]=signChallenge(t);
         const check=compare(rep,original.groups[key][i]);
         if(z<300)check.controlDisagreements=attachControls(t,rep,original.groups[key][i]);
         return {check,rep}
      })
   }
   return {out,signs,proof:signSummary(signs),exhaustive:exhaustive()}
 }
 throw Error('use --verify, --replay, --check, --main or --siblings')
}
main().then(result=>console.log(JSON.stringify(result))).catch(e=>{console.error(e);process.exitCode=1});
