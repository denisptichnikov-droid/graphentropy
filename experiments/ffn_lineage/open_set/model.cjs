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




function trainGroup(data,key,multi=false){
 const cell=key%4,kind=cell%2?'Transformer':'ResMLP',act=cell>=2?'silu':'relu',root=8200000+key*80;
 const sets=['iris','wine','seeds'],pair=Math.floor(key/4)%6;
 const parent=sets[pair%3],child=sets[(pair+1+Math.floor(pair/3))%3];
 const stats=[],idx=arr(8,i=>i),trng=rng(731+root),same=key>=48;
 let start;
 function train(i,initial){
    const target=i>=17,suite=target?child:parent;
    const net=fitNet(kind,root+i,suite,data[suite],act,18,8,target?root+i:root,
                     !target&&same?root+62:root+i);
    if(!i)start=idx.map(net.get);
    if(target)idx.forEach(j=>net.set(j,initial[j]));
    net.fit();stats.push(net.score());return idx.map(net.get)
 }
 let parents=arr(17,i=>train(i));
 let ids=shuffle(arr(17,i=>i),trng),spare=ids[16],labels=shuffle([...ids.slice(0,8),-1,-1,-1,-1],trng);
 let targets=labels.map((z,i)=>train(17+i,z<0?start:parents[z]));
 let gallery=shuffle(ids.slice(0,16),trng);
 let models=[...parents,...targets],out={key,kind,act,parent,child,same,stats,spare,labels,gallery,models};
 if(multi){
    out.other=sets.find(x=>x!==parent&&x!==child);
    for(let b=1;b<4;b++)for(let h=0;h<labels.length;h++){
      let task=b<2?child:out.other,seed=30000000+key*100+b*16+h;
      let model=fitNet(kind,seed,task,data[task],act);
      let w=labels[h]<0?start:models[labels[h]];
      idx.forEach(j=>model.set(j,w[j]));model.fit();
      stats.push(model.score());models.push(idx.map(model.get))
    }
 }
 return out
}

function pairMatch(a,b){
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
 return {x,greedy:greedy/n/2/(n-1),profile:profile/n}
}

function qr(units){
 let X=tr(units.flatMap(([u,v,l])=>[u.map(t=>t*Math.sqrt(l)),v.map(t=>t*Math.sqrt(l))])),Q=[];
 for(let a of X){
   for(let b of Q){let z=dot(a,b);for(let i=0;i<a.length;i++)a[i]-=z*b[i]}
   Q.push(unit(a))
 }
 return Q
}
function observe(v,rounded=false){
 const d=v.kind==='Transformer'?6:8,J=d===6?8:12,rr=rng(1837293+v.key*47);
 let meta=[];
 let G=v.models.map(model=>model.map(ff=>{
   const Q=orth(d,rr),o=instrument(ff,d,v.act,Q,rounded);
   try{
     let p=(v.act==='relu'?reluTom:siluTom)(o,d,J,rng(113904+v.key*1000+meta.length),rounded);
     meta.push([o.count(),p.err]);return {...makeGraph(p.units),units:p.units,q:qr(p.units)}
   }catch(e){if(!/fit|singular/.test(e.message))throw e;meta.push([o.count(),null]);return null}
 }));
 return {G,meta}
}
function angleCost(a,b,perm){
 const Q=a.q,R=b.q,d=Q.length,T=arr(d,()=>vec(d));
 for(let i=0;i<d;i++)for(let j=0;j<d;j++){
   let x=0;for(let k=0;k<a.n;k++)x+=Q[i][2*k]*R[j][2*perm[k]]+Q[i][2*k+1]*R[j][2*perm[k]+1];
   T[i][j]=x
 }
 let w=eig(mm(T,tr(T))).d.map(x=>Math.max(0,1-x));
 return [meanV(w),meanV(w.slice(0,d>>1)),Math.exp(meanV(w.map(x=>Math.log(x+1e-5)))),meanV(w.slice(d>>1))]
}
function residual(a,b,perm){
 const Q=a.q,R=b.q.map(row=>Float64Array.from(arr(2*a.n,j=>row[2*perm[j>>1]+j%2])));
 return merge(Q,mm(mm(Q,tr(R)),R),-1)
}
function meanV(x){return x.reduce((s,v)=>s+v,0)/x.length}
function medV(x){let z=x.slice().sort((a,b)=>a-b);return (z[(z.length-1)>>1]+z[z.length>>1])*.5}
function bestOf(a){let max=Math.max(...a);return [a.indexOf(max),max]}
function ratioV(x){
 let z=x.slice().sort((a,b)=>a-b);return [x.indexOf(z[0]),1-z[0]/Math.max(z[1],1e-14)]
}


function polarResidual(R,Q){
 let W=merge(R,mm(mm(R,tr(Q)),Q),-1),E=eig(mm(W,tr(W)));
 let T=mm(E.v,W).map((row,i)=>row.map(x=>x/Math.sqrt(Math.max(0,E.d[i])+1e-4)));
 let polar=mm(tr(E.v),T);
 return [Float64Array.from(W.flatMap(q=>Array.from(q))),Float64Array.from(polar.flatMap(q=>Array.from(q)))]
}
function pairDot(V){
 let z=0;
 for(let b=0;b<4;b++)for(let c=0;c<b;c++)z+=dot(V[b],V[c]);
 return z/6
}
function bundleScores(v,round=false,matched=false){
 const {G,meta}=observe(v,round),names=['graph','proj','tail','volume','raw'],rows=[];
 const {labels,gallery,spare}=v;
 for(let h=0;h<labels.length;h++){
   let M=arr(8,j=>arr(17,i=>{
      const a=G[i][j],Ax=v.models[i][j];
      const L=arr(4,b=>{
        const ix=17+h+12*b,z=G[ix][j],raw=dist(Ax,v.models[ix][j]);
        if(!a||!z)return null;
        const {x,greedy}=pairMatch(a,z),[all,tail,vol]=angleCost(a,z,x);
        const [W,P]=polarResidual(residual(a,z,x),a.q);
        return {dist:[greedy,all,tail,vol,raw],W,P}
      });
      if(L.some(t=>t===null))return null;
      const base=pairDot(L.map(t=>t.W))/a.q.length,polar=pairDot(L.map(t=>t.P))/a.q.length;
      return {base,polar,dist:L.map(t=>t.dist)}
   }));
   function test(gal,tag){
     const valid=M.filter(r=>gal.every(k=>r[k]!==null));
     if(!valid.length)throw Error('missing bundle layers');
     const out={},add=(name,x)=>{let [i,s]=bestOf(x);out[name]=[gal[i],s]};
     for(let id=0;id<names.length;id++){
       let ranks=gal.map(i=>arr(4,b=>-meanV(valid.map(r=>Math.log(1+gal.filter(k=>r[k].dist[b][id]<r[i].dist[b][id]).length)))));
       let pooled=ranks.map(a=>meanV(a));
       add(names[id]+'_one',ranks.map(a=>a[0]));
       add(names[id]+'_two',ranks.map(a=>(a[0]+a[2])/2));
       add(names[id]+'_four',pooled);
       let [j,s]=bestOf(pooled),next=pooled.slice().sort((a,b)=>b-a)[1];
       out[names[id]+'_gap']=[gal[j],s-next];
       const support=gal.map(i=>meanV(valid.map(r=>meanV(arr(4,b=>Math.log((1e-15+medV(gal.map(k=>r[k].dist[b][id])))/(1e-15+r[i].dist[b][id])))))));
       add(names[id]+'_log',support);
     }
     let avg=gal.map(i=>-meanV(valid.map(r=>r[i].base))),polar=gal.map(i=>-meanV(valid.map(r=>r[i].polar)));
     add('cross',avg);add('polar',polar);
     let winner=out.volume_four[0],pos=gal.indexOf(winner);
     if(matched)for(let name of names){
       const [p,val]=out[name+'_four'];out[name+'_plus']=[p,val+4*polar[gal.indexOf(p)]]
     }
     out.atWinner=[winner,polar[pos]];
     out.fused=[winner,out.volume_four[1]+4*polar[pos]];
     for(let [i,s] of Object.values(out))if(!Number.isFinite(s)||!gal.includes(i))throw Error('score');
     rows.push({h,source:labels[h],tag,layers:valid.length,out})
   }
   if(labels[h]<0)test(gallery,'reset');
   else {test(gallery,'seen');test(gallery.map(x=>x===labels[h]?spare:x),'absent')}
 }
 const {models,...keys}=v;
 return {...keys,rows,probes:meta.reduce((s,v)=>s+v[0],0),counts:meta.filter(t=>t[1]===null).length}
}

module.exports={fitNet,parseSet,arr,vec,rng,meanV,medV,bestOf,ratioV,trainGroup,observe,pairMatch,angleCost,residual,fnorm,mm,tr,eig,dist,solve,bundleScores};
