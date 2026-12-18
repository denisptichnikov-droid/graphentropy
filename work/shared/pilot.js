"use strict";
// Pilot on stored summary features, separate from the hidden-state benchmark.
const {assert,mean,quantile}=require("../routing/router");
const {read}=require("../routing/data");
const {paired}=require("../routing/evaluate");
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const trans=X=>X[0].map((_,j)=>X.map(r=>r[j]));
const gram=X=>{const a=trans(X);return a.map(r=>a.map(v=>dot(r,v)/X.length));};
function eig(M) {
  // Symmetric Jacobi diagonalization. Return one vector per row, low eigenvalues first.
  const A=M.map(r=>r.slice()),V=M.map((r,i)=>r.map((_,j)=>Number(i===j)));
  const n=M.length;
  for(let iter=0;iter<n*n*50;iter++) {
    let val=0,p=0,q=1;
    for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)
      if(Math.abs(A[i][j])>val){val=Math.abs(A[i][j]);p=i;q=j;}
    if(val<1e-13) break;
    const theta=.5*Math.atan2(2*A[p][q],A[q][q]-A[p][p]);
    const c=Math.cos(theta),s=Math.sin(theta);
    function rot(u,v){return [c*u-s*v,s*u+c*v];}
    for(let i=0;i<n;i++){
      [A[i][p],A[i][q]]=rot(A[i][p],A[i][q]);
      [V[i][p],V[i][q]]=rot(V[i][p],V[i][q]);
    }
    for(let j=0;j<n;j++) [A[p][j],A[q][j]]=rot(A[p][j],A[q][j]);
  }
  return trans(V).map((v,i)=>{
    const l=A[i][i];
    assert(M.every((row,j)=>Math.abs(dot(row,v)-l*v[j])<1e-8),"eigenpair");
    return {l,v};
  }).sort((a,b)=>a.l-b.l);
}
const fields=["vol","sd","span","energy","shear","length","radial","norm_ratio","ln_residual"];
const targets=["y","final_entropy","final_peak"];
function map(train,method) {
  const mu=fields.map(k=>mean(train.map(r=>r[k])));
  const sd=fields.map((k,j)=>Math.sqrt(mean(train.map(r=>(r[k]-mu[j])**2))));
  const z=row=>fields.map((k,j)=>(row[k]-mu[j])/sd[j]);
  const X=train.map(z);
  const modes=eig(gram(X)).reverse();
  const white=modes.map(({v,l})=>v.map(t=>t/Math.sqrt(l)));
  if(method==="all") return row=>white.map(r=>dot(r,z(row)));
  if(method==="pca") {
    const W=white.slice(0,4);
    return row=>{const h=z(row);return W.map(r=>dot(r,h));};
  }
  const H=X.map(x=>white.slice(0,8).map(r=>dot(r,x)));
  const diff=X.flatMap((x,i)=>{
    const d=X.map((y,j)=>j===i?Infinity:y.reduce((s,v,t)=>s+(v-x[t])**2,0));
    const near=d.map((_,j)=>j).sort((a,b)=>d[a]-d[b]).slice(0,8);
    return near.map(j=>H[i].map((v,t)=>v-H[j][t]));
  });
  const vectors=eig(gram(diff)).slice(0,4).map(u=>u.v);
  const W=trans(white.slice(0,8)),U=vectors.map(v=>W.map(w=>dot(v,w)));
  return row=>{const h=z(row);return U.map(r=>dot(r,h));};
}
function run() {
  const rows=read("routing/gpt2.csv").sort((a,b)=>a.id-b.id);
  const train=rows.filter(a=>a.id<256),test=rows.filter(a=>a.id>=256);
  assert(train.length===208&&test.length===384);
  const losses={},checks={};
  for(const name of ["pca","smooth","all"]){
    const phi=map(train,name),a=train.map(phi),b=test.map(phi);
    const cov=gram(a);
    assert(cov.every((r,i)=>r.every((v,j)=>Math.abs(v-Number(i===j))<1e-8)));
    const columns=trans(a);
    losses[name]={};
    for(const k of targets) {
      const t=train.map(r=>r[k]),m=mean(t);
      const beta=columns.map(x=>dot(x,t.map(v=>v-m))/(t.length+3));
      losses[name][k]=b.map((x,i)=>Math.abs(dot(x,beta)+m-test[i][k]));
    }
  }
  for(const k of targets) {
    checks[k]={mae:Object.fromEntries(Object.keys(losses).map(n=>[n,mean(losses[n][k])])),
        smooth_vs_pca:paired(losses.pca[k],losses.smooth[k])};
  }
  return checks;
}
module.exports={run,map,trans,dot,targets};
if(require.main===module)require("fs").writeFileSync(require("path").join(__dirname,"pilot.json"),JSON.stringify(run(),null,2)+"\n");
