"use strict";
// Exploratory compression of the gate, not the transformer. No evaluation labels in the fit.
const {fit,GATE,mean,best,assert}=require("./router");
const {training,panel}=require("./data");
const {paired,sizes,panels}=require("./evaluate");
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
function low(m) {
  const {mu,sd}=m.params.gain;
  const z=row=>GATE.map((k,j)=>(row[k]-mu[j])/(sd[j]||1));
  const X=m.oof.map(z),y=m.oof.map(r=>r.gain);
  const modes=eig(gram(X)).reverse().filter(e=>e.l>1e-9);
  const white=modes.map(({v,l})=>v.map(t=>t/Math.sqrt(l)));
  const w=x=>white.map(r=>dot(x,r));
  const H=X.map(w);
  const neighbors=X.map((r,i)=>{
    const d=X.map((v,j)=>j===i?Infinity:v.reduce((s,a,k)=>s+(a-r[k])**2,0));
    return d.map((_,j)=>j).sort((a,b)=>d[a]-d[b]).slice(0,8);
  });
  const delta=neighbors.flatMap((ids,i)=>ids.map(j=>H[i].map((v,k)=>v-H[j][k])));
  const smooth=eig(gram(delta)).map(u=>u.v);
  const cross=trans(H).map(r=>dot(r,y)/(X.length+10));
  const dirs=smooth.slice(0,4);
  const beta=trans(dirs).map(r=>dot(r,dirs.map(v=>dot(v,cross))));
  const fold=coeff=>trans(white).map(row=>dot(row,coeff));
  const pcaB=fold(cross.map((v,i)=>i<4?v:0)),graphB=fold(beta);
  return x=>({pca4:dot(z(x),pcaB),smooth4:dot(z(x),graphB),full:m.gain(x)});
}
function run(){
  const stats={};
  for(const label of sizes) {
    const m=fit(training(label)),project=low(m);
    for(const kind of panels) {
      const {x,y,p}=panel(label,kind),scores=x.map(project);
      const err={};
      for(const k of Object.keys(scores[0])) {
        const mask=best(scores.map(r=>r[k]),x.length/4);
        err[k]=p.map((r,i)=>Math.abs((mask[i]?r.potential_path:r.matched_top)-y[i].small));
      }
      stats[label+"_"+kind]={pca4:mean(err.pca4),smooth4:mean(err.smooth4),full:mean(err.full),
        graph_vs_pca:paired(err.pca4,err.smooth4),graph_vs_full:paired(err.full,err.smooth4)};
    }
  }
  return stats;
}
module.exports={run};
if(require.main===module)require("fs").writeFileSync(require("path").join(__dirname,"subspace.json"),JSON.stringify(run(),null,2)+"\n");
