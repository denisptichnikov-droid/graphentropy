"use strict";
const {fit,dispatch,mean,quantile,assert,best,GATE}=require("./router");
const {graph}=require("./graph");
const {cheap,potential}=require("./kernel");
const {read}=require("./data");
const {paired,chooseScores}=require("./evaluate");
function score(a){
  const train=a.filter(x=>x.id<256).sort((a,b)=>a.id-b.id);
  const x=a.filter(x=>x.id>=256);
  assert(train.length===208&&x.length===384);
  const model=fit(train),net=graph(model);
  const gate=x.map(r=>Object.fromEntries(GATE.map(k=>[k,r[k]])));
  const scores=chooseScores(model,net,gate);
  const C=x.map(t=>Math.abs(model.top(t)-t.y));
  const G=x.map(t=>Math.abs(model.geo(t,t.last_diag)-t.y));
  const E={classic:C,geometry:G,random:C.map((v,i)=>.75*v+.25*G[i])};
  for(const [k,s] of Object.entries(scores)){
    const take=best(s,96);
    E[k]=C.map((v,i)=>take[i]?G[i]:v);
  }
  const metrics={mae:Object.fromEntries(Object.entries(E).map(([k,v])=>[k,mean(v)])),graph:net.summary};
  for (const [k,v] of [["random","gain"],["classic","gain"],["geometry","gain"],["knn","topo"],["classic","topo"],["geometry","topo"],["random","topo"]])
    metrics[v+"_vs_"+k]=paired(E[k],E[v]);
  return {x,model,metrics};
}
// Conditional on the common path and the initial response, including the cost of extracting q summaries.
function benchmark(model,x,a,n) {
  assert(a.length===(x.length+1)*n);
  const d=a.subarray(0,n),q=x.map((_,i)=>a.subarray((i+1)*n,(i+2)*n));
  const base=x.map(({vol,sd,span,energy,shear,length,radial,norm_ratio,ln_residual})=>
    ({vol,sd,span,energy,shear,length,radial,norm_ratio,ln_residual}));
  const features=()=>q.map((p,i)=>({...base[i],...cheap(p)}));
  const phi=i=>potential(q[i],d);
  const methods={
    classic:()=>features().map(model.top),
    geometry:()=>base.map((r,i)=>model.geo(r,phi(i))),
    mixed:()=>dispatch(model,features(),phi,{fraction:.25}).predictions
  };
  const clean=features();
  for(let i=0;i<x.length;i++){
    for (const k of GATE) assert(Math.abs(clean[i][k]-x[i][k])<1e-6,k);
    assert(Math.abs(phi(i)-x[i].last_diag)<1e-7,"potential");
  }
  const times={classic:[],geometry:[],mixed:[]};
  const names=Object.keys(methods);
  let checksum=0;
  for(let t=-2;t<9;t++) for(let j=0;j<3;j++){
    const name=names[(j+t+3)%3];
    const start=Date.now();
    const pred=methods[name]();
    const ms=Date.now()-start;
    if(t>=0) times[name].push(ms);
    checksum+=mean(pred);
  }
  const med=Object.fromEntries(names.map(k=>[k,quantile(times[k],.5)]));
  return {times,median_ms:med,speedup:med.geometry/med.mixed,checksum};
}
module.exports={score,benchmark};
if(require.main===module) {
  const fs=require("fs"),path=require("path");
  const a=read("routing/gpt2.csv");
  const {metrics,model,x}=score(a);
  console.log("GPT_RESULT",JSON.stringify(metrics));
  if(process.argv[2]) {
    const b=fs.readFileSync(process.argv[2]);
    metrics.time=benchmark(model,x,new Float64Array(b.buffer,b.byteOffset,b.byteLength/8),50257);
    console.log("TIME_RESULT",JSON.stringify(metrics.time));
  }
  if(metrics.time) {
    fs.writeFileSync(path.join(__dirname,"timing.json"),JSON.stringify(metrics.time,null,2)+"\n");
    delete metrics.time;
  }
  fs.writeFileSync(path.join(__dirname,"gpt2_score.json"),JSON.stringify(metrics,null,2)+"\n");
}
