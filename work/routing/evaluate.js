"use strict";
const {GATE,assert,abs,sum,mean,quantile,fit,best,dispatch}=require("./router");
const {training,panel}=require("./data");
const {graph}=require("./graph");
const sizes=["42M","15M","110M"];
const panels=["stories","plays","extra"];
function rng(seed) {
  return ()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296};
}
function paired(a,b) {
  const rand=rng(20261218),n=a.length,samples=[];
  for(let it=0;it<10000;it++) {
    let v=0,w=0;
    for(let i=0;i<n;i++) {const j=Math.floor(rand()*n);v+=a[j];w+=b[j];}
    samples.push(100*(1-w/v));
  }
  return {pct:100*(1-mean(b)/mean(a)),ci:[quantile(samples,.025),quantile(samples,.975)]};
}
function chooseScores(model,net,x) {
  const g=x.map(net.score);
  return {gain:x.map(model.gain),risk:x.map(model.risk),gap:x.map(a=>abs(model.gap(a))),
          entropy:x.map(a=>a.final_entropy),confident:x.map(a=>a.final_peak),
          ...Object.fromEntries(Object.keys(g[0]).map(k=>[k,g.map(a=>a[k])]))};
}
function summarize(model,net,label,tag) {
  const {x,p,y}=panel(label,tag),n=x.length;
  // Pass only whitelisted features before the choice. Geometry is a lazy callback.
  const cheap=x.map(row=>Object.fromEntries(GATE.map(k=>[k,row[k]])));
  const scores=chooseScores(model,net,cheap);
  let calls=0;
  const output=dispatch(model,cheap,i=>{calls++;return x[i].last_diag},{fraction:.25});
  assert(calls===n/4);
  const stream=dispatch(model,cheap,i=>x[i].last_diag,{});
  const c=cheap.map(model.top),g=cheap.map((a,i)=>model.geo(a,x[i].last_diag));
  for(let i=0;i<n;i++) {
    assert(abs(c[i]-p[i].matched_top)<1e-9 && abs(g[i]-p[i].potential_path)<1e-9,"reference forecast");
    assert(output.predictions[i]===(output.take[i]?g[i]:c[i]));
  }
  const C=c.map((v,i)=>abs(v-y[i].small)),G=g.map((v,i)=>abs(v-y[i].small));
  const J=y.map(v=>abs(v.ordered-v.small)),delta=C.map((u,i)=>u-G[i]);
  scores.oracle=delta; // impossible at inference
  const error=(mask,second=G)=>C.map((v,i)=>mask[i]?second[i]:v);
  const random=f=>C.map((v,i)=>(1-f)*v+f*G[i]);
  const E={classic:C,geometry:G,jvp:J,random:random(.25),stream:error(stream.take)};
  const budgets={};
  for(const f of [.1,.25,.5,.75]) {
    const k=Math.floor(f*n),row={calls:k,random:mean(random(k/n))};
    for(const [name,v] of Object.entries(scores)) {
      const e=error(best(v,k));
      row[name]=mean(e);
      if(f===.25) E[name]=e;
    }
    row.randomExact=mean(C)*(1-k/n)+mean(J)*k/n;
    row.riskExact=mean(error(best(scores.risk,k),J));
    row.oracleExact=mean(error(best(C,k),J));
    budgets[f]=row;
  }
  const fraction=mean(stream.take.map(Number)),savg=mean(random(fraction));
  const stats={};
  for(const [key,e] of Object.entries(E)) {
    stats[key]={mae:mean(e)};
    if(key!=="random") stats[key].p95=quantile(e,.95);
    if(scores[key]) {
      const m=best(scores[key],n/4);
      stats[key].wins=mean(delta.filter((_,i)=>m[i]).map(d=>Number(d>0)));
      stats[key].selectedMeanGain=mean(delta.filter((_,i)=>m[i]));
    }
  }
  const comparisons={};
  for(const [a,b] of [["random","gain"],["classic","gain"],["geometry","gain"],
                      ["knn","topo"],["random","topo"],["diffusion","topo"],
                      ["random","blend"],["random","knn"],["random","confident"]]){
    comparisons[b+"_vs_"+a]=paired(E[a],E[b]);
  }
  const graphMask=best(scores.topo,n/4);
  const trace=x.map((r,i)=>[label,tag,r.id,r.source,output.scores[i],+output.take[i],
    +stream.take[i],scores.knn[i],scores.topo[i],+graphMask[i],
    c[i],g[i],output.predictions[i],y[i].small]);
  return {stats:{n,stats,comparisons,budgets,stream:{threshold:model.cut,fraction,random:savg},
                 oracleFree:mean(C.map((e,i)=>Math.min(e,G[i]))),win:mean(delta.map(d=>+(d>0)))},trace};
}
function run() {
  const out={},traces=[["model","panel","id","source","score","take","online","knn","graph",
                        "take_graph","classic","geometric","selected","truth"]];
  for(const label of sizes) {
    const model=fit(training(label)),net=graph(model);
    out[label]={graph:net.summary};
    for(const tag of panels) {
      const {stats,trace}=summarize(model,net,label,tag);
      traces.push(...trace);
      out[label][tag]=stats;
    }
  }
  return {out,csv:traces.map(row=>row.join(",")).join("\n")+"\n"};
}
module.exports={run,paired,chooseScores,sizes,panels};
if(require.main===module) {
  const {out,csv}=run();
  const fs=require("fs"),path=require("path");
  fs.writeFileSync(path.join(__dirname,"results.json"),JSON.stringify(out,null,2)+"\n");
  fs.writeFileSync(path.join(__dirname,"routes.csv"),csv);
  console.log(out["42M"].stories.stats);
}
