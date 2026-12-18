"use strict";
// Exploratory fixed-cap mini-batches and a labeled calibration check at domain shift.
const {fit,best,mean}=require("./router");
const {training,panel}=require("./data");
const {sizes,panels,paired}=require("./evaluate");
function stats(p,scores) {
  const {x,y}=p;
  const C=x.map((_,i)=>Math.abs(p.p[i].matched_top-y[i].small));
  const G=x.map((_,i)=>Math.abs(p.p[i].potential_path-y[i].small));
  const J=x.map((_,i)=>Math.abs(y[i].ordered-y[i].small));
  const mask=best(scores,Math.floor(x.length/4));
  const evaluate=(take,expert=G)=>C.map((a,i)=>take[i]?expert[i]:a);
  const local=b=>evaluate(x.flatMap((_,i)=>i%b?[]:best(scores.slice(i,i+b),b/4)));
  return {C,G,J,mask,evaluate,local};
}
function run() {
  const out={};
  for (const label of sizes) {
    const model=fit(training(label)),info={};
    for(const tag of panels) {
      const p=panel(label,tag),scores=p.x.map(model.gain);
      const {C,G,J,mask,evaluate,local}=stats(p,scores);
      const row={n:C.length,top:mean(C),geo:mean(G),quarter:mean(evaluate(mask)),
        batch8:mean(local(8)),batch16:mean(local(16)),batch8_vs_top:paired(C,local(8)),
        halfJvp:mean(evaluate(best(p.x.map(model.risk),C.length/2),J))};
      if(tag==="extra") {
        const a=panel(label,"plays"),n=a.x.length;
        const ix=Array.from({length:16},(_,i)=>Math.floor(i*(n-1)/15));
        const locked=best(ix.map(i=>model.gain(a.x[i])),4);
        const gain=mean(ix.filter((_,k)=>locked[k]).map(i=>
          Math.abs(a.p[i].matched_top-a.y[i].small)-Math.abs(a.p[i].potential_path-a.y[i].small)));
        row.pilot={gain,use:gain>0,mae:gain>0?row.quarter:row.top};
      }
      info[tag]=row;
    }
    out[label]=info;
  }
  return out;
}
module.exports={run};
if(require.main===module)require("fs").writeFileSync(require("path").join(__dirname,"budget.json"),JSON.stringify(run(),null,2)+"\n");
