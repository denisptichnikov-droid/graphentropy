"use strict";
const {GATE,assert,fit,route,dispatch}=require("./router");
const {training,panel}=require("./data");
const {graph}=require("./graph");
const {cheap,potential}=require("./kernel");
const {sizes,panels}=require("./evaluate");
function close(a,b,t=1e-8) {assert(Math.abs(a-b)<t,a+" != "+b);}
function elementary(q,k){
  if(k===0) return 1;
  let v=0;
  for(let i=0;i<=q.length-k;i++) v+=q[i]*elementary(q.slice(i+1),k-1);
  return v;
}
// Independent direct enumeration on a small alphabet.
const p=Array.from({length:12},(_,i)=>(i+1)/78),d=p.map(x=>1+5*x);
const a=p.map((v,i)=>v*d[i]);
function F(k){return p.reduce((s,v,i)=>s+v*elementary(a.filter((_,j)=>i!==j),k),0);}
close(potential(p,d),Math.log(F(9)/F(1))/16,1e-12);
const q=Array.from({length:91},(_,i)=>(i*31%91+1)/(91*46));
const t=cheap(q);
for(const k of [1,4,8,16,32]) close(t["last_"+k],Math.log([...q].sort((a,b)=>b-a).slice(k).reduce((a,b)=>a+b)),1e-12);
for(const l of sizes){
  const m=fit(training(l)),net=graph(m);
  for(const tag of panels) {
    const {x,p}=panel(l,tag);
    const slim=x.map(v=>Object.fromEntries(GATE.map(k=>[k,v[k]])));
    let calls=0;
    for(const f of [0,.25,1]){
      const r=dispatch(m,slim,i=>{calls++;return x[i].last_diag;},{fraction:f});
      assert(calls===Math.floor(f*x.length),"wrong number of potential calls");
      calls=0;
      r.predictions.forEach((v,i)=>close(v,r.take[i]?p[i].potential_path:p[i].matched_top,1e-9));
    }
    const labelOnly=route(m,slim).take;
    const prefix=route(m,slim.slice(0,7)).take;
    assert(prefix.every((v,i)=>v===labelOnly[i]),"streaming depends on later rows");
    const a=net.score(slim[0]);
    net.score(slim[1]);
    close(net.score(slim[0]).topo,a.topo);
    assert(!route(m,slim,{fraction:.25,price:1e6}).take.some(Boolean));
  }
}
module.exports={passed:true};
if(require.main===module) console.log("PASS: potential, top-k, forecasts, hard caps, price and one-way graph attachment");
