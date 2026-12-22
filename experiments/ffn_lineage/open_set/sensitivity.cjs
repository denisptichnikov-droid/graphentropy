'use strict';
// Post hoc sensitivity to the calibration families. Test queries never set thresholds.
const fs=require('node:fs'),path=require('node:path');
const {rng,arr}=require('./model.cjs');
const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',k+'.json'),'utf8'));
function sensitivity(gs,control,rounds=5000){
 const calibration=gs.slice(0,12),test=gs.slice(12);
 const names=['volume_four','fused',...(control?[control]:[])];
 const r=rng(731496);
 // The maximum of two .975 quantiles is one of finitely many negative scores.
 // Precompute the test counts at these possible cuts to avoid repeated scoring.
 function prep(k){
   const scores=(g,tag)=>g.rows.filter(q=>q.tag===tag).map(q=>q.out[k][1]);
   const values=['absent','reset'].map(t=>calibration.map(g=>scores(g,t)));
   const neg=[...new Set(values.flat(2))];
   const totals=new Map(neg.map(t=>{
     let correct=0,absent=0,reset=0;
     for(let g of test)for(let q of g.rows){
       const [p,v]=q.out[k];
       if(v<=t)continue;
       if(q.tag==='seen')correct+=+(p===q.source);
       else if(q.tag==='absent')absent++;
       else reset++
     }
     return [t,[correct/192,absent/192,reset/96]]
   }));
   return ix=>{
     const h=Math.max(...values.map(b=>{
       let a=ix.flatMap(i=>b[i]).sort((a,b)=>a-b);
       return a[Math.ceil(.975*a.length)-1]
     }));
     return totals.get(h)
   }
 }
 const rules=names.map(prep);
 const draws=arr(rounds,()=>{
    const ix=arr(12,()=>Math.floor(12*r()));
    return rules.map(f=>f(ix))
 });
 function summary(v){
   const sorted=v.slice().sort((x,y)=>x-y);
   return [.025,.5,.975].map(p=>sorted[Math.ceil(p*v.length)-1])
 }
 const out={};
 names.forEach((k,i)=>{
   let a=draws.map(x=>x[i]);
   const count=a.filter(([c,f,r])=>c>=.8&&f<=.05&&r<=.05).length;
   out[k]={correct:summary(a.map(v=>v[0])),absent:summary(a.map(v=>v[1])),
     reset:summary(a.map(v=>v[2])),fractionWithinOperatingLimits:count/rounds,
     gainOfFused:summary(draws.map(x=>x[1][0]-x[i][0]))}
 });
 return out
}
module.exports={sensitivity};
if(require.main===module){
 const second=read('transfer'),control=read('replication').transfer.matchedBaseline;
 console.log(JSON.stringify({initial:sensitivity(read('quartets'),null),transfer:sensitivity(second,control)}))
}
