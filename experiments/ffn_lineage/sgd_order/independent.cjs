'use strict';
// Separate decoder, with independent Householder elimination for distance to a span.
// Neural forward/backward pass, datasets and measurement map come from engine.cjs.
const m=require('./engine.cjs');
function householderDistance(X,x){
 let A=X.concat([x]).map(a=>Float64Array.from(a)),row=0;
 for(let j=0;j<X.length&&row<x.length;j++){
    const u=A[j].slice(row);
    let z=Math.sqrt(u.reduce((s,v)=>s+v*v,0));
    if(z<1e-10*Math.max(1,m.norm(A[j])))continue;
    u[0]+=(u[0]>=0?z:-z);
    const v=2/u.reduce((s,t)=>s+t*t,0);
    for(let i=j+1;i<A.length;i++){
      let d=0;for(let h=0;h<u.length;h++)d+=A[i][h+row]*u[h];
      for(let h=0;h<u.length;h++)A[i][h+row]-=v*d*u[h]
    }
    row++
 }
 return m.norm(A[X.length].slice(row))
}
function solver(start,step,X,observe,last){
 let ids=Array.from({length:12},(_,i)=>i),out=[],w=start,calls=0;
 let maxResidual=0,minSecond=Infinity;
 function options(){
    let ans=[];
    for(const i of ids){
       const wi=step(w,i);calls++;
       if(out.length){ans.push([[i],wi]);continue}
       for(const j of ids)if(i!==j){ans.push([[i,j],step(wi,j)]);calls++}
    }
    return ans
 }
 while(ids.length){
    let table=options().map(([path,u])=>{
      let keep=ids.filter(i=>!path.includes(i)),r=observe(u).map((v,i)=>v-last[i]);
      return {path,u,keep,d:householderDistance(keep.flatMap(i=>X[i]),r)}
    });
    table.sort((a,b)=>a.d-b.d);
    if(!(table[0].d<=1e-9)||table.length>1&&table[1].d<=1e-9)throw Error('not unique');
    if(table.length>1)minSecond=Math.min(minSecond,table[1].d);
    maxResidual=Math.max(maxResidual,table[0].d);
    w=table[0].u;ids=table[0].keep;out.push(...table[0].path);
 }
 return {out,calls,minSecond,maxResidual}
}
function verify(data,record){
 const {key,p,lr}=record,c=m.sample(data,key,12,2,4,lr,0),obs=m.observeCase(c,22);
 const truth=c.simulate(p),last=obs.measure(truth.w)[0];
 // Rebuild the network independently of the model used to generate observations.
 const fresh=m.sample(data,key,12,2,4,lr,0);
 const a=solver(fresh.origin.w,(w,i)=>fresh.step({w},i).w,obs.X,w=>obs.measure(w)[0],last);
 if(a.out.join()!==p.join()||a.out.join()!==record.test.order.join()||a.calls!==199)throw Error('order mismatch');
 return {key,...a}
}
async function run(opts){
 const data=await require('./run.cjs').input(opts);
 const records=require('./data/cases.json').filter(x=>x.key<320);
 const rows=records.map(x=>verify(data,x));
 return {n:rows.length,maxResidual:Math.max(...rows.map(x=>x.maxResidual)),minSecond:Math.min(...rows.map(x=>x.minSecond)),rows}
}
module.exports={verify,run};
if(require.main===module)run(process.argv.slice(2)).then(r=>console.log(JSON.stringify(r))).catch(e=>{console.error(e);process.exitCode=1});
