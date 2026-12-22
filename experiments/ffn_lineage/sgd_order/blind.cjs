'use strict';
const {arr,vec,basis,dot,norm,plus,perm,residualNorm,rng,sample}=require('./engine.cjs');
function project(P){
 const r=rng(282916);
 const A=basis(arr(22,()=>Float64Array.from(arr(P,()=>2*r()-1))),P);
 if(A.length!==22)throw Error('projection');
 return A
}
function experiment(data,key){
 const eta=((key>>4)%2)?.01:.003;
 const c=sample(data,key,12,2,4,eta,0),{N,D,P}=c,A=project(P);
 const row=w=>Float64Array.from(arr(P,i=>w[(N+i)*D]));
 const projectVector=x=>Float64Array.from(A,u=>dot(u,x));
 const measure=w=>projectVector(row(w));
 const initial=c.initial([]).w.map(Math.fround);
 function update(w,i){
   let a=c.step({w,v:vec(w.length)},i).w;
   if(!a.every(Number.isFinite))throw Error('bad network');
   let inBox=row(a).every(x=>Math.abs(x)<=.5);
   return {w:a.map(Math.fround),inBox}
 }
 function advance(w,p){
   let valid=true;
   for(let id of p){const s=update(w,id);w=s.w;valid=valid&&s.inBox}
   return {w,valid}
 }
 function prep(q){return advance(initial,q.map(i=>i+12)).w}
 const X=c.inputs.map(b=>b.map(projectVector));
 return {P,measure,X,update,prep,advance}
}
function same(x,y){return x.length===y.length&&x.every((z,i)=>Object.is(z,y[i]))}
function search({P,measure,X,update},start,target,limit=2000){
 const ids=arr(X.length,i=>i),solutions=[],memo=new Map();
 let calls=0,capped=false,first=0,greedy=false,branches=0;
 function stage(w,p,left,onGreedy){
   if(!left.length){
     if(same(measure(w).map(Math.fround),target)){
        solutions.push(p);
        if(onGreedy)greedy=true
     }
     return
   }
   const k=Math.max(1,left.length-Math.ceil(target.length/2)+1),next=[];
   const tol=(left.length-k)*Math.sqrt(P)*2**(-26)+norm(target)*1.01*2**(-24)+1e-10;
   function tryPrefix(s,cur,rem){
     if(capped)return;
     if(cur.length<k){
       for(let id of rem){
         if(calls===limit){capped=true;return}
         const step=update(s,id);calls++;
         if(step.inBox)tryPrefix(step.w,cur.concat(id),rem.filter(j=>j!==id));
         if(capped)return
       }
       return
     }
     const code=rem.join(',');
     if(!memo.has(code))memo.set(code,basis(rem.flatMap(j=>X[j]),target.length));
     const z=residualNorm(plus(measure(s),target,-1),memo.get(code));
     if(z<=tol)next.push({s,cur,rem,z})
   }
   tryPrefix(w,[],left);
   if(!p.length)first=next.length;
   if(next.length>1)branches++;
   next.sort((a,b)=>a.z-b.z);
   for(let i=0;i<next.length&&!capped;i++){
     const n=next[i];stage(n.s,p.concat(n.cur),n.rem,onGreedy&&i===0)
   }
 }
 stage(start,[],ids,true);
 return {solutions,calls,capped,greedy,branches,first}
}
function generate(){
 const rng=Math.random,a=[];
 while(a.length<5){
   const q=perm(4,rng);
   if(!a.some(p=>same(p,q)))a.push(q)
 }
 return {warm:a,slot:Math.floor(4*rng()),p:perm(12,rng)}
}
function test(data,key,draw){
 const {warm,slot,p}=draw;
 const hidden=experiment(data,key),donor=hidden.prep(warm[slot]),actual=hidden.advance(donor,p);
 const observed=hidden.measure(actual.w).map(Math.fround);
 const {P,measure,X,update,prep,advance}=experiment(data,key);
 const starts=warm.map(prep);
 const trials=starts.map(w=>search({P,measure,X,update},w,observed));
 const near=starts.slice(0,4).map(w=>norm(plus(measure(w),observed,-1)));
 const replay=trials[slot].solutions.filter(q=>same(q,p)).some(q=>same(advance(starts[slot],q).w,actual.w));
 return {key,valid:actual.valid,draw,near,trials,replay}
}
function panel(rows,indices){
 let used=indices.map(i=>rows[i]),cost=used.reduce((z,r)=>z+r.calls,0);
 const hit=indices.flatMap(i=>rows[i].solutions.map(p=>({i,p})));
 const status=used.some(x=>x.capped)?'budget':hit.length===0?'reject':hit.length===1?'unique':'ambiguous';
 return {status,hit,cost}
}
function stats(cases){
 let correct=0,falseYes=0,falseNo=0,rejected=0,closest=0,greedy=0,okBox=0,meanCost=0,maxCost=0,branches=0,firsts=0;
 const types={present:{},missing:{}},strata=arr(16,()=>0);
 for(let c of cases){
   const {slot,p,warm}=c.draw;
   if(new Set(warm.map(x=>x.join(','))).size!==5||warm.some(x=>x.slice().sort().join()!=='0,1,2,3')||
     p.slice().sort((x,y)=>x-y).join()!==arr(12,i=>i).join())throw Error('invalid challenge');
   const pos=panel(c.trials,[0,1,2,3]),neg=panel(c.trials,[0,1,2,3].map(i=>i===slot?4:i));
   const ok=pos.status==='unique'&&pos.hit[0].i===slot&&same(pos.hit[0].p,p)&&c.replay&&c.valid;
   correct+=+ok;strata[c.key%16]+=+ok;
   falseYes+=+(pos.status==='unique'&&!ok);falseNo+=+(neg.status==='unique');
   rejected+=+(neg.status==='reject');closest+=+(c.near.indexOf(Math.min(...c.near))===slot);
   greedy+=+(ok&&c.trials[slot].greedy);okBox+=+c.valid;
   meanCost+=pos.cost;maxCost=Math.max(maxCost,pos.cost);
   branches+=+(c.trials[slot].branches>0);firsts+=+(c.trials[slot].first>1);
   for(let [k,x] of [['present',pos],['missing',neg]])types[k][x.status]=(types[k][x.status]||0)+1;
 }
 const col=[1,1+2**(-23)].map(x=>Math.fround(x-.5*(x-3)));
 if(!same(col,[2,2]))throw Error('counterexample');
 return {n:cases.length,correct,falseYes,falseNo,rejected,types,closest,greedy,okBox,meanCost:meanCost/cases.length,maxCost,branches,firsts,strata,col,pass:cases.length===64&&correct>=61&&!falseYes&&!falseNo&&rejected>=61}
}
module.exports={generate,test,stats};

async function run(opts){
 const fs=require('node:fs'),path=require('node:path');
 const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',k+'.json'),'utf8'));
 const saved=read('blind');
 if(!opts.length||opts.includes('--verify')){
   const r=stats(saved);
   if(JSON.stringify(r)!==JSON.stringify(read('blind_summary'))||saved.some((x,i)=>x.key!==640+i))throw Error('blind summary mismatch');
   return r
 }
 const data=await require('./run.cjs').input(opts);
 let k=opts.find(o=>o.startsWith('--key='));
 if(k){
   let i=Number(k.slice(6))-640;
   return test(data,saved[i].key,saved[i].draw)
 }
 if(!opts.includes('--all')&&!opts.includes('--fresh'))throw Error('Use --verify, --key=640, --all, or --fresh');
 const rows=saved.map(x=>test(data,x.key,opts.includes('--fresh')?generate():x.draw));
 return {summary:stats(rows),rows}
}
module.exports.run=run;
if(require.main===module)run(process.argv.slice(2)).then(r=>console.log(JSON.stringify(r))).catch(e=>{console.error(e);process.exitCode=1});
