'use strict';
// Extra descriptive audit. No threshold selected from held-out data.
const fs=require('node:fs'),path=require('node:path');
const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',k+'.json'),'utf8'));
const single=Array.from({length:6},(_,i)=>read('queries_'+i)).flat();
const multi=read('quartets'),summary=read('summary');
function compare(cal,test,ref,focus){
  const methods=Object.keys(cal[0].rows[0].out);
  const c=cal.flatMap(g=>g.rows);
  const cuts={},results={};
  function quantile(name,tag){
    const sorted=c.filter(x=>x.tag===tag).map(x=>x.out[name][1]).sort((a,b)=>b-a);
    return sorted[Math.floor(sorted.length/40)]
  }
  for(const name of methods){
    let h=Math.max(quantile(name,'absent'),quantile(name,'reset'));
    if(ref.h[name]!==h)throw Error('threshold '+name);
    cuts[name]=h
  }
  function count(groups,k){
    let z={top:0,correct:0,wrong:0,absent:0,reset:0,paired:0};
    for(let g of groups){
      const neg=new Set(g.rows.filter(q=>q.tag==='absent'&&q.out[k][1]>cuts[k]).map(q=>q.h));
      for(const row of g.rows){
        let [a,v]=row.out[k],hit=a===row.source;
        if(row.tag==='seen')z.top+=+hit;
        if(v<=cuts[k])continue;
        if(row.tag==='seen'){
          if(!hit)z.wrong++;
          else {z.correct++;z.paired+=+(!neg.has(row.h))}
        }else z[row.tag]++
      }
    }
    return z
  }
  const tally=(groups,k)=>count(groups,k).correct;
  function paired(k){
    const d=test.map(g=>tally([g],focus)-tally([g],k));
    let freq=new Map([[0,1]]),obs=d.reduce((a,b)=>a+b,0);
    for(let x of d){
      let tmp=new Map();
      for(let [q,f] of freq)for(let y of [q+x,q-x])tmp.set(y,(tmp.get(y)||0)+f);
      freq=tmp
    }
    let p=0;for(let [z,f] of freq)if(Math.abs(z)>=Math.abs(obs))p+=f;
    return {gain:obs/(test.length*8),diffs:d,wins:d.filter(x=>x>0).length,
      losses:d.filter(x=>x<0).length,pSignFlip:p/2**d.length}
  }
  for(let k of methods){
    let z=count(test,k);
    if(Object.keys(z).some(a=>ref.metrics[k][a]!==z[a]))throw Error('counts '+k);
    const cells=[0,1,2,3].map(i=>count(test.filter(g=>g.key%4===i),k));
    const sources=['iris','wine','seeds'].map(i=>count(test.filter(g=>g.parent===i),k));
    results[k]={...z,cells,sources,compare:paired(k)}
  }
  function info(gs){
    const models=gs.flatMap(g=>g.stats),mean=a=>a.reduce((x,v)=>x+v,0)/a.length;
    return {networks:models.length,meanTestAccuracy:mean(models.map(x=>x.ok/x.n)),
      probes:gs.reduce((s,v)=>s+v.probes,0),failed:gs.reduce((s,v)=>s+v.counts,0),
      incomplete:gs.flatMap(g=>g.rows).filter(x=>x.layers!==undefined&&x.layers!==8).length}
  }
  return {cal:info(cal),test:info(test),focus,results}
}
const output={split:compare(single.slice(4,24),single.slice(24,48),summary.single.split,'volume_rank'),
  fixed:compare(single.slice(4,24),single.slice(48,72),summary.single.fixed,'volume_rank'),
  quartet:compare(multi.slice(0,12),multi.slice(12),summary.bundle,'volume_four')};
console.log(JSON.stringify(output));
