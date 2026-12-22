'use strict';
// Post hoc diagnostic only. OpenAUC (Wang et al. 2022), half credit for ties.
// Exclude pairs from the same donor group as an additional robustness check.
const fs=require('node:fs'),path=require('node:path');
const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',k+'.json'),'utf8'));
const single=Array.from({length:6},(_,i)=>read('queries_'+i)).flat(),multi=read('quartets');
function area(groups,k,tag){
  const n=groups.length,all=[];
  for(const g of groups){
    const hits=g.rows.filter(q=>q.tag==='seen'&&q.out[k][0]===q.source).map(q=>q.out[k][1]);
    const d=[];
    for(const other of groups){
      const neg=other.rows.filter(q=>q.tag===tag).map(q=>q.out[k][1]);
      let count=0;
      for(let x of hits)for(let y of neg)count+=x>y?1:x===y?.5:0;
      d.push(count/(8*neg.length));
    }
    all.push(d)
  }
  let sum=0,diag=0;
  for(let i=0;i<n;i++)for(let j=0;j<n;j++){
    sum+=all[i][j];if(i===j)diag+=all[i][j]
  }
  // The delete-one-group jackknife removes both the positive and negative side.
  const jk=groups.map((_,i)=>{
    let a=sum+all[i][i];
    for(let j=0;j<n;j++)a-=all[i][j]+all[j][i];
    return a/(n-1)**2
  });
  return {value:sum/n**2,across:(sum-diag)/(n*(n-1)),within:diag/n,jk}
}
function report(groups,focus){
  const n=groups.length;
  if(n!==24)throw Error('wrong sample count');
  return Object.fromEntries(['absent','reset'].map(tag=>{
    const ref=area(groups,focus,tag);
    return [tag,Object.fromEntries(Object.keys(groups[0].rows[0].out).map(k=>{
      const {value,across,within,jk}=area(groups,k,tag);
      const delta=ref.value-value,t=ref.jk.map((a,i)=>a-jk[i]),avg=t.reduce((a,b)=>a+b)/n;
      const se=Math.sqrt((n-1)/n*t.reduce((s,v)=>s+(v-avg)**2,0));
      return [k,{value,across,within,delta,lo:delta-2.068658*se,hi:delta+2.068658*se}]
    }))]
  }))
}
module.exports={report};
if(require.main===module)console.log(JSON.stringify({split:report(single.slice(24,48),'volume_rank'),
  fixed:report(single.slice(48,72),'volume_rank'),quartet:report(multi.slice(12),'volume_four')}));
