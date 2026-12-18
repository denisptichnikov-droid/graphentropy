"use strict";
// This benchmark covers the probe on summary features only.
const {mean,quantile}=require("../routing/router");
const {read}=require("../routing/data");
const {map,trans,dot,targets}=require("./pilot");
function run(){
  const train=read("routing/gpt2.csv").filter(x=>x.id<256).sort((a,b)=>a.id-b.id);
  const Y=targets.map(k=>train.map(x=>x[k]));
  let checksum=0;
  function fit(columns){
    let z=0;
    for(const t of Y){
      const m=mean(t),c=t.map(v=>v-m);
      const beta=columns.map(x=>dot(x,c)/(t.length+3));
      z+=dot(beta,beta);
    }
    checksum+=z;
  }
  const names=["pca","smooth"];
  const cached=Object.fromEntries(names.map(k=>[k,trans(train.map(map(train,k)))]));
  const stats={};
  const full=key=>fit(trans(train.map(map(train,key))));
  for(let i=0;i<5;i++) for(const key of names) full(key);
  for(const [stage,n] of [["basis_and_fit",12],["fit_only",1500]]){
    const times={pca:[],smooth:[]};
    for(let i=0;i<11;i++) for(const key of (i%2?names:[...names].reverse())){
      const t=Date.now();
      if(stage==="fit_only") for(let j=0;j<n;j++)fit(cached[key]);
      else for(let j=0;j<n;j++) full(key);
      times[key].push((Date.now()-t)/n);
    }
    stats[stage]={repetitions:n,ms:times,medians:names.map(k=>quantile(times[k],.5))};
  }
  return {stats,checksum};
}
module.exports={run};
if(require.main===module)require("fs").writeFileSync(require("path").join(__dirname,"pilot_timing.json"),JSON.stringify(run(),null,2)+"\n");
