"use strict";
// Replay with Node.js, using only task labels, predictions and measured times.
const sum=a=>a.reduce((x,y)=>x+y,0);
const mean=a=>sum(a)/a.length;
const q=(v,p)=>{
  const a=v.slice().sort((x,y)=>x-y),i=(a.length-1)*p;
  return a[Math.floor(i)]*(1-i%1)+a[Math.ceil(i)]*(i%1);
};
const median=v=>q(v,.5);
function check(ok,why){if(!ok)throw Error(why);}
function rows(a){return Array.isArray(a)?a:[a];}
function compare(x,seed) {
  // x_i is the paired change in correctness, averaged over any fixed fitted seeds.
  const n=x.length,sample=new Array(5000);
  for(let b=0;b<sample.length;b++){
    let total=0;
    for(let i=0;i<n;i++) {
      seed=(Math.imul(seed,1664525)+1013904223)>>>0;
      total+=x[Math.floor(seed*n/4294967296)];
    }
    sample[b]=100*total/n;
  }
  return {change_pp:100*mean(x),lower95:q(sample,.05),interval:[q(sample,.025),q(sample,.975)]};
}
function analyze(run){
  const ds=run.meta.data;
  const keys=Object.keys(ds);
  check(keys.join("/")=="sst2/ag_news/subj/emotion/amazon_counterfactual_en","task order");
  const targets=keys.slice(2);
  const base=sum(keys.map(k=>ds[k].encode_s+ds[k].extract_s));
  const result={common_seconds:base,methods:{},tests:{}};
  const correct={};
  for(const [name,data] of Object.entries(run)) {
    if(name==="meta") continue;
    const time=median(data.seconds);
    const tasks={};
    correct[name]={};
    for(const k of keys) {
      const actual=ds[k].gold,records=rows(data.tasks[k]);
      check(actual.length===sum(ds[k].counts[2]),"test size");
      for(const row of records){
        check(row.pred.length===actual.length,"n");
        const hit=[...row.pred].map((p,i)=>Number(p===actual[i]));
        check(Math.abs(row.acc-mean(hit))<1e-10,"acc mismatch");
        const labels=[...new Set(actual)];
        const f1=mean(labels.map(c=>{
          let pos=0,est=0,tp=0;
          for(let i=0;i<actual.length;i++){
            pos+=Number(actual[i]===c);
            est+=Number(row.pred[i]===c);
            tp+=Number(row.pred[i]===c&&actual[i]===c);
          }
          return 2*tp/(pos+est);
        }));
        check(Math.abs(f1-row.macroF1)<1e-9,"f1 mismatch");
      }
      correct[name][k]=[...actual].map((c,i)=>mean(records.map(r=>Number(r.pred[i]===c))));
      tasks[k]={accuracy:mean(records.map(r=>r.acc)),macroF1:mean(records.map(r=>r.macroF1)),
        seed_accuracy:records.map(r=>r.acc),params:records[0].params,
        fit_ms:median(data.costs[k].map(a=>Array.isArray(a)?sum(a):a))*1000};
    }
    result.methods[name]={tasks,transfer:mean(targets.map(t=>tasks[t].accuracy)),
       sources:mean(keys.slice(0,2).map(t=>tasks[t].accuracy)),
       transfer_f1:mean(targets.map(t=>tasks[t].macroF1)),setup_ms:data.setup?median(data.setup)*1000:0,
       warm_transfer_ms:median(data.seconds.map((_,i)=>sum(targets.map(k=>{
          const a=data.costs[k][i];return Array.isArray(a)?sum(a):a;
       }))))*1000,
       fit_ms:time*1000,time_q25_q75_ms:[q(data.seconds,.25)*1000,q(data.seconds,.75)*1000],
       total_s:time+base};
  }
  for(const ref of ["P64","LoRA","FastP64","Full","LocalG64","Rewire64"]){
    const tasks={};
    for(let j=0;j<keys.length;j++){
      const k=keys[j];
      const da=correct.G64[k].map((v,i)=>v-correct[ref][k][i]);
      tasks[k]=compare(da,20261218+j);
    }
    const a=result.methods.G64,b=result.methods[ref];
    result.tests[ref]={tasks,noninferior:targets.every(k=>tasks[k].lower95> -1),
      fit_saved_pct:100*(1-a.fit_ms/b.fit_ms),
      total_saved_pct:100*(1-a.total_s/b.total_s),
      warm_saved_pct:100*(1-a.warm_transfer_ms/b.warm_transfer_ms)};
  }
  const both=[result.tests.P64,result.tests.LoRA];
  result.pass_fit=both.every(t=>t.noninferior&&t.fit_saved_pct>=10);
  result.pass_total=both.every(t=>t.noninferior&&t.total_saved_pct>=10);
  return result;
}
module.exports={analyze,compare};
if(require.main===module){
  const fs=require("fs"),path=require("path");
  const data=JSON.parse(fs.readFileSync(path.join(__dirname,"measurements.json"),"utf8"));
  const summary=analyze(data);
  fs.writeFileSync(path.join(__dirname,"summary.json"),JSON.stringify(summary,null,2)+"\n");
  console.table(Object.fromEntries(Object.entries(summary.methods).map(([k,v])=>[k,{
    acc:v.transfer,macroF1:v.transfer_f1,fit_ms:v.fit_ms,total_s:v.total_s
  }])));
  console.log("Fit test",summary.pass_fit,"Total test",summary.pass_total);
}
