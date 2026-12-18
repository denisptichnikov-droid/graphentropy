"use strict";
// Replay only from numerical data. No model loads, dependencies or network requests.
function check(ok, where) {
  if (!ok) throw Error(where);
}
function close(a,b) { check(Number.isFinite(a) && Math.abs(a-b)<1e-8, "mismatch "+a+" vs "+b); }
const sum=a=>a.reduce((x,y)=>x+y,0);
const mean=a=>sum(a)/a.length;
function median(a) {
  const x = a.slice().sort((a,b)=>a-b);
  return (x[Math.floor(x.length/2)]+x[Math.floor((x.length-1)/2)])/2;
}
function verify(data, summary) {
  const tasks=Object.values(data.tasks);
  check(Object.keys(data.tasks).join("/") === "subj/emotion/amazon_counterfactual_en", "tasks");
  const modes=["D6","D9","Full","Margin","KNN","Green"];
  const lines=[];
  for(const name of data.environment.devices){
    const live=tasks.map(t=>t.live[name]);
    const row=summary[name];
    for(const mode of modes){
      const accum=[], f1s=[];
      for(let j=0;j<tasks.length;j++) {
        const t=tasks[j], y=t.gold_fresh, c=t.split.classes.length, l=live[j];
        const [p,d]=l.outputs[mode], q=l.quality[mode];
        check(y.length===768 && p.length===y.length && d.length===y.length,"sizes");
        const counts=Array.from({length:c},()=>Array(c).fill(0));
        for(let i=0;i<y.length;i++){
          check(Number.isInteger(p[i]) && p[i]>=0 && p[i]<c && [6,9,12].includes(d[i]),"output");
          counts[y[i]][p[i]]++;
        }
        check(JSON.stringify(q.matrix)===JSON.stringify(counts),"confusion");
        const acc=mean(p.map((v,i)=>+(v===y[i])));
        const f1=mean(counts.map((r,k)=>2*r[k]/Math.max(1,sum(r)+sum(counts.map(a=>a[k])))));
        close(q.acc,acc); close(q.macro_f1,f1); close(q.mean_depth,mean(d));
        for (const [k,v] of Object.entries(q.vs||{})) {
          const ref=l.outputs[k][0];
          const delta=p.map((pi,i)=>Number(pi===y[i])-Number(ref[i]===y[i]));
          close(v.change_pp,mean(delta)*100);
          check(v.wins===delta.filter(x=>x===1).length && v.losses===delta.filter(x=>x===-1).length,"pairs");
        }
        accum.push(acc);f1s.push(f1);
      }
      const reported=row.methods[mode];
      close(mean(accum)*100,reported.accuracy_pct); close(mean(f1s)*100,reported.macro_f1_pct);
      for(const bs of ["1","32"]){
        function elapsed(key){
          return sum(live.map(l=>{
            const rec=l.times[bs][key];
            check(rec.seconds.length===data.environment.args.reps && rec.n===data.environment.args.timed &&
                  rec.seconds.every(x=>Number.isFinite(x) && x>0),"timing");
            return median(rec.seconds);
          }));
        }
        const t=elapsed(mode);
        close(t,reported.timing[bs].seconds);
        close(100*(1-t/elapsed("Full")),reported.timing[bs].saved_vs_full_pct);
        close(100*(1-t/elapsed("Margin")),reported.timing[bs].saved_vs_margin_pct);
      }
      if(row.checks[mode]){
        const lower=Math.min(...live.map(l=>l.quality[mode].vs.Full.lower95_pp));
        close(lower,row.checks[mode].min_lower95_pp);
        check((lower>-1 && reported.timing["32"].saved_vs_full_pct>=10)===row.checks[mode].primary_b32,"rule");
      }
      const amazon=live[2].quality[mode].matrix;
      const rare=amazon.map(sum).indexOf(Math.min(...amazon.map(sum)));
      lines.push({device:name,mode,acc:reported.accuracy_pct.toFixed(2),macro:reported.macro_f1_pct.toFixed(2),
        B32vsFull:reported.timing["32"].saved_vs_full_pct.toFixed(2),
        AmazonRare:amazon[rare][rare]+"/"+sum(amazon[rare])});
    }
  }
  return lines;
}
module.exports={verify};
if(require.main===module) {
  const path=require("node:path"),fs=require("node:fs");
  if(!process.argv[2])throw Error("Specify a run directory");
  const load=f=>JSON.parse(fs.readFileSync(path.join(process.argv[2],f+".json"),"utf8"));
  console.table(verify(load("measurements"),load("summary")));
  console.log("PASS independent metrics, paired counts, timings and decision rule. Bootstrap bounds read from measurements.");
}
