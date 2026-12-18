"use strict";
// Independent audit, using saved scores and predictions only. No packages.
function ok(v,s){if(!v)throw Error(s)}
function eq(a,b){ok(Number.isFinite(a)&&Math.abs(a-b)<1e-8,"mismatch: "+a+" vs "+b)}
const sum = a=>a.reduce((s,x)=>s+x,0);
const mean = a=>sum(a)/a.length;
function audit(data, summary) {
  const rows=[];
  const names=Object.keys(data.tasks);
  ok(names.join("/") === "subj/emotion/amazon_counterfactual_en","task order");
  for(const [sid,s] of ["fresh","previous"].entries()){
    const mse=[];
    for(const task of names){
      const t=data.tasks[task], part=t[s], y=part.truth;
      const n=y.length, C=t.meta.classes.length, begin=256+sid*n;
      const p=part.at9_quota.policies;
      ok(n===768 && t.folds.length===384 && t.sensitivity.length===4,"split sizes");
      const at=(d,i)=>p[d===6?"D6":d===9?"D9":"Full"].prediction[i];
      const ix=y.map((_,i)=>i);
      const rank=(ids,j,m)=>ids.slice().sort((i,k)=>{
        const v=t.scores[j][m];
        return v[begin+i]-v[begin+k]||i-k;
      }).slice(0,230);
      const at6=new Set(rank(ix,0,"Margin"));
      const remaining=ix.filter(i=>!at6.has(i));
      for(const [m,r] of Object.entries(p)){
        const counts=Array.from({length:C},()=>Array(C).fill(0));
        const constant=({Full:12,D6:6,D9:9})[m];
        const at9=constant?null:new Set(rank(remaining,1,m));
        for(const i of ix){
          const d=constant||(at6.has(i)?6:at9.has(i)?9:12);
          ok(r.depth[i]===d && r.prediction[i]===at(d,i),"router mismatch "+task+" "+m+" "+i);
          counts[y[i]][r.prediction[i]]++;
        }
        ok(JSON.stringify(counts)===JSON.stringify(r.matrix),"confusion");
        eq(r.accuracy_pct,mean(ix.map(i=>Number(y[i]===r.prediction[i])))*100);
        eq(r.macro_f1_pct,100*mean(counts.map((row,k)=>2*row[k]/Math.max(1,sum(row)+sum(counts.map(v=>v[k]))))));
        eq(r.mean_depth,mean(r.depth));
      }
      const loss=m=>mean(remaining.map(i=>{
        const target=Number(y[i]===at(12,i))-Number(y[i]===at(9,i));
        return (target-t.scores[1][m][begin+i])**2;
      }));
      for(const m of ["Geo","LocalKNN"])eq(loss(m),part.diagnostics.survivors9.scores[m].mse);
      mse.push(loss("Geo")-loss("LocalKNN"));
      const gap=p.Geo.accuracy_pct-p.LocalKNN.accuracy_pct;
      eq(gap,summary[s].at9_quota.per_task[task]["Geo-LocalKNN"].change_pp);
      rows.push({s,task,"Geo minus LocalKNN (pp)":gap.toFixed(3),"MSE delta":mse[mse.length-1].toFixed(6)});
    }
    eq(mean(mse),summary[s].mse_geo_minus_local_knn.mean);
    for(const [m,r] of Object.entries(summary[s].at9_quota.means))
      for(const k of ["accuracy_pct","macro_f1_pct","mean_depth"])
        eq(r[k],mean(names.map(t=>data.tasks[t][s].at9_quota.policies[m][k])));
  }
  return rows;
}
module.exports={audit};
if(require.main===module){
  const fs=require("node:fs"),path=require("node:path");
  if(!process.argv[2])throw Error("Supply run folder");
  const read=f=>JSON.parse(fs.readFileSync(path.join(process.argv[2],f+".json"),"utf8"));
  console.table(audit(read("details"),read("summary")));
  console.log("PASS primary quota routing, labels, confusion matrices, accuracy, macro-F1 and value error");
}
