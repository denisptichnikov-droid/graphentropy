"use strict";
const {assert}=require("./router");
const fs=require("fs"),path=require("path");
function read(name) {
  const csv=fs.readFileSync(path.join(__dirname,"..",name),"utf8").trim().split(/\r?\n/);
  const fields=csv.shift().split(",");
  return csv.map(line=>{
    const d=line.split(",").map(Number);
    assert(d.length===fields.length&&d.every(Number.isFinite),name);
    return Object.fromEntries(fields.map((k,j)=>[k,d[j]]));
  });
}
function training(label) {
  const x=read("integrability/X_"+label+"_train.csv");
  const y=read("propagate/response_mid"+label.slice(0,-1)+".csv");
  if(label==="42M") y.push(...read("propagate/clean_outcomes.csv"));
  assert(x.length===y.length);
  return x.map((a,i)=>{
    assert(a.id===y[i].id&&a.id===48+i,"training join");
    return {...a,y:y[i].small};
  });
}
function panel(label,kind) {
  const [x,p,y]=["X","P","Y"].map(k=>read("integrability/"+k+"_"+label+"_"+kind+".csv"));
  assert(x.length===p.length && p.length===y.length);
  for(let i=0;i<x.length;i++){
    for(const d of [x,p,y]) assert(d[i].id===i && d[i].source===x[i].source,"test join");
    assert(Math.abs(x[i].vol-y[i].v0)<1e-8);
  }
  return {x,p,y};
}
module.exports={read,training,panel};
