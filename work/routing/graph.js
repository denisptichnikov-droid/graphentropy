"use strict";
const {GATE,assert,sum,mean}=require("./router");
const K=8,ALPHA=.7;
function normalize(v) {
  const total=sum(v);
  assert(total>0 && Number.isFinite(total),"invalid weights");
  return v.map(w=>w/total);
}
function weighted(indices,w,y) {
  let z=0;
  for(let i=0;i<indices.length;i++) z+=w[i]*y[indices[i]];
  return z;
}
function shared(a,b) {
  let s=0;
  for(const j of a) if(b.includes(j)) s++;
  return s;
}
function smooth(edges,values,field) {
  let u=values.slice();
  for(let t=0;t<200;t++) {
    const v=edges.map(({ids,...e},i)=>(1-ALPHA)*values[i]+ALPHA*weighted(ids,e[field],u));
    if(v.every((x,i)=>Math.abs(x-u[i])<1e-12)) return v;
    u=v;
  }
  throw Error("diffusion did not converge");
}
function graph(model) {
  const {mu,sd}=model.params.gain;
  const z=x=>GATE.map((k,j)=>(x[k]-mu[j])/(sd[j]<1e-12?1:sd[j]));
  const points=model.oof.map(z),y=model.oof.map(x=>x.gain);
  function d2(x,j) {
    let a=0;
    for(let k=0;k<x.length;k++) a+=(x[k]-points[j][k])**2;
    return a;
  }
  function nearest(x,omit=-1) {
    const ds=points.map((_,j)=>j===omit?Infinity:d2(x,j));
    const ids=points.map((_,j)=>j).sort((a,b)=>ds[a]-ds[b]).slice(0,K);
    return {ids,r:Math.max(1e-10,Math.sqrt(ds[ids[K-1]]))};
  }
  const knn=points.map((x,i)=>nearest(x,i));
  const links=knn.map(({ids})=>new Set(ids));
  knn.forEach(({ids},i)=>ids.forEach(j=>links[j].add(i)));
  function weights(x,local,ids) {
    // Overlap is between the original directed k-neighbor sets.
    const ds=ids.map(j=>d2(x,j)/(local.r*knn[j].r));
    const least=Math.min(...ds);
    const kernel=ds.map(v=>Math.exp(least-v));
    const overlap=ids.map(j=>shared(local.ids,knn[j].ids));
    return {ids,plain:normalize(kernel),tri:normalize(kernel.map((w,j)=>w*(1+overlap[j])))};
  }
  const edges=points.map((x,i)=>weights(x,knn[i],[...links[i]]));
  const smooth0=smooth(edges,y,"plain"),smoothT=smooth(edges,y,"tri");
  function score(row) {
    const x=z(row), local=nearest(x);
    const {ids,plain,tri}=weights(x,local,local.ids);
    const topo=weighted(ids,tri,smoothT);
    return {knn:weighted(ids,plain,y),overlap:weighted(ids,tri,y),
            diffusion:weighted(ids,plain,smooth0),topo,
            blend:(model.gain(row)+topo)/2};
  }
  const edgeCount=sum(links.map(s=>s.size))/2;
  let triangles=0;
  links.forEach((s,i)=>{for(const j of s) if(j>i)
    for(const k of s) if(k>j&&links[j].has(k)) triangles++;});
  const center=mean(y);
  const localProduct=edges.map(({ids,plain},i)=>(y[i]-center)*(weighted(ids,plain,y)-center));
  const variance=mean(y.map(u=>(u-center)**2));
  return {score,summary:{nodes:points.length,edgeCount,triangles,
          moran:variance>0?mean(localProduct)/variance:null}};
}
module.exports={graph};
