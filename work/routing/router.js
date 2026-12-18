"use strict";
// Node.js 18+, no dependencies. Rows use the feature names in ../integrability.
const TAIL = [1,4,8,16,32].map(k => "last_" + k);
const PATH = ["energy","shear","length","radial","norm_ratio","ln_residual"];
const GATE = [...TAIL,"final_peak","final_entropy","collision",...PATH,"vol","sd","span"];
const sum = a => a.reduce((x,y) => x+y,0);
const mean = a => sum(a)/a.length;
const abs = Math.abs;
function assert(ok,msg="check failed") { if (!ok) throw Error(msg); }
function quantile(a,p) {
  const b = [...a].sort((x,y)=>x-y), q = (b.length-1)*p, i = Math.floor(q);
  return b[i]+(q-i)*(b[Math.ceil(q)]-b[i]);
}
function dot(x,y) {
  let s=0;
  for(let j=0;j<x.length;j++) s+=x[j]*y[j];
  return s;
}
function ridge(rows,cols,target,penalty) {
  const mu=cols.map(k=>mean(rows.map(x=>x[k])));
  const sd=cols.map((k,j)=>Math.sqrt(mean(rows.map(x=>(x[k]-mu[j])**2)))||1);
  const design=x=>cols.map((k,j)=>(x[k]-mu[j])/(sd[j]<1e-12?1:sd[j]));
  const X=rows.map(design), y=rows.map(target), intercept=mean(y);
  const d=cols.length, beta=Array(d).fill(0);
  // Solve the positive definite normal equations by elimination.
  const A=cols.map((_,j)=>[...cols.map((_,k)=>sum(X.map(x=>x[j]*x[k]))+(j===k?penalty:0)),
                              sum(X.map((x,i)=>x[j]*(y[i]-intercept)))]);
  for(let j=0;j<d;j++) {
    assert(A[j][j]>0,"ridge pivot");
    for(let i=j+1;i<d;i++) {
      const t=A[i][j]/A[j][j];
      for(let k=j;k<=d;k++) A[i][k]-=t*A[j][k];
    }
  }
  for(let j=d-1;j>=0;j--) beta[j]=(A[j][d]-dot(beta,A[j]))/A[j][j];
  const fn=x=>intercept+dot(design(x),beta);
  fn.params={cols,intercept,mu,sd,beta};
  return fn;
}
const offset=x=>-x.vol-x.norm_ratio;
function experts(train) {
  const top=ridge(train,[...TAIL,...PATH],x=>x.y-offset(x),3);
  const geo=ridge(train,PATH,x=>x.y-offset(x)-x.last_diag,3);
  return {top:x=>offset(x)+top(x),geo:(x,phi)=>offset(x)+phi+geo(x),
          params:{top:top.params,geo:geo.params}};
}
function fit(train) {
  assert(train.length>=16 && train.length%8===0,"expected eight equal folds");
  const rows=[];
  const m=train.length/8;
  for(let i=0;i<train.length;i+=m) {
    const fit=experts([...train.slice(0,i),...train.slice(i+m)]);
    for(const x of train.slice(i,i+m)) {
      const c=fit.top(x),g=fit.geo(x,x.last_diag);
      rows.push({...x, risk:abs(x.y-c),gain:abs(x.y-c)-abs(x.y-g),gap:g-c});
    }
  }
  const gain=ridge(rows,GATE,x=>x.gain,10);
  const risk=ridge(rows,GATE,x=>x.risk,10);
  const gap=ridge(rows,GATE,x=>x.gap,10);
  const cut=quantile(rows.map(gain),.75);
  const model=experts(train);
  return {...model,gain,risk,gap,cut,oof:rows,params:{...model.params,gain:gain.params,risk:risk.params,gap:gap.params,cut}};
}
function best(scores,k) {
  assert(Number.isInteger(k) && k>=0 && k<=scores.length && scores.every(Number.isFinite),"bad scores or budget");
  const indices=scores.map((_,i)=>i).sort((a,b)=>scores[b]-scores[a]);
  const mask=Array(scores.length).fill(false);
  for (const i of indices.slice(0,k)) mask[i]=true;
  return mask;
}
// Streaming route with an optional price in units of absolute error per extra call.
// Batch mode has a hard capacity. With a price, idle capacity is allowed.
function route(model,rows,{fraction=null,price=null}={}) {
  assert(price===null || (Number.isFinite(price)&&price>=0),"invalid price");
  assert(fraction===null || (Number.isFinite(fraction)&&fraction>=0&&fraction<=1),"invalid budget");
  const scores=rows.map(model.gain);
  assert(scores.every(Number.isFinite),"invalid gate inputs");
  const take=fraction===null ? scores.map(z=>z>(price??model.cut)) :
    best(scores,Math.floor(fraction*rows.length)).map((on,i)=>on&&(price===null||scores[i]>price));
  return {scores,take};
}
function dispatch(model,rows,geometry,options) {
  const {scores,take}=route(model,rows,options);
  const predictions=rows.map((x,i)=>take[i]?model.geo(x,geometry(i,x)):model.top(x));
  assert(predictions.every(Number.isFinite),"invalid prediction");
  return {predictions,scores,take};
}
module.exports={GATE,assert,abs,mean,sum,quantile,fit,best,route,dispatch};
