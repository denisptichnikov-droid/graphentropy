"use strict";
// Exact weighted spectral potential for eight transverse directions.
const {assert}=require("./router");
function potential(q,d) {
  const e=new Float64Array(10),f=new Float64Array(10);
  e[0]=1;
  for(let i=0;i<q.length;i++) {
    const p=q[i],w=p*d[i];
    for(let s=9;s>=1;s--) {
      f[s]+=w*f[s-1]+p*e[s];
      e[s]+=w*e[s-1];
    }
    f[0]+=p;
  }
  assert(f[9]>0 && f[1]>0,"too few outcomes");
  return (Math.log(f[9])-Math.log(f[1]))/16;
}
function cheap(q) {
  // A min heap retains the highest 32 values. Sum the remaining mass directly.
  const h=new Float64Array(32);
  let tail=0,entropy=0,col=0;
  for(let j=0;j<q.length;j++) {
    const p=q[j];
    if(p>0) entropy-=p*Math.log(p);
    col+=p*p;
    if(p<=h[0]) {tail+=p;continue;}
    tail+=h[0];
    let i=0;
    while(2*i+1<32){
      let t=2*i+1;
      if(t<31&&h[t+1]<h[t]) t++;
      if(h[t]>=p) break;
      h[i]=h[t];
      i=t;
    }
    h[i]=p;
  }
  h.sort();
  const r={last_32:Math.log(tail),final_peak:h[31],final_entropy:entropy,collision:Math.log(col)};
  for(let i=0;i<31;i++) {
    tail+=h[i];
    if(i===15||i===23||i===27||i===30) r["last_"+(31-i)]=Math.log(tail);
  }
  return r;
}
module.exports={cheap,potential};
