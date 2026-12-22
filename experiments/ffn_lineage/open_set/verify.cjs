'use strict';
// See README.md for verification, replay and UCI attribution.
const {fitNet,parseSet,arr,vec,rng,meanV,medV,bestOf,ratioV,trainGroup,observe,pairMatch,angleCost,residual,fnorm,mm,tr,eig,dist,solve,bundleScores}=require('./model.cjs');

function pairMatrix(v,rounded=false){
 let {G,meta}=observe(v,rounded);
 const m=G.length,counts=meta.filter(z=>z[1]===null).length;
 const D=arr(8,j=>{
   let z=arr(m,()=>Array(m));
   for(let i=0;i<m;i++)for(let k=0;k<Math.min(i,17);k++){
     let a=G[i][j],b=G[k][j],raw=dist(v.models[i][j],v.models[k][j]);
     if(!a||!b){z[i][k]=z[k][i]=[null,null,null,null,raw,null,null];continue}
     let {x,greedy,profile}=pairMatch(a,b),[all,tail,volume,head]=angleCost(a,b,x);
     z[i][k]=z[k][i]=[greedy,profile,all,tail,raw,volume,head];
     if(i>=17)z[i][k].res=residual(a,b,x);
   }
   for(let k=0;k<17;k++)z[k][k]=[0,0,0,0,0,0,0];
   return z
 });
 let {models,...keys}=v;return {...keys,D,counts,meta}
}
function centreScore(D,gal,q){
 const L=D.filter(t=>gal.every(k=>!!t[q][k].res)),n=gal.length;
 if(!L.length)throw Error('missing');
 const base=vec(n),mean=vec(n),rat=vec(n),small=vec(n);
 const packed=[];
 for(let t of L){
   const X=gal.map(i=>t[q][i].res),d=X[0].length;
   let C=arr(d,i=>Float64Array.from(arr(X[0][i].length,j=>meanV(X.map(a=>a[i][j])))));
   const tau=1e-5,vol=R=>meanV(eig(mm(R,tr(R))).d.map(x=>Math.log(Math.max(x,0)+tau)));
   const v0=vol(C),w0=fnorm(C)**2/d;
   for(let i=0;i<n;i++){
     let f=t[q][gal[i]];
     base[i]+=v0-Math.log(f[5]);
     mean[i]+=Math.log(w0+tau)-Math.log(f[2]+tau);
     small[i]+=Math.log(medV(gal.map(v=>t[q][v][3]))+tau)-Math.log(f[3]+tau);
     rat[i]+=Math.log(medV(gal.map(v=>t[q][v][5])))-Math.log(f[5]);
   }
   packed.push({X,C,vol,t});
 }
 let [j,b]=bestOf(Array.from(base)),rebound=0;
 for(let {X,C,vol,t} of packed){
    let R=C.map((row,i)=>row.map((v,k)=>2*X[j][i][k]-v));
    rebound+=vol(R)-Math.log(t[q][gal[j]][5]);
 }
 let g=Array.from(base).sort((a,b)=>b-a),u=Array.from(small).sort((a,b)=>b-a);
 let mergeGap=(score,gap)=>score*.5+gap*.5;
 return {center:[j,b/L.length],mirror:[j,Math.min(b,rebound)/L.length],
   trace:bestOf(Array.from(mean,x=>x/L.length)),contrast:[j,rat[j]/L.length],
   balance:[j,mergeGap(rat[j],g[0]-g[1])/L.length],
   tailmix:[small.indexOf(u[0]),mergeGap(u[0],u[0]-u[1])/L.length]}
}
function layerView(D,gal,q,idx){
 let a=gal.map(i=>D[q][i][idx]),b=gal.map(i=>gal.map(j=>D[i][j][idx]));
 if(a.some(x=>x===null)||b.flat().some(x=>x===null))return null;
 let n=a.length,B=b.map(meanV),m=meanV(B),A=meanV(a),scale=m*.5;
 let K=b.map((v,i)=>Float64Array.from(v,(t,j)=>(B[i]+B[j]-m-t)/m)),c=Float64Array.from(a,(x,i)=>(A-m+B[i]-x)/m);
 let wit=a.map((z,j)=>-meanV(a.map((t,i)=>i===j?0:(z+b[i][j]-t)/(2*Math.sqrt(Math.max(1e-24,z*b[i][j])))).filter((_,i)=>i!==j)));
 return {a,K,c,wit,scale,qnorm:(A-scale)/scale}
}
function predict(D,gal,q,idx){
 let L=D.map(t=>layerView(t,gal,q,idx)).filter(Boolean),n=gal.length;
 if(!L.length)throw Error('all layers unavailable');
 let avg=f=>meanV(L.map(f)),M=arr(n,i=>Float64Array.from(arr(n,j=>avg(t=>t.K[i][j])))),c=arr(n,i=>avg(t=>t.c[i])),Q=avg(t=>t.qnorm);
 let beta=solve(M.map((row,i)=>row.map((x,j)=>x+(i===j ? .05*n/(n-1):0))),c);
 let dist=arr(n,i=>avg(t=>t.a[i]));
 let adjusted=arr(n,i=>avg(t=>t.a[i]/t.scale));
 let ranks=arr(n,i=>-avg(t=>Math.log(1+t.a.filter(x=>x<t.a[i]).length)));
 const loga=arr(n,i=>avg(t=>Math.log(Math.max(1e-16,t.a[i])))),slog=loga.slice().sort((a,b)=>a-b);
 let strength=arr(n,i=>avg(t=>Math.log(Math.max(medV(t.a),1e-16)/Math.max(t.a[i],1e-16))));
 let ret={contrast:bestOf(strength),loggap:[loga.indexOf(slog[0]),slog[1]-slog[0]],ratio:ratioV(dist),adjust:ratioV(adjusted),rank:bestOf(ranks),
    witness:bestOf(arr(n,i=>avg(t=>t.wit[i]))),
    cos:bestOf(arr(n,i=>c[i]/Math.sqrt(Math.max(1e-14,Q*M[i][i])))),
    slope:bestOf(arr(n,i=>c[i]/Math.max(.05,M[i][i]))),
    ridge:bestOf(Array.from(beta)),
    margin:bestOf(arr(n,i=>c[i]-.5*M[i][i]))};
 return ret
}
function allPred(v){
 let {D,labels,spare,gallery,meta,...rest}=v;
 const methods=['graph','profile','proj','tail','raw','volume','head'];
 let rows=[];
 labels.forEach((source,h)=>{
   function score(gal,tag){
     const out={};
     for(let i=0;i<methods.length;i++){
       let r=predict(D,gal,17+h,i);
       for(let [name,[pos,confidence]] of Object.entries(r)){
         if(!Number.isFinite(confidence))throw Error('bad score');
         out[methods[i]+'_'+name]=[gal[pos],confidence]
       }
     }
     for(let [n,[i,s]] of Object.entries(centreScore(D,gal,17+h)))out["res_"+n]=[gal[i],s];
     rows.push({h,source,tag,out})
   }
   if(source<0)score(gallery,'reset');
   else{
     score(gallery,'seen');
     score(gallery.map(x=>x===source?spare:x),'absent')
   }
 });
 return {...rest,spare,gallery,rows,probes:meta.reduce((a,b)=>a+b[0],0)}
}
function singleView(v){
 const {other,...base}=v;
 return {...base,stats:v.stats.slice(0,29),models:v.models.slice(0,29)}
}


function measurements(groups,name,threshold){
 let all=groups.flatMap(g=>g.rows);
 let make=t=>all.filter(x=>x.tag===t).map(x=>[x.out[name][1],x.out[name][0]===x.source]);
 let pos=make('seen'),neg=make('absent'),raw=make('reset');
 const count=(a,f)=>a.filter(([v,b])=>f(v,b)).length;
 const acc=(v,b)=>v>threshold&&b;
 const hits=a=>count(a,v=>v>threshold);
 const area=a=>meanV(pos.map(([v])=>meanV(a.map(([w])=>+(v>w)+.5*(v===w)))));
 return {n:pos.length,top:count(pos,(v,b)=>b),correct:count(pos,acc),wrong:hits(pos)-count(pos,acc),absent:hits(neg),reset:hits(raw),nr:raw.length,auc:area(neg),aucR:area(raw)}
}
function thresholds(groups,q=.975){
 let a=groups.flatMap(g=>g.rows),names=Object.keys(a[0].out);
 return Object.fromEntries(names.map(k=>{
   let up=tag=>{let v=a.filter(x=>x.tag===tag).map(x=>x.out[k][1]).sort((a,b)=>a-b);return v[Math.ceil(q*v.length)-1]};
   return [k,Math.max(up('absent'),up('reset'))]
 }))
}
function table(groups,h){
 return Object.fromEntries(Object.keys(h).map(k=>[k,measurements(groups,k,h[k])]))
}
function extraMetrics(groups,h,key,base){
 let t=measurements(groups,key,h[key]),ps=[],paired=0,all=0,gap=0;
 for(let g of groups){
   let a=0;
   for(let p of g.rows.filter(x=>x.tag==='seen')){
     let u=g.rows.find(x=>x.tag==='absent'&&x.h===p.h);
     const correct=k=>+(p.out[k][0]===p.source&&p.out[k][1]>h[k]);
     a+=correct(key)-correct(base);
     paired+=correct(key)*+(u.out[key][1]<=h[key]);
     all++;gap+=p.out[key][1]>u.out[key][1]?1:p.out[key][1]===u.out[key][1] ? .5 : 0
   }
   ps.push(a/8);
 }
 let gain=meanV(ps),width=2.068658*Math.sqrt(meanV(ps.map(v=>(v-gain)**2))/(ps.length-1));
 let pass=t.correct/t.n>=.80&&t.absent/t.n<=.05&&t.reset/t.nr<=.05&&gain>=.10&&gain-width>0;
 return {...t,base,paired,better:gap/all,gain,lo:gain-width,hi:gain+width,pass}
}
function strata(groups,h,k){
 return arr(4,i=>measurements(groups.filter(g=>g.key%4===i),k,h[k]))
}
function uncertainty(groups,h,k){
 const values=groups.map(g=>measurements([g],k,h[k]));
 const n=groups.length,rand=rng(87812),bs=arr(5000,()=>{
   let x=arr(n,()=>values[Math.floor(rand()*n)]);
   return [meanV(x.map(v=>v.correct/v.n)),meanV(x.map(v=>v.absent/v.n)),meanV(x.map(v=>v.reset/v.nr))]
 });
 return {intervals:arr(3,i=>{let x=bs.map(v=>v[i]).sort((a,b)=>a-b);return [x[124],x[4874]]}),
  groupsWithFalseAbsent:values.filter(t=>t.absent).length,groupsWithFalseStart:values.filter(t=>t.reset).length}
}
function auditRows(groups,methods){
 for(let g of groups){
   if(g.rows.length!==20||g.gallery.length!==16||new Set(g.gallery).size!==16||g.gallery.includes(g.spare))throw Error('panel size');
   for(let h=0;h<12;h++){
      let qs=g.rows.filter(q=>q.h===h),r=qs[0];
      if(r.source===-1){
         if(qs.length!==1||r.tag!=='reset')throw Error('reset control');
      }else if(qs.length!==2||r.tag!=='seen'||qs[1].tag!=='absent'||!g.gallery.includes(r.source)||r.source!==qs[1].source)throw Error('pairing');
      for(let q of qs){
        let candidates=q.tag==='absent'?g.gallery.map(k=>k===q.source?g.spare:k):g.gallery;
        for(let name of methods){
           let [id,z]=q.out[name];if(!candidates.includes(id)||!Number.isFinite(z))throw Error('not in panel');
        }
      }
   }
 }
}
function summarize(cal,test,keys,primary){
 if(test.length!==24)throw Error('wrong group count');
 let h=thresholds(cal),scores=table(cal,h);
 let base=keys.slice().sort((x,y)=>scores[y].correct-scores[x].correct||scores[x].absent+2*scores[x].reset-scores[y].absent-2*scores[y].reset)[0];
 if(keys.length===2&&scores[keys[0]].correct===scores[keys[1]].correct)base=keys[0];
 auditRows([...cal,...test],Object.keys(h));
 let metrics=Object.fromEntries(Object.keys(h).map(k=>[k,extraMetrics(test,h,k,base)]));
 return {h,scores,base,metrics,primary:metrics[primary],byCell:strata(test,h,primary),
   ci:uncertainty(test,h,primary),probes:test.reduce((s,v)=>s+v.probes,0),failed:test.reduce((s,v)=>s+v.counts,0)}
}
function multiReport(gs){
 const c=gs.filter(g=>g.key<96),a=gs.filter(g=>g.key>=96);
 if(c.length!==12||a.length!==24)throw Error('wrong group count');
 const res=summarize(c,a,['graph_four','proj_four'],'volume_four');
 for(let k of ['volume_one','tail_four','raw_four','raw_log'])res['vs_'+k]=extraMetrics(a,res.h,'volume_four',k);
 return res
}


function composition(v,cut){
 const {G,meta}=observe(v),names=['graph_rank','proj_rank','tail_rank','volume_rank'];
 let rows=v.labels.map((source,h)=>{
   const a=G[17+h],matrix=arr(8,j=>arr(17,i=>{
      const b=G[i][j];if(!a[j]||!b)return null;
      const t=pairMatch(a[j],b),[all,tail,volume]=angleCost(a[j],b,t.x);
      return [t.greedy,all,tail,volume]
   }));
   let outcome={};
   for(let ix=0;ix<names.length;ix++){
     let name=names[ix],h0=cut[name];
     let panels=arr(17,out=>{
       let gal=out===v.spare?v.gallery:v.gallery.map(k=>k===out?v.spare:k);
       let positive=source>=0&&out!==source;
       let L=matrix.filter(r=>gal.every(k=>r[k]!==null));
       if(!L.length)throw Error('missing layers');
       let scores=gal.map(i=>-meanV(L.map(r=>Math.log(1+gal.filter(k=>r[k][ix]<r[i][ix]).length))));
       let [j,s]=bestOf(scores);
       return [gal[j],s,+(s>h0),+positive]
     });
     let listed=panels.filter(p=>p[3]),count=listed.filter(p=>p[0]===source&&p[2]).length;
     let fp=panels.filter(p=>!p[3]&&p[2]).length;
     let original=panels[v.spare];
     outcome[name]={count,fp,first:original.slice(0,3),conf:source<0?null:panels[source][1]}
   }
   return {source,h,outcome}
 });
 return {key:v.key,round:false,rows,failures:meta.filter(z=>z[1]===null).length,probes:meta.reduce((s,v)=>s+v[0],0)}
}
function compositionStats(stress,groups){
 const stats={};
 for(let k of Object.keys(stress[0].rows[0].outcome)){
   let s={allAndReject:0,correctFirst:0,hidden:0,reset:0,anyReset:0,variable:0,anyGood:0,allGood:0,n:0,nr:0,mismatch:0,subsetsCorrect:0};
   for(let g of stress){
     let orig=groups.find(q=>q.key===g.key);
     for(let q of g.rows){
       let o=q.outcome[k],p=orig.rows.find(r=>r.h===q.h&&r.tag!=='absent').out[k],z=q.source;
       s.mismatch+=+(p[0]!==o.first[0]||Math.abs(p[1]-o.first[1])>1e-10);
       if(z<0){s.nr++;s.anyReset+=+(o.fp>0);s.reset+=o.first[2];continue}
       let neg=orig.rows.find(r=>r.h===q.h&&r.tag==='absent').out[k];
       if(Math.abs(neg[1]-o.conf)>1e-10)throw Error('absent panel mismatch');
       s.n++;s.correctFirst+=+(o.first[0]===z&&o.first[2]);
       s.anyGood+=+(o.count>0);s.allGood+=+(o.count===16);
       s.allAndReject+=+(o.count===16&&!o.fp);s.hidden+=o.fp;
       s.variable+=+(o.count>0&&o.count<16);s.subsetsCorrect+=o.count
     }
   }
   stats[k]=s
 }
 return {stats,failures:stress.reduce((a,b)=>a+b.failures,0),probes:stress.reduce((a,b)=>a+b.probes,0)}
}
function singleReport(gs,stress,lock){
 let cal=gs.filter(g=>g.key>=4&&g.key<24),out={};
 for(let [name,x] of [['split',24],['fixed',48]]){
   let a=gs.filter(g=>g.key>=x&&g.key<x+24);
   let res=summarize(cal,a,['graph_rank','graph_ratio','profile_rank','proj_rank'],'tail_rank');
   if(JSON.stringify(res.h)!==JSON.stringify(lock.thresholds)||res.base!==lock.baseline)throw Error('wrong calibration');
   res.secondaryCI=uncertainty(a,res.h,'volume_rank');
   res.volumeByCell=strata(a,res.h,'volume_rank');
   res.composition=compositionStats(stress.filter(q=>q.key>=x&&q.key<x+24),a);
   for(let item of Object.values(res.composition.stats))if(item.mismatch||item.n!==192||item.nr!==96)throw Error('composition replay');
   out[name]=res;
 }
 return out
}
function fullCheck(saved,lock){
 let single=singleReport(saved.groups,saved.composition,lock);
 let bundle=multiReport(saved.multi);
 if(saved.groups.length!==72||saved.groups.some((v,i)=>v.key!==i)||saved.multi.some((v,i)=>v.key!==(i<12?48+i:96+i-12)))throw Error('group sequence');
 return {single,bundle}
}
function rowsDiff(a,b){
 let changed=0,scoreMax=0,num=0;
 for(let q of a.rows){
   let p=b.rows.find(y=>q.tag===y.tag&&q.h===y.h);
   if(!p||p.source!==q.source)throw Error('labels changed');
   for(let [k,[id,v]] of Object.entries(q.out)){
     let [old,z]=p.out[k];num++;changed+=+(old!==id);scoreMax=Math.max(scoreMax,Math.abs(v-z))
   }
 }
 return {changed,num,scoreMax}
}


async function main(){
 const opts=process.argv.slice(2),has=name=>opts.includes('--'+name),local=opts.find(v=>v.startsWith('--data=')),data={};
 const fs=require('node:fs'),path=require('node:path');
 const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,k+'.json'),'utf8'));
 const loadCases=()=>({groups:arr(6,i=>read('data/queries_'+i)).flat(),composition:read('data/composition'),multi:read('data/quartets')});
 if(!opts.length||has('verify')){
    const checked=fullCheck(loadCases(),read('selection'));
    if(JSON.stringify(checked)!==JSON.stringify(read('data/summary')))throw Error('Summary differs from saved results');
    return {passAudit:true,split:checked.single.split.primary,fixed:checked.single.fixed.primary,secondary:checked.single.fixed.metrics.volume_rank,quartets:checked.bundle.primary}
 }
 const files={iris:'iris/iris.data',wine:'wine/wine.data',seeds:'00236/seeds_dataset.txt'};
 for(let [k,u] of Object.entries(files)){
   let s;
   if(local)s=fs.readFileSync(path.join(local.slice(7),u.split('/')[1]),'utf8');
   else{
     const r=await fetch('https://archive.ics.uci.edu/ml/machine-learning-databases/'+u);
     if(!r.ok)throw Error('UCI request '+r.status);s=await r.text();
   }
   data[k]=parseSet(k,s)
 }
 if(has('check')){
   let out=['ResMLP','Transformer'].flatMap(k=>['relu','silu'].map(a=>fitNet(k,9904,'wine',data.wine,a).gradientCheck()));
   if(out.some(x=>x.failed))throw Error('gradient failure');return out
 }
 function runOne(n,augmented){
   console.error('Training',n,augmented?'quartets':'single');
   const core=trainGroup(data,n,augmented);
   return augmented?bundleScores(core):allPred(pairMatrix(core))
 }
 if(has('single'))return arr(72,k=>runOne(k,false));
 if(has('multiple')){
   const groups=arr(36,k=>runOne(k<12?48+k:96+k-12,true));return {groups,report:multiReport(groups)}
 }
 let val=opts.find(x=>x.startsWith('--group='));
 if(val){
   const n=Number(val.split('=')[1]),augmented=has('quartet')||n>=96;
   if(!Number.isInteger(n)||(augmented?!(n>=48&&n<60||n>=96&&n<120):n<0||n>=72))throw Error('bad group number');
   let g=runOne(n,augmented),saved=loadCases(),ref=(augmented?saved.multi:saved.groups).find(q=>q.key===n);
   return {g,diff:rowsDiff(g,ref)}
 }
 if(has('composition')){
   const h=read('selection').thresholds;
   return arr(48,i=>composition(trainGroup(data,24+i),h))
 }
 throw Error('Use --verify, --check, --single, --multiple, --composition, --group=N or --group=N --quartet')
}
module.exports={thresholds,measurements,extraMetrics,strata,uncertainty,auditRows,table,rowsDiff};
if(require.main===module)main().then(result=>console.log(JSON.stringify(result))).catch(e=>{console.error(e);process.exitCode=1});
