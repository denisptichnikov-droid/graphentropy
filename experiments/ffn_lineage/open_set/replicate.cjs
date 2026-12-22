'use strict';
const fs=require('node:fs'),path=require('node:path');
const {arr,meanV,parseSet,trainGroup,bundleScores}=require('./model.cjs');
const {thresholds,measurements,extraMetrics,strata,uncertainty,auditRows,table,rowsDiff}=require('./verify.cjs');
const {report}=require('./openauc.cjs');
const read=k=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',k+'.json'),'utf8'));
function variants(data){
 const c=data.filter(g=>g.key<96),tags=['seen','absent','reset'];
 function scores(g,features){
   const rows=c.filter(t=>g.key!==t.key).flatMap(q=>q.rows);
   const get=(r,f)=>r.out[f][1];
   const mu=tags.map(k=>features.map(f=>meanV(rows.filter(q=>q.tag===k).map(q=>get(q,f)))));
   const v=features.map((f,j)=>meanV(rows.map(q=>(get(q,f)-mu[tags.indexOf(q.tag)][j])**2)));
   return g.rows.map(r=>{
     const d=mu.map(m=>features.reduce((a,f,j)=>a+(get(r,f)-m[j])**2/v[j],0));
     return [Math.min(d[1],d[2])-d[0],d[1]<d[2]?'absent':'reset']
   })
 }
 return data.map(g=>{
   const coords=scores(g,['volume_log','volume_gap']),polar=scores(g,['volume_four','atWinner']);
   return {...g,rows:g.rows.map((r,i)=>{
     let id=r.out.volume_four[0];return {...r,negative:[coords[i][1],polar[i][1]],out:{...r.out,centroid:[id,coords[i][0]],dual:[id,polar[i][0]]}}
   })}
 })
}

function checkExperiment(data,baseline,offset){
 const withExtra=variants(data),cal=withExtra.slice(0,12),test=withExtra.slice(12);
 if(cal.length!==12||test.length!==24||cal.some((g,i)=>g.key!==48+i)||test.some((g,i)=>g.key!==offset+i))throw Error('wrong groups');
 const cut=thresholds(cal),scores=table(cal,cut);
 for(let [k,h] of Object.entries(baseline.h))if(cut[k]!==h)throw Error('recalibrated '+k);
 auditRows(withExtra,Object.keys(cut));
 let matched=offset===120;
 if(matched)for(let g of withExtra){
   if(g.key>=120&&![g.parent,g.child,g.other].includes('tae'))throw Error('missing TAE');
   for(let q of g.rows)if(JSON.stringify(q.out.volume_plus)!==JSON.stringify(q.out.fused))throw Error('different implementations of the same rule')
 }
 const simple=matched?['graph_plus','proj_plus','tail_plus'].sort((x,y)=>scores[y].correct-scores[x].correct)[0]:null;
 const results=Object.fromEntries(Object.keys(cut).map(k=>[k,extraMetrics(test,cut,k,'volume_four')]));
 const packed={};
 for(let k of ['fused','volume_four','dual','centroid',...matched?['proj_plus','graph_plus','tail_plus','raw_plus']:[]]){
   const sources=['iris','wine',matched?'tae':'seeds'].map(i=>measurements(test.filter(g=>g.parent===i),k,cut[k]));
   packed[k]={ci:uncertainty(test,cut,k),cells:strata(test,cut,k),sources}
 }
 const errors=['centroid','dual'].map((k,i)=>[k,...['absent','reset'].map(tag=>test.flatMap(g=>g.rows).filter(q=>q.tag===tag&&q.negative[i]!==tag).length)]);
 const cases=test.flatMap(g=>g.rows.map(r=>({...r,key:g.key})));
 const failed=test.reduce((a,g)=>a+g.counts,0),incomplete=cases.filter(x=>x.layers!==8).length;
 const probes=test.reduce((a,g)=>a+g.probes,0);
 const tasks=Object.fromEntries(['iris','wine',matched?'tae':'seeds'].map(name=>{
   const net=test.flatMap(g=>g.stats.filter((p,j)=>(j<17?g.parent:j<41?g.child:g.other)===name));
   return [name,{n:net.length,meanAccuracy:meanV(net.map(p=>p.ok/p.n))}]
 }));
 const bad=cases.filter(q=>q.out.fused[1]>cut.fused&&(q.tag!=='seen'||q.out.fused[0]!==q.source)).map(q=>[q.key,q.h,q.tag]);
 return {cut,scores,results,errors,packed,failed,incomplete,probes,tasks,bad,
   primary:results.fused,volumeVsProjection:extraMetrics(test,cut,'volume_four','proj_four'),
   matchedBaseline:simple,vsMatched:matched?extraMetrics(test,cut,'fused',simple):null,
   openauc:report(test,'fused')};
}
function analyze(first,second,ref){
 for(let i=0;i<12;i++){
   let x=rowsDiff(first[i],second[i]);
   if(x.changed||x.scoreMax>1e-10)throw Error('replay of old calibration failed');
 }
 return {initial:checkExperiment(first,ref.bundle,96),transfer:checkExperiment(second,ref.bundle,120)}
}
function uniqueTAE(rows){
 const m=new Map();
 for(const x of rows){
   const f=x.slice(0,5).join(',');
   if(!m.has(f))m.set(f,[]);
   m.get(f).push(x[5])
 }
 const filtered=[...m].filter(([k,a])=>new Set(a).size===1).map(([k,a])=>[...k.split(',').map(Number),a[0]]);
 if(filtered.length!==102)throw Error('unexpected number of unique TAE examples');
 return filtered
}
function overlaps(tae){
 const {rng}=require('./model.cjs');
 function count(data,seed){
   const r=rng(89323+seed),train=[],test=[];
   for(let c=0;c<3;c++){
     const a=data.filter(x=>x[5]===c);
     for(let i=a.length-1;i>0;i--){const j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]]}
     const k=Math.round(.8*a.length);
     train.push(...a.slice(0,k));test.push(...a.slice(k))
   }
   const seen=new Set(train.map(x=>x.join(',')));
   return [test.length,test.filter(x=>seen.has(x.join(','))).length]
 }
 const donors=[128,129,130,131,140,141,142,143],seeds=[];
 for(let key=120;key<144;key++){
   const root=8200000+key*80,p=Math.floor(key/4)%6;
   if(donors.includes(key))seeds.push(...arr(17,()=>root+62));
   else for(let h=0;h<12;h++){
     const b=(p+1+Math.floor(p/3))%3===2?0:2;
     seeds.push(b?30000000+key*100+b*16+h:root+17+h,30000000+key*100+(b+1)*16+h)
   }
 }
 const pairs=seeds.map(x=>count(tae,x));
 return {n:seeds.length,observations:pairs.reduce((s,x)=>s+x[0],0),repeated:pairs.reduce((s,x)=>s+x[1],0),splitsWithRepeat:pairs.filter(x=>x[1]).length,
    rows:tae.length,unique:new Set(tae.map(x=>x.join(','))).size,features:new Set(tae.map(x=>x.slice(0,5).join(','))).size,retained:uniqueTAE(tae).length}
}
function stress(regular,filtered,cut){
 const cases=regular.filter(q=>q.key>=120&&q.parent==='tae');
 if(cases.length!==8||filtered.length!==8)throw Error('wrong control size');
 for(let i=0;i<8;i++){
   let x=cases[i],y=filtered[i];
   if(x.key!==y.key||y.parent!=='tae'||JSON.stringify(x.labels)!==JSON.stringify(y.labels)||JSON.stringify(x.gallery)!==JSON.stringify(y.gallery))throw Error('unpaired controls');
 }
 const methods=['fused','volume_four','proj_four','graph_plus','proj_plus','tail_plus','raw_plus'];
 function pack(a){
    auditRows(a,methods);
    const donors=a.flatMap(g=>g.stats.slice(0,17)),sessions=a.flatMap(g=>g.rows);
    return {results:Object.fromEntries(methods.map(k=>[k,measurements(a,k,cut[k])])),
      meanDonorAccuracy:meanV(donors.map(p=>p.ok/p.n)),failed:a.reduce((n,g)=>n+g.counts,0),
      incomplete:sessions.filter(q=>q.layers!==8).length}
 }
 return {original:pack(cases),filtered:pack(filtered)}
}

async function run(){
 const opts=process.argv.slice(2),group=opts.find(o=>o.startsWith('--group=')),local=opts.find(o=>o.startsWith('--data='));
 const first=read('quartets'),ref=read('summary');
 if(!opts.length||opts.includes('--verify')){
   const stats=analyze(first,read('transfer'),ref);
   const cleaned=stress(read('transfer'),read('filtered'),stats.transfer.cut);
   if(JSON.stringify(cleaned)!==JSON.stringify(read('stress')))throw Error('duplicate control mismatch');
   if(JSON.stringify(stats)!==JSON.stringify(read('replication')))throw Error('replication summary mismatch');
   return {ok:true,cleaned,initial:stats.initial.primary,transfer:stats.transfer.primary,vsMatched:stats.transfer.vsMatched}
 }
 const data={};
 for(let [k,u] of Object.entries({iris:'iris/iris.data',wine:'wine/wine.data',seeds:'00236/seeds_dataset.txt',tae:'tae/tae.data'})){
   let s;
   if(local)s=fs.readFileSync(path.join(local.slice(7),u.split('/')[1]),'utf8');
   else{
     const r=await fetch('https://archive.ics.uci.edu/ml/machine-learning-databases/'+u);
     if(!r.ok)throw Error('UCI request '+r.status);s=await r.text();
   }
   if(k==='tae'){
     data.tae=s.trim().split(/\r?\n/).filter(x=>x.trim()).map(x=>{let a=x.trim().split(',').map(Number);a[5]--;return a});
     if(data.tae.length!==151||data.tae.some(x=>x.length!==6||!x.every(Number.isFinite)||![0,1,2].includes(x[5])))throw Error('bad TAE')
   }else data[k]=parseSet(k,s)
 }
 function one(key){
   const later=key>=120;
   if(!Number.isInteger(key)||!(later&&key<144||key>=48&&key<60))throw Error('wrong key');
   console.error('Training',key);
   let v=trainGroup(later?{...data,seeds:data.tae}:data,key,true);
   if(later)for(let k of ['parent','child','other'])if(v[k]==='seeds')v[k]='tae';
   return bundleScores(v,false,true)
 }
 if(opts.includes('--overlaps'))return overlaps(data.tae);
 if(opts.includes('--filtered')){
   data.tae=uniqueTAE(data.tae);
   const gs=[128,129,130,131,140,141,142,143].map(one);
   return {groups:gs,stats:stress(read('transfer'),gs,read('replication').transfer.cut)}
 }
 if(group){
   let g=one(Number(group.split('=')[1])),refGroup=read('transfer').find(x=>x.key===g.key);
   return {g,diff:rowsDiff(g,refGroup)}
 }
 if(opts.includes('--all')){
   let second=arr(36,i=>one(i<12?48+i:120+i-12));
   return {groups:second,stats:analyze(first,second,ref)}
 }
 throw Error('Use --verify, --group=120 or --all')
}
module.exports={analyze,checkExperiment,stress,overlaps,uniqueTAE};
if(require.main===module)run().then(result=>console.log(JSON.stringify(result))).catch(e=>{console.error(e);process.exitCode=1});
