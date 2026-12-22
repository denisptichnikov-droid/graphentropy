'use strict';
const fs=require('node:fs'),path=require('node:path');
const m=require('./engine.cjs');
const read=f=>JSON.parse(fs.readFileSync(path.join(__dirname,'data',f+'.json'),'utf8'));
async function input(opts){
 const local=opts.find(x=>x.startsWith('--data=')),data={};
 for(let [k,[url]] of Object.entries(m.sources)){
  let text;
  if(local)text=fs.readFileSync(path.join(local.slice(7),url.split('/').pop()),'utf8');
  else {let r=await fetch('https://archive.ics.uci.edu/ml/machine-learning-databases/'+url);
    if(!r.ok)throw Error('UCI '+r.status);text=await r.text()}
  data[k]=m.parseData(k,text)
 }
 return data
}
async function run(opts){
 if(!opts.length||opts.includes('--verify')){
   const stats=m.audit(read('cases'),read('validation'));
   if(JSON.stringify(stats)!==JSON.stringify(read('summary')))throw Error('Summary mismatch');
   return stats
 }
 let data=await input(opts),key=opts.find(x=>x.startsWith('--key='));
 if(key){
   const k=Number(key.slice(6)),rows=m.runKey(data,k),base=read('cases').filter(x=>x.key===k);
   return {sameDecisions:JSON.stringify(rows.map(x=>x.test.order))===JSON.stringify(base.map(x=>x.test.order)),rows}
 }
 if(opts.includes('--check'))return m.checkAll(data);
 if(opts.includes('--all')){
   let rows=[];
   for(let i=160;i<480;i++){
     if(i>=384&&i<448&&![0,3].includes((i>>2)%4))continue;
     rows.push(...m.runKey(data,i))
   }
   let validation=m.checkAll(data);
   return {rows,validation,summary:m.audit(rows,validation)}
 }
 throw Error('Use --verify, --key=160, --check or --all')
}
module.exports={input,run};
if(require.main===module)run(process.argv.slice(2)).then(r=>console.log(JSON.stringify(r))).catch(e=>{console.error(e);process.exitCode=1});
