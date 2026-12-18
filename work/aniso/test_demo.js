const fs=require('fs');
const src=fs.readFileSync(__dirname+'/../../docs/Ricci_Experiment.html','utf8').split('<script>')[1].split('</script>')[0]
const data=fs.readFileSync(__dirname+'/pair_example.csv','utf8').trim().split(/\r?\n/).slice(1).map(x=>x.split(',').map(Number))
const dom={s:{value:1},y:{value:0}}
global.document={getElementById:k=>dom[k]??={}}
eval(src+`
for(const row of data){
 $('s').value=row[0]
 for(let j=0;j<2;j++){
  const m=model(j,row[0],0);
  if(Math.abs(m.K-row[7+j])>1.e-10||Math.abs(m.H-row[5])>1.e-10||Math.abs(m.g22-row[10+j])>1.e-10) throw Error('formula')
 }
 for(const v of [-.8,0,.8]){
  $('y').value=v;update()
  if(/NaN|undefined|Infinity/.test(JSON.stringify(dom)))throw Error('render')
 }
}
$('reset').onclick()
console.log('OK: 281 positions, 843 updates and reset')
`)
