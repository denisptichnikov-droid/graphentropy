const fs=require('fs')
const local=__dirname+'/Fisher_Geometry.html'
const s=fs.readFileSync(fs.existsSync(local)?local:__dirname+'/../../docs/Fisher_Geometry.html','utf8').split('<script>')[1].split('</script>')[0]
const elements={}
global.document={getElementById:x=>elements[x]??=( {innerHTML:''} )}
eval(s+`
let cases=0
for(model of ['260K','15M'])for(amp of [.01,.1])for(center of [0,1]) for(page=0;page<=4;page++)for(pair=0;pair<(page==1?16:1);pair++){
 render();cases++
 if(/NaN|undefined|Infinity/.test($('stage').innerHTML)||$('stage').innerHTML.length<200) throw Error([page,pair,amp,model].join(' '))
}
for(step=0;step<11;step++){
 redrawTraining()
 if(!$('body').innerHTML.endsWith('</aside>'))throw Error('slider')
}
console.log('OK',cases,'panels and 11 slider states')`)
