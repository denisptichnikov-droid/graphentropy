// Float64 reference implementation of Stories260K. No external dependencies.
const range=(n,f)=>Array.from({length:n},(_,i)=>f(i))
const vec=(n,f)=>Float64Array.from({length:n},(_,i)=>f(i))
function dot(x,y){
  let a=0
  for(let i=0;i<x.length;i++)a+=x[i]*y[i]
  return a
}
const norm=x=>Math.sqrt(dot(x,x))
const times=(x,s)=>x.map(a=>a*s)
const add=(x,y,s=1)=>x.map((a,i)=>a+s*y[i])
const unit=x=>times(x,1/norm(x))
const mul=(A,x)=>vec(A.length,i=>dot(A[i],x))
const tr=A=>range(A[0].length,j=>vec(A.length,i=>A[i][j]))
function axpy(x,y,a){for(let i=0;i<x.length;i++)x[i]+=a*y[i]}
function soft(x){
  const high=Math.max(...x), p=x.map(a=>Math.exp(a-high))
  return times(p,1/p.reduce((a,b)=>a+b))
}
const entropy=p=>-p.reduce((t,a)=>t+a*Math.log(a),0)
const rms=x=>times(x,1/Math.sqrt(dot(x,x)/x.length+1e-5))
function tokens(bin){
  const data=new DataView(bin.buffer,bin.byteOffset,bin.byteLength)
  let pos=4
  const score=[], vocab=[], index=new Map()
  for(let i=0;i<512;i++){
    score.push(data.getFloat32(pos,true))
    const n=data.getInt32(pos+4,true)
    pos+=8
    vocab.push(String.fromCharCode(...bin.subarray(pos,pos+n)))
    pos+=n
    if(i>=259)index.set(vocab[i],i)
  }
  if(pos!==bin.length)throw Error('tokenizer')
  return str=>{
    const ids=[]
    for(const c of ' '+str){
      const b=unescape(encodeURIComponent(c))
      if(index.has(b))ids.push(index.get(b))
      else for(const a of b)ids.push(a.charCodeAt(0)+3)
    }
    while(true){
      let best=-Infinity, where=-1, code
      for(let j=0;j+1<ids.length;j++){
        const id=index.get(vocab[ids[j]]+vocab[ids[j+1]])
        if(id!==undefined && score[id]>best){
          best=score[id];where=j;code=id
        }
      }
      if(where<0)break
      ids.splice(where,2,code)
    }
    return [1,...ids]
  }
}
function network(bin){
  const raw=new DataView(bin.buffer,bin.byteOffset,bin.byteLength)
  if(String(range(7,i=>raw.getInt32(i*4,true)))!=='64,172,5,8,4,512,512')throw Error('header')
  let pos=28
  function take(n){
    const y=vec(n,i=>raw.getFloat32(pos+4*i,true))
    pos+=n*4
    return y
  }
  const weights=(n,m)=>range(5,()=>range(n,()=>take(m)))
  const emb=range(512,()=>take(64)), an=range(5,()=>take(64))
  const Q=weights(64,64), K=weights(32,64), V=weights(32,64), O=weights(64,64)
  const fn=range(5,()=>take(64))
  const gate=weights(172,64),down=weights(64,172),up=weights(172,64)
  const gain=take(64), W=emb.map(x=>x.map((a,j)=>a*gain[j]))
  if(pos+4096*4!==bin.length)throw Error('size')
  function rope(x,t){
    for(let i=0;i<x.length;i+=2){
      const phase=t*10000**(-(i%8)/8), co=Math.cos(phase), si=Math.sin(phase)
      const a=x[i], b=x[i+1]
      x[i]=co*a-si*b
      x[i+1]=a*si+b*co
    }
    return x
  }
  function step(x,l,t,cache){
    const y=rms(x).map((a,j)=>a*an[l][j])
    const q=rope(mul(Q[l],y),t)
    const {keys,values}=cache[l]
    keys[t]=rope(mul(K[l],y),t)
    values[t]=mul(V[l],y)
    const z=new Float64Array(64)
    for(let h=0;h<8;h++){
      const offset=8*(h>>1)
      const scores=vec(t+1,r=>{
        let sum=0
        for(let j=0;j<8;j++)sum+=q[8*h+j]*keys[r][offset+j]
        return sum/Math.sqrt(8)
      })
      const a=soft(scores)
      for(let r=0;r<=t;r++)for(let j=0;j<8;j++)z[8*h+j]+=a[r]*values[r][offset+j]
    }
    const u=add(x,mul(O[l],z)), b=rms(u).map((a,j)=>a*fn[l][j])
    const g=mul(gate[l],b), c=mul(up[l],b)
    return add(u,mul(down[l],g.map((a,j)=>a*c[j]/(1+Math.exp(-a)))))
  }
  function trace(ids){
    const cache=range(5,()=>({keys:[],values:[]}))
    let states
    ids.forEach((id,t)=>{
      states=[emb[id]]
      for(let l=0;l<5;l++)states.push(step(states[l],l,t,cache))
    })
    return {states, advance:(x,l)=>step(x,l,ids.length-1,cache)}
  }
  return {W,trace,lens:x=>soft(mul(W,rms(x)))}
}
function panels(encode,stories,plays){
  const a=stories.split('<|endoftext|>').slice(1,257).map(s=>{
    const ids=encode(s.trim().slice(0,230))
    const j=ids.indexOf(encode('.').at(-1),23)
    return j>=23&&j<ids.length-2?ids.slice(j-23,j+1):null
  })
  const b=range(64,k=>{
    const start=Math.floor(k*(plays.length-256)/63)
    return encode(plays.slice(start,start+256).trim().replace(/^\S+\s+/,'')).slice(1,25)
  })
  return [a,b]
}


// Fisher frame by twice-reorthogonalized modified Gram-Schmidt, using column vectors.
function qr(A){
  const Q=[], logs=[]
  for(const col of A){
    const y=col.slice()
    for(let k=0;k<2;k++)for(const q of Q)axpy(y,q,-dot(q,y))
    const r=norm(y)
    if(!(r>1e-14))throw Error('singular Gram matrix')
    logs.push(Math.log(r))
    Q.push(times(y,1/r))
  }
  return {Q,logs}
}
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length
function curvature(Q,s,v,E){
  const sv=v.map((a,i)=>a/s[i])
  const cvv=mul(Q,v.map((a,i)=>a*sv[i]))
  const component=e=>{
    const cve=mul(Q,e.map((a,i)=>a*sv[i]))
    const cee=mul(Q,e.map((a,i)=>a*a/s[i]))
    return .25*(dot(cve,cve)-dot(cvv,cee))
  }
  const ric=Q.map(component).reduce((a,b)=>a+b)/(Q.length-1)
  const sect=mean(E.map(component))
  return {ric,sect}
}
function generator(seed){
  let x=seed>>>0
  function u(){
    x^=x<<13
    x^=x>>>17
    x^=x<<5
    return ((x>>>0)+.5)/4294967296
  }
  return ()=>Math.sqrt(-2*Math.log(u()))*Math.cos(2*Math.PI*u())
}
function setup(net,states,layer,seed){
  const x=states[layer], r=norm(x), a=unit(x)
  const dz=add(states[layer+1],x,-1)
  const drift=add(dz,a,-dot(dz,a)), scale=norm(drift)/r
  const p=net.lens(x), s=p.map(Math.sqrt)
  const X=tr(net.W).map(col=>{
    const m=dot(p,col)
    return col.map((z,i)=>(z-m)*s[i])
  })
  const root=Math.sqrt(dot(x,x)/x.length+1e-5)
  const v=times(unit(drift),r)
  const F=tr(X)
  const response=d=>mul(F,times(d,1/root))
  const nu=norm(response(v)), V=unit(response(v)), g=mul(X,V)
  const b=unit(add(g,a,-dot(g,a)))
  const gaussian=generator(seed)
  const rays=[v,...range(8,()=>{
    const w=vec(x.length,gaussian)
    return times(unit(add(add(w,a,-dot(w,a)),b,-dot(w,b))),r)
  })]
  const E=qr(rays.slice(1).map(response)).Q
  const orth=Math.max(...E.map(e=>Math.abs(dot(V,e))))
  if(orth>1e-8)throw Error('longitudinal leakage')
  const {ric,sect}=curvature(qr(X).Q,s,V,E)
  const length=nu*scale
  const info={residual:r,entropy:entropy(p),peak:Math.max(...p),scale,nu,length,
    ric,sect,score_r:-.5*ric*length**2,score_k:-.5*sect*length**2,orth}
  return {rays,info}
}
// Jacobi's algorithm for eigenvalues of an 8x8 real symmetric Gram matrix.
function eigen(G){
  for(let it=0;it<32;it++){
    let done=true
    for(let i=0;i<G.length;i++)for(let j=0;j<i;j++){
      const c=G[i][j]
      if(Math.abs(c)<1e-14*Math.sqrt(G[i][i]*G[j][j]))continue
      done=false
      const u=(G[j][j]-G[i][i])/(2*c)
      const t=(u>=0?1:-1)/(Math.abs(u)+Math.sqrt(1+u*u))
      const co=1/Math.sqrt(1+t*t), si=t*co
      G[i][i]-=t*c
      G[j][j]+=t*c
      G[i][j]=G[j][i]=0
      for(let k=0;k<G.length;k++)if(k!==i&&k!==j){
        const x=G[k][i], y=G[k][j]
        G[k][i]=G[i][k]=co*x-si*y
        G[k][j]=G[j][k]=si*x+co*y
      }
    }
    if(done)return G.map((row,i)=>row[i])
  }
  throw Error('unconverged')
}
function stats(A){
  const v=unit(A[0])
  const E=A.slice(1).map(e=>add(e,v,-dot(e,v)))
  const logs=eigen(E.map(e=>mul(E,e))).map(x=>.5*Math.log(x))
  const avg=mean(logs), spread=Math.sqrt(mean(logs.map(t=>(t-avg)**2)))
  const error=Math.abs(avg-mean(qr(E).logs))
  if(!(error<1e-7))throw Error('Gram vs QR: '+error)
  return {vol:avg,sd:spread,span:Math.max(...logs)-Math.min(...logs),error}
}
function measure(net,ids,id,domain,layer=2){
  const {states,advance}=net.trace(ids)
  const {rays,info}=setup(net,states,layer,902813+id+domain*600)
  const x=states[layer], row={id, ...info}
  function path(delta){
    let h=add(x,delta)
    const result=[]
    for(let i=layer;i<=5;i++){
      result.push(net.lens(h).map(Math.sqrt))
      if(i<5)h=advance(h,i)
    }
    return result
  }
  for(const [eps,name] of [[1e-4,'small'],[.01,'large']]){
    const D=range(6-layer,()=>[])
    for(const ray of rays){
      const a=path(times(ray,eps)), b=path(times(ray,-eps))
      D.forEach((cols,i)=>cols.push(times(add(a[i],b[i],-1),1/eps)))
    }
    const spec=D.map(stats)
    if(name==='small'){
      Object.assign(row,spec[0])
      row.first=spec[1].vol-row.vol
      spec.forEach((sp,j)=>{
        row['gain'+(j+layer)]=sp.vol-row.vol
        row['H'+(j+layer)]=entropy(net.lens(states[j+layer]))
      })
      row.maxError=Math.max(...spec.map(e=>e.error))
    }
    row[name]=spec.at(-1).vol-spec[0].vol
  }
  if(!Object.values(row).every(Number.isFinite))throw Error('nonfinite')
  return row
}


// Window-level validation. Bootstrap conditions on the fitted predictions.
function solve(A,b){
  const n=A.length, M=A.map((row,i)=>[...row,b[i]])
  for(let i=0;i<n;i++){
    const p=M[i][i]
    if(!(p>0))throw Error('singular ridge')
    for(let j=i;j<=n;j++)M[i][j]/=p
    for(let k=0;k<n;k++)if(k!==i){
      const t=M[k][i]
      for(let j=i;j<=n;j++)M[k][j]-=t*M[i][j]
    }
  }
  return M.map(row=>row[n])
}
function fit(train,test,name,target){
  const features=row=>{
    const f=[row.vol,row.sd,row.span,row.entropy,row.peak,Math.log(row.residual),
      Math.log(row.scale),Math.log(row.nu),Math.asinh(row.length**2)]
    if(name.includes('first'))f.push(row.first)
    if(name.includes('ric'))f.push(Math.asinh(row.ric),Math.asinh(row.score_r))
    if(name.includes('sect'))f.push(Math.asinh(row.sect),Math.asinh(row.score_k))
    return f
  }
  const X=train.map(features), cols=tr(X)
  const y=train.map(a=>a[target]), avg=mean(y)
  const center=cols.map(mean),scale=cols.map((c,i)=>
    Math.sqrt(mean(c.map(t=>(t-center[i])**2)))||1)
  const transform=x=>x.map((a,i)=>(a-center[i])/scale[i])
  const z=tr(X.map(transform))
  const A=z.map((a,i)=>z.map((b,j)=>dot(a,b)+(i===j?3:0)))
  const slope=solve(A,mul(z,y.map(t=>t-avg)))
  return test.map(r=>avg+dot(slope,transform(features(r))))
}
function predict(train,test,name,target){
  if(train!==test)return fit(train,test,name,target)
  const n=test.length/8
  return range(8,k=>fit(train.filter((_,i)=>Math.floor(i/n)!==k),
    test.slice(n*k,n*(k+1)),name,target)).flat()
}
function quantile(a,p){
  const x=Array.from(a).sort((a,b)=>a-b), pos=p*(x.length-1)
  return x[Math.floor(pos)]+(pos%1)*(x[Math.ceil(pos)]-x[Math.floor(pos)])
}
const median=x=>quantile(x,.5)
function rank(x){
  const sorted=x.slice().sort((a,b)=>a-b)
  return x.map(v=>(sorted.indexOf(v)+sorted.lastIndexOf(v))/2-(x.length-1)/2)
}
const rho=(a,b)=>dot(unit(rank(a)),unit(rank(b)))
function paired(base,extended){
  const n=base.length
  let seed=84695
  const samples=range(10000,()=>{
    let a=0,b=0
    for(let j=0;j<n;j++){
      seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5
      const k=Math.floor((seed>>>0)*n/4294967296)
      a+=base[k];b+=extended[k]
    }
    return 100*(1-b/a)
  })
  return {mae:mean(extended),pct:100*(1-mean(extended)/mean(base)),
    ci:[quantile(samples,.025),quantile(samples,.975)]}
}
function analysis(train,test){
  const get=key=>test.map(r=>r[key]), n=test.length
  const result={n, transfer:train!==test}
  for(const key of ['small','first','large']){
    const y=get(key)
    const cases=key==='first'?['base','ric','sect']:['base','ric','sect','first','first_ric','first_sect']
    const err={}
    for(const name of cases){
      const p=predict(train,test,name,key)
      err[name]=y.map((a,i)=>Math.abs(a-p[i]))
    }
    const positive=y.filter(a=>a>0).length
    const s={positive,majority:Math.max(n-positive,positive)/n,
      median:median(y),base_mae:mean(err.base),zero_mae:mean(y.map(Math.abs))}
    for(const name of cases.slice(1))s[name]=paired(name.includes('_')?err.first:err.base,err[name])
    for(const score of ['score_r','score_k']){
      const x=get(score)
      s[score]={rho:rho(x,y),median:median(x),
        correct:x.filter((a,i)=>Math.sign(a)===Math.sign(y[i])).length,
        mae:mean(y.map((a,i)=>Math.abs(a-x[i])))}
    }
    result[key]=s
  }
  result.layers=[2,3,4,5].map(l=>({l,entropy:median(get('H'+l)),gain:median(get('gain'+l))}))
  result.maxOrth=Math.max(...get('orth'))
  result.maxGramError=Math.max(...get('maxError'))
  result.firstFinalRho=rho(get('first'),get('small'))
  result.medianStep=median(get('length'))
  result.medianRadiusDifference=median(test.map(r=>Math.abs(r.small-r.large)))
  result.radiusSignChanges=test.filter(r=>r.small*r.large<0).length
  return result
}
function report(all){
  if(all.length!==192)throw Error('incomplete')
  const train=all.slice(0,128)
  return {stories:analysis(train,train),plays:analysis(train,all.slice(128))}
}
function csv(rows){
  const cols=Object.keys(rows[0])
  return [cols.join(','),...rows.map(r=>cols.map(k=>r[k]).join(','))].join('\n')+'\n'
}


function reference(net,ts,ref){
  let err=0, ricError=0
  for(let i=0;i<ref.length;i++){
    const [entropy0,peak0,R]=ref[i]
    const x=net.trace(ts[i].slice(0,24-i%2)).states[5]
    const p=net.lens(x)
    err=Math.max(err,Math.abs(entropy(p)-entropy0),Math.abs(Math.max(...p)-peak0))
    if(i<4){
      const s=p.map(Math.sqrt)
      const X=tr(net.W).map(col=>{
        const m=dot(p,col)
        return col.map((z,j)=>(z-m)*s[j])
      })
      const Q=qr(X).Q, v=unit(mul(tr(X),rms(x)))
      const {ric}=curvature(Q,s,v,[Q[0]])
      ricError=Math.max(ricError,Math.abs(ric-R))
    }
  }
  if(!(err<1e-10 && ricError<1e-7))throw Error('reference: '+[err,ricError])
  return {contexts:ref.length,entropyPeakMaxError:err,ricciCases:Math.min(ref.length,4),ricciMaxError:ricError}
}

function signs(train,test){
  const n=test.length
  const forecasts={plainRic:test.map(r=>r.score_r),
    alwaysShrink:test.map(()=>-1),positive:test.map(()=>1),
    firstGain:test.map(r=>r.first), base:predict(train,test,'base','small'),
    augmented:predict(train,test,'ric','small'), one:predict(train,test,'first','small')}
  const score={}
  const hit=a=>a.map((v,i)=>Number(Math.sign(v)===Math.sign(test[i].small)))
  const total=a=>a.reduce((x,y)=>x+y)
  const ref=hit(forecasts.plainRic)
  for(const [key,p] of Object.entries(forecasts)){
    const h=hit(p)
    const wins=total(h.map((v,i)=>Number(ref[i]>v)))
    const losses=total(h.map((v,i)=>Number(ref[i]<v)))
    let seed=762153
    const changes=range(10000,()=>{
      let v=0
      for(let j=0;j<n;j++){
        seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5
        const k=Math.floor((seed>>>0)*n/4294967296)
        v+=ref[k]-h[k]
      }
      return 100*v/n
    })
    score[key]={correct:total(h),wins,losses,ci_points:[quantile(changes,.025),quantile(changes,.975)]}
  }
  const strata={}
  if(train===test){
    for(const parity of [0,1]){
      const group=test.filter(x=>x.id%2===parity)
      strata[parity===0?'period':'trimmed']={n:group.length,
        growth:group.filter(q=>q.small>0).length,
        correct:group.filter(q=>q.score_r*q.small>0).length,
        rho:rho(group.map(q=>q.score_r),group.map(q=>q.small))}
    }
  }
  return {score,strata}
}

// Post hoc matched follow-up. Keep the seed tied to the story, remove the final period.
function matched(full,cropped){
  const original=full.filter(r=>r.id%2===0)
  if(original.length!==64 || cropped.length!==64 || !original.every((r,i)=>r.id===cropped[i].id))
    throw Error('unpaired controls')
  const diff=k=>original.map((r,i)=>cropped[i][k]-r[k])
  const describe=rows=>{
    const v=k=>rows.map(r=>r[k])
    return {gain:median(v('small')),predictedGrow:rows.filter(r=>r.score_r>0).length,
      grow:rows.filter(r=>r.small>0).length, correct:rows.filter(r=>r.score_r*r.small>0).length,
      rho:rho(v('score_r'),v('small')),entropy:median(v('entropy'))}
  }
  const growth=diff('small'), pred=diff('score_r')
  return {withPeriod:describe(original),withoutPeriod:describe(cropped),
    medianDelta:median(growth),deltaPositive:growth.filter(v=>v>0).length,
    rhoDelta:rho(growth,pred),correctDelta:growth.filter((a,i)=>a*pred[i]>0).length,
    changed:original.filter((r,i)=>r.small*cropped[i].small<0).length}
}

// Command-line runner. Numerical core above also runs in a standalone V8 isolate.
if(typeof require!=='undefined' && require.main===module){
  const fs=require('node:fs'),path=require('node:path')
  const {createHash}=require('node:crypto')
  const read=name=>fs.readFileSync(path.join(__dirname,'..',name))
  if(process.argv.includes('--check-results')){
    const loadCSV=file=>{
      const [header,...lines]=read('propagate/'+file).toString().trim().split(/\r?\n/)
      const keys=header.split(',')
      return lines.map(l=>{
        const values=l.split(',').map(Number)
        if(values.length!==keys.length || !values.every(Number.isFinite))throw Error('invalid CSV')
        return Object.fromEntries(keys.map((k,i)=>[k,values[i]]))
      })
    }
    const a=loadCSV('control260_stories.csv'), b=loadCSV('control260_plays.csv')
    const m=loadCSV('control260_cropped.csv')
    const output={...report([...a,...b]),signs:{stories:signs(a,a),plays:signs(a,b)},matched:matched(a,m)}
    const expected=JSON.parse(read('propagate/control260.json').toString())
    const compare=(x,y,path)=>{
      if(x===y)return
      if(typeof x==='number' && Math.abs(x-y)<1e-10)return
      if(x && y && typeof x==='object' && typeof y==='object'){
        for(const [k,v] of Object.entries(x))compare(v,y[k],path+'.'+k)
        return
      }
      throw Error('Mismatch: '+path)
    }
    compare(output,expected,'scores')
    console.log('PASS: two forecast panels and paired follow-up, using saved measurements.')
    return
  }
  function checked(name,digest){
    const value=read(name)
    if(createHash('sha256').update(value).digest('hex')!==digest)throw Error('wrong digest: '+name)
    return value
  }
  const weights=checked('lm_pretrain/stories260K.bin','b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696')
  const tok=checked('lm_pretrain/tok512.bin','037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312')
  const stories=checked('lm_data/stories_validation.jsonl','5213e1040428f2043ec704e6e4e3eb3bac69ee67e04774a9db20e8d9b2ef573b')
    .toString().trim().split('\n').map(line=>JSON.parse(line).text)
  const plays=checked('lm_data/input.txt','86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed').toString()
  const encode=tokens(tok), net=network(weights)
  if(String(encode('Once upon a time'))!=='1,403,407,261,378')throw Error('BPE mismatch')
  const [ts,sh]=panels(encode,['',...stories].join('<|endoftext|>'),plays)
  const refs=read('tail/pairs.csv').toString().trim().split('\n').filter(l=>l.startsWith('260K,'))
    .map(l=>[5,6,12].map(i=>Number(l.split(',')[i])))
  if(refs.length!==48)throw Error('Expected 48 reference cases')
  const validation=reference(net,ts,refs)
  const rows=range(192,j=>{
    const id=j<128?48+j:j-128
    return measure(net,j<128?ts[id].slice(0,24-id%2):sh[id],id,Number(j>=128))
  })
  const train=rows.slice(0,128)
  const results={validation,...report(rows),signs:{stories:signs(train,train),plays:signs(train,rows.slice(128))}}
  const cropped=range(64,i=>measure(net,ts[48+2*i].slice(0,23),48+2*i,0))
  results.matched=matched(train,cropped)
  const save=(file,data)=>fs.writeFileSync(path.join(__dirname,file),data)
  save('control260_cropped.csv',csv(cropped))
  save('control260_stories.csv',csv(rows.slice(0,128)))
  save('control260_plays.csv',csv(rows.slice(128)))
  save('control260.json',JSON.stringify(results,null,2)+'\n')
  console.log(results)
}

