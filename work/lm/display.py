from net import D,np,json,read
def numbers(row):
    d={}
    for k,v in row.items():
        try:d[k]=round(float(v),7)
        except ValueError:d[k]=v
    return d
def pack():
    clouds=json.loads((D/'clouds.json').read_text('utf8'))
    ctrls=read('control.csv')
    if (D/'clouds15.json').exists() and (D/'response15.csv').exists():
        clouds['period15']=json.loads((D/'clouds15.json').read_text('utf8'))
        ctrls+=read('control15.csv')
    for k,a in clouds.items():
        a.pop("text", None)
        for g in a['graphs']:
            items=[r for r in ctrls if r['panel']==k and int(r['layer'])==g['layer']]
            g['stats']=numbers(items[0])
            g['null']=np.mean([float(r['or_mean']) for r in items[1:]])
            g['nullPCA']=np.mean([1-float(r['local_mse'])/float(r['global_mse']) for r in items[1:]])
            if k!='the':
                resp=[r for r in read('stories_response.csv' if k=='period' else 'response15.csv') if int(r['layer'])==g['layer']]
                g['spectrum']={n:float(np.median([float(x[n]) for x in resp])) for n in ('entropy','erank','top_share','fro')}
    return dict(panels=clouds,curves=[numbers(r) for r in read('mean_curves.csv')],forecast=[numbers(r) for r in read('disjoint_forecast.csv') if r['regime']=='both'])
html=r"""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Геометрия языковой модели</title><style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f4;color:#142d3c;font:16px/1.53 system-ui,Arial,sans-serif}
main{width:min(1140px,100%);margin:auto;padding:30px}
header{border-top:4px solid #066c63;padding:24px 0 8px}h1{font-size:clamp(34px,5vw,56px);font-weight:680;letter-spacing:-.04em;margin:12px 0;line-height:1.04}
h2{font-size:28px;line-height:1.2;letter-spacing:-.02em;margin:12px 0}h3{margin:0 0 10px;font-size:17px}
.tag{color:#00685e;letter-spacing:1.5px;font:600 12px monospace}small,.note{font-size:14px;color:#425b66}
p{max-width:950px}section{margin:25px 0;padding-top:20px;border-top:1px solid #cad6d8}
.card{background:#fff;border:1px solid #d5dfe0;border-radius:14px;padding:18px;min-width:0}
.grid{display:grid;grid-template-columns:1.7fr 1fr;gap:14px;margin:12px 0}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
.field{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:15px 0}
button,select{font:inherit;color:inherit;padding:6px 12px;background:white;border-radius:7px;border:1px solid #b7c7cb;cursor:pointer;max-width:100%}button.active{background:#114743;color:white}
canvas{display:block;width:100%;height:420px;cursor:crosshair}.legend{display:flex;align-items:center;gap:12px;flex-wrap:wrap;font-size:13px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
.line{display:flex;justify-content:space-between;gap:8px;padding:8px 0;border-bottom:1px solid #e6eaed;font-size:15px}
b{font-variant-numeric:tabular-nums}blockquote{margin:7px 0;padding:9px 14px;background:#eef5f2;overflow-wrap:anywhere;border-left:3px solid #388671;white-space:pre-wrap}
svg{display:block;width:100%;height:auto}input[type=range]{accent-color:#08695f;flex:1;min-width:140px}
table{width:100%;font-size:15px;font-variant-numeric:tabular-nums;border-collapse:collapse}
th,td{text-align:right;border-bottom:1px solid #dee5e5;padding:10px 12px}th:first-child,td:first-child{text-align:left}
tr.em{background:#dff0eb}tr:last-child td{border-bottom:none}.scroll{overflow-x:auto}
#point{width:100%;margin:12px 0}.plotvalue{font-size:14px;font-weight:600;margin-top:3px}
@media(max-width:790px){main{padding:16px}.grid,.charts{grid-template-columns:1fr}canvas{height:320px}.card{padding:14px}h2{font-size:23px}th,td{font-size:14px;padding:8px}}
</style>
<main><header><span class="tag">RICCIGUARD &nbsp; / &nbsp; ЛОКАЛЬНЫЙ ОПЫТ &nbsp; / &nbsp; 17.12.2026</span>
<h1>Геометрия языковой модели</h1>
<p>Какие контексты модель считает похожими, по скольким направлениям передаётся возмущение и как всё это меняется при обучении? Два разных эксперимента позволяют разделить глубину сети и время обучения.</p></header>
<section><span class="tag">01 &nbsp; / &nbsp; СЛОИ ПРЕДОБУЧЕННОЙ МОДЕЛИ</span><h2>Соседство текстов в скрытом пространстве</h2>
<p>Каждая точка — состояние последней позиции после выбранного блока. У всех 128 фрагментов в группе одинаковый последний токен и длина 24 токена. Выберите точку и переключайте слои, чтобы проследить за одним контекстом.</p>
<div class="field"><select id="panel" aria-label="Группа контекстов"></select><span>Блок</span><span id="layers" class="field"></span></div>
<div class="grid"><div class="card"><div class="legend"><span><i class="dot" style="background:#b5562c"></i>κ &lt; 0</span><span><i class="dot" style="background:#118278"></i>κ ≥ 0</span><span><i class="dot" style="background:#172a4a"></i>Выбранная точка</span></div>
<canvas id="cloud" aria-label="Проекция облака скрытых состояний на две главные компоненты"></canvas>
<small id="var"></small></div>
<div class="card"><h3 id="title"></h3><div id="stats"></div><small id="snote"></small>
<select id="point" aria-label="Номер контекста"></select><blockquote id="context"></blockquote><small id="where"></small></div></div>
<p class="note">Рёбра соединяют шесть ближайших соседей с симметризацией по объединению. Соседи и дискретная кривизна Олливье — Риччи рассчитаны в полном нормированном пространстве. Цвет точки отражает среднее по инцидентным рёбрам. Оси PCA строятся заново для каждого слоя. Видимое перемещение на плоскости нельзя читать как физическую траекторию. Номер контекста указывает его позицию в группе TinyStories V2. Нумерация начинается с единицы.</p>
<div class="card"><h3>Локальная аппроксимация</h3><p id="recon"></p><small>Проверка на других текстах. Для каждой точки по 16 ближайшим опорным точкам строится локальное трёхмерное подпространство. Для сравнения одна общая трёхмерная плоскость строится по 128 опорным точкам. Контроль перемешивает облако с сохранением ковариации до повторной нормировки. Выигрыш локальных плоскостей совместим со сложной структурой облака, но не доказывает гладкость.</small></div>
</section>
<section><span class="tag">02 &nbsp; / &nbsp; ВРЕМЯ ОБУЧЕНИЯ</span><h2>Два режима обучения с нуля</h2>
<p>У символьного трансформера 35 648 параметров. Для каждого режима усреднены 12 инициализаций. Измените шаг, чтобы сопоставить ошибку на новых текстах с геометрией и чувствительностью модели.</p>
<div class="field"><span style="color:#006f66"><b>Широкая выборка</b> · 33 461 окно</span><span style="color:#ae4822"><b>Повторение</b> · 192 окна</span></div>
<div class="field"><label for="step">Шаг</label><input id="step" type="range" min="0" max="800" value="800" step="80"><b id="stepval"></b></div>
<div id="charts" class="charts"></div><p class="note">NLL измеряет среднюю ошибку предсказания следующего символа. KL показывает чувствительность к замене одного символа в недавнем контексте. Кривизна вычислена по 112 состояниям с последним символом «пробел». Энтропия вычислена по квадратам сингулярных значений отклика последней позиции на весь предшествующий контекст. Наты — единицы при естественном логарифме.</p>
</section>
<section><span class="tag">03 &nbsp; / &nbsp; ПРОВЕРКА ГИПОТЕЗЫ</span><h2>Можно ли предсказать следующий шаг?</h2>
<p>Средняя абсолютная ошибка прогноза изменения показателя через 80 шагов. Чем меньше, тем лучше. Показан строгий вариант с отдельными текстами для обучения прогноза и его проверки, с исключением целой пары запусков по начальным весам.</p>
<div class="card scroll"><table><thead><tr><th>Метод прогноза</th><th>Изменение NLL</th><th>Изменение KL</th></tr></thead><tbody id="metrics"></tbody></table></div>
<p>В дополнение к простой истории геометрические признаки помогают прогнозу NLL. Когда известна типичная кривая других запусков, добавка перестаёт давать преимущество. Устойчивого выигрыша для KL не получилось.</p>
<p class="note">Все вычисления и данные для просмотра локальны. Подробные определения, интервалы и ограничения приведены в отчёте.</p></section></main>
<script>
const data=__DATA__, $=x=>document.getElementById(x);
const fmt=(x,n=3)=>Number(x).toFixed(n).replace(".",",");
function node(p,t,s,cl=""){let a=document.createElement(t);a.textContent=s;a.className=cl;p.appendChild(a);return a}
let layer=2,idx=0,coords=[];
for(let [k,label] of [["period","Stories260K · точка"],["the","Stories260K · the"],["period15","Stories15M · точка"]])if(data.panels[k])node($("panel"),"option",label).value=k;
for(let i=0;i<128;i++)node($("point"),"option","Контекст "+(i+1)).value=""+i;
const panel=()=>data.panels[$("panel").value], current=()=>panel().graphs[layer-1];
function draw(){
 const ca=$("cloud"),c=ca.getContext("2d"),scale=window.devicePixelRatio||1,W=ca.clientWidth,H=ca.clientHeight;
 ca.width=W*scale;ca.height=H*scale;c.scale(scale,scale);
 const a=current(),xx=a.points.map(p=>p[0]),yy=a.points.map(p=>p[1]),mm=q=>(Math.min(...q)+Math.max(...q))/2,
 s=Math.min((W-40)/(Math.max(...xx)-Math.min(...xx)),(H-40)/(Math.max(...yy)-Math.min(...yy)));
 coords=a.points.map(([x,y])=>[W/2+(x-mm(xx))*s,H/2-(y-mm(yy))*s]);
 for(let pass=0;pass<2;pass++)for(let [i,j,r] of a.edges){let active=i===idx||j===idx;if(Number(active)!==pass)continue;
 c.lineWidth=active?1.9:.7;c.strokeStyle=active?"#263e62":r<0?"#ae674530":"#20797030";c.beginPath();c.moveTo(...coords[i]);c.lineTo(...coords[j]);c.stroke()}
 for(let i of [...coords.keys(),idx]){const [x,y]=coords[i];c.beginPath();c.arc(x,y,i===idx?7:4,0,Math.PI*2);c.fillStyle=i===idx?"#172a4a":a.node[i]<0?"#b5562c":"#118278";c.fill();c.strokeStyle="white";c.lineWidth=1;c.stroke()}
}
function change(){
 let p=panel();layer=Math.min(layer,p.graphs.length);let g=current(),a=g.stats;
 $("layers").replaceChildren();p.graphs.forEach((v,i)=>{node($("layers"),"button",""+(i+1),layer===i+1?"active":"").onclick=()=>{layer=i+1;change()}});
 $("title").textContent="Блок "+layer+" из "+p.graphs.length;
 $("stats").replaceChildren();
 const stat=(l,r)=>{let item=node($("stats"),"div","","line");node(item,"span",l);node(item,"b",r)};
 stat("Средняя кривизна",fmt(a.or_mean));stat("Кривизна контроля",fmt(g.null));stat("Осей для 90% дисперсии",a.pca90);stat("Согласие локальных осей",fmt(a.local_alignment));
 if(g.spectrum){stat("Энтропия отклика",fmt(g.spectrum.entropy,2)+" нат");stat("Эффективный ранг",fmt(g.spectrum.erank,2));stat("Доля первой моды",fmt(100*g.spectrum.top_share,1)+"%")}
 $("snote").textContent=g.spectrum?"Медианы отклика на позицию за три токена до конца.":"Для этой группы измерена только геометрия.";
 $("var").textContent="Доля дисперсии, видимая на плоскости, — "+fmt(100*g.fraction,1)+"%.";
 $("point").value=""+idx;$("context").textContent="Контекст № "+(idx+1)+" · PCA ("+g.points[idx].map(x=>fmt(x,4)).join(", ")+")";$("where").textContent="Локальная κ = "+fmt(g.node[idx])+" · 6 ближайших точек — "+g.neigh[idx].map(i=>i+1).join(", ");
 $("recon").textContent="Снижение квадратичной ошибки относительно общей плоскости — "+fmt(100*(1-a.local_mse/a.global_mse),1)+"%. В среднем по 10 контрольным облакам — "+fmt(100*g.nullPCA,1)+"%.";
 draw()
}
$("panel").onchange=change;$("point").onchange=()=>{idx=Number($("point").value);change()};window.onresize=draw;
$("cloud").onclick=e=>{let b=$("cloud").getBoundingClientRect();let distances=coords.map(([x,y])=>Math.hypot(x-e.clientX+b.left,y-e.clientY+b.top));idx=distances.indexOf(Math.min(...distances));change()};
function chart(){
 const t=Number($("step").value)/80;$("stepval").textContent=t*80;$("charts").replaceChildren();
 for(let [key,name] of [["test","Ошибка на тесте · NLL"],["test_kl","Чувствительность · KL"],["or_mean","Кривизна Олливье — Риччи"],["entropy","Энтропия отклика · нат"],["smax","Первое сингулярное значение"],["pr","Эффективная размерность облака"]]){
 let a=node($("charts"),"div","","card");node(a,"h3",name);
 let [p,q]=["wide","small"].map(reg=>data.curves.filter(r=>r.regime===reg).map(r=>r[key]));
 const v=[...p,...q],lo=Math.min(...v),hi=Math.max(...v),x=i=>54+i*39,y=v=>138-119*(v-lo)/(hi-lo);
 let svg='<svg viewBox="0 0 470 173" aria-label="'+name+'">';
 for(let z of [lo,(hi+lo)/2,hi])svg+='<path d="M54 '+y(z)+' H444" stroke="#dce4e4"/><text x="49" y="'+(y(z)+4)+'" text-anchor="end" font-size="12" fill="#46606b">'+fmt(z,key==="or_mean"||key==="test_kl"?3:2)+'</text>';
 svg+='<path d="M'+x(t)+' 9 V145" stroke="#3b5365" stroke-dasharray="4 3"/>';
 for(let i of [0,2,4,6,8,10])svg+='<text x="'+x(i)+'" y="160" text-anchor="middle" fill="#46606b" font-size="12">'+(i*80)+'</text>';
 for(let [v,c] of [[p,"#006f66"],[q,"#ae4822"]])svg+='<polyline stroke="'+c+'" stroke-width="2.8" fill="none" points="'+v.map((d,i)=>x(i)+","+y(d)).join(" ")+'"/><circle cx="'+x(t)+'" cy="'+y(v[t])+'" r="5" fill="'+c+'"/>';
 a.insertAdjacentHTML("beforeend",svg+'</svg>');let s=node(a,"div","","plotvalue");node(s,"span","Широкая "+fmt(p[t])+"    ").style.color="#006f66";node(s,"span","Повторение "+fmt(q[t])).style.color="#ae4822";
 }}
for(let [m,label] of [["step_mean","Средняя траектория"],["history","История обучения"],["response","История, спектр и энтропия"],["trio","История и три признака"],["centered_history","Средняя траектория и история"],["centered_trio","Средняя траектория, история и три признака"]]){
 let tr=node($("metrics"),"tr","",m==="centered_history"?"em":"");node(tr,"td",label);for(let t of ["test","test_kl"])node(tr,"td",fmt(data.forecast.find(r=>r.model===m&&r.target===t).mae,5))}
$("step").oninput=chart;change();chart()
</script></html>"""
if __name__=='__main__':
    data=pack()
    (D/'Neural_Geometry.html').write_text(html.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
