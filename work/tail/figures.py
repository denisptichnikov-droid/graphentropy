"""Make publication figures using aggregated data. Requires only NumPy and Matplotlib."""
from comparison import ROOT,read,ALL
import numpy as np
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter,MaxNLocator
import sys
DOCS=ROOT.parent.parent/'docs'
def number(x):
    return f'{x:.2g}'.replace('.',',')
ink='#132F44';faint='#456479';edge='#DCE7EC';blue='#1263A2';red='#B73736';gold='#Af6C0D';teal='#087568'
style={'font.family':'DejaVu Sans','axes.labelcolor':ink,'axes.edgecolor':edge,
       'axes.titlelocation':'left','axes.spines.top':False,'axes.spines.right':False,
       'xtick.color':faint,'ytick.color':faint,'text.color':ink,'figure.facecolor':'white',
       'font.size':10.2,'axes.titlesize':13,'axes.titleweight':'bold','axes.labelsize':10.5,
       'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True}
plt.rcParams.update(style)
names=dict(zip(ALL,['Stories260K','Stories15M','Stories42M','Stories110M','SmolLM2 135M','GPT-2 124M int8']))
def labels(s,r1,r2):
    return [Line2D([0],[0],label=l,marker='o',ms=7,lw=0,color=c) for c,l in [(blue,s),(teal,r1),(gold,r2)]]
def effects(out):
    stats=json.loads((ROOT/'comparison.json').read_text('utf8'))
    use=[k for k in ALL if k in stats];ys=np.arange(len(use))[::-1]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,6.35),gridspec_kw={'width_ratios':[1.48,1]})
    fig.subplots_adjust(left=.151,right=.96,bottom=.228,top=.75,wspace=.139)
    fig.text(.044,.915,'Как редкие токены влияют на кривизну Риччи',fontsize=19,weight='bold')
    fig.text(.044,.856,'Хвост содержит до 0,1% вероятности следующего токена. По 48 парных измерений на модель.',color=faint,fontsize=11.4)
    a.set_title('Медиана абсолютного сдвига',pad=14)
    b.set_title('Сколько раз сменился знак',pad=14)
    for ax in [a,b]:
        ax.set_ylim(-.6,len(use)-.4)
        ax.set_yticks(ys)
        ax.grid(axis='x',color=edge,linewidth=.7)
        ax.spines['left'].set_visible(False)
        for i in np.arange(.5,len(use)-.5):ax.axhline(i,color=edge,lw=.6,zorder=0)
    a.set_yticklabels([names[k] for k in use],color=ink)
    b.set_yticklabels([])
    a.set_xscale('log')
    a.set_xlim(1e-6,2);a.set_xticks([1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,1])
    a.set_xlabel(r'$|\Delta R_H|$   ·   логарифмическая шкала',labelpad=9)
    b.set_xlim(-.15,49);b.set_xticks([0,8,16,24,32,40,48]);b.set_xlabel('Число контекстов из 48',labelpad=9)
    for trial,color,off in [('top',gold,-.205),('weak',teal,0),('main',blue,.205)]:
        for i,label in zip(ys,use):
            m=stats[label][trial];y=i+off;v=m['abs'];fl=m['sign']
            a.plot(m['ci'],[y,y],color=color,lw=2,solid_capstyle='round')
            a.scatter(v,y,s=45,c=color,edgecolor='white',linewidth=.75,zorder=3)
            b.barh(y,fl,height=.155,color=color,alpha=.94)
            b.text(fl+.65,y,str(fl),color=color,fontsize=9.4,va='center',weight='bold' if trial=='main' else 'normal')
    fig.legend(handles=labels('Сдвиг хвоста на −7','Вес хвоста вдвое меньше','Сдвиг лидера при той же TV'),loc='lower left',bbox_to_anchor=(.034,.073),ncol=3,frameon=False,handletextpad=.2,columnspacing=2)
    fig.text(.044,.044,'Линии показывают 95%-е бутстреп-интервалы медиан. Направление градиента энтропии пересчитывается.',fontsize=9.7,color=faint)
    fig.savefig(out/'Effects.png',dpi=166)
    plt.close(fig)
def prediction(out,lab):
    rr=[r for r in read(ROOT/'prediction_checks.csv') if r['model']==lab]
    if not rr:return
    q=lambda k:np.array([float(i[k]) for i in rr])
    actual,pred,err=q('actual'),q('pred'),q('abs_err')
    p0=q('index')<8
    limit=[min(actual.min(),pred.min()),max(actual.max(),pred.max())]
    span=limit[1]-limit[0];bounds=[limit[0]-.07*span,limit[1]+.07*span]
    fig,(a,b)=plt.subplots(1,2,figsize=(12,5.95))
    fig.subplots_adjust(left=.087,right=.958,bottom=.215,top=.753,wspace=.28)
    fig.text(.043,.904,names[lab]+'   /   Проверка аналитического прогноза',fontsize=19,weight='bold')
    fig.text(.043,.846,'Сдвиг логитов хвоста на −7. Коэффициенты вычислены по исходным весам и вероятностям.',fontsize=11.2,color=faint)
    a.set_title('Прогноз и прямой расчёт',pad=14)
    b.set_title('Абсолютная ошибка по контекстам',pad=14)
    for ax in [a,b]:ax.grid(color=edge,lw=.65)
    a.plot(bounds,bounds,'--',lw=1.2,color=faint,zorder=1)
    a.set_xlim(*bounds);a.set_ylim(*bounds)
    a.set_xlabel(r'Прямой расчёт $R_H$',labelpad=8);a.set_ylabel(r'Квадратичная формула $R_H$',labelpad=7)
    a.xaxis.set_major_locator(MaxNLocator(6));a.yaxis.set_major_locator(MaxNLocator(6))
    b.set_yscale('log');b.set_xlabel('Номер контекста',labelpad=8);b.set_ylabel('Абсолютная ошибка',labelpad=7)
    for mask,color,label in [(~p0,teal,'Дополнительная выборка'),(p0,blue,'Первые восемь')]:
        if not np.any(mask):continue
        a.scatter(actual[mask],pred[mask],s=51,c=color,alpha=.88,edgecolor='white',linewidth=.8,label=label)
        b.scatter(q('index')[mask],err[mask],s=42,c=color,edgecolor='white',linewidth=.7)
    a.legend(frameon=False,loc='upper left',fontsize=9.1)
    b.axhline(np.median(err),lw=1.2,color=gold,ls='--')
    fig.text(.043,.079,f'Знак совпал в {int(q("sign").sum())} из {len(rr)} случаев. Медианная ошибка {number(np.median(err))}, максимальная {number(err.max())}.',fontsize=11,weight='bold')
    fig.text(.043,.037,'Включены входы с числом лидеров от двух до размерности декодера и ненулевой дисперсией логарифмов их вероятностей.',fontsize=9.3,color=faint)
    fig.savefig(out/'Prediction.png',dpi=166)
    plt.close(fig)
if __name__=='__main__':
    out=Path(sys.argv[1]) if len(sys.argv)>1 else DOCS
    out.mkdir(exist_ok=True,parents=True)
    effects(out);prediction(out,sys.argv[2] if len(sys.argv)>2 else '110M')
