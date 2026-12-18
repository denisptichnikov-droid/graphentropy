from summarize import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator
blue='#105a66';red='#c4512a';ink='#102f41';grey='#526872';bg='#f8f8f3'
mpl.rcParams.update({'text.color':ink,'font.family':'DejaVu Sans','axes.labelcolor':grey,'axes.edgecolor':'#cbd6d6',
                     'xtick.color':grey,'ytick.color':grey,'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
fig,axs=plt.subplots(2,2,figsize=(12.5,8.5),facecolor=bg)
fig.subplots_adjust(left=.085,right=.958,top=.795,bottom=.128,wspace=.31,hspace=.64)
fig.text(.06,.935,'Кривизна зависит от уверенности модели',fontweight='bold',size=22)
fig.text(.06,.889,'Tiny Shakespeare   /   12 пар запусков   /   11 состояний на траектории   /   112 контрольных контекстов',color=grey,size=11)
z=load('curves.csv')
for ax in axs.flat:
    ax.set_facecolor(bg);ax.grid(axis='y',color='#dbe0de',lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=7)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:('%g'%round(x,3)).replace('.',',').replace('-','−')))
    ax.yaxis.set_major_locator(MaxNLocator(5))
for ax,key,title,detail in zip(axs.flat[:3],['test','Hmean','scal_norm'],['01   Потери на тесте, NLL','02   Энтропия прогноза H','03   Скалярная кривизна / d(d−1)'],['Ниже — лучше','Наты на следующий символ','Среднее медиан по запускам']):
    ax.text(0,1.175,title,fontsize=13.2,weight='bold',transform=ax.transAxes);ax.text(0,1.053,detail,color=grey,transform=ax.transAxes)
    for r,c,name,marker in [('wide',blue,'33 461 окно','o'),('small',red,'192 окна','s')]:
        u=f(z,regime=r)
        ax.plot(a(u,'step'),a(u,key),color=c,label=name,marker=marker,lw=2.2,markersize=4.5)
    ax.set_xticks(np.arange(0,801,160));ax.set_xlabel('Шаг обучения')
axs[0,0].legend(loc='upper left',bbox_to_anchor=(.075,.99),frameon=False,fontsize=10,handlelength=1.5)
ax=axs[1,1]
ax.text(0,1.175,'04   Разность кривизн на шаге 800',fontsize=13.2,weight='bold',transform=ax.transAxes)
ax.text(0,1.053,'Малая выборка минус широкая, 95%-й интервал',color=grey,transform=ax.transAxes)
ax.axvline(0,color=grey,lw=.8,ls='--');ax.grid(False);ax.grid(axis='x',color='#dbe0de',lw=.8)
for i,(k,c,title) in enumerate([('scal',red,'Исходная'),('match_scal',blue,'С общей температурой для тестовой части')]):
    m=f(load('confidence.csv'),step=800,protocol='calibration',metric=k)[0]
    v,lo,hi=map(float,[m['delta'],m['lo'],m['hi']]);y=1-i
    ax.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o',ms=8,capsize=5,c=c,lw=2.2)
    ax.text(-4.06,y+.26,title,fontsize=10.4,color=ink)
    ax.text(v+(.72 if i==0 else -.28),y,('%+.3f'%v).replace('.',',').replace('-','−'),ha='left' if i==0 else 'right',va='center',color=c,weight='bold',size=12)
ax.set_xlim(-4.25,.78);ax.set_ylim(-.35,1.55);ax.set_yticks([]);ax.set_xticks([-4,-3,-2,-1,0]);ax.set_xticklabels(['−4','−3','−2','−1','0']);ax.set_xlabel('Разность нормированных кривизн')
fig.text(.062,.04,'Температуру для малой выборки подбирали на другой половине контекстов. Порядок вероятностей символов сохранился.',color=grey,size=10)
fig.savefig(HERE/'Fisher_Control.png',dpi=155,facecolor=bg)
