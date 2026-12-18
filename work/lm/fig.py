from net import D,np,read
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titleweight':'bold','axes.labelcolor':'#324554','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.facecolor':'#f8f9f7','figure.facecolor':'#f8f9f7','text.color':'#122e3d','xtick.color':'#476071','ytick.color':'#476071'})
z=read('evolution.csv')
fig,axes=plt.subplots(2,2,figsize=(11,7.3))
fig.subplots_adjust(left=.085,right=.963,bottom=.146,top=.735,hspace=.48,wspace=.26)
fig.text(.045,.941,'RICCIGUARD     /     ЛОКАЛЬНЫЙ ЭКСПЕРИМЕНТ',color='#08796c',weight='bold',size=10)
fig.text(.045,.868,'Как меняется геометрия при запоминании текста',fontsize=20,weight='bold')
for x,col,lab in [(.05,'#04786b','33 461 окно обучения'),(.355,'#be4d24','Повторение 192 окон')]:
    fig.add_artist(Line2D([x,x+.034],[.814,.814],color=col,lw=3,transform=fig.transFigure))
    fig.text(x+.046,.807,lab,fontsize=11.2)
fig.text(.688,.807,'Среднее по 12 инициализациям',size=10.4,color='#48606d')
for ax,(name,title,unit) in zip(axes.ravel(),[('test','Ошибка прогноза на тесте','NLL'),('test_kl','Чувствительность к замене символа','KL'),('or_mean','Средняя кривизна Риччи','κ'),('entropy','Энтропия отклика','нат')]):
    ax.set_title(title+'  ·  '+unit,loc='left',pad=10,fontsize=12)
    ax.grid(axis='y',color='#d8e0de',lw=.8)
    ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
    times=np.arange(0,801,80)
    for regime,c in [('wide','#04786b'),('small','#be4d24')]:
        u=np.array([[float(r[name]) for r in z if r['regime']==regime and int(r['step'])==i] for i in times])
        y=u.mean(1);sd=u.std(1,ddof=1)
        ax.fill_between(times,y-sd,y+sd,color=c,alpha=.12,lw=0)
        ax.plot(times,y,color=c,lw=2.4,marker='o',ms=4)
    if name=='or_mean':ax.axhline(0,color='#87929a',lw=1,ls=':')
    ax.set_xlim(-4,806);ax.set_xticks(np.arange(0,801,200))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('.',',')))
fig.text(.046,.056,'По горизонтали — шаг обучения. Полосы показывают одно стандартное отклонение между запусками.',fontsize=10,color='#3a5663')
fig.text(.046,.026,'Одинаковые начальные веса внутри каждой пары. Измерения на 11 этапах обучения символьного трансформера.',fontsize=10,color='#3a5663')
fig.savefig(D/'Training.png',dpi=150)
