from results import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator
blue='#007467';red='#b64c23';ink='#143446';muted='#465f6c';paper='#f7f8f4'
mpl.rcParams.update({'text.color':ink,'font.family':'DejaVu Sans','axes.labelcolor':muted,'axes.edgecolor':'#cbd6d6',
 'xtick.color':muted,'ytick.color':muted,'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False})
fig,axs=plt.subplots(2,2,figsize=(12,8.35),facecolor=paper)
fig.subplots_adjust(left=.078,right=.963,top=.78,bottom=.126,wspace=.265,hspace=.69)
fig.text(.053,.932,'Когда знак кривизны меняется',weight='bold',size=22)
fig.text(.053,.881,'Проекция Риччи вдоль градиента энтропии зависит от контекста и от поперечных направлений.',color=muted,size=11.8)
def dec(v):return ('%g'%round(v,3)).replace('.',',').replace('-','−')
titles=[('01   Одна геодезическая, две модели','Прогнозы на оси совпадают во всех точках'),('02   Окончание текста в Stories15M','Число положительных проекций из 256'),
        ('03   Ориентация при обучении','Средний процентиль среди смен знаков координат'),('04   Редкие токены в Stories260K','Медианная нормированная скалярная кривизна')]
for ax,(title,subt) in zip(axs.flat,titles):
 ax.set_facecolor(paper);ax.grid(axis='y',color='#dbe0de',lw=.8);ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
 ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:dec(x)));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:dec(x)))
 ax.yaxis.set_major_locator(MaxNLocator(5))
 ax.text(0,1.19,title,fontsize=13.1,weight='bold',transform=ax.transAxes);ax.text(0,1.065,subt,fontsize=9.9,color=muted,transform=ax.transAxes)
a,b,c,d=axs.flat
z=read('pair_example.csv')
a.axhline(0,color='#9daeb2',lw=.9);a.axvline(1,color='#9daeb2',ls=':',lw=.9)
for k,color,label,ms in [('K_A',blue,'A  +7/64','o'),('K_B',red,'B  −9/64','s')]:
 a.plot(arr(z,'s'),arr(z,k),c=color,lw=2.3,label=label)
 a.plot(1,arr(z,k)[240],marker=ms,c=color,ms=7)
a.set_xlabel('Координата s на оси');a.set_xticks([-1.4,-.7,0,.7,1,1.4]);a.set_ylim(-.32,.23)
a.legend(loc='lower left',bbox_to_anchor=(.19,-.01),frameon=True,facecolor=paper,edgecolor=paper,title='При s = 1',fontsize=9,title_fontsize=9)
z=sub(read('entropy_control.csv'),model='15M',key='positive')
for off,key,clr,title in [(-.185,'short_positive',blue,'С точкой'),(.185,'cut_positive',red,'Без точки')]:
 h=arr(z,key)
 b.bar(np.arange(2)+off,h,color=clr,width=.335,label=title)
 for i,n in enumerate(h):b.text(i+off,n+5,str(int(n)),ha='center',color=ink,weight='bold',size=11)
b.set_xticks([0,1],['Исходные прогнозы','Равные энтропии']);b.set_ylim(0,346);b.set_yticks([0,64,128,192,256])
b.legend(frameon=False,loc='upper center',ncol=2,fontsize=9);b.set_xlabel('Одинаковая длина контекста в 23 токена')
for reg,color,name,ms in [('wide',blue,'33 461 окно','o'),('small',red,'192 окна','s')]:
 z=sub(read('tstage_summary.csv'),panel='all',regime=reg)
 c.plot(arr(z,'step'),arr(z,'grad_vs_sign')*100,c=color,lw=2.3,label=name,marker=ms,ms=4.5)
c.legend(frameon=False,loc='lower right',ncol=2,fontsize=9);c.set_xlabel('Шаг обучения');c.set_ylim(0,105);c.set_yticks([0,25,50,75,100]);c.set_xticks([0,160,320,480,640,800])
z=[r for r in read('head_drop_summary.csv') if r['condition'] in ('full','top')]
vals=arr(z,'K');x=np.arange(len(z))
d.plot(x,vals,c=blue,lw=2.3,marker='o',ms=4.5);d.axhline(0,c=muted,lw=.8,ls=':')
d.scatter([x[-1]],[vals[-1]],c=red,s=55,zorder=3)
d.set_xticks(x,[r['rule'] if j else '512' for j,r in enumerate(z)]);d.set_xlabel('Число сохранённых токенов, отдельные опыты')
d.text(0,-133,'−155,8',weight='bold',color=blue);d.text(7.7,1,'+0,25',weight='bold',color=red,ha='right',va='bottom')
d.set_ylim(-170,27);d.set_yticks([-150,-100,-50,0])
fig.text(.05,.037,'В опыте 04 для каждого контекста оставлены наиболее вероятные токены. При 65 токенах получается полный симплекс.',color=muted,size=9.8)
fig.savefig(OUT/'Ricci_Controls.png',dpi=145,facecolor=paper)
