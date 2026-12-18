"""Plot the main comparison and the independent follow-up from numeric summaries."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
s=json.loads((HERE/"scores.json").read_text())
t=json.loads((HERE/"transfer.json").read_text())
blue,teal,ink,muted,red="#295696","#007769","#132943","#50657a","#b33f35"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,
                     "axes.labelcolor":ink,"xtick.color":muted,"ytick.color":ink})
fig=plt.figure(figsize=(12.2,7.8),facecolor="white")
fig.text(.065,.934,"Насколько точнее прогноз изменения объёма Фишера?",fontsize=20,weight="bold")
fig.text(.065,.887,"Выигрыш в MAE относительно прежнего метода с top-k и независимыми направлениями",color=muted,fontsize=12)
labels=["15M","42M","110M"]
for idx,(domain,title,limits) in enumerate([("stories","TinyStories",( -12,39)),("plays","Шекспир без калибровки",(-116,116))]):
    left=.092+.48*idx
    ax=fig.add_axes([left,.586,.369,.202])
    fig.text(left,.811,title,weight="bold",fontsize=13.5)
    ax.set_xlim(*limits)
    ax.set_ylim(-.5,2.5)
    ax.axvline(0,color="#708493",lw=1,ls="--")
    for j,label in enumerate(labels):
        a=s[label+"_"+domain]["primary"]
        x=a["pct"]
        c=red if x<0 else teal
        lo,hi=a["ci"]
        ax.plot([lo,hi],[2-j,2-j],color=c,lw=2.3,solid_capstyle="round")
        ax.scatter(x,2-j,s=75,color=c,edgecolor="white",zorder=3)
        ax.text(x,2-j+.18,f"{x:+.1f}%".replace(".",","),ha="center",color=c,weight="bold")
    ax.set_yticks([2,1,0],labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis="x",color="#e2e8ee",lw=.8)
    ax.set_axisbelow(True)
fig.text(.065,.494,"Линии показывают парные 95%-е интервалы. Значения правее нуля означают снижение ошибки. Шкалы различаются.",fontsize=10,color=muted)
fig.text(.065,.412,"Проверка поправки на 128 других фрагментах Шекспира",fontsize=15,weight="bold")
fig.text(.065,.368,"Средняя абсолютная ошибка по каждой модели. Меньшее значение лучше.",color=muted,fontsize=11.5)
ax=fig.add_axes([.09,.116,.84,.17])
for i,label in enumerate(labels):
    r=t[label]["potential_path"]
    v=t[label]["matched_top"]
    vals=[r["raw"],r["calibrated"],v["calibrated"],t[label]["top_independent"]["calibrated"]]
    for j,(value,name,c) in enumerate(zip(vals,["Потенциал","Потенциал + поправка","Top-k с путём + поправка","Прежний метод + поправка"],["#9cb6cf",teal,blue,"#655082"])):
        x=i+(j-1.5)*.198
        ax.bar(x,value,width=.17,color=c,label=name if not i else None)
        ax.text(x,value+.007,f"{value:.3f}".replace(".",","),ha="center",fontsize=10.4,weight="bold")
ax.set_xticks(np.arange(3),labels)
ax.set_ylim(0,ax.get_ylim()[1]*1.19)
ax.set_yticks([])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=6)
ax.axhline(0,color="#adbdc8",lw=.8)
ax.legend(loc="upper center",bbox_to_anchor=(.5,1.31),ncol=4,frameon=False,fontsize=9.6,columnspacing=1.5)
fig.text(.065,.030,"К каждому прогнозу прибавляем среднюю разницу между измерением и прогнозом на 16 других отрывках.",fontsize=10,color=muted)
fig.savefig(HERE.parents[1]/"docs"/"Integrability.png",dpi=154)
