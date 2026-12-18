"""Rebuild the figure directly from the saved numerical results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
load = lambda name: json.loads((HERE/name).read_text("utf8"))
base, diag, hold, mass = map(load, ["comparison.json","diagnostics.json","holdout.json","mass_control.json"])
ink, muted, grid = "#122e44", "#4b6476", "#dce5eb"
green, blue, warm = "#00796C", "#385CAC", "#AA5929"
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,
    "axes.spines.right":False,"axes.spines.bottom":False,"axes.spines.left":False,
    "axes.labelcolor":muted,"xtick.color":muted,"ytick.color":ink,"font.size":11,
    "xtick.major.size":0,"ytick.major.size":0,"axes.axisbelow":True})
fmt=lambda x,n=2:f"{x:.{n}f}".replace(".",",").replace("-","−")
num=FuncFormatter(lambda x,pos:f"{x:g}".replace(".",",").replace("-","−"))
fig=plt.figure(figsize=(14,10),facecolor="white")
fig.text(.038,.947,"Где сжимается пучок возмущений?",size=23,weight="bold",color=ink)
fig.text(.038,.907,"Stories42M   /   восемь направлений после блока 4   /   полный словарь из 32 000 токенов",
         size=12,color=muted)
def heading(x,y,t,sub):
    fig.text(x,y,t,color=ink,size=14,weight="bold")
    fig.text(x,y-.032,sub,color=muted,size=10.4)

heading(.038,.841,"1    Даёт ли Риччи выигрыш?","Снижение MAE, %. Линии показывают 95%-е интервалы.")
ax=fig.add_axes([.171,.568,.284,.205])
tags=["mid42","sh42","early42","mid15","mid110"]
ax.set_yticks(range(5),["42M · истории","42M · Шекспир","42M · блок 2","15M · истории","110M · истории"])
ax.set_xlim(-13.1,2.4)
ax.set_xticks([-12,-9,-6,-3,0])
ax.xaxis.set_major_formatter(num)
ax.grid(axis="x",color=grid)
ax.axvline(0,c=ink,lw=1)
ax.set_ylim(4.55,-.55)
ax.tick_params(pad=7)
for i,t in enumerate(tags):
    m=base[t]["small"]["ric"]
    c=[green,blue,muted,muted,muted][i]
    ax.plot(m["ci"],[i,i],color=c,lw=2.7,solid_capstyle="round")
    ax.scatter(m["pct"],i,color=c,s=62,edgecolor="white",linewidth=.9,zorder=3)
    ax.text(1.02,i,fmt(m['pct']),ha="left",va="center",color=c,weight="bold",transform=ax.get_yaxis_transform())
heading(.545,.841,"2    Как меняется масштаб по слоям?","Медиана логарифма усиления на одно направление.")
ax=fig.add_axes([.584,.568,.364,.205])
for tag,color,label in [("mid42",green,"TinyStories"),("sh42",blue,"Шекспир")]:
    layers=base[tag]["layers"]
    x=[m["layer"] for m in layers]
    q=np.array([m["gain"] for m in layers])
    ax.fill_between(x,q[:,0],q[:,2],alpha=.10,color=color,lw=0)
    ax.plot(x,q[:,1],color=color,lw=2.7,marker="o",ms=6,label=label)
ax.axhline(0,color=ink,lw=.8,zorder=1)
ax.set_xticks([4,5,6,7,8])
ax.set_yticks([-3,-2,-1,0,1])
ax.yaxis.set_major_formatter(num)
ax.grid(axis="y",color=grid)
ax.tick_params(pad=7)
ax.set_xlabel("Номер блока",labelpad=5)
ax.legend(frameon=False,loc="lower left",fontsize=10)
heading(.038,.449,"3    Из чего складывается эффект?","Средний логарифм усиления. Полный отклик равен сумме вкладов.")
ax=fig.add_axes([.187,.162,.291,.212])
ax.set_yticks([0,1,2],["Производные\nлогитов","Вероятности\nтокенов","Полный отклик"])
ax.set_ylim(2.55,-.55)
ax.set_xticks([-2,-1.5,-1,-.5,0,.5])
ax.set_xlim(-2.39,.94)
ax.xaxis.set_major_formatter(num)
ax.tick_params(pad=7)
ax.grid(axis="x",color=grid)
ax.axvline(0,c=ink,lw=1)
for tag,c,off in [("mid42",green,-.17),("sh42",blue,.17)]:
    for j,key in enumerate(["sensitivity","weighting","total"]):
        v=diag[tag]["means"][key]["avg"]
        ax.barh(j+off,v,height=.26,color=c)
        ax.text(v+(.047 if v>0 else -.047),j+off,fmt(v),ha="left" if v>0 else "right",
                va="center",color=c,weight="bold",size=10)
heading(.545,.449,"4    Оценка по обычному проходу","MAE на 80 новых историях и 64 окнах Шекспира. Меньше — лучше.")
ax=fig.add_axes([.688,.162,.263,.212])
ax.set_yticks([0,1,2],["Базовые признаки\nи финальная статистика","С оценкой Фишера","С массой за топ-k"])
ax.set_ylim(2.55,-.55)
ax.set_xlim(0,1.56)
ax.set_xticks([0,.4,.8,1.2])
ax.xaxis.set_major_formatter(num)
ax.tick_params(pad=7)
ax.grid(axis="x",color=grid)
for tag,c,off in [("test",green,-.17),("plays",blue,.17)]:
    for j,k in enumerate(["strong","fixed","tail"]):
        v=mass[tag]["mae"][k]
        ax.barh(j+off,v,height=.26,color=c)
        ax.text(v+.027,j+off,fmt(v,3),ha="left",va="center",color=c,weight="bold",size=10)
fig.text(.038,.084,"В графиках 2–4 зелёный обозначает TinyStories, синий — Шекспира. Заливка на графике 2 охватывает средние 50% наблюдений.",color=muted,size=10)
fig.text(.038,.052,"В графике 4 обе дополнительные оценки сравниваются с одной базой. Контроль по массе за топ-k добавлен после изучения результатов.",color=muted,size=10)
fig.savefig(HERE.parents[1]/"docs"/"Transformer.png",dpi=150)
