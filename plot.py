"""Plot per-round cost from the recorded validation results. Optional."""
from pathlib import Path
import os
import sys
from statistics import mean
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from analyze import rows

def chart(path):
    f=Path(os.environ.get("CJK_FONT","C:/Windows/Fonts/msyh.ttc"))
    if f.exists():
        font_manager.fontManager.addfont(str(f))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(f)).get_name()
    else:
        plt.rcParams['font.family']='Noto Sans CJK SC'
    r=rows(path/'rounds.csv')
    initial=mean(int(i['cost']) for i in rows(path/'baseline_val.csv') if i['kind']=='blocked')
    def series(g,key):
        return [initial]+[mean(float(a[key]) for a in r if a['group']==g and a['round']==str(t)) for t in range(1,6)]
    fig,ax=plt.subplots(figsize=(8.15,3.22))
    fig.subplots_adjust(left=.075,right=.957,top=.81,bottom=.14)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dce2e5',lw=.75)
    for s in ax.spines.values():s.set_visible(False)
    ax.set(ylim=(20,67),xlim=(-.24,5.32),yticks=[20,30,40,50,60],xticks=range(6))
    ax.set_xticklabels(['初始']+['第%d轮'%k for k in range(1,6)])
    ax.tick_params(length=0,pad=6,labelsize=11,colors='#253342')
    ax.set_title('清障验证集平均代价（步）',loc='left',fontsize=12,pad=15)
    for g,key,style,c,label in [('F','blocked_cost','^--','#9b7a51','F 候选'),('F','kept_cost','s-','#a74627','F 保留'),('C','kept_cost','o-','#006569','C 保留')]:
        y=series(g,key)
        ax.plot(range(6),y,style,color=c,lw=1.8 if key=='blocked_cost' else 2.4,markersize=6,label=label)
        for j in ([2,3,4,5] if key=='blocked_cost' else ([0,1,5] if g=='F' else [2,5])):
            ax.annotate('%.2f'%y[j],(j,y[j]),xytext=(0,8 if key!='blocked_cost' else 6),textcoords='offset points',ha='center',color=c,fontsize=10.5)
    ax.legend(frameon=False,ncol=3,loc='lower right',bbox_to_anchor=(1,1.015),fontsize=10.6,columnspacing=1.2,borderaxespad=0)
    fig.savefig(path/'validation.png',dpi=250)
    plt.close(fig)
if __name__=='__main__':
    chart(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))
