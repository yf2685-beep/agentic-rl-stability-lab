"""Regenerate publication figures from the archived CSVs (no training needed)."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
P=Path(__file__).resolve().parent
F=P/'figures'; F.mkdir(exist_ok=True)
methods=['CISPO','GSPO']
colors={'CISPO':'#C05A27','GSPO':'#245C9F','Initial Model':'#79818B'}
tr={m:pd.read_csv(P/'results'/m/'training_log.csv') for m in methods}
ev={m:pd.read_csv(P/'results'/m/'evaluation_log.csv') for m in methods}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.dpi':150,'pdf.fonttype':42})
def finish(fig,ax,name,note):
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.text(.12,.015,note,fontsize=8,color='#4B5563',ha='left')
    fig.tight_layout(rect=(0,.055,1,1))
    for ext in ['png','pdf']: fig.savefig(F/f'{name}.{ext}',dpi=220,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def curve(name,title,col,ylab,dev=False,pct=False):
    fig,ax=plt.subplots(figsize=(7.2,4.0))
    for m in methods:
        d=(ev if dev else tr)[m]
        ax.plot(d.iteration,d[col],color=colors[m],label=m,lw=2 if dev else 1.4,marker='o' if dev else None,ms=4)
    if dev and col=='success_rate':
        ax.axhline(ev['CISPO'][col].iloc[0],color=colors['Initial Model'],ls='--',lw=1.2,label='Initial model')
    ax.set(title=title,xlabel='Rollout iteration',ylabel=ylab);ax.set_xlim(0,100)
    if pct:ax.yaxis.set_major_formatter(PercentFormatter(1))
    if pct or col in ['reference_kl','off_policy_kl','gradient_norm']:ax.set_ylim(bottom=0)
    ax.legend(frameon=False,ncol=3,loc='best')
    note='Fixed development seeds: 24 maps × 4 rollouts; one training seed.' if dev else 'Raw per-iteration training logs; one training seed (42).'
    if col=='clip_fraction':note='Method-specific clipping definitions and bounds; not a common drift measure.'
    finish(fig,ax,name,note)
curve('success_rate','Development success rate','success_rate','Success rate',True,True)
curve('mean_reward','Development mean episode reward','mean_reward','Mean reward',True)
for name,title,col,label,pct in [('reference_kl','Reference-policy KL','reference_kl','KL (current || reference)',False),('off_policy_kl','Behavior-policy drift','off_policy_kl','KL (behavior || current)',False),('gradient_norm','Gradient norm before clipping','gradient_norm','Gradient norm',False),('clipping_fraction','Active clipping fraction','clip_fraction','Action-weighted fraction',True),('zero_advantage','Zero-advantage fraction','zero_advantage_fraction','Episode fraction',True)]:curve(name,title,col,label,False,pct)
d=pd.read_csv(P/'results/final_test_results.csv');fig,ax=plt.subplots(figsize=(7.2,4.0));bars=ax.bar(d.method,d.success_rate,color=[colors[m] for m in d.method],width=.55);ax.bar_label(bars,labels=[f'{v:.2%}' for v in d.success_rate],padding=4);ax.set(title='Held-out test success rate',ylabel='Success rate',ylim=(0,.24));ax.yaxis.set_major_formatter(PercentFormatter(1));finish(fig,ax,'final_test_comparison','48 held-out map seeds × 4 rollouts = 192 episodes per policy.')
