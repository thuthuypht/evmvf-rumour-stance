import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({
 'font.family':['Liberation Serif','DejaVu Serif'],
 'mathtext.fontset':'stix','font.size':7.5,'axes.titlesize':7.8,'axes.labelsize':7.4,
 'xtick.labelsize':6.6,'ytick.labelsize':6.6,'legend.fontsize':6.3,'axes.linewidth':0.6,
 'xtick.major.width':0.5,'ytick.major.width':0.5,'xtick.major.size':2.5,'ytick.major.size':2.5,
 'axes.edgecolor':'#4a4a4a','axes.labelcolor':'#191919','xtick.color':'#4a4a4a','ytick.color':'#4a4a4a',
 'text.color':'#191919','axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':0.45,'axes.axisbelow':True,
 'savefig.dpi':600,'figure.dpi':150,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,
 'pdf.fonttype':42})
BLUE,ORANGE,AQUA,YELLOW,MAGENTA,GREEN,VIOLET,RED='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17','#6a4ce2','#ec4647'
INK,INK2,GRAY='#191919','#666666','#9c9c9c'
ARM_COL={'REPLY_CE':BLUE,'PAIR_CE':ORANGE,'MV_DROP':AQUA,'MV_CCR':YELLOW,'FUSED_NLL_STACK':MAGENTA,'EVMVF_J':GREEN,
         'LLM_ZS':VIOLET,'LLM_FS':VIOLET,'TFIDF_LR':RED}
REF_LBL='EVCM / EVMVF-F (frozen bank)'
ARM_LBL={'REPLY_CE':'REPLY-CE','PAIR_CE':'PAIR-CE','MV_DROP':'MV-DROP','MV_CCR':'MV-CCR','FUSED_NLL_STACK':'NLL-stack',
         'EVMVF_J':'EVMVF-J','LLM_ZS':'LLM zero-shot','LLM_FS':'LLM few-shot','TFIDF_LR':'TF-IDF+LR'}
ARM_MK={'REPLY_CE':'o','PAIR_CE':'s','MV_DROP':'D','MV_CCR':'^','FUSED_NLL_STACK':'P','EVMVF_J':'*','LLM_ZS':'v','LLM_FS':'<','TFIDF_LR':'X'}
def panel(ax,letter,x=-0.16,y=1.06):
    ax.text(x,y,f'({letter})',transform=ax.transAxes,fontsize=8,fontweight='bold',va='bottom',ha='left')
def save(fig,name):
    import os
    out=os.environ.get('FIGOUT','figures')
    fig.savefig(f'{out}/{name}.png',dpi=600,bbox_inches='tight',pad_inches=0.03,facecolor='white')
    plt.close(fig)
