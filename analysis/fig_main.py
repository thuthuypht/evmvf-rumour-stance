import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'analysis')
from style import *
from matplotlib.lines import Line2D
import matplotlib.gridspec as gs
S46='results/P1_event_cv'
T1=pd.read_csv(f'{S46}/TABLE_01_MAIN_RESULTS.csv').set_index('arm')
PS=pd.read_csv(f'{S46}/TABLE_PER_SEED_TEST.csv')
DR=pd.read_csv(f'{S46}/TABLE_01b_DECISION_RULES.csv')
J=pd.read_csv(f'{S46}/TABLE_05_J_SENSITIVITY.csv')
jd=J[J.is_paper_default==True].iloc[0]
REF={'EVCM (frozen)':dict(macro=.5236,deny=.2063,dp=.1784,dr=.2511,wf2=.4287,ev=.4959),
     'EVMVF-F (frozen)':dict(macro=.5245,deny=.2127,dp=.1826,dr=.2598,wf2=.4301,ev=.4963)}
order=['TFIDF_LR','LLM_ZS','LLM_FS','PAIR_CE','REPLY_CE','MV_CCR','MV_DROP','FUSED_NLL_STACK','EVMVF_J']
ens={}
for a in order:
    if a=='EVMVF_J':
        ens[a]=dict(macro=jd.macro_f1,S=jd.support_f1,D=jd.deny_f1,Q=jd.query_f1,C=jd.comment_f1,wf2=jd.weighted_f2,ev=jd.group_balanced_macro_f1,dp=jd.deny_precision,dr=jd.deny_recall)
    else:
        r=T1.loc[a]; ens[a]=dict(macro=r.ens_macro_f1,S=r.ens_support_f1,D=r.ens_deny_f1,Q=r.ens_query_f1,C=r.ens_comment_f1,wf2=r.ens_weighted_f2,ev=r.ens_group_balanced_macro_f1,dp=r.ens_deny_precision,dr=r.ens_deny_recall)
fig=plt.figure(figsize=(7.16,5.0))
G=gs.GridSpec(2,2,figure=fig,width_ratios=[1.0,1.08],height_ratios=[1,1],wspace=0.34,hspace=0.42)
# (a) per-seed strip + ensemble
ax=fig.add_subplot(G[0,0]); panel(ax,'a',-0.30)
ys=np.arange(len(order))
for y,a in zip(ys,order):
    c=ARM_COL[a]
    if a in ['REPLY_CE','PAIR_CE','MV_DROP','MV_CCR']:
        v=PS[(PS.arm==a)&(PS.rule=='odds')].macro_f1.values
        jit=np.linspace(-0.18,0.18,len(v))
        ax.scatter(v,y+jit,s=9,color=c,alpha=0.55,lw=0,zorder=3)
        ax.plot([v.mean()-v.std(ddof=1),v.mean()+v.std(ddof=1)],[y,y],color=c,lw=2.2,alpha=0.35,solid_capstyle='round',zorder=2)
        ax.plot([v.min(),v.max()],[y,y],color=c,lw=0.6,zorder=2)
    if a=='EVMVF_J':
        jv=J.macro_f1.values; ax.scatter(jv,y+np.random.default_rng(0).uniform(-0.2,0.2,len(jv)),s=3,color=c,alpha=0.35,lw=0,zorder=3)
    ax.scatter(ens[a]['macro'],y,marker=ARM_MK[a],s=34 if a!='EVMVF_J' else 60,color=c,edgecolor='white',lw=0.6,zorder=5)
    ax.text(ens[a]['macro']+0.006,y+0.28,f"{ens[a]['macro']:.4f}",fontsize=5.8,color=INK2,va='center')
for k,(n,d) in enumerate(REF.items()):
    ax.axvline(d['macro'],color=INK if k else INK2,ls=(0,(3,2)) if k else ':',lw=0.7,zorder=1)
ax.text(0.5225,len(order)-0.35,'EVCM / EVMVF-F',fontsize=5.8,color=INK,ha='right',rotation=0)
ax.set_yticks(ys); ax.set_yticklabels([ARM_LBL[a] for a in order])
ax.set_xlabel('Macro-F1 (49-event outer test, odds rule)'); ax.set_xlim(0.24,0.60); ax.set_ylim(-0.6,len(order)-0.2)
ax.set_title('Seed runs, ±1 SD band and 5-seed ensemble',loc='left')
# (b) heatmap
ax=fig.add_subplot(G[0,1]); panel(ax,'b',-0.25)
cols=[('S','Support'),('D','Deny'),('Q','Query'),('C','Comment'),('macro','Macro'),('wf2','W-F2'),('ev','Ev-bal.')]
rows=order[::-1]+[]
M=np.array([[ens[a][k] for k,_ in cols] for a in rows])
R=np.array([[REF['EVMVF-F (frozen)'].get({'macro':'macro','D':'deny','wf2':'wf2','ev':'ev'}.get(k,'x'),np.nan) for k,_ in cols]])
M2=np.vstack([M,R])
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('b',['#f4f8fe','#cce3fd','#84b9f3','#338ced','#1b64be','#0e3d7e'])
im=ax.imshow(M2,cmap=cm,vmin=0,vmax=0.95,aspect='auto')
for i in range(M2.shape[0]):
    for j in range(M2.shape[1]):
        v=M2[i,j]
        if np.isnan(v): ax.text(j,i,'–',ha='center',va='center',fontsize=5.8,color=INK2); continue
        ax.text(j,i,f'{v:.3f}'[1:],ha='center',va='center',fontsize=5.8,color='white' if v>0.55 else INK)
# column-wise best outline
for j in range(M.shape[1]):
    i=np.nanargmax(M[:,j]); ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fill=False,ec=INK,lw=1.0))
ax.set_xticks(range(len(cols))); ax.set_xticklabels([c for _,c in cols],rotation=35,ha='right')
ax.set_yticks(range(M2.shape[0])); ax.set_yticklabels([ARM_LBL[a] for a in rows]+['EVMVF-F (frozen)'])
ax.grid(False); ax.axhline(M.shape[0]-0.5,color='white',lw=2)
for s in ax.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=ax,fraction=0.04,pad=0.02); cb.ax.tick_params(labelsize=5.5); cb.outline.set_linewidth(0.4); cb.set_label('F1 / score',fontsize=6)
ax.set_title('Class-wise and aggregate scores (box = column best)',loc='left')
# (c) Macro vs Deny plane with Pareto front (competitive region)
ax=fig.add_subplot(G[1,0]); panel(ax,'c',-0.20)
for a in ['REPLY_CE','PAIR_CE','MV_DROP','MV_CCR']:
    d=PS[(PS.arm==a)&(PS.rule=='odds')]
    ax.scatter(d.macro_f1,d.deny_f1,s=13,color=ARM_COL[a],alpha=0.45,lw=0,marker=ARM_MK[a],zorder=3)
    e=ens[a]
    for _,r in d.iterrows(): ax.plot([r.macro_f1,e['macro']],[r.deny_f1,e['D']],color=ARM_COL[a],lw=0.35,alpha=0.35,zorder=2)
ax.scatter(J.macro_f1,J.deny_f1+np.random.default_rng(1).uniform(-0.0015,0.0015,len(J)),s=7,color=GREEN,alpha=0.35,marker='x',lw=0.5,zorder=3)
pts=[]
for a in order:
    e=ens[a]; pts.append((e['macro'],e['D'],a))
    if e['macro']>0.5:
        ax.scatter(e['macro'],e['D'],s=46 if a!='EVMVF_J' else 90,marker=ARM_MK[a],color=ARM_COL[a],edgecolor='white',lw=0.6,zorder=5)
for n,d in REF.items():
    ax.scatter(d['macro'],d['deny'],s=30,marker='h',color='white',edgecolor=INK,lw=0.8,zorder=5)
ax.text(0.5232,0.2185,'EVCM /\nEVMVF-F',fontsize=5.8,ha='center',va='bottom')
P=sorted(pts,key=lambda t:-t[0]); front=[]; best=-1
for m,dd,a in P:
    if dd>best: front.append((m,dd)); best=dd
front=sorted(front)
fx=[front[0][0]-0.02]+[f[0] for f in front]+[front[-1][0]]; fy=[front[0][1]]+[f[1] for f in front]+[0.15]
ax.plot(fx,fy,color=INK,lw=0.8,ls='--',zorder=4)
ax.fill_between(fx,fy,0.15,color='#efefef',zorder=0,step=None)
ilab={'MV_DROP':(0.0004,0.0055,'right'),'EVMVF_J':(-0.0018,0.0045,'right'),'REPLY_CE':(-0.0018,-0.0085,'right'),'FUSED_NLL_STACK':(0.0005,-0.0105,'left'),'MV_CCR':(-0.0016,-0.0095,'right'),'PAIR_CE':(0.0013,-0.0060,'left')}
for m,dd,a in pts:
    if a in ilab:
        dx,dy,ha=ilab[a]; ax.text(m+dx,dd+dy,ARM_LBL[a],fontsize=5.8,color=INK,ha=ha,zorder=6)
for a,y in [('LLM_FS',0.172),('TFIDF_LR',0.160),('LLM_ZS',0.184)]:
    e=ens[a]; ax.annotate(f"{ARM_LBL[a]} ({e['macro']:.3f}, {e['D']:.3f})",(0.5165,y),(0.5185,y),fontsize=5,va='center',color=INK2,
        arrowprops=dict(arrowstyle='<-',lw=0.5,color=ARM_COL[a]))
ax.text(0.5625,0.168,'dominated region',fontsize=5,color=INK2,ha='right')
ax.text(0.5625,0.161,'(below Pareto front, dashed)',fontsize=5,color=INK2,ha='right')
ax.set_xlabel('Macro-F1'); ax.set_ylabel('Deny F1'); ax.set_xlim(0.5165,0.567); ax.set_ylim(0.15,0.30)
ax.set_title('Macro–Deny trade-off: seeds → ensembles, J grid (×)',loc='left')
# (d) Deny P-R with iso-F1 and decision-rule trajectories
ax=fig.add_subplot(G[1,1]); panel(ax,'d',-0.17)
pp=np.linspace(0.01,0.7,300)
for f in [0.1,0.2,0.3,0.4,0.5]:
    r=f*pp/(2*pp-f); m=(r>0)&(r<=1); ax.plot(pp[m],r[m],color='#c8c8c8',lw=0.5,zorder=1)
    k=np.argmin(abs(pp-0.62)); 
    if m[k]: ax.text(0.62,r[k]+0.01,f'F1={f}',fontsize=5,color=INK2)
for a in ['TFIDF_LR','LLM_ZS','LLM_FS','PAIR_CE','REPLY_CE','MV_CCR','MV_DROP','FUSED_NLL_STACK']:
    d=DR[DR.arm==a].set_index('rule')
    xs=[d.loc[r,'deny_precision'] for r in ['argmax','odds','prior']]; ys_=[d.loc[r,'deny_recall'] for r in ['argmax','odds','prior']]
    ax.plot(xs,ys_,color=ARM_COL[a],lw=0.8,alpha=0.8,zorder=2)
    for r,mk in zip(['argmax','odds','prior'],['o','s','^']):
        ax.scatter(d.loc[r,'deny_precision'],d.loc[r,'deny_recall'],marker=mk,s=14,color=ARM_COL[a],edgecolor='white',lw=0.4,zorder=3)
e=ens['EVMVF_J']; ax.scatter(e['dp'],e['dr'],marker='*',s=70,color=GREEN,edgecolor='white',lw=0.5,zorder=5)
ax.annotate('EVMVF-J',(e['dp'],e['dr']),(0.43,0.33),fontsize=5.8,arrowprops=dict(arrowstyle='-',lw=0.5,color=INK2))
for n,d in REF.items(): ax.scatter(d['dp'],d['dr'],s=24,marker='h',color='white',edgecolor=INK,lw=0.8,zorder=5)
ax.annotate('EVCM / EVMVF-F',(0.18,0.255),(0.03,0.62),fontsize=5.8,arrowprops=dict(arrowstyle='-',lw=0.5,color=INK2))
ax.set_xlabel('Deny precision'); ax.set_ylabel('Deny recall'); ax.set_xlim(0,0.68); ax.set_ylim(0,0.85)
h=[Line2D([],[],marker=m,ls='',color=INK2,ms=3.5,label=l) for m,l in zip(['o','s','^'],['argmax','odds (val-selected)','prior shift'])]
h+=[Line2D([],[],marker=ARM_MK[a],ls='-',lw=0.8,color=ARM_COL[a],ms=3.5,label=ARM_LBL[a]) for a in ['REPLY_CE','PAIR_CE','MV_DROP','MV_CCR','FUSED_NLL_STACK','LLM_FS','LLM_ZS','TFIDF_LR']]
ax.legend(handles=h,loc='upper right',ncol=2,fontsize=5.6,handlelength=1.6,columnspacing=0.8,borderaxespad=0.2)
ax.set_title('Deny operating points under three decision rules',loc='left')
save(fig,'F3_main')
print({a:round(ens[a]['macro'],4) for a in order}, front)
