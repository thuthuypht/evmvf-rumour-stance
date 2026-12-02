import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'analysis')
from style import *
from matplotlib.lines import Line2D
import matplotlib.gridspec as gs
S46='results/P1_event_cv'
O1=pd.read_csv(f'{S46}/TABLE_O1_ONTOLOGY_VS_TRADITIONAL.csv')
O3=pd.read_csv(f'{S46}/TABLE_O3_ONTOLOGY_CONFLICT_TRIAGE.csv')
SUM=json.load(open(f'{S46}/ONTOLOGY_SUMMARY.json'))
AX=pd.read_csv('derived/axiom_reliability.csv')
subs=[('all_test','All posts\n(n=6,636)'),('replies_with_parent','Replies\n(n=6,211)'),('deep_replies(parent!=root)','Deep replies\n(n=2,616)')]
systems=[('BASE_DIRECT','Direct neural',BLUE,'o'),('ONTO_VIEW_ONLY','Ontology view only',ORANGE,'s'),('FUSED_ONTO','Ontology-fused',AQUA,'D'),
         ('FUSED_PARENT_COPY','Parent-copy fused',YELLOW,'^'),('LEARNED_COMBINER','Learned combiner',MAGENTA,'P')]
fig=plt.figure(figsize=(7.16,4.9))
G=gs.GridSpec(2,3,figure=fig,wspace=0.42,hspace=0.78,width_ratios=[1,1,1.05])
def subset_panel(ax,col,colsd,title,letter,ylim):
    panel(ax,letter,-0.22)
    for k,(sid,sl) in enumerate(subs):
        d=O1[O1.subset==sid].set_index('system')
        sh=d.loc['SHUFFLED_ONTO (x20)']
        if col=='ens_macro_f1':
            mu,sd,mx=sh.ens_macro_f1,sh.macro_f1_sd,sh.shuffled_max
            ax.add_patch(plt.Rectangle((k-0.42,mu-2*sd),0.84,4*sd,color='#e9e9e9',lw=0,zorder=0))
            ax.add_patch(plt.Rectangle((k-0.42,mu-sd),0.84,2*sd,color='#d6d6d6',lw=0,zorder=0))
            ax.plot([k-0.42,k+0.42],[mu,mu],color=GRAY,lw=0.8,ls='--',zorder=1)
            ax.plot([k-0.42,k+0.42],[mx,mx],color=INK2,lw=0.6,ls=':',zorder=1)
        for s,(sys_,lab,c,mk) in enumerate(systems):
            r=d.loc[sys_]; x=k-0.32+s*0.16
            ax.plot([x,x],[r[colsd[0]]-r[colsd[1]] if colsd[1] else r[colsd[0]],r[colsd[0]]+r[colsd[1]] if colsd[1] else r[colsd[0]]],color=c,lw=1.6,alpha=0.35)
            ax.scatter(x,r[col],marker=mk,s=22,color=c,edgecolor='white',lw=0.5,zorder=4)
            ax.scatter(x,r[colsd[0]],marker='_',s=22,color=c,lw=0.8,zorder=3)
    ax.set_xticks(range(3)); ax.set_xticklabels([s for _,s in subs],fontsize=5.8)
    ax.set_xlim(-0.55,2.55); ax.set_ylim(*ylim); ax.set_title(title,loc='left')
    ax.grid(axis='x',visible=False)
ax=fig.add_subplot(G[0,0]); subset_panel(ax,'ens_macro_f1',('macro_f1_mean','macro_f1_sd'),'Macro-F1 by conversational depth','a',(0.29,0.57))
ax.set_ylabel('Macro-F1 (marker: 5-seed ensemble;\nbar: seed mean ± SD)',fontsize=6)
ax=fig.add_subplot(G[0,1]); subset_panel(ax,'ens_deny_f1',('deny_f1_mean',None),'Deny F1 by conversational depth','b',(0.0,0.31))
ax.set_ylabel('Deny F1 (marker: ensemble;\ntick: seed mean)',fontsize=6)
h=[Line2D([],[],marker=mk,ls='',color=c,ms=4,label=lab) for _,lab,c,mk in systems]
h+=[plt.Rectangle((0,0),1,1,color='#d6d6d6',label='Shuffled-ontology null (±1/±2 SD)'),Line2D([],[],ls=':',color=INK2,lw=0.7,label='Null maximum (20 shuffles)')]
fig.legend(handles=h,loc='center',bbox_to_anchor=(0.36,0.495),fontsize=5.8,ncol=4,handletextpad=0.4,columnspacing=1.0)
# (c) falsification control
ax=fig.add_subplot(G[0,2]); panel(ax,'c',-0.18)
for k,(sid,sl) in enumerate(subs):
    d=O1[O1.subset==sid].set_index('system'); sh=d.loc['SHUFFLED_ONTO (x20)']; tr=d.loc['FUSED_ONTO']
    mu,sd,mx,p=sh.ens_macro_f1,sh.macro_f1_sd,sh.shuffled_max,sh.empirical_p_true_vs_shuffled
    y=2-k
    xs=np.linspace(mu-3.2*sd,mu+3.2*sd,200); dens=np.exp(-0.5*((xs-mu)/sd)**2)
    ax.fill_between(xs,y,y+0.38*dens,color='#dcdcdc',lw=0)
    ax.plot(xs,y+0.38*dens,color=GRAY,lw=0.6)
    ax.plot([mx,mx],[y,y+0.42],color=INK2,lw=0.8,ls=':')
    ax.plot([tr.ens_macro_f1]*2,[y-0.05,y+0.5],color=AQUA,lw=1.4)
    ax.scatter(tr.ens_macro_f1,y+0.5,marker='D',s=18,color=AQUA,zorder=4)
    ax.scatter(d.loc['BASE_DIRECT'].ens_macro_f1,y-0.08,marker='o',s=14,color=BLUE,zorder=4)
    ax.text(mu+3.3*sd,y+0.12,f'p = {p:.2f}',fontsize=5.6,va='center')
    ax.text(mu-3.3*sd,y+0.12,sl.replace('\n',' '),fontsize=5.8,va='center',ha='right',color=INK2)
ax.set_yticks([]); ax.set_xlabel('Ensemble Macro-F1'); ax.set_xlim(0.30,0.60); ax.set_ylim(-1.5,2.75)
ax.spines['left'].set_visible(False)
ax.set_title('Permutation control: true vs shuffled axioms',loc='left')
ax.legend(handles=[Line2D([],[],color=AQUA,marker='D',ms=3,lw=1.2,label='True ontology (fused)'),Line2D([],[],color=BLUE,marker='o',ls='',ms=3,label='Direct neural'),
                   plt.Rectangle((0,0),1,1,color='#dcdcdc',label='Null, Gaussian approx.'),Line2D([],[],ls=':',color=INK2,label='Null maximum')],
          loc='lower right',fontsize=5.8,borderaxespad=0.1,ncol=2,columnspacing=0.8)
# (d) axiom reliability
ax=fig.add_subplot(G[1,0:2]); panel(ax,'d',-0.085)
A=AX[AX.n>=10].sort_values('n',ascending=False).reset_index(drop=True)
stc={'comment':GRAY,'support':BLUE,'query':YELLOW,'deny':RED}
relab={'neutralTo':'neutral','agreesWith':'agree','asksEvidenceOf':'ask','disagreesWith':'disagree'}
pab={'commentsOn':'C','supports':'S','queries':'Q','denies':'D'}
for i,r in A.iterrows():
    ax.annotate('',(i,r.onto_acc),(i,r.base_acc),arrowprops=dict(arrowstyle='-|>',lw=0.7,color=GREEN if r.onto_acc>r.base_acc else RED,shrinkA=2,shrinkB=3,mutation_scale=6))
    ax.scatter(i,r.base_acc,s=16,marker='o',facecolor='white',edgecolor=BLUE,lw=0.8,zorder=4)
    ax.scatter(i,r.onto_acc,s=12+np.sqrt(r.n)*4.2,marker='o',color=stc[r.derived],alpha=0.85,edgecolor='white',lw=0.5,zorder=3)
    ax.scatter(i,r.fused_acc,s=14,marker='D',color=AQUA,edgecolor='white',lw=0.4,zorder=5)
    ax.text(i,0.12,f'{r.n}',fontsize=5.6,ha='center',color=INK2)
lbls=[f"{relab[r.rel]}∘{pab[r.pst]}\n⇒ {r.derived[0].upper()}" for _,r in A.iterrows()]
ax.set_xticks(range(len(A))); ax.set_xticklabels(lbls,fontsize=5.8)
ax.set_ylabel('Accuracy on posts\nfiring the chain',fontsize=6); ax.set_ylim(0.08,1.0); ax.set_xlim(-0.6,len(A)-0.4)
ax.grid(axis='x',visible=False)
h=[Line2D([],[],marker='o',ls='',mfc='white',mec=BLUE,ms=4,label='Direct neural (same posts)'),
   Line2D([],[],marker='D',ls='',color=AQUA,ms=3.5,label='Ontology-fused'),]
h+=[Line2D([],[],marker='o',ls='',color=c,ms=5,label=f'Derived = {k} (area ∝ n)') for k,c in stc.items()]
ax.legend(handles=h,loc='upper right',ncol=3,fontsize=5.6,columnspacing=0.8,borderaxespad=0.1)
ax.set_title('Per-axiom reliability of fired chains (arrow: direct → derived)',loc='left')
# (e) triage + weights
sub=gs.GridSpecFromSubplotSpec(2,1,subplot_spec=G[1,2],hspace=0.9,height_ratios=[1,1.05])
ax=fig.add_subplot(sub[0]); panel(ax,'e',-0.22,1.12)
W=np.zeros((5,3)); seeds=[7,42,123,2024,3407]
for r in SUM['fusion_weights_direct_vs_onto']: W[seeds.index(r['seed']),r['fold']]=r['w_direct_onto'][1]
from matplotlib.colors import LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('o',['#fff3ec','#f9b48f','#f47230','#a8410f'])
im=ax.imshow(W,cmap=cm,vmin=0.15,vmax=0.6,aspect='auto')
for i in range(5):
    for j in range(3): ax.text(j,i,f'{W[i,j]:.2f}',ha='center',va='center',fontsize=5,color='white' if W[i,j]>0.45 else INK)
ax.set_xticks(range(3)); ax.set_xticklabels(['fold 0','fold 1','fold 2'],fontsize=5.8); ax.set_yticks(range(5)); ax.set_yticklabels([f's{s}' for s in seeds],fontsize=5.8)
ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]
ax.set_title('Fitted ontology weight $w_{onto}$',loc='left',fontsize=6.5)
cb=fig.colorbar(im,ax=ax,fraction=0.06,pad=0.03); cb.ax.tick_params(labelsize=4.8); cb.outline.set_linewidth(0.3)
ax=fig.add_subplot(sub[1]); panel(ax,'f',-0.22,1.12)
r1=O3.set_index('flag_rule')
labs=['Error rate\nin flagged','Deny errors\ncaught','Support errors\ncaught']
cf=r1.loc['ONTOLOGY_CONFLICT']; lc=r1.loc['LOW_CONFIDENCE_SAME_BUDGET']
vals_c=[cf.base_error_rate_in_flagged*100,cf.deny_errors_caught,cf.support_errors_caught]
vals_l=[lc.base_error_rate_in_flagged*100,lc.deny_errors_caught,lc.support_errors_caught]
x=np.arange(3)
ax.bar(x-0.19,vals_c,0.36,color=AQUA,label='Ontology conflict',edgecolor='white',lw=0.5)
ax.bar(x+0.19,vals_l,0.36,color=GRAY,label='Low confidence',edgecolor='white',lw=0.5)
for i in range(3):
    ax.text(x[i]-0.19,vals_c[i]+2,f'{vals_c[i]:.1f}' if i==0 else f'{int(vals_c[i])}',fontsize=5.5,ha='center')
    ax.text(x[i]+0.19,vals_l[i]+2,f'{vals_l[i]:.1f}' if i==0 else f'{int(vals_l[i])}',fontsize=5.5,ha='center')
ax.set_xticks(x); ax.set_xticklabels(labs,fontsize=5.5); ax.set_ylim(0,155); ax.tick_params(axis='y',labelsize=5)
ax.set_title(f'Triage, equal {cf.review_fraction*100:.1f}% budget; AUROC '+f'{cf["error_detection_auroc_confidence"]:.3f}→{cf["error_detection_auroc_confidence+conflict"]:.3f}',loc='left',fontsize=6.0)
ax.legend(fontsize=5.5,loc='upper left',ncol=2,borderaxespad=0.1,columnspacing=0.8)
ax.grid(axis='x',visible=False)
save(fig,'F5_ontology')
