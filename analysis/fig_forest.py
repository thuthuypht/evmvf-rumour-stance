import sys, numpy as np, pandas as pd
sys.path.insert(0,'analysis')
from style import *
from matplotlib.lines import Line2D
S46='results/P1_event_cv'; S44='results/P2_fixed_split'
c46=pd.read_csv(f'{S46}/TABLE_02_PAIRED_CONTRASTS.csv'); c46=c46[c46.rule=='odds']
c44=pd.read_csv(f'{S44}/TABLE_02_PAIRED_CONTRASTS.csv'); c44=c44[c44.rule=='odds']
o=pd.read_csv(f'{S46}/TABLE_O2_ONTOLOGY_CONTRASTS.csv')
rows=[('C1_target_context','C1  PAIR − REPLY (target context)'),('C5_context_dropout','C5  MV-DROP − PAIR (context dropout)'),
      ('C6_consistency_term','C6  MV-CCR − MV-DROP (consistency)'),('C7_proposed_vs_best_baseline','C7  MV-CCR − REPLY'),
      ('C9_llm_fewshot_vs_zeroshot','C9  LLM few − zero-shot'),('C8_proposed_vs_llm_fewshot','C8  MV-CCR − LLM few-shot'),('C10_proposed_vs_tfidf','C10 MV-CCR − TF-IDF'),
      ('O1_ontology_vs_direct_neural','O1  Onto-fused − direct'),('O2_ontology_vs_learned_stacking','O2  Onto-fused − learned comb.'),('O3_relation_axioms_vs_parent_copy','O3  Axioms − parent copy')]
mets=[('macro_f1','Macro-F1'),('support_f1','Support F1'),('deny_f1','Deny F1'),('query_f1','Query F1'),('comment_f1','Comment F1')]
fig,axes=plt.subplots(1,5,figsize=(7.16,3.55),sharey=True,gridspec_kw=dict(wspace=0.08))
n=len(rows)
for j,(m,ml) in enumerate(mets):
    ax=axes[j]
    ax.axvline(0,color=INK,lw=0.6,zorder=1)
    ax.axhspan(n-7.5-3,n-7.5,color='#f3f0fb',zorder=0)
    for i,(cid,lbl) in enumerate(rows):
        y=n-1-i
        if cid.startswith('C'):
            for df,dy,col,fill,mk in [(c46,0.17,BLUE,True,'o'),(c44,-0.17,ORANGE,False,'s')]:
                r=df[(df.contrast==cid)&(df.metric==m)]
                if not len(r): continue
                r=r.iloc[0]; sig=(r.ci_low>0) or (r.ci_high<0)
                ax.plot([r.ci_low,r.ci_high],[y+dy,y+dy],color=col,lw=1.0 if sig else 0.7,alpha=1 if sig else 0.65,solid_capstyle='butt')
                ax.scatter(r.delta,y+dy,marker=mk,s=13,facecolor=col if sig else 'white',edgecolor=col,lw=0.7,zorder=3)
                if not pd.isna(r.p_holm) and r.p_holm<0.05: ax.text(r.ci_high,y+dy,' †',fontsize=5.5,va='center',color=col)
        else:
            for sub,dy,col,mk in [('all_test',0.17,VIOLET,'D'),('deep_replies(parent!=root)',-0.17,MAGENTA,'v')]:
                r=o[(o.contrast==cid)&(o.metric==m)&(o.subset==sub)]
                if not len(r): continue
                r=r.iloc[0]; sig=(r.ci_low>0) or (r.ci_high<0)
                ax.plot([r.ci_low,r.ci_high],[y+dy,y+dy],color=col,lw=1.0 if sig else 0.7,alpha=1 if sig else 0.65)
                ax.scatter(r.delta,y+dy,marker=mk,s=13,facecolor=col if sig else 'white',edgecolor=col,lw=0.7,zorder=3)
                if not pd.isna(r.p_holm) and r.p_holm<0.05: ax.text(r.ci_high,y+dy,' †',fontsize=5.5,va='center',color=col)
    ax.set_title(ml,fontsize=7)
    ax.set_xlabel('Δ (A − B)',fontsize=6)
    ax.tick_params(axis='x',labelsize=5.3)
    ax.grid(axis='y',visible=False)
    for y in range(n): ax.axhline(y-0.5,color='#ececec',lw=0.4,zorder=0)
axes[0].set_yticks(range(n)); axes[0].set_yticklabels([l for _,l in rows][::-1],fontsize=5.8)
axes[0].set_ylim(-0.6,n-0.4)
h=[Line2D([],[],marker='o',color=BLUE,lw=0.9,ms=3.5,label='P1: 49-event CV (6,636 posts)'),
   Line2D([],[],marker='s',color=ORANGE,mfc='white',lw=0.9,ms=3.5,label='P2: fixed split (1,675 posts, 81 groups)'),
   Line2D([],[],marker='D',color=VIOLET,lw=0.9,ms=3.5,label='Ontology, all test posts'),
   Line2D([],[],marker='v',color=MAGENTA,lw=0.9,ms=3.5,label='Ontology, deep replies (parent ≠ root)')]
fig.legend(handles=h,loc='lower center',ncol=4,bbox_to_anchor=(0.55,-0.045),fontsize=5.6,handlelength=1.8)
fig.text(0.13,-0.075,'Filled marker: 95% event-cluster bootstrap CI excludes 0 (2,000 resamples); † Holm-adjusted p < 0.05 within the primary family; shaded rows: ontology contrasts.',fontsize=5.8,color=INK2)
save(fig,'F4_forest')
