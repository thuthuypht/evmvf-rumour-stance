import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'analysis')
from style import *
import matplotlib.gridspec as gs
from matplotlib.lines import Line2D

D = json.load(open('derived/s46_derived.json'))
T = pd.read_csv('results/P1_event_cv/TABLE_03_CONFORMAL_TRIAGE.csv')
fig = plt.figure(figsize=(7.16, 2.55))
G = gs.GridSpec(1, 4, figure=fig, wspace=0.40, width_ratios=[1, 1, 1.1, 1])
# (a) reliability overlay
ax = fig.add_subplot(G[0]); panel(ax, 'a', -0.30, 1.03)
ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls='--')
for a in ['REPLY_CE', 'PAIR_CE', 'MV_DROP', 'MV_CCR', 'LLM_FS', 'TFIDF_LR']:
    d = D[a]
    xs = [r[2] for r in d['rel'] if r[1] >= 30]; ys = [r[3] for r in d['rel'] if r[1] >= 30]
    ax.plot(xs, ys, color=ARM_COL[a], lw=1.0, marker=ARM_MK[a], ms=3, mec='white', mew=0.3,
            label=f"{ARM_LBL[a]} ({d['ece']:.3f})")
ax.set_xlim(0.2, 1); ax.set_ylim(0.1, 1); ax.set_xlabel('Mean confidence'); ax.set_ylabel('Empirical accuracy')
ax.set_title('Reliability', loc='left')
# (b) risk-coverage
ax = fig.add_subplot(G[1]); panel(ax, 'b', -0.30, 1.03)
cov = np.linspace(1 / 6636, 1, 60)
for a in ['REPLY_CE', 'PAIR_CE', 'MV_DROP', 'MV_CCR', 'LLM_FS', 'LLM_ZS', 'TFIDF_LR']:
    rc = np.array(D[a]['rc'])
    ax.plot(cov, rc, color=ARM_COL[a], lw=1.0, ls='-' if a != 'LLM_ZS' else (0, (3, 1.5)), label=f"{D[a]['aurc']:.3f}")
ax.axvline(0.894, color=INK2, lw=0.6, ls=':')
ax.text(0.88, 0.70, '10.6% review', rotation=90, fontsize=5.6, color=INK2, ha='right', va='top')
ax.set_xlim(0.05, 1); ax.set_ylim(0, 0.72); ax.set_xlabel('Coverage'); ax.set_ylabel('Selective risk')
ax.set_title('Risk–coverage', loc='left')
# (c) class coverage alpha=0.1
ax = fig.add_subplot(G[2]); panel(ax, 'c', -0.26, 1.03)
arms = ['REPLY_CE', 'PAIR_CE', 'MV_DROP', 'MV_CCR', 'FUSED_NLL_STACK']
cls = [('coverage_support', 'S'), ('coverage_deny', 'D'), ('coverage_query', 'Q'), ('coverage_comment', 'C')]
ax.axhline(0.9, color=INK, lw=0.7, ls='--'); ax.text(0.5, 0.893, 'target', fontsize=5.6, ha='center', va='top')
for j, a in enumerate(arms):
    m = T[(T.arm == a) & (T['mode'] == 'marginal') & (T.alpha == 0.1)].iloc[0]
    c = T[(T.arm == a) & (T['mode'] == 'class') & (T.alpha == 0.1)].iloc[0]
    for k, (col, lab) in enumerate(cls):
        x = k + (j - 2) * 0.14
        ax.plot([x, x], [m[col], c[col]], color=ARM_COL[a], lw=0.9, alpha=0.8)
        ax.scatter(x, m[col], marker=ARM_MK[a], s=14, color=ARM_COL[a], lw=0, zorder=3)
        ax.scatter(x, c[col], marker=ARM_MK[a], s=14, facecolor='white', edgecolor=ARM_COL[a], lw=0.8, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels(['S', 'D', 'Q', 'C'])
ax.set_ylim(0.4, 1.02); ax.set_ylabel('Coverage at α = 0.10'); ax.grid(axis='x', visible=False)
ax.set_title('Class coverage, α = 0.10', loc='left')
# (d) efficiency
ax = fig.add_subplot(G[3]); panel(ax, 'd', -0.30, 1.03)
for a in arms + ['LLM_FS']:
    for mode, fill in [('marginal', True), ('class', False)]:
        d = T[(T.arm == a) & (T['mode'] == mode)].sort_values('alpha')
        ax.plot(d.human_review_fraction, d.auto_accuracy_on_singletons, color=ARM_COL[a], lw=0.7, ls='-' if fill else ':')
        ax.scatter(d.human_review_fraction, d.auto_accuracy_on_singletons, s=[18, 12, 8], marker=ARM_MK[a],
                   facecolor=ARM_COL[a] if fill else 'white', edgecolor=ARM_COL[a], lw=0.7, zorder=3)
ax.set_xlabel('Human-review fraction'); ax.set_ylabel('Singleton accuracy'); ax.set_xlim(0, 1.02); ax.set_ylim(0.4, 1.0)
ax.set_title('Triage frontier', loc='left')
allv = ['REPLY_CE', 'PAIR_CE', 'MV_DROP', 'MV_CCR', 'FUSED_NLL_STACK', 'LLM_FS', 'LLM_ZS', 'TFIDF_LR']
h = [Line2D([], [], marker=ARM_MK[a], color=ARM_COL[a], lw=0.9, ms=3.5, ls='-' if a != 'LLM_ZS' else (0, (3, 1.5)), label=ARM_LBL[a]) for a in allv]
h += [Line2D([], [], marker='o', ls='', color=INK2, ms=3.5, label='filled: marginal'), Line2D([], [], marker='o', ls='', mfc='white', mec=INK2, ms=3.5, label='hollow: class-cond.')]
fig.legend(handles=h, loc='lower center', ncol=10, fontsize=5.6, bbox_to_anchor=(0.5, -0.12), handlelength=1.5, columnspacing=0.9)
save(fig, 'F6_calconf')
