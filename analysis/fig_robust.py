import sys, json, numpy as np, pandas as pd
sys.path.insert(0, 'analysis')
from style import *
import matplotlib.gridspec as gs
from matplotlib.colors import LinearSegmentedColormap

J46 = pd.read_csv('results/P1_event_cv/TABLE_05_J_SENSITIVITY.csv')
J44 = pd.read_csv('results/P2_fixed_split/TABLE_05_J_SENSITIVITY.csv')
D = json.load(open('derived/s46_derived.json'))
lab = pd.read_csv('results/P1_event_cv/FOLD_ASSIGNMENT_NO_TEXT.csv')
l1 = [0.0, 0.06, 0.12, 0.24]; l2 = [0.0, 0.04, 0.08, 0.16]; ks = [0.0, 0.5, 1.0, 2.0, 4.0]

fig = plt.figure(figsize=(7.16, 4.35))
G = gs.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 2.35], hspace=0.42)
top = gs.GridSpecFromSubplotSpec(1, 7, subplot_spec=G[0], width_ratios=[1, 1, 1, 1, 1, 0.07, 1.9], wspace=0.16)
cmg = LinearSegmentedColormap.from_list('g', ['#eef8f0', '#9fd8ab', '#3aa655', '#00611a'])
sel = list(dict.fromkeys(J46.sort_values(['lambda1', 'lambda2', 'kappa']).selected))
code = {s: chr(65 + i) for i, s in enumerate(sel)}
vmin, vmax = J46.deny_f1.min() - 0.002, J46.deny_f1.max() + 0.001
for c, k in enumerate(ks):
    ax = fig.add_subplot(top[c])
    M = np.zeros((4, 4)); L = [[''] * 4 for _ in range(4)]
    for i, a in enumerate(l1):
        for j, b in enumerate(l2):
            r = J46[(J46.lambda1 == a) & (J46.lambda2 == b) & (J46.kappa == k)].iloc[0]; M[i, j] = r.deny_f1; L[i][j] = code[r.selected]
    im = ax.imshow(M, cmap=cmg, vmin=vmin, vmax=vmax, origin='lower')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, L[i][j], ha='center', va='center', fontsize=6.2, fontweight='bold', color='white' if M[i, j] > (vmin + vmax) / 2 else INK)
    if k == 1.0:
        ax.add_patch(plt.Rectangle((1.5, 1.5), 1, 1, fill=False, ec=RED, lw=1.4))
    ax.set_xticks(range(4)); ax.set_xticklabels([f'{v:g}' for v in l2], fontsize=5.6)
    ax.set_yticks(range(4)); ax.set_yticklabels([f'{v:g}' for v in l1] if c == 0 else [], fontsize=5.6)
    ax.grid(False); ax.tick_params(length=1.5, pad=1)
    ax.set_title(f'κ = {k:g}', fontsize=6.6, pad=2); ax.set_xlabel('λ₂', fontsize=6.2, labelpad=1)
    if c == 0:
        ax.set_ylabel('λ₁', fontsize=6.4); panel(ax, 'a', -0.75, 1.12)
cbx = fig.add_subplot(top[5]); cb = fig.colorbar(im, cax=cbx); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1)
cb.set_label('test Deny F1', fontsize=5.8, labelpad=1); cb.outline.set_linewidth(0.3)
tx = fig.add_subplot(top[6]); tx.axis('off')
y = 1.0
for s, cd in code.items():
    r = J46[J46.selected == s].iloc[0]; n = (J46.selected == s).sum()
    tx.text(0.22, y, f'{cd} ({n}/80): Macro {r.macro_f1:.4f}, Deny {r.deny_f1:.4f}', fontsize=6.0, transform=tx.transAxes, va='top', fontweight='bold')
    y -= 0.2
r44a, r44b = J44.macro_f1.min(), J44.macro_f1.max()
tx.text(0.22, y - 0.02, f'P2: {J44.selected.nunique()} selections, Macro {r44a:.4f}–{r44b:.4f}', fontsize=5.8, transform=tx.transAxes, va='top', color=INK2)
tx.text(0.22, y - 0.24, 'red box: default (0.12, 0.08, 1)', fontsize=5.8, transform=tx.transAxes, va='top', color=RED)
# events
arms = ['PAIR_CE', 'MV_CCR', 'MV_DROP', 'REPLY_CE', 'TFIDF_LR', 'LLM_FS', 'LLM_ZS']
ev = pd.DataFrame({a: {e: v['macro'] for e, v in D[a]['ev'].items()} for a in arms})
comp = lab.groupby(['group', 'label']).size().unstack(fill_value=0)[['support', 'deny', 'query', 'comment']]
n = comp.sum(axis=1); order = n.sort_values(ascending=False).index
ev = ev.loc[order]; comp = comp.loc[order]; n = n.loc[order]
bot = gs.GridSpecFromSubplotSpec(3, 2, subplot_spec=G[1], height_ratios=[0.55, 0.45, 2.1], width_ratios=[1, 0.13], hspace=0.08, wspace=0.03)
x = np.arange(len(order))
a0 = fig.add_subplot(bot[0, 0]); panel(a0, 'b', -0.075, 1.0)
a0.bar(x, n.values, color=['#2b2b2b' if g.startswith('twitter') else '#a8a8a8' for g in order], width=0.8, lw=0)
a0.set_yscale('log'); a0.set_xlim(-0.6, len(x) - 0.4); a0.set_ylim(3, 4000); a0.set_ylabel('posts', fontsize=6.2)
a0.tick_params(labelbottom=False, labelsize=5.6); a0.grid(axis='x', visible=False)
a0.text(len(x) - 1, 1300, 'Twitter (dark) / Reddit (light grey) events', fontsize=5.8, ha='right', color=INK2)
a1 = fig.add_subplot(bot[1, 0], sharex=a0)
sh = comp.div(n, axis=0); b_ = np.zeros(len(x))
for c_, k in zip([BLUE, RED, YELLOW, '#c4c4c4'], ['support', 'deny', 'query', 'comment']):
    a1.bar(x, sh[k].values, bottom=b_, color=c_, width=0.8, lw=0, label=k.capitalize()); b_ += sh[k].values
a1.set_ylim(0, 1); a1.set_ylabel('share', fontsize=6.2); a1.tick_params(labelbottom=False, labelsize=5.6); a1.grid(False)
a1.legend(ncol=4, fontsize=5.6, loc='lower left', bbox_to_anchor=(0.0, 2.25), handlelength=1, columnspacing=0.8, borderaxespad=0)
a2 = fig.add_subplot(bot[2, 0], sharex=a0)
cm = LinearSegmentedColormap.from_list('b', ['#f4f8fe', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
M = ev[arms].values.T
im2 = a2.imshow(M, aspect='auto', cmap=cm, vmin=0, vmax=1, interpolation='nearest')
for j, i in enumerate(np.nanargmax(M, axis=0)):
    a2.scatter(j, i, marker='o', s=4, color='white', zorder=3)
a2.set_yticks(range(len(arms))); a2.set_yticklabels([ARM_LBL[a] for a in arms], fontsize=6.0)
a2.set_xticks([]); a2.grid(False); [s.set_visible(False) for s in a2.spines.values()]
a2.set_xlabel('49 outer-test events, largest left (white dot = best view)', fontsize=6.4)
cax = fig.add_subplot(bot[0:2, 1]); cax.axis('off')
ci = cax.inset_axes([0.15, 0.25, 0.8, 0.18]); cbb = fig.colorbar(im2, cax=ci, orientation='horizontal')
cbb.ax.tick_params(labelsize=5.4); cbb.set_label('event Macro-F1', fontsize=5.8); cbb.outline.set_linewidth(0.3)
ar = fig.add_subplot(bot[2, 1], sharey=a2)
for i, a in enumerate(arms):
    v = ev[a].dropna().values; w = n.loc[ev[a].dropna().index].values; q = np.percentile(v, [25, 50, 75])
    ar.plot([q[0], q[2]], [i, i], color=ARM_COL[a], lw=3, alpha=0.5, solid_capstyle='butt')
    ar.scatter(q[1], i, color=ARM_COL[a], s=12, marker='|', lw=1.3, zorder=3)
    ar.scatter(np.average(v, weights=w), i, marker=ARM_MK[a], s=12, color=ARM_COL[a], edgecolor='white', lw=0.3, zorder=4)
ar.set_xlim(0, 1); ar.tick_params(labelleft=False, labelsize=5.4); ar.set_xlabel('IQR, median,\nweighted mean', fontsize=5.6)
ar.grid(axis='y', visible=False)
save(fig, 'F7_robust')
