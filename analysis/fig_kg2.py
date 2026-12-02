import sys
sys.path.insert(0, 'analysis')
import numpy as np, pandas as pd
from style import *
import matplotlib.gridspec as gs
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

AX = pd.read_csv('derived/axiom_reliability.csv')
VIO, BLU, ORG, GRN, RED_D = '#4b32b8', '#1b64be', '#b34a12', '#1b6e2a', '#c62828'
fig = plt.figure(figsize=(3.45, 4.15))
G = gs.GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1], hspace=0.22)
ax = fig.add_subplot(G[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 8.4); ax.axis('off')
ax.text(-0.05, 8.35, '(a)', fontsize=8, fontweight='bold', va='top')
# TBox card
ax.add_patch(FancyBboxPatch((0.45, 5.75), 9.5, 2.55, boxstyle='round,pad=0.02,rounding_size=0.18', fc='white', ec=VIO, lw=1.2))
ax.add_patch(FancyBboxPatch((0.45, 7.62), 9.5, 0.68, boxstyle='round,pad=0.02,rounding_size=0.18', fc=VIO, ec=VIO, lw=1.2))
ax.add_patch(plt.Rectangle((0.45, 7.62), 9.5, 0.3, fc=VIO, ec=VIO, lw=0))
ax.text(0.65, 7.96, 'TBox: OWL 2 RL property chains (sr:)', fontsize=6.3, fontweight='bold', color='white', va='center')
for k, t in enumerate(['agreesWith ∘ s ⊑ s      (s = any stance)', 'disagreesWith ∘ supports ⊑ denies (and vice versa)',
                       'disagreesWith ∘ queries / commentsOn ⊑ commentsOn', 'asksEvidenceOf ∘ s ⊑ queries;  neutralTo ∘ s ⊑ commentsOn']):
    ax.text(0.65, 7.28 - k * 0.42, t, fontsize=5.15, color=INK, va='center')


def node(x, y, t, sub, c, w=2.7, h=1.05):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.04,rounding_size=0.22', fc=c, ec=c, lw=1.0, zorder=3))
    ax.text(x, y + 0.17, t, ha='center', va='center', fontsize=6.8, fontweight='bold', color='white', zorder=4)
    ax.text(x, y - 0.25, sub, ha='center', va='center', fontsize=5.2, color='white', zorder=4)


def arr(p, q, c, ls='-', lw=1.1):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=lw, color=c, ls=ls, zorder=2, shrinkA=2, shrinkB=2))


node(5.0, 4.75, 'Rumour r', 'source claim', ORG, w=3.0)
node(1.75, 2.55, 'Post p', 'parent / source', BLU)
node(8.25, 2.55, 'Post x', 'reply', BLU)
node(5.0, 0.55, 'Stance(x, r)', 'derived + trace', GRN, w=3.0, h=0.95)
arr((2.2, 3.1), (4.0, 4.25), BLU)
ax.text(1.35, 3.95, 'ŝ(p)\nneural view', fontsize=5.6, color=BLU, ha='center', va='center', fontweight='bold')
arr((6.85, 2.55), (3.15, 2.55), ORG)
ax.text(5.0, 3.0, 'r̂(x, p)  REL-ONTO', fontsize=5.8, color=ORG, ha='center', va='center', fontweight='bold',
        bbox=dict(fc='white', ec='none', pad=0.6))
arr((8.0, 3.1), (6.1, 4.25), RED_D, ls=(0, (3, 1.6)), lw=1.3)
ax.text(8.65, 3.95, 'entailed:\nx denies r', fontsize=5.6, color=RED_D, ha='center', va='center', fontweight='bold')
arr((5.0, 4.2), (5.0, 1.05), GRN)
ax.text(4.8, 1.55, 'OWL-RL closure\nparity 1.000', fontsize=5.4, color=GRN, ha='right', va='center', fontweight='bold')
ax.text(6.65, 1.1, '“x disagreesWith p;\np supports r\n⇒ x denies r”', fontsize=5.2, va='center', color=INK, style='italic')
# (b) composition table
ax = fig.add_subplot(G[1])
ax.text(-0.5, 1.13, '(b)', transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
rels = ['agreesWith', 'disagreesWith', 'asksEvidenceOf', 'neutralTo']; ps = ['supports', 'denies', 'queries', 'commentsOn']
rho = {'agreesWith': dict(supports='S', denies='D', queries='Q', commentsOn='C'), 'disagreesWith': dict(supports='D', denies='S', queries='C', commentsOn='C'),
       'asksEvidenceOf': dict(supports='Q', denies='Q', queries='Q', commentsOn='Q'), 'neutralTo': dict(supports='C', denies='C', queries='C', commentsOn='C')}
cc = {'S': BLU, 'D': RED_D, 'Q': '#8a5a00', 'C': '#4d4d4d'}
pale = {'S': '#dbe8f8', 'D': '#f6dada', 'Q': '#f3e6cc', 'C': '#e6e6e6'}
for i, r in enumerate(rels):
    for j, p in enumerate(ps):
        d = rho[r][p]; row = AX[(AX.rel == r) & (AX.pst == p)]
        n = int(row.n.iloc[0]) if len(row) else 0; acc = row.onto_acc.iloc[0] if len(row) else np.nan
        filled = n >= 10
        ax.add_patch(plt.Rectangle((j, 3 - i), 0.97, 0.95, color=cc[d] if filled else pale[d], lw=0))
        tc = 'white' if filled else INK
        ax.text(j + 0.485, 3 - i + 0.66, d, ha='center', va='center', fontsize=8, fontweight='bold', color=tc)
        ax.text(j + 0.485, 3 - i + 0.27, f'n={n}' + ('' if n == 0 else f'\nacc {acc:.2f}'), ha='center', va='center', fontsize=5.2,
                color=tc, linespacing=0.95)
ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect('equal')
ax.set_xticks(np.arange(4) + 0.485); ax.set_xticklabels(['supports', 'denies', 'queries', 'comments'], fontsize=6)
ax.set_yticks(np.arange(4) + 0.475); ax.set_yticklabels(rels[::-1], fontsize=6)
ax.set_xlabel('parent stance ŝ(p)', fontsize=6.6); ax.set_ylabel('relation r̂(x, p)', fontsize=6.6)
ax.grid(False); [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0)
ax.set_title('Composition ρ(r, s): derived stance, firings, accuracy', fontsize=6.6, loc='left', x=-0.22, y=1.02)
ax.tick_params(colors=INK)
save(fig, 'F2_kg')
