import sys
sys.path.insert(0, 'analysis')
from style import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

NAVY, TEAL, GREEN_D, ORANGE_D, VIOLET_D, GRAY_D = '#0e3d7e', '#00796b', '#1b6e2a', '#b34a12', '#4b32b8', '#3d3d3d'
fig = plt.figure(figsize=(7.16, 3.55))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis('off')


def card(x, y, w, h, color, title, lines, title_fs=6.6, fs=6.0, lh=2.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.7', fc='white', ec=color, lw=1.3, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - 2.6), w, 2.6, boxstyle='round,pad=0.05,rounding_size=0.7', fc=color, ec=color, lw=1.3, zorder=3))
    ax.add_patch(plt.Rectangle((x, y + h - 2.6), w, 1.0, fc=color, ec=color, lw=0, zorder=3))
    ax.text(x + 0.9, y + h - 1.3, title, fontsize=title_fs, fontweight='bold', color='white', va='center', zorder=4)
    yy = y + h - 4.3
    for ln in lines:
        bold = ln.startswith('!')
        t = ln[1:] if bold else ln
        ax.text(x + 0.9, yy, t, fontsize=fs, color=INK, va='center', fontweight='bold' if bold else 'normal', zorder=4)
        yy -= lh


def arrow(p, q, c=GRAY_D, lw=1.1, rad=0.0, ls='-'):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=8, lw=lw, color=c, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', zorder=5, shrinkA=1, shrinkB=1))


# stage header bands
heads = [(1, 18, '1  Data & protocol', NAVY), (20, 30, '2  Multi-view evidence bank', NAVY), (52, 18, '3  Calibrate & fuse', GREEN_D),
         (72, 14.5, '4  Decide & triage', ORANGE_D), (88.5, 10.5, '5  Outputs', GRAY_D)]
for x, w, t, c in heads:
    ax.add_patch(FancyBboxPatch((x, 46.3), w, 3.0, boxstyle='round,pad=0.05,rounding_size=0.6', fc=c, ec=c, zorder=3))
    ax.text(x + w / 2, 47.8, t, fontsize=7.0, fontweight='bold', color='white', ha='center', va='center', zorder=4)

card(1, 28.5, 18, 16.5, NAVY, 'RumourEval-derived SDQC',
     ['6,636 posts, 49 events', '9 Twitter + 40 Reddit events', 'S 15.5% · D 6.9%', 'Q 7.8% · C 69.8%', '2,616 deep replies', 'source → parent → reply'])
card(1, 8.0, 18, 19.0, GRAY_D, 'Event-disjoint folds',
     ['!P1: GroupKFold(3) by event', 'train / val_sel / val_cal', 'outer test: 13–18 events', '0 test events in any fit', '!P2: fixed split, 81 groups', '5 seeds; SHA-256 manifests'])
card(20, 31.5, 30, 13.5, '#1b64be', 'Fine-tuned cross-encoders (DeBERTa-v3)',
     ['REPLY-CE   reply only', 'PAIR-CE     source + parent ⊕ reply', 'MV-DROP    context dropout, ρ = 0.5', 'MV-CCR      cross-view consistency, β = 1'])
card(20, 22.0, 30, 8.0, VIOLET_D, 'Generative and lexical views',
     ['Qwen2.5-7B-Instruct, zero- and few-shot', 'TF-IDF + logistic regression'])
card(20, 1.5, 30, 19.0, ORANGE_D, 'Symbolic view: OWL 2 RL ontology',
     ['REL-ONTO predicts r̂(x,p): agree / disagree /', '   ask / neutral (labels abduced from SDQC)', 'Property chains: r̂(x,p) ∘ ŝ(p) ⊑ stance(x)',
      'Reasoner parity with owlrl: 1.000 (n = 3,000)', r'Soft chaining → $p_{onto}$ + derivation trace', 'Controls: parent copy, learned combiner,', '   20 shuffled TBoxes'])
card(52, 33.0, 18, 12.0, GREEN_D, 'Calibration',
     ['Temperature per view', '   (val_cal events)', 'Five-seed ensembling', r'Class-odds $\omega_S$, $\omega_D$'])
card(52, 10.0, 18, 21.5, GREEN_D, 'EVMVF selection J(θ)',
     ['BLEND / LOGPOOL', '   × auxiliary view × α', r'$J=F_{macro}+\lambda_1(F_S+F_D)$', r'$\quad+\lambda_2F_{event}-\kappa\,\pi(\theta)$', r'80 ($\lambda_1,\lambda_2,\kappa$) settings', 'NLL stack; onto pool', '!held-in events only'])
card(72, 26.0, 14.5, 19.0, ORANGE_D, 'Conformal sets',
     ['α ∈ {0.05, 0.10, 0.20}', 'marginal vs', '   class-conditional', '|C| = 1: auto-accept', '|C| > 1: human review', 'event P10 coverage'])
card(72, 4.0, 14.5, 20.5, ORANGE_D, 'XAI conflict flag',
     ['derived stance ≠', '   neural decision', '10.6% budget:', '   error rate 62.9%', '   vs 55.4% (low conf.)', 'AUROC(error)', '   0.696 → 0.715'])
outs = ['SDQC label', 'Calibrated p(k|x)', 'Prediction set', 'Derivation trace', 'Review flag', 'Provenance record']
ax.add_patch(FancyBboxPatch((88.5, 8.0), 10.5, 37.0, boxstyle='round,pad=0.05,rounding_size=0.7', fc='#f4f4f4', ec=GRAY_D, lw=1.3, zorder=2))
for i, o in enumerate(outs):
    y = 41.5 - i * 5.7
    ax.add_patch(FancyBboxPatch((89.3, y - 1.8), 8.9, 3.6, boxstyle='round,pad=0.05,rounding_size=0.5', fc='white', ec=GRAY_D, lw=0.9, zorder=3))
    ax.text(93.75, y, o, fontsize=6.0, ha='center', va='center', color=INK, zorder=4)
# arrows
for y in (38.0, 26.0, 11.0):
    arrow((19.2, 36.5), (19.9, y))
arrow((50.2, 38.0), (51.9, 39.0)); arrow((50.2, 26.0), (51.9, 22.0)); arrow((50.2, 11.0), (51.9, 16.0))
arrow((61.0, 32.8), (61.0, 31.7))
arrow((70.2, 39.0), (71.9, 37.0)); arrow((70.2, 20.0), (71.9, 33.0)); arrow((70.2, 15.0), (71.9, 13.0))
arrow((50.2, 4.0), (71.9, 7.0), c=ORANGE_D, rad=0.08)
arrow((86.7, 36.0), (88.4, 36.0)); arrow((86.7, 14.0), (88.4, 14.0))
ax.text(1, 0.4, '', fontsize=1)
save(fig, 'F1_architecture')
