# EVMVF — Event-Validated Multi-View and Ontology-Grounded Fusion for Explainable Rumour Stance Classification

Reproducibility bundle for the manuscript

> P. T. T. Thuy, H. M. Duc, and H. X. Hiep, "Event-Validated Multi-View and Ontology-Grounded Fusion for Explainable Rumour Stance Classification," submitted to *IEEE Transactions on Computational Social Systems*, 2026.

Every decision-stage result in the paper (fusion selection, class odds, conformal triage, ontology controls, bootstrap contrasts, all tables and figures) can be replayed **without GPU training** from the files in this repository.

> **Before making this repository public (authors' checklist)**
> 1. Add the training / fusion pipeline source code under `src/` (cross-encoders, LLM views, REL-ONTO, J-selection, conformal triage). This bundle contains the exported outputs and the analysis code only.
> 2. Choose and add a `LICENSE` (code) and state the licence of the result files.
> 3. Replace the citation below with the published reference once available.
> 4. Delete this checklist.

## Contents

```
results/
  P1_event_cv/        49-event, three-fold event-disjoint cross-validation (main protocol, five seeds)
  P2_fixed_split/     fixed derivative split, 1,675 test posts / 81 conversation groups (replication)
    TABLE_00_SPLITS.csv                     partition sizes (Table II)
    TABLE_01_MAIN_RESULTS.csv               seed means, five-seed ensembles (Tables III, V)
    TABLE_01b_DECISION_RULES.csv            argmax / validation-selected odds / prior-corrected rules (Fig. 3(d))
    TABLE_02_PAIRED_CONTRASTS.csv           event-cluster bootstrap contrasts, Holm-adjusted (Fig. 4)
    TABLE_03_CONFORMAL_TRIAGE.csv           marginal and class-conditional conformal sets (Fig. 6)
    TABLE_05_J_SENSITIVITY.csv              all 80 (lambda1, lambda2, kappa) settings (Fig. 7(a))
    TABLE_05b_J_SUMMARY.json
    TABLE_O1/O2/O3_*.csv                    ontology view vs. controls, contrasts, conflict triage (Table IV, Fig. 5) [P1 only]
    TABLE_PER_SEED_TEST.csv                 per-seed outer-test scores
    FUSION_EXPORT_CALIBRATED_PROBS.csv.gz   calibrated probabilities per view, seed, fold and partition (P1: 226,734 rows)
    FOLD_ASSIGNMENT_NO_TEXT.csv             post ID -> event group, fold, label
    SPLIT_OVERLAP_AUDIT.csv                 event non-overlap audit
    ONTOLOGY_DERIVATION_TRACES.csv          6,211 reply-level derivations (IDs and labels only) [P1 only]
    ERRORS_*.csv, ERROR_CODEBOOK.json       error lists and manual-coding sample (IDs only)
    FROZEN_PROTOCOL.json, FUSION_WEIGHTS.json, LABEL_AUDIT.json, *_SUMMARY.json
    runs/<VIEW>_seed<S>_fold<F>/            history.csv, logits.npz, RUN_DONE.json for every fine-tuning run
ontology/ONTOLOGY_SDQC_STANCE.ttl           OWL 2 RL TBox: relation/stance properties and ten property chains
analysis/                                   scripts that regenerate derived statistics and Figs. 1-7
derived/                                    outputs of analysis/analyze.py and analysis/derive_axiom_reliability.py
figures/                                    Figs. 1-7 as 600-dpi PNG and LZW-compressed TIFF
logs/                                       training-worker and LLM inference logs
```

## Reproducing the figures and derived statistics

```bash
python -m pip install -r requirements.txt
bash analysis/make_figures.sh        # run from the repository root; writes derived/ and figures/
```

The regenerated figures are pixel-identical to those in the manuscript when the same fonts (Liberation Serif, STIX math) are installed; otherwise matplotlib falls back to DejaVu Serif.

| Manuscript item | Source file(s) | Script |
|---|---|---|
| Table II | `TABLE_00_SPLITS.csv` (P1, P2) | – |
| Table III, Fig. 3 | `TABLE_01_MAIN_RESULTS.csv`, `TABLE_01b_DECISION_RULES.csv`, `TABLE_05_J_SENSITIVITY.csv`, `TABLE_PER_SEED_TEST.csv` | `fig_main.py` |
| Table IV, Fig. 5 | `TABLE_O1/O2/O3_*.csv`, `ONTOLOGY_DERIVATION_TRACES.csv` | `derive_axiom_reliability.py`, `fig_onto.py` |
| Table V | `results/P2_fixed_split/TABLE_01_MAIN_RESULTS.csv` | – |
| Fig. 2 | `ONTOLOGY_SDQC_STANCE.ttl`, `derived/axiom_reliability.csv` | `fig_kg2.py` |
| Fig. 4 | `TABLE_02_PAIRED_CONTRASTS.csv` (P1, P2) | `fig_forest.py` |
| Fig. 6 | `FUSION_EXPORT_CALIBRATED_PROBS.csv.gz`, `TABLE_03_CONFORMAL_TRIAGE.csv` | `analyze.py`, `fig_calconf.py` |
| Fig. 7 | `TABLE_05_J_SENSITIVITY.csv`, `FOLD_ASSIGNMENT_NO_TEXT.csv`, calibrated probabilities | `analyze.py`, `fig_robust.py` |

Table VI (frozen-bank baselines EVCM and EVMVF-F) reports ensembles developed earlier on the same posts and folds; their predictions are not part of this bundle.

## Ontology and reasoner parity

`ontology/ONTOLOGY_SDQC_STANCE.ttl` declares `sr:respondsTo` (sub-properties `agreesWith`, `disagreesWith`, `asksEvidenceOf`, `neutralTo`), `sr:hasStanceToward` (sub-properties `supports`, `denies`, `queries`, `commentsOn`) and ten `owl:propertyChainAxiom` statements. To compute the OWL 2 RL closure for an ABox of predicted relations and parent stances:

```python
import rdflib, owlrl
g = rdflib.Graph().parse("ontology/ONTOLOGY_SDQC_STANCE.ttl")
# add triples:  sr:x sr:disagreesWith sr:p .   sr:p sr:supports sr:r .
owlrl.DeductiveClosure(owlrl.OWLRL_Semantics).expand(g)   # entails  sr:x sr:denies sr:r
```

The manuscript reports parity 1.000 between the in-pipeline reasoner and owlrl 7.6.2 / rdflib 7.6.0 on 3,000 sampled derivations.

## Data and privacy

The posts come from the RumourEval-2019 Twitter and Reddit conversations (Gorrell et al., SemEval-2019). Post texts are **not** redistributed: all files contain post IDs, event groups, labels, predictions and probabilities only, and the text columns of the error lists and derivation traces have been removed. Obtain the corpus from the original RumourEval release and join on `row_id`.

## Compute

Rebuilding the P1 bank (75 DeBERTa-v3-base fine-tuning runs: five trainable views × five seeds × three folds) takes about ten GPU-hours; Qwen2.5-7B-Instruct (4-bit) inference adds about 11 min (zero-shot) and 25 min (few-shot) per fold.

## Citation

See `CITATION.cff`.
