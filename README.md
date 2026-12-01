# Event-Validated Multi-View Fusion for Rumour Stance Classification (EVMVF)

**Code companion for the manuscript:** *Event-Validated Multi-View Fusion for Rumour Stance Classification: Class-Sensitive Calibration and Reproducible Evaluation* (IEEE TCSS submission draft, v12).

**Scope:** Four-class Support / Deny / Query / Comment (SDQC) classification on 6,636 RumourEval-derived posts grouped into 49 events, assessed with 3 event-disjoint folds and seeds 42 and 123. The **main method** is Stage 41, a validation-selected **probability-level fusion** of already trained model outputs with class-sensitive odds adjustment. It does **not** claim that a new Transformer is trained at Stage 41 or that a new ontology reasoner improves prediction.

## Main reported results (retrospective)

| Method | Macro-F1 | Deny F1 |
|---|---:|---:|
| Stage 38 EVCM (locked reference) | 0.5236 | 0.2063 |
| Stage 41 EVMVF | **0.5245** | **0.2127** |

Paired event-bootstrap Macro-F1 difference: approximately +0.0008, 95% CI −0.0069 to +0.0092. **The interval includes zero; predictive superiority is not established.** Official RumourEval 2019 competition scores use a different split and are not directly rankable against these results.

## Directory map

- `src/stage41/stage41_deadline.py` — **main manuscript implementation**, constrained validation-selected fusion, ablations, audits, figures and bootstrap.
- `notebooks/stage41_event_validated_fusion_reproduction.ipynb` — clean notebook wrapper for the main manuscript code; requires the private frozen-input archive supplied separately.
- `src/stage38/` — locked reference method EVCM.
- `src/stage36_37/`, `src/legacy_foundations/`, `src/stage39/`, `src/stage40/`, `src/legacy_foundations/` — development-stage scripts and historical comparative models.
- `src/stage42_experimental/` and `notebooks/stage42_competitive_fp32_experimental.ipynb` — subsequent GPU experiment, **not part of the manuscript v12 primary comparison**.
- `results/aggregate/` — publishable aggregate tables/figures and a summary (no per-post predictions).
- `docs/REPRODUCIBILITY.md` — steps for local replay and manuscript correspondence.
- `docs/GITHUB_UPLOAD_GUIDE_VI.md` — illustrated-style step-by-step text instructions for publishing on GitHub.
- `docs/RELEASE_AND_DATA_POLICY.md` — licensing and privacy checklist.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_bundle.py
```

The main Stage 41 code was replayed with the authorized frozen inputs and reproduced the archived Macro-F1, Deny F1, event-balanced F1 and weighted-F2 values exactly. This full-input check is not possible from the public code-only archive by itself.

For a **full Stage 41 numerical reproduction**, the authorized frozen reference `STAGE41_FROZEN_INPUTS.zip` is required and must be placed in `data/local/` (Git-ignored). See `docs/REPRODUCIBILITY.md` for the command. This public code package intentionally excludes post IDs, original social-media texts, individual labels, OOF probabilities and model checkpoints.

## Provenance and conditions

The results are exploratory and include repeatedly examined events. Do not represent this archive as independent external validation. Upstream data, model weights and tool licenses must be checked separately before distributing them. No open-source license is imposed by this packaging operation; the repository owner should select a license after confirming ownership of all contributed code and co-author consent.
