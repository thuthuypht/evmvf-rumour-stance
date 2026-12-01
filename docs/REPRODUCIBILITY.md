# Reproduction protocol — Stage 41 (v12 manuscript)

## What can be checked publicly?

Run `python scripts/check_bundle.py` to validate Python syntax, notebook JSON integrity, aggregate table availability and the published point-estimate summaries. The release build was also run against the separate authorized frozen inputs and reproduced the archived Stage 41 aggregate metrics exactly; this private-data validation is not available from this public ZIP alone. This **does not** retrain previous encoders or prove the experiment's reported numeric results.

## Full local decision-stage replay (requires authorized inputs)

1. Obtain the original `STAGE41_FROZEN_INPUTS.zip` from the research team (not redistributed by this public code release); it contains post identifiers, gold labels, OOF predictions and stage-specific checkpoint probabilities. Verify sharing permissions and source licenses.
2. Place the archive at `data/local/STAGE41_FROZEN_INPUTS.zip`. The folder is Git-ignored. Do not commit it.
3. Install dependencies using `pip install -r requirements.txt`.
4. Run from the repository root:

```bash
python src/stage41/stage41_deadline.py --reference data/local/STAGE41_FROZEN_INPUTS.zip --output results/local_stage41_replay --bootstrap 1000
```

The program writes per-seed, mean-seed, class-wise, platform, event-bootstrap, ablation, calibration, selective-risk and audit reports. Compare aggregate metrics to `results/aggregate/PAPER_TABLE_02_MEAN_SEEDS.csv` and `PAPER_TABLE_07_PAIRED_EVENT_BOOTSTRAP.csv`.

The end-to-end historical training of frozen Stage35/37/40 streams **is not** rerun by Stage41; their code lives under `src/`. The original study used 3 outer event-disjoint folds and 2 seeds; any additional scoring needs the same event grouping, filtering and label mapping.

## Literature comparison

The primary table compares historical models on the **same** 6,636-post event-disjoint protocol. The official BUT-FIT RumourEval figure reported in literature comes from a different test partition and must **not** be subtracted or ranked directly against the local Macro-F1.

## Data and reproducibility restrictions

Do not publish `STAGE41_FROZEN_INPUTS.zip`, `legacy_oof.csv`, per-post prediction files, raw social-network archives, inferred user-account links, private audit annotations, or downloaded model weights until source licenses, privacy risks and redistribution rights have been reviewed.
