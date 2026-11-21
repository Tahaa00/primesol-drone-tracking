# Oracle detector ceiling

**All measurements: reused practice data, not blind. Hardware: Apple M3 Pro CPU, Darwin arm64.**

Frozen base `1b6432f`; camera correction OFF, CNN OFF, cloud OFF, motion weight 0, backfill OFF. No tracker configuration or src changes. Existing environment reused; no installs, training, Pi access or new datasets/models. GT identifiers are used internally only to keep miss bursts on a continuous trajectory; caches contain boxes and scores only, never GT identities.

## Results — reused practice data, not blind

Baseline reproduced before generation: IDF1 0.800330, MOTA 0.749374, nine IDSW, twelve IDs, four of eleven same-ID returns. Each noisy row is the arithmetic mean [min–max] across seeds 0–4; pooling is across videos within each seed, not a mean of per-video IDF1. Same-ID counts are x/11 per run; their means may be fractional. GT identities are sequence-local (two per video). DetF1 scores emitted tracker boxes at IoU 0.5; it is not raw oracle recall.

| Level | Pooled IDF1 | MOTA | IDSW | IDs (GT 6) | DetF1 | Same-ID /11 | Easy IDF1 | Medium IDF1 | Hard IDF1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cal500 baseline | 0.800 | 0.749 | 9.0 | 12.0 | 0.877 | 4.0 | 0.903 | 0.798 | 0.761 |
| L0 | 0.868 | 0.977 | 7.0 | 10.0 | 0.989 | 6.0 | 0.912 | 0.992 | 0.802 |
| L1 | 0.742 [0.472–0.846] | 0.919 [0.918–0.921] | 10.0 [7.0–14.0] | 10.4 [10.0–11.0] | 0.959 [0.958–0.960] | 5.8 [5.0–7.0] | 0.749 [0.605–0.923] | 0.898 [0.685–0.962] | 0.679 [0.335–0.792] |
| L2 | 0.582 [0.502–0.657] | 0.454 [0.451–0.459] | 15.2 [11.0–21.0] | 15.0 [13.0–16.0] | 0.761 [0.759–0.762] | 4.6 [3.0–6.0] | 0.565 [0.346–0.711] | 0.636 [0.490–0.692] | 0.566 [0.459–0.621] |
| L3 | 0.412 [0.325–0.478] | 0.184 [0.180–0.187] | 22.2 [15.0–27.0] | 18.2 [17.0–20.0] | 0.665 [0.663–0.668] | 3.0 [2.0–5.0] | 0.414 [0.318–0.524] | 0.388 [0.361–0.430] | 0.421 [0.299–0.562] |
| L0+misses-only | 0.749 [0.713–0.783] | 0.862 [0.861–0.863] | 10.6 [9.0–13.0] | 11.2 [10.0–12.0] | 0.927 [0.927–0.928] | 6.2 [6.0–7.0] | 0.786 [0.629–0.855] | 0.756 [0.604–0.918] | 0.732 [0.687–0.754] |
| L0+FPs-only | 0.628 [0.567–0.670] | 0.571 [0.568–0.576] | 11.6 [9.0–16.0] | 15.2 [14.0–16.0] | 0.821 [0.820–0.823] | 4.0 [2.0–5.0] | 0.733 [0.669–0.777] | 0.547 [0.529–0.567] | 0.619 [0.540–0.672] |

L0 is the measured perfect-box ceiling on these clips, not a theoretical upper bound over every possible detector. L1 seed 0: pooled IDF1 0.846232, MOTA 0.921001, seven switches, ten IDs, DetF1 0.959931 and 6/11 returns. L1 seed 1 falls to 0.471949 IDF1 despite DetF1 0.960093: seed sensitivity matters more than a single favorable run.

The paired single-factor means fall from L0 IDF1 0.867744 to misses-only 0.749235 (−0.118509) and FPs-only 0.627850 (−0.239895). Persistent synthetic branch FPs hurt more under this specified model; this does not establish their frequency in deployment.

## Remaining tracker failures — reused practice data, not blind

Perfect boxes still yield seven switches and five failed returns. Both L0 and L1 seed 0 leave:

- Easy GT2: tentative competition fragments the active ID; edge return fails the size-ratio gate.
- Hard GT1: early Mahalanobis gating fragments the ID, and later confirmation favors the earlier ID over the immediate pre-exit anchor.
- Hard GT2: size ratio exceeds three on return; later active gating fragments the ID again. Three-frame and one-frame pre-exit appearances never confirm.

Three baseline return failures disappear in both oracle runs: hard GT2 649→678 and hard GT1 1031→1087, 1130→1148. The last event is scorer-dependent: baseline restores an earlier true identity but differs from the immediate anchor. Other failures can change form rather than disappear. Full per-event evidence and seven source-root lines are in external `report.md`.

## Reproduction and evidence

```sh
python scripts/oracle_detections.py --gt "$GT" --template "$CAL500_NPZ" --out "$ORACLE_NPZ" --level L2 --seed 0
python scripts/eval_oracle.py --cache-dir "$CAL500_CACHE" --videos "$PRACTICE_ROOT" --out "$ORACLE_OUT"
python -m pytest -q
```

The output directory contains `report.md`, `summary.json`, input SHA256 provenance, every cache/prediction, per-seed generation counts, baseline/L0/L1 seed-zero return diagnostics and byte-identical instrumented switch evidence. Independent RNG streams make the miss-only and FP-only ablations exactly match the corresponding L2 patterns. No GT IDs enter NPZs. Existing tracker, cache schema and defaults remain unchanged.

Apple M3 Pro CPU, Darwin arm64; existing Python 3.14 environment: 493 tests passed, seven skipped. End-to-end FPS and mAP were not measured. This synthetic error model and reused practice data cannot establish blind generalization. No new model, library or dataset was added.
