# SynapSense seizure detection: final ML pipeline

Wrist band (XIAO nRF52840 Sense, LSM6DS3TR-C at 26 Hz). The model looks only at the acceleration magnitude |a|. It is compared with the OpenSeizureDetector (OSD) algorithm on the same people and the same recordings.

## Folder layout

```
<repo>/
├── data/                  # NOT in git (OSDB licence: no redistribution)
│   ├── accel/ gyro/ activity_key.txt   # WISDM 2019 watch
│   ├── V1.11/*.json                    # OSDB V1.11 (request access: osdb@openseizuredetector.org.uk)
│   └── processed/                      # everything the notebooks write
└── notebook/
    ├── 01_preprocessing.ipynb
    ├── 02_split_features.ipynb
    ├── 03_osd_baseline.ipynb
    └── 04_train_evaluate.ipynb
```

The notebooks use `ROOT = Path('..')`, so they must sit one folder below the repo root.

## Run order

| # | Notebook | Reads | Writes (`data/processed/`) | Time |
|---|---|---|---|---|
| 01 | preprocessing | WISDM txt, OSDB json | `wisdm_watch_26hz.pkl`, `osdb_26hz.pkl`, `X_all.npy`, `meta_all.pkl`, `wisdm_windows.npz` | 10-20 min |
| 02 | split + features | `meta_all.pkl`, `X_all.npy` | `split_by_person.csv`, `features_all.pkl`, `features_ctx.pkl` | 5-10 min |
| 03 | OSD baseline | OSDB json, `wisdm_watch_26hz.pkl`, split | `osd_baseline_events.pkl`, `osd_baseline_wisdm.pkl`, `osd_baseline_table.csv`, `osd_dp_values.pkl` | 10-20 min |
| 04 | train + evaluate | all of the above | `model_oof.pkl`, `test_pred.pkl`, `final_small_rf.joblib` | 10-15 min |

Each notebook starts from files on disk, so you never need to keep an old kernel alive. In 04, TEST2 also runs on its own after a kernel restart.

## What each step does

1. **Preprocessing (01).** Both datasets end up in the same form: g units, 26 Hz, ±8 g clip, 0.5-10 Hz band (the same causal filter as the MCU), and 10 s windows.
   - Step: 1 s for seizures and WISDM, 5 s for the large false-alarm and NDA files.
   - Seizure windows outside seizureTimes get `train_use = False`. They are used for evaluation but never for training.
2. **Split (02).**
   - The test set holds 20 % of the people (45 people), split by person type and chosen out of 2000 seeds.
   - Inside train, people are grouped into 5 CV folds.
   - No person is on both sides.
3. **Features (02).**
   - B: 14 features per window (time, spectrum and rhythm).
   - Context: 27 features from the last 30 s and 60 s (mean and max of 6 features, strong-motion share, strong-motion duration).
   - D: B plus the 27 context features (41 in total).
4. **OSD baseline (03).** The OSD app algorithm (V0) with its default settings:
   - A datapoint counts as "in alarm" when roi > 100 and ratio > 57.
   - ALARM fires after 3 such datapoints in a row.
   - 03 also saves roi and ratio for every datapoint, so 04 can re-tune the two thresholds.
5. **Final model (04).**
   - Two small random forests: 30 trees, depth 8, min_samples_leaf 20.
   - Score p = 0.5·B + 0.5·D. An alarm fires when p ≥ threshold for 5 s.
   - Training: non-seizure windows are under-sampled to 3:1, and each person gets the same total weight within their class.
6. **Honest test (04).**
   - The threshold is fixed on train out-of-fold predictions: the best TC TPR whose FA share and WISDM share are both at or below OSD default on train. The result is 0.59.
   - Only then are the test people scored, once.
   - 95 % intervals come from resampling test people 2000 times.

## Results (small RF, threshold 0.59)

Unit: share of ~3 min recordings. TC = tonic-clonic seizure detected inside seizureTimes. FA = OSD false-alarm events. WISDM = one person doing one activity.

| | TC TPR | TC per-person mean | FA alarmed | NDA alarmed | WISDM alarmed |
|---|---|---|---|---|---|
| Model, train OOF | 0.636 | 0.679 | 0.236 | 0.043 | 0.111 |
| OSD default, train | 0.558 | 0.704 | 0.259 | 0.037 | 0.171 |
| **Model, TEST** | **0.871** | | 0.277 [0.226, 0.366] | | 0.120 [0.069, 0.178] |
| **OSD default, TEST** | **0.643** | | 0.260 [0.204, 0.312] | | 0.171 [0.125, 0.206] |

On test, the TC difference (model − OSD) has a 95 % interval of [0, 0.333]. Test TC events come from only 3 people.

**Tuned OSD** (big RF run, same rule):
- Rule 1 picks the default (100, 57) again.
- All 121 grid points lie below the model curve.
- If OSD is pushed down to the model's WISDM level, the best pair (50, 67.5) gets TC 0.258 on train and 0.371 on test.

**Conclusion.**
- At the same level of alarms in tricky moments (FA), the model catches more tonic-clonic seizures than OSD.
- It also raises fewer alarms in everyday activities.
- It is not proven better per person: on train, the per-person mean is 0.679 vs 0.704.
- Most of the gain comes from two people: 733 (test) and 1643 (train).
- Bias caveat: many OSDB seizure events were recorded because OSD raised an alarm, so the data favours OSD.

Full write-up: Claude Doc "SynapSense 발작 감지 모델: 결과와 OSD 비교".

## Tried and dropped (code kept in `ml/*.md` and the old notebooks)

| Try | Result (train OOF) | Where |
|---|---|---|
| Heart rate (MAX30102) | AUC 0.860 with HR vs 0.865 without | `hr_check_cells.md`, `HR_check.ipynb` |
| 3-axis features | No gain (within 1 TC event) | `three_axis_cells.md`, `Test_axial_data.ipynb` |
| 1D CNN (~20k params) | TC 0.424 vs 0.585 at FA 0.2; worse | `cnn_cells.md`, `CNN.ipynb` |
| Logistic regression, HGB | TC 0.475 / 0.548 vs 0.636 | `classifier_comparison_cells.md` |
| Big RF (200 trees, depth 12) | Same TC (0.631), lower per-person mean (0.551), 10x larger | `rf_cv_cells.md`, `test_evaluation_cells.md` |

## Data rules

- Never commit OSDB raw or processed data (`.gitignore`). Commit code only.
- Every teammate requests OSDB access on their own. Do not share the download link.
- The `desc` field is never read, because it may hold personal information.
- OSDB licence: credit OSDB, publish the results, and include the comparison with OSD (03 and 04 do this).
