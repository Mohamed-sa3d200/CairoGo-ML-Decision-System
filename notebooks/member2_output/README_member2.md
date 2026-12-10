# Member 2 deliverables (Tasks 3, 3b, 8 + validation for Part 2)

Put these files in the **team repo root** (= future ZIP root):

| File | What it is | Goes where |
|---|---|---|
| `predict.py` | Task 8: `python predict.py --input in.csv --output out.csv` | ZIP root |
| `model.joblib` | saved Pipeline + zone map + zone types + driver-rating lookup | ZIP root |
| `holdout_predictions.csv` | Task 3b: `trip_id,p_fail` for all 2958 holdout rows | ZIP root (not `notebooks/`) |
| `results_member2_fragment.json` | keys `validation, knn_scaling, nn_scaling, nn_decision, self_reported_holdout_recall, calibration` | merge into `results.json` (rename inner keys to match RESULTS_SCHEMA.md) |
| `validation_predictions.csv` | time-split validation predictions + `request_failed` + `pickup_zone_type` | for the other members (misses by zone, segments, calibration, uncertainty). Not for the ZIP. |
| `task3_model_comparison.py`, `task3_comparison.csv` | Task 3 experiment (6 models, same split) | csv is evidence; script can go to `src/models/` |
| `train_final_model.py` | rebuilds model.joblib, holdout file, validation file | keep in repo / `src/models/` |

## Re-train with the contract's scikit-learn (IMPORTANT)
`model.joblib` was built with scikit-learn 1.9.1. PREDICT_CONTRACT.md names **1.8.0**. If loading fails, rebuild it on a machine with 1.8.0:

    pip install scikit-learn==1.8.0
    python train_final_model.py ../CairoGo_pack_v08      # writes model.joblib, holdout_predictions.csv, ...

Put `scikit-learn==1.8.0` in requirements.txt.

## Checks already done
* `predict.py` output on holdout_inputs.csv is byte-identical to `holdout_predictions.csv` and equals the file the team already used (max diff 0.0), so decisions.csv stays valid.
* Works on: 1 row, 50 odd rows (NaN, unseen zone, unknown driver, unknown payment, distance 0, text in a number column, old zone name), an empty file, a file missing columns.
* Does not read pack CSVs or the internet.
