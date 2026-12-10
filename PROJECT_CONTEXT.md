# PROJECT_CONTEXT.md — CairoGo ML Decision System

## 1. Project Overview

### What the Project Is About
**CairoGo** (`CairoGo-ML-Decision-System`) is an end-to-end team Machine Learning decision-support system for ride-hailing trip requests in Cairo. It integrates five workstreams:
1. **Data Auditing & Cleaning** (`notebooks/member1_audit.ipynb`, `src/audit/clean.py`)
2. **Failure Prediction Modeling** (`features.py`, `notebooks/member2_model.ipynb`, `src/models/train_model.py`, `src/models/predict.py`, `predict.py`)
3. **Customer Segmentation & Adaptive Local-k Analysis** (`notebooks/member3_work.py`, `segments.csv`, `notebooks/member3_output/`)
4. **NLP Review Classification & Recent-Period Policy Evaluation** (`notebooks/team_analysis.ipynb`, `reviews/reviews_labelled.csv`, `policy_outputs/`, `results.json`)
5. **V4 Decision Policy, Dockerized FastAPI Service & Streamlit Dashboard** (`DECISION_RULES.json`, `policy.py`, `service/`, `dashboard/`)

### Main Objective and Problem Solved
- **Predictive objective:** Estimate `p_fail` (probability that `request_failed == 1`) using only request-time features, evaluated via `ROC-AUC` and `Recall@15` on the top 15% riskiest trips.
- **Segmentation & local analysis objective:** Segment customers into behavioral/geographic clusters (`KMeans`) to test whether segment-aware quotas/blends improve decision outcomes, and evaluate whether adaptive `Local-k` nearest neighbors outperforms fixed-k kNN under asymmetric failure cost.
- **NLP objective:** Classify 5-level text reviews (`Very bad`, `Bad`, `Good`, `Very good`, `Excellent`) using Bag-of-Words and TF-IDF with `MultinomialNB` and `LinearSVC`, and explain model disagreements.
- **Decision & serving objective:** Select optimal actions (`NO_ACTION`, `CONTACT_CUSTOMER`, `REASSIGN_DRIVER`, `OFFER_INCENTIVE`) maximizing simulated expected incremental benefit (`EIB`) under 15% capacity and 3.0 EGP/request budget constraints, exposed via FastAPI (`/predict`, `/decide`) and Streamlit.

### Machine Learning Problem Types
- **Binary Classification** (`request_failed` ∈ `{0, 1}`): `LogisticRegression`, `HistGradientBoostingClassifier`, and `Local-k` / `kNN`.
- **Unsupervised Clustering**: `KMeans` customer segmentation (`k = 5`).
- **Multi-class Text Classification** (5 classes): `MultinomialNB` and `LinearSVC` with `CountVectorizer` and `TfidfVectorizer`.
- **Constrained Prescriptive Optimization**: Lagrangian budget-price search (`policy.py`).

### Datasets & Lookup Files Used
- **Raw data pack** (`CairoGo_pack_v08/`, gitignored and not in repo): `trips.csv` (28,260 rows, May 1–Aug 29, 2026), `holdout_inputs.csv` (2,958 rows, Sep 13–26, 2026), `customers.csv`, `zones.csv`, `drivers.csv`.
- **Datasets present in repo:**
  - `recent_labelled.csv` (3,544 rows, Aug 30–Sep 12, 2026, 18 columns).
  - `reviews/reviews_labelled.csv` (5,500 rows, 3 columns: `review_id`, `text`, `rating_label`).
  - `zones_lookup.csv` (24 zones), `drivers_lookup.csv` (1,500 drivers), `customer_history.csv` (5,284 customers), `segments.csv` (5,376 customers).

### Overall End-to-End Workflow
```text
Raw Requests + zones_lookup.csv + drivers_lookup.csv
   │
   ▼
`src/audit/clean.py::clean()` + `features.py::prepare_features()`
   │  - Normalize legacy zones, fix 100x fare unit shift, drop 4 leakage cols,
   │    impute weather="missing" + weather_missing, join driver rating + rating_missing,
   │    map pickup_zone_type & dropoff_zone_type
   ▼
`src/models/final_model.joblib` (ColumnTransformer + HistGradientBoostingClassifier)
   │  - Outputs `p_fail` -> `holdout_predictions.csv` & `recent_predictions.csv`
   ▼
`policy.py` + `DECISION_RULES.json` + `customer_history.csv`
   │  - Computes `est_loss`, runs `proposed()` lambda-price search, checks constraints
   ▼
Consumers: `decisions.csv`, `policy_outputs/`, `dashboard/app.py`, `service/app.py`
```

### Technologies, Languages, and Libraries
- **Language:** Python 3 (Dockerfile and local `.venv` use Python 3.13)
- **ML & Data:** `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`
- **API & UI:** `fastapi`, `uvicorn[standard]`, `pydantic`, `streamlit`
- **Notebooks & Visualization:** `jupyter`, `matplotlib`
- **Containerization:** Docker (`service/Dockerfile`, `.dockerignore`)

---

## 2. Complete Project Structure

```text
CairoGo-ML-Decision-System/
├── .dockerignore                          # Excludes .venv, .git, __pycache__, notebooks, data
├── .gitignore
├── README.md                              # Team engineering playbook & deliverable contracts (868 lines)
├── requirements.txt                       # Unpinned Python dependencies (10 packages)
├── team.csv                               # Team roster (partially filled)
├── DECISION_RULES.json                    # V4 decision policy config (actions, costs, loss, constraints)
├── build_history.py                       # Builds customer_history.csv from trips.csv + recent_labelled.csv
├── customer_history.csv                   # Completed-trip counts (5,284 customers)
├── drivers_lookup.csv                     # Driver ratings (1,500 drivers)
├── zones_lookup.csv                       # Zone names & zone_type (24 zones)
├── segments.csv                           # Customer cluster assignments (5,376 customers, clusters 0–4)
├── recent_labelled.csv                    # Recent labelled trips (3,544 rows, Aug 30–Sep 12)
├── recent_predictions.csv                 # Model p_fail predictions on recent_labelled.csv (3,544 rows)
├── holdout_predictions.csv                # Root holdout predictions (2,958 rows)
├── features.py                            # Shared feature prep calling src.audit.clean.clean()
├── predict.py                             # Root CLI entrypoint calling src.models.predict.main()
├── policy.py                              # V4 decision policy engine, baselines, constraint checker & CLI
├── decisions.csv                          # Holdout policy decisions (2,958 rows)
├── results.json                           # Root results JSON (currently holds `review_disagreements`)
├── test_model.py                          # Verifies predict_requests() vs notebooks/holdout_predictions.csv
├── member2_model_code.txt                 # Plain-text dump of member2_model.ipynb cells
├── dashboard/
│   ├── README.md                          # Placeholder
│   ├── app.py                             # Streamlit operations dashboard (125 lines)
│   ├── prepare_dashboard_data.py          # Computes baseline & segment tables -> JSONs
│   ├── summary.json                       # Holdout policy summary metrics
│   ├── dashboard_data.json                # Baseline comparison & segment table for dashboard
│   └── decision_member5_fragment.json     # `decision` JSON fragment formatted for results.json
├── docs/
│   ├── data_audit_report.md               # Unfilled audit template
│   ├── data_dictionary_notes.md           # Unfilled data dictionary instructions
│   └── team_workflow.md                   # Git branching & reproducibility guidelines
├── notebooks/
│   ├── holdout_predictions.csv            # Member 2 holdout predictions (2,958 rows)
│   ├── member1_audit.ipynb                # Member 1: Data Audit & Quality (30 cells)
│   ├── member2_model.ipynb                # Member 2: Model Training & Evaluation (24 cells)
│   ├── team_analysis.ipynb                # Member 4: NLP Review Models & Policy Eval (33 cells)
│   ├── member3_work.py                    # Member 3: Segmentation, Local-k & Segment Decision CLI (1,180 lines)
│   └── member3_output/                    # Member 3 generated CSVs & JSON fragments
│       ├── cluster_profile.csv
│       ├── segments.csv
│       ├── segmentation_fragment.json
│       ├── localk_fragment.json
│       ├── decision_fragment.json
│       ├── results_member3_fragment.json
│       └── cache/localk_r{0..5}.json
├── policy_outputs/                        # Member 4 policy runs on recent_labelled.csv (4 CSVs, 3,544 rows each)
│   ├── recent_no_action.csv
│   ├── recent_top_risk_contact.csv
│   ├── recent_cost_aware.csv
│   └── recent_proposed.csv
├── reviews/
│   └── reviews_labelled.csv               # 5,500 labelled text reviews (5 rating classes)
├── service/
│   ├── Dockerfile                         # Python 3.13-slim container running uvicorn service.app:app
│   ├── README_SERVICE.md                  # Service build & test instructions
│   ├── README.md                          # Placeholder
│   ├── app.py                             # FastAPI service (/health, /predict, /decide) via subprocess
│   ├── requirements.txt                   # Pinned Docker dependencies (8 packages)
│   └── test_request.py                    # HTTP smoke test for /health and /predict
├── src/
│   ├── audit/                             # clean.py + empty __init__.py
│   ├── decision/                          # Empty __init__.py + README.md
│   ├── features/                          # Empty __init__.py + README.md
│   └── models/                            # final_model.joblib, predict.py, train_model.py, empty __init__.py
└── tests/                                 # Empty test_audit.py, test_policy.py, test_predict.py, __init__.py
```

*(Excluded: `.git/`, `.venv/`, `__pycache__/`.)*

---

## 3. Detailed Code Analysis

### `src/audit/clean.py` & `features.py`
- **`clean(requests, zones, drivers)`** (`src/audit/clean.py`):
  1. Copies `requests`.
  2. Maps `zones["legacy_name"] -> zones["zone_name"]` on `pickup_zone` and `dropoff_zone`.
  3. Divides `est_fare` by `100` where `est_fare / distance_km > 100` (piastres to EGP).
  4. Drops leakage columns `["actual_trip_time_min", "cancel_reason", "trip_rating", "support_ticket_flag"]` (`errors="ignore"`).
  5. Adds `weather_missing` (`isna().astype(int)`) and fills `weather` NaNs with `"missing"`.
  6. Maps `drivers["driver_id"] -> drivers["rating_avg"]` into `rating` and adds `rating_missing`.
- **`prepare_features(requests, zones, drivers)`** (`features.py`): Calls `clean()` and maps `pickup_zone` / `dropoff_zone` to `pickup_zone_type` / `dropoff_zone_type`.

### `src/models/train_model.py`, `src/models/predict.py`, `predict.py`
- **`train_model.py`**: Loads `trips.csv`, `zones.csv`, `drivers.csv` from a hardcoded local `PACK` path, applies `clean()` + `zone_type` mapping, fits `ColumnTransformer` + `HistGradientBoostingClassifier(random_state=0)` on all 28,260 rows, and saves `src/models/final_model.joblib`.
- **`src/models/predict.py`**: Loads `final_model.joblib` at import time; `predict_requests(requests, zones, drivers)` calls `prepare_features()` and returns DataFrame(`trip_id`, `p_fail`). `main()` provides the `--input`/`--output` CLI using `zones_lookup.csv` and `drivers_lookup.csv`. `predict.py` at root delegates to `src.models.predict.main()`.

### `notebooks/member3_work.py`
- **Segmentation (`build_customer_features`, `run_segmentation`):** Aggregates 15 usage/geography features per `customer_id` from `trips.csv` + `customers.csv` + `zones.csv`, standardizes with `StandardScaler`, sweeps `KMeans(k=2..10, n_init=10, seed=42)`, checks 20 bootstrap 80%-subsample `adjusted_rand_score` stability, selects `k=5`, refits with `n_init=50`, orders clusters by size descending, and writes `segments.csv` + `cluster_profile.csv` + `segmentation_fragment.json`.
- **Adaptive Local-k (`request_features`, `knn_graph`, `local_k_train`, `local_k_predict`, `localk_resample`, `localk_aggregate`):** Builds 24 standardized request-time features on 6 expanding time-chunks of `trips.csv`. `local_k_train` finds `M=21` neighbors, picks `k_i` ∈ `[3, 5, 7, 9, 12, 15, 20]` per training point by leave-one-out MSE, computes consensus `(2*y_i + sum_k_nbrs)/(2 + k_i)`, and `local_k_predict` averages consensus of the `r=3` nearest training points. Compares `(4*FN + FP)/n` at threshold `0.2` against best training-selected fixed-k kNN.
- **Segment Decision Analysis (`run_decision`, `segment_quota_policy`):** Tests whether per-cluster capacity/budget quotas or 50/50 probability blending (`0.5*p_model + 0.5*cluster_fail_rate`) improves simulated benefit on `recent_labelled.csv` (with 500 bootstrap resamples).
- **`merge_fragments()`**: Combines `segmentation_fragment.json`, `localk_fragment.json`, and `decision_fragment.json` into `results_member3_fragment.json`.

### `policy.py`, `DECISION_RULES.json`, `build_history.py`
- **`build_history.py`**: Aggregates `request_failed == 0` counts per `customer_id` from `trips.csv` + `recent_labelled.csv` (or `--trips-only`) into `customer_history.csv`.
- **`policy.py`**: Implements V4 rules (`capacity = floor(0.15 * n)`, `budget = 3.0 * n`, `REASSIGN_DRIVER` requires `eta_estimate_min > 5`, `est_loss = 50 + 10 * min(completed_trips, 15)`). Implements `no_action`, `top_risk_contact`, `cost_aware` (`lam=0`), and `proposed` (grid search over `LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]` maximizing total `EIB` under capacity and budget, breaking ties by `trip_id` ascending). `check()` enforces all constraints.

### `service/app.py` & `dashboard/`
- **`service/app.py`**: FastAPI (`title="CairoGo Risk & Decision API"`, `version="4.0"`). Unlike direct Python imports, this starter-style service invokes `predict.py` and `policy.py` as **subprocesses** (`sys.executable`) via temporary CSV files on each `/predict` and `/decide` call, enforcing the exact `trip_id,p_fail` and `decisions` schemas.
- **`dashboard/prepare_dashboard_data.py`**: Evaluates all 4 policies on `holdout_inputs.csv` using `decisions.csv` `p_fail` and joins `segments.csv` to emit `dashboard/dashboard_data.json` and `dashboard/decision_member5_fragment.json`.
- **`dashboard/app.py`**: Streamlit UI displaying KPIs, holdout risk bands, model comparison (with fallback to `member2_model.ipynb` metrics), top 15 actions, capacity/budget progress bars, baseline comparison, segment table, and operational recommendation.

---

## 4. Dataset and Data Preprocessing

### Datasets & Dimensions
- **`trips.csv`:** 28,260 rows (`2026-05-01 00:11:56` to `2026-08-29 23:38:52`, fail rate `0.2289`).
- **`recent_labelled.csv`:** 3,544 rows (`2026-08-30 00:17:25` to `2026-09-12`, fail rate `0.1871`).
- **`holdout_inputs.csv`:** 2,958 rows (`2026-09-13` to `2026-09-26`).
- **`reviews/reviews_labelled.csv`:** 5,500 rows (`0` missing values; `Very good`: 1,936, `Excellent`: 1,866, `Good`: 778, `Bad`: 509, `Very bad`: 411).
- **`zones_lookup.csv`:** 24 rows; **`drivers_lookup.csv`:** 1,500 rows; **`customer_history.csv`:** 5,284 rows; **`segments.csv`:** 5,376 rows.

### Failure Prediction Features & Preprocessing Order (`member2_model.ipynb`, `train_model.py`, `predict.py`)
- **Numeric (7):** `distance_km`, `surge_multiplier`, `est_fare`, `eta_estimate_min`, `rating`, `weather_missing`, `rating_missing`.
- **Categorical (5):** `pickup_zone_type`, `dropoff_zone_type`, `weather`, `payment_method`, `service_level`.
- **Order:** `clean()` -> `zone_type` mapping -> (for validation) chronological 80/20 split (`22,608` train / `5,652` valid) -> `ColumnTransformer` (`SimpleImputer(median) -> StandardScaler` for numeric; `SimpleImputer(most_frequent) -> OneHotEncoder(handle_unknown="ignore")` for categorical).

### NLP Preprocessing (`notebooks/team_analysis.ipynb`)
- Stratified 80/20 split (`4,400` train / `1,100` val, `random_state=42`).
- Vectorized separately with default `CountVectorizer()` and `TfidfVectorizer()` (`19,935` vocabulary features).

---

## 5. Machine Learning Pipeline

### 1. Data Audit (`notebooks/member1_audit.ipynb`)
- **Missingness:** `rating` missing `9.95%` (fail rate `0.2631` vs `0.2251`); `weather` missing `6.88%` (fail rate `0.2627` vs `0.2264`).
- **Legacy zones:** `20.46%` of `trips.csv` rows used `Garden City`, `New Cairo`, or `Qalyub`; reduced to `0` by `clean()`.
- **Fare unit shift:** `recent_labelled.csv` median `est_fare / distance_km = 908.40` vs `9.23` in `trips.csv` (98.41x; 100% of recent rows shifted). Fixed to `9.08` median by `clean()`.
- **Leakage:** Single-column `max(AUC, 1-AUC)` for `actual_trip_time_min` (`1.0000`), `cancel_reason` (`1.0000`), `trip_rating` (`0.8508`), `support_ticket_flag` (`0.6194`) — all dropped.
- **Confounding:** Global `actual_trip_time_min` vs `distance_km` slope is `-0.1782` min/km across 21,791 completed trips; within-`pickup_zone_type` slope is `+0.4764` min/km.

### 2. Failure Prediction (`notebooks/member2_model.ipynb`, `src/models/train_model.py`)
- **Baseline:** `LogisticRegression(max_iter=1000)` inside `make_pipeline(preprocess, ...)`.
- **Selected Model:** `HistGradientBoostingClassifier(random_state=0)` inside `make_pipeline(preprocess, ...)`, retrained on 100% of `trips_clean` (28,260 rows). No hyperparameter tuning.
- **Metrics:** `roc_auc_score` and `recall_at_15`.

### 3. Customer Segmentation & Local-k (`notebooks/member3_work.py`)
- **Segmentation:** `KMeans` (`k=5`, `n_init=50`, `seed=42`) on 15 `StandardScaler`-transformed customer features (`silhouette = 0.2003`, `stability_ari = 0.9448`).
- **Local-k:** Adaptive neighborhood `k_i` ∈ `[3..20]` selected via LOO MSE over `M=21` neighbors, averaged over `r=3` training neighbors, evaluated via `(4*FN + FP)/n` at threshold `0.2` across 6 forward-in-time resamples.

### 4. NLP Review Classification (`notebooks/team_analysis.ipynb`)
- **Models:** `MultinomialNB()` and `LinearSVC(random_state=42, max_iter=20000, tol=1e-3)` on both BoW and TF-IDF.

---

## 6. Results and Visualizations

### Visualizations
- **Notebooks:** None (all notebook outputs are text tables/streams).
- **Dashboard (`dashboard/app.py`):** Streamlit `st.bar_chart` (risk bands, action counts, policy baselines) and `st.progress` (capacity/budget).

### Verified Model Results
- **Failure Prediction (`notebooks/member2_model.ipynb` & `notebooks/team_analysis.ipynb`):**
  - `LogisticRegression`: Validation `AUC = 0.8269`, `Recall@15 = 0.3774`.
  - `HistGradientBoostingClassifier`: Validation `AUC = 0.9343` (`0.9339` in earlier run), `Recall@15 = 0.6069` (`0.6022` in earlier run).
  - `final_model` on `recent_labelled.csv` (3,544 rows): `Recall@15 = 0.6606`, 1,000-sample bootstrap 95% CI `[0.6309, 0.6859]`.
- **Segmentation (`notebooks/member3_output/segmentation_fragment.json`, 5,376 customers):**
  - Cluster `0` (1,803): midtown-commuter, `18.2%` fail rate; Cluster `1` (1,602): downtown-core, `10.7%`; Cluster `2` (1,173): new-city, `33.2%`; Cluster `3` (601): suburban, `35.7%`; Cluster `4` (197): airport, `40.2%`.
  - Segment-quota policy validation (`recent_labelled.csv`): `+130.0 EGP` (`std = 202.87` -> `"no_difference"`); 50/50 probability blend: `-710.5 EGP` (`std = 217.46` -> `"hurts"`).
- **Local-k (`notebooks/member3_output/localk_fragment.json`, 6 resamples):**
  - `delta_cost_mean = -0.003161`, `delta_cost_std = 0.014622` -> `"no difference"`.
- **NLP Reviews (`notebooks/team_analysis.ipynb`, 1,100 val rows):**
  - `LinearSVC + TF-IDF`: `0.4982` acc | `MultinomialNB + BoW`: `0.4673` acc | `LinearSVC + BoW`: `0.4591` acc | `MultinomialNB + TF-IDF`: `0.4309` acc.
- **Decision Policy on Holdout (`dashboard/dashboard_data.json`, N = 2,958; capacity = 443, budget = 8,874 EGP):**
  - `no_action`: `0` EGP | `top_risk_contact`: `4,311.93` EGP (`443` actions, `2,215` EGP cost) | `cost_aware`: `10,475.92` EGP (`297` actions, `8,870` EGP cost) | `proposed`: `10,968.81` EGP (`356` actions: `10` contact, `104` reassign, `242` incentive; `8,870` EGP cost).
- **Decision Policy on Recent Labelled (`notebooks/team_analysis.ipynb`, N = 3,544; capacity = 531, budget = 10,632 EGP):**
  - `no_action`: `0` EGP | `top_risk_contact`: `5,171.16` EGP (`531` actions, `2,655` cost) | `cost_aware`: `12,445.89` EGP (`356` actions, `10,630` cost) | `proposed`: `12,930.44` EGP (`531` actions: `156` contact, `169` reassign, `206` incentive; `9,495` cost).

---

## 7. Project Dependencies and Execution

- **`requirements.txt` (unpinned):** `pandas`, `numpy`, `scikit-learn`, `joblib`, `fastapi`, `uvicorn[standard]`, `pydantic`, `matplotlib`, `streamlit`.
- **`service/requirements.txt` (pinned):** `numpy==2.3.5`, `pandas==2.2.3`, `scikit-learn==1.8.0`, `scipy==1.17.0`, `joblib==1.5.3`, `fastapi==0.166.0`, `uvicorn==0.56.0`, `pydantic==2.14.4`.
- **Key CLI Commands (from repo root):**
  - `python build_history.py <pack_folder>`
  - `python predict.py --input <requests.csv> --output <predictions.csv>`
  - `python policy.py --input <requests.csv> --predictions <predictions.csv> --output decisions.csv --policy proposed --summary dashboard/summary.json`
  - `python dashboard/prepare_dashboard_data.py <pack_folder>`
  - `streamlit run dashboard/app.py`
  - `uvicorn service.app:app --reload` (or `docker build -f service/Dockerfile -t cairogo-team .`)
  - `python service/test_request.py http://127.0.0.1:8000 <holdout_inputs.csv>`
  - `python notebooks/member3_work.py all`

---

## 8. Current Project Status

### Fully Implemented
- Member 1 audit & `src/audit/clean.py`.
- Member 2 model training, evaluation, `final_model.joblib`, `predict.py`, `holdout_predictions.csv`, `recent_predictions.csv`.
- Member 3 segmentation, Local-k, and segment decision analysis (`notebooks/member3_work.py`, `segments.csv`, `notebooks/member3_output/`).
- Member 4 NLP review models & `recent_labelled.csv` policy evaluation (`notebooks/team_analysis.ipynb`, `policy_outputs/`, `results.json`).
- Member 5 V4 decision policy (`policy.py`), FastAPI service (`service/app.py`, `Dockerfile`), and Streamlit dashboard (`dashboard/app.py`).

### Partially Implemented / Unfinished
- `results.json` currently contains **only** `review_disagreements`; Member 2/3/5 fragments (`dashboard/decision_member5_fragment.json`, `notebooks/member3_output/results_member3_fragment.json`) have not been merged into `results.json`.
- `team.csv` still has placeholder IDs (`LEADER_ID`, `MEMBER_4_ID`, `MEMBER_5_ID`).
- `tests/test_audit.py`, `tests/test_policy.py`, `tests/test_predict.py` are 0 bytes.
- `src/decision/`, `src/features/` contain only empty `__init__.py` and `README.md`.
- `docs/data_audit_report.md` and `docs/data_dictionary_notes.md` remain unfilled templates; `dashboard.png` is absent.

### Bugs, Potential Issues, and Inconsistencies
1. **Hardcoded Local Paths:** `src/models/train_model.py` and `test_model.py` hardcode `C:\Users\user\Downloads\Student_2_CairoGo_v00-v12_V4\CairoGo_pack_v08\CairoGo_pack_v08`.
2. **Notebook Markdown vs. Code Output Drift:** In `notebooks/member2_model.ipynb`, Cell 19 & 22 markdown still cite `0.934 / 0.602 / 0.659`, whereas the executed code cells printed `0.9343 / 0.6069 / 0.6606`.
3. **Subprocess Overhead in `service/app.py`:** `/predict` and `/decide` spawn `predict.py` and `policy.py` as fresh subprocesses on every HTTP request, reloading `final_model.joblib` and CSV lookups per call.
4. **Small-Batch `/decide` Constraint:** Because `capacity(n) = floor(0.15 * n)` and `budget(n) = 3.0 * n`, any `/decide` batch with `n < 7` has `capacity == 0` and always returns `NO_ACTION`.
5. **Missing Data Pack:** `CairoGo_pack_v08/` (`trips.csv`, `holdout_inputs.csv`, `customers.csv`) is not in the workspace.
6. **Zero-Division Assumption in `clean.py`:** `df["est_fare"] / df["distance_km"] > 100` lacks a `distance_km == 0` guard.
7. **Uncommitted Work:** Local `service/app.py`, `service/Dockerfile`, `service/requirements.txt`, `dashboard/app.py`, and all root `predict.py`/`features.py`/`holdout_predictions.csv` files are uncommitted in git.

---

## 9. Important Technical Details

- **Docker Context:** `.dockerignore` excludes `notebooks/` and `data/`, while `COPY . /app` includes `predict.py`, `policy.py`, `features.py`, `DECISION_RULES.json`, `zones_lookup.csv`, `drivers_lookup.csv`, `customer_history.csv`, and `src/models/final_model.joblib` required by `service/app.py`.
- **Two Separate Prediction Files:** `holdout_predictions.csv` (root, `83,226` bytes) and `notebooks/holdout_predictions.csv` (`83,168` bytes) both exist; `test_model.py` compares against `notebooks/holdout_predictions.csv`.
- **Policy Determinism:** `policy.py` breaks score ties by `trip_id` ascending and `LAMBDAS` ties in favor of smaller `lam`.

---

## 10. Questions and Uncertainties

1. **Final `results.json` Merge:** `results.json` only has `review_disagreements`; whether/when `results_member3_fragment.json`, `decision_member5_fragment.json`, and Member 1/2 sections will be merged is unconfirmed.
2. **Origin of `reviews/reviews_labelled.csv`:** The 5,500 reviews are restaurant/venue reviews rather than CairoGo ride-hailing reviews, presumably supplied in the course pack for the NLP task.
3. **Unassigned Team Members:** `team.csv` does not identify `LEADER_ID`, `MEMBER_4_ID`, or `MEMBER_5_ID`.
