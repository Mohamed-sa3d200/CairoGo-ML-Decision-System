# CairoGo ML Decision System

**Repository:** https://github.com/Mohamed-sa3d200/CairoGo-ML-Decision-System.git  
**Team Pack:** `CairoGo_pack_v08` (Leader ID: `20230558`, Version `8`)

## Team Roster & Workstreams

| Student ID | Role | Primary Responsibilities |
|---|---|---|
| `20230558` | Team Leader (Member 1) | Data audit (join loss, unit shift, leakage, confounding, MNAR) and shared cleaning (`src/audit/clean.py`, `notebooks/member1_audit.ipynb`) |
| `20231062` | Member 2 | Failure prediction modeling, chronological validation, final model training & serialization (`notebooks/member2_model.ipynb`, `train_final_model.py`, `predict.py`) |
| `20231141` | Member 3 | Customer segmentation (`KMeans`, `k=5`), adaptive `Local-k` evaluation, and segment-quota decision analysis (`notebooks/member3_work.py`, `segments.csv`) |
| `20231026` | Member 4 | NLP review classification (`MultinomialNB`, `LinearSVC`), disagreement analysis, and recent-period policy & bootstrap evaluation (`notebooks/team_analysis.ipynb`, `policy_outputs/`) |
| `20231021` | Member 5 | V4 decision policy (`policy.py`, `build_history.py`, `decisions.csv`), FastAPI service (`service/`), Docker packaging, and Streamlit dashboard (`dashboard/`) |

## Final Model & Decision Policy

- **Final Model:** `HistGradientBoostingClassifier(random_state=0)` inside a scikit-learn `ColumnTransformer` + `Pipeline` (`model.joblib`, rebuilt with `train_final_model.py`), trained on 28,260 cleaned historical trips (`trips.csv`) using 12 request-time features (7 numeric, 5 categorical). Validation `ROC-AUC = 0.9343`, `Recall@15 = 0.6069`, `Brier = 0.0745`. Recent-period (`recent_labelled.csv`, 3,544 rows) `Recall@15 = 0.6606` (95% bootstrap CI `[0.6309, 0.6859]`).
- **Final Decision Policy:** `lambda_price_search` (`proposed` in `policy.py`), searching `LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]` to maximize simulated expected incremental benefit (`EIB = p_fail * effectiveness * est_loss - cost`) subject to 15% batch capacity and 3.0 EGP/request budget.

## Operational Recommendation

On the 2,958 public holdout requests (`capacity = 443`, `budget = 8,874 EGP`), the `proposed` policy selects **363 actions** (`14` `CONTACT_CUSTOMER`, `109` `REASSIGN_DRIVER`, `240` `OFFER_INCENTIVE`) for **8,870 EGP** total cost and **11,038.68 EGP** simulated estimated benefit (outperforming `cost_aware` at `10,518.73 EGP` and `top_risk_contact` at `4,330.76 EGP`). Because the 8,874 EGP budget is exhausted before the 443-action capacity, budget—not operational capacity—is the binding constraint. All monetary figures are simulated under published assumptions; pilot on a small group before scaling.

## Reproduction Commands (from repository root)

```powershell
# 1. Build customer history (requires unpacked CairoGo_pack_v08)
python build_history.py CairoGo_pack_v08

# 2. Generate holdout predictions
python predict.py --input CairoGo_pack_v08/holdout_inputs.csv --output holdout_predictions.csv

# 3. Generate holdout decisions and dashboard summary
python policy.py --input CairoGo_pack_v08/holdout_inputs.csv --predictions holdout_predictions.csv --output decisions.csv --policy proposed --summary dashboard/summary.json

# 4. Prepare dashboard baseline & segment tables
python dashboard/prepare_dashboard_data.py CairoGo_pack_v08

# 5. Run Streamlit dashboard
streamlit run dashboard/app.py

# 6. Run FastAPI service (or Docker)
uvicorn service.app:app --port 8000
python service/test_request.py http://127.0.0.1:8000 CairoGo_pack_v08/holdout_inputs.csv

# 7. Run unit tests
python -m unittest discover -s tests
```
