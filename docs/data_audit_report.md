# Data Audit Report

## Dataset / version
- Team pack version: `CairoGo_pack_v08` (version `8`, Leader ID `20230558`)
- Files audited: `trips.csv` (`28,260` rows), `recent_labelled.csv` (`3,544` rows), `zones.csv` (`24` rows), `drivers.csv` (`1,500` rows)
- Notebook: `notebooks/member1_audit.ipynb`
- Shared cleaning implementation: `src/audit/clean.py`

## Join loss / zone mapping
- Join keys: `pickup_zone`, `dropoff_zone` -> `zones.csv` (`zone_name`, `legacy_name`)
- Unmatched `pickup_zone` before repair: `3,280 / 28,260` = `0.116065` (`11.61%`); across pickup or dropoff: `20.46%` (`0.204636`)
- Legacy names found: `Garden City` (`1,459` pickup / `1,723` dropoff), `New Cairo` (`1,145` / `812`), `Qalyub` (`676` / `320`)
- Repair applied: `zones["legacy_name"] -> zones["zone_name"]` in `src/audit/clean.py`
- Unmatched rows after repair: `0`

## Unit shift / drift
- Column investigated: `est_fare` (`est_fare / distance_km`)
- Baseline (`trips.csv`): median `9.2304` EGP/km (`0` rows > 100)
- Recent (`recent_labelled.csv`): median `908.3985` EGP/km (`98.41x` factor; `100%` of rows > 100), starting at `2026-08-30 00:17:25` (piastres vs. EGP)
- Repair rule: divide `est_fare` by `100` where `est_fare / distance_km > 100` (with zero-distance guard)
- Validation after repair: `recent_labelled.csv` median `9.0840` EGP/km (max `63.5897`); Logistic Regression `Recall@15` on `recent_labelled.csv` improved from `0.1463` to `0.3514`

## Leakage audit
- Excluded post-trip columns and single-column `max(AUC, 1 - AUC)` on `trips.csv`:
  - `actual_trip_time_min`: `1.0000`
  - `cancel_reason`: `1.0000`
  - `trip_rating`: `0.8508`
  - `support_ticket_flag`: `0.6194`
- All four are dropped in `src/audit/clean.py` (`errors="ignore"`).

## Missingness (MNAR)
- `weather` missing share: `0.068825` (`6.88%`); fail rate `0.2627` missing vs `0.2264` present (`+0.036314`)
- `rating` (via `drivers.rating_avg`) missing share: `0.099540` (`9.95%`); fail rate `0.2631` missing vs `0.2251` present (`+0.037930`)
- Interpretation: `informative` — rows are retained, `weather` NaNs filled with `"missing"`, and `weather_missing` / `rating_missing` binary flags added.

## Confounding investigation
- Relationship: `distance_km` vs `actual_trip_time_min` on `21,791` completed trips (`request_failed == 0`)
- Confounder: `pickup_zone_type`
- Global OLS slope: `-0.178224` min/km (downtown: `7.35 km` / `40.25 min`; airport: `18.95 km` / `26.40 min`)
- Within-zone OLS slope: `+0.476430` min/km
