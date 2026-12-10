# Data Dictionary Notes

| Column | Source | Availability Timing | Permitted for Prediction | Handling in `src/audit/clean.py` & `features.py` |
|---|---|---|---|---|
| `trip_id` | Requests | At request | Identifier only | Preserved for output alignment & tie-breaking |
| `customer_id` | Requests | At request | Identifier / history lookup | Used in `policy.py` for `completed_trips`; not a model feature |
| `driver_id` | Requests | At request | Join key only | Joined to `drivers.csv` (`rating_avg`) |
| `request_ts` | Requests | At request | Time-split ordering | Used for chronological train/valid splitting |
| `pickup_zone`, `dropoff_zone` | Requests | At request | Yes (via `zone_type`) | Normalized via `legacy_name -> zone_name`; mapped to `pickup_zone_type`, `dropoff_zone_type` |
| `distance_km` | Requests | At request | Yes | Numeric feature |
| `surge_multiplier` | Requests | At request | Yes | Numeric feature |
| `est_fare` | Requests | At request | Yes | Rescaled `/ 100` when `est_fare / distance_km > 100` |
| `eta_estimate_min` | Requests | At request | Yes | Numeric feature; also used by `policy.py` (`REASSIGN_DRIVER` requires `> 5`) |
| `weather` | Requests | At request | Yes | NaNs filled with `"missing"` + `weather_missing` flag |
| `payment_method` | Requests | At request | Yes | Categorical feature (one-hot encoded) |
| `service_level` | Requests | At request | Yes | Categorical feature (one-hot encoded) |
| `rating` (`rating_avg`) | `drivers.csv` | Before/at request | Yes | Joined by `driver_id` + `rating_missing` flag |
| `request_failed` | `trips.csv`, `recent_labelled.csv` | After request | **Target** (`0`/`1`) | Prediction target only; absent in `holdout_inputs.csv` |
| `actual_trip_time_min` | `trips.csv`, `recent_labelled.csv` | After completion | **No (Leakage)** | Dropped in `clean.py` |
| `cancel_reason` | `trips.csv`, `recent_labelled.csv` | After cancellation | **No (Leakage)** | Dropped in `clean.py` |
| `trip_rating` | `trips.csv`, `recent_labelled.csv` | After completion | **No (Leakage)** | Dropped in `clean.py` |
| `support_ticket_flag` | `trips.csv`, `recent_labelled.csv` | After trip | **No (Leakage)** | Dropped in `clean.py` |
