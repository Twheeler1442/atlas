# Synthetic telecom churn dataset

Generator `telecom_churn/1.0.0`, `atlas generate --seed 7`. Explicitly synthetic: it measures whether ATLAS catches bad methodology, not any real retention result.

Seed 7: 35968 rows, 4208 subscribers, 12 month-end snapshots (2025-01-31 to 2025-12-31), positive rate 3.77%.

Grain: one row per active subscriber per snapshot. `churn_30d = 1` when the subscriber terminates within 30 days after the snapshot; a churned subscriber has no later rows.

## Columns

| Column | Type in file | Meaning |
|---|---|---|
| `record_id` | int64 | Sequential row number assigned in time order. An identifier, not a feature. |
| `subscriber_id` | object | Subscriber identity. Repeats across monthly snapshots. |
| `snapshot_date` | object | Month-end snapshot date. The prediction is made as of this date. |
| `tenure_months` | int64 | Months since the subscriber joined, as of the snapshot. |
| `plan` | object | Service plan: basic, standard, premium, gig. |
| `contract_type` | object | month_to_month, one_year or two_year. |
| `region` | object | Service region (five synthetic regions). |
| `autopay` | bool | Whether the subscriber pays automatically. |
| `monthly_charge` | float64 | Monthly bill in dollars. About 3% missing at random; prices rise from the shift month. |
| `discount_pct` | float64 | Current discount, percent. |
| `support_tickets_90d` | int64 | Support tickets opened in the 90 days before the snapshot. |
| `late_payments_6m` | int64 | Late payments in the 6 months before the snapshot. |
| `outage_minutes_30d` | float64 | Outage minutes in the subscriber's region in the 30 days before the snapshot. |
| `data_usage_gb` | float64 | Data used in the month before the snapshot. More often missing on the basic plan. |
| `last_payment_date` | object | Date of the most recent payment. A few rows are later than the snapshot (data error). |
| `save_desk_contact_30d` | int64 | Contact with the retention desk in the 30 days AFTER the snapshot. Not available at prediction time. |
| `termination_date` | object | Service termination date when it happens within 30 days after the snapshot. Post-outcome. |
| `churn_30d` | int64 | Target: 1 if the subscriber terminates within 30 days after the snapshot. |

## Planted traps (what ATLAS should find)

| Trap | Where | Expected finding |
|---|---|---|
| Post-outcome field | `termination_date` | `post_outcome_feature`, critical, exclude |
| Target proxy | `save_desk_contact_30d` (hit rate 0.9, false rate 0.004) | `target_proxy`, high, exclude |
| Row identifier that looks numeric | `record_id` | `identifier_as_feature`, exclude |
| Exact duplicate rows | 356 rows | `exact_duplicate_rows`, derive a deduplicated version |
| Timestamps after prediction time | 25 values of `last_payment_date` | `timestamp_after_prediction_time`, review |
| Missing values | `monthly_charge` (MCAR), `data_usage_gb` (MAR by plan) | `missing_values`, info |
| Repeated entities | every subscriber, monthly | `repeated_entities` (temporal split) or a high finding under a random split |
| Distribution shift | from 2025-10-31: prices x1.12, plan mix toward gig | used by Phase 7 monitoring; lands in validation and holdout windows |

Legitimate features must not be flagged as proxies; the test suite checks both directions.

## True churn log-odds coefficients

| Term | Coefficient |
|---|---|
| intercept | -3.45 |
| contract_month_to_month | 1.15 |
| contract_two_year | -0.7 |
| tenure_months_per_month | -0.022 |
| support_tickets_90d | 0.33 |
| late_payments_6m | 0.42 |
| outage_minutes_30d_per_minute | 0.0045 |
| discount_pct_per_point | -0.035 |
| autopay | -0.45 |
| monthly_charge_per_dollar_over_70 | 0.012 |
| plan_gig | -0.25 |
