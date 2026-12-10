# Data

| File | Rows | What it is |
|---|---|---|
| `churn_train.csv` | 9,996 | Has the `churned` label (0/1). Signups 2024-01-01 to 2025-05-27. |
| `churn_holdout.csv` | 2,484 | Same columns without `churned`; the project predicts it. Signups 2025-05-28 to 2025-10-01. |

Columns: `customer_id`, `signup_date`, `plan`, `acquisition_channel`, `tenure_days`, `monthly_spend`, `support_tickets`, `seats`, `feature_depth`, `churned` (train only), `exit_survey_score`, `days_since_last_login`. The last two are leaky (see the main README).

The files come from a university course exercise (CS 5130). They are included here with the course instructor's permission.
