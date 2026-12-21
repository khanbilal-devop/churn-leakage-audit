# Findings

All numbers come from `python scripts/run_pipeline.py` (seed 0, scikit-learn defaults unless stated).

## 1. The score that was too good

A gradient-boosted model on every column, with a stratified random 80/20 split, reaches test AUC **1.0000**. Permutation importance (AUC drop when a column is shuffled) is 0.2141 for `exit_survey_score` and 0.0000 for every other column, including `days_since_last_login`: the naive model relies on the survey score alone. Used by itself, `days_since_last_login` still reaches single-feature AUC 0.9987 (`exit_survey_score`: 1.0000), so it is leaky too even though this model did not need it.

## 2. Defects and evidence

| Defect | Evidence |
|---|---|
| `exit_survey_score` leaks the label | Missing for 100% of customers who stayed, 0% of churners; single-feature AUC 1.0000 |
| `days_since_last_login` leaks the label | Single-feature AUC 0.9987; larger than `tenure_days` for 139 churners (6.4%) and 0 stayers |
| Repeated customers | 390 repeated `customer_id`s, no exact duplicates; the pairs differ only in `monthly_spend` (385) and `feature_depth` (387); none shared with the holdout |

Ablation, same model and split each time:

| Pipeline state | Test AUC |
|---|---|
| Naive | 1.0000 |
| + drop `exit_survey_score` | 0.9991 |
| + drop `days_since_last_login` | 0.7521 |
| + one row per customer | 0.7386 |

Rejected suspects:

- **Temporal drift.** Churn rises from 17.7% (2024 Q1) to 27.2% (2025 Q2). A time-ordered split (train on the earliest 80% of signups, test on the latest 20%) scores 0.7308, against 0.7376 ± 0.0116 over five random splits. The difference, 0.0068, is smaller than the random-split std, so the drift does not change the score measurably.
- **`customer_id` as a proxy.** Alone it has AUC 0.5005, and dropping it changes the model's AUC by +0.0004.

## 3. Honest model comparison

Five stratified random splits, same splits for every model.

| Model | Mean AUC | Std |
|---|---|---|
| Logistic regression | 0.7626 | 0.0039 |
| MLP (32) | 0.7447 | 0.0081 |
| Hist gradient boosting | 0.7376 | 0.0116 |
| Random forest | 0.7341 | 0.0082 |

Logistic regression has the best AUC on all 5 splits against every other model, and the smallest std. Its mean gap is 0.0179 to the MLP, 0.0250 to hist gradient boosting and 0.0285 to random forest. Among the other three there is no clear order: the MLP beats hist gradient boosting on 4 of 5 splits, but their means differ by 0.0071 against stds of 0.0081 and 0.0116.

## 4. Choosing a threshold

In the cleaned training data 21.6% of customers churn, so predicting "nobody churns" is already 78.4% accurate; accuracy is not used. At the default threshold 0.5 (first validation split) the model catches 86 of 416 churners (recall 0.207, precision 0.566).

The costs are an input, not something the data gives: the cost-minimising threshold depends on the ratio of a missed churner to a wasted offer. Results for three ratios: 1:3 gives threshold 0.24, **1:5 gives 0.21** (used for the predictions; F1-best is 0.28), 1:10 gives 0.08. At 0.21: 314 of 416 churners caught (recall 0.755), 510 false alarms (precision 0.381).

Subgroups at 0.21 show uneven behaviour: recall is 0.891 for the basic plan but 0.240 for premium (base rates 30.1% vs 8.0%).

## 5. Experiments that did not help

- Dropping `customer_id`: AUC +0.0004 on average, i.e. nothing.
- MLP size: (8) 0.7571, (32) 0.7447, (128, 64) 0.6579; the (128, 64) network stopped before the 500-round limit on only 1 of 5 splits. The other two sizes did so on all 5 (the (32) network used 233 to 349 rounds).

## 6. Holdout predictions

58.5% of holdout customers are flagged, against 42.9% on validation. Splitting the shift in the logistic model's score by feature: 0.462 of the 0.476 total comes from `signup_date`. Training signups run 2024-01-01 to 2025-05-27; holdout signups run 2025-05-28 to 2025-10-01, so 100% of holdout customers signed up after the last training customer and the `signup_date` value is outside the range the model was fitted on. In the training data the churn rate rises with signup date (see section 2), and the model's `signup_date` term is what pushes holdout scores up.
