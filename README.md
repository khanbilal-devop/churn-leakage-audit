# churn-leakage-audit

[![tests](https://github.com/khanbilal-devop/churn-leakage-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/khanbilal-devop/churn-leakage-audit/actions/workflows/tests.yml)

A small case study in **data leakage**. A churn model scores a perfect AUC of 1.0 on a random test split. That is a warning sign, not a success. This project finds why, removes the causes, and reports what an honest model achieves: logistic regression, mean AUC **0.7626**.

## The problem

**Churn prediction** means predicting which customers will cancel, so a business can contact them before they leave. The training file has 9,996 customer rows with 12 columns, and 21.7% of them churned. Columns: plan (basic / standard / premium), acquisition channel (organic / paid_search / partner / referral), signup date, tenure, monthly spend, support tickets, seats, feature depth, two more columns that turn out to be leaky, and the `churned` label. A second file holds 2,484 customers without labels; the project predicts them.

**Data leakage** means a model is given information it would not have at prediction time, usually because a column is recorded *after* the outcome or because copies of the same record sit on both sides of the train/test split. A leaky model scores very well in testing and fails in real use.

## Results

Each row keeps the fixes from the rows above it (same model and split each time):

| Stage | Test AUC |
|---|---|
| Naive pipeline (all columns, random split) | **1.0000** |
| + drop `exit_survey_score` (filled in only after a customer leaves) | 0.9991 |
| + drop `days_since_last_login` (measured after churn) | 0.7521 |
| + keep one row per `customer_id` (390 repeated ids) | 0.7386 |
| Honest logistic regression, mean of 5 splits | **0.7626 ± 0.0039** |

Four honest models on the same five stratified splits (dots are single splits, bars are means):

![Honest models vs the naive score](reports/model_scores.png)

| Model | Mean AUC | Std |
|---|---|---|
| Logistic regression | 0.7626 | 0.0039 |
| MLP (32 hidden units) | 0.7447 | 0.0081 |
| Hist gradient boosting | 0.7376 | 0.0116 |
| Random forest | 0.7341 | 0.0082 |

Logistic regression has the best AUC on all 5 splits against every other model. Threshold choice, subgroup results and the experiments that did not help are in [reports/findings.md](reports/findings.md).

## The defects found

1. **Target leakage:** `exit_survey_score` is missing for 100% of customers who stayed and 0% of churners. It alone gives AUC 1.0000, and it is the only column the naive model depends on (permutation importance 0.2141, all others 0.0000).
2. **Target leakage:** `days_since_last_login` alone gives AUC 0.9987, and for 139 churners (6.4%) and 0 stayers it is larger than `tenure_days`, which is impossible for a login that happened during the customer's life.
3. **Repeated customers:** 390 `customer_id`s appear twice. The two rows match except in `monthly_spend` (385 pairs) and `feature_depth` (387 pairs). A random split can place one copy in training and one in test. None of these ids occur in the holdout file.

Two suspects were tested and rejected: churn rises from 17.7% to 27.2% over time, but a time-ordered split scores 0.7308 against 0.7376 ± 0.0116 for random splits; and `customer_id` alone has AUC 0.5005 (dropping it changes the model's AUC by +0.0004).

## How the leaks were found

Each check is a function in `src/churn_audit/checks.py` that returns its evidence.

| Check | What it asks | What it showed |
|---|---|---|
| Permutation importance | Which column does the model lose most from when shuffled? | Only `exit_survey_score` (0.2141) |
| Single-feature AUC | How well does each column predict churn on its own? | `exit_survey_score` 1.0000, `days_since_last_login` 0.9987, next best 0.6469 |
| Missingness by label | Does a column's missing pattern match the label? | `exit_survey_score` missing for 100% of stayers, 0% of churners |
| Login vs tenure | Is any value physically impossible? | Last login older than the account for 139 churners, 0 stayers |
| Duplicate ids | Can the same customer be in train and test? | 390 repeated `customer_id`s |
| Temporal split | Does a time-ordered split score lower than a random one? | 0.7308 vs 0.7376 ± 0.0116 (no real gap) |
| Ablation | How much of the score does each fix remove? | 1.0000 → 0.9991 → 0.7521 → 0.7386 |

## What I learned

- **A perfect score is a bug report.** AUC 1.0 on customer behaviour came entirely from one column recorded after the outcome.
- **Removing one leak can hide another.** Dropping `exit_survey_score` only moved AUC from 1.0000 to 0.9991, because `days_since_last_login` leaked almost as much. Checking each column on its own found both.
- **Check rows, not just columns.** The 390 repeated customers were invisible to column checks; they were found by counting ids.
- **Report spread, not one number.** Five splits show logistic regression ahead on every split; a single split could not show that.
- **Pick the threshold from costs, not 0.5.** At 0.5 the model catches 86 of 416 churners (recall 0.207); at the cost-based 0.21 it catches 314 (recall 0.755).

## Measured limits

- **Threshold costs are an input.** The data does not give the cost of a missed churner versus a wasted offer. Cost 1:5 gives threshold 0.21; 1:3 gives 0.24; 1:10 gives 0.08. The predictions use 0.21.
- **Holdout flag rate.** 58.5% of holdout customers are flagged against 42.9% on validation. Holdout signups (2025-05-28 to 2025-10-01) are all later than the last training signup (2025-05-27), and `signup_date` accounts for 0.462 of the 0.476 shift in the model's score.
- **Subgroups differ at one threshold.** At 0.21 recall is 0.891 for the basic plan and 0.240 for premium.
- **Data source.** The CSVs come from a course exercise (CS 5130) and are included with the instructor's permission (see `data/README.md`).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # exact tested versions
pip install -e .                  # makes `churn_audit` importable
python scripts/run_pipeline.py    # prints every result, writes outputs/
pytest                            # unit tests
jupyter notebook notebooks/walkthrough.ipynb
```

`run_pipeline.py` takes about a minute and writes `outputs/predictions.csv` (a 0/1 `churned` flag for every holdout customer) and `outputs/model_scores.png`.

Tested with Python 3.14.3 and the versions in `requirements.txt`. `pyproject.toml` allows older ones (Python 3.10+, pandas 2.1+, scikit-learn 1.4+), but those were not tested. GitHub Actions runs the tests and the pipeline on every push.

## Layout

```
data/                    churn_train.csv, churn_holdout.csv (see data/README.md)
src/churn_audit/
  config.py              paths, seed, constants
  data.py                CSV loading
  naive.py               the "too good" baseline
  checks.py              leakage diagnostics: importance, single-feature AUC,
                         missingness, duplicates, temporal drift, ablation
  cleaning.py            one small fix per defect + clean_churn
  models.py              preprocessing + 4 model families + stratified splits
  evaluate.py            confusion matrix, cost-based threshold, subgroups
  experiments.py         two experiments that did not help
  predict.py             write holdout predictions, explain the score shift
  plots.py               model-score chart
scripts/run_pipeline.py  whole study, start to finish
notebooks/walkthrough.ipynb
reports/                 findings.md, model_scores.png
tests/
pyproject.toml, requirements.txt, LICENSE, .github/workflows/tests.yml
```

## License

MIT, see [LICENSE](LICENSE).
