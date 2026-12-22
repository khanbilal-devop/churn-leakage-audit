# churn-leakage-audit

A small case study in **data leakage**. A churn model scores a perfect AUC of 1.0 on a random test split. That is a warning sign, not a success. This project finds why, removes the causes, and reports what an honest model actually achieves (logistic regression, mean AUC 0.7626).

## What you will see

| Stage | Result |
|---|---|
| Naive pipeline (all columns, random split) | AUC **1.0000** |
| Drop `exit_survey_score` (only filled in after a customer leaves) | 0.9991 |
| Drop `days_since_last_login` (measured after churn) | 0.7521 |
| Keep one row per `customer_id` (390 repeated ids) | 0.7386 |
| Honest logistic regression, 5 splits | **0.7626 ± 0.0039** |

More detail, including the threshold choice, subgroup results and the experiments that did not help, is in [reports/findings.md](reports/findings.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # exact tested versions
pip install -e .                  # makes `churn_audit` importable
python scripts/run_pipeline.py     # prints every result, writes outputs/
pytest                             # unit tests (a few seconds)
jupyter notebook notebooks/walkthrough.ipynb
```

Tested with Python 3.14.3 and the versions in `requirements.txt`. `pyproject.toml` allows older ones (Python 3.10+, pandas 2.1+, scikit-learn 1.4+), but those were not tested. The GitHub Actions workflow in `.github/workflows/tests.yml` runs the tests and the pipeline on every push; it has not run yet because the repository is not on GitHub.

`run_pipeline.py` takes about a minute and writes `outputs/predictions.csv` (a 0/1 `churned` flag for every holdout customer) and `outputs/model_scores.png`.

## License

MIT, see `LICENSE`. The copyright line is a generic placeholder ("churn-leakage-audit contributors"); put your name there.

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
  plots.py
scripts/run_pipeline.py  whole study, start to finish
notebooks/walkthrough.ipynb
reports/findings.md
tests/
pyproject.toml, requirements.txt, LICENSE, .github/workflows/tests.yml
```

## The defects found

1. **Target leakage:** `exit_survey_score` is missing for 100% of customers who stayed and 0% of churners. It alone gives AUC 1.0000, and it is the only column the naive model depends on (permutation importance 0.2141, all others 0.0000).
2. **Target leakage:** `days_since_last_login` alone gives AUC 0.9987, and for 139 churners (6.4%) and 0 stayers it is larger than `tenure_days`, which is impossible for a login that happened during the customer's life.
3. **Repeated customers:** 390 `customer_id`s appear twice. The two rows match except in `monthly_spend` (385 pairs) and `feature_depth` (387 pairs). A random split can place one copy in training and one in test. None of these ids occur in the holdout file.

Two suspects were tested and rejected: churn rises from 17.7% to 27.2% over time, but a time-ordered split scores 0.7308 against 0.7376 ± 0.0116 for random splits; and `customer_id` alone has AUC 0.5005 (dropping it changes the model's AUC by +0.0004).

## Measured limits

- **Threshold costs are an input.** The data does not give the cost of a missed churner versus a wasted offer. Cost 1:5 gives threshold 0.21; 1:3 gives 0.24; 1:10 gives 0.08. The predictions use 0.21.
- **Holdout flag rate.** 58.5% of holdout customers are flagged against 42.9% on validation. Holdout signups (2025-05-28 to 2025-10-01) are all later than the last training signup (2025-05-27), and `signup_date` accounts for 0.462 of the 0.476 shift in the model's score.
- **Subgroups differ at one threshold.** At 0.21 recall is 0.891 for the basic plan and 0.240 for premium.
- **Data source.** The CSVs come from a course exercise (CS 5130) and are included with the instructor's permission (see `data/README.md`).
