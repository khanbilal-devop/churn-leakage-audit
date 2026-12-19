"""Run the whole case study: naive model -> checks -> honest models -> threshold -> predictions.

Usage (after `pip install -e .`):  python scripts/run_pipeline.py
Writes outputs/predictions.csv and outputs/model_scores.png.
"""
import numpy as np
import pandas as pd

from churn_audit.checks import (DEFAULT_FIXES, check_ablation, check_duplicates,
                                check_feature_importance, check_login_vs_tenure,
                                check_missingness, check_single_feature_auc,
                                check_temporal)
from churn_audit.cleaning import clean_churn
from churn_audit.config import HOLDOUT_CSV, LABEL, OUTPUT_DIR, TRAIN_CSV
from churn_audit.data import load_churn
from churn_audit.evaluate import confusion_at, subgroup_table, sweep_thresholds
from churn_audit.experiments import (drop_customer_id_experiment,
                                     mlp_size_experiment)
from churn_audit.models import compare_models, fit_final, make_model, validation_splits
from churn_audit.naive import run_naive
from churn_audit.plots import plot_model_scores
from churn_audit.predict import score_shift_by_feature, write_predictions


def section(title):
    """Print a section header."""
    print(f"\n{'=' * 8} {title} {'=' * 8}")


def main():
    """Run every stage and print the evidence."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    train_raw, holdout_raw = load_churn(TRAIN_CSV), load_churn(HOLDOUT_CSV)

    section("1. Naive pipeline")
    naive = run_naive(train_raw)
    print("Naive test AUC:", round(naive["auc"], 4))

    section("2. Leakage checks")
    print("Permutation importance:\n",
          check_feature_importance(naive["model"], naive["X_test"],
                                   naive["y_test"]).round(4))
    print("\nMissing rate by label:\n", check_missingness(train_raw))
    print("\nSingle-feature AUC:\n", check_single_feature_auc(train_raw).round(4))
    login = check_login_vs_tenure(train_raw)
    print("\nlast login after tenure (impossible):\n", login["violations_by_label"])
    print("\nRepeated customer_ids:")
    dups = check_duplicates(train_raw, holdout_raw)
    for k, v in dups.items():
        if k not in ("pairs_differing_by_column", "examples"):
            print(f"  {k}: {v}")
    print("columns that differ inside a repeated pair:\n",
          dups["pairs_differing_by_column"].to_string())
    tmp = check_temporal(train_raw, holdout_raw)
    print("\nChurn rate by signup quarter:\n", tmp["churn_by_signup_quarter"].T)
    print("random split AUC (mean, std):",
          tuple(round(v, 4) for v in tmp["random_split_auc"]))
    print("time-ordered split AUC (mean, std):",
          tuple(round(v, 4) for v in tmp["time_split_auc"]))
    print("\nAblation:\n", check_ablation(train_raw, DEFAULT_FIXES).to_string(index=False))

    section("3. Honest models (5 stratified random splits)")
    train = clean_churn(train_raw, drop_repeated_customers=True)
    scores, summary, mlp_rounds = compare_models(train)
    print(summary.round(4))
    print("MLP rounds per split (limit 500):", mlp_rounds)
    chosen = summary.index[0]
    print(f"Chosen model: {chosen}")
    plot_model_scores(scores, summary, OUTPUT_DIR / "model_scores.png")

    section("4. Confusion matrix, cost-based threshold, subgroups")
    X, y = train.drop(columns=[LABEL]), train[LABEL]
    tr, te = next(validation_splits(train))
    model = make_model(chosen)
    model.fit(X.iloc[tr], y.iloc[tr])
    y_score = model.predict_proba(X.iloc[te])[:, 1]
    c = confusion_at(y.iloc[te], y_score, 0.5)
    print("At 0.5:", c["matrix"].tolist(), f"precision {c['precision']:.3f}",
          f"recall {c['recall']:.3f}")
    sweep = sweep_thresholds(y.iloc[te], y_score, cost_fp=1, cost_fn=5)
    threshold = float(sweep.loc[sweep["cost"].idxmin(), "threshold"])
    print("Cost-minimising threshold (a missed churner costs 5x a wasted offer):", threshold)
    print("F1-best threshold (for comparison):", sweep.loc[sweep["f1"].idxmax(), "threshold"])
    for ratio in (3, 5, 10):
        s = sweep_thresholds(y.iloc[te], y_score, cost_fp=1, cost_fn=ratio)
        print(f"  cost 1:{ratio} -> threshold {s.loc[s['cost'].idxmin(), 'threshold']}")
    c = confusion_at(y.iloc[te], y_score, threshold)
    print(f"At {threshold}:", c["matrix"].tolist(), f"precision {c['precision']:.3f}",
          f"recall {c['recall']:.3f}")
    for col in ["plan", "acquisition_channel"]:
        print(f"\nBy {col}\n",
              subgroup_table(y.iloc[te], y_score, X.iloc[te][col], threshold).round(3))

    section("5. Experiments that did not help")
    table, diff = drop_customer_id_experiment(train)
    print("Drop customer_id, average AUC change:", f"{diff.mean():+.4f}")
    print("MLP hidden-layer sizes:\n", mlp_size_experiment(train).round(4))

    section("6. Predictions for the holdout file")
    final = fit_final(train, chosen)
    preds = write_predictions(final, HOLDOUT_CSV, OUTPUT_DIR / "predictions.csv",
                              threshold)
    flagged = preds[LABEL].mean()
    print(f"Wrote {OUTPUT_DIR / 'predictions.csv'}: {len(preds)} rows, "
          f"{flagged:.1%} flagged (validation: {np.mean(y_score >= threshold):.1%})")
    if chosen == "logistic_regression":
        shift = score_shift_by_feature(final, train.drop(columns=[LABEL]),
                                       clean_churn(holdout_raw))
        print("Biggest contributors to the holdout score shift:\n",
              shift.sort_values(key=abs, ascending=False).head(3).round(3))
        print("total shift:", round(shift.sum(), 3))


if __name__ == "__main__":
    main()
