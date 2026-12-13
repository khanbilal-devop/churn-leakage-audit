"""Diagnostic checks. Each returns its evidence instead of printing it."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from .cleaning import (drop_days_since_last_login, drop_duplicate_customers,
                       drop_exit_survey)
from .config import LABEL, SEED
from .naive import fit_and_score, naive_features, split_data


def check_feature_importance(model, X_test, y_test):
    """Mean AUC drop when each column is shuffled (5 repeats), descending."""
    result = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                    n_repeats=5, random_state=SEED)
    return pd.Series(result.importances_mean,
                     index=X_test.columns).sort_values(ascending=False)


def check_single_feature_auc(df):
    """AUC of each column alone (0.5 = no signal, 1.0 = perfect), descending."""
    y = df[LABEL]
    scores = {}
    for col in df.columns.drop(LABEL):
        x = df[col]
        if pd.api.types.is_datetime64_any_dtype(x):
            x = (x - x.min()).dt.days
        elif not pd.api.types.is_numeric_dtype(x):
            x = x.map(y.groupby(x).mean())     # category -> its churn rate
        x = x.fillna(x.min() - 1)              # missing gets its own value
        auc = roc_auc_score(y, x)
        scores[col] = max(auc, 1 - auc)        # an inverted signal counts too
    return pd.Series(scores).sort_values(ascending=False)


def check_missingness(df):
    """Missing rate per column, split by label, for columns with any missing."""
    missing = df.drop(columns=[LABEL]).isna().groupby(df[LABEL]).mean()
    table = missing.T.rename(columns={0: "missing_rate_stayed",
                                      1: "missing_rate_churned"})
    return table[(table > 0).any(axis=1)]


def check_duplicates(train, holdout):
    """Counts of repeated customer_ids and how the repeated rows differ."""
    repeated = train[train["customer_id"].duplicated(keep=False)]
    cols = [c for c in train.columns if c != "customer_id"]
    differing = (repeated.groupby("customer_id")[cols]
                 .nunique(dropna=False) > 1).sum()
    return {
        "repeated_ids": int(train["customer_id"].duplicated().sum()),
        "rows_in_repeated_ids": len(repeated),
        "exact_duplicate_rows": int(train.duplicated().sum()),
        "pairs_differing_by_column": differing[differing > 0],
        "ids_shared_with_holdout": len(set(train["customer_id"])
                                       & set(holdout["customer_id"])),
        "examples": repeated.sort_values("customer_id").head(4),
    }


def check_temporal(train, holdout):
    """Date ranges, churn drift by signup quarter, random vs time-ordered split."""
    clean = drop_duplicate_customers(
        drop_days_since_last_login(drop_exit_survey(train)))
    by_quarter = (clean.groupby(clean["signup_date"].dt.to_period("Q"))[LABEL]
                  .agg(["mean", "size"]).round(3))

    def score(tr, te, seed):
        X = naive_features(pd.concat([tr, te]))
        _, auc = fit_and_score(X.iloc[:len(tr)], tr[LABEL],
                               X.iloc[len(tr):], te[LABEL], seed=seed)
        return auc

    random_aucs = []
    for seed in range(5):
        X, y = clean.drop(columns=[LABEL]), clean[LABEL]
        X_tr, X_te, _, _ = split_data(X, y, seed=seed)
        random_aucs.append(score(clean.loc[X_tr.index], clean.loc[X_te.index], seed))

    ordered = clean.sort_values("signup_date")
    k = int(len(ordered) * 0.8)
    time_aucs = [score(ordered.iloc[:k], ordered.iloc[k:], seed)
                 for seed in range(5)]
    return {
        "train_signup_range": (train["signup_date"].min(), train["signup_date"].max()),
        "holdout_signup_range": (holdout["signup_date"].min(),
                                 holdout["signup_date"].max()),
        "churn_by_signup_quarter": by_quarter,
        "random_split_auc": (float(np.mean(random_aucs)), float(np.std(random_aucs, ddof=1))),
        "time_split_auc": (float(np.mean(time_aucs)), float(np.std(time_aucs, ddof=1))),
    }


def check_login_vs_tenure(df):
    """Rows where days_since_last_login exceeds tenure_days (impossible)."""
    impossible = df["days_since_last_login"] > df["tenure_days"]
    by_label = (impossible.groupby(df[LABEL]).agg(["sum", "mean"])
                .rename(columns={"sum": "n_impossible", "mean": "share"}))
    cols = ["customer_id", "signup_date", "tenure_days",
            "days_since_last_login", LABEL]
    return {"violations_by_label": by_label,
            "examples": df.loc[impossible, cols].head(5)}


def check_ablation(train, fixes, seed=SEED):
    """Naive-model AUC as each (name, fix) is applied cumulatively."""
    rows, df = [], train
    for name, fix in [("naive (no fixes)", None)] + list(fixes):
        if fix is not None:
            df = fix(df)
        X, y = naive_features(df), df[LABEL]
        X_tr, X_te, y_tr, y_te = split_data(X, y, seed=seed)
        _, auc = fit_and_score(X_tr, y_tr, X_te, y_te, seed=seed)
        rows.append({"pipeline_state": name, "test_auc": round(auc, 4)})
    return pd.DataFrame(rows)


DEFAULT_FIXES = [("drop exit_survey_score", drop_exit_survey),
                 ("drop days_since_last_login", drop_days_since_last_login),
                 ("keep one row per customer_id", drop_duplicate_customers)]
