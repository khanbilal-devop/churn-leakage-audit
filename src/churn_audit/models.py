"""Honest models: preprocessing fitted on train only, four model families."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .cleaning import clean_churn
from .config import LABEL, MODEL_NAMES, N_RUNS, SEED


class SignupDays(BaseEstimator, TransformerMixin):
    """signup_date -> days since the earliest date seen in fit()."""

    def fit(self, X, y=None):
        """Remember the earliest signup date in the training data."""
        self.start_ = X["signup_date"].min()
        return self

    def transform(self, X):
        """Return signup_date as days since that earliest date."""
        return (X[["signup_date"]] - self.start_).apply(lambda s: s.dt.days)

    def get_feature_names_out(self, input_features=None):
        """Name of the single output column."""
        return np.array(["signup_date"])


def tree_preprocessor():
    """Date -> days, categoricals -> one-hot, the rest passes through."""
    return ColumnTransformer(
        [("signup", SignupDays(), ["signup_date"]),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
          ["plan", "acquisition_channel"])],
        remainder="passthrough")


def scaled_preprocessor():
    """tree_preprocessor followed by StandardScaler (for logistic / MLP)."""
    return Pipeline([("base", tree_preprocessor()), ("scale", StandardScaler())])


def make_model(name, seed=SEED, hidden_layer_sizes=(32,)):
    """Return an unfitted pipeline (preprocessing + estimator) by name."""
    if name == "logistic_regression":
        return Pipeline([("prep", scaled_preprocessor()),
                         ("model", LogisticRegression(random_state=seed))])
    if name == "mlp":
        return Pipeline([("prep", scaled_preprocessor()),
                         ("model", MLPClassifier(hidden_layer_sizes=hidden_layer_sizes,
                                                 max_iter=500, random_state=seed))])
    if name == "random_forest":
        return Pipeline([("prep", tree_preprocessor()),
                         ("model", RandomForestClassifier(random_state=seed))])
    if name == "hist_gradient_boosting":
        return Pipeline([("prep", tree_preprocessor()),
                         ("model", HistGradientBoostingClassifier(random_state=seed))])
    raise ValueError(f"Unknown model name: {name}")


def validation_splits(df, n_splits=N_RUNS):
    """Yield (train_idx, test_idx): stratified random 80/20, seeds 0..n-1."""
    positions = np.arange(len(df))
    for seed in range(n_splits):
        yield train_test_split(positions, test_size=0.2, random_state=seed,
                               stratify=df[LABEL])


def compare_models(train, names=MODEL_NAMES, seed=SEED):
    """Cross-validate each model on the same splits.

    Returns (scores, summary, mlp_rounds): per-split AUCs, mean/std per model
    (sorted best first), and how many rounds the MLP trained on each split.
    """
    y = train[LABEL]
    X = train.drop(columns=[LABEL])
    rows, mlp_rounds = [], []
    for run, (tr, te) in enumerate(validation_splits(train)):
        for name in names:
            model = make_model(name, seed=seed)
            model.fit(X.iloc[tr], y.iloc[tr])
            if name == "mlp":
                mlp_rounds.append(model.named_steps["model"].n_iter_)
            auc = roc_auc_score(y.iloc[te], model.predict_proba(X.iloc[te])[:, 1])
            rows.append({"run": run, "model": name, "auc": auc})
    scores = pd.DataFrame(rows)
    summary = (scores.groupby("model")["auc"]
               .agg(mean_auc="mean", std_auc="std")
               .sort_values("mean_auc", ascending=False))
    return scores, summary, mlp_rounds


def fit_final(train, name):
    """Refit the chosen model on all of the cleaned training data."""
    model = make_model(name)
    model.fit(train.drop(columns=[LABEL]), train[LABEL])
    return model
