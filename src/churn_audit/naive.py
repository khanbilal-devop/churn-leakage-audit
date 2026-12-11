"""The 'obvious' pipeline: every column in, one random split, one model.

It scores a perfect AUC, which is the symptom the rest of the project explains.
"""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from .config import LABEL, SEED


def naive_features(df):
    """Numeric feature matrix: label dropped, categoricals one-hot, date as days."""
    X = df.drop(columns=[LABEL])
    cat_cols = ["plan", "acquisition_channel"]
    enc = OneHotEncoder(sparse_output=False, dtype=int)
    encoded = pd.DataFrame(enc.fit_transform(X[cat_cols]),
                           columns=enc.get_feature_names_out(cat_cols),
                           index=X.index)
    X = pd.concat([X.drop(columns=cat_cols), encoded], axis=1)
    X["signup_date"] = (X["signup_date"] - X["signup_date"].min()).dt.days
    return X


def split_data(X, y, test_size=0.2, seed=SEED):
    """Random, seeded split, stratified on y."""
    return train_test_split(X, y, test_size=test_size,
                            random_state=seed, stratify=y)


def fit_and_score(X_train, y_train, X_test, y_test, seed=SEED):
    """Fit a gradient-boosted model; return (model, test AUC)."""
    model = HistGradientBoostingClassifier(random_state=seed)
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return model, auc


def run_naive(train):
    """Run the naive pipeline end to end and return model, split and AUC."""
    y = train[LABEL]
    X = naive_features(train)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model, auc = fit_and_score(X_train, y_train, X_test, y_test)
    return {"auc": auc, "model": model, "X_train": X_train, "X_test": X_test,
            "y_train": y_train, "y_test": y_test}
