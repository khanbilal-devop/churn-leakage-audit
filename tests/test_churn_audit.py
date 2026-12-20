"""Fast unit tests on small synthetic tables (no CSV needed)."""
import numpy as np
import pandas as pd
import pytest

from churn_audit.cleaning import clean_churn
from churn_audit.config import LABEL
from churn_audit.evaluate import confusion_at, sweep_thresholds
from churn_audit.models import make_model, validation_splits


def toy(n=200, repeat_first=3):
    """Small table shaped like the churn data, with repeated ids at the top."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "customer_id": np.arange(n),
        "signup_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 400, n), "D"),
        "plan": rng.choice(["basic", "pro"], n),
        "acquisition_channel": rng.choice(["ads", "referral", "organic"], n),
        "tenure_days": rng.integers(1, 400, n),
        "exit_survey_score": rng.normal(size=n),
        "days_since_last_login": rng.integers(0, 90, n),
        LABEL: rng.integers(0, 2, n),
    })
    return pd.concat([df, df.head(repeat_first)], ignore_index=True)


def test_clean_drops_leaky_columns_from_any_table():
    out = clean_churn(toy())
    assert "exit_survey_score" not in out and "days_since_last_login" not in out


def test_clean_keeps_all_rows_unless_asked():
    df = toy()
    assert len(clean_churn(df)) == len(df)
    assert clean_churn(df, drop_repeated_customers=True)["customer_id"].is_unique


def test_splits_are_reproducible_and_stratified():
    df = clean_churn(toy(), drop_repeated_customers=True)
    a, b = list(validation_splits(df)), list(validation_splits(df))
    assert len(a) == 5
    for (tr1, te1), (tr2, te2) in zip(a, b):
        assert (tr1 == tr2).all() and (te1 == te2).all()
        assert set(tr1).isdisjoint(te1)
        assert abs(df[LABEL].iloc[te1].mean() - df[LABEL].mean()) < 0.03


def test_confusion_counts():
    c = confusion_at([1, 1, 0, 0], [0.9, 0.2, 0.8, 0.1], 0.5)
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (1, 1, 1, 1)
    assert c["matrix"].tolist() == [[1, 1], [1, 1]]


def test_cost_sweep_prefers_low_threshold_when_misses_are_expensive():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    s = np.array([0.3, 0.4, 0.9, 0.2, 0.1, 0.35, 0.05, 0.15])
    cheap = sweep_thresholds(y, s, 1, 1)
    dear = sweep_thresholds(y, s, 1, 10)
    assert (dear.loc[dear["cost"].idxmin(), "threshold"]
            <= cheap.loc[cheap["cost"].idxmin(), "threshold"])


@pytest.mark.parametrize("name", ["logistic_regression", "random_forest",
                                  "hist_gradient_boosting", "mlp"])
def test_models_fit_and_predict_on_cleaned_table(name):
    df = clean_churn(toy(), drop_repeated_customers=True)
    X, y = df.drop(columns=[LABEL]), df[LABEL]
    m = make_model(name, seed=0).fit(X, y)
    p = m.predict_proba(X)[:, 1]
    assert p.shape == (len(df),) and ((p >= 0) & (p <= 1)).all()


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        make_model("nope", seed=0)
