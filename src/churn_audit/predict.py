"""Score the holdout file and explain why so many customers get flagged."""
import pandas as pd

from .cleaning import clean_churn
from .config import LABEL
from .data import load_churn


def write_predictions(model, holdout_path, out_path, threshold=0.5):
    """Predict every holdout customer and write the original columns + 0/1 churned."""
    holdout = load_churn(holdout_path)
    holdout_clean = clean_churn(holdout)          # never drops rows
    proba = model.predict_proba(holdout_clean)[:, 1]
    predictions = holdout.copy()
    predictions[LABEL] = (proba >= threshold).astype(int)
    predictions.to_csv(out_path, index=False)
    return predictions


def score_shift_by_feature(model, train_clean, holdout_clean):
    """Split the holdout-vs-train shift in a logistic model's score by feature.

    Needs a pipeline whose last step is LogisticRegression (uses coef_).
    Positive = pushes holdout customers towards 'churn'.
    """
    prep = model.named_steps["prep"]
    lr = model.named_steps["model"]
    names = [n.split("__")[-1]
             for n in prep.named_steps["base"].get_feature_names_out()]
    diff = (prep.transform(holdout_clean).mean(axis=0)
            - prep.transform(train_clean).mean(axis=0))
    return pd.Series(diff * lr.coef_[0], index=names)
