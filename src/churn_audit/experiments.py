"""Two small experiments that did NOT help (kept as negative results)."""
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from .config import LABEL, SEED
from .models import make_model, scaled_preprocessor, validation_splits


def drop_customer_id_experiment(train, model_name="logistic_regression"):
    """Does removing customer_id (an ID number, not a feature) change AUC?

    Returns (table of AUC per split and version, per-split change).
    """
    y, X = train[LABEL], train.drop(columns=[LABEL])
    versions = {"baseline": list(X.columns),
                "without_customer_id": [c for c in X.columns if c != "customer_id"]}
    rows = []
    for run, (tr, te) in enumerate(validation_splits(train)):
        for version, cols in versions.items():
            model = make_model(model_name, seed=SEED)
            model.fit(X.iloc[tr][cols], y.iloc[tr])
            auc = roc_auc_score(y.iloc[te], model.predict_proba(X.iloc[te][cols])[:, 1])
            rows.append({"run": run, "version": version, "auc": auc})
    table = pd.DataFrame(rows).pivot(index="run", columns="version", values="auc")
    return table, table["without_customer_id"] - table["baseline"]


def mlp_size_experiment(train):
    """Does a bigger neural network help? Same data, same five splits.

    Returns a summary with mean/std AUC and whether training settled in every split.
    """
    y, X = train[LABEL], train.drop(columns=[LABEL])
    sizes = {"small (8)": (8,), "baseline (32)": (32,), "large (128, 64)": (128, 64)}
    rows = []
    for run, (tr, te) in enumerate(validation_splits(train)):
        for label, size in sizes.items():
            net = Pipeline([("prep", scaled_preprocessor()),
                            ("model", MLPClassifier(hidden_layer_sizes=size,
                                                    max_iter=500, random_state=SEED))])
            net.fit(X.iloc[tr], y.iloc[tr])
            rows.append({"run": run, "size": label,
                         "auc": roc_auc_score(y.iloc[te],
                                              net.predict_proba(X.iloc[te])[:, 1]),
                         "settled": net.named_steps["model"].n_iter_ < 500})
    scores = pd.DataFrame(rows)
    return (scores.groupby("size", sort=False)
            .agg(mean_auc=("auc", "mean"), std_auc=("auc", "std"),
                 all_settled=("settled", "all")))
