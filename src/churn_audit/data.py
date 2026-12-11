"""Loading the churn CSVs."""
from pathlib import Path

import pandas as pd


def load_churn(path):
    """Load one churn CSV with signup_date parsed as a datetime.

    Raises FileNotFoundError if the file is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")
    df = pd.read_csv(path)
    # fails loudly if any date is unparseable
    df["signup_date"] = pd.to_datetime(df["signup_date"], format="%Y-%m-%d")
    return df
