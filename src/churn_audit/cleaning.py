"""One small function per defect fix, plus the combined clean_churn."""
from .config import LEAKY_COLUMNS


def drop_exit_survey(df):
    """Defect 1: exit_survey_score is filled in after the customer leaves."""
    return df.drop(columns=["exit_survey_score"])


def drop_days_since_last_login(df):
    """Defect 2: days_since_last_login is measured after churn."""
    return df.drop(columns=["days_since_last_login"])


def drop_duplicate_customers(df):
    """Defect 3: keep the first row of each repeated customer_id."""
    return df.drop_duplicates(subset="customer_id", keep="first")


def clean_churn(df, drop_repeated_customers=False):
    """Apply the fixes to a raw churn table.

    The leaky columns are dropped from any table. Repeated customers are
    dropped only when asked (train only): every holdout customer needs a
    prediction, so holdout rows are never dropped.
    """
    df = drop_days_since_last_login(drop_exit_survey(df))
    if drop_repeated_customers:
        df = drop_duplicate_customers(df)
    return df
