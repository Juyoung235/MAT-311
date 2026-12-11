import pandas as pd


def preprocessor(df):
    """Convert support calls and calculate the gap between the two dates."""
    df = df.copy()
    df["Support Calls"] = pd.to_numeric(
        df["Support Calls"].replace("none", "0"), errors="coerce"
    )

    # Both files contain month-day strings. Use the same reference year for subtraction.
    due = pd.to_datetime("2026-" + df["Last Due Date"].astype(str), format="%Y-%m-%d")
    paid = pd.to_datetime("2026-" + df["Last Payment Date"].astype(str), format="%Y-%m-%d")
    df["Days After Due"] = (paid - due).dt.days
    if df["Days After Due"].isna().any():
        raise ValueError("The payment gap contains missing values.")
    return df
