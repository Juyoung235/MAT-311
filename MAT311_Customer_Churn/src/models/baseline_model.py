import numpy as np
import pandas as pd


class SupportCallsBaseline:
    """Predict the observed churn rate for each support-call group."""

    def __init__(self, call_cutoff=5):
        self.call_cutoff = call_cutoff

    def _groups(self, X):
        calls = pd.to_numeric(X["Support Calls"], errors="coerce")
        return np.where(
            calls.isna(), "missing",
            np.where(calls >= self.call_cutoff, "5_or_more", "under_5"),
        )

    def fit(self, X, y):
        groups = pd.Series(self._groups(X))
        labels = pd.Series(np.asarray(y), dtype=float)
        self.group_rates_ = labels.groupby(groups).mean().to_dict()
        self.overall_rate_ = float(labels.mean())
        return self

    def predict_proba(self, X):
        rates = pd.Series(self._groups(X)).map(self.group_rates_)
        rates = rates.fillna(self.overall_rate_).to_numpy(dtype=float)
        return np.column_stack((1 - rates, rates))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
