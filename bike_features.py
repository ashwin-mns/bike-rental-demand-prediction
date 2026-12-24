"""Reusable, pickle-compatible feature engineering for hourly bike demand."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "dteday", "hr", "season", "holiday", "workingday", "weathersit",
    "temp", "atemp", "hum", "windspeed"
]
WEATHER_NUM = ["temp", "atemp", "hum", "windspeed"]
CALENDAR_NUM = ["year_index", "hour_sin", "hour_cos", "month_sin", "month_cos",
                "weekday_sin", "weekday_cos", "is_weekend"]
CATEGORICAL = ["season", "holiday", "workingday", "weathersit", "time_of_day", "hr"]

class BikeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive only features available before the rental hour."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        x = X.loc[:, RAW_FEATURES].copy()
        date = pd.to_datetime(x["dteday"], format="%d-%m-%Y", errors="coerce")
        hour = pd.to_numeric(x["hr"], errors="coerce")
        month = date.dt.month
        # Sunday=0, consistent with the supplied dataset's weekday numbering.
        weekday = (date.dt.dayofweek + 1) % 7
        x["year_index"] = date.dt.year - 2011
        for name, vals, period in [("hour", hour, 24), ("month", month - 1, 12),
                                   ("weekday", weekday, 7)]:
            x[f"{name}_sin"] = np.sin(2 * np.pi * vals / period)
            x[f"{name}_cos"] = np.cos(2 * np.pi * vals / period)
        x["is_weekend"] = np.where(weekday.isna(), np.nan,
                                    weekday.isin([0, 6]).astype(float))
        x["time_of_day"] = pd.cut(hour, [-1, 5, 11, 16, 23],
                                  labels=["Night", "Morning", "Afternoon", "Evening"]).astype(object)
        # Standardize the source's unusual spring spelling.
        x["season"] = x["season"].replace({"springer": "spring"})
        x["hr"] = hour
        for col in WEATHER_NUM:
            x[col] = pd.to_numeric(x[col], errors="coerce")
        return x[WEATHER_NUM + CALENDAR_NUM + CATEGORICAL]

class IQRCapper(BaseEstimator, TransformerMixin):
    """Learn 1.5×IQR bounds on training features; retain observations."""
    def __init__(self, factor=1.5):
        self.factor = factor

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1, q3 = np.percentile(arr, [25, 75], axis=0)
        iqr = q3 - q1
        self.lower_ = np.maximum(0, q1 - self.factor * iqr)
        self.upper_ = np.minimum(1, q3 + self.factor * iqr)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)
