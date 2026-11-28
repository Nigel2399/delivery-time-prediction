"""
Feature pipeline: raw order columns -> numbers the model can learn from.
The SAME pipeline is used for training and for live predictions in the API.
Run (to inspect): python -m delivery_time.features
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "delivery_minutes"

NUMERIC_FEATURES = [
    "distance_km", "rider_age", "rider_rating", "items_count",
    "order_hour", "day_of_week", "is_weekend", "is_peak",
]
CATEGORICAL_FEATURES = ["city", "weather", "traffic", "vehicle_type", "festival"]

PEAK_HOURS = [12, 13, 19, 20, 21]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Creates new business features from raw order columns."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["distance_km"] = haversine_km(
            X["restaurant_lat"], X["restaurant_lon"], X["customer_lat"], X["customer_lon"]
        )
        t = pd.to_datetime(X["order_time"])
        X["order_hour"] = t.dt.hour
        X["day_of_week"] = t.dt.dayofweek          # 0 = Monday
        X["is_weekend"] = (X["day_of_week"] >= 5).astype(int)
        X["is_peak"] = X["order_hour"].isin(PEAK_HOURS).astype(int)
        return X


def build_feature_pipeline() -> Pipeline:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),        # fill missing numbers
        ("scale", StandardScaler()),                         # put numbers on same scale
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),  # fill missing text
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),  # text -> 0/1 columns
    ])
    preprocess = ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("engineer", FeatureEngineer()),
        ("preprocess", preprocess),
    ])


def main():
    df = pd.read_csv("data/processed/orders_clean.csv")
    X = df.drop(columns=[TARGET])

    print("New features created (first 5 orders):")
    print(FeatureEngineer().transform(X.head())[["distance_km", "order_hour", "day_of_week", "is_peak"]].round(2))

    pipe = build_feature_pipeline()
    X_ready = pipe.fit_transform(X)
    names = pipe.named_steps["preprocess"].get_feature_names_out()

    print(f"\nRaw input shape:   {X.shape}")
    print(f"Model-ready shape: {X_ready.shape}")
    print(f"Missing values left: {int(np.isnan(X_ready).sum())}")
    print("\nFinal feature columns:")
    for n in names:
        print("  ", n)


if __name__ == "__main__":
    main()