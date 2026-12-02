"""Are features computed correctly?"""
import numpy as np
import pytest

from delivery_time.features import TARGET, FeatureEngineer, build_feature_pipeline, haversine_km


def test_distance_same_point_is_zero():
    assert haversine_km(12.97, 77.59, 12.97, 77.59) == pytest.approx(0)


def test_distance_one_degree_latitude_is_about_111_km():
    # A known geography fact: 1 degree of latitude ≈ 111.19 km
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.1)


def test_time_features(sample_orders):
    out = FeatureEngineer().transform(sample_orders)
    assert out["order_hour"].tolist() == [12, 20, 9, 19]
    assert out["day_of_week"].tolist() == [0, 5, 1, 6]     # Mon, Sat, Tue, Sun
    assert out["is_weekend"].tolist() == [0, 1, 0, 1]
    assert out["is_peak"].tolist() == [1, 1, 0, 1]         # 12, 20, 19 are peak; 9 is not


def test_pipeline_fills_all_missing_values(sample_orders):
    df = sample_orders.copy()
    df.loc[0, "rider_rating"] = np.nan
    df.loc[1, "weather"] = np.nan
    X = df.drop(columns=[TARGET])
    out = build_feature_pipeline().fit_transform(X)
    assert out.shape[0] == 4
    assert not np.isnan(out).any()