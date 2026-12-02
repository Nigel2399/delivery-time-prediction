"""Does cleaning fix exactly what it should - and nothing else?"""
import numpy as np
import pandas as pd

from delivery_time.clean import clean


def test_removes_duplicates(sample_orders):
    df = pd.concat([sample_orders, sample_orders.iloc[[0]]])
    out = clean(df)
    assert len(out) == 4
    assert out["order_id"].is_unique


def test_impossible_age_becomes_missing(sample_orders):
    df = sample_orders.copy()
    df.loc[0, "rider_age"] = 99
    out = clean(df)
    assert np.isnan(out.loc[0, "rider_age"])
    assert out.loc[1, "rider_age"] == 32.0      # good values untouched


def test_rows_without_target_are_dropped(sample_orders):
    df = sample_orders.copy()
    df.loc[1, "delivery_minutes"] = np.nan
    out = clean(df)
    assert len(out) == 3
    assert "ORD2" not in out["order_id"].values


def test_does_not_modify_the_input(sample_orders):
    df = sample_orders.copy()
    df.loc[0, "rider_age"] = 99
    clean(df)
    assert df.loc[0, "rider_age"] == 99         # original data must stay unchanged