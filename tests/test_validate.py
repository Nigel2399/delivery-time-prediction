"""Does validation catch bad data - and stay quiet on good data?"""
import numpy as np
import pandas as pd

from delivery_time.validate import validate


def test_valid_data_has_no_issues(sample_orders):
    assert validate(sample_orders) == []


def test_missing_column_is_critical(sample_orders):
    issues = validate(sample_orders.drop(columns=["traffic"]))
    assert any(i["severity"] == "CRITICAL" and i["column"] == "traffic" for i in issues)


def test_impossible_age_is_flagged(sample_orders):
    df = sample_orders.copy()
    df.loc[0, "rider_age"] = 99
    issues = validate(df)
    assert any(i["check"] == "out_of_range" and i["column"] == "rider_age" for i in issues)


def test_duplicate_orders_are_flagged(sample_orders):
    df = pd.concat([sample_orders, sample_orders.iloc[[0]]])  # ORD1 appears twice
    issues = validate(df)
    assert any(i["check"] == "duplicates" for i in issues)


def test_missing_target_is_critical(sample_orders):
    df = sample_orders.copy()
    df.loc[1, "delivery_minutes"] = np.nan
    issues = validate(df)
    assert any(i["severity"] == "CRITICAL" and i["column"] == "delivery_minutes" for i in issues)