"""PSI must be ~0 for identical data and large for clearly different data."""
import numpy as np
import pandas as pd

from delivery_time.monitor import psi_categorical, psi_numeric, status


def test_identical_data_is_stable():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(10, 2, 5000))
    b = pd.Series(rng.normal(10, 2, 5000))
    assert psi_numeric(a, b) < 0.1


def test_shifted_data_is_drift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(10, 2, 5000))
    b = pd.Series(rng.normal(14, 2, 5000))      # average moved by 2 standard deviations
    assert status(psi_numeric(a, b)) == "DRIFT"


def test_category_mix_change_is_detected():
    a = pd.Series(["Sunny"] * 90 + ["Rainy"] * 10)
    b = pd.Series(["Sunny"] * 40 + ["Rainy"] * 60)
    assert psi_categorical(a, b) > 0.25