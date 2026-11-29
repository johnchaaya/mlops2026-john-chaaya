import pandas as pd

from rental_pricing.drift import (
    categorical_pvalue,
    drift_detected,
    numerical_pvalue,
)


def test_numerical_no_drift():
    data = pd.Series(range(100))

    assert numerical_pvalue(data, data) > 0.05


def test_numerical_drift():
    reference = pd.Series(range(100))
    current = pd.Series(range(200, 300))

    assert numerical_pvalue(reference, current) < 0.05


def test_categorical_no_drift():
    data = pd.Series(["a"] * 50 + ["b"] * 50)

    assert categorical_pvalue(data, data) > 0.05


def test_categorical_drift():
    reference = pd.Series(["a"] * 90 + ["b"] * 10)
    current = pd.Series(["a"] * 10 + ["b"] * 90)

    assert categorical_pvalue(reference, current) < 0.05


def test_overall_drift_threshold():
    report = pd.DataFrame({
        "p_value": [0.01, 0.02, 0.5, 0.6],
        "drift": [True, True, False, False],
    })

    assert drift_detected(report, threshold=0.2)
    assert not drift_detected(report, threshold=0.6)