import pandas as pd

from rental_pricing.promotion import (
    Drop2Preparer,
    should_promote,
)


def test_better_challenger():
    assert should_promote(35, 30)


def test_worse_challenger():
    assert not should_promote(35, 40)


def test_equal_mae():
    assert not should_promote(35, 35)


def test_holdout_no_leakage():
    drop1 = pd.DataFrame({
        "listing_key": ["a", "b"],
    })

    drop2 = pd.DataFrame({
        "row_id": [1, 2, 3, 4, 5, 6],
        "listing_key": ["a", "b", "c", "d", "e", "f"],
        "nightly_price": [100, 80, 90, 120, 150, 110],
    })

    development, holdout = Drop2Preparer().run(
        drop1,
        drop2,
        drop2,
    )

    assert len(holdout) == 2
    assert len(development) == 4

    assert set(holdout["listing_key"]).isdisjoint(
        development["listing_key"]
    )

    assert set(holdout["listing_key"]).isdisjoint(
        drop1["listing_key"]
    )