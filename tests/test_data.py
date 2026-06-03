"""Tests for the data contract, synthetic generation, and the time split."""

from __future__ import annotations

import pandas as pd
import pytest

from config import CONFIG
from src.data import (
    DataContractError,
    generate_synthetic_sales,
    train_test_split_time,
    validate_contract,
)


def test_synthetic_is_deterministic():
    a = generate_synthetic_sales(CONFIG)
    b = generate_synthetic_sales(CONFIG)
    pd.testing.assert_frame_equal(a, b)


def test_synthetic_satisfies_contract():
    df = generate_synthetic_sales(CONFIG)
    assert {CONFIG.date_col, CONFIG.target_col, CONFIG.promo_col} <= set(df.columns)
    assert len(df) == CONFIG.n_days
    assert (df[CONFIG.target_col] >= 0).all()
    assert set(df[CONFIG.promo_col].unique()) <= {0, 1}
    assert df[CONFIG.date_col].is_monotonic_increasing


def test_contract_rejects_negative_sales():
    df = generate_synthetic_sales(CONFIG).copy()
    df.loc[0, CONFIG.target_col] = -1.0
    with pytest.raises(DataContractError):
        validate_contract(df)


def test_contract_rejects_calendar_gaps():
    df = generate_synthetic_sales(CONFIG).copy()
    df = df.drop(index=5).reset_index(drop=True)  # punch a hole in the calendar
    with pytest.raises(DataContractError):
        validate_contract(df)


def test_contract_rejects_unsorted():
    df = generate_synthetic_sales(CONFIG).iloc[::-1].reset_index(drop=True)
    with pytest.raises(DataContractError):
        validate_contract(df)


def test_split_is_chronological_and_sized():
    df = generate_synthetic_sales(CONFIG)
    train, test = train_test_split_time(df, CONFIG)
    assert len(test) == CONFIG.test_days
    # No leakage: every train date strictly precedes every test date.
    assert train[CONFIG.date_col].max() < test[CONFIG.date_col].min()
    assert len(train) + len(test) == len(df)
