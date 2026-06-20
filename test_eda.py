"""
Unit tests for EDA pipeline
Run: pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
import pandas as pd
from eda_analysis import generate_dataset, statistical_summary, detect_outliers


class TestDataGeneration:
    def setup_method(self):
        self.df = generate_dataset(n=500, seed=0)

    def test_shape(self):
        assert self.df.shape[0] == 500
        assert "order_value" in self.df.columns

    def test_no_nulls(self):
        assert self.df.isnull().sum().sum() == 0

    def test_age_bounds(self):
        assert self.df["customer_age"].between(18, 72).all()

    def test_rating_bounds(self):
        assert self.df["rating"].between(1, 5).all()

    def test_order_value_positive(self):
        assert (self.df["order_value"] > 0).all()

    def test_categories(self):
        expected = {"Electronics", "Clothing", "Home & Garden", "Books", "Sports"}
        assert set(self.df["category"].unique()) == expected

    def test_date_range(self):
        assert self.df["date"].dt.year.unique().tolist() == [2023]


class TestStatisticalSummary:
    def setup_method(self):
        self.df = generate_dataset(n=500, seed=1)
        self.summary = statistical_summary(self.df)

    def test_has_skewness(self):
        assert "skewness" in self.summary.columns

    def test_has_kurtosis(self):
        assert "kurtosis" in self.summary.columns

    def test_no_negative_std(self):
        assert (self.summary["std"] >= 0).all()

    def test_order_value_right_skewed(self):
        assert self.summary.loc["order_value", "skewness"] > 0


class TestOutlierDetection:
    def setup_method(self):
        self.df = generate_dataset(n=1000, seed=2)

    def test_returns_dataframe(self):
        outliers = detect_outliers(self.df)
        assert isinstance(outliers, pd.DataFrame)

    def test_outlier_columns(self):
        outliers = detect_outliers(self.df)
        assert "order_value" in outliers.columns

    def test_outlier_count_reasonable(self):
        outliers = detect_outliers(self.df)
        # IQR method typically flags ~5-15% for right-skewed data
        assert 0 < len(outliers) < len(self.df) * 0.20

    def test_outliers_are_extreme(self):
        outliers = detect_outliers(self.df)
        q1, q3 = self.df["order_value"].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        in_bounds = outliers["order_value"].between(lo, hi)
        assert not in_bounds.any()
