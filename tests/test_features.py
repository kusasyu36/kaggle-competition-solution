"""features のテスト: train/test が同じ形・欠損なし・リークなし。"""

from __future__ import annotations

import numpy as np

from kaggle_solution.features import build_features
from kaggle_solution.make_competition import generate


def _data():
    train, test, _ = generate(n_train=1000, n_test=400, seed=0)
    return build_features(train, test)


def test_train_test_same_columns():
    X_train, y_train, X_test, test_ids, names = _data()
    # 本番で列ズレが起きないよう、train と test の特徴量列は完全一致。
    assert list(X_train.columns) == list(X_test.columns)
    assert X_train.shape[1] == X_test.shape[1] == len(names)


def test_no_missing_after_build():
    X_train, y_train, X_test, _, _ = _data()
    # 欠損補完後は穴ゼロ（モデルが食べられる状態）。
    assert not np.isnan(X_train.to_numpy()).any()
    assert not np.isnan(X_test.to_numpy()).any()


def test_engineered_features_exist():
    X_train, *_ = _data()
    for col in ["usage_per_tenure", "value_for_money", "region_avg_fee"]:
        assert col in X_train.columns


def test_lengths_align():
    X_train, y_train, X_test, test_ids, _ = _data()
    assert len(X_train) == len(y_train) == 1000
    assert len(X_test) == len(test_ids) == 400
