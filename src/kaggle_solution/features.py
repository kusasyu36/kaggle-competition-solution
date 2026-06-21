"""特徴量エンジニアリング（生データ → モデルが食べやすい数値の表）。

■ コンペで一番差がつく工程（たとえ話）
  同じ食材(生データ)でも、下ごしらえ(特徴量)の腕で料理の味が変わる。
  「年齢」「月額」をそのまま使うより、「1か月あたりの利用度」「年齢×月額」など
  作り込んだ特徴量を足すと、モデルがパターンを掴みやすくなる。

■ リーク(漏れ)を防ぐ鉄則
  欠損を埋める中央値や、カテゴリの集計値は「train だけ」から計算し、
  同じ値を test にも適用する。test の情報を使って前処理すると、
  本番では使えない情報でズルしたことになる（＝リーク）。

実行（特徴量の形を確認）:
    python -m kaggle_solution.features
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import DATA_DIR

NUMERIC_COLS = ["age", "tenure_months", "monthly_fee", "support_calls", "usage_score"]
CATEGORICAL_COLS = ["region", "plan", "channel"]
TARGET = "target"


def build_features(train: pd.DataFrame, test: pd.DataFrame):
    """train/test を受け取り、(X_train, y_train, X_test, test_ids, 特徴量名) を返す。

    すべての前処理は train で「決め」、test には同じものを「当てはめる」だけ。
    """
    train = train.copy()
    test = test.copy()
    test_ids = test["id"].to_numpy()
    y_train = train[TARGET].to_numpy()

    # ── 1) 欠損の補完: train の中央値で埋める（test も同じ値で）──────
    medians = {c: train[c].median() for c in NUMERIC_COLS}
    for c in NUMERIC_COLS:
        train[c] = train[c].fillna(medians[c])
        test[c] = test[c].fillna(medians[c])

    # ── 2) 作り込み特徴量（ドメインの仮説を数値にする）──────────────
    for df in (train, test):
        # 1か月あたりの利用度（長く使ってる人の利用度を薄める）。
        df["usage_per_tenure"] = df["usage_score"] / (df["tenure_months"] + 1)
        # 月額に対する利用度（コスパ感）。低いほど「割高に感じて解約」しやすい仮説。
        df["value_for_money"] = df["usage_score"] / (df["monthly_fee"] / 1000 + 1)
        # 交互作用: 高齢×高額 など組み合わせの効き目を拾う。
        df["age_x_fee"] = df["age"] * df["monthly_fee"] / 1000.0
        # 問い合わせの多さ×利用度の低さ＝不満サイン。
        df["complaint_signal"] = df["support_calls"] * (100 - df["usage_score"])

    # ── 3) 集約特徴量: 地域ごとの平均月額（target は使わない＝リークなし）──
    region_fee = train.groupby("region")["monthly_fee"].mean()
    for df in (train, test):
        df["region_avg_fee"] = df["region"].map(region_fee)
        # その地域平均からどれだけ高い/安いか。
        df["fee_vs_region"] = df["monthly_fee"] - df["region_avg_fee"]

    # ── 4) カテゴリを one-hot に（train を基準に列を揃える）──────────
    train_oh = pd.get_dummies(train[CATEGORICAL_COLS], prefix=CATEGORICAL_COLS)
    test_oh = pd.get_dummies(test[CATEGORICAL_COLS], prefix=CATEGORICAL_COLS)
    # test に無い列は0で補い、列順を train に合わせる（本番で列ズレを防ぐ）。
    test_oh = test_oh.reindex(columns=train_oh.columns, fill_value=0)

    engineered = ["usage_per_tenure", "value_for_money", "age_x_fee",
                  "complaint_signal", "region_avg_fee", "fee_vs_region"]
    num_part = NUMERIC_COLS + engineered

    X_train = pd.concat([train[num_part].reset_index(drop=True),
                         train_oh.reset_index(drop=True)], axis=1).astype(float)
    X_test = pd.concat([test[num_part].reset_index(drop=True),
                        test_oh.reset_index(drop=True)], axis=1).astype(float)

    feature_names = list(X_train.columns)
    return X_train, y_train, X_test, test_ids, feature_names


def load_and_build():
    """data/ の CSV を読んで特徴量を作る（無ければ生成）。"""
    train_path = DATA_DIR / "train.csv"
    if not train_path.exists():
        from .make_competition import generate
        generate()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    return build_features(train, test)


def main() -> None:
    X_train, y_train, X_test, test_ids, names = load_and_build()
    print(f"特徴量の数: {len(names)}")
    print(f"X_train: {X_train.shape} / X_test: {X_test.shape}")
    print(f"解約率(train): {y_train.mean()*100:.1f}%")
    print("特徴量一覧:", ", ".join(names))


if __name__ == "__main__":
    main()
