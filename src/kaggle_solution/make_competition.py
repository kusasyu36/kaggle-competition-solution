"""Playground 風の「合成コンペ」を作る（train.csv / test.csv / test_answers.csv）。

■ これは何？（たとえ話）
  本物の Kaggle コンペの代わりに、自分で「練習用のコンペ」を1個でっち上げる。
  - train.csv : 特徴量 ＋ 正解(target) 付き。これで学習する。
  - test.csv  : 特徴量だけ。正解は隠す（本番のテストデータ）。
  - test_answers.csv : test の正解。これは「主催者だけが持つ答え」。
    → 自分の予測をこの答えで採点すれば、Kaggle のリーダーボード(LB)を再現できる。

■ お題（二値分類）
  ある会員サービスの「解約するか(target=1) / しないか(target=0)」を当てる。
  特徴量に解約と相関を仕込み、さらに現実っぽく ノイズ・欠損・カテゴリ を混ぜる。

実行:
    python -m kaggle_solution.make_competition
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import DATA_DIR, SEED, ensure_dirs, new_rng

REGIONS = ["北海道", "東日本", "中部", "西日本", "九州"]
PLANS = ["basic", "standard", "premium"]
CHANNELS = ["web", "店頭", "代理店"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_train: int = 6000, n_test: int = 2500, seed: int = SEED):
    """合成コンペデータを作って CSV に保存する。冪等（毎回同じ）。"""
    ensure_dirs()
    rng = new_rng(seed)
    n = n_train + n_test

    # ── 特徴量を作る（解約と相関するように仕込む）────────────────
    age = rng.normal(45, 14, n).clip(18, 85)               # 年齢
    tenure_months = rng.gamma(2.0, 12, n).clip(1, 120)     # 利用月数（長いほど解約しにくい）
    monthly_fee = rng.normal(3000, 900, n).clip(500, 9000) # 月額
    support_calls = rng.poisson(1.2, n)                    # 問い合わせ回数（多いほど不満→解約↑）
    usage_score = rng.normal(50, 18, n).clip(0, 100)       # 利用度（高いほど解約しにくい）

    region = rng.choice(REGIONS, n)
    plan = rng.choice(PLANS, n, p=[0.5, 0.35, 0.15])
    channel = rng.choice(CHANNELS, n, p=[0.6, 0.25, 0.15])

    # プランごとに解約傾向を少し変える（カテゴリにも情報を持たせる）。
    plan_effect = pd.Series(plan).map({"basic": 0.5, "standard": 0.0, "premium": -0.6}).to_numpy()

    # ── 正解(target)の確率を作る（線形結合→シグモイド）──────────
    # 係数の符号 = その特徴がどっち向きに効くか。
    z = (
        -2.2
        + 0.020 * (age - 45)            # 高齢ほどわずかに解約↑
        - 0.025 * (tenure_months - 24)  # 長く使うほど解約↓
        + 0.00035 * (monthly_fee - 3000)  # 高い月額は解約↑
        + 0.45 * support_calls          # 問い合わせ多いほど解約↑
        - 0.020 * (usage_score - 50)    # よく使う人は解約↓
        + plan_effect
        + rng.normal(0, 0.6, n)         # どうしても説明できないノイズ
    )
    prob = _sigmoid(z)
    target = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame({
        "id": np.arange(n),
        "age": age.round(0),
        "tenure_months": tenure_months.round(0),
        "monthly_fee": monthly_fee.round(0),
        "support_calls": support_calls,
        "usage_score": usage_score.round(1),
        "region": region,
        "plan": plan,
        "channel": channel,
        "target": target,
    })

    # ── 現実っぽく「汚す」: 欠損をわざと作る ──────────────────
    # usage_score と monthly_fee の一部を欠損(NaN)に。実データは穴だらけ。
    for col, rate in [("usage_score", 0.08), ("monthly_fee", 0.05)]:
        mask = rng.random(n) < rate
        df.loc[mask, col] = np.nan

    # ── train / test に分割し、test の正解は別ファイルに退避 ──────
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)  # シャッフル
    train = df.iloc[:n_train].copy()
    test = df.iloc[n_train:].copy().reset_index(drop=True)

    answers = test[["id", "target"]].copy()   # 主催者だけが持つ答え
    test = test.drop(columns=["target"])       # 本番テストには正解を入れない

    train.to_csv(DATA_DIR / "train.csv", index=False)
    test.to_csv(DATA_DIR / "test.csv", index=False)
    answers.to_csv(DATA_DIR / "test_answers.csv", index=False)

    base_rate = train["target"].mean()
    print(f"生成しました: train {len(train)}行 / test {len(test)}行")
    print(f"解約率(train): {base_rate*100:.1f}%  （クラスはやや不均衡）")
    print(f"保存先: {DATA_DIR}")
    return train, test, answers


def main() -> None:
    generate()


if __name__ == "__main__":
    main()
