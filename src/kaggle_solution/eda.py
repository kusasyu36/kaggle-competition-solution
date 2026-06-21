"""EDA（探索的データ分析）= まずデータを「眺めて」傾向を掴む。

■ なぜ最初に眺める？（たとえ話）
  料理の前に冷蔵庫を開けて中身を確認するのと同じ。
  どんな分布か・欠損はどこか・何が target と関係しそうか を先に知ると、
  特徴量づくりやモデル選びの当たりがつく。

ここでは図を4枚 outputs/figures/ に保存する:
  1. target(解約)の割合（不均衡の確認）
  2. 数値特徴の分布（解約 0/1 で色分け）
  3. 欠損の割合（どの列が穴だらけか）
  4. 数値特徴どうしの相関ヒートマップ

実行（先に make_competition を実行しておく）:
    python -m kaggle_solution.eda
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # 画面を出さずファイル保存だけ（サーバーでも動く）

import matplotlib.pyplot as plt
import pandas as pd

from .common import DATA_DIR, FIGURE_DIR, ensure_dirs, setup_japanese_font
from .features import NUMERIC_COLS


def _load_train() -> pd.DataFrame:
    path = DATA_DIR / "train.csv"
    if not path.exists():
        from .make_competition import generate
        generate()
    return pd.read_csv(path)


def run() -> None:
    ensure_dirs()
    setup_japanese_font()
    df = _load_train()

    # 図1: target の割合（不均衡）。
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = df["target"].value_counts().sort_index()
    ax.bar(["継続(0)", "解約(1)"], counts.values, color=["#4f8cff", "#ffb454"])
    ax.set_title(f"解約の割合（解約率 {df['target'].mean()*100:.1f}%・不均衡）")
    ax.set_ylabel("人数")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "01_target_balance.png", dpi=120); plt.close()

    # 図2: 数値特徴の分布を解約0/1で色分け。
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.ravel(), NUMERIC_COLS):
        for t, color in [(0, "#4f8cff"), (1, "#ffb454")]:
            ax.hist(df.loc[df["target"] == t, col].dropna(), bins=25,
                    alpha=0.55, label=f"target={t}", color=color)
        ax.set_title(col); ax.legend(fontsize=8)
    axes.ravel()[-1].axis("off")
    fig.suptitle("数値特徴の分布（継続=青 / 解約=橙）")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "02_feature_dist.png", dpi=120); plt.close()

    # 図3: 欠損の割合。
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(miss.index, miss.values * 100, color="#e06c6c")
    ax.set_title("欠損の割合（%）"); ax.set_xlabel("欠損率 (%)")
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "03_missing.png", dpi=120); plt.close()

    # 図4: 数値どうしの相関。
    corr = df[NUMERIC_COLS + ["target"]].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("相関（target と何が関係する？）")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout(); plt.savefig(FIGURE_DIR / "04_correlation.png", dpi=120); plt.close()

    print(f"EDA 図を4枚保存しました: {FIGURE_DIR}")
    print("target と相関の強い数値特徴 (上位):")
    print(corr["target"].drop("target").abs().sort_values(ascending=False).head(5).to_string())


def main() -> None:
    run()


if __name__ == "__main__":
    main()
