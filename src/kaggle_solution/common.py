"""あちこちで使う共通の小道具（保存先フォルダ・乱数の種・日本語フォント）。

各ファイルはここを見れば「どこに置けばいいか」「どう再現性を出すか」が分かる。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# プロジェクトのルート（このファイルから3つ上 = src/kaggle_solution/ の外側）。
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"        # train.csv / test.csv などの置き場
OUTPUT_DIR = ROOT / "outputs"   # 予測の中間成果物・submission・図
FIGURE_DIR = OUTPUT_DIR / "figures"

# 乱数の種。固定すると「何回実行しても同じ結果」になる（再現性）。
SEED = 42


def ensure_dirs() -> None:
    """必要なフォルダが無ければ作る。何回呼んでも安全（冪等）。"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def new_rng(seed: int = SEED) -> np.random.Generator:
    """乱数発生器を作る。種を渡すと毎回同じ乱数列になる。"""
    return np.random.default_rng(seed)


def setup_japanese_font() -> None:
    """グラフの日本語が「□□□」（豆腐）に化けないよう、日本語フォントを設定する。

    Mac に入っていそうなフォントを順に探す。無ければ英数字だけは出る。
    """
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    candidates = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "YuGothic",
                  "Yu Gothic", "AppleGothic", "Noto Sans CJK JP"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False  # マイナス記号の化け防止
