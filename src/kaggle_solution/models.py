"""複数モデルを CV で比較し、OOF と test 予測を保存する。

■ なぜ複数モデル？（たとえ話）
  得意分野の違う占い師を何人か呼ぶ。線形モデルは「素直な関係」に強く、
  木モデル(RandomForest / HistGradientBoosting)は「複雑な境界」に強い。
  あとで合体(アンサンブル)させると、互いの弱点を補える。

■ ここで使うモデル
  - logreg : ロジスティック回帰（標準化込み）。シンプルで速い基準。
  - rf     : ランダムフォレスト（決定木の多数決）。
  - hgb    : ヒストグラム勾配ブースティング。表データで最強クラス（LightGBM の sklearn 版）。

各モデルを cv.py の交差検証にかけ、OOF/test 予測を outputs/oof_preds.npz に保存。
→ ensemble.py と submit.py がこれを読む。

実行:
    python -m kaggle_solution.models
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import OUTPUT_DIR, SEED, ensure_dirs
from .cv import cross_validate
from .features import load_and_build

OOF_PATH = OUTPUT_DIR / "oof_preds.npz"


def get_models() -> dict:
    """名前 → モデル の辞書。線形は標準化込みの Pipeline にする。"""
    return {
        "logreg": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, random_state=SEED),
        ),
        "rf": RandomForestClassifier(
            n_estimators=300, max_depth=10, n_jobs=-1, random_state=SEED,
        ),
        "hgb": HistGradientBoostingClassifier(
            max_depth=6, learning_rate=0.08, max_iter=300, random_state=SEED,
        ),
    }


def run(save: bool = True) -> dict:
    """全モデルを CV で評価し、OOF/test 予測をまとめて返す（必要なら保存）。"""
    ensure_dirs()
    X_train, y_train, X_test, test_ids, _ = load_and_build()

    oof_dict, test_dict, scores = {}, {}, {}
    print("=== モデル別 CV AUC（手元の模試スコア・高いほど良い）===")
    for name, model in get_models().items():
        res = cross_validate(model, X_train, y_train, X_test)
        oof_dict[name] = res["oof"]
        test_dict[name] = res["test"]
        scores[name] = res["cv_auc"]
        print(f"{name:7s} | CV AUC {res['cv_auc']:.4f} "
              f"| fold std {np.std(res['fold_auc']):.4f}")

    best = max(scores, key=scores.get)
    print(f"単体ベスト: {best} (CV AUC {scores[best]:.4f})")

    if save:
        np.savez(
            OOF_PATH,
            y=y_train, test_ids=test_ids,
            **{f"oof_{k}": v for k, v in oof_dict.items()},
            **{f"test_{k}": v for k, v in test_dict.items()},
        )
        print(f"OOF/test 予測を保存: {OOF_PATH}")

    return {"oof": oof_dict, "test": test_dict, "scores": scores,
            "y": y_train, "test_ids": test_ids}


def main() -> None:
    run()


if __name__ == "__main__":
    main()
