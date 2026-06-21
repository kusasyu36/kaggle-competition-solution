"""submission.csv を書き出し、退避した正解で「擬似リーダーボード」を採点する。

■ Kaggle の submission 作法
  提出は決まった形式の CSV（ここでは id, target=解約確率）。
  本来は提出すると LB スコアが返るが、ここでは主催者だけが持つ test_answers.csv
  で自分採点して、その LB スコアを再現する。

■ 見どころ: 単体モデル vs アンサンブル の LB 改善
  手元の CV だけでなく、初見の test(=LB) でもアンサンブルが勝つことを確認する。
  「CV で良い → LB でも良い」が成り立てば、検証設計が正しかった証拠。

実行（先に models と ensemble を実行しておくと速い）:
    python -m kaggle_solution.submit
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import DATA_DIR, OUTPUT_DIR, ensure_dirs
from .ensemble import run as run_ensemble
from .models import run as run_models

SUBMISSION_PATH = OUTPUT_DIR / "submission.csv"


def _pseudo_lb(test_ids, pred) -> float:
    """退避した正解で AUC を計算（＝擬似リーダーボードスコア）。"""
    answers = pd.read_csv(DATA_DIR / "test_answers.csv").set_index("id")["target"]
    y_true = answers.loc[test_ids].to_numpy()
    return roc_auc_score(y_true, pred)


def run() -> dict:
    ensure_dirs()
    models = run_models()                 # 各モデルの test 予測
    ens = run_ensemble()                  # アンサンブルの test 予測

    print("\n=== 擬似リーダーボード（初見 test での AUC・高いほど良い）===")
    lb = {}
    for name, pred in models["test"].items():
        lb[name] = _pseudo_lb(models["test_ids"], pred)
        print(f"単体 {name:7s} | LB AUC {lb[name]:.4f}")

    ens_lb = _pseudo_lb(ens["test_ids"], ens["test_pred"])
    best_single = max(lb, key=lb.get)
    print(f"アンサンブル({ens['best_method']}) | LB AUC {ens_lb:.4f} "
          f"（単体ベスト {best_single} {lb[best_single]:.4f} 比 {ens_lb - lb[best_single]:+.4f}）")

    # submission.csv を書き出す（Kaggle 形式）。
    sub = pd.DataFrame({"id": ens["test_ids"], "target": ens["test_pred"]})
    sub.to_csv(SUBMISSION_PATH, index=False)
    print(f"\nsubmission を保存: {SUBMISSION_PATH}  （{len(sub)} 行）")

    return {"lb_single": lb, "lb_ensemble": ens_lb, "best_single": best_single}


def main() -> None:
    run()


if __name__ == "__main__":
    main()
