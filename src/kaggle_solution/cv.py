"""交差検証（Cross Validation）の設計と OOF 予測づくり。

■ なぜ CV が「コンペの命」なのか（たとえ話）
  本番テスト(LB)に1日に何回も出せない／出すと過学習する。
  そこで手元のデータで「模試」を作る。データを k 個に分け、
  順番に1つを答え合わせ用・残りで学習…を k 回回す。
  この模試スコア(CV)が安定して良ければ、本番でも良い、と信じて進める。

■ OOF（Out-Of-Fold）予測とは
  各データ点を「それを学習に使っていないモデル」で予測したもの。
  → 自分自身を学習に使っていないので、フェアな予測。
    これを集めると「train 全体ぶんの、ズルなしの予測」ができる。
    あとでアンサンブル（モデルの合体）の材料になる。

■ Stratified（層化）
  解約は少数派（不均衡）。普通に分けると、ある fold に解約者が偏る。
  StratifiedKFold は各 fold の解約率を揃えるので、模試が安定する。

実行（1モデルで CV を回してみる）:
    python -m kaggle_solution.cv
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .common import SEED


def cross_validate(model, X, y, X_test, n_splits: int = 5, seed: int = SEED):
    """1つのモデルを k-fold で検証し、OOF と test 予測（fold平均）を返す。

    返り値の dict:
      - oof      : train 全体ぶんのフェアな予測（確率）
      - test     : test の予測（k個のモデルの平均）
      - cv_auc   : OOF 全体で測った AUC（この値を信じて意思決定する）
      - fold_auc : 各 fold の AUC（ばらつきの確認用）
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    X_test = np.asarray(X_test, dtype=float)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    fold_auc = []

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        m = clone(model)                       # まっさらな同型モデルを毎 fold 用意
        m.fit(X[tr], y[tr])                    # 学習には va を一切使わない
        oof[va] = m.predict_proba(X[va])[:, 1]  # 自分を学習に使ってない予測
        test_pred += m.predict_proba(X_test)[:, 1] / n_splits  # fold平均
        fold_auc.append(roc_auc_score(y[va], oof[va]))

    cv_auc = roc_auc_score(y, oof)
    return {"oof": oof, "test": test_pred, "cv_auc": cv_auc, "fold_auc": fold_auc}


def main() -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .features import load_and_build
    X_train, y_train, X_test, _, _ = load_and_build()
    res = cross_validate(HistGradientBoostingClassifier(random_state=SEED),
                         X_train, y_train, X_test)
    print(f"CV AUC: {res['cv_auc']:.4f}")
    print("各 fold:", ", ".join(f"{a:.4f}" for a in res["fold_auc"]))
    print(f"fold のばらつき(std): {np.std(res['fold_auc']):.4f}")


if __name__ == "__main__":
    main()
