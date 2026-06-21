"""cv と ensemble のテスト: CV が漏れなく分割・アンサンブルが単体以上。"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from kaggle_solution.cv import cross_validate
from kaggle_solution.ensemble import search_weights
from kaggle_solution.features import build_features
from kaggle_solution.make_competition import generate


def _xy():
    train, test, _ = generate(n_train=1500, n_test=500, seed=0)
    X_train, y_train, X_test, _, _ = build_features(train, test)
    return X_train.to_numpy(), y_train, X_test.to_numpy()


def test_oof_covers_all_rows():
    X, y, X_test = _xy()
    res = cross_validate(LogisticRegression(max_iter=500), X, y, X_test, n_splits=5)
    # OOF は全 train 行ぶん埋まる（どの行も1回は検証側に回る）。
    assert len(res["oof"]) == len(y)
    assert np.all((res["oof"] >= 0) & (res["oof"] <= 1))


def test_cv_better_than_chance():
    X, y, X_test = _xy()
    res = cross_validate(LogisticRegression(max_iter=500), X, y, X_test)
    # 仕込んだ信号があるので、AUC は当てずっぽう(0.5)を明確に上回るはず。
    assert res["cv_auc"] > 0.65


def test_weighted_ensemble_not_worse_than_best_single():
    X, y, X_test = _xy()
    oof = {}
    for name, model in [("logreg", LogisticRegression(max_iter=500))]:
        oof[name] = cross_validate(model, X, y, X_test)["oof"]
    # もう1つ別の OOF（少し違う予測）を足して合体効果を見る。
    from sklearn.ensemble import RandomForestClassifier
    oof["rf"] = cross_validate(
        RandomForestClassifier(n_estimators=120, random_state=0, n_jobs=-1),
        X, y, X_test)["oof"]

    best_single = max(roc_auc_score(y, v) for v in oof.values())
    _, w_auc = search_weights(oof, y, n_iter=1000)
    # 重み探索は均等平均を初期値にし改善のみ採用するので、単体ベスト以上になる。
    assert w_auc >= best_single - 1e-9
