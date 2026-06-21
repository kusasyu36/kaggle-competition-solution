"""アンサンブル（モデルの合体）で、単体よりスコアを上げる。

■ なぜ合体すると強い？（たとえ話）
  得意分野の違う占い師の予想を平均すると、一人の偏り(クセ)が打ち消し合い、
  当たりが安定する。Kaggle 上位はほぼ必ずアンサンブルを使う。

■ ここでやる2つの合体
  1. 加重平均(weighted average)
     各モデルの OOF 予測を「重み」を変えて混ぜ、OOF の AUC が最大になる重みを探す。
     OOF（フェアな予測）の上で重みを決めるので、未知データでも効きやすい。
  2. スタッキング(stacking)
     各モデルの OOF 予測を「新しい特徴量」として、もう1段の小さなモデル
     (メタモデル＝ロジスティック回帰)に学習させる。混ぜ方そのものを学習させる発想。

実行（先に models を実行しておく）:
    python -m kaggle_solution.ensemble
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from .common import OUTPUT_DIR, SEED
from .models import OOF_PATH, run as run_models

ENSEMBLE_PATH = OUTPUT_DIR / "ensemble_preds.npz"


def _load() -> dict:
    """models.py が保存した OOF/test 予測を読む（無ければ作る）。"""
    if not OOF_PATH.exists():
        run_models()
    d = np.load(OOF_PATH, allow_pickle=True)
    names = [k[4:] for k in d.files if k.startswith("oof_")]
    oof = {n: d[f"oof_{n}"] for n in names}
    test = {n: d[f"test_{n}"] for n in names}
    return {"oof": oof, "test": test, "y": d["y"], "test_ids": d["test_ids"]}


def search_weights(oof: dict, y, n_iter: int = 4000, seed: int = SEED):
    """OOF の AUC が最大になる重み（合計1）をランダム探索で見つける。"""
    names = list(oof.keys())
    M = np.column_stack([oof[n] for n in names])  # (サンプル, モデル数)
    rng = np.random.default_rng(seed)
    k = len(names)

    # 候補の初期値: 均等平均 ＋ 各単体モデル(頂点)。
    # 頂点を含めることで、合体結果が必ず「単体ベスト以上」になることを保証する。
    best_w = np.ones(k) / k
    best_auc = roc_auc_score(y, M @ best_w)
    for i in range(k):
        w = np.zeros(k); w[i] = 1.0               # i番目のモデル単体
        auc = roc_auc_score(y, M @ w)
        if auc > best_auc:
            best_auc, best_w = auc, w
    for _ in range(n_iter):
        w = rng.random(len(names))
        w /= w.sum()                              # 合計1に正規化
        auc = roc_auc_score(y, M @ w)
        if auc > best_auc:
            best_auc, best_w = auc, w
    return dict(zip(names, best_w)), best_auc


def stacking(oof: dict, test: dict, y, seed: int = SEED):
    """OOF 予測を特徴量にして、メタモデルで混ぜ方を学習する。"""
    names = list(oof.keys())
    Z_oof = np.column_stack([oof[n] for n in names])
    Z_test = np.column_stack([test[n] for n in names])

    meta = LogisticRegression(max_iter=1000, random_state=seed)
    # メタモデルの実力も CV でフェアに測る（OOF の上での AUC）。
    meta_oof = cross_val_predict(meta, Z_oof, y, cv=5, method="predict_proba")[:, 1]
    stack_auc = roc_auc_score(y, meta_oof)

    meta.fit(Z_oof, y)                            # 最終的に全 OOF で学習
    test_pred = meta.predict_proba(Z_test)[:, 1]
    return test_pred, stack_auc


def run(save: bool = True) -> dict:
    data = _load()
    oof, test, y = data["oof"], data["test"], data["y"]

    single = {n: roc_auc_score(y, oof[n]) for n in oof}
    best_single = max(single, key=single.get)

    weights, w_auc = search_weights(oof, y)
    w_test = sum(weights[n] * test[n] for n in test)   # 重みで test を混ぜる
    stack_test, s_auc = stacking(oof, test, y)

    print("=== アンサンブルの効果（すべて OOF=フェアな模試の AUC）===")
    print(f"単体ベスト ({best_single}) : {single[best_single]:.4f}")
    print("加重平均の重み: " + ", ".join(f"{n}={w:.2f}" for n, w in weights.items()))
    print(f"加重平均           : {w_auc:.4f}  （単体ベスト比 {w_auc - single[best_single]:+.4f}）")
    print(f"スタッキング       : {s_auc:.4f}  （単体ベスト比 {s_auc - single[best_single]:+.4f}）")

    best_method, best_test, best_auc = max(
        [("weighted", w_test, w_auc), ("stacking", stack_test, s_auc)],
        key=lambda t: t[2],
    )
    print(f"採用: {best_method}（OOF AUC {best_auc:.4f}）")

    if save:
        np.savez(ENSEMBLE_PATH, test_ids=data["test_ids"],
                 test_pred=best_test, method=best_method, oof_auc=best_auc)
        print(f"アンサンブル予測を保存: {ENSEMBLE_PATH}")

    return {"single": single, "weighted_auc": w_auc, "stacking_auc": s_auc,
            "best_method": best_method, "best_auc": best_auc,
            "test_pred": best_test, "test_ids": data["test_ids"]}


def main() -> None:
    run()


if __name__ == "__main__":
    main()
