"""make_competition のテスト: 生成データの整合とリーク防止（正解の退避）。"""

from __future__ import annotations

from kaggle_solution.make_competition import generate


def test_shapes_and_split():
    train, test, answers = generate(n_train=800, n_test=300, seed=0)
    assert len(train) == 800
    assert len(test) == 300
    assert len(answers) == 300


def test_target_only_in_train():
    train, test, answers = generate(n_train=500, n_test=200, seed=1)
    # test には正解(target)を入れない＝リーク防止。
    assert "target" not in test.columns
    assert "target" in train.columns
    assert "target" in answers.columns


def test_answers_match_test_ids():
    train, test, answers = generate(n_train=500, n_test=200, seed=2)
    # 退避した正解は test の id と1対1で対応する。
    assert set(answers["id"]) == set(test["id"])


def test_has_missing_and_imbalance():
    train, test, answers = generate(n_train=2000, n_test=500, seed=3)
    # わざと汚した欠損が存在する。
    assert train["usage_score"].isna().sum() > 0
    # 不均衡（解約率は 0/100% ではない常識的な範囲）。
    rate = train["target"].mean()
    assert 0.05 < rate < 0.6
