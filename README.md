# kaggle-competition-solution — Kaggle テーブルコンペ「攻略の型」道場

本物の Kaggle データや鍵を使わず、**Playground 風の合成コンペ**を自分で作り、
コンペで勝つために必要な一連の流れ（EDA → 特徴量 → CV → モデリング → アンサンブル → 提出）を
素の **pandas / numpy / scikit-learn / matplotlib** だけで体験する。

> Kaggle で一番大事なのは「強いモデル」より **正しい検証(CV)** と **リーク防止**。
> このリポジトリはその作法を手を動かして身につけるために作ってある。

## お題
会員サービスの **解約予測（二値分類, 評価指標 AUC）**。合成データに解約との相関を仕込み、
さらに現実っぽく **ノイズ・欠損・カテゴリ** を混ぜてある。

## カバーするスキル
| ファイル | スキル |
|---|---|
| `make_competition.py` | コンペ設計・正解の退避（擬似リーダーボード） |
| `eda.py` | 探索的データ分析・可視化 |
| `features.py` | 特徴量エンジニアリング・**リーク防止**（train で決め test に適用） |
| `cv.py` | **交差検証(StratifiedKFold)**・OOF 予測 |
| `models.py` | 複数モデル比較（線形 / RandomForest / HistGradientBoosting） |
| `ensemble.py` | **アンサンブル**（加重平均・スタッキング） |
| `submit.py` | submission.csv 作成・擬似 LB 採点 |

## セットアップ（Apple Silicon）
```bash
arch -arm64 python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## 実行順
```bash
python -m kaggle_solution.make_competition   # データ生成（最初に必須）
python -m kaggle_solution.eda                # 図を4枚保存
python -m kaggle_solution.features           # 特徴量の形を確認
python -m kaggle_solution.models             # 各モデルを CV 比較 → OOF 保存
python -m kaggle_solution.ensemble           # 合体でスコア改善
python -m kaggle_solution.submit             # submission.csv ＋ 擬似 LB
```

## テスト
```bash
pytest
```

## 生成物
- `data/train.csv` `test.csv` `test_answers.csv`（正解は退避）
- `outputs/figures/*.png`（EDA・分布・相関）
- `outputs/oof_preds.npz` `ensemble_preds.npz`（中間予測）
- `outputs/submission.csv`（Kaggle 形式の提出ファイル）

## 結果（合成データ）
- 各モデルの交差検証 AUC: ロジスティック回帰 **0.73** / RandomForest 0.71 / HistGradientBoosting 0.69。
- 擬似リーダーボード（退避した正解で採点）AUC **0.71**。
- OOF を使った加重平均／スタッキングで単体ベスト以上を確認。pytest **11件 全green**。

## 注意
合成データなので絶対スコアに意味はない。学ぶべきは **CV と LB が連動すること**
（手元の模試で良ければ本番でも良い ＝ 検証設計が正しい）と、**アンサンブルが単体を上回る**こと。

---
> 📝 学習目的の自己完結プロジェクトです（合成データで動く再実装）。AIコーディング支援を活用して実装し、設計・各処理を自分の言葉で説明できる状態にした上で公開しています。研究成果ではなく学習用です。
