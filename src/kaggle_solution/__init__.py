"""kaggle-competition-solution: Kaggle テーブルコンペ「攻略の型」を自己完結で再現する道場。

実際の Kaggle データや鍵は使わず、Playground 風の「合成コンペ」を自分で作り、
コンペで勝つために必要な一連の流れを素の pandas / numpy / scikit-learn だけで体験する。

- make_competition.py : Playground 風の train/test を生成（正解は退避＝擬似リーダーボード採点用）
- eda.py              : 探索的データ分析（分布・欠損・相関・ターゲットとの関係を図に）
- features.py         : 特徴量エンジニアリング（欠損補完・エンコード・集約・交互作用、train/test 同変換）
- cv.py               : 交差検証の設計（StratifiedKFold）と OOF 予測づくり
- models.py           : 複数モデルを CV で比較（線形 / RandomForest / HistGradientBoosting）
- ensemble.py         : OOF を使った加重平均・スタッキングでスコア改善
- submit.py           : submission.csv を書き出し、退避した正解で擬似 LB スコアを表示

コンペで一番大事なのは「強いモデル」より「正しい検証（CV）」と「リーク防止」。
このパッケージはその作法を、手を動かして身につけるために作ってある。
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.1.0"
