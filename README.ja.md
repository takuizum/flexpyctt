# flexpyctt

[English](https://github.com/takuizum/flexpyctt/blob/main/README.md) | 日本語

推定済みの IRT モデルを使わない項目・テスト分析のライブラリです。ポリコリック相関、テストの次元数を調べる道具、
古典的項目分析、信頼性と条件付き測定標準誤差、観測得点による DIF の検出を提供します。依存は NumPy、SciPy、pandas だけです（JAX は不要）。

flexpyctt は、IRT モデルを推定する [flexpyirt](https://pypi.org/project/flexpyirt/) と対になるパッケージです。
flexpyirt をインストールすると flexpyctt も入ります。モデルを推定しない場合は flexpyctt だけをインストールできます。

- **R と数値照合済み**: 結果を lavaan、psych、ltm、polycor、EFAtools、EFA.dimensions、sirt、difR、csemTools、betafunctions、mirt、deltaPlotR、blox、coda、Bayesrel、Rcsdp、ordinal、MASS、VGAM と数値で比べています
  （[精度と検証](https://takuizum.github.io/flexpyirt/ja/accuracy/)）。
- **軽い**: コンパイルも 64 ビットの設定も要りません。

> 開発中（0.x）。1.0.0 までは公開 API が変わることがあります。

**ドキュメント: <https://takuizum.github.io/flexpyctt/ja/>**

## 機能

| 機能 | 内容 | 照合先 |
|---|---|---|
| ポリコリック相関 | `polychoric()`: 2 段階最尤法によるポリコリック・テトラコリック相関行列。欠測は利用可能なケースで扱う。lavaan と同じ 2 x 2 表のゼロセル補正。正定値でない行列の平滑化 | lavaan `lavCor`、psych |
| 平行分析 | `parallel_analysis()`: ポリコリックまたは Pearson 相関、PCA または SMC の固有値、並べ替えまたは正規乱数の参照データ、分位点または平均の規則 | EFAtools |
| MAP と EKC | `velicer_map()`（原法と改訂版）、`empirical_kaiser()` | psych、EFA.dimensions、EFAtools |
| 因子分析と Hull 法 | `efa()`（回転なしの ULS / ML）、`hull()` | psych、EFAtools |
| 比較データ法 | `comparison_data()`（Ruscio & Roche, 2012） | EFAtools |
| DETECT | `detect()`、`exploratory_detect()`（条件付き共分散、DETECT、ASSI、RATIO） | sirt |
| DIMTEST | `dimtest()`（ブートストラップによるバイアス補正） | シミュレーション |
| 古典的項目分析 | `score_responses()`（正答キーによる採点）、`item_analysis()`（困難度、項目–合計・項目–残りの相関: 点双列相関または双列・多分系列相関）、`coefficient_alpha()`（α / KR-20、標準化 α、Feldt の信頼区間、項目を除いたときの α）、`coefficient_omega()`（ω total。Pearson またはポリコリック相関）、`split_half()`（1 つの分け方での Spearman–Brown と Flanagan–Rulon の係数）、`guttman_lambda()`（Guttman の λ1〜λ6 と、折半係数の最大・最小・平均、psych の λ5′）、`tenberge_mu()`（ten Berge と Zegers の下界の系列 μ0 ≤ μ1 ≤ μ2 ≤ …。α と λ2 から始まる）、`greatest_lower_bound()`（信頼性の最大下界。半正定値計画を解き、数値誤差の証明された上限を返す）、`revelle_beta()`（Revelle の β: 項目数を問わない分け方での最悪の折半係数。24 項目までは厳密、それを超えると HC-SVD の探索）、`reliability_standard_errors()`（λ1、λ2、α、Spearman–Brown の係数と、項目ごとの項目–残り相関・項目を除いたときの α の、分布によらない標準誤差と Wald の信頼区間）、`bayesian_reliability()`（Pfadt et al., 2022 によるベイズ推定: α、λ2、λ6、ω の事後平均・信用区間・事後標本。共分散行列の逆ウィシャート事後分布と 1 因子モデルのサンプラーによる。R-hat と有効標本サイズ付き）、`distractor_analysis()`（得点群ごとの選択肢の統計量） | psych、ltm、polycor、blox、lavaan、van der Ark (2025) の R コード。`greatest_lower_bound()` は psych の `glb.algebraic()`（Rcsdp）と base R。`bayesian_reliability()` は Bayesrel、base R、coda、Pfadt et al. (2022) に印刷された数値 |
| 条件付き測定標準誤差 | `conditional_sem()`: 合計得点ごとの測定の標準誤差。Lord の二項誤差モデル、Keats の補正、得点群内の分散分析（Feldt・Steffen・Gupta）、Feldt–Qualls の部分テスト法、Mollenkopf の多項式平滑化、Thorndike の折半差得点法。Lord の複合二項（強真の得点）モデル。項目のブートストラップ（層の中での再抽出も可）。得点 ± z·CSEM の信頼帯。素点から尺度得点への変換を与えると、尺度得点の CSEM と信頼性（Brennan & Lee の二項法、Feldt–Qualls の近似法） | csemTools。Lord の $k$ は betafunctions。二項の尺度得点法は base R |
| 観測得点による DIF | `mantel_haenszel()`（χ²、共通オッズ比、ETS のデルタと A / B / C 分類）、`mantel()`（順序のある項目、Liu–Agresti のオッズ比）、`generalized_mantel_haenszel()`（多群、名義カテゴリ）、`logistic_dif()`（均一・不均一、Nagelkerke の ΔR²）、`ordinal_logistic_dif()`（その順序のある項目版。比例オッズモデル、Nagelkerke または McKelvey–Zavoina の ΔR²）、`standardization()`（STD P-DIF、標準化オッズ比）、`standardized_mean_difference()`（順序のある項目の SMD、Zwick–Thayer の標準誤差）、`sibtest()`（回帰補正つきの SIBTEST。2 値または順序のある項目）、`delta_plot()`（Angoff のデルタプロット。固定または正規近似のしきい値）。純化つき | difR、mirt、deltaPlotR、ordinal、MASS、VGAM、`mantelhaen.test` |

## インストール

Python 3.12 以上。

```bash
pip install flexpyctt  # または: uv add flexpyctt
```

## クイックスタート

1 列が 1 項目、1 行が 1 人の DataFrame（または配列）を渡します。反応は順序のあるカテゴリのコードで、欠測は NaN です。

```python
import numpy as np
import pandas as pd

from flexpyctt import empirical_kaiser, parallel_analysis, polychoric, velicer_map

# 相関のある 2 因子を測る 2 値項目 10 個をシミュレーションする。
rng = np.random.default_rng(1)
factors = rng.normal(size=(1000, 2))
factors[:, 1] = 0.3 * factors[:, 0] + np.sqrt(1 - 0.3**2) * factors[:, 1]
loadings = np.zeros((10, 2))
loadings[:5, 0] = loadings[5:, 1] = 0.75
latent = factors @ loadings.T + rng.normal(size=(1000, 10)) * np.sqrt(1 - 0.75**2)
df = pd.DataFrame(
    (latent > np.linspace(-0.8, 0.8, 10)).astype(int),
    columns=[f"q{j:02d}" for j in range(1, 11)],
)

pc = polychoric(df)  # すべて 2 値項目なのでテトラコリック相関
print(pc.correlation.round(2))

pa = parallel_analysis(df, rng=0)  # rng: シードまたは numpy.random.Generator
print(pa.n_factors, velicer_map(pc).n_factors, empirical_kaiser(pc).n_factors)
```

乱数を使う関数は `rng`（整数のシードまたは `numpy.random.Generator`）を受け取るので、結果を再現できます。

各関数の詳細は[ユーザーガイド](https://takuizum.github.io/flexpyctt/ja/guide/)と
[API リファレンス](https://takuizum.github.io/flexpyctt/ja/reference/)を参照してください。

## ライセンス

MIT
