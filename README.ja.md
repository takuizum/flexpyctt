# flexpyctt

[English](https://github.com/takuizum/flexpyctt/blob/main/README.md) | 日本語

推定済みの IRT モデルを使わない項目・テスト分析のライブラリである。ポリコリック相関、テストの次元数を調べる道具、
古典的項目分析、信頼性と条件付き測定標準誤差、観測得点による DIF の検出を提供する。依存は NumPy、SciPy、pandas だけである（JAX は不要）。

flexpyctt は、IRT モデルを推定する [flexpyirt](https://pypi.org/project/flexpyirt/) と対になるパッケージである。
flexpyirt をインストールすると flexpyctt も入る。モデルを推定しない場合は flexpyctt だけをインストールすればよい。

- **R と数値照合済み**: 結果を lavaan、psych、ltm、polycor、EFAtools、GPArotation、EFA.dimensions、sirt、difR、csemTools、betafunctions、mirt、deltaPlotR、blox、coda、Bayesrel、Rcsdp、ordinal、MASS、VGAM と数値で比べています
  （[精度と検証](https://takuizum.github.io/flexpyirt/ja/accuracy/)）。
- **軽い**: コンパイルも 64 ビットの設定も要らない。

> 開発中（0.x）。1.0.0 までは公開 API が変わることがある。

**ドキュメント: <https://takuizum.github.io/flexpyctt/ja/>**

## インストール

Python 3.12 以上。

```bash
pip install flexpyctt  # または: uv add flexpyctt
```

## クイックスタート

1 列が 1 項目、1 行が 1 人の DataFrame（または配列）を渡す。反応は順序のあるカテゴリのコードで、欠測は NaN である。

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

乱数を使う関数は `rng`（整数のシードまたは `numpy.random.Generator`）を受け取るので、結果を再現できる。

## 機能

| 分野 | 関数 |
|---|---|
| 相関 | `polychoric()`（ポリコリック・テトラコリック相関） |
| 次元数 | `parallel_analysis()`、`velicer_map()`、`empirical_kaiser()`、`efa()`、`factor_rotation()`、`schmid_leiman()`、`hull()`、`comparison_data()`、`detect()`、`exploratory_detect()`、`dimtest()` |
| 古典的項目分析 | `score_responses()`、`item_analysis()`、`coefficient_alpha()`、`coefficient_omega()`、`distractor_analysis()` |
| 信頼性 | `split_half()`、`guttman_lambda()`、`ten_berge_mu()`、`greatest_lower_bound()`、`revelle_beta()`、`reliability_standard_errors()`、`bayesian_reliability()`、`hierarchical_omega()` |
| 条件付き測定標準誤差 | `conditional_sem()`（二項、分散分析、部分テスト、平滑化、複合二項、ブートストラップによる推定。尺度得点） |
| 観測得点による DIF | `mantel_haenszel()`、`mantel()`、`generalized_mantel_haenszel()`、`logistic_dif()`、`ordinal_logistic_dif()`、`standardization_dif()`、`standardized_mean_difference()`、`sibtest()`、`delta_plot()` |

各関数が何を計算するかと、照合している R パッケージは [機能一覧](https://takuizum.github.io/flexpyctt/ja/features/) にある。

## ドキュメント

- [ユーザーガイド](https://takuizum.github.io/flexpyctt/ja/guide/) — シミュレーションしたデータで、各関数の使い方と結果の読み方を説明する
- [機能一覧](https://takuizum.github.io/flexpyctt/ja/features/) — 各関数が何を計算するかと、照合している R パッケージ
- [API リファレンス](https://takuizum.github.io/flexpyctt/ja/reference/) — すべての公開名の引数、結果、例外と警告

## ライセンス

MIT
