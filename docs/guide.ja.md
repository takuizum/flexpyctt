# ユーザーガイド

[English](guide.md) | 日本語

flexpyctt は、推定済みの IRT モデルを使わない項目・テスト分析のパッケージである。このガイドでは、シミュレーションした
データを使って、各関数の使い方と結果の読み方を順に説明する。引数と戻り値の一覧は [API リファレンス](reference.ja.md) に
ある。IRT モデルの推定と、推定済みのモデルを使う分析（局所依存、モデルに基づく平行分析、次元性のレポートなど）は
[flexpyirt](https://takuizum.github.io/flexpyirt/ja/) で行う。

このページのコードは、上から順に 1 つのスクリプトとして動く。後の節は、前の節のデータと import を使う。

1. [準備](#1-準備)
2. [ポリコリック相関](#2-ポリコリック相関)
3. [次元数](#3-次元数)
4. [DETECT と DIMTEST](#4-detect-と-dimtest)
5. [古典的項目分析](#5-古典的項目分析)
6. [信頼性の下界と条件付き測定標準誤差](#6-信頼性の下界と条件付き測定標準誤差)
7. [観測得点による DIF](#7-観測得点による-dif)
8. [エラーと警告](#8-エラーと警告)

## 1. 準備

データは、1 行が回答者 1 人、1 列が 1 項目の DataFrame（または配列）で渡す。反応は順序のあるカテゴリのコードで、欠測は
NaN とする。乱数を使う関数は `rng`（整数のシードまたは `numpy.random.Generator`）を受け取るので、結果は再現できる。
JAX は使わず、64 ビットの設定も要らない。

以下の節では、1 つの因子を測る 2 値項目 12 個に 1500 人が回答したデータを使う。

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
items = [f"q{j:02d}" for j in range(1, 13)]
theta = rng.normal(size=1500)
slopes = rng.uniform(0.8, 1.8, size=12)
difficulties = np.linspace(-1.5, 1.5, 12)
prob = 1 / (1 + np.exp(-slopes * (theta[:, None] - difficulties)))
df = pd.DataFrame((rng.random((1500, 12)) < prob).astype(int), columns=items)
print(df.head())
```

## 2. ポリコリック相関

`flexpyctt.polychoric(data)` は順序反応のポリコリック相関行列（2 値項目ではテトラコリック相関）を推定する。固有値に
基づく次元性の確認で入力として使うのが一般的である。two-step の最尤法（Olsson, 1979）で、各項目の周辺比率から閾値を
求め、そのうえで項目のペアごとに相関を 1 つずつ求める。

```python
from flexpyctt import polychoric

pc = polychoric(df)
print(pc.correlation.iloc[:4, :4].round(3))
print(pc.thresholds[items[0]].round(3))
print(pc.n_obs.iloc[:2, :2])
```

- 回答は順序のある符号であればどんな番号付けでもよい（`1..5`、`0, 10, 20` など）。意味を持つのは順序だけである。
  欠測（NaN）は利用可能なケースで扱う。閾値は項目へのすべての回答から、各ペアは両方に回答した回答者から求める。
- 空のセルがちょうど 1 つの 2 x 2 表では、尤度は $|\rho| = 1$ で最大になる。既定では lavaan と同じく、周辺を
  変えないように空のセルを含む対角へ 0.5 を移す（`zero_cell_correction=0` で無効）。それでも $|\rho| \to 1$ で最大になる
  ペアは `HeywoodWarning` を出し、`pc.at_boundary` に示す。
- ペアごとの推定値を並べた行列は正定値とは限らない。その場合は平滑化し（psych の `cor.smooth` と同じ規則）、
  `NotPositiveDefiniteWarning` を出す。`pc.unsmoothed_correlation` にはペアごとの推定値がそのまま残る。
- `flexpyirt.polychoric()` は同じ推定量の JAX による実装で、引数と結果は同じである。2 つは $10^{-9}$ 程度で一致する。

## 3. 次元数

1 次元モデルを当てはめる前に、回答がいくつの次元を支持するかを確かめておくとよい。以下の手法はいずれも
偏りが知られた診断なので、いくつかを合わせて見る。

```python
from flexpyctt import efa, empirical_kaiser, hull, parallel_analysis, velicer_map

pa = parallel_analysis(df, rng=0, n_replications=20)
print(pa.n_factors, pa.observed[:3].round(3), pa.reference[:3].round(3))
print(velicer_map(pc).n_factors, empirical_kaiser(pc).n_factors)
print(hull(pc, rng=4).n_factors)
print(efa(pc, n_factors=1).loadings.head(3).round(3))
```

- `parallel_analysis()`（Horn, 1965）は、ポリコリック相関行列の固有値のうち、共通因子をもたない参照データの固有値の
  95 パーセンタイルを上回るものを先頭から数える。既定の参照データは各項目の回答を独立に並べ替えたもので、項目の
  周辺分布を保つ。`reference="normal"` で正規データ、`eigen_type="smc"` で縮約行列を使う。結果は `rng` によって
  変わるので、最終的な分析では反復を増やす（既定は 100）。
- `velicer_map()` は $m$ 個の主成分を除いたあとの平均偏相関を最小にする。既定は 4 乗を使う改訂版
  （`power=2` で元の版）。
- `hull()` は 0, 1, …, $J$ 因子の因子モデル（`efa()`、ULS または ML）を当てはめ、使う自由度に比べて因子を増やしても
  適合度がほとんど上がらなくなる直前の数を選ぶ（Lorenzo-Seva, Timmerman & Kiers, 2011）。項目が 6 つ以上必要。
- `comparison_data()`（Ruscio & Roche, 2012）は、観測された相関と項目の分布を再現する 1, 2, … 因子の母集団を
  生成し、その母集団からの標本の固有値が観測固有値に近づく限り因子を加える。
- `empirical_kaiser()` は各固有値を標本サイズに応じた参照値と比べる（Braeken & van Assen, 2017）。
- これらは次元の数を数えるもので、1 次元 IRT モデルが当てはまるかを検定するものではない。それには、
  flexpyirt でモデルを推定し、局所依存の統計量、`FitResult.m2()`、`FitResult.item_fit()` を使う
  （[flexpyirt のユーザーガイド](https://takuizum.github.io/flexpyirt/ja/guide/)）。

### 回転した負荷量

複数因子の回転しない解は読みにくい。第 1 因子がすべての項目に共通するものを取り、残りは対比になる。回転は、同じ解を
適合を変えずに単純構造（各項目が少数の因子にだけ負荷する形）へ向ける。ここでのデータは連続の 9 項目で、3 項目ずつの
3 つの群に分かれ、全体に一般因子がある。

```python
from flexpyctt import factor_rotation

scale_rng = np.random.default_rng(7)
general = scale_rng.normal(size=(1000, 1))
group = np.repeat(scale_rng.normal(size=(1000, 3)), 3, axis=1)
noise = scale_rng.normal(size=(1000, 9))
scale = pd.DataFrame(
    0.6 * general + 0.5 * group + 0.6 * noise, columns=[f"s{j}" for j in range(1, 10)]
)

solution = efa(scale.corr(), n_factors=3, rotation="oblimin")
print(solution.loadings.round(2))
print(solution.factor_correlations.round(2))
unrotated = efa(scale.corr(), n_factors=3)
varimax = factor_rotation(unrotated.loadings, method="varimax")
print(varimax.loadings.round(2).head(3), varimax.converged)
```

- `efa(..., rotation=...)` で解を回転する。`rotation` を与えなければ回転しない解になる。`"oblimin"` では、項目の
  3 つの群が因子 1 つずつに分かれる。`s1`〜`s3` は 1 つの因子に 0.75〜0.80 で負荷し、ほかの因子への負荷は絶対値で
  0.07 以下である。
- 斜交回転（`"oblimin"`、`"geomin"`、`"promax"`）は因子間の相関を許す。このとき `loadings` はパターン（項目の中での
  因子の重み）、`factor_correlations` は因子間相関（ここでは約 0.55。一般因子が現れている）、`structure` は項目と
  因子の相関である。直交回転（`"varimax"`、`"quartimax"`）は因子を無相関のままにするので、項目に共通するものは
  負荷量に入るしかない。varimax では `s1` は自分の因子に 0.73、ほかの 2 つに約 0.2 で負荷する。
- `factor_rotation()` は任意の負荷行列を回転し、方法ごとのオプション（oblimin の `gamma`、geomin の `epsilon`、
  promax の `power`）をもつ。回転の基準には局所解が複数あることがあり、geomin や因子の多いときに起こりやすい。
  `n_starts=20, rng=0` とすると乱数の出発点も試し、いちばんよい解を残す。`converged` を確かめる。
- Kaiser の正規化は、どの方法でも既定では行わない（`normalize=True` で行う）。これは GPArotation の既定と同じだが、
  `stats::varimax()` や、varimax と promax での psych の `fa()` の既定とは違う。因子の順序と符号は約束で決めて
  ある（負荷量の二乗和の大きい順、和が非負）ので、ほかのソフトウェアとは因子を対応させてから比べる。

## 4. DETECT と DIMTEST

DETECT（Zhang & Stout, 1999）は、総得点（または残りの得点）が同じ回答者の中での項目ペアの共分散を見る。本質的に
一次元なら、この条件付き共分散は 0 に近い。複数の次元があると、項目のクラスタ内では正、クラスタ間では負になる。

```python
from flexpyctt import detect, dimtest, exploratory_detect

halves = {item: ("A" if i < len(items) // 2 else "B") for i, item in enumerate(items)}
print(detect(df, halves).indices.round(3))
explore = exploratory_detect(df, max_clusters=3, rng=3)
print(explore.table.round(3))
test = dimtest(df, rng=5)
print(test.assessment_items, round(test.statistic, 3), round(test.p_value, 3))
```

- `detect()` は与えた分割を評価する（確認的 DETECT）。`exploratory_detect()` は回答者の半分で分割を探し、両方の
  半分で報告する。前半のノイズにしか合わない分割は、検証用の DETECT が小さくなって分かる。
- よく使われる読み方: DETECT が 0.2 未満なら本質的に一次元、0.2〜0.4 で弱い、0.4〜1 で中程度、1 を超えると強い
  多次元性。ASSI が 0.25、RATIO が 0.36 を超えると、ほぼ単純構造であることを示す。1 次元のデータでは、この例の
  ように、どの分割でも DETECT は 0 に近いか負になる。
- DETECT には欠測のないデータが要る。flexpyirt の `dimensionality()` は一次元性の確認の 1 つとして、探索的 DETECT（検証用の
  半分）を含める。
- `dimtest()`（Stout, 1987; Stout, Froelich & Gao, 2001）は同じ考え方を 2 値項目の検定にしたもので、回答者の
  3 分の 1 で検定用の部分テストを選び、残りで検定する。保守的なので、小さい $p$ は第 2 の次元の強い証拠だが、大きい
  $p$ は一次元性の弱い証拠にとどまる。

## 5. 古典的項目分析

IRT モデルを当てはめる前に（または当てはめずに）、古典的な項目統計量で問題のある項目を探せる。

```python
from flexpyctt import (
    coefficient_alpha,
    coefficient_omega,
    distractor_analysis,
    item_analysis,
    score_responses,
)

# 多肢選択の生の回答: 正答は "B"、誤答は A・C・D に散らばる。
choice_rng = np.random.default_rng(20)
wrong = choice_rng.choice(np.array(["A", "C", "D"]), size=df.shape)
raw = pd.DataFrame(np.where(df.to_numpy() == 1, "B", wrong), columns=items)
key = {item: "B" for item in items}

scores = score_responses(raw, key=key)
print(item_analysis(scores).round(3).head())
alpha = coefficient_alpha(scores)
print(round(alpha.alpha, 3), np.round(alpha.confidence_interval, 3))
print(alpha.summary(digits=3))
print(round(coefficient_omega(scores, correlation="polychoric").omega, 3))
options = distractor_analysis(raw, key=key)
print(options[options["item"] == items[0]].round(3))
```

- `score_responses()` は選んだ選択肢を 0 / 1 の得点にする。選択肢は `==` で比べるので、キーはデータと同じ
  コードと型で書く（`1` と `"1"` は一致しない。誰も選んでいない正答選択肢があると警告が出る）。無回答は 0 点、
  `missing="keep"` なら NaN のまま。
- `item_analysis()` は項目ごとに 1 行を返す。`difficulty`（平均を最大得点で割ったもの。0 / 1 項目では正答率）、
  `item_total` と `item_rest`（合計得点との相関と、その項目を除いた合計との相関。0 / 1 項目では点双列相関）、
  `alpha_if_deleted`。見るのは `item_rest` のほう。`item_total` は項目自身を含むので、項目数が少ないと大きく出る。
  `correlation="polyserial"` にすると、2 段階推定による多分系列相関（0 / 1 項目では双列相関）を返す。
- `coefficient_alpha()` は 0 / 1 項目では KR-20 になる。標準化 α、Feldt の信頼区間、各項目を除いたときの α
  （`alpha.if_deleted`）も返す。
- どの結果オブジェクトも、そのまま表示できる。`print(alpha)` は 1 行の説明を、`alpha.summary()` は単一の値と
  それに続く表を、小数 `digits` 桁で返す。属性には同じ数値が丸めずに入っている。
- `coefficient_omega()` は項目間相関に 1 因子モデルを（ULS で）当てはめ、ω total を返す。
  psych の `omega()` と同じく、負の負荷量の項目は反転する（警告を出し、`reversed_items` に挙げる）。報告する合計が
  採点したままの項目を使うなら、その項目は自分で逆転採点しておく。
  `correlation="polychoric"` では、観測された合計得点ではなく、カテゴリの背後にある潜在反応についての値になる。
- 欠測（NaN）は既定ではペアワイズに使う。共分散・相関のそれぞれを、両方の項目に答えた回答者から計算する。
  `missing="listwise"` なら欠測のない行だけを使う。
- `distractor_analysis()` は項目と選択肢の組ごとに 1 行を返す。うまく働いている誤答選択肢は、得点の高い群ほど
  選ばれにくく（`proportion_group_1` が得点の最も低い 3 分の 1）、残りの項目の合計との点双列相関
  （`point_biserial`）が負になる。正答はその逆になるはず。この例では誤答を無作為に選ばせたので、同じ項目の誤答
  選択肢どうしは似た値になる。

## 6. 信頼性の下界と条件付き測定標準誤差

α は合計得点の信頼性に対するいくつかの下界の 1 つである。また、測定標準誤差を 1 つの値で表すと、誤差が得点によって
違うことが見えなくなる。

### 折半係数と下界

```python
from flexpyctt import (
    greatest_lower_bound,
    guttman_lambda,
    revelle_beta,
    split_half,
    ten_berge_mu,
)

half = split_half(df)
print(round(half.correlation, 3), round(half.spearman_brown, 3), round(half.guttman, 3))
bounds = guttman_lambda(df)
print(bounds.lambdas.round(3))
print(round(bounds.min_split_half, 3), round(bounds.mean_split_half, 3), bounds.max_split)
series = ten_berge_mu(df)
print(series.mu.round(3))
greatest = greatest_lower_bound(df)
print(round(greatest.glb, 3), greatest.converged, greatest.gap < 1e-10)
print(greatest.unique_variances.round(3).head(3))
worst = revelle_beta(df)
print(round(worst.beta, 3), worst.split, worst.exhaustive)
```

- `split_half()` は項目を 2 つに分け（既定は奇数番目と偶数番目。`first_half` でほかの分け方を指定できる）、半分ずつの
  得点の相関、Spearman–Brown の係数、Flanagan–Rulon / Guttman の係数を返す。最後の係数は 2 つの半分の分散が等しい
  ことを仮定しない。値は分け方によって変わる。
- `guttman_lambda()` は Guttman の 6 つの下界を返す。`lambda3` は α 係数で、`lambda2` はそれを下回らない。`lambda4` は
  半分ずつへのすべての分け方での折半係数の最大（ここでは α の 0.761 に対して 0.786）で、その分け方が `max_split` に
  入る。最大の分け方は標本の偶然に乗るので、項目が多く回答者が少ないと信頼性を過大に推定することがある。
  `mean_split_half`、`min_split_half` と並べて読む。20 項目を超えると分け方を無作為に選び（`rng`）、`exhaustive` が
  `False` になる。`lambda5_prime` は psych が `lambda5` の隣に返す係数で、下界ではなく、信頼性を超えることがある。
- `ten_berge_mu()` は ten Berge と Zegers の下界の系列を返す。`mu0` は α、`mu1` は `lambda2` で、その先は共分散の
  より高いべき乗を使い、前の段を下回らない。ここでは 0.761、0.763、0.764、0.764 で、`mu2` より先は小数第 3 位が
  動かない。たいていこうなる。
- `greatest_lower_bound()` は最大下界（glb）を返す。誤差が互いに無相関であることだけを仮定したときに、共分散行列と
  両立する最小の信頼性である。真の得点の共分散行列が半正定値のままでいられる最大の誤差分散
  （`unique_variances`）を探す。共分散行列だけから計算する下界はこれを超えないので、下界は
  α ≤ `lambda2` ≤ `mu2` ≤ … ≤ glb の順に並び、`lambda4`、`lambda5`、`lambda6` も glb を超えない。ここでは 0.761、
  0.763、0.764 で、glb は 0.791 である（`lambda4` は 0.786）。`gap` は値の数値誤差の証明された上限で、`converged` は
  それが許容誤差を下回ったかどうかを示す。glb は注意して読む。標本の glb は母集団の glb を過大に推定し、項目が
  多く回答者が少ないほどその程度が大きい。このデータの最初の 100 人だけだと 0.846 になる。回答者数が項目数以下なら
  1 になる。
- `revelle_beta()` は Revelle の β、すなわち最悪の折半係数を返す。項目を 2 つの集合（項目数は問わない）に分ける
  すべての分け方のなかで、集合間の相関の絶対値の平均が最小のものを、相関行列の全要素の絶対値の平均で割った値で
  ある。α と並べて読む。すべての項目の相関が等しければ β は標準化 α に等しい。β が α をはっきり下回るなら、合計
  得点が 1 つの一般因子で説明される度合いは α が示すより低く、`split` を見れば項目がどこで分かれるかがわかる。
  ここでは α の 0.761 に対して β は 0.609 で、最悪の分け方は `q12` とほかの 11 項目である。2 つのクラスタがある
  のではなく、ほかとの関連が弱い項目が 1 つある。β は `guttman_lambda()` の `min_split_half` ではない。そちらは
  項目数の等しい半分ずつだけを調べ、共分散行列を使う。β は相関行列を使うので標準化した項目についての値であり、
  相関の絶対値をとるので逆転項目を採点し直さなくてよい。24 項目まではすべての分け方を調べるので β は厳密である
  （`exhaustive` が `True`）。それを超えると Bauer (2026) の HC-SVD の探索を使い、値は β の上界になる（たいていは
  β に等しいか近い）。

### 階層的オメガ

α や上の下界は、合計得点がどれだけ信頼できるかを表すが、それが 1 つのものを測っているかは表さない。項目が群を
作っていると、信頼できる分散の一部は群因子のものになる。階層的オメガはこの 2 つを分ける。

```python
from flexpyctt import hierarchical_omega, schmid_leiman

hier = hierarchical_omega(scale, n_factors=3)
print(round(hier.omega_hierarchical, 3), round(hier.omega_total, 3))
print(round(coefficient_alpha(scale).alpha, 3), round(hier.explained_common_variance, 3))
print(hier.table.round(2).head(4))
print(hier.group.round(3))
transformed = schmid_leiman(solution.loadings, factor_correlations=solution.factor_correlations)
print(transformed.second_order_loadings.round(3))
```

- `hierarchical_omega()` は、`n_factors` 個の因子を当てはめて斜交回転し、因子間相関に一般因子を 1 つ当てはめる。
  そして Schmid–Leiman 変換で、各項目に、一般因子への負荷量（`general`）と、一般因子とも互いにも無相関な群因子への
  負荷量を与える（`table`）。
- `omega_total` は、合計得点の分散のうち、すべての共通因子による割合で、因子モデルのもとでの合計得点の信頼性に
  あたる。`omega_hierarchical` は、一般因子だけによる割合である。ここでは 0.910 と 0.712 で、α は 0.862 である。
  合計得点は信頼でき、分散の約 71% は 9 項目すべてに共通するものから来て、約 20% は 3 つの群の信頼できる分散である。
  α はどちらの代わりにもならない。下界なので信頼性より小さく、群因子も数えるので $\omega_h$ より大きい。
- `explained_common_variance`（0.549）は、項目の共通分散のうち一般因子の割合である。`group` は、群因子ごとの項目に
  ついて同じ係数を示す。3 項目の下位尺度の `omega_total` は約 0.83 で、そのうち 0.46 が一般因子、0.37 がその
  群因子による。
- $\omega_h$ が高ければ、合計得点 1 つで報告することが支持される。$\omega_h$ が低く $\omega_t$ が高ければ、情報の
  多くは下位尺度の得点にある。$\omega_h$ は信頼性の下界ではない。また、係数は因子の数と回転によって変わる。因子の
  数は 3 節の道具で決め、別の回転（`rotation="geomin"`）や複数の出発点（`n_starts`）でも結論が変わらないかを見る。
- 群因子が 3 つ以上あれば一般因子が識別される。2 つのときは、2 次の負荷量を等しくおいたことを警告で知らせる。
  1 つのときは、`omega_total` は `coefficient_omega()` になる。一般因子への負荷量が負の項目は、和の中で反転し、
  `reversed_items` に挙げる。順序尺度や 0 / 1 の項目では、`correlation="polychoric"` でポリコリック相関行列を使う。
  このときの係数は、背後にある連続の項目についてのものである。
- `schmid_leiman()` は変換だけを行う。任意の斜交解のパターンと因子間相関を与える。`second_order_loadings` は、
  3 つの因子の一般因子への負荷量である（ここではそれぞれ約 0.74）。

### 標準誤差とベイズ推定

```python
from flexpyctt import bayesian_reliability, reliability_standard_errors

errors = reliability_standard_errors(df)
print(errors.table.round(3))
print(errors.item_rest.round(3).tail(2))
posterior = bayesian_reliability(df, rng=1)
print(posterior.table.round(3))
print(round(posterior.probability("alpha", lower=0.75), 3))
```

- `reliability_standard_errors()` は、`lambda1`、`lambda2`、α、その分け方での Spearman–Brown の係数（`table`）と、
  項目ごとの項目–残り相関（`item_rest`）、その項目を除いたときの α（`alpha_if_deleted`）に、標準誤差と信頼区間を
  付ける。ここでは α は 0.761、標準誤差は 0.009、95% 区間は 0.744 から 0.777 である。1,500 人の別の標本なら α は
  ふつう 0.01 ほど違うので、2 つの版の α の小数第 3 位の違いには意味がない。`q12` の項目–残り相関 0.313 の区間は
  0.270 から 0.356 である。この標準誤差（van der Ark, 2025）は、回答者が無作為標本であることだけを仮定する。
  得点の正規性も、`coefficient_alpha()` の Feldt の区間（ここでは 0.742 から 0.778）の背後にある分散分析モデルも
  仮定しない。区間は推定値 ± $z$ × 標準誤差で、標本が大きいときに正確である。回答者が 100 人ほどのときや係数が
  1 に近いときは、被覆率が名目の水準に届かない。区間は 1 で切らない。完全な行だけを使う。`lambda4`、`lambda5`、
  `lambda6`、β には標準誤差が付かない。どれもデータについての最大や最小（最良の分け方、共分散の最も大きい項目、
  最悪の分け方）をとるので、この方法が使えない。
- `bayesian_reliability()` は、α、`lambda2`、ω（指定すれば `lambda6` も）をベイズ推定する（Pfadt et al., 2022）。
  各係数の事後分布から標本を引き、`table` にその平均、中央値、標準偏差、信用区間をまとめる。ここでは α の事後平均は
  0.760、95% 区間は 0.742 から 0.777 である。`reliability_standard_errors()` の Wald の区間は 0.744 から 0.777、
  Feldt の区間は 0.742 から 0.778 で、回答者が 1,500 人いれば 3 つはほぼ一致する。ただし意味は同じではない。
  信頼区間は、標本を繰り返しとったときの手続きの性質を述べる。信用区間は、このデータ、モデル、事前分布のもとで、
  係数が 95% の確率でどこにあるかを述べる。そのため、標本から直接の問いに答えられる。
  `probability("alpha", lower=0.75)` は 0.867 で、α が 0.75 を超える事後確率である。その代わりにモデルが要る。
  項目得点は多変量正規分布に従うとする（ここで使っている 0 / 1 項目はそうではない。Wald の区間は分布を
  仮定しない）。事前分布は弱いが、回答者が少ないと推定値を少し下げる。既定の区間は最高事後密度区間で、標本の 95% を
  含む最も短い区間である。`interval="equal_tailed"` は両側から 2.5% ずつ除く。数値は乱数による標本から求めるので、
  再現するには `rng` を固定する。区間の端の小数第 3 位はシードによって動く。`diagnostics` も見ること。`rhat` が
  1 に近ければ連鎖どうしが一致しており、`mcse` は平均のモンテカルロ誤差である。ここでの ω は、採点したままの
  項目についての 1 因子モデルの ω であり、標準化した項目についての `coefficient_omega()` の ω とは別の量である。
  完全な行だけを使う。

### 条件付き測定標準誤差

```python
from flexpyctt import conditional_sem

csem = conditional_sem(df, method="keats", confidence_level=0.95)
print(csem.table.round(3))
print(round(csem.sem, 3), round(csem.reliability, 3))

strong = conditional_sem(df, method="compound_binomial")
boot = conditional_sem(df, method="bootstrap", n_replications=500, rng=1)
print(round(strong.lord_k, 3), round(strong.sem, 3), round(boot.sem, 3))

conversion = [round(20 + 40 * (x / 12) ** 0.5) for x in range(13)]
scaled = conditional_sem(df, scale=conversion)
print(scaled.table.round(3))
print(round(scaled.scale_sem, 3), round(scaled.scale_reliability, 3))
```

- `conditional_sem()` は合計得点ごとの測定標準誤差を返す。`"lord"`（既定）は 0 / 1 項目の二項誤差。`"keats"` は
  その平均が信頼性係数（`reliability` を与えなければ α）と合うように尺度を直す。`"anova"`、`"feldt_qualls"`、
  `"mollenkopf"`、`"thorndike"` は項目間、またはテストの部分（`parts`）の間の分散から求め、順序のある項目にも使える。
  誤差は尺度の中央で最も大きく、0 / 1 項目では両端の得点で 0 になる。
- `confidence_level` を与えると、得点 ± $z$ × CSEM の `lower` と `upper` が加わる。帯は尺度の端で打ち切らない。
  `csem.sem` は、条件付きの値を平均した全体の測定標準誤差。
- `"compound_binomial"` は Lord の強真の得点モデル。項目の困難度が違ってよく、そのぶん誤差は二項誤差の
  $1-2k/J$ 倍に小さくなる（`lord_k` が $k$）。`"bootstrap"` は項目を `n_replications` 回再抽出し、各回答者の合計得点の
  分散をとる。`strata` を与えると項目の集合（内容領域、項目形式）の中で再抽出し、`rng` で結果を再現できる。
  0 / 1 項目で層がなければ `"lord"` と同じ量を推定するので、使いどころは層があるときと順序のある項目である。
- `scale` に素点から尺度得点への変換を与えると、表に `scale` と `scale_csem` が加わり、尺度得点についての
  `scale_sem` と `scale_reliability` が得られる。`"lord"` では素点の二項分布を変換で写す
  （`scale_method="binomial"`）。ほかの方法では、素点の CSEM に、前後 `half_width` 点にわたる変換の傾きを掛ける
  （`scale_method="slope"`）。変換が急なところでは尺度得点の精度が下がる。変換を丸めたことによる誤差は
  `"binomial"` にだけ表れる。

## 7. 観測得点による DIF

flexpyctt は IRT モデルを推定せずに DIF のある項目を探せる。回答者を合計得点（または `anchor_items` の合計、外部の
`matching` 変数）でそろえ、得点ごとに群を比べる。`mantel_haenszel()` は Mantel–Haenszel の $\chi^2$、共通オッズ比
$\hat\alpha_{MH}$、ETS のデルタ $\Delta_{MH}=-2.35\ln\hat\alpha_{MH}$ と ETS の A / B / C 分類を、`logistic_dif()` は
入れ子のロジスティック回帰で均一・不均一 DIF を検定し、Nagelkerke の $\Delta R^2$ を返す。`mantel()`（順序のある
多値項目）と `generalized_mantel_haenszel()`（複数の焦点群、順序のないカテゴリ）も同じ引数をとる。`purify=True`
では、検出された項目をマッチング得点から外し、検出される項目の組が繰り返すまで検定をやり直す。

```python
from flexpyctt import logistic_dif, mantel_haenszel

# 2 値項目 20 個。焦点群は平均が低く、項目 q03 と q07 は焦点群にとって難しい（均一 DIF）。
dif_rng = np.random.default_rng(7)
dif_theta = np.concatenate([dif_rng.normal(0.0, 1.0, 1200), dif_rng.normal(-0.5, 1.0, 800)])
dif_group = np.repeat(["ref", "focal"], [1200, 800])
dif_shift = np.where(dif_group[:, None] == "focal", np.isin(np.arange(20), [2, 6]) * 0.8, 0.0)
dif_prob = 1 / (1 + np.exp(-1.2 * (dif_theta[:, None] - np.linspace(-1.5, 1.5, 20) - dif_shift)))
dif_df = pd.DataFrame(
    (dif_rng.random((2000, 20)) < dif_prob).astype(int),
    columns=[f"q{j:02d}" for j in range(1, 21)],
)

mh = mantel_haenszel(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(mh.table[["item", "chi2", "delta", "ets_class", "adj_p", "flagged"]].round(3).head(8))
print(mh.flagged_items, mh.n_iter, mh.converged)
lr = logistic_dif(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(lr.table.loc[lr.table["flagged"], ["item", "chi2", "delta_r2", "jodoin_gierl_class"]])
```

- $\Delta_{MH}<0$ は、同じ合計得点で項目が焦点群にとって難しいことを表す。C 分類（ここでは q03 と q07）には
  $|\Delta_{MH}|\ge1.5$ かつ 1 より有意に大きいことが要る。A 分類は $|\Delta_{MH}|<1$ または有意でないこと。
  `classification="effect_size"` は閾値だけを使う。
- 観測した合計得点でそろえるので、群の能力差が大きく項目が少ないと、DIF のない項目が検出されることがある（ここでは
  q17。効果量は無視できる大きさ）。p 値だけでなく効果量も見る。
- マッチングに使う項目は欠測がないこと。欠測のある行は先に除く。

順序のあるカテゴリが 3 つ以上の項目には、`ordinal_logistic_dif()` が `logistic_dif()` と同じことを、
ロジスティック回帰の代わりに比例オッズモデルで行う。引数も返す列も同じである。

```python
from flexpyctt import ordinal_logistic_dif

# 12 items scored 0-3; item r05 is harder for the focal group at every step (uniform DIF).
ord_rng = np.random.default_rng(11)
ord_group = np.repeat(["ref", "focal"], [900, 600])
ord_theta = ord_rng.normal(np.where(ord_group == "focal", -0.3, 0.0), 1.0)
ord_shift = np.where(ord_group[:, None] == "focal", (np.arange(12) == 4) * 0.7, 0.0)
ord_eta = 1.3 * (ord_theta[:, None] - np.linspace(-1.0, 1.0, 12) - ord_shift)
ord_u = ord_rng.random((1500, 12))
ord_df = pd.DataFrame(
    sum((ord_u < 1 / (1 + np.exp(cut - ord_eta))).astype(int) for cut in (-1.2, 0.0, 1.2)),
    columns=[f"r{j:02d}" for j in range(1, 13)],
)

olr = ordinal_logistic_dif(ord_df, group=ord_group, focal="focal", purify=True, p_adjust="holm")
print(olr.table.loc[olr.table["flagged"], ["item", "chi2", "df", "delta_r2", "adj_p"]].round(4))
uni = ordinal_logistic_dif(
    ord_df, group=ord_group, focal="focal", kind="uniform", purify=True, p_adjust="holm"
)
print(uni.table.loc[uni.table["flagged"], ["item", "group_coefficient", "group_coefficient_se"]])
```

- モデルは、最も低いカテゴリを除く各カテゴリ $c_k$ について
  $\operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S+\beta_2G+\beta_3SG$。`kind="both"`（既定）は $\beta_2$ と
  $\beta_3$ を同時に検定する。`"uniform"` は $\beta_2$ だけを検定し、そのときの `group_coefficient` は、
  マッチング得点が同じ参照群に対する焦点群の累積オッズ比の対数になる（ここでは r05 で約 −0.8。焦点群に難しい）。
- カテゴリは現れた得点を小さい順に並べたもので、0、1、2、… でなくてよい。0 / 1 項目では `logistic_dif()` と
  同じ表を返す。
- `delta_r2` は Nagelkerke の $R^2$ の変化。`pseudo_r2="mckelvey_zavoina"` にすると、潜在変数の分散のうち説明
  される割合の変化になる（Zumbo, 1999 が順序のある項目に薦めるもの）。

同じ問いを別の面から見る道具が、ほかに 4 つある。

```python
from flexpyctt import delta_plot, sibtest, standardization_dif

std = standardization_dif(dif_df, group=dif_group, focal="focal", purify=True)
print(std.table.loc[std.table["flagged"], ["item", "std_p_dif", "delta", "effect_size_class"]])
sib = sibtest(dif_df, group=dif_group, focal="focal", purify=True, p_adjust="holm")
print(sib.table.loc[sib.table["flagged"], ["item", "beta", "se", "adj_p"]].round(3))
plot = delta_plot(dif_df, group=dif_group, focal="focal", purify=True)
print(plot.table.loc[plot.table["flagged"], ["item", "delta_reference", "delta_focal", "distance"]])
print(round(plot.intercept, 3), round(plot.slope, 3), round(plot.threshold, 3))
```

- `standardization_dif()`（0 / 1 項目）は記述的な指標を返す。`std_p_dif` は、焦点群の回答者と、同じ得点の参照群の回答者との
  正答率の差で、割合の尺度で表す（ここでは q03 と q07 が −0.16）。検定はなく、$|\text{STD P-DIF}|$ が `threshold`
  （0.1）を超えた項目を検出する。分類は 0.05 未満が A、0.1 以上が C。`standardized_mean_difference()` は順序のある
  項目での同じ指標で、標準誤差と $z$ 検定がつく。
- `sibtest()` はほかの項目でそろえ、群の能力差の分だけ比較を補正する（Mantel–Haenszel 検定はこの補正をしない）。
  符号の向きは逆で、$\hat\beta>0$ が参照群に有利なことを表す。順序のある項目にも使える。
- `delta_plot()` はマッチング得点を使わない。2 つの群での項目の難しさをデルタの尺度で比べ、プロットの主軸から遠い
  項目を検出する（`distance`。負の値は、ほかの項目から予測されるより焦点群にとって難しいこと）。少ない回答者でも
  使えるが、項目の識別力が違うと能力の差を DIF と取り違えることがある。小標本で使い、そうでなければマッチングする
  方法を選ぶ。
- 符号の向きは道具によって違う。項目が焦点群にとって難しいとき、`delta`（$\Delta_{MH}$）、`std_p_dif`、`smd`、
  `distance` は負に、`beta` は正になる。

## 8. エラーと警告

flexpyctt が意図して送出する例外は `FlexpycttError`、警告は `FlexpycttWarning` を継承する（`flexpyctt.errors`）。

- `SpecificationError`（`ValueError` でもある）: 指定がそれ自体と、またはデータと矛盾している。範囲外のオプション、
  数値でない反応、カテゴリが 1 つしか観測されていない項目など。計算を始める前に送出する。
- `ConvergenceWarning`: 収束基準を満たさずに推定が止まった（`max_iter` に達した場合など）。
- `HeywoodWarning`: 境界解に達した（相関が 1、独自性が境界にある、など）。
- `NotPositiveDefiniteWarning`: 相関行列（ペアごとに推定したポリコリック行列など）が正定値でなかったので、平滑化した。
  または、共分散行列が特異だった（`guttman_lambda()` は `lambda6` を定義せず、`greatest_lower_bound()` は線形従属な
  項目の独自分散を 0 にする）。

flexpyirt は同じクラスを `flexpyirt.errors` から再公開している。
