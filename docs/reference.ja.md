# API リファレンス

[English](reference.md) | 日本語

flexpyctt の公開 API（`from flexpyctt import ...` で使えるものすべて）。使い方の流れは
[ユーザーガイド](guide.ja.md) を参照。docstring にも同じ情報と、数式・出典がある（`help(flexpyctt.polychoric)` など）。

最初の 1〜2 個を除き、公開関数の引数はキーワード専用である（`*` の後ろ）。乱数を使う関数は `rng`（整数のシードまたは
`numpy.random.Generator`）を受け取る。[flexpyirt](https://takuizum.github.io/flexpyirt/ja/) はここにある名前を同じ名前で再公開する。ただし
`polychoric` は別で、`flexpyirt.polychoric` は同じ推定量の JAX による実装である。

結果は `...Result` という名前の変更不可のデータクラスである。属性を読むか、`print()` で 1 行の説明を出すか、
`result.summary(digits=4)` でテキストの要約を得る。要約は単一の値、表の順に並び、小数は `digits` 桁である。
`score_responses`、`item_analysis`、`distractor_analysis` は DataFrame を返す。

- **相関**: [`polychoric`](#polychoric), [`PolychoricResult`](#polychoricresult)
- **次元数**: [`parallel_analysis`](#parallel_analysis), [`ParallelAnalysisResult`](#parallelanalysisresult), [`velicer_map`](#velicer_map), [`MAPResult`](#mapresult), [`empirical_kaiser`](#empirical_kaiser), [`EmpiricalKaiserResult`](#empiricalkaiserresult), [`efa`](#efa), [`EFAResult`](#efaresult), [`factor_rotation`](#factor_rotation), [`RotationResult`](#rotationresult), [`schmid_leiman`](#schmid_leiman), [`SchmidLeimanResult`](#schmidleimanresult), [`hull`](#hull), [`HullResult`](#hullresult), [`comparison_data`](#comparison_data), [`ComparisonDataResult`](#comparisondataresult), [`detect`](#detect), [`DetectResult`](#detectresult), [`exploratory_detect`](#exploratory_detect), [`ExploratoryDetectResult`](#exploratorydetectresult), [`dimtest`](#dimtest), [`DimtestResult`](#dimtestresult)
- **古典的項目分析**: [`score_responses`](#score_responses), [`item_analysis`](#item_analysis), [`coefficient_alpha`](#coefficient_alpha), [`AlphaResult`](#alpharesult), [`coefficient_omega`](#coefficient_omega), [`OmegaResult`](#omegaresult), [`distractor_analysis`](#distractor_analysis)
- **信頼性**: [`split_half`](#split_half), [`SplitHalfResult`](#splithalfresult), [`guttman_lambda`](#guttman_lambda), [`GuttmanResult`](#guttmanresult), [`ten_berge_mu`](#ten_berge_mu), [`TenBergeMuResult`](#tenbergemuresult), [`greatest_lower_bound`](#greatest_lower_bound), [`GreatestLowerBoundResult`](#greatestlowerboundresult), [`revelle_beta`](#revelle_beta), [`RevelleBetaResult`](#revellebetaresult), [`reliability_standard_errors`](#reliability_standard_errors), [`ReliabilitySEResult`](#reliabilityseresult), [`bayesian_reliability`](#bayesian_reliability), [`BayesianReliabilityResult`](#bayesianreliabilityresult), [`BayesianReliabilityPrior`](#bayesianreliabilityprior), [`hierarchical_omega`](#hierarchical_omega), [`HierarchicalOmegaResult`](#hierarchicalomegaresult)
- **条件付き測定標準誤差**: [`conditional_sem`](#conditional_sem), [`CSEMResult`](#csemresult)
- **観測得点による特異項目機能（DIF）**: [`mantel_haenszel`](#mantel_haenszel), [`mantel`](#mantel), [`generalized_mantel_haenszel`](#generalized_mantel_haenszel), [`logistic_dif`](#logistic_dif), [`ordinal_logistic_dif`](#ordinal_logistic_dif), [`standardization_dif`](#standardization_dif), [`standardized_mean_difference`](#standardized_mean_difference), [`sibtest`](#sibtest), [`DIFResult`](#difresult), [`delta_plot`](#delta_plot), [`DeltaPlotResult`](#deltaplotresult)
- **例外と警告**: [`flexpyctt.errors`](#flexpyctterrors)

---

## 相関

インポート: `from flexpyctt import polychoric`。

### `polychoric`

```text
polychoric(data, *, smooth=True, zero_cell_correction=0.5, tol=1e-10,
           max_iter=100) -> PolychoricResult
```

順序反応のポリコリック相関行列（2 値項目ではテトラコリック相関）を two-step の最尤法で求める
（[ガイド 2 節](guide.ja.md#2-ポリコリック相関)）。各項目の閾値を周辺比率から求め、そのうえで各ペアの相関を、離散化した
2 変量正規分布のもとでのペアの分割表の尤度を最大にする値とする（Olsson, 1979）。2 変量正規分布の確率は Owen (1956) の
$T$ 関数で計算する。順序変数に対する lavaan の `lavCor` と一致する。

`flexpyirt.polychoric` は引数と結果が同じで、同じ推定量を JAX で計算する（2 変量正規分布の確率は Genz, 2004 の方法）。
JAX の 64 ビットが無効なときは `PrecisionError` を出す。2 つは $10^{-9}$ 程度で一致する。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 1 行が 1 回答者、1 列が 1 項目。順序のあるカテゴリの符号（任意の数値で、昇順がカテゴリの順序）、欠測は NaN。各項目に観測されたカテゴリが 2 つ以上必要。観測されない符号はカテゴリとみなさない |
| `smooth` | bool | 正定値でない行列を平滑化する（psych の `cor.smooth` と同じ規則）。`NotPositiveDefiniteWarning` を出す（既定 `True`） |
| `zero_cell_correction` | float | 空のセルがちょうど 1 つの 2 x 2 表で、空のセルを含む対角にこの値を足し、もう一方の対角から引く（周辺は変わらない。lavaan の既定の規則）。補正しないと推定値は $\pm 1$ になる。`0` で無効（既定 `0.5`） |
| `tol` | float | 1 観測あたりの勾配に対する収束判定（既定 `1e-10`） |
| `max_iter` | int | ペアごとの Newton 反復の上限（既定 `100`） |

欠測は利用可能なケースで扱う。閾値は項目への観測された回答をすべて使い、ペアの分割表は両方に回答した回答者を使う。

**戻り値**: [`PolychoricResult`](#polychoricresult)

**例外**: `SpecificationError`（数値でないデータ、項目が 2 つ未満、観測された
カテゴリが 1 つだけの項目、両方に回答した回答者がいないペア、またはその回答者の中で一方の項目が一定）。

**警告**: `HeywoodWarning`（ペアの尤度が $|\rho| \to 1$ で最大）、`ConvergenceWarning`（収束しないペアがある）、
`NotPositiveDefiniteWarning`（行列を平滑化した）。

### `PolychoricResult`

`polychoric()` の戻り値。変更不可。

| 属性 | 型 | 説明 |
|---|---|---|
| `correlation` | DataFrame | 項目 x 項目の相関行列（`smooth=True` で必要なときは平滑化後） |
| `unsmoothed_correlation` | DataFrame | 平滑化前のペアごとの推定値 |
| `thresholds` | dict[str, ndarray] | 項目ごとに、観測された $K$ カテゴリの $K - 1$ 個の閾値 $\tau_k = \Phi^{-1}(P(Y \le k))$ |
| `categories` | dict[str, ndarray] | 項目ごとに、観測された回答の値（昇順） |
| `n_obs` | DataFrame | 両方の回答が観測された回答者数（対角は項目への回答数） |
| `converged`, `at_boundary`, `zero_cell_corrected` | DataFrame (bool) | ペアごとに、収束したか、$\lvert\rho\rvert \to 1$ で最大か（推定値は $\pm\tanh 8$）、`zero_cell_correction` を適用したか |
| `smoothed` | bool | 平滑化で行列が変わったか |
| `min_eigenvalue` | float | `unsmoothed_correlation` の最小固有値 |
| `n_items` | int | プロパティ。項目数（回答者数は 1 つの数にならない。`n_obs` はペアごとの表） |

## 次元数

いずれも「次元はいくつか」を診断として答える。1 つの手法だけを信頼せず、いくつかを組み合わせて判断する
（[ガイド 3 節](guide.ja.md#3-次元数)）。

推定済みのモデルを使う道具（`model_parallel_analysis`、`dimensionality`、局所依存の統計量）は
[flexpyirt](https://takuizum.github.io/flexpyirt/ja/reference/) にある。

### `parallel_analysis`

```text
parallel_analysis(data, *, rng, correlation="polychoric", eigen_type="pca",
                  reference="permutation", n_replications=100, quantile=0.95,
                  zero_cell_correction=0.5) -> ParallelAnalysisResult
```

Horn (1965) の平行分析。観測された相関行列の固有値のうち、共通因子をもたない参照データの固有値の `quantile`
（Glorfeld, 1995）を上回るものを先頭から数える。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 回答者 x 項目（順序のある符号。`correlation="pearson"` なら連続量でもよい）。欠測は NaN |
| `rng` | int / `numpy.random.Generator` | 参照データのシードまたは生成器（例 `rng=0`） |
| `correlation` | `"polychoric"` / `"pearson"` | データと並べ替えの反復で使う相関（正定値でなければどちらも平滑化） |
| `eigen_type` | `"pca"` / `"smc"` | 相関行列の固有値、または対角を重相関係数の 2 乗にした縮約行列の固有値 |
| `reference` | `"permutation"` / `"normal"` | 項目ごとに独立に並べ替える（周辺分布を保つ。Garrido, Abad & Ponsoda, 2013）、または同じ大きさの独立な正規データ（Pearson） |
| `n_replications` | int | 参照データの数（既定 `100`） |
| `quantile` | float / None | 参照固有値の (0, 1) の分位点（既定 `0.95`）。`None` で平均 |
| `zero_cell_correction` | float | `polychoric()` に渡す |

**戻り値**: [`ParallelAnalysisResult`](#parallelanalysisresult)

**例外**: `SpecificationError`（不正な指定やデータ、項目が 3 つ未満）。

**警告**: 並べ替えの反復を飛ばしたとき（欠測のため、並べ替えたペアに使える回答がない）に `FlexpyirtWarning`。

### `ParallelAnalysisResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | `reference` を上回る観測固有値の数（先頭から） |
| `observed` | ndarray | 観測固有値（降順） |
| `reference`, `reference_mean` | ndarray | 位置ごとの参照の分位点（または平均）と平均 |
| `replications` | ndarray | `(n_replications - n_skipped, p)` の参照固有値 |
| `correlation` | DataFrame | 観測された相関行列 |
| `eigen_type`, `reference_kind`, `correlation_kind`, `quantile`, `n_skipped` | | 使った設定と飛ばした反復の数 |
| `n_items`, `n_obs` | int | 項目数と回答者数（データの行数） |

### `velicer_map`

```text
velicer_map(correlation, *, power=4) -> MAPResult
```

Velicer の最小平均偏相関（MAP）検定。最初の $m$ 個の主成分を偏相関で除いたあと、非対角の偏相関の `power` 乗の
平均を $m = 0, \dots, p - 1$ で最小にする。`power=2` は元の検定（Velicer, 1976）、`power=4` は改訂版（Velicer, Eaton &
Fava, 2000）。`correlation` は行列（DataFrame / 配列）または `PolychoricResult`。

### `MAPResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 最小にする $m$ |
| `statistic` | ndarray | $m = 0, \dots, p - 1$ の平均偏相関の統計量（偏分散が 0 になって以降は NaN） |
| `power` | int | 2 または 4 |
| `n_items` | int | 変数の数 |

### `empirical_kaiser`

```text
empirical_kaiser(correlation, *, n_obs=None) -> EmpiricalKaiserResult
```

経験的カイザー基準（Braeken & van Assen, 2017）。$j$ 番目の固有値を
$\max\{(1+\sqrt{p/n})^2 (p-\sum_{i<j}\lambda_i)/(p-j+1),\ 1\}$ と比べる。`correlation` が `PolychoricResult` でなければ
`n_obs` が必要（`PolychoricResult` ならペアごとの $n$ の最小値を使う）。

### `EmpiricalKaiserResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 参照値を上回る固有値の数（先頭から） |
| `eigenvalues`, `reference` | ndarray | 固有値と参照値 |
| `n_obs` | int | 使った標本サイズ |
| `n_items` | int | 変数の数 |

### `efa`

```text
efa(correlation, *, n_factors, method="uls", n_obs=None, rotation="none",
    normalize=False, n_starts=1, rng=None) -> EFAResult
```

相関行列（DataFrame、配列、`PolychoricResult`）の探索的因子分析。ULS（minres。Harman & Jones, 1966）または
ML（Jöreskog, 1967）で、独自性を $1 - \mathrm{SMC}$ から $[0.005, \max(1, \mathrm{SMC})]$ の範囲で最小化する。psych の
`fa(rotate = "none")`、EFAtools の `EFA(rotation = "none")` と同じ。`n_obs`（`PolychoricResult` ならペアごとの $n$ の
最小値が既定）を与えると、適合度に Bartlett の補正をした $\chi^2$、その $p$ 値、CFI、RMSEA が加わる。CAF と $df$ は
常に報告する。独自性が境界に達すると `HeywoodWarning`、解が最小点でなければ `ConvergenceWarning` を出す。

`converged` は、返された独自性が境界つきの問題の最小点かどうかを表す。境界の内側の独自性では目的関数の勾配が
（$10^{-5}$ の範囲で）0 で、境界上の独自性には外向きの勾配が残ってよい。したがって Heywood ケースでも収束でありうる。
最適化が最後に出したメッセージにはよらない。（0.1 では最適化そのもののフラグで、最小点でも偽になることがあり、
まれに最小点でないのに真になった。負荷量は同じである。）

`rotation` は `"none"`（既定。これまでと同じ回転しない解）、`"varimax"`、`"quartimax"`、`"oblimin"`、`"geomin"`、
`"promax"` のどれか。`normalize`、`n_starts`、`rng` は [`factor_rotation`](#factor_rotation) のもので、回転はこの関数が
ほかのオプションを既定のままにして行う。このとき `loadings` は回転後のパターンで、`rotated` に
[`RotationResult`](#rotationresult) の全体が入る。独自性、共通性、適合度は回転しない解のもので、回転しても変わらない。

### `EFAResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `loadings` | DataFrame | 負荷量。回転しない解（列の和が非負になる向き）、または回転後のパターン |
| `uniquenesses`, `communalities` | Series | $\psi_i$ と $h_i^2$ |
| `fit` | dict | `caf`、`df`。`n_obs` があれば `chi2`、`p`、`cfi`、`rmsea` も |
| `method`, `heywood`, `objective` | | 因子分析の推定法と診断 |
| `converged` | bool | 解が最小点かどうか（射影勾配が $10^{-5}$ の範囲で 0） |
| `rotation` | str | 回転（回転しなければ `"none"`） |
| `rotated` | RotationResult または None | 回転の結果の全体。回転しなければ `None` |
| `factor_correlations`, `structure` | DataFrame | プロパティ。$\Phi$（回転しないとき、直交回転のときは単位行列）と構造 $L\Phi$ |
| `n_items`, `n_obs` | int, int または None | 変数の数と、適合度に使った標本サイズ（与えなければ `None`） |

### `factor_rotation`

```text
factor_rotation(loadings, *, method="oblimin", normalize=False, gamma=0.0,
                epsilon=0.01, power=4.0, n_starts=1, rng=None,
                max_iter=10000, tol=1e-10) -> RotationResult
```

負荷行列 $A$（項目 × 因子。たとえば `efa(...).loadings`）を単純構造に向けて回転する。回転行列 $M$ から、パターン
$L=AM$、因子間相関 $\Phi=(M^\top M)^{-1}$、構造 $L\Phi$ が決まる。$L\Phi L^\top=AA^\top$ なので、因子モデルの
適合は変わらない。`method`:

| `method` | 種類 | 最小化する基準 |
|---|---|---|
| `"varimax"` | 直交 | $-\tfrac14\sum_r\sum_i(l_{ir}^2-\overline{l^2_{\cdot r}})^2$（Kaiser, 1958） |
| `"quartimax"` | 直交 | $-\tfrac14\sum_{i,r}l_{ir}^4$ |
| `"oblimin"` | 斜交 | $\tfrac14\sum_{r\ne s}\bigl(\sum_i l_{ir}^2l_{is}^2-\tfrac{\gamma}{p}\sum_i l_{ir}^2\sum_i l_{is}^2\bigr)$。`gamma=0`（既定）は quartimin |
| `"geomin"` | 斜交 | $\sum_i\bigl(\prod_r(l_{ir}^2+\epsilon)\bigr)^{1/k}$。`epsilon` の既定は 0.01 |
| `"promax"` | 斜交 | なし。varimax で $V$ を求め、目標 $V\circ\lvert V\rvert^{m-1}$（$m$ = `power`）に最小二乗で合わせる（Hendrickson & White, 1964） |

4 つの基準は、射影した勾配が `tol` を下回るまで、勾配射影法（Jennrich, 2001, 2002; Bernaards & Jennrich, 2005）で
最小化する。GPArotation の `Varimax()`、`quartimax()`、`oblimin(gam = )`、`geominQ(delta = )` と同じ。promax は
psych の `Promax()` と同じ。

- `normalize=True` は Kaiser の正規化を行う。各行を共通性の平方根で割った負荷行列で回転を求め、それをもとの
  負荷行列に当てる。既定はどの方法でも `False`。R の既定は関数によって違う。`stats::varimax()` と psych の
  `fa(rotate = "varimax")` は正規化し、GPArotation はしない。promax で `normalize=True` にすると psych の
  `kaiser(rotate = "Promax")` になり、これは psych の `fa()` の `rotate = "promax"` である。`stats::promax()` は
  varimax の段階でだけ正規化するので、どちらの設定でも再現しない。
- 回転の基準には局所解がある。最初の出発点は与えられた負荷行列そのものなので、既定の `n_starts=1` の結果は
  乱数によらない。`n_starts` を 2 以上にすると、残りの出発点は乱数の直交行列（`rng`）になり、基準がいちばん小さい
  解を残す。psych の `fa()` は、既定で 20 個の乱数の出発点の最良解をとる。
- 回転後の因子の順序と符号は任意である。各因子は負荷量の和が非負になる向きにし、負荷量の二乗和の大きい順に並べて
  `F1`、`F2`、… と名づける。
- 1 因子では回転するものがない。回転が `max_iter` 回のうちに収束しなければ `ConvergenceWarning` を出す。

### `RotationResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `loadings` | DataFrame | パターン $L$（項目 × 因子） |
| `factor_correlations` | DataFrame | $\Phi$。直交回転では単位行列 |
| `structure` | DataFrame | $L\Phi$。項目と因子の相関 |
| `rotation_matrix` | DataFrame | $M$。$L=AM$ |
| `criterion` | float | 解での基準の値（`normalize=True` なら正規化した負荷行列での値。promax では varimax の段階の値） |
| `converged`, `n_iter` | bool, int | 残した出発点でのもの |
| `method`, `normalize`, `n_starts` | | 与えたとおり |
| `n_items`, `n_factors` | int | 負荷行列の大きさ |

### `schmid_leiman`

```text
schmid_leiman(loadings, *, factor_correlations) -> SchmidLeimanResult
```

斜交解の Schmid–Leiman 変換（Schmid & Leiman, 1957）。パターン $F$（`loadings`）と因子間相関 $\Phi$ を与える。
たとえば `efa(..., rotation="oblimin")` の `loadings` と `factor_correlations`。$\Phi$ に 2 次の一般因子を 1 つ当てはめ
（ULS。負荷量 $\boldsymbol\gamma$）、項目に、その一般因子への負荷と、互いに無相関な群因子への負荷を与える。
$\mathbf g=F\boldsymbol\gamma$、$F^*=F\operatorname{diag}(\sqrt{1-\gamma_r^2})$。psych の `schmid()` と同じ。

- 3 因子では 2 次のモデルがちょうど識別される。2 因子では識別されないので、2 つの 2 次の負荷量の絶対値を等しく
  $\sqrt{\lvert\phi_{12}\rvert}$ とおき（psych の `option = "equal"`）、`FlexpycttWarning` を出す。1 因子では、その因子が
  一般因子になる。
- 一般因子の符号は、その負荷量の和が非負になるように決める。
- 因子が無相関なら一般因子はなく、その負荷量は 0 になる。
- 2 次の解が境界にあるとき（一般因子で完全に説明される 1 次因子がある。その群負荷は 0 になる）は
  `HeywoodWarning` を出す。

### `SchmidLeimanResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 項目ごとに、`general`、群因子ごとの列（`loadings` の列の名前）、1 次の解の `communality` と `uniqueness`、`general_share`（$g_j^2$ を共通性で割ったもの） |
| `second_order_loadings` | Series | $\boldsymbol\gamma$。1 次因子の一般因子への負荷量 |
| `heywood`, `converged` | bool | 2 次の因子分析のもの |
| `n_items`, `n_factors` | int | 負荷行列の大きさ |

### `hull`

```text
hull(correlation, *, n_obs=None, max_factors=None, rng=None, method="uls",
     fit_index="caf", n_replications=1000) -> HullResult
```

Hull 法（Lorenzo-Seva, Timmerman & Kiers, 2011）。EFAtools の `HULL()` と同じ。$k = 0, \dots, J$ 因子の解を適合度
（CAF、CFI、$1-$RMSEA）と自由度で並べ、上側の凸包の上で scree 比
$st_k = \frac{(f_k - f_{k-1})/(df_k - df_{k-1})}{(f_{k+1} - f_k)/(df_{k+1} - df_k)}$ を最大にする $k$ を選ぶ。既定の $J$ は
平行分析の結果に 1 を足したもの（`rng` と `n_obs` が要る）で、自由度が正になる範囲に抑える。変数は 6 つ以上。

### `HullResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 選ばれた因子数 |
| `table` | DataFrame | $k$ ごとの `n_factors`、`fit`、`df`、`st`、`on_hull`、`heywood`、`converged` |
| `fit_index`, `method`, `max_factors` | | 使った設定 |
| `n_items`, `n_obs` | int, int または None | 変数の数と、使った標本サイズ（与えなければ `None`） |

### `comparison_data`

```text
comparison_data(data, *, rng, max_factors=None, n_population=10000, n_replications=500,
                alpha=0.30, max_iter=50) -> ComparisonDataResult
```

比較データ法（Ruscio & Roche, 2012）。EFAtools の `CD()` と同じ。$k = 1, 2, \dots$ について、観測された Pearson 相関と
各変数の分布を再現する $k$ 個の共通因子をもつ母集団を生成し（Ruscio & Kaczetow, 2008）、データと同じ大きさの標本を
`n_replications` 個引いて、その固有値と観測固有値の RMSE を記録する。片側の Mann–Whitney 検定が `alpha` で RMSE を
下げると言う限り因子を加える。欠測のない数値データ。

*非推奨*: 0.1 まで `n_replications` は `n_samples` という名前だった。古いキーワードも `DeprecationWarning` つきで
受け付けるが、0.3 で削除する。両方を渡すと `SpecificationError` になる。

### `ComparisonDataResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `n_factors` | int | 提案される因子数 |
| `rmse` | DataFrame | 標本（行）と試した $k$（列）ごとの固有値の RMSE |
| `p_values` | Series | $k$ と $k - 1$ を比べる順位和の $p$（$k \ge 2$） |
| `population_rmse` | Series | 各母集団が観測相関をどれだけ再現するか |
| `max_factors` | int | 試せた最大の $k$ |
| `n_items`, `n_obs` | int | 変数の数と回答者数 |

### `detect`

```text
detect(data, clusters) -> DetectResult
```

与えた項目の分割に対する確認的 DETECT（Zhang & Stout, 1999）。各ペアの条件付き共分散は、総得点で条件付けた共分散と
残りの得点で条件付けた共分散の平均。DETECT $= 100 \times$ $\delta_{ij}\,\mathrm{ccov}_{ij}$ の平均（同じクラスタなら
$\delta = 1$、異なれば $-1$）で、ASSI と RATIO（Zhang, 2007）も求める。`data` は欠測のない数値の項目得点。
`clusters` は項目 → ラベルの対応、または列の順のラベル。よく使われる読み方（Jang & Roussos, 2007; Zhang, 2007）は、
DETECT $< 0.2$ で本質的に一次元、$0.2$〜$0.4$ で弱い、$0.4$〜$1$ で中程度、$> 1$ で強い多次元性。ASSI $> 0.25$ または
RATIO $> 0.36$ でその分割について一次元性からの本質的なずれ。

### `DetectResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `indices` | DataFrame | 行 `DETECT`, `ASSI`, `RATIO`, `MADCOV100`, `MCOV100`、列 `unweighted`, `weighted` |
| `detect`, `assi`, `ratio` | float | 重みなしの指標 |
| `conditional_covariance` | DataFrame | 項目 x 項目の条件付き共分散 |
| `clusters` | Series | 使った分割 |
| `n_obs` | int | 回答者数 |
| `n_items` | int | 項目数 |

### `exploratory_detect`

```text
exploratory_detect(data, *, max_clusters=4, rng=None,
                   estimation_rows=None) -> ExploratoryDetectResult
```

行を推定用と検証用の半分に分け（`rng` で無作為に、または `estimation_rows` で指定）、推定用の半分で
$\max(\mathrm{ccov}) - \mathrm{ccov}$ に Ward 法を当てて項目をクラスタに分け、$2, \dots,$ `max_clusters` 個への各分割の
DETECT・ASSI・RATIO を両方の半分で報告する。

### `ExploratoryDetectResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | クラスタ数ごとの `cluster_sizes` と、推定用・検証用の半分での `DETECT` / `ASSI` / `RATIO` |
| `clusters` | dict[int, Series] | クラスタ数ごとの分割 |
| `n_clusters` | int | 推定用の半分での DETECT が最大のクラスタ数 |
| `estimation_rows`, `validation_rows` | ndarray | 2 つの半分の行位置 |
| `n_items`, `n_obs` | int | 項目数と回答者数（2 つの半分の合計） |

### `dimtest`

```text
dimtest(data, *, rng, assessment_items=None, training_fraction=1/3, n_replications=100,
        min_group=20, max_assessment_size=None) -> DimtestResult
```

欠測のない 2 値データに対する DIMTEST（Stout, 1987; Nandakumar & Stout, 1993; Stout, Froelich & Gao, 2001）。項目を
検定用の部分テスト（AT）と分割用の部分テスト（PT）に分ける。本質的に一次元なら、PT の得点が同じ回答者の中での AT の
項目の共分散は 0 に近い。その標準化した和 $T_L$ を、カーネル平滑化した項目反応関数から生成した $B$ = `n_replications`
個の 1 次元データでの平均で補正し、$T = (T_L - \bar T_G)/\sqrt{1 + 1/B}$、$p = 1 - \Phi(T)$ とする。`assessment_items` を与えなければ、回答者の
無作為な `training_fraction` で条件付き共分散（DETECT）により AT を選び、残りで検定する。検定は保守的である
（シミュレーションで第 1 種の誤りは名目水準を下回る）。小さい $p$ は第 2 の次元の強い証拠だが、大きい $p$ は一次元性の
弱い証拠にとどまる。

*非推奨*: 0.1 まで `n_replications` は `n_bootstrap` という名前だった。古いキーワードも `DeprecationWarning` つきで
受け付けるが、0.3 で削除する。両方を渡すと `SpecificationError` になる。

### `DimtestResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `statistic`, `p_value` | float | $T$ と $1 - \Phi(T)$ |
| `t_l`, `t_g` | float, ndarray | $T_L$ とブートストラップの $T_L$ |
| `assessment_items`, `partitioning_items` | list[str] | AT と PT |
| `n_groups` | int | 使った PT の得点の群の数 |
| `training_rows`, `test_rows` | ndarray | AT を選ぶ行と検定する行 |
| `n_items`, `n_obs` | int | 項目数（AT と PT の合計）と回答者数（AT を選ぶ行と検定する行の合計） |

## 古典的項目分析

インポート: `from flexpyctt import item_analysis, ...`。モデルを使わない項目統計量、α 係数と ω 係数、
選択肢の分析（[ガイド 5 節](guide.ja.md#5-古典的項目分析)）。欠測は NaN。

### `score_responses`

```text
score_responses(data, *, key, missing="incorrect") -> DataFrame
```

正答キーで生の回答を採点する。その項目の正答選択肢を選んでいれば 1、そうでなければ 0
（psych の `score.multiple.choice(score = FALSE)`）。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 1 行が 1 回答者、1 列が 1 項目。選んだ選択肢（数値でも文字列でもよい）。NaN / None は欠測 |
| `key` | mapping / Series / sequence | 項目ごとの正答選択肢（項目名で、または列の順に）。`==` で比べるので、データと同じコードと型で書く |
| `missing` | `"incorrect"` / `"keep"` | 無回答を 0 点にする（結果は整数）か NaN のまま残す（結果は浮動小数点）（既定 `"incorrect"`） |

**例外**: `SpecificationError`（キーの項目がデータの項目と一致しない、キーに欠測がある）。**警告**:
`FlexpycttWarning`（誰も選んでいない正答選択肢がある。キーのコードが違うことが多い）。

### `item_analysis`

```text
item_analysis(data, *, correlation="pearson", missing="pairwise") -> DataFrame
```

項目ごとに 1 行: `item`、`n`（観測された得点の数）、`n_categories`（観測された得点の種類数）、`mean`、`sd`
（分母 $n-1$）、`difficulty`（平均を観測された最大得点で割ったもの。最上位のカテゴリに誰も届かない項目では、
小さい最大値で割ることになる。0 / 1 項目では正答率）、`item_total`、
`item_rest`（合計得点との相関と、その項目を除いた合計との相関）、`alpha_if_deleted`（2 項目では NaN）。

| 引数 | 型 | 説明 |
|---|---|---|
| `data` | DataFrame / 2 次元配列 | 項目得点（0 / 1 または順序カテゴリの得点。0 以上）。2 項目以上 |
| `correlation` | `"pearson"` / `"polyserial"` | Pearson 相関（0 / 1 項目では点双列相関）か多分系列相関（0 / 1 項目では双列相関）。多分系列相関は 2 段階推定量 $r\,\sigma_j/\sum_k\phi(\tau_{jk})$（Olsson, Drasgow & Dorans, 1982）で、polycor の `polyserial(ML = FALSE)` と同じ（既定 `"pearson"`） |
| `missing` | `"pairwise"` / `"listwise"` | ペアワイズの共分散と各項目の観測された得点を使うか、欠測のない行だけを使うか（既定 `"pairwise"`） |

相関は項目の共分散行列 $C$ から $c_j/\sqrt{C_{jj}\,\mathbf 1^\top C\mathbf 1}$ と、項目 $j$ を除いた対応する式で
計算する。欠測がなければ合計得点・残りの合計との Pearson 相関に等しい。欠測があるとき、psych の `alpha()` は
`r.drop` は同じ値を返すが、`raw.r` は回答者ごとの観測された得点の和との相関になる。

**例外**: `SpecificationError`（数値でない・負の得点、一定の項目、両方に答えた回答者が 2 人未満の項目の組）。
**警告**: `HeywoodWarning`（多分系列相関の推定値が $[-1, 1]$ の外に出た。$\pm1$ にする）。

### `coefficient_alpha`

```text
coefficient_alpha(data, *, missing="pairwise", confidence_level=0.95) -> AlphaResult
```

α 係数（Cronbach, 1951。0 / 1 項目では KR-20）
$\alpha=\frac{k}{k-1}\bigl(1-\operatorname{tr}C/\mathbf 1^\top C\mathbf 1\bigr)$、相関行列から求める標準化 α、
Feldt の信頼区間 $\bigl[1-(1-\alpha)F_{1-\gamma/2},\,1-(1-\alpha)F_{\gamma/2}\bigr]$（$F$ は自由度
$(n-1,(n-1)(k-1))$ の分位点。Feldt, Woodruff & Salih, 1987）。psych の `alpha()` と一致する。`missing` は
`item_analysis()` と同じ。`"pairwise"` では Feldt の $n$ は 1 つ以上回答した回答者の数。

### `AlphaResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `alpha`, `standardized_alpha` | float | α と標準化 α |
| `confidence_interval`, `confidence_level` | tuple, float | Feldt の（下限, 上限）とその信頼水準 |
| `n_items`, `n_obs` | int | 使った項目数と回答者数（回答が 1 つもない行は除く。psych はすべての行を数える） |
| `if_deleted` | DataFrame | 項目ごとに、その項目を除いた `alpha` と `standardized_alpha`（2 項目では NaN） |

### `coefficient_omega`

```text
coefficient_omega(data, *, correlation="pearson") -> OmegaResult
```

1 因子モデルの ω total。項目の相関行列 $R$ に ULS（minres）で当てはめた負荷量 $\lambda_j$ から
$s_j=\operatorname{sign}(\lambda_j)$ として $\omega_t=1-\sum_j(1-\lambda_j^2)/\mathbf s^\top R\mathbf s$
（McDonald, 1999; Revelle & Zinbarg, 2009）を求める。既定の `flip = TRUE` での psych の
`omega(nfactors = 1)$omega.tot` と同じ。つまり負の負荷量の項目は反転する（`FlexpycttWarning` を出し、
`reversed_items` に挙げる）。採点したままの合計の ω が欲しいときは、先にその項目を逆転採点するか除く。`correlation` は `"pearson"`（ペアワイズ）か
`"polychoric"`（既定の設定の [`polychoric`](#polychoric)）。正定値でない行列は平滑化し、
`NotPositiveDefiniteWarning` を出す。3 項目以上。階層的 ω と、複数因子のモデルの
ω total は [`hierarchical_omega`](#hierarchical_omega) にある。

### `OmegaResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `omega` | float | $\omega_t$ |
| `loadings`, `uniquenesses` | Series | 1 因子の負荷量（和が非負になる向き）と $1-\lambda_j^2$ |
| `correlation` | DataFrame | 因子を当てはめた相関行列（採点したままの項目） |
| `reversed_items` | tuple of str | 負の負荷量を持ち、`omega` の計算前に反転した項目 |
| `n_items`, `n_obs` | int | 項目数と、使った回答者数（1 つも回答のない行は除く） |

### `distractor_analysis`

```text
distractor_analysis(data, *, key, n_groups=3) -> DataFrame
```

多肢選択の回答の選択肢分析。`key` で採点し（無回答は 0 点）、合計得点 $T$ を求める。項目と選択肢（観測された
選択肢と正答）の組ごとに 1 行: `item`、`option`、`is_key`、`n`、`proportion`（その項目に答えた人のうちの割合）、
`point_biserial`（その選択肢を選んだかどうかと残りの合計 $T - x_j$ との点双列相関）、`mean_score`（選んだ人の
$T$ の平均）、`proportion_group_1` … `proportion_group_<n_groups>`（得点の低い群から高い群へ、各群で選んだ割合）。
群は $T$ の分位点で、R の `cut(T, quantile(T, 0:G / G), include.lowest = TRUE)` と同じく区切る（同点は同じ群に
入る）。分位点が重なると `SpecificationError`（群の数を減らす）。

## 信頼性

インポート: `from flexpyctt import split_half, ...`。α と ω 以外の、合計得点の信頼性の係数。折半係数と
下界、その標準誤差、ベイズ推定（[ガイド 6 節](guide.ja.md#6-信頼性の下界と条件付き測定標準誤差)）。欠測は NaN で、どの回答者を使うかは
`missing` で決まる。

### `split_half`

```text
split_half(data, *, first_half=None, missing="pairwise") -> SplitHalfResult
```

項目の 1 つの分け方での、合計得点の折半法の信頼性。半分ずつの得点を $A$、$B$、$X=A+B$ とし（分散と共分散は項目の
共分散行列から求める）、$r_{AB}=\sigma_{AB}/(\sigma_A\sigma_B)$、Spearman–Brown の係数
$\rho_{SB}=2r_{AB}/(1+r_{AB})$、Flanagan–Rulon / Guttman の係数 $\lambda_4=4\sigma_{AB}/\sigma_X^2$ を返す。
$\lambda_4$ は 2 つの半分の分散が等しいことを仮定しない（$\lambda_4\le\rho_{SB}$）。

| 引数 | 既定値 | 説明 |
|---|---|---|
| `first_half` | `None` | 前半の項目。残りが後半になる。既定は奇数番目の項目と偶数番目の項目 |
| `missing` | `"pairwise"` | `"pairwise"`（ペアワイズの共分散）または `"listwise"` |

### `SplitHalfResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `correlation` | float | $r_{AB}$ |
| `spearman_brown` | float | $\rho_{SB}$ |
| `guttman` | float | この分け方の $\lambda_4$ |
| `halves` | tuple of list[str] | 2 つの半分の項目 |
| `n_items`, `n_obs` | int | 項目数と、使った回答者数 |

### `guttman_lambda`

```text
guttman_lambda(data, *, missing="pairwise", max_splits=100_000, rng=None) -> GuttmanResult
```

合計得点の信頼性に対する Guttman (1945) の 6 つの下界。項目の共分散行列 $C$ から求める
（$\sigma_X^2=\mathbf 1^\top C\mathbf 1$、$k$ 項目）:
$\lambda_1=1-\operatorname{tr}C/\sigma_X^2$、
$\lambda_2=\lambda_1+\sqrt{\tfrac{k}{k-1}\sum_{i\ne j}c_{ij}^2}/\sigma_X^2$、
$\lambda_3=\tfrac{k}{k-1}\lambda_1$（α 係数）、
$\lambda_4=\max 4\sigma_{AB}/\sigma_X^2$（$\lfloor k/2\rfloor$ 項目と $\lceil k/2\rceil$ 項目への分け方にわたる最大）、
$\lambda_5=\lambda_1+2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}/\sigma_X^2$、
$\lambda_6=1-\sum_j e_j^2/\sigma_X^2$（$e_j^2=1/(C^{-1})_{jj}$）。

| 引数 | 既定値 | 説明 |
|---|---|---|
| `missing` | `"pairwise"` | `"pairwise"` または `"listwise"` |
| `max_splits` | `100_000` | 調べる分け方の数の上限。異なる分け方がこれより多いとき（20 項目を超えるとき）は、この数だけ無作為に選んだ分け方を調べ、`lambda4` は見つかった最大の係数になる |
| `rng` | `None` | 乱数生成器またはシード。分け方を無作為に選ぶときだけ使う |

最大化した $\lambda_4$ は標本の偶然に乗るので、信頼性を過大に推定することがある。項目が多く回答者が少ないほど
その傾向が強い。共分散行列が正定値でないとき、`lambda6` は NaN になり `NotPositiveDefiniteWarning` が出る。
psych: `splitHalf(covar = TRUE)`、`guttman()`。

結果には `lambda5_prime` もある。psych による $\lambda_5$ の変形（`guttman()` の `lambda.5p`）で、
$\lambda_5'=\lambda_1+\tfrac{k}{k-1}\,2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}/\sigma_X^2$ である。
**これは信頼性の下界ではない。** 信頼性が 1 の平行な $k$ 項目では $(k-1)/k+2/(k\sqrt{k-1})$ になり、2 項目で 1.5、
4 項目で 1.039 である。[最大下界](#greatest_lower_bound)を超えることもある。psych が返す値なので返している。

### `GuttmanResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `lambda1` … `lambda6` | float | 6 つの下界 |
| `lambdas` | Series | 同じものを `lambda1` … `lambda6` を添字にして並べたもの |
| `min_split_half`, `mean_split_half` | float | 調べた分け方での折半係数の最小と平均 |
| `max_split`, `min_split` | tuple of list[str] | 係数が最大・最小の分け方 |
| `n_splits`, `exhaustive` | int, bool | 調べた分け方の数と、それが異なる分け方のすべてかどうか |
| `n_items`, `n_obs` | int | 項目数と、使った回答者数 |
| `lambda5_prime` | float | psych の $\lambda_5'$。下界ではなく、`lambdas` にも入らない |

### `ten_berge_mu`

```text
ten_berge_mu(data, *, max_order=3, missing="pairwise") -> TenBergeMuResult
```

合計得点の信頼性に対する ten Berge & Zegers (1978) の下界の系列。$k$ 項目、項目の共分散行列 $C$、
$\sigma_X^2=\mathbf 1^\top C\mathbf 1$、$p_h=\sum_{i\ne j}c_{ij}^{2^h}$ として

$$\mu_r=\frac{1}{\sigma_X^2}\Bigl(p_0+\bigl(p_1+\bigl(p_2+\dots+\bigl(p_{r-1}+
\bigl(\tfrac{k}{k-1}p_r\bigr)^{1/2}\bigr)^{1/2}\dots\bigr)^{1/2}\bigr)^{1/2}\Bigr)$$

である。$\mu_0$ は α 係数、$\mu_1$ は Guttman の $\lambda_2$ で、$\mu_0\le\mu_1\le\mu_2\le\dots$ が成り立つ。
どれも[最大下界](#greatest_lower_bound)を超えない。系列は $\mu_2$ より先ではほとんど増えない。

| 引数 | 既定値 | 説明 |
|---|---|---|
| `max_order` | `3` | 最大の $r$。結果は $\mu_0,\dots,\mu_r$ をもつ |
| `missing` | `"pairwise"` | `"pairwise"` または `"listwise"` |

psych: `tenberge()`（$\mu_0$ から $\mu_3$ まで）。

### `TenBergeMuResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `mu` | Series | $\mu_0,\dots,\mu_r$。添字は `mu0` … `mu<r>` |
| `n_items`, `n_obs` | int | 使った項目数と回答者数 |

### `greatest_lower_bound`

```text
greatest_lower_bound(data, *, missing="listwise", tol=1e-10,
                     max_iter=500) -> GreatestLowerBoundResult
```

合計得点の信頼性に対する最大下界（glb）。信頼性は、未知の誤差分散 $\theta_j$ によって
$1-\sum_j\theta_j/\sigma_X^2$ と書ける。古典的テスト理論が $\theta_j$ に課すのは、$\theta_j\ge0$ と、真の得点の
共分散行列 $C-\operatorname{diag}(\boldsymbol\theta)$ が半正定値であることだけである。したがって、項目の
共分散行列 $C$ と両立する最小の信頼性は

$$\mathrm{glb}=1-\frac{1}{\sigma_X^2}\max_{\mathbf u}\Bigl\{\sum_ju_j:\ C-\operatorname{diag}(\mathbf u)\succeq0,\ \mathbf u\ge\mathbf 0\Bigr\}$$

になる（Jackson & Agunwamba, 1977; Bentler & Woodward, 1980; ten Berge, Snijders & Zegers, 1981）。制約つきの
最小トレース因子分析である。$C$ だけから計算する下界（$\lambda_1$〜$\lambda_6$、α、$\mu_r$）は、どれもこれを
超えない。

| 引数 | 既定値 | 説明 |
|---|---|---|
| `missing` | `"listwise"` | `"listwise"`。対ごとの共分散行列が半正定値なら `"pairwise"` も使える（そうでなければ `SpecificationError`） |
| `tol` | `1e-10` | 反復を止める `gap` の上限 |
| `max_iter` | `500` | ニュートンの反復の上限 |

- **解き方。** この問題は半正定値計画である。障壁法で解く。分散が 1 になるように尺度を変えた項目について、
  $\sum_ju_j+\mu\log\det(C-\operatorname{diag}\mathbf u)+\mu\sum_j\log u_j$ をニュートン法で大きくし、$\mu$ を
  小さくしていく。反復点はいつも制約を満たし、反復点ごとに双対問題の実行可能な点が得られる。その値は
  $\sum_ju_j$ の上限になる。`gap` は両者の差を $\sigma_X^2$ で割ったもので、厳密な glb は `glb - gap` と `glb` の
  間にある。
- **標本での偏り。** 標本の glb は母集団の glb を過大に推定する。最大化が標本の偶然に乗るからである。偏りは項目が
  多いほど大きく、回答者が増えてもゆっくりとしか小さくならない（Shapiro & ten Berge, 2000; ten Berge & Sočan,
  2004）。回答者数が項目数以下なら glb は 1 になる。偏りの補正はしない。
- **境界の解。** 独自分散が 0 に近い（分散がすべて真の分散である項目）、または項目の分散に等しい（ほかの項目と
  無相関の項目）解も、ほかの解と同じ解であり、警告は出さない。
- **特異な共分散行列。** 項目が線形従属のとき、従属に入る項目の独自分散は 0 になり、残りは問題の残りの部分から
  求める。`NotPositiveDefiniteWarning` が出る。`gap` が `tol` に達しなかったときは `ConvergenceWarning` が
  出る。そのときも結果は実行可能な解とその gap をもつ。
- **照合の方法。** 同じ計画を R パッケージ Rcsdp で解く psych の `glb.algebraic()`、base R で書いた別の
  アルゴリズムによる双対問題の解、閉じた式、ほかの下界と比べた。psych の `glb.fa()` は因子分析による近似で、
  別の値になる。

### `GreatestLowerBoundResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `glb` | float | 最大下界 $1-\sum_ju_j/\sigma_X^2$。厳密な値は `[glb - gap, glb]` にある |
| `unique_variances` | Series | $\mathbf u$。項目ごとに 1 つ。$C$ と両立する最大の誤差分散 |
| `gap` | float | 双対ギャップを $\sigma_X^2$ で割ったもの。`glb` が厳密な値をどれだけ上回りうるかの、証明された上限 |
| `min_eigenvalue` | float | $C-\operatorname{diag}(\mathbf u)$ の最小固有値（丸め誤差を除いて 0 以上） |
| `converged` | bool | `gap` が `tol` に達したかどうか |
| `n_iter` | int | ニュートンの反復の回数 |
| `n_items`, `n_obs` | int | 使った項目数と回答者数 |

### `revelle_beta`

```text
revelle_beta(data, *, missing="pairwise", method="auto", max_splits=10_000_000,
             hadamard_power=2) -> RevelleBetaResult
```

Revelle (1979) の β、すなわち最悪の折半係数。定義は Bauer (2026) による。項目数 $p$、項目の相関行列 $R$、項目の
集合 $j$ と $j'$（$p_j$ 項目と $p_{j'}$ 項目。項目数は問わない）への分け方について、
$\beta=\min_{(j,j')}\dfrac{\lVert R_{jj'}\rVert_{1,1}/(p_jp_{j'})}{\lVert R\rVert_{1,1}/p^2}$。
2 つの集合のあいだの相関の絶対値の平均を、$R$ の全要素（対角の 1 を含む）の絶対値の平均で割り、$2^{p-1}-1$ 通りの
分け方すべてにわたって最小にしたものである。相関がすべて等しいとき、β は標準化 α に等しい。項目が互いに関連の
弱いクラスタに分かれるほど、または 1 つの項目だけがほかとの関連が弱いとき、β は α より小さくなる。

| 引数 | 既定値 | 説明 |
|---|---|---|
| `missing` | `"pairwise"` | `"pairwise"`（ペアワイズの共分散を相関に基準化する）または `"listwise"` |
| `method` | `"auto"` | `"exhaustive"`: すべての分け方を調べるので β は厳密。`"hcsvd"`: HC-SVD（Bauer, 2026）による分け方の候補を調べる。`"auto"`: 分け方が `max_splits` 以下なら全列挙、それより多ければ HC-SVD |
| `max_splits` | `10_000_000` | 列挙する分け方の数の上限（24 項目で 8,388,607）。これを超えると `"auto"` は HC-SVD に切り替え、`"exhaustive"` は例外を投げる |
| `hadamard_power` | `2` | HC-SVD の候補を与える疎な固有ベクトルを求めるときの、相関行列の要素ごとのべき |

- β は `guttman_lambda().min_split_half` ではない。そちらは、共分散行列の上で、項目数の等しい半分ずつへの分け方に
  わたる $4\sigma_{AB}/\sigma_X^2$ の最小である（psych の `splitHalf()$minrb`）。β は相関行列の上で定義されるので
  標準化した項目についての係数であり、2 つの集合の項目数は問わない。
- 定義は相関の絶対値を使う。項目を逆転しても β も最悪の分け方も変わらないので、ここでは逆転項目を採点し直さなくて
  よい。負の相関はその大きさで数えられる。
- HC-SVD の探索は、相関行列の固有ベクトルの疎な近似の、0 の成分と 0 でない成分を分け方の候補にし、そのあと係数が
  下がるかぎり項目を 1 つずつ反対の集合へ移す。最悪の分け方を必ず見つけるのは、その分け方を知らなければ確かめ
  られない条件（Bauer, 2026, 定理 2.2）のもとでだけである。一般にはその値は β の上界で（たいていは β に等しいか
  近い）、`exhaustive` は `False` になる。

blox: `bd.approx()` と `hc.beta()`。

### `RevelleBetaResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `beta` | float | 見つかった最小の係数。`exhaustive` のときは β、そうでなければ β を下回らない値 |
| `split` | tuple of list[str] | 最悪の分け方の 2 つの項目の集合。最初の項目は第 1 の集合に入る |
| `between_correlation` | float | その分け方の 2 つの集合のあいだの相関の絶対値の平均 |
| `mean_correlation` | float | 相関行列の全要素（対角の 1 を含む）の絶対値の平均 |
| `n_splits`, `exhaustive` | int, bool | 評価した分け方の数（HC-SVD では候補の数で、重複を含む）と、それが分け方のすべてかどうか |
| `n_items`, `n_obs` | int | 項目数と、使った回答者数 |

### `reliability_standard_errors`

```text
reliability_standard_errors(data, *, first_half=None, missing="listwise",
                            confidence_level=0.95) -> ReliabilitySEResult
```

分布によらない標準誤差と Wald の信頼区間（van der Ark, 2025）。対象は Guttman の $\lambda_1$ と $\lambda_2$、α 係数
（$\lambda_3$）、Spearman–Brown の折半係数と、項目ごとの項目–残り相関、その項目を除いたときの α。観測された回答
パターンの度数 $\mathbf n$ が多項分布に従うことだけを仮定する。係数 $\hat\theta = g(\mathbf n)$ のヤコビ行列を $G$
とすると、デルタ法により $\widehat{\operatorname{Var}}(\hat\theta) = G\,(D(\mathbf n) - \mathbf n \mathbf n^\top / N)\,
G^\top$ となる。回答者ごとに書くと、$\mathbf z_n$ を中心化した項目得点、$C$ を共分散行列、
$\Gamma = \partial g / \partial C$ として

$$\widehat{\mathrm{SE}}(\hat\theta) = \sqrt{\sum_n e_n^2 - \frac{1}{N} \Bigl(\sum_n e_n\Bigr)^2},
\qquad e_n = \frac{\mathbf z_n^\top \Gamma\, \mathbf z_n - \operatorname{tr}(\Gamma C)}{N - 1}.$$

項目数を $k$、$t = \operatorname{tr} C$、$\sigma_X^2 = \mathbf 1^\top C \mathbf 1$、$C^*$ を $C$ の対角を 0 にした行列、
$q = \sqrt{\tfrac{k}{k-1} \sum_{i \ne j} c_{ij}^2}$ として

$$\Gamma_{\lambda_1} = \frac{t}{\sigma_X^4} \mathbf 1 \mathbf 1^\top - \frac{1}{\sigma_X^2} I, \qquad
\Gamma_{\alpha} = \frac{k}{k-1} \Gamma_{\lambda_1}, \qquad
\Gamma_{\lambda_2} = \Gamma_{\lambda_1} + \frac{k}{k-1} \frac{C^*}{q\, \sigma_X^2}
- \frac{q}{\sigma_X^4} \mathbf 1 \mathbf 1^\top,$$

相関 $r$ の 2 つの得点 $A$、$B$（2 つの半分、または項目とほかの項目の合計）については

$$e_n^{(r)} = \frac{1}{N-1} \Bigl(\frac{a_n b_n}{S_A S_B} - \frac{r\, a_n^2}{2 S_A^2}
- \frac{r\, b_n^2}{2 S_B^2}\Bigr), \qquad e_n^{(\rho_{SB})} = \frac{2}{(1 + r)^2}\, e_n^{(r)},
\qquad \rho_{SB} = \frac{2r}{1 + r}.$$

区間は $\hat\theta \pm z_{1-\gamma/2}\, \widehat{\mathrm{SE}}$ で、1 で切らない。推定値は、完全データでは
[`guttman_lambda`](#guttman_lambda)、[`coefficient_alpha`](#coefficient_alpha)、[`split_half`](#split_half)、
[`item_analysis`](#item_analysis) の値に等しい。

- `first_half`: 折半係数の第 1 の半分の項目。`split_half()` と同じ（既定は奇数番目と偶数番目）。
- `missing`: `"listwise"` だけ。標準誤差は完全な回答パターンの度数について導かれているので、不完全な行は除き、
  `"pairwise"` は例外になる。
- `coefficient_alpha()` の **Feldt の区間**は、α の背後にある分散分析モデルと得点の正規性を仮定する。この区間は
  どちらも仮定しない。α については、標準誤差は Maydeu-Olivares, Coffman & Hartmann (2007) の漸近的に分布に
  よらない標準誤差である。
- どちらも大標本での結果である。回答者が少ないときや、パラメータ空間の境界の近く（係数が 1 に近い、項目の分散が
  ほとんどない）では、Wald の区間の被覆率は名目の水準に届かない。
- 標準誤差が 0（推定値が変動しえない。たとえば 2 つの半分の相関が 1）か定義できない（NaN: 2 つの半分の相関が
  $-1$、項目間の共分散がすべて 0 のときの $\lambda_2$、分散のない残りの得点）ときは、そのまま返して
  `FlexpycttWarning` を出す。
- $\lambda_4$、$\lambda_5$、$\lambda_6$、Revelle の β には標準誤差がない。データについての最大や最小をとるので、
  デルタ法が使えない。

項目が 2 つ未満、分散のない項目・半分の得点・合計得点、完全な行が 2 つ未満、`first_half` が項目の真部分集合で
ない、`missing` が `"listwise"` 以外、`confidence_level` が (0, 1) の外のときは `SpecificationError`。

著者の R 関数（Open Science Framework の `seFunctions.R`、osf.io/y3bae。相対 $10^{-11}$ で一致）、論文の 2 段階の
手続きを数値微分のヤコビ行列で行ったもの（numDeriv）、飽和モデルで係数を定義パラメータとしたときの lavaan の
頑健な標準誤差と照合している。

### `ReliabilitySEResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 係数ごとに 1 行（`lambda1`、`lambda2`、`alpha`、`spearman_brown`）: `estimate`、`se`、`lower`、`upper` |
| `item_rest` | DataFrame | 項目ごとに 1 行、列は同じ: 項目とほかの項目の合計との相関 |
| `alpha_if_deleted` | DataFrame | 項目ごとに 1 行、列は同じ: ほかの項目の α（2 項目のときは NaN） |
| `halves` | tuple of list[str] | `spearman_brown` のもとになった 2 つの半分の項目 |
| `confidence_level` | float | 区間の水準 |
| `n_items`, `n_obs` | int | 項目数と、使った回答者数（完全な行） |

### `bayesian_reliability`

```text
bayesian_reliability(data, *, coefficients=("alpha", "lambda2", "omega"), n_draws=1000,
                     n_chains=4, n_burn_in=200, thin=1, credible_level=0.95, interval="hpd",
                     missing="listwise", prior=None, rng=None) -> BayesianReliabilityResult
```

1 回のテスト実施から求める信頼性係数のベイズ推定（Pfadt et al., 2022）。α、Guttman の $\lambda_2$ と $\lambda_6$、
1 因子モデルの ω について、事後標本、事後平均、信用区間を返す。項目得点は多変量正規分布に従うとする。

**α、$\lambda_2$、$\lambda_6$** は項目の共分散行列 $\Sigma$ の関数である。正規・逆ウィシャート事前分布
$(\boldsymbol\mu, \Sigma) \sim NW^{-1}(\boldsymbol\mu_0, \kappa_0, \Psi, \nu_0)$、回答者 $n$ 人、項目平均
$\bar{\mathbf x}$、$S = \sum_i (\mathbf x_i - \bar{\mathbf x})(\mathbf x_i - \bar{\mathbf x})^\top$ のとき

$$\Sigma \mid X \sim W^{-1}(\Psi_n, \nu_n), \qquad
\Psi_n = \Psi + S + \frac{\kappa_0 n}{\kappa_0 + n}
(\bar{\mathbf x} - \boldsymbol\mu_0)(\bar{\mathbf x} - \boldsymbol\mu_0)^\top, \qquad
\nu_n = \nu_0 + n,$$

であり、$\Sigma$ を 1 つ引くごとに、[`guttman_lambda`](#guttman_lambda) の式で各係数が 1 つ得られる（α は
$\lambda_3$）。この標本は互いに独立である。

**ω** は、項目平均で中心化した得点についての 1 因子モデル $x_{ij} = \lambda_j f_i + \varepsilon_{ij}$、
$f_i \sim N(0, \phi)$、$\varepsilon_{ij} \sim N(0, \psi_j)$ から求める。事前分布は $\phi \sim W^{-1}(R_0, p_0)$、
$\psi_j^{-1} \sim \Gamma(\alpha_0, \beta_0)$（形状とレート）、$\lambda_j \mid \psi_j \sim N(\lambda_0, \psi_j h_0)$
（Lee, 2007）。サンプラーの 1 回の更新では

$$\begin{aligned}
f_i &\sim N\Bigl(v \sum_j \lambda_j x_{ij} / \psi_j,\; v\Bigr), \quad
v = \Bigl(\phi^{-1} + \sum_j \lambda_j^2 / \psi_j\Bigr)^{-1}, \qquad
\mathbf f \leftarrow \mathbf f / \operatorname{sd}(\mathbf f), \\
\phi &\sim W^{-1}(\mathbf f^\top \mathbf f + R_0,\; n + p_0), \\
\psi_j^{-1} &\sim \Gamma\bigl(n / 2 + \alpha_0,\; \beta_j\bigr), \quad
\beta_j = \beta_0 + \tfrac12 \bigl(\mathbf x_j^\top \mathbf x_j - m_j^2 / a + \lambda_0^2 / h_0\bigr), \\
\lambda_j &\sim N\bigl(m_j \sqrt\phi,\; \psi_j a\bigr), \quad
a = (h_0^{-1} + \mathbf f^\top \mathbf f)^{-1}, \quad
m_j = a (\lambda_0 / h_0 + \mathbf f^\top \mathbf x_j),
\end{aligned}$$

を引き、残した更新ごとに $\omega = (\sum_j \lambda_j)^2 / \bigl((\sum_j \lambda_j)^2 + \sum_j \psi_j\bigr)$ を
求める。因子得点をその標準偏差で割るのは、因子の尺度を決めるためである。これは論文の工夫で、条件付き分布からの
標本ではない。したがってこの連鎖は公表されたアルゴリズムであり、厳密なギブスサンプラーではない。連鎖の初期値は
事前分布から引く。

- `coefficients`: `"alpha"`、`"lambda2"`、`"lambda6"`、`"omega"` から選ぶ。
- `n_draws`、`n_chains`: 連鎖ごとに残す標本の数と、連鎖の数（既定では標本 4,000 個）。共分散行列の標本は独立で、
  連鎖の形に並べるだけである。`n_burn_in` と `thin` は ω のサンプラーに適用する。
- `credible_level`、`interval`: 区間は最高事後密度区間（`"hpd"`。標本のその割合を含む最も短い区間。峰が 1 つで
  あることを前提にする）か、等裾区間（`"equal_tailed"`。$(1 \mp c) / 2$ 分位点のあいだ）。
- `missing`: `"listwise"` だけ。事後分布もサンプラーも完全データのものなので、不完全な行は除き、`"pairwise"` は
  例外にする。
- `prior`: [`BayesianReliabilityPrior`](#bayesianreliabilityprior)。既定値は論文のもの。弱い事前分布だが、標本が
  小さいと事後平均は標本での推定値より低くなる。
- `rng`: `numpy.random.Generator` かシード。同じシードは同じ標本を与える。α の標本は、ω を求めるかどうかに
  よらない。
- **ほかの区間との違い**。信用区間は、このデータ、正規モデル、事前分布を前提にした、係数についての言明である。
  標本を使えば「α が 0.8 を超える確率は?」といった問いに答えられる（`probability()`）。
  [`reliability_standard_errors`](#reliability_standard_errors) の Wald の区間は分布を仮定しない。
  [`coefficient_alpha`](#coefficient_alpha) の Feldt の区間は、正規な得点と分散分析モデルを仮定する。カテゴリの
  少ない項目得点は正規分布ではない。論文は連続量として扱い、これを限界として挙げている。
- **この ω は [`coefficient_omega`](#coefficient_omega) とは別の量である**。あちらは相関行列に重みなし最小二乗で
  当てはめた、標準化した項目についての値。こちらは採点したままの項目の合計についての値である。事前分布は項目得点の
  尺度の上にあるので、項目に定数を掛けると ω はわずかに変わる。
- HPD 区間の端は事後平均より不安定で、標本 4,000 個では小数第 3 位が実行ごとに動く。`diagnostics` に平均の
  モンテカルロ標準誤差がある。
- 最大下界（glb）と $\lambda_4$ は提供しない（前者は標本ごとに半正定値計画を解く必要がある。論文では、どちらも
  偏りが大きかった）。

項目が 2 つ未満（ω は 3 つ未満）、分散のない項目、完全な行が少なすぎる、知らない係数や重複した係数、範囲外の
回数や水準、`missing` が `"listwise"` 以外、不正な事前分布、事後の尺度行列が正定値でない（既定の事前分布では、
完全な行が項目より多くない、または項目が線形従属）ときは `SpecificationError`。ある係数の分割 $\hat R$ が 1.1 を
超えると `ConvergenceWarning` を出す。

著者の R パッケージ Bayesrel（`strel()`、ケースごとに標本 99,000 個。α、$\lambda_2$、ω の事後平均・標準偏差・分位点が
モンテカルロ標準誤差の 5 倍以内。既定の事前分布と別の事前分布で）、base R（共分散行列の事後分布。`rWishart()` の
標本 400,000 個による α、$\lambda_2$、$\lambda_6$。論文の式から R で書いた ω のサンプラー）、coda（`HPDinterval()`）、
論文が例について印刷している数値と照合している。Bayesrel との違い: Bayesrel の $\lambda_6$ は各標本の相関行列の
もので、こちらは共分散行列のもの（`guttman_lambda()` と同じ）。Bayesrel の既定値は反復 1,000 回の連鎖 3 本で
バーンイン 50。Bayesrel は欠測をサンプラーの中で補完する。Bayesrel にある最大下界（glb）と $\lambda_4$ は、
ここにはない。

### `BayesianReliabilityResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 係数ごとに 1 行: 事後分布の `mean`、`median`、`sd` と、信用区間の端 `lower`、`upper` |
| `diagnostics` | DataFrame | 係数ごとに 1 行: 分割 $\hat R$（`rhat`）、有効標本サイズ（`ess`）、平均のモンテカルロ標準誤差（`mcse`）。Gelman et al. (2013) による |
| `draws` | DataFrame | 事後標本: 係数ごとに 1 列。行は `chain` と `draw` で索引する |
| `prior` | BayesianReliabilityPrior | 使った事前分布（既定値を埋めたもの） |
| `posterior_scale`, `posterior_df` | DataFrame, float | 共分散行列の逆ウィシャート事後分布の $\Psi_n$ と $\nu_n$ |
| `credible_level`, `interval` | float, str | 信用区間の水準と種類 |
| `n_chains`, `n_draws`, `n_burn_in`, `thin` | int | 連鎖の数、連鎖ごとに残した標本の数、バーンイン、間引き |
| `n_items`, `n_obs` | int | 項目数と、使った回答者数（完全な行） |

`probability(coefficient, *, lower=-inf, upper=inf)` は、係数が `lower` と `upper` のあいだにある事後確率
（そのあいだに入る標本の割合。両端は含まない）を返す。

### `BayesianReliabilityPrior`

```text
BayesianReliabilityPrior(covariance_scale=1e-10, covariance_df=None, mean=0.0,
                         mean_precision=1e-10, factor_scale=None, factor_df=None,
                         residual_shape=2.0, residual_rate=1.0, loading_mean=0.0,
                         loading_scale=1.0)
```

[`bayesian_reliability`](#bayesian_reliability) の事前分布。既定値は Pfadt et al. (2022) のもの。事前分布は項目得点の
尺度の上にある。

| フィールド | 記号 | 説明 |
|---|---|---|
| `covariance_scale` | $\Psi$ | 共分散行列の逆ウィシャート事前分布の尺度行列。数 $c$ は $c I_k$ を表す。既定値 $10^{-10}$ は論文の $(\kappa_0^{-1} I_k)^{-1}$。`1.0` なら事前の尺度は $I_k$ |
| `covariance_df` | $\nu_0$ | その自由度。$k - 1$ より大きい（既定値は項目数 $k$） |
| `mean`, `mean_precision` | $\boldsymbol\mu_0$, $\kappa_0$ | 項目の事前平均（数、または項目ごとの値）と、その重み（回答者の人数を単位とする） |
| `factor_scale`, `factor_df` | $R_0$, $p_0$ | 因子分散の逆ウィシャート事前分布（既定値は $k$ と $k + 2$） |
| `residual_shape`, `residual_rate` | $\alpha_0$, $\beta_0$ | 残差の精度 $\psi_j^{-1}$ のガンマ事前分布 |
| `loading_mean`, `loading_scale` | $\lambda_0$, $h_0$ | 負荷量の正規事前分布 $N(\lambda_0, \psi_j h_0)$。平均を 0 以外にすると因子の符号についての対称性がなくなる。そのとき ω の事後分布は峰を 2 つ持つことがあり、連鎖は初期値に近い峰にとどまる |

### `hierarchical_omega`

```text
hierarchical_omega(data, *, n_factors=3, rotation="oblimin", method="uls",
                   correlation="pearson", missing="pairwise", normalize=False,
                   n_starts=1, rng=None) -> HierarchicalOmegaResult
```

Schmid–Leiman 解による階層的 ω（$\omega_h$）と ω total（$\omega_t$）（McDonald, 1999; Zinbarg, Revelle, Yovel & Li,
2005）。項目の相関行列 $R$ に `n_factors` 個の因子を当てはめ（[`efa`](#efa)）、斜交回転する
（[`factor_rotation`](#factor_rotation)）。そこから [`schmid_leiman`](#schmid_leiman) が、一般因子への負荷量 $g_j$ と
群因子への負荷量 $f^*_{jr}$ を求める。$s_j=\operatorname{sign}(g_j)$、$u_j^2$ を 1 次の解の独自性として、

$$
\omega_h=\frac{(\sum_j s_jg_j)^2}{\mathbf s^\top R\,\mathbf s},\qquad
\omega_t=1-\frac{\sum_j u_j^2}{\mathbf s^\top R\,\mathbf s},\qquad
\mathrm{ECV}=\frac{\sum_j g_j^2}{\sum_j g_j^2+\sum_{j,r}f^{*2}_{jr}} .
$$

$\omega_h$ は、（標準化した項目の）合計得点の分散のうち、一般因子による割合である。$\omega_t$ はすべての共通因子に
よる割合で、因子モデルが成り立つときの合計得点の信頼性の推定値になる。$\omega_h$ は信頼性の下界ではない。合計が
どこまで 1 つのものを測っているかを表す。psych の `omega(nfactors = , fm = "minres", rotate = "oblimin")`
（`omega_h`、`omega.tot`、`ECV`、`schmid$sl`、`omega.group`）と同じ。

- `n_factors`（既定は 3）は群因子の数。3 つ以上なら一般因子が識別される。2 つでは識別されないので、2 次の負荷量を
  等しくおき、`FlexpycttWarning` を出す。1 つなら `omega_total` は [`coefficient_omega`](#coefficient_omega) に
  なる。係数はこの数によって変わるので、ふつうの因子分析と同じように選ぶ。
- `rotation` は `"oblimin"`（quartimin。既定）、`"geomin"`、`"promax"` のどれか。直交回転では一般因子が残らないので
  受けつけない。`normalize`、`n_starts`、`rng` は [`factor_rotation`](#factor_rotation) のもの。`method` は `"uls"` か
  `"ml"`。
- `correlation` は `"pearson"` か `"polychoric"`（既定の設定の [`polychoric`](#polychoric)。0 / 1 の項目では
  テトラコリック相関）。`missing` は `"pairwise"` か `"listwise"`。正定値でない行列は平滑化し、
  `NotPositiveDefiniteWarning` を出す。
- 一般因子への負荷量が負の項目は、和の中で反転し（$s_j=-1$）、`FlexpycttWarning` を出して `reversed_items` に
  挙げる。表には採点したままの項目の負荷量を示す。
- `n_starts` を与えなければ、回転は回転しない解から出発し、収束するまで回す。psych の `omega()` は回転を緩い
  許容差で止めるので、結果は psych と $10^{-5}$ 程度で一致する。

### `HierarchicalOmegaResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `omega_hierarchical` | float | $\omega_h$ |
| `omega_total` | float | $\omega_t$ |
| `explained_common_variance` | float | ECV。共通分散のうち一般因子の割合 |
| `table` | DataFrame | 項目ごとの Schmid–Leiman の負荷量: `general`、群因子、`communality`、`uniqueness`、`general_share` |
| `group` | DataFrame | 群因子ごとに、その因子への負荷がいちばん大きい項目について: `n_items`、`omega_total`、`omega_general`、`omega_group`（それらの合計の分散のうち、すべての因子、一般因子、群因子による割合） |
| `loadings`, `factor_correlations` | DataFrame | 1 次の斜交解 |
| `second_order_loadings` | Series | 1 次因子の一般因子への負荷量 |
| `correlation` | DataFrame | 因子を当てはめた相関行列（採点したままの項目） |
| `reversed_items` | tuple of str | 和の中で反転した項目 |
| `method`, `rotation` | str | 与えたとおり |
| `converged`, `heywood` | bool | すべての段階が収束したか。1 次または 2 次の解の独自性が境界にあるか |
| `n_factors`, `n_items`, `n_obs` | int | 群因子の数、使った項目と回答者の数 |

## 条件付き測定標準誤差

インポート: `from flexpyctt import conditional_sem`。合計得点ごと、および尺度得点ごとの測定の標準誤差
（[ガイド 6 節](guide.ja.md#6-信頼性の下界と条件付き測定標準誤差)）。

### `conditional_sem`

```text
conditional_sem(data, *, method="lord", parts=None, degree=2, reliability=None,
                confidence_level=None, strata=None, n_replications=1000, rng=None,
                scale=None, scale_method=None, half_width=None) -> CSEMResult
```

$J$ 項目の合計得点 $x$ ごとの条件付き測定標準誤差（CSEM）: $\mathrm{CSEM}(x)=\sqrt{\hat\sigma^2_{E\mid x}}$。
合計得点には全項目が必要なので、欠測のある行は除く。

| `method` | $\hat\sigma^2_{E\mid x}$ | 項目 |
|---|---|---|
| `"lord"` | $x(J-x)/(J-1)$。二項誤差モデル（Lord, 1955） | 0 / 1 |
| `"keats"` | Lord の分散に $(1-\rho_{XX'})/(1-\mathrm{KR21})$ を掛ける（Keats, 1957）。$\rho_{XX'}$ は `reliability` を与えなければ KR-20 | 0 / 1 |
| `"compound_binomial"` | Lord の分散に $1-2k/J$ を掛ける。$k$ は項目の正答率の分散 $s_p^2$ から求める Lord の $k=\dfrac{J^2(J-1)s_p^2}{2[\bar X(J-\bar X)-\sigma_X^2-Js_p^2]}$。項目の困難度が違うことを許す強真の得点モデル（Lord, 1965） | 0 / 1 |
| `"anova"` | $\frac{J}{J-1}\sum_j s^2_{j\mid x}$。合計が $x$ の回答者の中での項目の分散（Feldt, Steffen & Gupta, 1985） | 任意 |
| `"feldt_qualls"` | $k$ 個の部分得点による $\frac{k}{k-1}\sum_i[(X_{pi}-\bar X_{\cdot i})-(\bar X_{p\cdot}-\bar X_{\cdot\cdot})]^2$ の、合計が $x$ の回答者での平均（Feldt & Qualls, 1996） | 任意 |
| `"mollenkopf"` | 同じ個人ごとの推定値を、合計得点の `degree` 次の多項式に回帰する。負の当てはめ値は 0 にする（Mollenkopf, 1949） | 任意 |
| `"thorndike"` | 合計が $x$ の回答者の中での、2 つの折半テストの差の分散（Thorndike, 1951） | 任意 |
| `"bootstrap"` | 項目を `n_replications` 回再抽出（`strata` を与えれば各層の中で）したときの合計得点の分散に、$J_h$ 項目の層ごとに $J_h/(J_h-1)$ を掛けたものの、合計が $x$ の回答者での平均。`n_replications` を増やすと回答者の項目得点の分散 $\sum_hJ_hs^2_{ph}$ に近づく。0 / 1 項目で層がなければ Lord の値（Colton, Gao & Kolen, 1997。Brennan, 1998） | 任意 |

`scale`（素点から尺度得点への変換 $s(x)$）を与えると、表に尺度得点の CSEM も入る。

| `scale_method` | $\mathrm{CSEM}_S(x)$ | 使える `method` |
|---|---|---|
| `"binomial"` | $X\sim\mathrm{Binomial}(J,x/J)$ として $\sqrt{\frac{J}{J-1}\mathrm{Var}[s(X)]}$。Lord の推定値の尺度得点版（Brennan & Lee, 1999）。線形の変換なら Lord の CSEM の傾き倍 | `"lord"` |
| `"slope"` | $\bigl\lvert\frac{s(u)-s(l)}{u-l}\bigr\rvert\,\mathrm{CSEM}(x)$。$u=\min(x+C,x_{\max})$、$l=\max(x-C,x_{\min})$、$C$ は `half_width`、$x_{\min}$・$x_{\max}$ は変換の両端。Feldt & Qualls (1998) の近似法 | すべて |

| 引数 | 既定値 | 説明 |
|---|---|---|
| `data` | | 回答者 x 項目の項目得点（DataFrame または配列）。2 項目以上 |
| `method` | `"lord"` | 推定法（上の表） |
| `parts` | `None` | `"feldt_qualls"`・`"mollenkopf"`・`"thorndike"`: 各部分の項目（名前または 0 始まりの位置）。すべての項目がちょうど 1 つの部分に入り、部分の長さは等しい。既定では各項目が 1 つの部分。`"thorndike"` はちょうど 2 つの部分が必要で、既定はない |
| `degree` | `2` | `"mollenkopf"`: 多項式の次数 |
| `reliability` | `None` | `"keats"`: $\rho_{XX'}$（[0, 1)） |
| `confidence_level` | `None` | 表に信頼帯 $x\pm z\,\mathrm{CSEM}(x)$ を `lower`・`upper` として加える（得点範囲の端で打ち切らない） |
| `strata` | `None` | `"bootstrap"`: 項目を再抽出する各層の項目（名前または 0 始まりの位置）。すべての項目がちょうど 1 つの層に入り、各層は 2 項目以上。層の長さは違ってよい。既定では全体が 1 つの層 |
| `n_replications` | `1000` | `"bootstrap"`: 反復の回数（2 以上） |
| `rng` | `None` | `"bootstrap"`: `numpy.random.Generator` か整数のシード。同じシードなら同じ結果 |
| `scale` | `None` | 素点から尺度得点への変換。素点から尺度得点へのマッピングか Series、または素点 0, 1, … の尺度得点として読む列。素点は連続した整数で、表のすべての得点を含むこと。変換は非線形でも丸めてあってもよい |
| `scale_method` | `None` | `"binomial"` か `"slope"`（上の表）。既定は `method="lord"` のとき `"binomial"`（このときだけ使える）、ほかは `"slope"` |
| `half_width` | `None` | `"slope"`: $C$（正の整数）。既定は表の素点の CSEM の平均の 1.5 倍を丸めた値（1 以上） |

csemTools: `csemBinom()`, `csemFSG()`, `csemFeldtQualls()`, `csemMF()`, `csemThorndike()`、
`csemBoots()`（$J/(J-1)$ を掛けないので、その CSEM は `"bootstrap"` の $\sqrt{(J-1)/J}$ 倍）、
`scaleCSEM(method = "approx")`。`"compound_binomial"` は `csemStrong()` とは違う（`csemStrong()` は Lord の
$k$ とは別の補正を計算する）。$k$ は、合計得点の分散の分母を $N$ にしたときの betafunctions の `Lords.k()` の値である
（`Lords.k()` の分母は $N-1$）。`"binomial"` は base R と照合している。

### `CSEMResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 合計得点ごとに 1 行（インデックスは `score`）: `n`、`csem`、`confidence_level` を与えたときは `lower`・`upper`、`scale` を与えたときは `scale`・`scale_csem`。`"lord"`、`"keats"`、`"compound_binomial"` は 0 から $J$ までのすべての得点、ほかは観測された得点。`"anova"` と `"thorndike"` では、回答者が 1 人の得点の `csem` は NaN |
| `method` | str | 使った推定法 |
| `sem` | float | 推定値のある得点にわたる $\sqrt{\sum_x n_x\mathrm{CSEM}(x)^2/\sum_x n_x}$ |
| `n_items`, `n_obs` | int | 項目数と、使った（欠測のない）回答者数 |
| `reliability`, `kr21` | float または None | `"keats"`: 使った信頼性と KR-21 |
| `coefficients` | ndarray または None | `"mollenkopf"`: 多項式の係数（定数項から） |
| `confidence_level` | float または None | 信頼帯の水準（指定したとき） |
| `lord_k` | float または None | `"compound_binomial"`: Lord の $k$ |
| `n_replications` | int または None | `"bootstrap"`: 反復の回数 |
| `scale_method` | str または None | `scale` を与えたとき: `"binomial"` か `"slope"` |
| `scale_sem` | float または None | `scale` を与えたとき: 推定値のある得点にわたる $\sqrt{\sum_x n_x\mathrm{CSEM}_S(x)^2/\sum_x n_x}$ |
| `scale_reliability` | float または None | `scale` を与えたとき: $1-\mathrm{scale\_sem}^2/\sigma_S^2$。$\sigma_S^2$ は回答者の尺度得点の分散（分母 $N$）。尺度得点がばらつかなければ NaN |

## 観測得点による特異項目機能（DIF）

インポート: `from flexpyctt import mantel_haenszel, ...`。IRT モデルを使わない DIF の検出で、回答者を
観測得点でそろえ（マッチング）、マッチング得点の値ごとに群を比べる。推定済みの多母集団モデルによる DIF の検定は
flexpyirt の [`FitResult.dif`](https://takuizum.github.io/flexpyirt/ja/reference/#fitresult) を参照。

関数に共通の引数（`standardization_dif` と `sibtest` は違いを各項目に示す）:

| 引数 | 既定値 | 説明 |
|---|---|---|
| `data` | | 回答者 x 項目（DataFrame または配列）。検定する項目とマッチングに使う項目に欠測があってはならない（先にその行を除く） |
| `group` | | 各回答者の群のラベル |
| `focal` | | 焦点群のラベル（`generalized_mantel_haenszel` ではラベルのリスト）。それ以外の回答者はすべて参照群 |
| `items` | `None` | 検定する項目（既定ではすべて） |
| `anchor_items` | `None` | 合計をマッチング得点にする項目（既定ではすべて）。検定する項目は常にそれ自身のマッチング得点に含まれる |
| `matching` | `None` | 合計得点の代わりに使う外部のマッチング変数（回答者ごとに 1 つ）。`anchor_items`・`purify` とは併用できない |
| `purify` | `False` | 純化: ある段階で検出された項目を次の段階のマッチング得点から外し、検出される項目の組が繰り返すか `max_iter` に達するまで続ける |
| `max_iter` | `10` | 純化の反復の上限 |
| `p_adjust` | `"none"` | `"holm"` または `"BH"`: 最終的な p 値を検定した項目にわたって補正する。純化には補正前の p 値を使う |
| `alpha` | `0.05` | `flagged`、純化、ETS 分類の有意水準 |

マッチング得点の異なる値はそれぞれ 1 つの層になる（得点をまとめることはしない）。

### `mantel_haenszel`

```text
mantel_haenszel(data, *, group, focal, items=None, anchor_items=None, matching=None,
                purify=False, max_iter=10, p_adjust="none", alpha=0.05,
                continuity_correction=True, classification="ets") -> DIFResult
```

0 / 1 項目・2 群の Mantel–Haenszel 検定（Holland & Thayer, 1988）。マッチング得点 $k$ で正答・誤答した参照群の
人数を $A_k, B_k$、焦点群の人数を $C_k, D_k$、$k$ の人数を $T_k$ として

$$\chi^2_{MH}=\frac{\big(\lvert\sum_kA_k-\sum_kE(A_k)\rvert-\tfrac12\big)^2}{\sum_k\operatorname{Var}(A_k)},\qquad
\hat\alpha_{MH}=\frac{\sum_kA_kD_k/T_k}{\sum_kB_kC_k/T_k},\qquad \Delta_{MH}=-2.35\ln\hat\alpha_{MH}.$$

$\hat\alpha_{MH}>1$（$\Delta_{MH}<0$）は項目が参照群に有利であることを表す。$\ln\hat\alpha_{MH}$ の標準誤差は
Phillips & Holland (1987) による。`continuity_correction=False` で $\tfrac12$ を引かない。ETS 分類
（`classification="ets"`）: $\lvert\Delta_{MH}\rvert<1$ または $\chi^2_{MH}$ が有意でなければ（`adj_p` で判定するので、
B と C の項目は必ず `flagged`）**A**、$\lvert\Delta_{MH}\rvert\ge1.5$ かつ片側検定で 1 より有意に大きければ
（$(\lvert\Delta_{MH}\rvert-1)/SE>z_{1-\alpha}$。`alpha=0.05` で 1.645）**C**、
それ以外は **B**。`classification="effect_size"` は閾値 1 と 1.5 だけを使う（difR が表示する分類）。

`table` の列: `item`, `chi2`, `odds_ratio`, `log_odds_ratio`, `log_odds_ratio_se`, `delta`, `delta_se`,
`ets_class`, `p`, `adj_p`, `flagged`。

### `mantel`

```text
mantel(data, *, group, focal, items=None, anchor_items=None, matching=None, purify=False,
       max_iter=10, p_adjust="none", alpha=0.05) -> DIFResult
```

順序のある多値項目・2 群の Mantel (1963) の検定。焦点群の項目得点の和を、マッチング得点を与えたときの期待値と
比べる（$df=1$。0 / 1 項目では連続修正なしの $\chi^2_{MH}$ に等しい）。効果量は Liu & Agresti (1996) の累積共通
オッズ比で、$\hat\alpha_{MH}$ と同じ向き（1 より大きいと参照群に有利。0 / 1 項目では $\hat\alpha_{MH}$ に等しい）に
し、その対数の Liu & Agresti (1996) の式 (3) による標準誤差をつける。層が少数で大きくても、（合計得点でマッチング
したときのように）小さな層が多数あっても妥当な推定量である。

`table` の列: `item`, `chi2`, `df`, `cumulative_odds_ratio`, `log_cumulative_odds_ratio`,
`log_cumulative_odds_ratio_se`, `p`, `adj_p`, `flagged`。

### `generalized_mantel_haenszel`

```text
generalized_mantel_haenszel(data, *, group, focal, items=None, anchor_items=None,
                            matching=None, purify=False, max_iter=10, p_adjust="none",
                            alpha=0.05) -> DIFResult
```

複数の焦点群（`focal` はリスト）や順序のないカテゴリのための一般化 Mantel–Haenszel 検定（Somes, 1986;
Penfield, 2001）。各層の群 x カテゴリの表を周辺度数を与えたときの期待値と比べ、$G$ 群・観測された $C$ カテゴリ
で $df=(G-1)(C-1)$。焦点群が 1 つで 0 / 1 項目なら連続修正なしの $\chi^2_{MH}$ に等しい。

`table` の列: `item`, `chi2`, `df`, `p`, `adj_p`, `flagged`。

### `logistic_dif`

```text
logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
             purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
             test="likelihood_ratio") -> DIFResult
```

0 / 1 項目・2 群のロジスティック回帰による DIF（Swaminathan & Rogers, 1990）。マッチング得点を $S$、焦点群の
指示変数を $G$ として、モデル $\operatorname{logit}P(x=1)=\beta_0+\beta_1S$ $(M_0)$、$+\beta_2G$ $(M_1)$、
$+\beta_3SG$ $(M_2)$ を最尤法で推定する。`kind="both"` は $M_0$ と $M_2$（$df=2$）、`"uniform"` は $M_0$ と
$M_1$、`"non_uniform"` は $M_1$ と $M_2$（$df=1$）を比べる。`test` は `"likelihood_ratio"` または `"wald"`
（大きいほうのモデルで加えた係数の Wald 検定）。効果量は Nagelkerke の $R^2$ の差（Zumbo, 1999）で、
$\Delta R^2$ だけによる Zumbo & Thomas（区切り 0.13、0.26）と Jodoin & Gierl（0.035、0.07）の A / B / C 分類を
つける。外部の `matching` は連続変数でもよい。

`table` の列: `item`, `chi2`, `df`, `delta_r2`, `zumbo_thomas_class`, `jodoin_gierl_class`,
`group_coefficient`, `group_coefficient_se`, `interaction_coefficient`, `interaction_coefficient_se`
（大きいほうのモデルの $G$ と $SG$ の係数。その項がなければ NaN）, `p`, `adj_p`, `flagged`。回帰が収束しない
とき（分離など）は `ConvergenceWarning` を出す。

### `ordinal_logistic_dif`

```text
ordinal_logistic_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
                     purify=False, max_iter=10, p_adjust="none", alpha=0.05, kind="both",
                     test="likelihood_ratio", pseudo_r2="nagelkerke") -> DIFResult
```

順序のある項目・2 群の順序ロジスティック回帰による DIF（Zumbo, 1999; French & Miller, 1996）。カテゴリが 3 つ以上の
項目のための `logistic_dif()` にあたる。項目の観測された得点を $c_0<\dots<c_{m-1}$、マッチング得点を $S$、焦点群の
指示変数を $G$ として、比例オッズモデル $\operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S$ $(M_0)$、
$+\beta_2G$ $(M_1)$、$+\beta_3SG$ $(M_2)$（$k=1,\dots,m-1$）を最尤法で推定する。`kind` と `test` は
`logistic_dif()` と同じ: `"both"` は $M_0$ と $M_2$（$df=2$）、`"uniform"` は $M_0$ と $M_1$、`"non_uniform"` は
$M_1$ と $M_2$（$df=1$）を、尤度比統計量、または大きいほうのモデルで加えた係数の Wald 統計量で比べる。
$\beta_2<0$ は、マッチング得点が同じ参照群の回答者に比べて、焦点群の回答者が各カテゴリに達するオッズが低い
（モデルに交互作用があるときは $S=0$ で）こと、つまり項目が焦点群に難しいことを表す。係数の符号は
`MASS::polr()`、`ordinal::clm()` と同じで、それらのしきい値は $-\alpha_k$ にあたる。標準誤差と Wald 統計量は、
この 2 つと同じく観測情報行列による（VGAM と difR は期待情報行列を使うので、Wald 統計量が数 % 違う）。

項目のカテゴリは、観測された異なる得点を小さい順に並べたもの。得点は $0,\dots,m-1$ でなくてよく、項目のモデルに
入るのは順序だけで、だれも取らなかった得点はカテゴリにしない。カテゴリが 2 つなら結果は `logistic_dif()` と
同じになる。外部の `matching` は連続変数でもよい。

`pseudo_r2` は効果量 `delta_r2`（2 つのモデルの差）を選ぶ: `"nagelkerke"`（既定。しきい値だけのモデルに対する
Nagelkerke の $R^2$。`logistic_dif()` と同じ）、または `"mckelvey_zavoina"`
（$\widehat{\operatorname{Var}}(\hat\eta)/[\widehat{\operatorname{Var}}(\hat\eta)+\pi^2/3]$。$\hat\eta$ はしきい値を
除いた線形予測子。Zumbo, 1999 が順序のある項目に薦める指標）。後者は項を加えても増えるとは限らないので、差が
わずかに負になることがある。分類 A / B / C は $\Delta R^2$ だけにより、Zumbo & Thomas（区切り 0.13、0.26）と
Jodoin & Gierl（0.035、0.07。0 / 1 項目について導かれたもの）の 2 つをつける。

`table` の列（`logistic_dif()` と同じ）: `item`, `chi2`, `df`, `delta_r2`, `zumbo_thomas_class`,
`jodoin_gierl_class`, `group_coefficient`, `group_coefficient_se`, `interaction_coefficient`,
`interaction_coefficient_se`（大きいほうのモデルの $G$ と $SG$ の係数。その項がなければ NaN）, `p`, `adj_p`,
`flagged`。回帰が収束しないとき（分離など）は `ConvergenceWarning` を出す。観測された得点が 1 つしかない項目は
統計量が NaN になり、`FlexpycttWarning` を出す。

`ordinal::clm()`、`MASS::polr()`、`VGAM::vglm()`（推定値、標準誤差、対数尤度）、`DescTools::PseudoR2()` と
`VGAM::R2latvar()`（2 つの $R^2$）、difR の `difPolyLogistic()`（尤度比統計量、フラグ、純化）と照合した。difR との
違いは 2 つ: difR の Wald 統計量は期待情報行列を使う。difR の `deltaR2` はここの 2 つの $R^2$ のどちらとも別の
量である。

### `standardization_dif`

```text
standardization_dif(data, *, group, focal, items=None, anchor_items=None, matching=None,
                purify=False, max_iter=10, weights="focal", threshold=0.1) -> DIFResult
```

0 / 1 項目・2 群の標準化法による DIF（Dorans & Kulick, 1986）。マッチング得点 $s$ での焦点群・参照群の正答率を
$P_{Fs}, P_{Rs}$ として、両群がいる得点にわたり
$\mathrm{STD\ P\text{-}DIF}=\sum_sK_s(P_{Fs}-P_{Rs})/\sum_sK_s$。`weights` は $K_s$ を $s$ での焦点群
（`"focal"`）、参照群（`"reference"`）、全体（`"total"`）の人数にする。負の値は、その項目が焦点群にとって
難しいことを表す。`p_focal` と `p_reference` は $P_F$ と、参照群の正答率を焦点群の得点分布に標準化した
$P_R^{*}$。`odds_ratio` は $[P_R^{*}/(1-P_R^{*})]/[P_F/(1-P_F)]$、`delta` はその対数の $-2.35$ 倍
（Dorans & Holland, 1993）。検定はなく、`p_adjust` と `alpha` もない。項目は（純化でも）
$\lvert\mathrm{STD\ P\text{-}DIF}\rvert>$ `threshold` のときに検出される。効果量の分類は 0.05 以下が A、
0.10 以下が B、それを超えると C（Dorans, Schmitt & Bleistein, 1992）。difR: `difStd()`。

`table` の列: `item`, `std_p_dif`, `p_focal`, `p_reference`, `odds_ratio`, `delta`,
`effect_size_class`, `flagged`。

### `standardized_mean_difference`

```text
standardized_mean_difference(data, *, group, focal, items=None, anchor_items=None,
                             matching=None, purify=False, max_iter=10, p_adjust="none",
                             alpha=0.05) -> DIFResult
```

順序のある項目・2 群の標準化平均差（Dorans & Schmitt, 1991）。STD P-DIF を 3 つ以上の値をとる項目得点に広げた
もの。マッチング得点 $k$ での項目得点の平均を $\bar x_{Fk}, \bar x_{Rk}$、両群がいる得点にわたる重みを
$w_k=n_{Fk}/\sum_kn_{Fk}$ として、$\mathrm{SMD}=\sum_kw_k(\bar x_{Fk}-\bar x_{Rk})$。負の値は、その項目が焦点群に
とって難しいことを表す。標準誤差は Mantel の超幾何モデルによる Zwick & Thayer (1996) のもの:
$\operatorname{Var}(\mathrm{SMD})=\sum_kw_k^2(1/n_{Fk}+1/n_{Rk})^2\operatorname{Var}(F_k)$。
$\operatorname{Var}(F_k)$ は `mantel` が使う焦点群の得点和の分散。`z` は $\mathrm{SMD}/SE$ で、`p` は両側の正規
確率。`effect_size` は SMD を全回答者での項目の標準偏差で割ったもので、効果量だけによる分類は絶対値が 0.17 以下で
A、0.25 以下で B、それを超えると C（Zwick, Thayer & Mazzeo, 1997）。0 / 1 項目では SMD は焦点群の重みによる
`standardization_dif` の `std_p_dif` に等しい。

`table` の列: `item`, `smd`, `se`, `z`, `effect_size`, `effect_size_class`, `p`, `adj_p`, `flagged`。

### `sibtest`

```text
sibtest(data, *, group, focal, items=None, anchor_items=None, purify=False, max_iter=10,
        p_adjust="none", alpha=0.05, min_count=5, weights="total",
        regression_correction=True) -> DIFResult
```

2 群の一様 DIF を調べる SIBTEST。0 / 1 または順序のある項目に使える（Shealy & Stout, 1993; Chang, Mazzeo &
Roussos, 1996）。ほかの関数と違い、マッチング得点 $X$ はアンカー項目の合計から検定する項目を**除いた**もので
（ほかに 2 項目以上が必要）、外部の `matching` は使えない。$X=k$ での検定項目の平均得点を
$\bar Y_{Rk}, \bar Y_{Fk}$ として、$\hat\beta=\sum_k\hat p_k(\bar Y^{*}_{Rk}-\bar Y^{*}_{Fk})$、標準誤差は
$[\sum_k\hat p_k^2(s^2_{Rk}/N_{Rk}+s^2_{Fk}/N_{Fk})]^{1/2}$、$\chi^2=(\hat\beta/SE)^2$ は自由度 1。
$\hat\beta>0$ は、その項目が参照群に有利であることを表す。回帰補正（`regression_correction=True`）は各平均を
共通の真の得点での値に直す: $\bar Y^{*}_{gk}=\bar Y_{gk}+\hat M_{gk}(\hat V_k-\hat V_{gk})$。ここで
$\hat V_{gk}=[\bar X_g+\hat\rho_g(k-\bar X_g)]/n$（$\hat\rho_g$ は群 $g$ での $n$ 個のマッチング項目の α 係数）、
$\hat V_k$ は 2 群の平均、$\hat M_{gk}$ は隣り合う得点の間の傾き。`weights` は $\hat p_k$ を全回答者
（`"total"`）または焦点群（`"focal"`）からとる。

層を使うのは、両群に `min_count` 人を超える回答者がいて、そこでの検定項目の得点が一定でなく、観測された $X$ の
最小・最大でなく、（補正を使うときは）隣り合う 2 つの得点に両群がいる場合。mirt: `SIBTEST()`（`Jmin`,
`pk_focal`, `correction`）、difR: `difSIBTEST()`。mirt は隣の得点にいない群の平均を 0 として使うが、ここでは
その層を除く。Crossing SIBTEST と項目束は実装していない。

`table` の列: `item`, `beta`, `se`, `chi2`, `n_strata`（使った層の数）, `p`, `adj_p`, `flagged`。使える層が
ないとき `beta` は NaN。

### `DIFResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 検定した項目ごとに 1 行（列は上の各関数を参照）。`flagged` は `adj_p < alpha`（`standardization_dif` では `threshold` を超えたか） |
| `flagged_items` | list[str] | `table` で検出された項目 |
| `anchor_items` | list[str] | 最後の段階でマッチング得点を作った項目（`matching` を使ったときは空） |
| `n_iter`, `converged` | int, bool | 純化の反復回数と、検出された項目の組が繰り返したか（しなければ `ConvergenceWarning`） |
| `flag_history` | DataFrame | 各段階で検出された項目（補正前の $p<$ `alpha`。`standardization_dif` では `threshold` を超えたか）。0 行目が最初の検定 |
| `method` | str | `"mantel_haenszel"`, `"mantel"`, `"generalized_mantel_haenszel"`, `"logistic"`, `"ordinal_logistic"`, `"standardization"`, `"standardized_mean_difference"`, `"sibtest"` |

### `delta_plot`

```text
delta_plot(data, *, group, focal, items=None, threshold="normal", purify=False,
           purification="ipp1", max_iter=10, alpha=0.05,
           proportion_range=(0.001, 0.999)) -> DeltaPlotResult
```

0 / 1 項目・2 群の Angoff のデルタプロット（Angoff & Ford, 1973）。マッチング得点は使わない。各項目の群ごとの
正答率を $\Delta=4\Phi^{-1}(1-p)+13$ に変換し、点 $(\Delta_R,\Delta_F)$ を主軸 $\Delta_F=a+b\Delta_R$ で要約して、
垂線距離 $D_j=(b\Delta_{Rj}-\Delta_{Fj}+a)/\sqrt{b^2+1}$ の絶対値がしきい値を超えた項目を検出する。$D_j>0$ は、
主軸の予測より焦点群にとって易しいことを表す。欠測は NaN で、正答率はその項目に答えた回答者から求める。

| 引数 | 既定値 | 説明 |
|---|---|---|
| `items` | `None` | 分析する項目（既定ではすべて）。3 項目以上 |
| `threshold` | `"normal"` | 固定のしきい値（古典的には 1.5）、または `"normal"`: $z_{1-\alpha/2}\hat\sigma_D$。$\hat\sigma_D^2=\mathbf c^\top S\mathbf c$、$\mathbf c=(b,-1)^\top/\sqrt{b^2+1}$、$S$ はデルタの共分散行列（Magis & Facon, 2012） |
| `purify` | `False` | 検出されなかった項目で主軸を当てはめ直し、検出される項目の組が繰り返すまで続ける |
| `purification` | `"ipp1"` | 純化のあいだの正規近似のしきい値（Magis & Facon, 2013）: `"ipp1"` は最初の値を保つ。`"ipp2"` は新しい主軸と全項目の $S$ で、`"ipp3"` は新しい主軸と検出されなかった項目の $S$ で計算し直す |
| `max_iter` | `10` | 純化の反復の上限 |
| `alpha` | `0.05` | 正規近似のしきい値の水準 |
| `proportion_range` | `(0.001, 0.999)` | 正答率をこの範囲に収め、0 と 1 でもデルタが有限になるようにする |

項目の識別力の違いが小さくないと、この方法は DIF と能力の差を区別できない。小標本向けの方法である。
deltaPlotR: `deltaPlot()`、difR: `difTID()`。

### `DeltaPlotResult`

| 属性 | 型 | 説明 |
|---|---|---|
| `table` | DataFrame | 項目ごとに 1 行: `item`, `p_reference`, `p_focal`, `delta_reference`, `delta_focal`, `distance`, `flagged` |
| `flagged_items` | list[str] | `table` で検出された項目 |
| `intercept`, `slope` | float | 最後の主軸 |
| `threshold` | float | $\lvert D_j\rvert$ に対する最後のしきい値 |
| `anchor_items` | list[str] | 最後の主軸の当てはめに使った項目 |
| `n_iter`, `converged` | int, bool | 純化の反復回数と、検出された項目の組が繰り返したか（しなければ `ConvergenceWarning`） |
| `flag_history` | DataFrame | 各段階で検出された項目。0 行目が最初の当てはめ |

---

## 例外と警告

### `flexpyctt.errors`

`from flexpyctt.errors import ...` で使う。

#### `FlexpycttError`

flexpyctt が意図して送出するすべての例外の基底クラス。

#### `SpecificationError`

指定がそれ自体と、またはデータと矛盾している。範囲外のオプション、数値でない反応、カテゴリが 1 つしか観測されていない
項目など。計算を始める前に送出する。`FlexpycttError` と `ValueError` のサブクラス。

#### `FlexpycttWarning`

flexpyctt が出すすべての警告の基底クラス（`UserWarning` のサブクラス）。

#### `ConvergenceWarning`

収束基準を満たさずに推定が止まった（`max_iter` に達した場合など）。

#### `HeywoodWarning`

境界解に達した（相関が 1、独自性が境界にある、など）。

#### `NotPositiveDefiniteWarning`

相関行列（ペアごとに推定したポリコリック行列など）が正定値でなかったので、正定値の行列に平滑化した。または、
`guttman_lambda` で項目の共分散行列が特異だったので、`lambda6` を計算しなかった。または、
`greatest_lower_bound` で項目の共分散行列が特異だったので、線形従属な項目の独自分散を 0 にした。
