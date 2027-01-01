# 機能一覧

[English](features.md) | 日本語

flexpyctt のすべての関数を主題ごとに並べ、結果を数値で照合している R パッケージを示す。ここに載せるのは、その照合が
テストに入っている関数だけである。使い方は [ユーザーガイド](guide.ja.md)、引数と結果は
[API リファレンス](reference.ja.md) を参照。

## 相関

| 関数 | 内容 | 照合先 |
|---|---|---|
| [`polychoric()`](reference.ja.md#polychoric) | 2 段階最尤法によるポリコリック・テトラコリック相関行列。欠測は利用可能なケースで扱う。lavaan と同じ 2 x 2 表のゼロセル補正。正定値でない行列の平滑化 | lavaan `lavCor`、psych |

## 次元数

| 関数 | 内容 | 照合先 |
|---|---|---|
| [`parallel_analysis()`](reference.ja.md#parallel_analysis) | 平行分析。ポリコリックまたは Pearson 相関、PCA または SMC の固有値、並べ替えまたは正規乱数の参照データ、分位点または平均の規則 | EFAtools |
| [`velicer_map()`](reference.ja.md#velicer_map) | Velicer の最小平均偏相関（MAP）。原法と改訂版 | psych、EFA.dimensions |
| [`empirical_kaiser()`](reference.ja.md#empirical_kaiser) | 経験的カイザー基準（EKC） | EFAtools |
| [`efa()`](reference.ja.md#efa) | 探索的因子分析（ULS または ML）と適合度指標。回転なし、または varimax、quartimax、oblimin、geomin、promax で回転 | psych、EFAtools、GPArotation |
| [`factor_rotation()`](reference.ja.md#factor_rotation) | 任意の負荷行列の回転: varimax、quartimax、oblimin、geomin（勾配射影法）と promax。Kaiser の正規化と乱数の出発点。パターン、構造、因子間相関 | GPArotation、`stats::varimax`、psych、base R |
| [`schmid_leiman()`](reference.ja.md#schmid_leiman) | 斜交解の Schmid–Leiman 変換: 一般因子と群因子への負荷 | psych |
| [`hull()`](reference.ja.md#hull) | Hull 法（CAF、CFI、RMSEA） | EFAtools |
| [`comparison_data()`](reference.ja.md#comparison_data) | 比較データ法（Ruscio & Roche, 2012） | EFAtools |
| [`detect()`](reference.ja.md#detect)、[`exploratory_detect()`](reference.ja.md#exploratory_detect) | 与えた分割の条件付き共分散と DETECT・ASSI・RATIO の指標。DETECT を最大にする分割と、その交差検証 | sirt |
| [`dimtest()`](reference.ja.md#dimtest) | ブートストラップによるバイアス補正つきの DIMTEST | シミュレーション（第 1 種の誤りと検出力） |

## 古典的項目分析

| 関数 | 内容 | 照合先 |
|---|---|---|
| [`score_responses()`](reference.ja.md#score_responses) | 生の回答と正答キーから 0 / 1 の得点を作る | psych |
| [`item_analysis()`](reference.ja.md#item_analysis) | 困難度、項目–合計・項目–残りの相関（点双列相関、または双列・多分系列相関）、項目を除いたときの α | psych、ltm、polycor |
| [`coefficient_alpha()`](reference.ja.md#coefficient_alpha) | α / KR-20、標準化 α、Feldt の信頼区間、項目を除いたときの α | psych、ltm |
| [`coefficient_omega()`](reference.ja.md#coefficient_omega) | 1 因子による ω total。Pearson またはポリコリック相関 | psych、lavaan |
| [`distractor_analysis()`](reference.ja.md#distractor_analysis) | 得点群ごとの選択肢の統計量 | psych、base R |

## 信頼性

| 関数 | 内容 | 照合先 |
|---|---|---|
| [`split_half()`](reference.ja.md#split_half) | 1 つの分け方での Spearman–Brown と Flanagan–Rulon の係数 | psych、base R |
| [`guttman_lambda()`](reference.ja.md#guttman_lambda) | Guttman の λ1〜λ6 と、折半係数の最大・最小・平均、psych の λ5′ | psych |
| [`ten_berge_mu()`](reference.ja.md#ten_berge_mu) | ten Berge と Zegers の下界の系列 μ0 ≤ μ1 ≤ μ2 ≤ …。α と λ2 から始まる | psych |
| [`greatest_lower_bound()`](reference.ja.md#greatest_lower_bound) | 信頼性の最大下界。半正定値計画を解き、数値誤差の証明された上限を返す | psych の `glb.algebraic()`（Rcsdp）、base R |
| [`revelle_beta()`](reference.ja.md#revelle_beta) | Revelle の β。項目数を問わない分け方での最悪の折半係数。24 項目までは厳密、それを超えると HC-SVD の探索 | blox |
| [`reliability_standard_errors()`](reference.ja.md#reliability_standard_errors) | λ1、λ2、α、Spearman–Brown の係数と、項目ごとの項目–残り相関・項目を除いたときの α の、分布によらない標準誤差と Wald の信頼区間（van der Ark, 2025） | van der Ark (2025) の R コード、lavaan |
| [`bayesian_reliability()`](reference.ja.md#bayesian_reliability) | α、λ2、λ6、ω のベイズ推定（Pfadt et al., 2022）。事後平均、信用区間、事後標本。R-hat と有効標本サイズ付き | Bayesrel、coda、base R、Pfadt et al. (2022) に印刷された数値 |
| [`hierarchical_omega()`](reference.ja.md#hierarchical_omega) | Schmid–Leiman 解による階層的 ω（合計得点の分散のうち一般因子による割合）と、複数因子のモデルの ω total。群因子ごとの同じ係数。説明された共通分散 | psych、GPArotation、lavaan |

## 条件付き測定標準誤差

| 関数 | 内容 | 照合先 |
|---|---|---|
| [`conditional_sem()`](reference.ja.md#conditional_sem) | 合計得点ごとの測定の標準誤差。Lord の二項誤差モデル、Keats の補正、得点群内の分散分析（Feldt・Steffen・Gupta）、Feldt–Qualls の部分テスト法、Mollenkopf の多項式平滑化、Thorndike の折半差得点法。得点 ± z·CSEM の信頼帯 | csemTools |
| | Lord の複合二項（強真の得点）モデル。項目のブートストラップ（層の中での再抽出も可） | betafunctions、csemTools、base R |
| | 素点から尺度得点への変換を与えると、尺度得点の CSEM と信頼性。Brennan & Lee の二項法、Feldt–Qualls の近似法 | csemTools、base R |

## 観測得点による DIF

どの関数も、群、マッチング得点、純化、p 値の調整について同じ引数を取り、`DIFResult` を返す（`delta_plot()` は
`DeltaPlotResult`）。

| 関数 | 内容 | 照合先 |
|---|---|---|
| [`mantel_haenszel()`](reference.ja.md#mantel_haenszel) | Mantel–Haenszel の χ²、共通オッズ比、ETS のデルタと A / B / C 分類 | difR、`mantelhaen.test` |
| [`mantel()`](reference.ja.md#mantel) | 順序のある項目の Mantel 検定と、Liu–Agresti の累積オッズ比 | difR |
| [`generalized_mantel_haenszel()`](reference.ja.md#generalized_mantel_haenszel) | 多群と名義カテゴリのための一般化検定 | difR、`mantelhaen.test` |
| [`logistic_dif()`](reference.ja.md#logistic_dif) | ロジスティック回帰。均一・不均一 DIF、Nagelkerke の ΔR² | difR |
| [`ordinal_logistic_dif()`](reference.ja.md#ordinal_logistic_dif) | その順序のある項目版。比例オッズモデル、Nagelkerke または McKelvey–Zavoina の ΔR² | ordinal、MASS、VGAM、difR |
| [`standardization_dif()`](reference.ja.md#standardization_dif) | STD P-DIF と標準化オッズ比 | difR |
| [`standardized_mean_difference()`](reference.ja.md#standardized_mean_difference) | 順序のある項目の SMD と Zwick–Thayer の標準誤差 | base R、difR |
| [`sibtest()`](reference.ja.md#sibtest) | 回帰補正つきの SIBTEST。2 値または順序のある項目 | mirt、difR |
| [`delta_plot()`](reference.ja.md#delta_plot) | Angoff のデルタプロット。固定または正規近似のしきい値 | deltaPlotR |

## 関連パッケージ

- [flexpyirt](https://takuizum.github.io/flexpyirt/ja/) は IRT モデルを推定し、推定済みのモデルが要る分析（項目と
  モデルの適合度、多群モデルによる DIF、リンキング、局所依存、負荷量の回転）をすべて持つ。相関、次元数、古典的
  項目分析の関数と、Mantel–Haenszel・ロジスティック回帰の DIF の関数を再公開している。
- [flexpyequate](https://github.com/takuizum/flexpyequate) は得点分布を等化する。
