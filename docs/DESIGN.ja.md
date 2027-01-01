# flexpyctt 設計

[English](DESIGN.md) | 日本語

flexpyctt の設計: 各道具が何を計算するか、数式、決めたこと、結果の確かめ方。これらの節は、道具が flexpyirt にあった
ときに flexpyirt の設計文書に書かれ、2026-11-27 にここへ移した。「flexpyirt §x」と書いた参照は
[flexpyirt の DESIGN.ja.md](https://github.com/takuizum/flexpyirt/blob/develop/docs/dev/DESIGN.ja.md) を指す。「V24」などは照合ケース（§10）で、番号は flexpyirt と
共通である。

## 1. 範囲と原則

- **範囲。** 推定済みの IRT モデルを使わない項目・テスト分析: ポリコリック相関（§2）、次元数（§3、§5、§6）、
  DETECT（§4）、DIMTEST（§7）、観測得点による DIF（§8）、古典的項目分析（§9）、
  条件付き測定標準誤差（§11）、信頼性の下界と階層 omega（§12）。推定済みのモデル（`FitResult`）が
  要る道具は flexpyirt に置く。局所依存、ジャックナイフ傾き指標、モデルに基づく平行分析、`dimensionality()` の
  アンサンブルは flexpyirt にある（flexpyirt §16.11、§16.12、§16.17）。これらの道具のもとになった計画は
  flexpyirt §16.8 にある。
- **JAX を使わない。** flexpyctt は NumPy・SciPy・pandas だけを import し、JAX も flexpyirt も import しない。
  64 ビットの設定を確認する必要もない（NumPy は float64）。CI で、JAX がインストールされていないことを確認する。
- **乱数。** 乱数を使う関数は `rng`（`numpy.random.Generator` または整数のシード）を取る。結果が乱数に依存する
  関数では `rng` は必須である。
- **エラーと警告。** `flexpyctt.errors` が `FlexpycttError`、`SpecificationError`、`FlexpycttWarning`、
  `ConvergenceWarning`、`HeywoodWarning`、`NotPositiveDefiniteWarning` を定義する。flexpyirt は同じクラス
  オブジェクトを再公開するので、flexpyirt のクラスで捕まえれば、flexpyctt の関数が送出したものも捕まる
  （flexpyirt §16.18）。
- **flexpyirt との互換性。** flexpyirt は `flexpyctt>=0.X,<0.(X+1)` を要求し、公開名を再公開する。パッチリリースは
  公開 API と、flexpyirt が import している非公開のヘルパー 4 つ（`correlation._coerce_ordinal`、
  `dimensionality._observed_correlation`、`_eigenvalues`、`_descending_eigenvalues`）を変えない。変える場合は
  マイナーリリースにする（flexpyirt §16.24）。
- **0.2 でそろえた名前。** シミュレーションまたは再標本化するデータの数は、どこでも `n_replications` とする。0.1 の
  `dimtest(n_bootstrap=)` と `comparison_data(n_samples=)` を改名した（`parallel_analysis()` と `hull()` はもとから
  この名前）。古いキーワードは 0.2 では `DeprecationWarning` つきで受け付け（`_validation.renamed_arguments()`。
  両方の名前を渡すと `SpecificationError`）、0.3 で削除する。どちらの名前のフィールドも、結果クラスにはなかった。
  0.1 の結果クラスのうち `n_items`・`n_obs` がなかったものには、既定値 `None` のフィールドとして末尾に足した
  （`EmpiricalKaiserResult`、`MAPResult`、`ParallelAnalysisResult`、`DetectResult`、`ExploratoryDetectResult`、
  `EFAResult`、`HullResult`、`ComparisonDataResult`、`DimtestResult`、`OmegaResult`）。`EFAResult` と `HullResult` の
  `n_obs` は標本サイズが与えられなければ `None`、`MAPResult` には `n_obs` がなく（関数が受け取らない）、
  `PolychoricResult` は flexpyirt が自分で組み立て、`n_obs` がペアごとの表なので、`n_items` をプロパティとして足した。
  `RotationResult` と `SchmidLeimanResult` は負荷行列から始まるので標本サイズを知らない。`DIFResult` と
  `DeltaPlotResult` はそのままにした（どの項目と回答者を数えるかは別に決めること）。
- **モジュール。** `correlation`（`polychoric`、`PolychoricResult`、`smooth_correlation`）、`_polychoric`
  （カーネル）、`dimensionality`（§3〜§7 の道具とその結果クラス）、`_efa`、`_rotation`、`_detect`、`_dimtest`、
  `_comparison_data`、`dif`（§8）、`item_analysis`（§9）、`measurement_error`（§11）、`reliability`（§12）、`errors`。

## 2. ポリコリック相関: NumPy による実装

`polychoric()` は、flexpyirt §16.9 で定義した推定量（2 段階の最尤法。オプション、既定値、警告、`PolychoricResult` は
同じ）を実装する。flexpyirt には同じ推定量の JAX による実装があり、2 つは $\Phi_2$ と微分の計算方法が異なる:

- $\Phi_2$ は Owen (1956) の $T$ 関数（`scipy.special.owens_t`）で計算する:
  $\Phi_2(h,k;\rho)=\tfrac12\Phi(h)+\tfrac12\Phi(k)-T(h,a_h)-T(k,a_k)-\beta$、
  $a_h=(k-\rho h)/(h\sqrt{1-\rho^2})$、$a_k=(h-\rho k)/(k\sqrt{1-\rho^2})$、$\beta$ は $hk>0$ または
  （$hk=0$ かつ $h+k\ge0$）のとき 0、それ以外は $\tfrac12$。$\Phi_2(0,0;\rho)=\tfrac14+\arcsin\rho/(2\pi)$。
  無限大の限界は正確に扱う。JAX 版の Genz (2004) の求積とは独立な計算なので、2 つの一致は意味のある確認になる。
- $z=\operatorname{atanh}\rho$ についての Newton 法を、すべてのペアについて同時に行う（配列演算。ペアについての
  Python ループは無い）。微分は解析的: $\partial_\rho\pi_{ab}=\Delta\phi_2$（Plackett, 1954）、
  $\partial_\rho\phi_2=\phi_2\,[\rho/s+(hk(1+\rho^2)-\rho(h^2+k^2))/s^2]$、$s=1-\rho^2$。ステップの規則（凹なら
  Newton、そうでなければ勾配方向に 0.5。ステップは $\pm2$ に制限。ステップ半減）、境界 $|z|\le8$、収束判定、境界解の
  判定は flexpyirt §16.9 と同じ。

## 3. 平行分析・MAP・EKC（`parallel_analysis()`、`velicer_map()`、`empirical_kaiser()`。V25）

`dimensionality.py` に置く（$p\times p$ の線形代数も、`rng` から引く参照データの乱数も NumPy）。flexpyirt §16.8 の
計画の D2 にあたる。3 つとも、その計画の問い (A)（次元はいくつか）に答え、`n_factors` をもつ変更不可の結果を返す。行列の入力（DataFrame、配列、`PolychoricResult`）は
正方・有限・対称・対角 1・$p\ge3$ であること。**数え方**: 参照を厳密に上回る固有値を先頭から数え、最初に下回った
ところで止める（psych・EFAtools と同じ逐次の規則）。**SMC の固有値**: 対角を $h_j=1-1/(R^{-1})_{jj}$ にした $R$
（Humphreys & Ilgen, 1969）。psych・EFAtools の EFA の共通性を使う版は EFA 連携（D5）を待つ。**平行分析の参照**:
`"permutation"`（既定）は `rng` で各項目を独立に並べ替え（`Generator.permuted` で `(R, p, N)` の置換を一度に引く）、
周辺分布と欠測を保ったまま、反復ごとに照合済みの `polychoric()`（またはペアごとの Pearson）で相関を求め直す
（警告は抑える）。並べ替えたペアが推定できない反復（欠測による）は飛ばして数え、`FlexpyirtWarning` を出す。
使える反復が 2 つ未満なら `SpecificationError`。`"normal"` は同じ $N\times p$ の独立な $N(0,1)$ データ（欠測のある
行も数える）の Pearson 相関で、反復をいくつかずつに分けて計算する。分位点は NumPy の既定（線形補間、R の type 7）。既定の
分位点 0.95（Glorfeld, 1995）、PCA の固有値、ポリコリック相関での並べ替えの参照は Garrido, Abad & Ponsoda (2013)
に従う。**MAP**: 主成分の負荷量 $V_m\Lambda_m^{1/2}$（負の固有値は 0 に切る）で $m=0,\dots,p-1$ の $f_m$ を
求める。4 乗は要素ごと（O'Connor, 2000）で、推奨される改訂版（Velicer, Eaton & Fava, 2000）なので既定にした。
偏分散が $10^{-10}$ 以下になったところで NaN として打ち切り、最小値は NaN を除いて探す。EFA.dimensions の 4 乗の
統計量は行列のべき乗である（記録するが従わない）。**EKC**: EFAtools と同じ Braeken & van Assen (2017)（残りの
分散の項に観測固有値を使う）。`PolychoricResult` を渡して `n_obs` を省くと、ペアごとの $n$ の最小値を使う
（欠測があるときに保守的）。
**照合（V25）**: `validation/r/m5_dimensionality_reference.R` は V24 の lavaan のポリコリック行列 6 つを EFAtools
1.1.0（`EKC`）、psych 2.6.9（`vss()$map`）、EFA.dimensions 0.1.9.3（`MAP`）、両方の MAP のべきの R による独立な
実装、PCA・SMC の固有値には `eigen()` に与える。選ばれる因子数も含めすべて $10^{-11}$ 以内で一致する。正規の
参照固有値（3 つの大きさ x PCA・SMC、各 20000 データセット）は EFAtools の `PARALLEL` と Monte Carlo 誤差の範囲で
一致する（固定のキーで平均は $|z|\le4.5$、95 パーセンタイルは $6\times10^{-3}$）。並べ替えの経路は性質（独立な
置換、2 因子の回復、キーによる再現性）で確かめる。

## 4. DETECT（`detect()`、`exploratory_detect()`。V27）

`_detect.py`（NumPy）に置く。flexpyirt §16.8 の計画の D4 にあたる。
**条件付き共分散**: Zhang & Stout (1999)。各ペアについて、総得点 $S$ が等しい群と残りの得点 $S-X_i-X_j$ が等しい
群のそれぞれで最尤の共分散を求め、群の割合で平均し、さらに 2 つを平均する（総得点による推定は負に、残りの得点に
よる推定は正に偏る）。群は `np.unique` と `np.bincount` でペアごとに 1 回で作る。生の項目得点を使い（多値項目も
可）、欠測のないデータを要する（そうでなければ得点が定義できない）。そのため `dimensionality()` は欠測があると
DETECT を使えないと示す。**指標**（sirt の `detect.index`）: DETECT $=100\,\overline{\delta\,\mathrm{ccov}}$、ASSI、
RATIO、MADCOV100、MCOV100 の、重みなしと $\sqrt{n_{ij}}$ で重み付けした版（欠測がなければ同じ。sirt の形に合わせて
残す）。sirt の既定の `conf.detect` の平滑化した（カーネルによる）条件付き共分散は実装しない。**探索的**: 行を半分に
分け（`rng` で `floor(N/2)` 行を推定用に引く。または指定）、推定用の半分の行列から作る
$d=\max(\mathrm{ccov})-\mathrm{ccov}$（最大値は sirt の `create.ccov` と同じく 0 の対角を含む）に Ward 法を当てる。
R の `hclust(method = "ward.D")` は Lance–Williams の Ward の更新を $d$ そのものに当て、SciPy の `"ward"` は 2 乗距離に
当てるので、SciPy には $\sqrt d$ を渡す（併合の高さは 2 乗すると R と同じ）。`cutree` はクラスタを最初に現れた順に
番号付けするので、SciPy の `fcluster` の出力も同じく付け直す。$k=2..$`max_clusters` の各分割を両方の半分で評価し、
`n_clusters` は推定用の半分での DETECT を最大にする（sirt と同じ選び方）。Zhang & Stout の遺伝的アルゴリズムによる
分割の探索は実装しない。**閾値**（docstring、ガイド）: DETECT $<0.2$ / $0.4$ / $1$、ASSI $0.25$、RATIO $0.36$
（Jang & Roussos, 2007; Zhang, 2007。flexpyirt §16.8 の 0.1 / 0.5 / 1 はここで訂正した）。**アンサンブル**:
`dimensionality()` は選んだ分割の検証用の半分での DETECT を問い (B) の行として加える（`detect_threshold` $=0.2$
未満なら支持）。`fit` がなくても使える。キーは 3 つ（平行分析、モデルに基づく平行分析、DETECT）に分ける。
**照合（V27）**: `validation/r/m5_detect_reference.R`（sirt 4.2.133）。シミュレーションの 2 次元（正しい分割と
誤った分割）、1 次元、Science（多値）のデータで `conf.detect(use_sum_score = TRUE, bias_corr = TRUE, smooth = FALSE)`、
3 クラスタのデータで `expl.detect(use_sum_score = TRUE, estsample = )`。条件付き共分散、5 つの指標（両方の
重み付け）、分割、両方の半分での指標は $10^{-12}$（実測 $10^{-14}$）で、Ward の併合の高さは $10^{-12}$ で一致する。
既定の `smooth = TRUE` のままだと、sirt の `conf.detect(use_sum_score = TRUE)` は総得点を標準化してから生の項目得点を
引いて残りの得点とするので、残りの得点の群が誤る（`sim_2d` で DETECT 1.60 が 6.73 になる）。精度のページに記録し、
従わない。

## 5. EFA・回転・Hull 法（`efa()`、`factor_rotation()`、`schmid_leiman()`、`hull()`。V28、V70）

`_efa.py`（NumPy / SciPy）に置く。flexpyirt §16.8 の計画の D5 にあたる。
**推定**: 独自性 $\Psi$ から回転しない解を求め、SciPy の L-BFGS-B（`ftol=1e-15`、`gtol=1e-11`）で
$\psi_i=1-\mathrm{SMC}_i$ から $[0.005,\max(1,\mathrm{SMC})]$ の範囲（psych・EFAtools と同じ境界）で最小化する。
ULS: $F=\tfrac12\lVert R-\Psi-\Lambda\Lambda^\top\rVert_F^2$。$\Lambda$ は $R-\Psi$ の先頭の固有ベクトルを
$\sqrt{\max(\lambda,0)}$ でスケールしたもので、勾配は $\operatorname{diag}(\Lambda\Lambda^\top+\Psi-R)$（psych の
`FAgr.minres` で、この $F$ の厳密な勾配）。psych の minres、EFAtools の ULS と同じ（psych の `fit.residuals` は
非対角の残差だけを足すが、内点では最小点が同じ）。ML: $\Psi^{-1/2}R\Psi^{-1/2}$ の固有値による Jöreskog の
集約した不一致度で、勾配は $\operatorname{diag}(\Lambda\Lambda^\top+\Psi-R)/\psi^2$（psych の `FAfn` / `FAgr`）。
列は和が非負になるよう符号をそろえる。回転は下に書く。独自性が下限にあれば Heywood ケース（`efa()` は
`HeywoodWarning`）。許容誤差は R の `optim()` の既定より厳しいので、flexpyirt の目的関数値は EFAtools の解での値を
上回らない（テストで確認）。
**収束**（issue #21）: `converged` は最適化のメッセージではなく、返された点で決める。射影勾配
$g^P_i=\psi_i-\min\{\max(\psi_i-g_i,\,l),\,u\}$（$g=\partial F/\partial\psi$、境界 $[l,u]$）が
$\max_i\lvert g^P_i\rvert\le10^{-5}$ なら真にする（`_efa.is_stationary()`）。境界の内側の独自性では勾配が 0 で、
境界上の独自性には実行可能領域の外を向く勾配が残ってよい。つまり Heywood ケースでも、この
（Karush–Kuhn–Tucker の）条件を満たせば収束である。0.1 まではフラグが SciPy の `success` で、両方向に誤っていた。
L-BFGS-B の直線探索は関数値を見るので、勾配は $\sqrt{\varepsilon}\approx10^{-8}$ 程度までしか分解できず、
`ftol=1e-15` では最小点で `ABNORMAL` で終わることが多い。シミュレーションした行列（5〜40 項目、ULS と ML）の
4,906 個の解のうち 193 個が失敗と報告されたが、どれも $\max\lvert g^P\rvert\le3\times10^{-6}$ で、再出発しても
目的関数は $3\times10^{-9}$ より大きくは下がらなかった。逆に 5 個は成功（「F の相対的な減少」）と報告されながら
$\max\lvert g^P\rvert$ が $10^{-3}$〜$10^{-2}$ で（どれも自由度が小さい）、再出発すると目的関数が下がる。これらは
`converged=False` になり、`ConvergenceWarning` が出るようになる。許容誤差 $10^{-5}$ は 2 つの群の間にある（5 回または
15 回の反復で打ち切った解は、再出発で目的関数が $3\times10^{-9}$ より大きく動くなら、必ずこれを上回る）。この修正で
変わるのはフラグと警告だけで、負荷量、独自性、目的関数値、反復回数はビット単位で同じである。
`coefficient_omega()`、`hull()`（表の `converged` 列）、`schmid_leiman()`、`hierarchical_omega()` も同じ関数から
フラグを得る。途中で止まった解を再出発させると負荷量が変わるので、それはしない。
**適合度**（EFAtools の `.gof`）: CAF $=1-$（対角を 1 にした残差行列の KMO）。
$\chi^2$ は Bartlett の乗数 $N-1-(2p+5)/6-2k/3$ を使い、その $p$ 値も求める。CFI と RMSEA は補正しない
$F(N-1)$ と独立モデルの $-\log|R|(N-1)$（$df_0=p(p-1)/2$）から求める。$df=((p-k)^2-(p+k))/2$。
**Hull**（EFAtools の `HULL` / `.hull_calc`）: $k=0..J$ の行で、適合度は CAF、CFI、$1-$RMSEA のいずれか
（$k=0$ は $1-$KMO($R$)、0、$1-$RMSEA$_0$ と $df_0$）。適合度が増えない解を除き、両隣を結ぶ弦以下の内点が
なくなるまで除き、残った内点で scree 値 $st$ を求めて最大のものを選ぶ（凸包上の点が 3 未満なら、警告を出して
適合度が最大の解）。既定の $J$ は、正規データの SMC 固有値と平均の基準による平行分析（EFAtools の `efa_parallel`
の既定。ここでは `rng` で 1000 反復）の結果に 1 を足し、$df>0$ となる最大の $k$ で上を抑え、
$\min(3,\text{上限})$ 以上にする。`max_factors` を与えればその $J$ をそのまま使う。変数は 6 つ以上。表には解ごとの
`heywood` と `converged` を記録し、選ばれた解が不適切なら EFAtools と同じく `HeywoodWarning` を出す。
**アンサンブル**: 項目が 6 つ以上なら、`dimensionality()` は問い (A) に Hull（CAF、ULS、キーの 4 つ目の分割による
既定の $J$）を加える。
**照合（V28）**: `validation/r/m5_efa_hull_reference.R`（EFAtools 1.1.0、psych 2.6.9）。V24 のポリコリック行列のうち
変数が 6 つ以上のものと、シミュレーションの Pearson 行列 2 つ（3 因子、$N=500$。弱い 2 因子、$N=300$）。
$k\le J$ のすべてで ULS と ML について、含意する $\Lambda\Lambda^\top$ と共通性は $10^{-4}$（実測 $7\times10^{-5}$
以下で、最大は Heywood の解）、CAF / CFI / RMSEA は $2\times10^{-4}$、$\chi^2$ は相対 $10^{-4}$、$df$ は厳密に一致。
3 因子の行列での psych の `fa()` とも $10^{-4}$ で一致する。Hull は行列 x 推定法 x 適合度のすべてで EFAtools が
記録した $J$ を使い、選ばれる $k$ と凸包上の点は同じ、適合度は $10^{-5}$（実測 $1.4\times10^{-6}$ 以下）、$st$ は
相対 1%（小さな差の比なので。実測は絶対 $3.5\times10^{-3}$ 以下）で一致する。比較データ法は §6。

**回転（`factor_rotation()`、`efa(rotation=)`。V70）。** 2026-12-31 に追加した。`_rotation.py`（NumPy）に置く。
**API の決定。** (1) 独立した関数 `factor_rotation(loadings, *, method=...)` → `RotationResult` が任意の負荷行列を
回転する。`efa()` には `rotation="none"`（既定。これまでとまったく同じ結果を返す）、`normalize`、`n_starts`、`rng` を
足し、同じ核を呼ぶ。名前を `rotate` にしないのは、flexpyirt が flexpyctt の公開名を再公開していて、自前の `rotate` を
持っているからである。(2) `EFAResult` の最後に 2 つのフィールド `rotation: str = "none"` と
`rotated: RotationResult | None = None` を足し、プロパティ `factor_correlations` と `structure` を足す。回転したとき
`loadings` は回転後のパターン行列になる（回転前の負荷は `loadings @ inv(rotated.rotation_matrix)`）。
`uniquenesses`、`communalities`、`fit`、`converged`、`heywood` は因子の抽出についてのもので、回転によらない。
(3) 1 つの基準だけに関わる引数（`gamma`、`epsilon`、`power`）と `tol` / `max_iter` は `factor_rotation()` だけが持ち、
`efa()` はその既定値を使う。
**記法。** $A$（$p\times k$）は回転前の行列、$M$ は回転行列、$L=AM$ は回転後のパターン行列、
$\Phi=(M^\top M)^{-1}$ は因子間相関、$S=L\Phi$ は構造行列。直交回転では $M$ が直交行列で $\Phi=I$。（stats の `rotmat` は
この $M$。GPArotation の `Th` は $T$ で、直交回転では $M=T$、斜交回転では $M=(T^\top)^{-1}$。）
**基準**（最小化する。$L^{\circ2}$ は要素ごとの 2 乗）:

| `method` | 種類 | $Q(L)$ | $\partial Q/\partial L$ | 出典 |
|---|---|---|---|---|
| `"varimax"` | 直交 | $-\tfrac14\sum_r\sum_i(l_{ir}^2-\overline{l^2_{\cdot r}})^2$ | $-L\circ(L^{\circ2}-\mathbf 1\,\overline{l^2}^{\top})$ | Kaiser (1958) |
| `"quartimax"` | 直交 | $-\tfrac14\sum_{i,r}l_{ir}^4$ | $-L^{\circ3}$ | Neuhaus & Wrigley (1954) |
| `"oblimin"` | 斜交 | $\tfrac14\sum_{r\ne s}\bigl(\sum_il_{ir}^2l_{is}^2-\tfrac{\gamma}{p}\sum_il_{ir}^2\sum_il_{is}^2\bigr)$ | $L\circ\bigl((I-\tfrac{\gamma}{p}\mathbf 1\mathbf 1^\top)L^{\circ2}N\bigr)$、$N=\mathbf 1\mathbf 1^\top-I$ | Jennrich (1979)。$\gamma=0$（既定）は quartimin（Carroll, 1953） |
| `"geomin"` | 斜交 | $\sum_i\bigl(\prod_r(l_{ir}^2+\epsilon)\bigr)^{1/k}$ | $\tfrac2k\,L\circ(L^{\circ2}+\epsilon)^{\circ-1}\circ\bigl(\prod_r(l_{ir}^2+\epsilon)\bigr)^{1/k}$ | Yates (1987)、Browne (2001)。$\epsilon=0.01$ |
| `"promax"` | 斜交 | varimax のあと、べき乗のターゲットへ | — | Hendrickson & White (1964) |

**アルゴリズム**: 勾配射影法（Jennrich, 2001, 2002; Bernaards & Jennrich, 2005）。直交: $L=AT$、
$G=A^\top\partial Q/\partial L$、$G_p=G-T\,\mathrm{sym}(T^\top G)$ とし、$T-\alpha G_p$ をその極分解の直交因子
（特異値分解の $UV^\top$）で直交行列に戻す。斜交: $L=A(T^\top)^{-1}$（$T$ の列は長さ 1）、
$G=-(L^\top\,\partial Q/\partial L\,T^{-1})^\top$、$G_p=G-T\operatorname{diag}(T^\top G)$ とし、$T-\alpha G_p$ の列を
長さ 1 にして戻す。$\alpha$ は反復の最初に 2 倍にし、$Q$ が $\tfrac12\alpha\lVert G_p\rVert^2$ だけ下がるまで最大
10 回半分にする。$\lVert G_p\rVert_F<$ `tol`（既定 $10^{-10}$。`max_iter` は 10,000）で収束とし、収束しなければ
`ConvergenceWarning` を出す。**発表されたアルゴリズムからの変更**: 予測される減少量
$\tfrac12\alpha\lVert G_p\rVert^2$ が $10^{-13}\max(1,|Q|)$ を下回ると、$Q$ の値では良い歩みと悪い歩みを区別できなく
なる（丸め誤差）。発表されたままの規則では歩みが無作為に受理され、$\lVert G_p\rVert\approx10^{-8}$ で停滞する
（GPArotation は `eps = 1e-8` のとき、V70 の 84 問題のうち 48 で 3,000 反復のうちに収束しない）。そこから先は、
$\lVert G_p\rVert$ を減らす歩みを受理する。無作為な 1,200 問（8〜20 項目、2〜4 因子、4 つの基準、正規化あり・なし）は
すべて $10^{-10}$ まで収束し、反復数の中央値は 24〜53 だった。
**Promax**: varimax の負荷 $V=AT$ から、ターゲット $P=V\circ|V|^{m-1}$（$m$ は `power`、既定 4）、
$U=(V^\top V)^{-1}V^\top P$ を求め、$\Phi$ の対角が 1 になるよう $U$ の列を
$\sqrt{\operatorname{diag}((U^\top U)^{-1})}$ 倍する。$M=TU$。報告する基準値・収束・反復数は varimax の段階のもの。
**Kaiser の正規化**（`normalize`、既定 `False`）: $A$ の行を $\sqrt{h_i^2}$ で割った行列について回転行列を求め、それを
$A$ に掛ける（Kaiser, 1958）。基準値は正規化した負荷についての値。この規則は promax を含めてどの方法でも同じで、promax の
2 つの段階はどちらも正規化した行列の上で行う（psych の `kaiser(rotate = "Promax")` と同じ）。`stats::promax()` は
どちらの設定でも再現できない折衷で、varimax の段階の中だけで正規化し、ターゲットはもとの尺度の varimax 負荷から
作る（V70 の行列では負荷が 0.012〜0.62 違う）。既定はどの方法でも `False` で、GPArotation と
`psych::fa()` の斜交回転に合わせた。`stats::varimax()` と `psych::fa(rotate = "varimax")` は既定で正規化するので、
**そこは違う**（直交回転では `True` のほうがよいとオーナーが判断するかもしれない。引数の意味がどの方法でも同じに
なるよう、既定を 1 つにした）。どれがどれを再現するか:

| flexpyctt | R |
|---|---|
| `method="varimax", normalize=False` / `True` | `GPArotation::Varimax(normalize = FALSE / TRUE)`。`True` は `stats::varimax()` でもある |
| `method="quartimax"` | `GPArotation::quartimax()` |
| `method="oblimin", gamma=g` | `GPArotation::oblimin(gam = g)`、`psych::fa(rotate = "oblimin")` |
| `method="geomin", epsilon=e` | `GPArotation::geominQ(delta = e)` |
| `method="promax", normalize=True` | `psych::kaiser(rotate = "Promax")`、`psych::fa(rotate = "promax")` |
| `method="promax", normalize=False` | `psych::Promax(m = 4)`、`psych::fa(rotate = "Promax")` |

**局所解**: 既定の初期値は $T=I$ なので、結果は決定的でシードは要らない。`n_starts > 1` のときは、無作為な直交行列
（標準正規行列の QR 分解の $Q$。`rng` で引く）を `n_starts - 1` 個足し、$Q$ が最小の解を残す（同値なら単位行列からの
解）。`psych::fa()` は既定で 20 個の無作為な初期値を使い（`n.rotations`）、GPArotation は使わない。
**因子の順序と符号**（回転解は、因子の並べ替えと反転を除いてしか決まらない）: 各因子を、パターン負荷の和が非負に
なるよう反転し、パターン負荷の 2 乗和の大きい順に並べ（同値ならもとの順）、`F1`、`F2`、… と名づける。$M$ と $\Phi$ も
同じように並べ替え・反転する。1 因子なら反転だけ。テストでは、R の解の因子を（並べ替えと符号で）そろえてから比べる。
**`schmid_leiman()`**（Schmid & Leiman, 1957）は、階層 omega とあわせて §12 に書く。
**含めないもの**: equamax・parsimax などの Crawford–Ferguson 族、直交の geomin、bifactor / biquartimin
（Jennrich & Bentler, 2011）、simplimax、ターゲット回転、`stats::promax()` の折衷的な正規化、回転後の負荷の標準誤差、因子得点。
**照合（V70）**: §10 を参照。

## 6. 比較データ法（`comparison_data()`。V29）

`_comparison_data.py`（NumPy）に置く。乱数は引数で渡すので、それを与えれば生成は決定的である（公開の関数が
`rng` から引く）。flexpyirt §16.8 の計画の D5b にあたる。$k=1..K$（$K$ は $df$ が正になる最大の $k$、または
`max_factors`）について、各変数の観測値を `n_population` 回復元抽出して並べ、標準正規の $F$ $(N,k)$ と
$E$ $(N,p)$ を引き、母集団を生成する（Ruscio & Kaczetow, 2008。EFAtools の `.simulate_cfm_empirical` と同じ）。
中間の $R^*$ を主因子法（EFAtools の `.paf_iter`。共通性の初期値は 1、固有値は絶対値、最大の変化に対する
基準 $10^{-3}$、`max_iter` 50）で分解し、負荷量を $[-1,1]$ に切り、最初の負荷量が負なら符号を反転して、得点
$F\Lambda^\top+E\,\mathrm{diag}(\sqrt{\max(1-h^2,0)})$ を作る。そのあと列ごとに順に、その列で行を並べ替え（安定な
整列）、その列を並べた復元抽出値で置き換える。$R^*$ は $R$ から始め、下三角の残差の RMSE が（1 から）改善する
限り残差 $R-R_{\text{rep}}$ だけ動かし、改善しなければ最良の $R^*$ からステップを半分にし、5 回続けて失敗したら
止める。母集団からデータと同じ大きさの標本を `n_replications` 個（0.1 までは `n_samples`）引き、Pearson 相関の固有値と観測固有値の RMSE を
記録する。$k$ 因子での RMSE が $k-1$ 因子より小さいと片側の Mann–Whitney 検定（連続性と同順位の補正を含む正規
近似で、$n\ge50$ での R の `wilcox.test` と同じ）が $\alpha=0.30$（Ruscio & Roche の推奨）で言う限り $k$ を
残し、最後に残した $k$ を結果とする。Pearson 相関のみ（Ruscio & Roche、EFAtools と同じ）、欠測のないデータ。
主因子法の負荷量は列の和が非負になるよう符号をそろえる。EFAtools は LAPACK の符号をそのまま使うが、効くのは
$k\ge2$ のときだけで、母集団の分布は変わらない。**アンサンブル**: 欠測がなければ `dimensionality()` は問い (A) に
CD を加える（キーの 5 つ目の分割）。**照合（V29）**: `validation/r/m5_comparison_data_reference.R`（EFAtools 1.1.0）。
$k=1..3$ の主因子法の負荷量は $\Lambda\Lambda^\top$ で $10^{-12}$、EFAtools 自身の乱数（同じシードで再現して
書き出す）による 1 因子の母集団は完全に同じ、EFAtools の RMSE の列に対する順位和の $p$ 値は相対 $10^{-10}$ で
一致する。3 因子、2 因子の順序、1 因子の 2 値のデータでの `CD()` とは、それぞれ 2 つのキーで同じ提案、平均 RMSE は
15% 以内（母集団の乱数が違うため）で一致する。

## 7. DIMTEST（`dimtest()`。V30）

`_dimtest.py`（NumPy）に置く。乱数は引数で渡し、公開の関数が `rng` から引く。flexpyirt §16.8 の計画の D6 に
あたる。
欠測のない 2 値データ、項目は 4 つ以上。**統計量**（Nandakumar & Stout, 1993）: 回答者を PT の得点で群に分け、
`min_group`（20）未満の群と $S_k\le0$ の群を除く。$T_L=K^{-1/2}\sum_k(\hat\sigma_k^2-\hat\sigma_{U,k}^2)/S_k$。
$\hat\sigma_k^2$ は AT の得点の（$J_k$ で割る）分散、$\hat\sigma_{U,k}^2=\sum_i\hat p_{ik}(1-\hat p_{ik})$、
$S_k^2=(\hat\mu_{4,k}-\hat\sigma_k^4+\hat\delta_{4,k})/J_k$、$\hat\delta_{4,k}=\sum_i\hat p_{ik}(1-\hat p_{ik})
(1-2\hat p_{ik})^2$。**バイアス補正**（Stout, Froelich & Gao, 2001）: 検定用の標本のカーネル平滑化した IRF（能力は
総得点の順位の $\Phi^{-1}(r/(N+1))$ で同順位は一様乱数で分け、$[-4,4]$ の 161 点上で帯域幅 $1.1N^{-1/5}$ の
ガウスカーネル。Ramsay, 1991）から、$\theta\sim N(0,1)$ と線形補間した IRF で検定用の標本と同じ大きさの 1 次元
データを $B$（`n_replications`、100）個作り、$T=(T_L-\bar T_G)/\sqrt{1+1/B}$、$p=1-\Phi(T)$。**AT の選択**: `assessment_items` を
与えれば標本全体で検定する。与えなければ無作為な 3 分の 1（`training_fraction`）で AT を選び、残りで検定する
（Froelich & Habing, 2008 は別の部分標本を使う）。訓練用の条件付き共分散（§4）の Ward 法で 2〜6 群に分けた
ときのクラスタのうち、要素が 2 から `max_assessment_size`（項目の半分）までで、{AT, 残り} への分割の DETECT が
最大のもの。Froelich & Habing の条件付き共分散による AT の選択の考え方に沿うが、彼らの ATFIND そのものではなく、
そう明記する。**アンサンブル**: 欠測のない 2 値データなら `dimensionality()` は問い (B) に DIMTEST（$p\ge\alpha$）を
加える（キーの 6 つ目の分割）。そうでなければ使えない行とする。**照合（V30）**: 単独のプログラム DIMPACK 以外に
実装がないので、`validation/simulation/dimtest_study.py`（結果は `dimtest_study.json`）のシミュレーション研究で
受け入れる。2PL のデータ（傾き $U(0.8,1.8)$、切片 $N(0,0.8)$、項目を半分ずつ相関 $\rho$ の次元に置く）、各条件
200 反復、すべて既定値:

| データ | $N$ | $J$ | $\rho$ | $T$ の平均 | $T$ の SD | .05 で棄却 | .10 で棄却 |
|---|---|---|---|---|---|---|---|
| 1 次元 | 1000 | 20 | 1 | -0.07 | 0.72 | 0.005 | 0.020 |
| 1 次元 | 2000 | 20 | 1 | -0.12 | 0.71 | 0.010 | 0.030 |
| 1 次元 | 2000 | 30 | 1 | -0.03 | 0.73 | 0.010 | 0.025 |
| 2 次元 | 1000 | 20 | 0.7 | 4.85 | 0.97 | 0.990 | 0.995 |
| 2 次元 | 2000 | 20 | 0.7 | 6.94 | 0.88 | 1.000 | 1.000 |
| 2 次元 | 2000 | 30 | 0.8 | 6.50 | 0.86 | 1.000 | 1.000 |

（2026-11-25 に flexpyctt の NumPy の生成器で再実行した値。flexpyirt §16.18。移す前の JAX のキーでは、.05 での棄却率は
0.020、0.005、0.000 と 0.990、1.000、1.000 だった。）

検定は保守的である。$\bar T_G$ は $T_L$ の偏りを除く（$T$ の平均は 0 に近い）が、帰無仮説の下での $T_L$ の標準
偏差は 1 ではなく 0.72 程度なので、第 1 種の誤りは名目水準を下回る。相関 0.7〜0.8 の 2 次元に対する検出力は 0.99〜1。
したがって小さい $p$ は多次元性の強い証拠であり、大きい $p$ は一次元性の弱い証拠にとどまる（docstring とガイドに
書く）。$T_G$ のブートストラップ SD で標準化し直せば較正できるが、公表された統計量から離れるので行わない。各部分は
直接の計算と単体テストで比べ、`tests/test_dimtest.py` で研究の小さい版（帰無 20 反復、対立 10 反復）を実行する。

## 8. 観測得点による DIF（`mantel_haenszel()`、`mantel()`、`generalized_mantel_haenszel()`、`logistic_dif()`、`DIFResult`。V47）

IRT モデルを使わない DIF の検出。`flexpyctt.dif`（公開層: 入力の検査、マッチング得点、純化、表の組み立て）と `flexpyctt._dif`（検定する
1 項目についての NumPy のカーネル）に置く。API は flexpyirt の issue #102 で承認されたもので、変更点は最後に挙げる。

**共通の引数。** `data`、キーワード専用の `group`（行ごとに 1 つのラベル）、`focal`（ラベル 1 つ。一般化 MH では
リスト。それ以外の行はすべて参照群で、difR の `focal.name` と同じ）、`items=None`（検定する項目）、
`anchor_items=None`（合計をマッチング得点にする項目）、`matching=None`（外部のマッチング変数。`anchor_items`・
`purify` とは併用不可）、`purify=False`、`max_iter=10`、`p_adjust="none"`（`"holm"`、`"BH"`。有限の p 値に対する
R の `p.adjust`）、`alpha=0.05`。**マッチング**: アンカー項目の合計に、検定する項目がアンカーでなければそれを加える
（difR の規則）。異なる値ごとに 1 つの層（得点をまとめない）。検定する項目・アンカー項目の**欠測**は
`SpecificationError`（flexpyirt#102 のオーナー判断 3: 黙って行を除かずエラーにする。difR の `rowSums(na.rm = TRUE)` は
異なる項目の組の合計を混ぜてしまう）。

**純化**（difR の `purify = TRUE`、`puriadjType = "simple"`）: 第 0 段階は与えたアンカーですべての項目を検定する。
検出された項目（補正前の $p<\alpha$）がある間、次の段階はアンカーから検出された検定項目を除いたものを使う。検出
された組が直前と等しくなれば終わり（`converged=True`）、`max_iter` 段階で打ち切る（`ConvergenceWarning`。表は最後
の段階のもので、そのアンカーは 1 つ前の段階で検出された項目を除いたもの。difR と同じ）。第 0 段階で何も検出され
なければ `n_iter=0`、`converged=True`。利用者が `anchor_items` を与えたときは、その組からだけ検出された項目を
除く（difR は `anchor` を与えると `purify` を無視する。これは自然な拡張で、最終的なアンカーで直接呼んだ結果と一致
することをテストする）。最終的な `flagged` は `adj_p < alpha`。`flag_history` は difR の `difPur`（段階ごとに 1 行）。

**Mantel–Haenszel**（Mantel & Haenszel, 1959; Holland & Thayer, 1988）: $T_k>1$ の層を使う。
$\chi^2_{MH}=(\lvert\sum A-\sum E(A)\rvert-c)^2/\sum\operatorname{Var}(A)$ で、`continuity_correction=True` では
**常に** $c=1/2$（Holland & Thayer、difR。R の `mantelhaen.test()` は差が $1/2$ 未満なら $c=0$ にするので、DIF の
ない項目の統計量だけが変わる）。$\hat\alpha_{MH}=\sum AD/T/\sum BC/T$ で $A,B$ は参照群の正答・誤答数（したがって
$\hat\alpha_{MH}>1$ は参照群に有利）。$\ln\hat\alpha_{MH}$ の分散は Phillips & Holland (1987)。
$\Delta_{MH}=-2.35\ln\hat\alpha_{MH}$、$SE(\Delta)=2.35\,SE(\ln\hat\alpha)$。**ETS 分類**（オーナー判断 2: 既定は
本来の規則。Zieky, 1993; Zwick, 2012）: $\lvert\Delta\rvert<1$ または $\chi^2_{MH}$ が有意でない（`p_adjust` で
調整した p 値、つまり `flagged` と同じ値で $p\ge\alpha$。B と C の項目は必ず検出される。調整しなければ通常の $p$）なら A、
$\lvert\Delta\rvert\ge1.5$ かつ $(\lvert\Delta\rvert-1)/SE(\Delta)>z_{1-\alpha}$（$\lvert\Delta\rvert>1$ の片側検定。
$\alpha=0.05$ で 1.645。1.96 を使う文献もある）なら C、それ以外は B。
`classification="effect_size"`: A $<1\le$ B $<1.5\le$ C（difR が表示する分類は右閉区間で、ちょうど境界の値だけが
異なる）。$\hat\alpha_{MH}$ が 0 または無限大なら `FlexpycttWarning`（difR の "sparse data" の警告）。

順序のある項目の **Mantel**（1963）: 焦点群の得点の和をその超幾何分布の期待値と比べる。$df=1$、得点は項目の値。
0 / 1 項目では連続修正なしの $\chi^2_{MH}$ に等しい。**Liu–Agresti**（1996）の累積共通オッズ比
$\hat\psi=\sum_k\sum_{j<L}b_{jk}c_{jk}/T_k\big/\sum_k\sum_{j<L}a_{jk}d_{jk}/T_k$（$a,c$: カテゴリ $j$ 以下の参照群・
焦点群の人数）は **$\hat\alpha_{MH}$ と同じ向き**にする（0 / 1 項目では $\hat\alpha_{MH}$ になる。difR の
`liu_agresti_ccor()` はその逆数を返す）。標準誤差は **Liu & Agresti（1996）の式 (3)**。Robins, Breslow & Greenland
(1986) を一般化したもので、大きな層が一定数ある場合にも、小さな層が多数ある場合にも一致する（dually consistent）。
焦点群を彼らの第 1 行として
$\widehat{\operatorname{Var}}(\ln\hat\psi)=\sum_k\hat\xi_k\big/(\sum_k\sum_jb_{jk}c_{jk}/T_k)^2$、
$\hat\xi_k=\sum_j\hat\phi_{jjk}+2\sum_{j<s}\hat\phi_{jsk}$、
$\hat\phi_{jsk}=\frac{n_{Fk}n_{Rk}}{T_k^2}\{\hat\psi d_{sk}a_{jk}/n_{Fk}\,[1+(\hat\psi-1)a_{sk}/n_{Rk}]
+c_{jk}b_{sk}/n_{Rk}\,[\hat\psi-(\hat\psi-1)c_{sk}/n_{Fk}]\}$（$j\le s$）。合計得点でマッチングすると小さな層が
多数でき、層が大きいことを前提にしたデルタ法（多項分布の分散に推定値を代入した $\operatorname{Var}(S-\hat\psi R)/S^2$。
レビュー前の実装）はそこで大きく過小になる（1 層 4 人で約 40%）。この推定量はカテゴリの順序を逆にすると値が変わる。
Liu & Agresti は両方の順序の平均をとれるとし、実際の差はわずかだと述べている。flexpyctt は論文どおりカテゴリを
昇順に並べ、平均はとらない。difR 自身の標準誤差は誤っている（VALIDATION V47）。

**一般化 MH**（Landis, Heyman & Koch, 1978; Somes, 1986; Penfield, 2001）: 層（$T_k>1$）ごとの群 x 観測カテゴリの
$G\times C$ 表。カテゴリ $1..C-1$ の焦点群の度数を $T\,\mathbf p\otimes\mathbf q$ と比べ、共分散はそれらのセルに
制限した $T^2/(T-1)\,(D_p-pp^\top)\otimes(D_q-qq^\top)$。$df=(G-1)(C-1)$。合計した共分散行列が特異なとき（あるカテ
ゴリまたは群が情報のあるどの層にも現れない）は擬似逆行列を使い、$df$ をその階数にして `FlexpycttWarning` を出す。
複数の焦点群の 0 / 1 項目（difR の `difGMH()`）と名義カテゴリ（$I\times J\times K$ 表への `mantelhaen.test()`）の
両方に使う。

**ロジスティック回帰**（Swaminathan & Rogers, 1990; Zumbo, 1999）: モデル $S$、$S+G$、$S+G+SG$ を NumPy の
Newton–Raphson で推定する（依存を増やさない）。$\beta=0$ から、相対的なステップの最大値が $10^{-12}$ を下回るまで
（最大 100 回。分離などで情報行列が特異になると止め、`ConvergenceWarning` と擬似逆行列の共分散を返す）。尤度比
検定は逸脱度の差、Wald 検定は大きいほうのモデルで加えた係数について（difR の `criterion = "Wald"`）。Nagelkerke の
$R^2$ は $N$ = 行数、$\Delta R^2$ = 大きいモデル − 小さいモデル。Zumbo–Thomas（0.13、0.26）と Jodoin–Gierl
（0.035、0.07）の分類は $\Delta R^2$ だけによる（difR の表示と同じ。原典の規則は有意性も加えるが、それは `flagged`
列にある）。ETS の既定と違って有意性を組み込まないのは、これらの区切りが検定と並べて読む効果量として提案された
ためである。

**flexpyirt#102 で提案した API からの変更。** (1) `mantel()`: 標準誤差は対数のものなので、`cumulative_odds_ratio_se` を
`log_cumulative_odds_ratio_se` にし、新たに `log_cumulative_odds_ratio` を加えた（`mantel_haenszel()` の
`log_odds_ratio_se` と同じ）。(2) `mantel()`、`generalized_mantel_haenszel()`、`logistic_dif()` に `df` 列がある
（$df$ が固定の方法にもつけ、方法の違う表の列をそろえる）。(3) `DIFResult` に `flag_history`、`method` と
プロパティ `flagged_items` を加えた。(4) ロジスティック回帰の係数の列名は `group_coefficient`、
`group_coefficient_se`、`interaction_coefficient`、`interaction_coefficient_se`。(5) オーナー判断 4（標準化法、
STD P-DIF）: flexpyirt#102 の範囲の一覧どおり含めない。順序ロジスティック回帰による DIF（flexpyirt#102 の 2 本目の PR）は、あとで
`ordinal_logistic_dif()` として加えた（V67。下記）。

**標準化法（`standardization_dif()`。V59）。** flexpyirt#102 のあと、オーナーの依頼（2026-12-30）で追加した。上の
(5) はこれで置き換える。0 / 1 項目・2 群について、両群がいるマッチング得点にわたり
$\mathrm{STD\ P\text{-}DIF}=\sum_sK_s(P_{Fs}-P_{Rs})/\sum_sK_s$。$K_s$ は焦点群（既定。Dorans & Kulick, 1986）、
参照群、全体の人数。表には $P_F$、標準化した $P_R^{*}=\sum_sN_{Fs}P_{Rs}/\sum_sN_{Fs}$、そのオッズ比
$\hat\alpha_{\mathrm{STD}}$ と $\Delta_{\mathrm{STD}}=-2.35\ln\hat\alpha_{\mathrm{STD}}$（Dorans & Holland, 1993。
difR の `stdAlpha` と同じく常に焦点群の重み）、Dorans, Schmitt & Bleistein (1992) の分類 A（$\le0.05$）、
B（$\le0.10$）、C も載せる。**決定**: (1) 検定のない方法なので、表に `p`・`adj_p` はなく、関数に `p_adjust`・
`alpha` もない。`flagged`、`flag_history`、純化は $\lvert\mathrm{STD\ P\text{-}DIF}\rvert>$ `threshold`
（既定 0.1。difR の `thrSTD`）を使う。このために `_run()` は検出の規則を引数で受け取る。(2) 符号は文献どおり
（負: 焦点群にとって難しい）で、$\hat\alpha>1$ を読む $\Delta_{MH}$ とは逆になる。`odds_ratio` と `delta` は
`mantel_haenszel()` と同じ向き。(3) 0 / 1 項目だけ。STD P-DIF の標準誤差（Dorans & Holland, 1993）は、照合できる
R の実装がないので出さない。

**SIBTEST（`sibtest()`。V60）。** Shealy & Stout (1993) の一様 DIF の検定で、回帰補正つき。順序のある項目にも
使える（Chang, Mazzeo & Roussos, 1996。mirt と同じく、項目得点に同じ推定量を使う）。マッチング得点 $X$ はアンカー
項目の合計から検定する項目を除いたもので、外部の `matching` は使えない（補正にマッチング項目の数 $n$ と各群での
α 係数 $\hat\rho_g$ が要る）。$\hat\beta=\sum_k\hat p_k(\bar Y^{*}_{Rk}-\bar Y^{*}_{Fk})$、
$\hat\sigma^2=\sum_k\hat p_k^2(s^2_{Rk}/N_{Rk}+s^2_{Fk}/N_{Fk})$、
$\bar Y^{*}_{gk}=\bar Y_{gk}+\hat M_{gk}(\hat V_k-\hat V_{gk})$、
$\hat V_{gk}=[\bar X_g+\hat\rho_g(k-\bar X_g)]/n$、$\hat V_k$ は 2 群の平均、$\hat M_{gk}$ は $k$ の両隣の観測得点の
間の傾き。$\hat\beta>0$ は参照群に有利。**決定**: (1) 有効な層の規則は、結果を比べられるように mirt に合わせる:
各群に `min_count`（mirt の `Jmin`、5）人を超える回答者がいる、各群で検定項目の得点が一定でない、観測された
$X$ の最小・最大でない。(2) $\hat p_k$ は既定で全体の割合（mirt）、`weights="focal"` で焦点群の割合（Shealy &
Stout。mirt の `pk_focal`）。(3) **mirt との違いが 1 つある**: 有効な層の隣の得点にある群の回答者がいないとき、
mirt は $\hat M_{gk}$ でその群の平均を 0 とする。空のセルに平均はないので、`sibtest()` はその層を除く。(4) 純化は
difR の規則（`_run()`）。検定する項目は自分のマッチング得点に入らない。**含めないもの**: Crossing SIBTEST
（mirt は交差点を有効数字 1 桁に丸め、0 で埋めた層も含めて回帰する。これらの選択を確かめられる別の実装がない）、
項目束、当て推量の補正。

**デルタプロット（`delta_plot()`、`DeltaPlotResult`。V61）。** Angoff & Ford (1973) の方法。オーナーの依頼
（2026-12-31）で追加した。$\Delta_{gj}=4\Phi^{-1}(1-p_{gj})+13$。主軸 $\Delta_F=a+b\Delta_R$ は
$b=[s_F^2-s_R^2+\sqrt{(s_F^2-s_R^2)^2+4s_{RF}^2}]/(2s_{RF})$、$a=\bar\Delta_F-b\bar\Delta_R$。
$D_j=(b\Delta_{Rj}-\Delta_{Fj}+a)/\sqrt{b^2+1}$。**決定**: (1) 結果は専用のクラスにする。マッチング得点も検定も
なく、主軸としきい値は `DIFResult` に置き場所がない。共通のフィールド（`anchor_items`、`n_iter`、`converged`、
`flag_history`、`flagged_items`）は同じ意味で使う。(2) 既定は deltaPlotR と同じ `threshold="normal"`
（Magis & Facon, 2012）。数値を与えると固定のしきい値になる。(3) 純化は Magis & Facon (2013) に従い、しきい値の
3 つの規則を `"ipp1"`、`"ipp2"`、`"ipp3"` と呼ぶ。検出されない項目が 3 つ未満になったら、収束しないまま止める。
`n_iter` は純化の反復だけを数える（deltaPlotR の `nrIter` は最初の当てはめも数える）。(4) 正答率は
`proportion_range` に収める（deltaPlotR の `extreme = "constraint"`）。`"add"` の規則は含めない。(5) 欠測を
許す。正答率はその項目に答えた回答者から求める。

**標準化平均差（`standardized_mean_difference()`。V62）。** STD P-DIF を順序のある項目に広げた Dorans & Schmitt
(1991) の指標。オーナーの依頼（2026-12-31）で追加した。$\mathrm{SMD}=\sum_kw_k(\bar x_{Fk}-\bar x_{Rk})$、
$w_k=n_{Fk}/\sum_kn_{Fk}$。**決定**: (1) 標準誤差は Zwick & Thayer (1996) が薦める、Mantel の超幾何モデルに
よるもの。層 $k$ の得点を所与とすると
$\bar x_{Fk}-\bar x_{Rk}=F_k(1/n_{Fk}+1/n_{Rk})-\sum_{i\in k}x_i/n_{Rk}$ は焦点群の得点和 $F_k$ の一次式なので、
$\operatorname{Var}(\mathrm{SMD})=\sum_kw_k^2(1/n_{Fk}+1/n_{Rk})^2\operatorname{Var}(F_k)$（$\operatorname{Var}(F_k)$
は `mantel()` と同じ）。彼らが小さすぎるとした多項モデルの標準誤差は含めない。(2) `standardization_dif()` と違い検定が
ある（$z=\mathrm{SMD}/SE$、両側の正規確率）ので、共通の `p`・`adj_p`・`flagged` の列と p 値による純化を使う。
(3) `effect_size` は $\mathrm{SMD}/s_x$（$s_x$ は全回答者での項目の標準偏差、分母 $N-1$）。分類 A / B / C は
0.17 と 0.25 で区切り（Zwick, Thayer & Mazzeo, 1997）、有意性は織り込まない。ETS の規則は Mantel 検定が有意である
ことも求めるが、それは `mantel()` の `flagged` で見る。(4) 重みは焦点群だけ（SMD の定義）。

**順序ロジスティック回帰（`ordinal_logistic_dif()`。V67）。** 順序のある項目のためのロジスティック回帰法
（Zumbo, 1999; French & Miller, 1996; Crane et al., 2006）。flexpyirt#102 で 2 本目の PR に回した部分。検定する
項目（観測された得点 $c_0<\dots<c_{m-1}$）は比例オッズモデル（McCullagh, 1980）
$\operatorname{logit}P(x\ge c_k)=\alpha_k+\beta_1S$ $(M_0)$、$+\beta_2G$ $(M_1)$、$+\beta_3SG$ $(M_2)$、
$k=1,\dots,m-1$ に従うとし、検定は `logistic_dif()` と同じ: $M_0$ と $M_2$（`kind="both"`、$df=2$）、$M_0$ と
$M_1$（`"uniform"`）、$M_1$ と $M_2$（`"non_uniform"`、$df=1$）を、尤度比、または大きいほうのモデルで加えた係数の
Wald 統計量で比べる。**決定**: (1) **`logistic_dif()` を広げず、新しい関数にする**。`logistic_dif()` は 0 / 1 で
ない項目を `SpecificationError` で断っており、flexpyirt がそれを再公開している。ほかの得点を受け付けると、文書に
書いたエラーが結果に変わる。また引数に `pseudo_r2` が要るが、これは 2 値の関数のこれまでの出力には意味がない。
関数を分ければ既存の結果は何も変わらず、このモジュールにすでにある対（`mantel_haenszel()` と `mantel()`、
`standardization_dif()` と `standardized_mean_difference()`）とも揃う。(2) **引数と表の列は `logistic_dif()` と同じ**
（`kind`、`test`、`_run()` による純化、`p_adjust`、`delta_r2`、2 つの分類、`group_coefficient`、
`interaction_coefficient` とその標準誤差）で、`pseudo_r2` だけを加える。`method` は `"ordinal_logistic"`。
カテゴリが 2 つならモデルは `logistic_dif()` の $M_0$〜$M_2$ で、2 つの関数は同じ表を返す（テストする）。
(3) **マッチング得点**: 共通の規則（`_matching_score()`）。アンカー項目の得点の和に、検定する項目がアンカーで
なければその得点を加えたもの、または外部の `matching`。モデルには数値として入るので連続でもよい。
(4) **カテゴリ**: 検定する項目について、両群を合わせたデータで観測された異なる得点を小さい順に並べたもの。得点は
$0,\dots,m-1$ でなくてよい。だれも取らなかった得点はカテゴリにしない（そのしきい値には最尤推定値がない）ので、
両隣のカテゴリが隣り合うだけになる。片方の群にしかないカテゴリは残す。検定する項目のモデルに入るのは得点の順序
だけである（得点の値はマッチング得点には入る）。観測された得点が 1 つしかない項目は NaN の行と
`FlexpycttWarning` になる。(5) **パラメータの取り方と符号**: 左辺を $P(x\ge c_k)$ とするので、$\beta_2<0$ は
$S=0$ で焦点群が各カテゴリに達するオッズが低い（その項目が焦点群に難しい）ことを表し、`logistic_dif()` の係数と
同じ向きになる。しきい値 $\alpha_k$ は $k$ について減少し、$\alpha_1$ は 2 値モデルの切片にあたる。ほかの
プログラムとの対応: `MASS::polr` と `ordinal::clm` は $\operatorname{logit}P(x\le c_{k-1})=\zeta_k-\eta$ と書くので、
係数はこちらと等しく、$\zeta_k=-\alpha_k$。`VGAM::vglm(cumulative(parallel = TRUE))` は
$\operatorname{logit}P(x\le c_{k-1})=\alpha^{V}_k+\eta^{V}$ と書くので、切片も係数も符号が逆になる。
`cumulative(reverse = TRUE)` と `propodds()`（difR の `difPolyLogistic()` が使う）はこちらと同じ取り方である。
(6) **推定**（`_dif.ordinal_logistic_fit()`）: 対数尤度
$\ell=\sum_i\ln[F(\eta_{i,y_i})-F(\eta_{i,y_i+1})]$（$\eta_{ik}=\alpha_k+\mathbf x_i^\top\boldsymbol\beta$、
$\eta_{i0}=+\infty$、$\eta_{im}=-\infty$、$F$ はロジスティック分布関数）を、解析的な勾配とヘッセ行列による
Newton–Raphson で最大化する。初期値は $\boldsymbol\beta=0$ と観測された累積比率のロジット。$\ell$ を下げる
ステップやしきい値の順序を崩すステップは半分にする。相対的なステップの最大値が $10^{-10}$ を下回ったら止める
（最大 100 回）。カテゴリの確率は $F(u)[1-F(l)](1-e^{l-u})$ として計算し、裾での桁落ちを避ける。$\ell$ は凹
（Pratt, 1981）なので、最大点があれば一意である。分離があると最大点がなく、反復は収束せずに終わり、
`logistic_dif()` と同じく `ConvergenceWarning` を出す。(7) **標準誤差は観測情報行列**
$-\partial^2\ell/\partial\theta\partial\theta^\top$ から（`polr`、`clm` と同じ）。累積ロジットモデルは $m>2$ では
正準リンクのモデルでないので、期待情報行列とは一致しない。VGAM、したがって difR の Wald 統計量は期待情報行列を
使うので、Wald 統計量は数 % 違う（§10、V67）。$m=2$ では両者は一致する。(8) **効果量**:
`pseudo_r2="nagelkerke"`（既定）は `logistic_dif()` の $R^2_N$ で、$D_{\text{null}}$ はしきい値だけのモデルの逸脱度
（$-2\sum_cn_c\ln(n_c/N)$）。これで 0 / 1 項目では 2 つの関数が一致する。`"mckelvey_zavoina"` は
$R^2_{MZ}=\widehat{\operatorname{Var}}(\hat\eta)/[\widehat{\operatorname{Var}}(\hat\eta)+\pi^2/3]$
（McKelvey & Zavoina, 1975。分母 $N-1$、`VGAM::R2latvar()` と同じ）で、Zumbo (1999) が順序のある項目に薦める
もの。分類は `logistic_dif()` と同じく Zumbo–Thomas と Jodoin–Gierl の区切りを $\Delta R^2$ だけに当てる。
Jodoin & Gierl の区切りは 0 / 1 項目について導かれたもので、そのことを docstring に書く。**含めないもの**:
隣接カテゴリロジットモデル（尤度が別で、手元の参照は `VGAM::acat` だけになる。両方のモデルを持つ difNLR の
`difORD()` はインストールされていない）。部分比例オッズモデルと比例オッズの仮定の検定。3 群以上。lordif の、
IRT の得点を使う反復的な純化（推定済みのモデルが要る）。

## 9. 古典的項目分析（V46）

`item_analysis.py`（NumPy / SciPy / pandas）に置く。flexpyirt からも再公開する（flexpyirt の issue #101）。API は issue で提案し、オーナーが承認したもの（2026-11-26）: `score_responses()`、
`item_analysis()`、`coefficient_alpha()`（`AlphaResult`）、`coefficient_omega()`（`OmegaResult`）、
`distractor_analysis()`。名前は flexpyirt のモデルに基づく `reliability()` と重ならない。**issue の案からの変更**
（シグネチャは変えていない）: `AlphaResult` に `confidence_level` を加え、`if_deleted` は `alpha` と
`standardized_alpha` の両方を持つ。`OmegaResult` に当てはめた相関行列 `correlation` と、ω の計算前に反転した `reversed_items` を加えた。`score_responses()`
はキーを列の順の列としても受け取る。
**欠測**（オーナーの決定事項 2。issue の既定 `"pairwise"`）: すべてペアワイズの共分散行列 $C$（R の
`cov(use = "pairwise")`）から計算し、標準化 α と ω にはペアワイズの相関行列（R の `cor(use = "pairwise")`。
`cov2cor(C)` ではない）を使う。psych の `alpha()` と同じ。`"listwise"` では先に欠測のある行を除く。どちらでも
1 つも回答のない行は除くので、`n_obs`（Feldt の $n$）は 1 つ以上回答した回答者の数になる。psych は `nrow(x)`。
**項目–合計・項目–残りの相関**は $c_j=\sum_l C_{jl}$ として $c_j/\sqrt{C_{jj}\,\mathbf 1^\top C\mathbf 1}$ と
$(c_j-C_{jj})/\sqrt{C_{jj}(\mathbf 1^\top C\mathbf 1-2c_j+C_{jj})}$。欠測がなければ $T$ と $T-x_j$ との Pearson 相関。
psych の `r.drop` は同じ式だが、`raw.r` は `rowSums(x, na.rm = TRUE)` との相関で、欠測を合計の 0 点として
扱うので α の元になる量ではない。flexpyctt は両方の列を $C$ から求め、`alpha`・`alpha_if_deleted` と同じ行列を
表すようにした。欠測時の `raw.r` との違いはテストし、文書に書いた。
**多分系列・双列相関**（`correlation="polyserial"`）: Olsson, Drasgow & Dorans (1982) の 2 段階推定量
$\hat\rho=r\,\sigma_j/\sum_k\phi(\tau_{jk})$。$\sigma_j$ は項目の SD（分母 $n$）、$\tau_{jk}$ は累積割合の
$\Phi^{-1}$ で、どちらも項目の観測された得点から求める。$r$ は上の Pearson の項目–合計（–残り）相関。polycor の
`polyserial(ML = FALSE)`、欠測のないときの psych の `polyserial()` と同じで、2 カテゴリでは
$r\sqrt{pq}/\phi(\Phi^{-1}(p))$。issue の「周辺から閾値、次に $\rho$」はこの推定量を指す。polycor の 2 段階版は
$\rho$ について最大化しない（最尤の多分系列相関 `ML = TRUE` は提供しない）。psych の `biserial()` は $p,q$ を
使いながら合計の分母 $n-1$ の SD で割るので、この値の $\sqrt{(n-1)/n}$ 倍になる（テスト済み）。$[-1,1]$ の外の
推定値は psych と同じく $\pm1$ にし、`HeywoodWarning` を出す。`difficulty` は平均を観測された最大得点で割るので、
得点は 0 以上とする。
**ω**: 1 因子の ULS 解（`efa()` のカーネル `_efa.fit_factors`）から、$s_j=\operatorname{sign}(\lambda_j)$（負荷量
0 なら $+1$）として $\omega_t=1-\sum_j(1-\lambda_j^2)/\mathbf s^\top R\mathbf s$。分母に観測された合計の分散を使う、
既定の `flip = TRUE` での psych の `omega.tot`（Revelle & Zinbarg, 2009）と同じ。負の負荷量の項目は psych と同じく
反転する（flexpyirt#127 のレビュー）。反転しないと、逆転項目が 1 つあるだけで $\mathbf 1^\top R\mathbf 1$ が小さくなり、誰も
使わない合計の ω になる。反転は黙って行わない。`FlexpycttWarning` で項目名を示し、`OmegaResult.reversed_items` に
挙げる。`loadings` と `correlation` は採点したままの項目のもの。先に項目を逆転採点しても同じ ω になる（テスト済み）。モデルが
含意する形 $(\sum\lambda)^2/((\sum\lambda)^2+\sum\psi)$ は完全に適合するときだけ一致し、返さない。`efa()` ではなく
カーネルを呼ぶので 3 項目でも計算できる（丁度識別のモデルで、`efa()` は自由度 0 として受け付けない）。Pearson の
行列が正定値でないとき（ペアワイズの行列ではありうる）は、`polychoric()` と同じく `smooth_correlation` で平滑化
する。issue に挙げた lavaan の 1 因子 CFA は参照に使わなかった。共分散行列への ML で、推定量も尺度も違う。
**キーによる採点と選択肢**: 選択肢はセルごとに `==` で比べるので、どの型のコードでもよい。誰も選ばない正答
選択肢は警告する（キーのコードや型の違いであることが多い）。`distractor_analysis()` では無回答は $T$ で 0 点。
各選択肢の統計量はその項目に答えた回答者で計算し、誰も選ばなくても正答は行に含める。得点群は R の
`cut(T, quantile(T, 0:G/G), include.lowest = TRUE)`（type 7 の分位点。同点は分けない）。分位点が重なったら、
黙って群を併合せずにエラーにする。
**照合（V46）**: `validation/r/ctt_item_analysis_reference.R`。§10 を参照。
**範囲外**（issue と同じ）: 階層 $\omega$、折半法、Guttman の $\lambda$、glb、上位下位 27% の識別指数、図（flexpyirt#103）、
ウェイト。折半法、Guttman の $\lambda$、glb、階層 $\omega$ はあとで追加した（§12）。

## 10. 検証

参照値は R で生成し、JSON として `tests/reference/` にコミットする。CI では R を実行しない。生成スクリプトは
`validation/r/` にあり（リポジトリのルートから実行する）、`validation/simulation/` には DIMTEST のシミュレーション
研究がある。ケースの番号は flexpyirt の一覧（V1〜V57）の続きで、同じケースは両方のリポジトリで同じ番号を持つ。
V58 以降は flexpyctt だけのケース。

| ID | 内容 | 参照 | MS |
|---|---|---|---|
| V24 | ポリコリック・テトラコリック相関（シミュレーションのテトラコリック、2〜5 カテゴリの混在、10% MCAR、空のセルが 1 つの 2 x 2 表、LSAT7、Science）と平滑化 | lavaan の `lavCor(..., ordered = , missing = )`、psych の `polychoric(..., smooth = FALSE, correct = 0)`、`cor.smooth()` | M5 |
| V25 | 次元数: V24 の行列での EKC、MAP（2 乗と 4 乗）、PCA・SMC の固有値。正規データの平行分析の参照（3 つの大きさ） | EFAtools の `EKC()`、`PARALLEL()`、psych の `vss()$map`、EFA.dimensions の `MAP()`、4 乗版 MAP の R による独立な実装 | M5 |
| V27 | DETECT: 確認的（シミュレーションの 2 次元で正しい・誤った分割、1 次元、Science）と探索的（3 クラスタのシミュレーション、分割を指定） | sirt の `conf.detect(use_sum_score = TRUE, smooth = FALSE)`、`expl.detect(use_sum_score = TRUE, estsample = )` | M5 |
| V28 | EFA（ULS、ML。Hull の上限までのすべての $k$）と Hull 法（CAF、CFI、RMSEA）。V24 の行列のうち変数が 6 つ以上のものとシミュレーションの行列 2 つ | EFAtools の `EFA(method = , rotation = "none")`、`HULL(method = , gof = )`、psych の `fa(fm = "minres" / "ml", rotate = "none")` | M5 |
| V29 | 比較データ法: 主因子法、書き出した乱数による 1 因子の母集団の生成、順位和検定、3 因子の連続・2 因子の順序・1 因子の 2 値のデータでの `CD()` | EFAtools の `.paf_iter`、`.simulate_cfm_empirical`、`CD()`、`wilcox.test(x, y, "less")` | M5 |
| V30 | DIMTEST: 第 1 種の誤りと検出力（2PL。$N$ 1000〜2000、$J$ 20〜30。1 次元と相関 0.7〜0.8 の 2 次元。各 200 反復） | なし（DIMPACK 以外に実装がない）。`validation/simulation/dimtest_study.py` | M5 |
| V46 | 古典的項目分析（flexpyctt）: キーによる採点、α（ペアワイズとリストワイズ）、項目統計量、点双列・双列・多分系列相関、ω total（Pearson とポリコリック）、選択肢分析。シミュレーションによる 10 項目の多肢選択データ（欠測なし、5% MCAR）と 6 項目の 0〜4 のデータ（欠測なし、6% MCAR） | なし（mirt ではない）: psych `alpha()`、`score.multiple.choice()`、`responseFrequency()`、`polyserial()`、`biserial()`、`fa()`、`omega(nfactors = 1)`。ltm `cronbach.alpha()`、`biserial.cor()`。polycor `polyserial(ML = FALSE)`。lavaan `lavCor()`。選択肢の統計量は素の R | flexpyctt |
| V47 | 観測得点による DIF（flexpyctt、flexpyirt#102）: 連続修正の有無、Holm / BH、純化、利用者のアンカー、外部のマッチング変数を含む Mantel–Haenszel（`difR::verbal`、均一・不均一 DIF を入れたシミュレーションの 2PL）。3 群と名義カテゴリの一般化 MH（シミュレーションの段階反応）。Mantel 検定と Liu–Agresti のオッズ比。ロジスティック回帰（both / uniform / non-uniform、尤度比 / Wald、純化、アンカー、マッチング） | difR 6.1.0 の `difMH()`、`difGMH()`、`difLogistic()`、`difMantel.poly()`、`liu_agresti_ccor()`。`stats::mantelhaen.test()`。R での直接の実装: `validation/r/ctt_dif_reference.R`。Liu & Agresti（1996、表 1）の計算例 | — |
| V58 | 条件付き測定標準誤差: Lord、Keats（KR-20、KR-21）、得点群内の分散分析、Feldt–Qualls（項目・2 分割・3 分割を部分とする）、Mollenkopf（2 次と 3 次）、Thorndike、得点 ± z·CSEM の信頼帯。シミュレーションの 12 項目 0 / 1 データ（$N=400$）と 8 項目 0〜3 データ（$N=300$） | csemTools 0.2.1 `csemBinom()`、`csemFSG()`、`csemFeldtQualls()`、`csemMF()`、`csemThorndike()`、`kr20()`、`kr21()`。回答者が 1 人の得点での Feldt–Qualls の推定値は base R | — |
| V59 | 標準化法による DIF: 焦点群・参照群・全体の重みによる STD P-DIF、標準化オッズ比、純化（しきい値 2 通り）、利用者指定のアンカー、外部のマッチング変数（`difR::verbal`、DIF 項目 3 つのシミュレーション 2PL） | difR 6.1.0 `difStd()` | — |
| V60 | SIBTEST: 全体・焦点群の重み、回帰補正の有無、`min_count` での $\hat\beta$、標準誤差、$\chi^2$、$p$。純化、Holm / BH、利用者指定のアンカー（`difR::verbal`、シミュレーション 2PL、シミュレーションの 0〜3 項目） | mirt 1.49 `SIBTEST()`、difR 6.1.0 `difSIBTEST(type = "udif")` | — |
| V61 | デルタプロット: デルタ、主軸、距離、固定と正規近似のしきい値、IPP1 / IPP2 / IPP3 による純化、別の $\alpha$、5% の欠測、正答率 1、別の正答率の範囲（`difR::verbal`、30 項目で DIF 項目 4 つのシミュレーション Rasch データ） | deltaPlotR 1.9 `deltaPlot(type = "response", extreme = "constraint")` | — |
| V62 | 標準化平均差: 合計得点によるマッチング、利用者指定のアンカー、外部のマッチング変数、純化での SMD、Zwick–Thayer の標準誤差、$z$、$p$、効果量（シミュレーションの段階反応、0〜3 点の 10 項目、DIF 項目 2 つ）。0 / 1 項目（`difR::verbal`）。層が 1 つの場合 | 多値の SMD には参照実装がない: 定義どおりの base R（`validation/r/ctt_dif_smd_reference.R`）。0 / 1 項目は difR 6.1.0 `stdPDIF()`。層が 1 つのときは Mantel の統計量 $(N-1)r^2$。標準誤差はシミュレーション | — |
| V63 | 信頼性の下界: Guttman の $\lambda_1$〜$\lambda_6$、折半係数の最大・最小・平均とそれを与える分け方（シミュレーションの順序項目: 5 カテゴリ 8 項目、4 カテゴリ 9 項目、2 値 12 項目、最初のデータに 8% の欠測を入れたもの）。標準化した項目での同じ量。与えた 2 つの分け方での Spearman–Brown と Flanagan–Rulon の係数 | psych 2.6.5 `splitHalf(covar = TRUE, check.keys = FALSE, brute = TRUE)`、`guttman()`（相関行列）。半分ずつの得点の base R `cor()` | — |
| V64 | Revelle の $\beta$ と最悪の分け方: シミュレーションの順序項目（1 因子の 8 項目、4 項目と 6 項目のクラスタからなる 10 項目、3 つのクラスタの 11 項目、その 10 項目の 2 項目を逆転したもの、その 10 項目に 8% の欠測を入れたもの、列挙できない 30 項目）。Bauer (2026) の Example 2.6。Bauer (2026, §3.3) の 2 つのシミュレーション設計による 8、11、14 項目の相関行列 90 個 | blox 0.0.2 `bd.approx(search = "exhaustive")` と `bd.approx()`（HC-SVD）に `hc.beta()`。テストの中に書いた列挙 | — |
| V65 | 分布によらない標準誤差（van der Ark, 2025）: $\lambda_1$、$\lambda_2$、$\alpha$、Spearman–Brown の係数と、項目ごとの項目–残り相関、項目を除いたときの α。シミュレーションの順序項目（4 カテゴリ 6 項目で $N=300$、5 カテゴリ 5 項目で項目数の違う分け方、$N=150$）、2 値 8 項目（$N=400$）、論文の Table 2 の 0 / 1 の 3 項目（$N=425$）。標準誤差と被覆率のシミュレーション | 著者の R 関数（`seFunctions.R`、osf.io/y3bae）。R での 2 段階の手続きと `numDeriv::jacobian()`（numDeriv 2016.8-1.1）、飽和モデルで定義したパラメータの lavaan 0.7.2 の頑健な標準誤差（`estimator = "MLM"`）、base R による付録 F の行列 | — |
| V66 | $\alpha$、$\lambda_2$、$\lambda_6$、$\omega$ のベイズ推定（Pfadt et al., 2022）: 事後の尺度行列と自由度、共分散行列から決まる係数の事後分布、$\omega$ のサンプラーの完全条件付き分布と出力、HPD 区間と等裾区間、分割 $\hat R$ と有効標本サイズ（シミュレーションの正規項目: 6 項目、$N=200$。5 カテゴリのシミュレーション項目: 5 項目、$N=60$ と、その最初の 30 行。別の事前分布でも）。論文に印刷された共分散行列による Cavalini の例（$N=828$）。大標本での一致と被覆率のシミュレーション | base R（`rWishart()`、論文の式をそのまま書いたもの、式 10〜13 から書いた $\omega$ のサンプラー）。coda 0.19-4.1 `HPDinterval()`、`effectiveSize()`。lavaan 0.7.2 `cfa()`。Bayesrel 0.8.0 `strel()`（ケースごとに標本 99,000 個。LaplacesDemon 16.1.8 とともに）。論文に印刷された数値 | — |
| V67 | 順序ロジスティック回帰による DIF: 各項目の比例オッズモデル $M_0$、$M_1$、$M_2$（しきい値、係数、標準誤差、共分散、対数尤度）、both / uniform / non-uniform の尤度比統計量と Wald 統計量、Nagelkerke と McKelvey–Zavoina の $\Delta R^2$、純化（1〜3 ステップ、Holm / BH、別の $\alpha$）、利用者のアンカー、外部のマッチング変数（シミュレーションの段階反応、8 項目: 3 カテゴリで $N=700+350$。1、2、4、7 点の 4 カテゴリで $N=600+600$。DIF のない 5 カテゴリで $N=450+250$。DIF 項目 4 つの 5 カテゴリで $N=800+500$） | ordinal 2025.12.29 の `clm()`。MASS 7.3.65 の `polr()`。VGAM 1.1.14 の `vglm(cumulative(parallel = TRUE, reverse = TRUE))`、`R2latvar()`。DescTools の `PseudoR2()`。difR 6.1.0 の `difPolyLogistic()` | — |
| V68 | 条件付き測定標準誤差への追加: Lord の複合二項（強真の得点）モデル（$k$、すべての得点での CSEM、2 項近似の分布）。項目のブートストラップ（層なしと層あり、20,000 回）。尺度得点の CSEM・全体の SEM・信頼性（二項法と、$C$ = 1, 2, 3 と既定値での傾きによる Feldt–Qualls の近似法。線形、曲線、丸めた変換、S 字の変換）。シミュレーションの 12 項目 0 / 1 データ（$N=400$）と 8 項目 0〜3 データ（$N=300$） | betafunctions 2.0.0 `Lords.k()`、`dcBinom()`。式から書いた base R（2 項近似の分布の列挙と、定義の条件の根としての $k$。ブートストラップの極限の閉じた式と層別ブートストラップ。二項分布を変換で写す列挙。傾き）。csemTools 0.2.1 `csemBoots()`、`scaleCSEM(method = "approx")`。`csemStrong()` は違いを記録するためだけ | — |
| V69 | ten Berge と Zegers の $\mu_0$〜$\mu_3$、psych の $\lambda_5'$、最大下界とその独自分散: シミュレーションのデータ（分散の異なる連続の 4 項目と 6 項目、5 カテゴリの 8 項目、0 / 1 の 12 項目、4 カテゴリで 2 因子の 10 項目と 20 項目、8 項目に 5% の欠測を入れたもの。listwise と pairwise）と、5 つの共分散行列（psych の 4 つの下位テスト、1 因子、負荷量が 1 つだけ大きい 1 因子、複合対称、負の共分散）。標準化した項目での同じ $\mu$ と $\lambda_5'$ | psych 2.6.5 `tenberge()`、`guttman()`（相関行列）。glb は、Rcsdp 0.1.57.6 による psych の `glb.algebraic()`、base R で双対の半正定値計画を BFGS で最小化したもの、閉じた式、緩い比較としての `glb.fa()` | — |
| V70 | `efa()` の回転と `factor_rotation()`: varimax、quartimax、oblimin（$\gamma$ = 0 と −0.5）、geomin（$\varepsilon$ = 0.01 と 0.05）、promax（べき 4 と 3）を、Kaiser の正規化なしとありで、7 つの負荷行列に当てる（2〜4 因子、8〜16 項目。単純構造、交差負荷、一般因子、geomin の局所解が 2 つあるもの。最後の行列では 20 個の乱数の出発点の最良解も比べる）。シミュレーションのデータで `efa(rotation=...)` を最初から最後まで（3 因子で連続の 12 項目、2 因子で順序尺度の 10 項目のポリコリック相関、4 因子で連続の 16 項目） | GPArotation 2025.3.1 `Varimax()`、`quartimax()`、`oblimin()`、`geominQ()`（`eps` = 1e-9、…、1e-6 のうち 3,000 反復で収束するいちばん小さいもの）。`stats::varimax(eps = 1e-15)`。base R で書いた promax の式。psych 2.6.5 `Promax()`、`kaiser(rotate = "Promax")`、`fa(fm = "minres", rotate = ...)`。`stats::promax()` は違うことを記録するだけ | — |
| V71 | `schmid_leiman()` と `hierarchical_omega()`: 一般因子と群因子への負荷、2 次の負荷、$\omega_h$、$\omega_t$、説明された共通分散、群因子ごとの表。シミュレーションのデータ（群因子 3 つで連続の 12 項目、順序尺度の 12 項目の Pearson 相関とポリコリック相関、群因子 4 つの 16 項目と 5 つの 20 項目、弱い一般因子、逆転項目 3 つ、5% の欠測、0 / 1 の 16 項目のテトラコリック相関）、2 因子と 1 因子、geomin と promax の回転、ML による抽出、与えられた 4 つの解（相関が正と負の 2 因子、2 次の Heywood ケース、3 因子） | psych 2.6.5 `omega()`（最初から最後まで）と、与えた解からの `omega(m = パターン, Phi = ...)`。同じ手順を base R で書き、GPArotation 2025.3.1 の回転を収束するまで回し、2 次は `fa()` で求めたもの。ポリコリック行列は lavaan 0.7.2 `lavCor()` | — |

各ケースについての記述:

- **ポリコリック相関（V24、M5）**: mirt との照合ではない。順序変数に対する lavaan の `lavCor`（`nlminb` に解析的な
  勾配とヘッセ行列を与えた two-step 最尤法、$|\rho|\le0.999$、既定の `zero.add = c(0.5, 0)`）を厳密な参照値とする。
  lavaan が非収束の警告を出したらスクリプトを止める。psych の `polychoric` は既定の許容誤差の `optimize()` と
  `mnormt::sadmvn` を使うので、1e-3 までの照合とし、欠測のないデータで、空のセルを補正したペアを除いて比べる
  （`global = TRUE` の psych は補正しない）。カテゴリ数が異なると psych はペアごとの閾値を使い、欠測があると結果が
  ずれる（MCAR のケースで 6e-3）ため、そのケースは lavaan とだけ比べる。さらに各ペアの two-step の勾配が推定値で
  0 になることも確かめる。2 変量正規分布の分布関数は Plackett の積分と単体テストで比べる。
- **次元数（V25、M5）**: 決定的な量は V24 の lavaan の行列から R で計算するので、両側が同じ入力を見る。
  EFA.dimensions と EFAtools を両方読み込むと EFA.dimensions の `PARALLEL()` が EFAtools のものを隠すため、
  スクリプトでは `EFAtools::` を明示する。EFA.dimensions の 4 乗版 MAP は $(\operatorname{tr}(R^{*4})-p)/(p(p-1))$
  （行列のべき乗。このデータで 1 を超える）なので、4 乗版は要素ごとの独立な実装と比べ、EFA.dimensions の値は記録
  するだけにする。正規データの参照は両側とも確率的なので、テストは固定のキーを使い、平均は $z$（反復から求めた標準
  誤差、独立な 2 つの平均なので $\sqrt2$ 倍）で、95 パーセンタイルは絶対誤差で比べる。
- **DETECT（V27、M5）**: sirt の `conf.detect()` は `smooth = FALSE` で呼ぶ。既定の `smooth = TRUE` で
  `use_sum_score = TRUE` だと、標準化した総得点から生の項目得点を引くので、残りの得点の群が誤る（DESIGN §4）。
  `expl.detect()` は自分で `smooth = FALSE` にする。その戻り値の `detect.unweighted` は検証用の半分の指標だけを
  持つので、推定用の半分の指標はスクリプトで推定用の行に `conf.detect()` を当てて計算し直す。
- **EFA と Hull（V28、M5）**: 回転しない負荷量は、含意する $\Lambda\Lambda^\top$（列の符号と等しい固有値の順に
  よらない）で比べる。`HULL()` の上限 $J$ は乱数を使う平行分析から決まるので、スクリプトは `settings$n_fac_max` を
  記録し、テストはそれを `max_factors` として渡す。EFAtools の `optim()` による解は flexpyirt より収束が粗いので、
  テストでは EFAtools の $\psi=1-h^2$ での目的関数値を flexpyirt の値が上回らないことも確かめる。残る差は Heywood の解
  （独自性が境界にある）で最も大きく、Hull は真の因子数を超える $k$ でそれを含む。
- **比較データ法（V29、M5）**: CD は両側とも乱数を使う。生成器は、EFAtools の乱数を R で再現し（`set.seed` の
  あと、生成器と同じ順に `sample()` / `rnorm()` を呼ぶ）、書き出して flexpyirt に与えることで厳密に確かめる。負荷量の
  符号が生成器で決まる 1 因子では厳密に一致する。選択は答えがはっきりしたデータで確かめ、平均 RMSE は各側が別の
  母集団を引くので緩く比べる（採用された因子数では 15%。棄却された追加の因子では 60%。こちらは 1 つの母集団による
  ばらつきがずっと大きく、EFAtools の値 0.048 に対して 6 つのシードで 0.044〜0.072 になる）。JSON の `auto_unbox` は要素が 1 つの $p$ 値のベクトルをスカラーにするので、スクリプトは
  `as.list()` で書く。
- **DIMTEST（V30、M5）**: 参照値との照合ではなくシミュレーション研究で受け入れる（表は DESIGN §7）。200 反復で
  .05 での第 1 種の誤りは 0.5〜1.0%（保守的。ブートストラップは偏りを除くが、帰無仮説の下での $T$ の SD は 0.72 程度）、
  検出力は 0.99〜1.00。`uv run python validation/simulation/dimtest_study.py`（約 4 分）で再実行できる。テストは帰無
  20 反復と対立 10 反復を実行する。
- **古典的項目分析（V46、flexpyctt、flexpyirt#101）**:
  `validation/r/ctt_item_analysis_reference.R`（R 4.6.2、psych 2.6.9、ltm 1.2.0、
  polycor 0.8.2、lavaan 0.7.3）が `tests/reference/v46_item_analysis.json` を書き、
  `tests/test_item_analysis.py` で照合する。シミュレーションの 4 例: 多肢選択 10 項目（$N=500$、
  正答と誤答の引きつけ方を変え、1 項目は 5 選択肢）の欠測なしと 5% MCAR、0〜4 で採点する 6 項目（$N=300$、
  段階反応モデル）の欠測なしと 6% MCAR。ほかに丁度識別の ω を見る 3 項目と、0〜4 の欠測なしデータの 1 項目を逆転採点したもの（psych の既定の
  `flip = TRUE` がその項目を反転する。`flip = FALSE` の値も記録し、0.18 低く、反転しない式と一致する）。観測された差: 閉じた式（α、標準化 α、
  項目を除いたときの値、Feldt の上下限、平均、SD、項目–合計・項目–残りの相関、点双列・多分系列・双列相関、
  選択肢の割合・点双列相関・平均得点・群ごとの割合）は $6\times10^{-15}$ 以下、キーによる得点は完全一致、
  ω total は $7\times10^{-8}$ 以下、負荷量は $1.4\times10^{-6}$ 以下（psych の `fa()` が minres の最適化を早く
  止めるため）、lavaan とのポリコリック行列は $2\times10^{-8}$ 以下。反転する項目は psych が反転するものと一致し、反転したときの ω は
  手で逆転採点したデータの ω と一致する。既知の違い（それぞれテストで確かめる）:
  (1) psych の `raw.r` は `rowSums(na.rm = TRUE)` との相関なので、欠測があるときは R で求めた $C$ に基づく
  `colSums(C)/sqrt(diag(C) * sum(C))` と比べ、`raw.r` そのものとは欠測なし・リストワイズのときだけ比べる
  （DESIGN §9）。`r.drop` は psych でも $C$ に基づくので全例で比べる。(2) ltm の素の
  `cronbach.alpha(na.rm = TRUE)` は合計の分散を欠測のない行から、項目の分散をすべての観測された得点から求め、
  どちらの規則でもない。欠測のないデータでだけ比べる（標準化 α は欠測のない行を使い、`"listwise"` と一致する）。
  (3) psych の `biserial()` は 2 段階の双列相関の $\sqrt{(n-1)/n}$ 倍になる。(4) psych の `polyserial()` は欠測の
  ある行も $n$ に数えるので、欠測のないデータで比べる。欠測があるときは 2 段階の係数 $\sigma_j/\sum_k\phi(\tau_{jk})$
  を R で計算し直して比べる。(5) 選択肢の統計量にはインストール済みの R 実装がない（TAM の `tam.ctt3` は未導入）。
  スクリプトが定義どおり素の R で計算し、選択肢の割合は psych の `responseFrequency()` とも一致する。issue に挙げた
  lavaan の 1 因子 CFA は使わなかった（共分散行列への ML は推定量も尺度も違う）。
- **観測得点による DIF（V47、flexpyctt、flexpyirt#102）**: 参照値は difR 6.1.0 と base R によるもので、
  `tests/reference/v47_dif.json` にコミットする。一致の程度: MH の $\chi^2$、$\hat\alpha_{MH}$ と
  Phillips–Holland の分散、一般化 MH の統計量（difGMH と、群 x カテゴリ x 層の表への `mantelhaen.test()`）、Mantel の
  統計量とオッズ比は相対 $10^{-10}$ まで（どれも閉じた式）。純化の経過（`difPur`）、反復回数、収束の判定、最終的な
  検出結果は一致。ロジスティック回帰: `difLogistic()` は既定の `epsilon = 1e-8` で `glm()` を呼ぶので、このデータでは
  係数と統計量が最尤推定値から相対 $2\times10^{-4}$ までずれる。そこでスクリプトは `stats::glm.control` を
  `epsilon = 1e-14` のものに置き換える。すると尤度比統計量、$\Delta R^2$、係数は $10^{-8}$ まで、標準誤差と Wald
  統計量は $10^{-6}$ まで一致する（`glm()` の `vcov()` は 1 つ前の反復の IRLS の重みを使い、逸脱度の基準は
  $\sqrt{\epsilon}$ 程度のステップで止まる）。テストで確認している既知の差: (1) `mantelhaen.test()` は
  $\lvert\sum A-\sum E(A)\rvert<1/2$ のとき連続修正を省く（difR と flexpyctt は省かない。シミュレーションのデータで
  3 項目）。(2) `difMantel.poly()` は出力を丸め（統計量は小数 3 桁、オッズ比は 4 桁）、純化では検出された項目を
  その項目自身のマッチング得点からも外す。そこで Mantel の統計量と純化の経過は、difR のほかの方法と同じ規則で R で
  計算し直し、`difMantel.poly()` は丸めた値での照合にとどめる。(3) `liu_agresti_ccor(se = "liu_agresti")` は
  $T=\sum ad/N-\hat\psi\sum bc/N$ の焦点群の累積度数による微分を $a/N-\hat\psi b/N$ としており（$a/N$ の符号が誤り）、
  $\sum ad/N$ ではなく $\sum bc/N$ で割るので、その `SE_log_Psi` は $SE(\ln\hat\psi)$ でも $SE(\hat\psi)$ でもない
  （$\psi=1.48$、3 層、$N=20000$ を 300 反復したモンテカルロの SD 0.0296 に対して 0.031。`verbal` のある項目で
  Phillips–Holland の 0.36 に対して 0.14）。flexpyctt と R スクリプトの `la_eq3()` は代わりに Liu & Agresti（1996）の
  式 (3) を使う。小さな層が多数ある場合にも妥当な推定量である（DESIGN §8）。R の実装は論文の記法で Python とは
  独立に書いたもので、論文の計算例（表 1、28 施設: $\ln\hat\theta=-1.153$、SE .571）を再現する。Python のテストも
  Mantel の 4.84 を含めて同じ公表値を確認する。推定値を代入するデルタ法（レビュー前の実装。層が大きい確認では
  モンテカルロの 0.0296 に対して 0.0291）はこの例で 0.375 になり、1 層 4 人では約 40% 過小になる。Python の
  モンテカルロのテスト（4 人と 10 人の層が 150 個、4 カテゴリの比例オッズの項目、400 反復）で式 (3) の SE の平均が
  $\ln\hat\psi$ のモンテカルロ SD と 10% 以内で一致すること、別のテストで層が大きい 0 / 1 項目では
  Phillips–Holland の標準誤差と 1% 以内で一致することを確認する。
  (4) `liu_agresti_ccor()` は flexpyctt の $1/\hat\psi$ を返す（difR の向き: 1 より大きいと焦点群に有利）。
- **条件付き測定標準誤差（V58）**: `validation/r/ctt_conditional_sem_reference.R`（csemTools 0.2.1。丸めが比較の
  精度を決めないよう `digits = 12`）が `tests/reference/v58_conditional_sem.json` を書き、
  `tests/test_conditional_sem.py` が比べる。6 つの方法、KR-20、KR-21 は出力の 12 桁まで一致する
  （$5\times10^{-12}$。Mollenkopf は多項式の当てはめなので $10^{-10}$）。既知の違い（それぞれテストで確認する）:
  (1) csemTools は回答者が 1 人の得点を省く。`"anova"` と `"thorndike"` はそこで NaN を返し、`"feldt_qualls"` は
  その回答者自身の推定値を返す（定義どおりの base R の計算と比べる）。(2) csemTools は信頼帯を観測された合計の
  最小・最大で打ち切る。ここでは打ち切らず、テストでは同じように打ち切ってから比べる。
- **標準化法による DIF（V59）**: `validation/r/ctt_dif_standardization_reference.R`（difR 6.1.0）が
  `tests/reference/v59_dif_standardization.json` を書く。STD P-DIF は $10^{-12}$、オッズ比は相対 $10^{-11}$ で
  一致し、検出、純化の経路、反復回数、収束の判定は等しい。`anchor = ` を与えると `difStd()` はアンカー項目を
  NA にするので、テストではそれ以外の項目を `items=` に渡す。
- **SIBTEST（V60）**: `validation/r/ctt_dif_sibtest_reference.R`（mirt 1.49、difR 6.1.0）が
  `tests/reference/v60_dif_sibtest.json` を書く。$\hat\beta$、標準誤差、$\chi^2$、$p$、補正後の $p$ は
  $10^{-10}$ で一致し、純化の経路と検出は等しい。§8 の違い（有効な層の隣の空のセル）は隠さずに扱う: スクリプトが
  項目ごとにそれが起きるかを記録し（`empty_neighbour`。`verbal` では 24 項目中 1 項目、シミュレーションでは
  なし）、一致のテストはその項目を除き、別のテストがその層が除かれて結果が mirt と違うことを確認する。
  シミュレーションのデータには、全問誤答と全問正答の回答者を各群に 2 人ずつ加え、どのマッチング項目でも最小・最大の
  マッチング得点に両群がいるようにする。それでも純化のケースで起きたら、スクリプトは止まる。
- **デルタプロット（V61）**: `validation/r/ctt_dif_delta_plot_reference.R`（deltaPlotR 1.9）が
  `tests/reference/v61_dif_delta_plot.json` を書く。正答率、デルタ、主軸のパラメータ、距離、しきい値は
  $10^{-10}$ で一致し、検出、純化の履歴、収束の判定は等しい（deltaPlotR は最初の当てはめも数えるので、`nrIter` は
  `n_iter` + 1）。
- **標準化平均差（V62）**: 多値の SMD を実装した R パッケージが手元にないので、
  `validation/r/ctt_dif_smd_reference.R` が SMD と標準誤差を定義どおりに層ごとに base R で計算し（純化は difR の
  規則）、`tests/reference/v62_dif_smd.json` を書く。一致は $10^{-11}$。このスクリプトの式に依存しない確認が
  3 つある: `verbal` では SMD が difR の `stdPDIF()` と $10^{-12}$ で一致する。層が 1 つのとき $z^2$ は Mantel の
  統計量（R では $(N-1)r^2$、ここでは `mantel()`）に等しい。DIF のないシミュレーション（300 反復、$N=500$、
  0〜3 点の 6 項目、焦点群の平均 $-0.5$）で、標準誤差の平均が推定値の標準偏差と 10% 以内で一致する。
- **信頼性の下界（V63）**: `validation/r/ctt_reliability_reference.R`（psych 2.6.5）が
  `tests/reference/v63_reliability.json` を書く。一致は $10^{-11}$（実測は $10^{-15}$）。psych の
  `splitHalf(covar = TRUE)` から $\lambda_2$、$\lambda_3$、$\lambda_4$、$\lambda_6$、最小と平均の係数、最大・最小の
  分け方を得る（ペアワイズの共分散でも）。共分散行列での $\lambda_1$ と $\lambda_5$ は定義どおりの base R で、
  さらに 6 つすべてを、flexpyctt に標準化した項目を与えて psych の `guttman()` と比べる。与えた分け方の係数は、
  半分ずつの得点の `cor()` と比べる。無作為に選んだ分け方には R の対応がない（乱数列が違う）ので、全列挙の
  最大・最小の範囲に収まることをテストする。
- **Revelle の β（V64）**: `validation/r/ctt_revelle_beta_reference.R`（blox 0.0.2。専用のライブラリにインストール
  した。GPL なので参照値を得るためだけに使い、ソースは読んでいない）が `tests/reference/v64_revelle_beta.json` を
  書く。*全列挙*: $\beta$ と最悪の分け方は、列挙できる 5 つのデータ、Example 2.6（$\beta=0.6207$、論文の 0.62）、
  設計の 90 行列すべてで blox の全列挙と $10^{-12}$ で一致する（参照値は 15 桁。実測は $10^{-15}$）。テストの中に
  書いた列挙（分け方を 1 つずつ、2〜9 項目）とは $10^{-13}$ で一致する。逆転項目のケースは、逆転しないデータと
  同じ $\beta$ と分け方になる。*HC-SVD の探索*: 6 つのデータ（30 項目を含む）と Example では、flexpyctt と blox が
  同じ分け方と $\beta$ を見つけ（$10^{-12}$）、列挙できるところではそれが厳密な最小である。設計の 90 行列では、
  どちらの探索法もつねに最小に達するわけではなく、2 つは別のアルゴリズムである（§12 の決定 5）。flexpyctt は
  82 個、blox は 75 個で最小に達した。両方が達したのは 73 個、flexpyctt だけが 9 個、blox だけが 2 個（設計 A、
  11 項目、$d=0.5$ と $d=1$）、どちらも達しなかったのが 6 個。flexpyctt が外したとき、その値は $\beta$ より最大 5.6%
  大きい（90 個での比の平均は 1.003。blox は最大 6.6%、平均 1.006）。テストはこれらの個数を固定し、どちらも
  厳密な値を下回らないことを確かめる。確かめていないこと: 24 項目を超えるときの探索法と厳密な最小との一致
  （列挙できない。30 項目のケースは blox の探索法と一致するだけ）、定理 2.2 の条件。
- **信頼性係数の標準誤差（V65）**: `validation/r/ctt_reliability_se_reference.R`（numDeriv 2016.8-1.1、lavaan 0.7.2）が
  `tests/reference/v65_reliability_se.json` を書き出し、`tests/test_reliability_se.py` が比べる。**本来の参照先は
  著者の R 関数である**（Open Science Framework、osf.io/y3bae、ファイル `seFunctions.R`、6707 バイト、OSF での
  最終更新 2026-06-04、取得 2026-12-31、SHA-256
  `3155735a81521464d2287bc53cd0896efec2696b47136216e84e12f8a704043c`）。(0) *著者のコード*: 4 つの係数には
  `seLambda1()`、`seLambda2()`、`seLambda3()`、`seSplithalf()`、項目–残り相関には項目と残りの得点の `seCor()`、
  項目を除いたときの α には残りの項目での `seLambda3()` を使う。4 つのデータのすべての標準誤差が相対 $10^{-11}$ で
  一致する（実測は $8\times10^{-15}$）。とくに `seLambda1()` は最初のデータで 0.0187 を返し、印刷された式 25 の
  8.84 ではない。著者のコードは §12 の決定 6 の微分を計算しているので、印刷されたヤコビ行列は論文の誤植であり、
  別の推定量ではない。OSF のプロジェクトにはライセンスの表示がないので、このファイルはリポジトリに入れない。
  R スクリプトは環境変数 `FLEXPYCTT_VDARK_OSF_DIR` の指すディレクトリから読み、変数がなければこの参照値を
  省き（そのテストはスキップされる）、ファイルの SHA-256 を JSON に書く。プロジェクトのほかのファイル
  （シミュレーションのスクリプトとその補助関数）は実行していない。参照値 (1)〜(3) は著者のコードを使わずに作る。
  (1) *2 段階の手続きをそのまま行う*。一意な回答
  パターンとその度数 $\mathbf n$ を集計し、各係数を関数 $g(\mathbf n)$ として書き（重みつきのモーメント、
  $N=\sum n$、除数 $N-1$）、$\mathbf n$ についての数値微分（Richardson 補外）でヤコビ行列を求め、分散を
  $G(D(\mathbf n)-\mathbf n\mathbf n^\top/N)G^\top$ とする。解析的な微分は使わない。4 つの係数と、すべての項目の
  項目–残り相関・項目を除いたときの α の標準誤差が相対 $10^{-7}$ で一致する（実測は $3\times10^{-9}$ で、数値微分の
  精度）。推定値は $10^{-12}$。(2) *lavaan*: 飽和した共分散モデルで係数を定義パラメータ（`:=`）とし、
  `estimator = "MLM"` を使う。このとき標本共分散の頑健な共分散行列は ADF の行列になり、lavaan が自分のデルタ法を
  適用する。$\lambda_1$、$\lambda_2$、$\alpha$、$\rho_{SB}$ が相対 $10^{-6}$ で一致する（実測は $2\times10^{-7}$ で、
  lavaan の最適化の精度。lavaan の推定値は標本の値と $5\times10^{-8}$ 違う）。$N$ と $N-1$ の違いによる係数はない
  （§12 の決定 7）。MBESS（`ci.reliability(interval.type = "adf")`）はインストールされておらず、使っていない。
  (3) *付録 F*: base R で $d_{ij,n}$ から $\hat V_{\operatorname{vec}(C)}$ を作り、付録 G の重み（§12 の決定 6 の
  とおり直したもの）と式 H16 を使う。相対 $10^{-11}$（実測は $10^{-14}$）。式 G4〜G9 に印刷されたとおりの
  ヤコビ行列による値も保存し、flexpyctt の返す値がそれではないことをテストで確かめる。(4) *テストの中で、R を
  使わずに*: 印刷されたとおりに書いた式 23〜24（$10^{-11}$）と、$g(C)$ の差分で求めた $\Gamma$ による一般の $e_n$
  （$10^{-7}$）。(5) *シミュレーション*（テストの中。1 因子、6 項目、負荷量 0.5〜0.8、$N=500$、600 反復、母集団の
  値は $N=400{,}000$ から）: 標準誤差の平均を推定値の標準偏差で割った比は、4 つの係数について 0 / 1 項目で
  0.981〜0.992、4 カテゴリで 0.968〜0.975（両方の項目ごとの 12 個の係数では 0.961〜1.025）。95% 区間の被覆率は
  93.5〜95.3%（項目ごとでは 93.3〜95.7%）。テストは比が 1 の 10% 以内、被覆率が 92〜98% であることを求める。
  (6) *論文の数値*: 論文には標準誤差の計算例がなく、Table 7 のシミュレーションだけがある（尺度化した偏りは
  $N=100$ で $-4.4$% 〜 $-3.7$%、$N=500$ からは $\pm1.5$% 以内。被覆率は 93.2〜96.2% で、$N=100$ の $\lambda_2$
  だけ 91.5%）。(5) はこれと整合する。論文の Table 2 の度数はデータの 1 つに使っている。確かめていないこと:
  項目が多く回答者が少ないときの挙動、境界の近くでの被覆率（論文は被覆率が
  足りなくなると報告している）。
- **信頼性のベイズ推定（V66）**: `validation/r/ctt_bayesian_reliability_reference.R`（base R、coda 0.19-4.1、
  lavaan 0.7.2、Bayesrel 0.8.0）が `tests/reference/v66_bayesian_reliability.json` を書き出し、`tests/test_bayesian_reliability.py` が
  比べる。**本来の参照先は著者の R パッケージ Bayesrel（`strel()`）で、下の層 (7) がその照合である。** Bayesrel は
  このリポジトリのふだんの R 環境には入っていない。CRAN から、依存パッケージ LaplacesDemon 16.1.8 とともに、
  リポジトリの外の専用ライブラリにインストールした。パッケージがなければ、スクリプトは JSON に Bayesrel の部分を
  書かず、層 (7) のテストはスキップされる。使ったのは公開されている関数とヘルプだけで、ソースは読んでいない。
  モンテカルロの出力は、ほかのプログラムの乱数と桁ごとには
  一致しないので、照合を層に分け、層ごとに許容差を決める。データは、負荷量・分散・平均の異なる 1 因子の正規項目
  6 つ（$N=200$）と、5 カテゴリの項目 5 つ（$N=60$）。それぞれ既定の事前分布と、別の事前分布
  （$\Psi=0.5I+0.1\,\mathbf 1\mathbf 1^\top$、$\nu_0=k+3$、$\boldsymbol\mu_0=\mathbf 1$、$\kappa_0=2$、$R_0=3$、$p_0=6$、
  $\alpha_0=3$、$\beta_0=2$、$h_0=2$）で行う。(1) *厳密に比べられる部分*: $\Psi_n$ と $\nu_n$ を base R と
  （$10^{-10}$。実測 $5\times10^{-13}$）。引いた $\Sigma$ の係数を、その共分散行列を持つように作ったデータでの
  `guttman_lambda()` と（$10^{-10}$）。保存した標本（1,999 個と 37 個、水準 0.5、0.8、0.95）の HPD 区間を
  `coda::HPDinterval()` と、等裾区間を `quantile()` と（$10^{-14}$）。保存した連鎖の分割 $\hat R$ と有効標本サイズを、
  Gelman et al. (2013) の式を R で書いたものと（相対 $10^{-10}$）。別の推定量である `coda::effectiveSize()` とは
  25% 以内。(2) *標本と閉じた形の比較*（テストの中で）: 逆ウィシャート分布の標本 200,000 個の各要素の平均と分散を
  $\Psi/(\nu-k-1)$ と既知の分散と、α の分位点を `scipy.stats.invwishart` と比べる。$\omega$ のサンプラーの各手順は、
  ほかのブロックを固定して（標本 200,000 個）、因子得点、$1/\phi$（ガンマ分布）、$\psi_j^{-1}$（ガンマ分布）、
  $\psi_j$ を条件とした負荷量の平均と分散を比べる（$\lambda_0$ は 0 以外）。すべてモンテカルロ標準誤差の 5 倍以内。
  (3) *R との分布の一致*: $\alpha$、$\lambda_2$、$\lambda_6$ の事後分布の平均、標準偏差、2.5%、25%、50%、75%、97.5%
  分位点を、標本 100,000 個と R の `rWishart()` の標本 400,000 個とで比べる。$\omega$ は、1,200 個の標本の連鎖 64 本
  （有効標本サイズは約 50,000〜60,000）を、式 10〜13 から項目ごとに R で書いたサンプラー（25,000 回の更新の連鎖
  4 本。coda による有効標本サイズは 65,000〜78,000）と比べる。許容差は差の標準誤差の 5 倍で、標準誤差は平均には
  $\mathrm{sd}\sqrt{1/N_1+1/N_2}$、標準偏差にはその $1/\sqrt2$、分位点には正規密度による式を使う。実測の最大は 3.1
  （$\lambda_2$ の 2.5% 分位点。歪んだ事後分布では、正規密度による式は誤差を小さく見積もる）。絶対値では、事後平均は
  $2\times10^{-4}$ 以内で一致する。R のサンプラーは、同じ公表されたアルゴリズムを別に書いたコードである。確かめて
  いるのは実装であり、論文の読み方ではない。(4) *論文の数値*（付録 D に印刷された Cavalini のデータでの Bayesrel の
  出力。8 項目、$N=828$、標本 2,700 個）: そこに印刷された共分散行列から、論文の頻度論の $\alpha=.7783201$ と
  $\lambda_2=.7846576$ が印刷された桁まで再現できる。ここでの事後平均と 95% HPD 区間（標本 20,000 個）と論文の値は、
  $\alpha$ が .7778 [.7552, .7999] と .7774 [.7529, .7985]、$\lambda_2$ が .7846 [.7623, .8057] と
  .7843 [.7611, .8055]、$\omega$ が .7801 [.7568, .8024] と .7803 [.7575, .7998]、$p(\lambda_2>.80)$ が .080 と .075。
  テストの許容差は、平均に 0.001（論文のモンテカルロ標準誤差は 0.0002）、区間の端に 0.004、確率に 0.02。$\omega$ には、
  印刷された共分散行列を持つように作ったデータを使う。サンプラーは中心化したデータに共分散行列を通じてだけ依存する
  ので、これで足りる。*事前の尺度行列*: `covariance_scale=1.0` とすると平均は .7774 と .7842 で、印刷された値との差は
  論文のモンテカルロ標準誤差の 0.2 倍になる。既定値（$10^{-10}I$。印刷された式のとおり）では 1.8 倍である。$N=828$、
  標本 2,700 個では、2 つの読み方を区別できない。層 (7) は $N=30$ で区別でき、Bayesrel と一致するのは既定値のほう
  である。(5) *妥当性の確認*: $N=200$ では、事後平均は標本の $\alpha$、$\lambda_2$、$\lambda_6$ と、
  最尤法で当てはめた 1 因子モデルの $\omega$（`lavaan::cfa()`）から事後標準偏差の 3 分の 1 以内にある。$N=6{,}000$ では
  `coefficient_alpha()` と `guttman_lambda()` から 0.001 以内、`coefficient_omega()` から 0.003 以内（分散 1 の項目）。
  同じシードは同じ標本を与え、α の標本は $\omega$ を求めるかどうかによらない。(6) *被覆率*（1 因子、正規項目 5 つ、
  負荷量 0.5〜0.8、$N=100$、200 回の反復、各 1,000 個の標本）: 95% HPD 区間が母集団の値を含む割合は 94.5%（$\alpha$）、
  94.0%（$\lambda_2$）、94.5%（$\omega$）で、論文の Table 1（93〜95%）と合う。テストは 90〜99% を要求する。隠さずに
  記録しておくこと: 負荷量の事前平均を 0 以外にすると因子の 2 つの符号が同等でなくなり、$\omega$ の事後分布は質量の
  異なる 2 つの峰を持ち、連鎖は初期値に近い峰にとどまる（$\lambda_0=0.5$ のとき、2 つめのデータで連鎖の平均が 0.735 と
  0.742。R でもここでも同じ）。そのため、連鎖全体の比較では $\lambda_0=0$ のままにする。(7) *Bayesrel*（0.8.0。`strel()` を
  `n.iter=34000`、`n.burnin=1000`、`n.chains=3` で実行。ケースごとに標本 99,000 個）: 正規項目 6 つ（$N=200$）、
  5 カテゴリの項目 5 つ（$N=60$）、その最初の 30 行を、両方のプログラムの既定の事前分布で比べる。5 カテゴリの項目は
  別の事前分布（`k0=1`、`df0=8`、`a0=3`、`b0=2`。ここでは `covariance_scale=1.0`、`covariance_df=8`、
  `residual_shape=3`、`residual_rate=2`）でも比べる。比べるのは、$\alpha$ と $\lambda_2$（ここでは標本 100,000 個）、
  $\omega$（1,200 個の標本の連鎖 64 本。有効標本サイズは 49,000〜59,000。Bayesrel の側は coda で 65,000〜77,000）の
  事後分布の平均、標準偏差、2.5%、25%、50%、75%、97.5% 分位点で、許容差は層 (3) と同じく差の標準誤差の 5 倍。実測の
  最大は、$\alpha$ と $\lambda_2$ で 1.95、$\omega$ で 3.25（分位点）。事後平均は $\alpha$ と $\lambda_2$ で
  $3\times10^{-4}$ 以内、$\omega$ で $6\times10^{-4}$ 以内で一致し、$\omega$ の 95% HPD 区間の端は事後標準偏差の
  10 分の 1 以内で一致する。*事前の尺度行列は決着した*: Bayesrel の文書は `k0` を尺度行列の対角に掛ける数とし、
  既定値は $10^{-10}$ である。$N=30$ での Bayesrel の事後平均（$\alpha$ .8004、$\lambda_2$ .8178）は、
  `covariance_scale=1e-10` の値（.8006、.8181）から標準誤差の 0.7 倍と 1.0 倍、`covariance_scale=1.0` の値
  （.7953、.8130）から 20 倍と 21 倍離れている。テストは、前者に 5 倍未満、後者に 15 倍超を要求する。
  *$\lambda_6$ は定義が違う*: Bayesrel の $\lambda_6$ は各標本の相関行列のもので（出力がこの形と一致し、もう一方とは
  一致しないことからわかる）、ここでは `guttman_lambda()` と同じく共分散行列のものである。テストは、同じ標本から
  相関行列の形を計算して比べ（実測の最大は標準誤差の 2.2 倍）、分散のそろっていない正規項目 6 つでは 2 つの形が
  実際に違うこと（ここでは .8186、Bayesrel は .8258）も確かめる。*既定値*: Bayesrel を既定値のまま 1 回実行した結果を
  保存してあり（連鎖 3 本、反復 1,000 回、バーンイン 50、間引きなしで標本 2,850 個。事後平均と 95% HPD 区間。
  $\alpha$、$\lambda_2$、glb、$\omega$）、テストはこれらの事実と、ここでの既定の実行がそれと平均で 0.002、区間の端で
  0.006 以内で一致することを確かめる。Bayesrel が報告する因子の分散は、平均が 0.97〜1.00、標準偏差が
  $\sqrt{2/n}$ に近く、標準化した得点を条件として引いた $\phi$ と合う。確かめていないこと: Bayesrel での 4 つの
  手順の順序（外からは見えない。出力は一致する）。Bayesrel の glb、$\lambda_4$、欠測の扱い（ここでは実装して
  いない）。カテゴリカルなデータ
  （モデルは正規分布）。20 項目ほどを超える場合。標本がごく小さい場合や項目間に相関がない場合の被覆率（論文は
  そこで $\lambda_2$ の被覆率が名目に届かないと報告している）。
- **順序ロジスティック回帰による DIF（V67）**: `validation/r/ctt_dif_ordinal_logistic_reference.R`
  （ordinal 2025.12.29、MASS 7.3.65、VGAM 1.1.14、DescTools、difR 6.1.0）が
  `tests/reference/v67_dif_ordinal_logistic.json` を書き、`tests/test_dif_ordinal_logistic.py` が比べる。これらの
  パッケージは公開関数とヘルプだけを使った。データ: 段階反応の 8 項目のシミュレーション 4 組（上の表）。均一・
  不均一 DIF の項目、大きさの違う群、1、2、4、7 点の組を含む。(1) *モデルの当てはめ*: 合計得点での各項目の
  $M_0$、$M_1$、$M_2$（96 個。アンカーと外部のマッチング変数でさらに 12 個）を `ordinal::clm()`（解析的な
  ヘッセ行列による Newton–Raphson。勾配の許容差を $10^{-10}$ にした）と比べる: しきい値と係数は $10^{-9}$
  （実測 $1.4\times10^{-13}$）、標準誤差と係数の共分散は相対 $10^{-9}$ と $10^{-7}$（標準誤差の実測
  $1.6\times10^{-13}$）、対数尤度は $10^{-8}$（実測 $1.2\times10^{-11}$）。スクリプトは `MASS::polr()`（BFGS と
  数値的なヘッセ行列、`reltol = 1e-14`）と `VGAM::vglm()`（Fisher スコアリング、`epsilon = 1e-10`）が `clm()` と
  合わなければ止まる。実測: polr の係数 $1.1\times10^{-6}$、標準誤差 $1.9\times10^{-5}$、対数尤度
  $4\times10^{-10}$。vglm の係数 $3.1\times10^{-7}$、対数尤度 $2\times10^{-11}$。(2) *統計量*: 3 種類の DIF の
  尤度比統計量と Wald 統計量（`clm()` の係数と共分散から）は相対 $10^{-7}$、p 値とフラグも一致。尤度比統計量、
  p 値、フラグ、純化の経路（`difPur`）、反復回数、収束は `difR::difPolyLogistic()` と相対 $10^{-6}$（実測
  $3.3\times10^{-8}$。difR は `vglm()` の許容差を既定のままにしている）。純化は 1、2、3 ステップの場合、何も
  フラグされない場合、$\alpha=0.05$ の Holm、$\alpha=0.01$ の BH を含み、利用者のアンカーと外部のマッチング変数
  も比べる。したがって difR のマッチングの規則（アンカーに検定する項目を加える）と純化の規則は `_run()` のもの
  である。(3) *効果量*: 各モデルの Nagelkerke の $R^2$ は polr の当てはめに対する
  `DescTools::PseudoR2(which = "Nagelkerke")` と一致し（スクリプトの中で確認、$6\times10^{-13}$）、テストでは
  $\Delta R^2$ を $10^{-10}$ で比べる。McKelvey & Zavoina のものは `VGAM::R2latvar()` と $10^{-6}$（実測
  $5\times10^{-8}$、vglm の収束による。分母を $N-1$ でなく $N$ にすると差は $2\times10^{-4}$ になる）。
  (4) テストの中の*恒等式*: 0 / 1 項目では、3 種類の DIF と 2 つの検定のすべてで表、フラグ、純化の経路が
  `logistic_dif()` と一致する（$10^{-8}$）。群を入れ替えると群と交互作用の係数の符号が変わり、検定は変わらない。
  尤度比統計量は非負で加法的（$M_0\to M_2=M_0\to M_1+M_1\to M_2$、$10^{-9}$）、$\Delta R^2$ も加法的。
  マッチング変数を固定すれば、項目の得点の単調な付け替えや、だれも取らなかった得点があっても結果は変わらない。
  テストの中で書いた対数尤度の数値的な 1 階・2 階微分は、推定値で 0 になり、共分散を再現する。境界の場合:
  定数の項目（NaN と警告）、片方の群にないカテゴリ、完全な分離と共線的な共変量（収束せず
  `ConvergenceWarning`）。**difR と意図して変えた点**: (a) *Wald 統計量*。difR は `vglm()` の共分散、つまり
  期待情報行列の逆行列を使う。flexpyctt は `polr`、`clm` と同じく観測情報行列を使う。これらのデータで統計量は
  1〜4% 違う（0 / 1 項目では一致する）。違いが情報行列だけであることは 2 通りにテストする: difR の統計量は R で
  `vcov(vglm)` から作り直したものに等しく（$10^{-3}$。difR の当てはめは早く止まる）、flexpyctt の推定値で
  テストの中で計算した期待情報行列は後者を $10^{-5}$ で再現する。(b) *効果量*。difR のヘルプは `deltaR2` を
  McKelvey & Zavoina のもの、出力の表示は Nagelkerke のものと呼ぶが、値はどちらでもない（ある当てはめで 0.753。
  `R2latvar()` は 0.419、`PseudoR2()` は 0.423）。記録のために JSON に入れてあるが比べない。ソースは読んで
  いないので、何を計算しているかは分からない。(c) *欠測*: difR は項目ごとに不完全な行を除く。flexpyctt は §8 の
  どの関数とも同じくエラーにする。(d) difR の残り得点によるマッチング（`match = "restscore"`）と連続の群変数は
  入れていない。**検証していないもの**: この関数に参照のない部分はない。difNLR の `difORD()`（依頼で参照に
  挙げられていたもの）と lordif はインストールされておらず、使っていない。隣接カテゴリモデルは実装していない。
- **条件付き測定標準誤差への追加（V68）**: `validation/r/ctt_conditional_sem_extra_reference.R` が
  `tests/reference/v68_conditional_sem_extra.json` を書き、`tests/test_conditional_sem_extra.py` が比べる。
  csemTools 0.2.1（CRAN）はシステムのライブラリにないので、その値を作り直すには私用のライブラリに入れておく
  （`R_LIBS=~/.local/share/flexpyctt/rlib Rscript ...`）。betafunctions 2.0.0（CRAN）も同じ。パッケージがなければ、スクリプトは JSON にあるその値を残し、
  ほかを作り直す。(1) **複合二項: betafunctions と base R。** Lord の $k$ は、KR-20 を与えた
  `betafunctions::Lords.k()` と、合計得点の分散の分母をそろえれば $10^{-12}$ で一致する。`Lords.k()` の分母は
  $N-1$、flexpyctt は $N$（KR-20 の性質が厳密になる。§11）なので、スクリプトは合計得点を平均のほうへ
  $\sqrt{(N-1)/N}$ 倍に縮めて渡す。合計得点そのままでは `Lords.k()` は 1.1021（こちらは 1.1161）で、テストは分母
  $N-1$ の式からこの値も再現する。`dcBinom()` は base R で列挙した 2 項近似の分布と $10^{-14}$ で一致し、符号も
  これで確かめられる。閉じた式とは独立に、スクリプトは Lord の 2 項近似の分布を列挙し、「モデルの平均誤差分散
  = KR-20 の誤差分散」の根（`uniroot`）として $k$ を求め（$E[\zeta(1-\zeta)]$ は列挙によって $E[X(J-X)]$ から
  決める）、列挙した分散から係数を得る。$k$ の閉じた式はどこにも使っていない。$k$ と CSEM は $10^{-11}$ で一致する。
  `csemStrong()` は参照に**しない**: Lord の値に
  $1-J(J-1)\tilde s_p^2/[\bar X(J-\bar X)-\tilde\sigma_X^2-\sum_jp_jq_j]$ を掛けた値を返す（このデータで係数は
  0.782、こちらは 0.814）。テストはこの式で csemTools の値を表示桁（12 桁）まで再現し、こちらと違うことを確かめる。
  betafunctions はオーナーの承認（2026-12-31）を得て入れた。Lord の $k$ と分布はあるが CSEM はないので、最後の
  段階（Lord の不偏推定値の $1-2k/J$ 倍）は base R とだけ比べている。公表された計算例は再構成できなかった。(2) **ブートストラップ。** 20,000 回で、CSEM は base R
  で計算した極限の閉じた式 $\sum_hJ_hs^2_{ph}$ から 2% 以内（モンテカルロ標準誤差の約 4 倍。実際の差は最大 0.5%）。
  層なしでも層ありでも同じ。base R の層別ブートストラップ（4,000 回）とは 5% 以内。`csemBoots()`（20,000 回。係数
  $J/(J-1)$ なし）は補正なしの極限から 2% 以内、flexpyctt の $\sqrt{(J-1)/J}$ 倍から 3% 以内（実際の差は最大
  0.8%）。0 / 1 項目の極限は Lord の値に $10^{-10}$ で一致する。同じシードなら同じ表になる。回答者が 1 人の得点は
  `csemBoots()` では NA なので、極限とだけ比べる。(3) **尺度得点。** 二項法は base R の列挙と $10^{-10}$ で一致する
  （すべての得点での CSEM、`scale_sem`、`scale_reliability`）。線形の変換では Lord の CSEM の 5 倍になる。
  csemTools にこの手続きはない。傾きによる方法は、4 つの変換と 4 通りの $C$（0 / 1 項目、Lord の CSEM）と、順序の
  ある項目（Feldt–Qualls の CSEM）で、base R と `scaleCSEM(method = "approx")` に $10^{-10}$ で一致する。
  `scaleCSEM()` は表の両端を変換の両端とみなすので、順序のある項目では観測範囲の変換を与えて比べる。
  `scaleCSEM(method = "polym")` はパッケージ scam が要るので比べていない（多項式版は実装していない）。
  67 件のテストは約 1 秒。
- **ten Berge の μ、λ5′、最大下界（V69）**: `validation/r/ctt_reliability_glb_reference.R`（psych 2.6.5。約 4 秒）が
  `tests/reference/v69_reliability_glb.json` を書き、`tests/test_reliability_glb.py` が比べる。
  (1) **$\mu_r$**: `tenberge()` には共分散行列を渡す（`guttman()` は相関行列に直すが、これは行列をそのまま使う）。
  対ごとの共分散行列も渡す。$\mu_0$〜$\mu_3$ は 7 つのデータで $10^{-12}$ で一致する（実測: $10^{-15}$）。標準化
  した項目では `guttman()` の `tenberge` 要素と一致する。`mu0` と `mu1` は `coefficient_alpha()` と
  `guttman_lambda().lambda2` に等しい。$\mu_3$ のいちばん内側のべき乗が $c^8$ であることもテストする。$c^6$ だと
  psych の値と $10^{-4}$ より大きく違う。
  (2) **$\lambda_5'$**: 標準化した項目での `guttman()$lambda.5p` と、共分散行列での base R の式に、$10^{-12}$ で
  一致する（実測: $10^{-15}$）。式は psych の出力から確かめた。ヘルプ（式が崩れている）やソース（読んでいない）
  からではない。下界でないことをテストに残してある。同じ項目を 2、3、4 個並べると 1.5、1.138、1.039 になり、
  連続の 4 項目では glb の 0.637 に対して 0.687 になる。**オーナーの決定**（2026-12-31）: 下界でないことを明記したうえで
  `GuttmanResult` に残す。
  (3) **glb: `psych::glb.algebraic()`。** 同じ計画を Rcsdp（ソルバー CSDP）で解く。Rcsdp 0.1.57.6（CRAN の
  バイナリ。base R 以外に依存しない）はシステムのライブラリにない。オーナーの承認（2026-12-31）を得て、私用の
  ライブラリ `~/.local/share/flexpyctt/rlib` に入れた。参照値を作り直すには
  `R_LIBS=~/.local/share/flexpyctt/rlib Rscript ...` とする。Rcsdp がなければスクリプトは `rcsdp: null` を書き、
  ほかの値はすべて残し、比較 13 件はスキップされる（その JSON はコミットしない）。7 つのデータ、対ごとの共分散
  行列、5 つの行列（どれも status 0）で、glb は $10^{-7}$ で一致し（実測: $6\times10^{-11}$〜
  $2.8\times10^{-9}$）、独自分散は項目の分散の平均の $2\times10^{-5}$ 倍で一致する（実測: $2\times10^{-10}$〜
  $4.4\times10^{-6}$ 倍）。差は CSDP の側にある。flexpyctt の値がいつも大きく、しかも厳密な glb から自分の gap
  （$10^{-10}$）以内で上にあるので、Rcsdp の glb は厳密な値を最大 $3\times10^{-9}$ 下回っている（独自分散の和が
  実行可能な最大値をわずかに超えている）。この種のソルバーが止まる精度である。(a) *base R で別のアルゴリズムに
  より解いた双対問題。* 行の長さが $\sqrt{1+s_j^2}$ の $Z=YY^\top$ について $\min\langle C,Z\rangle$ を BFGS
  （`optim`、解析的な勾配、初期値 6 通り）で求め、独自分散は相補性条件 $u_j=(CZ)_{jj}/z_{jj}$ から求める。双対の値は
  最大値より上にしかならず、flexpyctt の主問題の値は下にしかならないので、2 つで最大値をはさむ。glb は
  $10^{-9}$ で一致し（実測: 最大 $1.3\times10^{-11}$。gap が許すとおり flexpyctt のほうが R より上）、独自分散は
  $10^{-6}$ で一致する（実測: $10^{-10}$〜$3\times10^{-7}$）。この参照値のほうが Rcsdp より精度が高い。
  (b) *閉じた式。* psych の 4 つの下位テストの例は整数解 $\mathbf u=(162,1,43,44)$、glb $=716/966$ をもつ。1 因子
  では、どの負荷量もほかの和を超えなければ独自分散と $\omega$ になり、超えるものがあれば
  $\mathbf e=(1,-1,\dots,-1)$ として $u_j=c_{jj}+\sum_{i\ne j}e_ie_jc_{ij}$ になる。複合対称では α になる。2 項目の
  4 つの場合（負の共分散で glb が 0 になる場合と Heywood ケースを含む）。ほかと無相関の項目。同じ項目の重複を、
  別に解いたシューア補行列の問題と比べる。(c) *証明書と不等式。* すべてのデータと 40 個の乱数の行列で、gap は
  $10^{-10}$ 以下、解は実行可能で、glb は $\lambda_1$〜$\lambda_6$ と $\mu_0$〜$\mu_6$ を下回らず、1 を超えない。
  (d) `glb.fa()` は、8 項目以上のデータでは 0.04 以内にある。4 項目では 0.637 に対して 0.758 を返す（下界そのものを
  超える ultra-Heywood の解）ので、参照値にはならない。公刊された計算例は使っていない。Bentler & Woodward
  (1980) と ten Berge & Sočan (2004) の行列は調べていない。4 つの下位テストは psych のヘルプの例で、ヘルプに
  結果は載っていない。89 件のテストは約 3 秒。
- **回転（V70）**: `validation/r/ctt_efa_rotation_reference.R`（GPArotation 2025.3.1、psych 2.6.5。約 95 秒）が
  `tests/reference/v70_efa_rotation.json` を書き、`tests/test_efa_rotation.py` が因子をそろえて（並べ替えと符号）
  から比べる。
  (1) **GPArotation**（参照値 84 個: 7 つの行列、6 つの基準、正規化なしとあり）。GPArotation は、ほとんどの問題で
  小さい `eps` に届かない（§5）。そこで、`eps` = 1e-9、1e-8、1e-7、1e-6 のうち 3,000 反復で収束するいちばん小さい
  ものを参照値にする（84 個のうち 2、34、47、1 個）。許容差もそれに合わせ、負荷、$\Phi$、回転行列について
  $10^{-6}$、$10^{-6}$、$10^{-5}$、$10^{-4}$ とする（実測: $6\times10^{-9}$、$3\times10^{-7}$、
  $4\times10^{-6}$、$10^{-7}$。基準ごとでは varimax $8\times10^{-8}$、quartimax $6\times10^{-7}$、oblimin
  $4\times10^{-6}$、geomin $2\times10^{-6}$）。基準の値は $10^{-10}$ で一致する（実測: $2\times10^{-13}$）。
  flexpyctt の値が丸め誤差を超えて GPArotation の値を上回ることはない。残る差は、GPArotation が早く止まること
  による。
  (2) **`stats::varimax(eps = 1e-15)`**（別のアルゴリズム。2 因子ずつの平面回転）: 正規化なしでもありでも
  $10^{-7}$ で一致する（実測: $5\times10^{-8}$）。
  (3) **Promax**: 同じ varimax の解から §5 の式を base R で書いたものに、$10^{-7}$ で一致する（実測:
  $4\times10^{-8}$。べき 4 と 3、正規化なしとあり）。`psych::Promax()`（`normalize=False`）と
  `psych::kaiser(rotate = "Promax")`（`normalize=True`）には $10^{-4}$ で一致する（実測: $3\times10^{-5}$。
  これらの varimax の段階は、既定の `eps = 1e-5` の `stats::varimax()`）。`stats::promax()` は varimax の段階で
  だけ正規化する。どちらの設定でも再現しないことをテストに残してある（7 つの行列で負荷が 0.012〜0.62 違う）。
  (4) **局所解**: geomin の極小が 2 つある行列では、単位行列から出発すると両方のプログラムで 0.4332 になり、
  20 個の乱数の出発点の最良解は両方で 0.4228 になる（`n_starts=20`）。
  (5) **`psych::fa()` を最初から最後まで**（`n.rotations = 1`、回転に `eps = 1e-8`）: quartimax、oblimin、
  geominQ、promax、Promax の回転後の負荷と $\Phi$ が $5\times10^{-5}$ で一致する（実測: $1.1\times10^{-5}$）。
  限界は回転ではなく psych の minres の最適化にある。回転前の $\Lambda\Lambda^\top$ がすでに
  $1.4\times10^{-5}$ 違い、psych の回転前の負荷から出発すれば、回転は $10^{-7}$（varimax）と $10^{-6}$（oblimin）で
  一致する（実測: $5\times10^{-8}$ と $10^{-8}$）。psych の `rotate = "varimax"` は `eps = 1e-5` の
  `stats::varimax()` で、最大 $3.8\times10^{-3}$ ずれる。これは $10^{-2}$ で比べ、psych の負荷の上で flexpyctt の
  基準の値のほうがよいことをテストする。psych の既定との違い: `fa()` は `n.rotations = 20` 個の乱数の出発点の
  最良解をとるが、flexpyctt は `n_starts` を与えなければ単位行列から出発する。`fa()` は varimax と promax で
  正規化するが、flexpyctt の `normalize` はどの方法でも `False` である。
  (6) **R なし**: 恒等式 $L=AM$、$\Phi=(M^\top M)^{-1}$、$LΦL^\top=AA^\top$。解析的な勾配と差分の比較。完全な
  単純構造の正確な復元。因子の順序と符号（§5）。1 因子。同じ `rng` なら同じ結果。
  `rotation` を与えない `efa()` はこれまでとまったく同じものを返す。150 件のテストは 1 プロセスで約 7 秒。
- **Schmid–Leiman 変換と階層的オメガ（V71）**: `validation/r/ctt_hierarchical_omega_reference.R`（psych 2.6.5、
  GPArotation 2025.3.1、lavaan 0.7.2。約 14 秒）が `tests/reference/v71_hierarchical_omega.json` を書き、
  `tests/test_hierarchical_omega.py` が比べる。一般因子は符号を除いて比べ（psych は、すべての項目を反転した逆の
  符号を返すことがある）、群因子はそろえてから比べる。
  (1) **`psych::omega()` を最初から最後まで**（11 ケース。`n.rotations = 1`）: $\omega_h$ は $2\times10^{-5}$
  （実測: $8\times10^{-6}$）、$\omega_t$ は $10^{-6}$（$2\times10^{-7}$）、説明された共通分散は $10^{-5}$
  （$5\times10^{-6}$）、一般因子と群因子への負荷、独自性、群因子ごとの表は $5\times10^{-5}$
  （$3\times10^{-5}$）で一致する。限界は psych の側にある。`omega()` は回転に許容差を渡さず（GPArotation の既定の
  `eps = 1e-5`）、minres の最適化にも限界がある。
  (2) **同じ手順を base R で書き、収束するまで回したもの**（回転は収束するいちばん小さい `eps`、2 次は `fa()`）:
  $\omega_h$ は $5\times10^{-6}$（実測: $2\times10^{-6}$）、$\omega_t$ は $10^{-6}$、負荷は $5\times10^{-5}$ で
  一致する。
  (3) **与えられた解から**（`schmid_leiman()` と `omega(m = パターン, Phi = ...)`。変換だけを比べるため）: 一般因子
  への負荷、$\gamma$、表は $10^{-5}$ で一致する（実測: $5\times10^{-6}$。限界は psych が $\Phi$ に当てはめる 1 因子の
  `fa()`）。$\omega_h$ は $7\times10^{-7}$。最適化のない 2 因子では $10^{-12}$ で一致する。このとき psych は
  $V_X$ をモデルが再現する行列からとるので、テストでもその行列で係数を計算する。
  (4) **変種**: geomin、promax（psych の 2 つとも）、ML による抽出: $\omega_h$ は $2\times10^{-5}$ で一致する
  （実測: $5\times10^{-6}$）。
  (5) **2 次の Heywood ケース**: psych との一致は $2\times10^{-3}$ にとどまる（実測: $6\times10^{-4}$）。理由は
  §12 (5) に書いた。
  (6) **1 因子**: $\omega_t$ は `coefficient_omega()` に $10^{-12}$、psych に $10^{-6}$ で一致する。$\omega_h$ は
  psych と同じく $(\sum_j|\lambda_j|)^2/V_X$ になる。
  (7) **R なし**: 正確な階層構造をもつ母集団を復元する（$\omega_h$、$\omega_t$、負荷が $10^{-7}$）。2 因子以上の
  どのデータでも $0\le\omega_h\le\omega_t\le1$。1 次因子を反転しても、一般因子への負荷もその符号も変わらない。2 因子のときの警告。引数のエラー。psych と意図して
  変えた点: 負荷は採点されたままの項目について示す（和の中で反転した項目は `reversed_items` に並ぶ）。2 因子では
  負荷を等しくおく解だけを用意する（psych の `option = "equal"`。psych の既定）。`n_starts` を与えなければ出発点は
  1 つ。65 件のテストは約 3 秒。

## 11. 条件付き測定標準誤差（`conditional_sem()`、`CSEMResult`。V58、V68）

`measurement_error.py` にある。オーナーの依頼（2026-12-30）で追加した。`conditional_sem()` は $J$ 項目の合計得点
$x$ ごとの測定の標準誤差 $\mathrm{CSEM}(x)=\sqrt{\hat\sigma^2_{E\mid x}}$ を、6 つの古典的な方法のどれかで推定する。

| `method` | $\hat\sigma^2_{E\mid x}$ |
|---|---|
| `"lord"` | $x(J-x)/(J-1)$（Lord, 1955。0 / 1 項目） |
| `"keats"` | Lord の値に $(1-\rho_{XX'})/(1-\mathrm{KR21})$ を掛ける（Keats, 1957。0 / 1 項目） |
| `"anova"` | $\frac{J}{J-1}\sum_js^2_{j\mid x}$（Feldt, Steffen & Gupta, 1985） |
| `"feldt_qualls"` | $k$ 個の部分による $\hat\sigma^2_{E\mid p}=\frac{k}{k-1}\sum_i[(X_{pi}-\bar X_{\cdot i})-(\bar X_{p\cdot}-\bar X_{\cdot\cdot})]^2$ の、得点 $x$ の回答者での平均（Feldt & Qualls, 1996） |
| `"mollenkopf"` | $\hat\sigma^2_{E\mid p}$ を $X_p$ の多項式に回帰した当てはめ値（Mollenkopf, 1949） |
| `"thorndike"` | 得点 $x$ での折半テストの差の分散（分母 $n_x-1$。Thorndike, 1951） |

**決定。** (1) **Keats**: KR-21 には分母 $N$ の合計得点の分散を使う。このとき
$\sum_xn_x\hat\sigma^2_{E\mid x}/N=\sigma_X^2(1-\rho_{XX'})$ が厳密に成り立つ。$\rho_{XX'}$ は `reliability` を
与えなければ KR-20 で、KR-20 が負ならエラーにする。(2) **ANOVA**: 合計が同じ回答者の中では、回答者 x 項目の表に
回答者間の平方和がないので、残差平均平方の $J$ 倍がこの式になる。回答者が 1 人の得点は NaN。(3) **部分**:
`parts` は項目を等しい長さの部分に分けなければならない（推定量の前提。csemTools は警告だけ）。既定は 1 項目が
1 つの部分。2 分割のとき $\hat\sigma^2_{E\mid p}$ は全体の平均で中心化した折半差の二乗で、`"thorndike"` は得点群
ごとの平均で中心化する。`"thorndike"` には `parts` が要る（どの分け方も既定にする理由がない）。(4) **Mollenkopf**:
得点群の平均ではなく全回答者に対する最小二乗。既定は 2 次。負の当てはめ値は 0 にする。当てはめの中では合計得点を
中心化・尺度化し、`coefficients` は元の合計得点に対する係数。(5) **表に載せる得点**: `"lord"` と `"keats"` は
0 から $J$ まで、ほかは観測された合計（順序のある項目の取りうる範囲はデータから分からない）。(6) **欠測**: 合計
得点には全項目が要るので、不完全な行は除く。`missing` 引数はない。(7) **`sem`** は $\hat\sigma^2_{E\mid x}$ の
回答者数による加重平均の平方根。(8) **信頼帯**: `confidence_level` で $x\pm z\,\mathrm{CSEM}(x)$ を加える。
尺度の端では打ち切らない（順序のある項目では端が分からず、打ち切ると幅が見えなくなる）。**照合（V58）**: §10 を参照。

**追加（V68）。** オーナーの依頼（2026-12-31）で、`method` の値を 2 つと、尺度得点の CSEM を加えた。すべて追加
（`method` の新しい値、既定値のある新しい引数、既定値 `None` の `CSEMResult` の新しいフィールド、`scale` を与えた
ときだけ増える表の列）なので、上の 6 つの方法の結果は変わらない。

| `method` | $\hat\sigma^2_{E\mid x}$ |
|---|---|
| `"compound_binomial"` | Lord の値に $1-2k/J$ を掛ける。$k$ は Lord の $k$（Lord, 1965。Feldt, Steffen & Gupta, 1985。0 / 1 項目） |
| `"bootstrap"` | 項目を再抽出したときの合計得点の分散に $J/(J-1)$ を掛けたものの、得点 $x$ の回答者での平均（Colton, Gao & Kolen, 1997。Brennan, 1998） |

**複合二項（強真の得点）モデル。** Lord (1965) は項目の困難度が違うことを許す。真の正答率 $\zeta$ を与えたときの
正答数得点は、複合二項分布の 2 項近似

$$
h(x\mid\zeta)=b(x;J,\zeta)-k\,\zeta(1-\zeta)\,\bigl[b(x;J-2,\zeta)-2\,b(x-1;J-2,\zeta)+b(x-2;J-2,\zeta)\bigr]
$$

に従う。$b(x;n,\zeta)$ は二項確率（$0\le x\le n$ の外では 0）。平均は $J\zeta$、分散は $(J-2k)\,\zeta(1-\zeta)$ で、
二項誤差分散の $1-2k/J$ 倍になる。Lord の $k$ は、モデルの平均誤差分散が KR-20 の誤差分散
$\sigma_X^2(1-\mathrm{KR20})$ になる値である。

$$
k=\frac{J^2(J-1)\,s_p^2}{2\,\bigl[\bar X(J-\bar X)-\sigma_X^2-J\,s_p^2\bigr]}
$$

$s_p^2$ は項目の正答率の分散（分母 $J$）、$\sigma_X^2$ は合計得点の分散（分母 $N$）。この分母のとき
$\sum_jp_j(1-p_j)=\bar X(J-\bar X)/J-J\,s_p^2$ が成り立ち、上の性質は厳密になる。得点 $x$ での推定値は、二項誤差分散を
Lord (1955) の不偏推定値に置き換えたもの（Feldt, Steffen & Gupta, 1985）。

$$
\hat\sigma^2_{E\mid x}=\frac{x(J-x)}{J-1}\Bigl(1-\frac{2k}{J}\Bigr)
=\frac{x(J-x)}{J-1}\Bigl[1-\frac{J(J-1)\,s_p^2}{\bar X(J-\bar X)-\sigma_X^2-J\,s_p^2}\Bigr]
$$

決定: (a) 推定量はこれであり、真の得点の分布の当てはめを必要とする推定値ではない。csemTools の `csemStrong()` が
文書にしているもの（「Tong と Kolen (2018) がまとめた Lord (1965)」）で、Feldt, Steffen & Gupta (1985) が比べている
ものである。4 パラメータベータの真の得点分布（Lord, 1965。Hanson, 1991）はこれには要らないので実装しない。
(b) 項目の困難度が等しければ $k=0$ で、`"lord"` と同じになる。係数は $D=\bar X(J-\bar X)-\sigma_X^2$ として
$(D-J^2s_p^2)/(D-Js_p^2)$ で、KR-20 が 1 未満なら $(0,1]$ に入る。$D-Js_p^2\le0$ はエラーにする。(c) 表に載せる
得点は `"lord"` と同じく 0 から $J$。(d) 新しいフィールド `lord_k`。(e) この推定値の平均は
$\sigma_X^2(1-\mathrm{KR20})$ に近いが等しくはない（等しいのはモデル自身の平均誤差分散
$(J-2k)\,D/[J(J-1)+2k]$）。平均が厳密に一致する方法は `"keats"`。(f) **csemTools 0.2.1 は別の係数を計算する**:
`csemStrong()` は Lord の値に
$1-J(J-1)\tilde s_p^2/[\bar X(J-\bar X)-\tilde\sigma_X^2-\sum_jp_j(1-p_j)]$ を掛けた値を返す。$\tilde s_p^2$ と
$\tilde\sigma_X^2$ の分母は $J-1$ と $N-1$ で、Lord の $k$ の $J\,s_p^2$ のところが $\sum_jp_jq_j$ になっている
（出力と `summary` から確かめた。ソースは読んでいない）。この値ではモデルが KR-20 を再現しないので flexpyctt は
従わず、`csemStrong()` はこの方法の参照にしない（§10）。(g) **$\sigma_X^2$ の分母**: betafunctions の
`Lords.k()` は、合計得点の分散の分母を $N-1$ にして同じ $k$ を計算する。flexpyctt は `"keats"` と同じく $N$ の
ままにし、KR-20 の性質を厳密にする。両者の違いは $1/N$ 程度。順序のある項目を二項相当の得点に直す機能
（`score.type = "poly"`）も実装しない。このモデルは 0 / 1 項目のためのものである。

**ブートストラップ。** 0 / 1 項目にも順序のある項目にも使える。`n_replications` 回の反復のそれぞれで、$J$ 項目を復元抽出
する。抽出は全回答者に共通（Colton, Gao & Kolen, 1997 は反復ごとに 1 組の課題を引く）。抽出した項目での合計
$X^*_{pb}$ を計算する。`strata`（項目の集合。内容領域や項目形式など。どの項目もちょうど 1 つの層に属し、各層は
2 項目以上、長さは違ってよい）を与えると、層 $h$ ごとに独立に $J_h$ 項目を引く。回答者 $p$ の推定値は

$$
\hat\sigma^2_{E\mid p}=\sum_h\frac{J_h}{J_h-1}\cdot\frac{1}{B-1}\sum_{b=1}^{B}\bigl(X^*_{phb}-\bar X^*_{ph\cdot}\bigr)^2
$$

で、層の小計の反復にわたる分散を層について足したもの（`strata` がなければ全項目が 1 つの層）。
$\hat\sigma^2_{E\mid x}$ は合計が $x$ の回答者での平均。決定: (a) **係数 $J_h/(J_h-1)$**。ブートストラップの小計の
分散の期待値は $\sum_{j\in h}(x_{pj}-\bar x_{ph})^2$ で、$J_h$ 項目を抽出したときの合計の誤差分散の不偏推定値
$J_h\,s^2_{ph}$（Brennan, 1998。一般化可能性理論の条件付き絶対誤差分散）の $(J_h-1)/J_h$ 倍である。この係数を
掛けると、$B\to\infty$ でブートストラップは $\sum_hJ_hs^2_{ph}$ に収束する。0 / 1 項目で層がなければ Lord の
$x(J-x)/(J-1)$、層があれば層別の二項誤差分散 $\sum_hx_h(J_h-x_h)/(J_h-1)$（Feldt, 1984）になる。csemTools の
`csemBoots()` と Colton らはこの係数を掛けない。層がなければ、それらの CSEM はここでの値の $\sqrt{(J-1)/J}$ 倍。
(b) 抽出は全回答者に共通: 各回答者の分散の期待値は独立に引く場合と同じで、計算は行列の積 1 回で済む。(c) 引数は
`n_replications`（既定 1000、2 以上）、`rng`（`numpy.random.Generator` か整数のシード。同じシードなら同じ結果）、
`strata`。新しいフィールド `n_replications`。(d) 表に載せる得点は観測された合計。回答者が 1 人の得点にも推定値がある
（`"feldt_qualls"` と同じ）。`csemBoots()` はそこを NA にする。(e) 極限が閉じた式なので、ブートストラップが役に
立つのは主に層があるときと確認用である。$\hat\sigma^2_{E\mid p}$ のモンテカルロ誤差は相対で $\sqrt{2/B}$ 程度。
(f) `csemBoots()` の分位群、多項式による平滑化、前の値での穴埋めは実装しない（平滑化は `"mollenkopf"`）。

**尺度得点。** `scale`（素点から尺度得点への変換 $s(x)$）を与えると、表に `scale`（$s(x)$）と `scale_csem` の列が、
結果に `scale_method`、`scale_sem`、`scale_reliability` のフィールドが加わる。`scale` は素点から尺度得点への
マッピングか `pandas.Series`、または素点 $0,1,\dots$ の尺度得点として読む列。素点は連続した整数で、表のすべての
得点を含まなければならない（したがって合計得点は整数でなければならない）。変換は非線形でも、丸めてあっても、
単調でなくてもよい。新しい関数ではなく `conditional_sem()` の引数にしたのは、尺度得点の CSEM が選んだ `method` の
素点での推定値から導かれ、同じ表に並ぶものだからである。`scale_method` の値は 2 つ。

- `"binomial"`（Brennan & Lee, 1999。Lee, Brennan & Kolen, 2000。`method="lord"` のときだけ使え、そのときの既定）。
  Lord の推定値の尺度得点版。素点の条件付き分布を、回答者の観測正答率での二項分布とし、変換で写して、分散に
  Lord と同じ係数 $J/(J-1)$ を掛ける。

  $$
  \hat\sigma^2_{E(S)\mid x}=\frac{J}{J-1}\Bigl[\sum_{i=0}^{J}s(i)^2\,b(i;J,x/J)-\Bigl(\sum_{i=0}^{J}s(i)\,b(i;J,x/J)\Bigr)^2\Bigr]
  $$

  $s(x)=a+bx$ なら Lord の値の $b^2$ 倍になる。
- `"slope"`（Feldt & Qualls, 1998 の近似法。どの `method` でも使え、ほかの方法での既定）。素点の CSEM に、
  $x\pm C$ にわたる変換の傾きを掛ける。区間は変換の両端 $[x_{\min},x_{\max}]$ で切る。

  $$
  \mathrm{CSEM}_S(x)=\Bigl|\frac{s(u)-s(l)}{u-l}\Bigr|\,\mathrm{CSEM}(x),\qquad u=\min(x+C,x_{\max}),\quad l=\max(x-C,x_{\min})
  $$

  $C$ は `half_width`（正の整数）。既定は csemTools の規則で、表の CSEM の平均（NaN を除く）の 1.5 倍を丸めた値
  （偶数への丸め）、ただし 1 以上。区間が広いほど、丸めた変換をより平滑にする。

決定: (a) **条件付け**は、表のほかの部分と同じく観測得点による。二項法は各回答者の真の正答率を $x/J$ として分布を
評価する（Brennan & Lee, 1999）。4 パラメータベータの真の得点分布を当てはめて真の得点の関数として CSEM を求める
方法（Kolen, Hanson & Brennan, 1992）は実装しない。(b) **`scale_sem`** は条件付きの尺度得点誤差分散の、回答者数に
よる加重平均（推定値のある得点について）の平方根。**`scale_reliability`** は
$1-\mathrm{scale\_sem}^2/\sigma^2_S$ で、$\sigma^2_S$ は回答者の尺度得点の分散（分母 $N$）（Brennan & Lee, 1999。
Lee, Brennan & Kolen, 2000）。尺度得点がばらつかなければ NaN。(c) `"binomial"` は `"keats"` と
`"compound_binomial"` には用意しない（その尺度得点版には、推定した真の得点での 2 項近似の分布が要るが、参照が
見つからなかった）。Brennan & Lee (1999) の層別（複合二項）の手続きも用意しない。(d) `confidence_level` の信頼帯は
素点のまま。(e) 欠測: これまでと同じく、不完全な行は除く。

**出典。** Lord の $k$ と複合二項の推定値の式は、ここでモデルから導いた（KR-20 の条件から $k$ を求める導出は、
参照値のスクリプトの中で数値的に再現している）。ふつう引用される形と一致する。Lord (1965)、Feldt, Steffen &
Gupta (1985)、Feldt & Qualls (1998)、Brennan & Lee (1999) の論文そのものは、これを書いた時点で手に入らなかった。
二項の尺度得点の手続きは Lee, Brennan & Kolen (2002, ACT Research Report 2002-5, 式 19。「Lord の SEM の尺度得点版」)
の記述に、ブートストラップは Colton, Gao & Kolen (1997, ACT Research Report 97-3) の手続きに従う。

**含めないもの**: 4 パラメータベータの真の得点分布と、それを必要とするもの（真の得点の関数としての CSEM。
Kolen, Hanson & Brennan, 1992。分類の一貫性）、Brennan & Lee (1999) の層別の尺度得点の手続き、Feldt–Qualls 法の
多項式（微分）版、尺度得点のブートストラップ CSEM、得点をまとめた表、図。**照合（V68）**: §10 を参照。

## 12. 信頼性の下界（`split_half()`、`guttman_lambda()`、`revelle_beta()`、`reliability_standard_errors()`、`bayesian_reliability()`、`ten_berge_mu()`、`greatest_lower_bound()`、`hierarchical_omega()`。V63、V64、V65、V66、V69、V71）

`reliability.py` にある。§9 では当時の issue に合わせて折半法と Guttman の $\lambda$ を範囲外にしていたが、オーナーの
依頼（2026-12-31）で追加した。どちらも項目の共分散行列 $C$ から計算し、欠測の扱いは `coefficient_alpha()`（§9）と
同じ（その補助関数を使う）。したがって $\lambda_3$ は `coefficient_alpha().alpha` に厳密に等しい。

**`split_half()`**（`SplitHalfResult`）: $A$ と $B$ への 1 つの分け方について、
$r_{AB}=\sigma_{AB}/(\sigma_A\sigma_B)$、$\rho_{SB}=2r_{AB}/(1+r_{AB})$、$\lambda_4=4\sigma_{AB}/\sigma_X^2$。既定の
分け方は奇数番目と偶数番目。2 つの半分の項目数は等しくなくてよい。

**`guttman_lambda()`**（`GuttmanResult`）: $\sigma_X^2=\mathbf 1^\top C\mathbf 1$ として、

$$\lambda_1=1-\frac{\operatorname{tr}C}{\sigma_X^2},\quad
\lambda_2=\lambda_1+\frac{\sqrt{\frac{k}{k-1}\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},\quad
\lambda_3=\frac{k}{k-1}\lambda_1,\quad
\lambda_5=\lambda_1+\frac{2\sqrt{\max_j\sum_{i\ne j}c_{ij}^2}}{\sigma_X^2},\quad
\lambda_6=1-\frac{\sum_j1/(C^{-1})_{jj}}{\sigma_X^2},$$

$\lambda_4$ は $\lfloor k/2\rfloor$ 項目と $\lceil k/2\rceil$ 項目への分け方にわたる $4\sigma_{AB}/\sigma_X^2$ の最大。
**決定**: (1) 相関行列（psych の既定 `covar = FALSE`）ではなく共分散行列を使う。下界は採点されたままの項目の合計に
ついてのものにする。項目を先に標準化すれば psych の既定と同じになる。(2) $\lambda_4$ は異なる分け方をすべて列挙して
求める（$k$ が偶数のとき、ある分け方とその鏡像は同じなので、最初の項目を前半に固定する）。psych と同じく、項目数の
等しくない分け方は探さない。`max_splits`（既定 100,000。20 項目を超えると達する）より多いときは、`rng` で
`max_splits` 個の分け方を無作為に選んで調べ、`exhaustive=False` を返す。このとき `lambda4` は見つかった最大の係数で
しかない。psych は順序つきの分け方が 15,000 を超えると標本抽出に切り替える。(3) 最小と平均の係数、および最大・最小を
与える分け方も返す。この最小の係数は psych の `splitHalf()$minrb` にあたる。Revelle の $\beta$ ではない（$\beta$ は
相関行列の上で、項目数を問わない分け方を探す。下の `revelle_beta()`）。(4) 絶対値をとらず、項目を自動で逆転しない。psych はすべての
折半係数の絶対値をとり、既定で負に負荷する項目を逆転する（`check.keys`）。ここでは `coefficient_alpha()` と同じく、
逆転項目は利用者が採点し直す。(5) $\lambda_6$ には $C^{-1}$ が要る。$C$ の最小固有値が最大固有値の $10^{-10}$ 倍
以下のときは NaN にして `NotPositiveDefiniteWarning` を出す（psych は一般化逆行列を使う）。(6) 最大化した
$\lambda_4$ が標本では上に偏ること（ten Berge & Sočan, 2004）を docstring に書く。**含めないもの**: 階層 $\omega$
（あとで追加した。この節の最後、V71）、$\lambda_4$〜$\lambda_6$ の標準誤差
（$\lambda_1$〜$\lambda_3$ の標準誤差は下の `reliability_standard_errors()` にある）。はじめは含めなかった
最大下界（glb）、ten Berge の $\mu$、$\lambda_5'$ は、この節の最後にある（V69）。
**照合（V63）**: §10 を参照。

**`revelle_beta()`**（`RevelleBetaResult`。オーナーの依頼で追加、2026-12-31）: Revelle (1979) の $\beta$、すなわち
最悪の折半係数。定義と計算は Bauer (2026) による。項目数 $p$、相関行列 $R$、項目の集合 $j$ と $j'$（$p_j+p_{j'}=p$）
への分け方、$\lVert A\rVert_{1,1}=\sum_k\sum_l\lvert a_{kl}\rvert$ として、

$$\beta=\min_{(j,j')}\frac{\lVert R_{jj'}\rVert_{1,1}/(p_jp_{j'})}{\lVert R\rVert_{1,1}/p^2}$$

（Bauer, 2026, 式 2〜3）。2 つの集合のあいだの相関の絶対値の平均を、$R$ の全要素（対角の 1 を含む）の絶対値の平均で
割ったものを、$2^{p-1}-1$ 通りの分け方にわたって最小にする。最小を与えるのは、集合間の相関の絶対値の平均が最小の
分け方であり（Remark 2.1）、探索は平均連結による分割型クラスタリングの最初の一歩にあたる。**決定**:
(1) *相関行列*を使う（論文どおり）。`reliability.py` のほかの関数は $C$ を使うが、$\beta$ は標準化した項目についての
係数である。$R$ は §9 のペアワイズの共分散行列を対角で基準化したもので、`missing` の意味はほかと同じ（欠測が
あるとき、これは R の `cov2cor(cov(x, use = "pairwise"))` であり、`cor(x, use = "pairwise")` ではない）。
(2) *項目数を問わない分け方*を探す。ここが `guttman_lambda().min_split_half`（項目数の等しい分け方、共分散行列、
$4\sigma_{AB}/\sigma_X^2$）との違いである。2 つの集合が $p/2$ 項目ずつで負の相関がなければ、分け方の係数は標準化
した項目の $4\sigma_{AB}/\sigma_X^2$ に等しいので、そのとき $\beta\le$ 標準化した項目の `min_split_half`。2 つが別の量で
あることを docstring とガイドに書く。(3) *絶対値*をとる（定義どおり）。項目を逆転しても $\beta$ も最悪の分け方も
変わらないので、ここでは逆転項目を採点し直さなくてよい（`guttman_lambda()` や `coefficient_alpha()` と違う）。負の
相関は係数を下げるのではなく、その大きさで数えられる。(4) *できるときは厳密に*: `method="auto"`（既定）は、
分け方が `max_splits` 以下（既定 $10^7$。24 項目まで、$2^{23}-1=8{,}388{,}607$ 通りで 1 秒未満。最初の項目を第 1 の
集合に固定し、$2^{15}$ 個ずつまとめて評価する）ならすべて列挙して `exhaustive=True` を返す。それを超えると HC-SVD の
探索を使い、`exhaustive=False` を返す。`method="exhaustive"` は `max_splits` を超えると例外を投げ、`method="hcsvd"` は
つねに探索法を使う。`rng` はない（どちらの探索も決定的）。(5) *HC-SVD の探索*（Bauer, 2025, arXiv:2308.06820。
Bauer, 2026, §2.2）は論文から書いた。$M=R^{\circ h}$（要素ごとのべき。`hadamard_power`、既定は論文と同じ 2）の最初の
$p-1$ 個の固有対 $(l_k,\mathbf v_k)$ と $s=1,\dots,p-1$ のそれぞれについて、$s$ 個の成分が 0 の $\mathbf v_k$ の疎な
近似を、Shen & Huang (2008) のランク 1 の反復（ソフト閾値）で求める。
$\tilde{\mathbf v}=\operatorname{sign}(\mathbf z)(\lvert\mathbf z\rvert-\lambda_s)_+$、$\mathbf z=M_k^\top\mathbf u$、
$\lambda_s$ は $\lvert z_j\rvert$ の小さいほうから $s$ 番目、続いて
$\mathbf u\leftarrow M_k\tilde{\mathbf v}/\lVert M_k\tilde{\mathbf v}\rVert_2$。$\mathbf u=\mathbf v_k$ から始め、$\mathbf u$ の
変化が $10^{-8}$ 未満になったら止める（最大 500 回）。0 の成分と 0 でない成分が分け方の候補になり、$\lvert R\rvert$ で
評価する。論文はこの段階の細部を書いていないので、次の 3 つはここでの選択である。残差行列は
$M_k=M-\sum_{m<k}l_m\mathbf v_m\mathbf v_m^\top$ とする（通常の固有対による減次。すべての $s$ が 1 つの行列を共有し、
まとめて反復できる）。最後の反復だけでなく、*すべての*反復のパターンを評価する（1 回につき行列積 1 つで済む）。
最良の候補を、集合間の平均が下がるかぎり項目を 1 つずつ反対の集合へ移して改善する。3 つとも候補を増やすだけ
なので、結果が $\beta$ の上界であることは変わらない。Bauer (2026, §3.3) の 2 つのシミュレーション設計による 8、10、
13 項目の 270 行列で、最後の反復のパターンだけでは 91.9%、途中のパターンを加えて 95.6%、項目の移動を加えて 98.1% が
最小に達した。blox は 96.3%。(6) *探索法が保証すること*: Bauer (2026) の定理 2.2 は、最悪の分け方の 2 つの集合の
あいだの相関についての条件を与え、そのもとで疎な固有ベクトルがその分け方を映す。最悪の分け方を知らなければ
確かめられないので、関数はこの条件を報告しない。docstring には、HC-SVD の値は一般に $\beta$ の上界であると書く。
`n_splits` は評価した候補の数（同じ分け方の重複を含む）。(7) 結果には 2 つの平均（`between_correlation`、
`mean_correlation`）も入れる。**含めないもの**: 分け方の階層全体とその樹形図（blox の `hcsvd()`、`splits` なしの
`hc.beta()`）、ほかの連結法、共分散行列での $\beta$、$\lambda_4$ への同じ探索（成り立たない。Bauer, 2026, §2.5）。
**照合（V64）**: §10 を参照。

**`reliability_standard_errors()`**（`ReliabilitySEResult`。オーナーの依頼で追加、2026-12-31）: van der Ark (2025) に
よる解析的な標準誤差と Wald の信頼区間。対象は $\lambda_1$、$\lambda_2$、$\alpha=\lambda_3$、1 つの分け方での
Spearman–Brown の係数と、項目ごとの項目–残り相関、その項目を除いたときの α。*標本抽出のモデル*: 観測された回答
パターンの度数 $\mathbf n$ が多項分布に従うことだけを仮定する。$\hat\theta=g(\mathbf n)$ のヤコビ行列を $G$ とすると、
デルタ法により
$\widehat{\operatorname{Var}}(\hat\theta)=G\bigl(D(\mathbf n)-\mathbf n\mathbf n^\top/N\bigr)G^\top$（式 11）。
*回答者ごとの形*: 不偏共分散 $C_{ij}$ をあるパターンの度数で微分すると
$d_{ij}=[(x_i-\bar x_i)(x_j-\bar x_j)-C_{ij}]/(N-1)$（式 15、B9）なので、係数 $g(C)$ について
$\Gamma=\partial g/\partial C$、中心化した得点を $\mathbf z_n$ とすると

$$\widehat{\mathrm{SE}}(\hat\theta)=\sqrt{\sum_ne_n^2-\frac1N\Bigl(\sum_ne_n\Bigr)^2},\qquad
e_n=\sum_{i,j}\Gamma_{ij}d_{ij,n}=\frac{\mathbf z_n^\top\Gamma\,\mathbf z_n-\operatorname{tr}(\Gamma C)}{N-1}$$

となる。これは付録 F の $J^2\times J^2$ 行列による $\gamma^\top\hat V_{\operatorname{vec}(C)}\gamma$ を、その行列を
作らずに計算したものである（$O(NJ^4)$ ではなく $O(NJ^2)$）。4 つの係数は $C$ を定数倍しても変わらないので
$\operatorname{tr}(\Gamma C)=0$ で、第 2 項は消える（式 12）。コードでは計算の手間がないので残している。
$t=\operatorname{tr}C$、$\sigma_X^2=\mathbf 1^\top C\mathbf 1$、$C^*$ を $C$ の対角を 0 にした行列、
$q=\sqrt{\tfrac{k}{k-1}\sum_{i\ne j}c_{ij}^2}$ として

$$\Gamma_{\lambda_1}=\frac{t}{\sigma_X^4}\mathbf 1\mathbf 1^\top-\frac{1}{\sigma_X^2}I,\qquad
\Gamma_{\alpha}=\frac{k}{k-1}\Gamma_{\lambda_1},\qquad
\Gamma_{\lambda_2}=\Gamma_{\lambda_1}+\frac{k}{k-1}\frac{C^*}{q\,\sigma_X^2}-\frac{q}{\sigma_X^4}\mathbf 1\mathbf 1^\top,$$

相関 $r$ の 2 つの得点 $A$、$B$（2 つの半分、または項目とその残りの得点）については

$$e_n^{(r)}=\frac{1}{N-1}\Bigl(\frac{a_nb_n}{S_AS_B}-\frac{r\,a_n^2}{2S_A^2}-\frac{r\,b_n^2}{2S_B^2}\Bigr),
\qquad e_n^{(\rho_{SB})}=\frac{2}{(1+r)^2}e_n^{(r)}.$$

$\Gamma_{\lambda_2}$ は式 H16（$W_1=\tfrac{k}{k-1}/(q\sigma_X^2)$、$W_2=1/\sigma_X^2$、$W_3=-\lambda_2/\sigma_X^2$）で
ある。$e_n^{(r)}$ は式 23 の $K/C_{XY}$ を $1/(S_XS_Y)$ と書いたもので、$2/(1+r)^2$ は式 24 の $\rho/K-\rho/(1+K)$ で
ある。**決定**: (1) *新しい関数にする*。既存の結果は何も変えない。`table` は係数ごとに 1 行（`lambda1`、`lambda2`、
`alpha`、`spearman_brown`）で、列は `estimate`、`se`、`lower`、`upper`。`item_rest` と `alpha_if_deleted` は項目ごとに
1 行で、列は同じ。推定値は完全データでは `guttman_lambda()`、`coefficient_alpha()`、`split_half()`、
`item_analysis()` の値に等しい（$10^{-12}$ でテスト）。`first_half` の意味は `split_half()` と同じ。(2) *Feldt の区間は
`coefficient_alpha()` に残す*。Feldt の区間は α の背後にある分散分析モデルと得点の正規性を仮定するが、こちらは
どちらも仮定しない。van der Ark のシミュレーション（Table 7）では、Wald の区間は $N=500$ から名目の 95% に近く、
Feldt の区間の被覆率は 96〜97% だった。2 つはそれぞれの関数が返し、違いを docstring とガイドに書く。(3) *完全な行
だけを使う*。導出は完全な回答パターンの度数についてのものなので、`missing` は `"listwise"` だけを受け付け（ここでは
これが既定。ほかの関数の既定は `"pairwise"`）、`"pairwise"` は例外にする。ペアワイズの共分散に式を当てはめることには
根拠がない。`n_obs` は完全な行の数。(4) *パラメータ空間の境界*。どの係数にも同じ規則を使う。標準誤差が 0 か定義
できないときは、そのとおりに（0 か NaN。区間は 1 点か NaN）返し、該当する係数の名前を挙げた `FlexpycttWarning` を
1 つ出す。係数そのものが定義できない入力（分散のない項目、半分、合計）は、ほかの関数と同じく
`SpecificationError` にする。標準誤差が 0 になるのは、推定した分布のもとで推定値が変動しえないとき（2 つの半分の
相関が 1。論文では「定義により」0）で、$10^{-10}$ 未満の値は 0 にする。NaN になるのは係数が微分できないところで、
$r_{AB}=-1$（このとき $\rho_{SB}$ も NaN にする。`split_half()` は丸め誤差による巨大な値を返すことがある）、項目間の
共分散がすべて 0 のときの $\lambda_2$（0 での平方根）、分散のない残りの得点である。(5) *共分散が 0 でも特別扱いは
要らない*。論文は式 23 の $C_{XY}$ を $C_{XY}+\varepsilon$ で置き換えるが、上の形はその極限である
（$\varepsilon=10^{-9}$ でテスト）。(6) *付録 G に印刷されている $\lambda_1$ のヤコビ行列は使わない*。式 G4〜G9 と
式 25 は $[\sum_jS_j^2\,\mathbf 1^\top-(\sum_jS_j^2)^2/S_X^2\,\mathbf e^\top]$ とするが、論文自身の連鎖律（式 4〜5）を
たどると $[\sum_jS_j^2/S_X^4\,\mathbf 1^\top-1/S_X^2\,\mathbf e^\top]$ になり、これが上の $\Gamma_{\lambda_1}$ である
（式 G4 は、式 4 が割るところで $A_1\mathbf g_0$ を掛けている）。印刷された形は項目の尺度を変えると値が変わり、
たとえば V65 の最初のデータでは 0.0187 ではなく 8.84 になる。著者自身の R 関数 `seLambda1()`、数値微分による
2 段階の手続き、lavaan はどれも $\Gamma_{\lambda_1}$ を与える（§10）ので、これは論文の誤植である。式 26 の $K_3^2$ は $W_3^2$ の誤植。(7) *結果は漸近的に分布によらない
（ADF）標準誤差である*。$\Gamma$ を $C$ で評価すると、$\sum_ne_n^2=\boldsymbol\delta^\top\hat\Gamma_{\mathrm{ADF}}
\boldsymbol\delta/N$ が厳密に成り立つ。$\hat\Gamma_{\mathrm{ADF}}$ は除数 $N$ による Browne の 4 次モーメントの行列で
ある。したがって α については Maydeu-Olivares, Coffman & Hartmann (2007) の推定量であり、両者のあいだに
$N/(N-1)$ の係数はない。(8) *Wald の区間を 1（やほかの限界）で切らない*。切ると幅が見えなくなるし、データの形式から
決まる係数の限界はわからない。境界の近くや小さい標本では被覆率が名目に届かないことを docstring に書く。(9) *得点は
整数でなくてよい*。ほぼすべての得点が異なる場合でも式は ADF のものであり、計算の手間も変わらない。**含めないもの**:
平均、分散、標準偏差、項目間の共分散と相関の標準誤差（論文にあるが、信頼性係数ではない）、項目–合計相関の
標準誤差、項目を除いたときの $\lambda_1$、$\lambda_2$、折半係数の標準誤差。係数どうしの共分散行列。1 つの分け方での
Flanagan–Rulon の係数（論文にない）。$\lambda_4$、$\lambda_5$、$\lambda_6$、Revelle の $\beta$（データについての最大や
最小をとるので、デルタ法の正則条件を満たさない。論文は扱っておらず、ここでも扱わない）。変換した尺度での区間、
ブートストラップの区間。**照合（V65）**: §10 を参照。標準誤差は Open Science Framework にある著者のコードと相対
$10^{-11}$ で一致する。

**`bayesian_reliability()`**（`BayesianReliabilityResult`、`BayesianReliabilityPrior`。オーナーの依頼で
2026-12-31 に追加）: $\alpha$、$\lambda_2$、$\lambda_6$、$\omega$ の事後分布。Pfadt, van den Bergh, Sijtsma, Moshagen &
Wagenmakers (2022, *Multivariate Behavioral Research, 57*(4), 620–641) による。項目得点は多変量正規分布に従うと
する。*共分散行列から決まる係数*（$\alpha$、$\lambda_2$、$\lambda_6$。Padilla & Zhang, 2011）: 正規・逆ウィシャート
事前分布 $(\boldsymbol\mu,\Sigma)\sim NW^{-1}(\boldsymbol\mu_0,\kappa_0,\Psi,\nu_0)$ のもとで、共分散行列の事後分布は
（式 9）

$$\Sigma\mid X\sim W^{-1}(\Psi_n,\nu_n),\qquad
\Psi_n=\Psi+S+\frac{\kappa_0n}{\kappa_0+n}(\bar{\mathbf x}-\boldsymbol\mu_0)(\bar{\mathbf x}-\boldsymbol\mu_0)^\top,
\qquad\nu_n=\nu_0+n,$$

である。$S=\sum_i(\mathbf x_i-\bar{\mathbf x})(\mathbf x_i-\bar{\mathbf x})^\top$。$\Sigma$ を 1 つ引くごとに、
`guttman_lambda()` と同じ式で各係数が 1 つ得られる。標本は互いに独立である。*サンプリング*: $\Psi_n=LL^\top$ とし、
$A$ を Bartlett 分解の下三角行列（$A_{ii}^2\sim\chi^2_{\nu_n-i+1}$、対角より下は $A_{ij}\sim N(0,1)$）とすると
$\Sigma=(LA^{-\top})(LA^{-\top})^\top$ で、すべての標本を一度に計算する。$\Sigma^{-1}=(A^\top L^{-1})^\top
(A^\top L^{-1})$ なので、$\lambda_6$ にもう一度逆行列を求める必要はない。*$\omega$*: 項目平均で中心化した得点についての
1 因子モデル $x_{ij}=\lambda_jf_i+\varepsilon_{ij}$、$f_i\sim N(0,\phi)$、$\varepsilon_{ij}\sim N(0,\psi_j)$ に、
Lee (2007) の共役事前分布 $\phi\sim W^{-1}(R_0,p_0)$、$\psi_j^{-1}\sim\Gamma(\alpha_0,\beta_0)$（形状、レート）、
$\lambda_j\mid\psi_j\sim N(\lambda_0,\psi_jh_0)$ を置き、標本ごとに
$\omega=(\sum_j\lambda_j)^2/\bigl((\sum_j\lambda_j)^2+\sum_j\psi_j\bigr)$ を求める（式 6）。サンプラーの 1 回の更新は、
式 10〜13 の順に

$$\begin{aligned}
f_i&\sim N\Bigl(v\sum_j\lambda_jx_{ij}/\psi_j,\;v\Bigr),\quad v=\Bigl(\phi^{-1}+\sum_j\lambda_j^2/\psi_j\Bigr)^{-1},
\qquad \mathbf f\leftarrow\mathbf f/\operatorname{sd}(\mathbf f),\\
\phi&\sim W^{-1}(\mathbf f^\top\mathbf f+R_0,\;n+p_0),\\
\psi_j^{-1}&\sim\Gamma\bigl(n/2+\alpha_0,\;\beta_j\bigr),\quad
\beta_j=\beta_0+\tfrac12\bigl(\mathbf x_j^\top\mathbf x_j-m_j^2/a+\lambda_0^2/h_0\bigr),\quad
a=(h_0^{-1}+\mathbf f^\top\mathbf f)^{-1},\quad m_j=a(\lambda_0/h_0+\mathbf f^\top\mathbf x_j),\\
\lambda_j&\sim N\bigl(m_j\sqrt\phi,\;\psi_ja\bigr).
\end{aligned}$$

である。1 次元の $W^{-1}(s,d)$ は、形状 $d/2$、尺度 $s/2$ の逆ガンマ分布である。連鎖は事前分布からの標本を初期値とし、
1 つの配列として並列に進める。**決定**: (1) *4 つの係数を 1 つの関数で*。`reliability.py` に置く:
`bayesian_reliability(data, *, coefficients=("alpha", "lambda2", "omega"), n_draws=1000, n_chains=4,
n_burn_in=200, thin=1, credible_level=0.95, interval="hpd", missing="listwise", prior=None, rng=None)`。
`table` は係数ごとに 1 行で、列は `mean`、`median`、`sd`、`lower`、`upper`。`diagnostics` は `rhat`、`ess`、`mcse`。
`draws` は係数ごとに 1 列で、行は（`chain`, `draw`）で索引する。`prior`、`posterior_scale`（$\Psi_n$）、
`posterior_df`（$\nu_n$）で、使ったものがわかる。`probability(coefficient, lower=, upper=)` は区間の事後確率
（論文の「$\lambda_2>.80$ である確率は?」）。既存の関数は変えない。(2) *事前分布の既定値は論文のもの*:
$\boldsymbol\mu_0=\mathbf 0$、$\kappa_0=10^{-10}$、$\nu_0=k$、$R_0=k$、$p_0=k+2$、$\alpha_0=2$、$\beta_0=1$、$\lambda_0=0$、
$h_0=1$。尺度行列は論文の $\Psi=(\kappa_0^{-1}\Psi_0)^{-1}$、$\Psi_0=I_k$ で、$10^{-10}I_k$ になる。つまり事後の
尺度行列は実質的に $S$ である。これらは `BayesianReliabilityPrior` のフィールドで、`covariance_scale` は $\Psi$
そのもの（数 $c$ は $cI_k$）なので、「$\Psi_0=I_k$」のもう 1 つの読み方である事前の尺度 $I_k$ は
`covariance_scale=1.0` で指定できる。2 つの読み方の差は相対的に $1/(n\,\bar s^2)$ 程度である。これは Bayesrel で決着する。Bayesrel の
`k0` は「尺度行列の対角に掛けるスカラー」で既定値は $10^{-10}$ であり、$n=30$ での出力は $10^{-10}I_k$ と一致し、
$I_k$ とは一致しない（§10）。つまり $\Psi_0=I_k$ は、式のとおり $\kappa_0$ を掛ける相手の行列である。事前分布は項目得点の尺度の上にある。$\Psi$、$R_0$、$\beta_0$、$h_0$ は項目の尺度を
変えると意味が変わるので、既定値のもとでは項目に定数を掛けると $\omega$ がわずかに変わる。$\alpha$、$\lambda_2$、
$\lambda_6$ が変わるのは $10^{-10}I_k$ を通じてだけである。(3) *点推定と区間*: 事後平均（付録 B によれば Bayesrel の
「最新版」と同じ）。中央値と標準偏差も並べる。区間は、既定では論文と同じ最高事後密度（HPD）区間で、等裾区間も選べる
（`interval="equal_tailed"`、タイプ 7 の分位点）。$N$ 個の標本の HPD 区間は、水準 $c$ に対して
$g$ を $cN$ に最も近い整数（半端は偶数へ。coda の `HPDinterval()` と同じ）とした $[x_{(i)},x_{(i+g)}]$ のうち
最も短いもの（同じ長さのものが複数あれば最初）で、
峰が 1 つであることを前提にする。(4) *標本の数*: 論文のシミュレーションは 1,000 回の反復でバーンイン 50。連鎖の数と
間引きは書かれていない。例の出力からは標本が 2,700 個だったことがわかる。Bayesrel 0.8.0 の既定値は、反復 1,000 回の連鎖 3 本、
バーンイン 50、間引きなし（標本 2,850 個）で、共分散行列の標本にもこれを適用する。ここでの既定値は、バーンイン 200 のあとに
残す標本が 1,000 個の連鎖を 4 本で、間引きなし。`n_draws` は反復の回数ではなく、連鎖ごとに残す標本の数である。
連鎖が 4 本あれば $\hat R$ に意味があり、標本が 4,000 個あれば事後平均のモンテカルロ標準誤差は事後標準偏差の 2%
ほどになる。HPD 区間の端は平均より不安定である（小数第 3 位は実行ごとに動く）。共分散行列の標本は独立なので、
バーンインと間引きは $\omega$ だけに適用する。共分散行列の標本も同じ連鎖の形に並べる。(5) *乱数*: `rng` は
`numpy.random.Generator` かシード。そこから子の生成器を 2 つ作り、1 つを共分散行列に、もう 1 つを因子モデルに使う。
したがって $\alpha$ の標本は $\omega$ を求めるかどうかによらず、同じシードは同じ標本を与える。(6) *$\omega$ の
サンプラーは、識別のための手順も含めて論文のものである*。更新のたびに因子得点をその標準偏差で割り、負荷量の平均に
$\sqrt\phi$ を掛ける操作は、完全条件付き分布からの標本ではない。したがってこの連鎖は、$\phi$ を自由にしたモデルの
厳密なギブスサンプラーではないが、公表されたアルゴリズムであり、論文が報告しているのはこの出力である。$\phi$ は
標準化した得点を条件として引くので 1 の近くにとどまる（平均は $(n-1+R_0)/(n+p_0-2)$）。4 つの手順の順序は論文では
決まっていない（「ほかの条件付き分布のどれか」）ので、式の順にする。$\psi_j$ と $\lambda_j$ は全項目を一度に引くが、
$\mathbf f$ を条件とすると項目間で独立なので、項目ごとに引くのと同じである。$(\sum_j\lambda_j)^2$ を使うので
$\omega$ は因子の符号によらず、符号の違う峰にいる連鎖も同じ標本を与える。(7) *この $\omega$ は `coefficient_omega()`
とは別の量である*。あちらは相関行列に 1 因子を重みなし最小二乗で当てはめた、標準化した項目の合計の信頼性である。
こちらは採点したままの項目の合計についてのもので、負の負荷量の項目を逆転しない。項目の分散が近ければ、両者は近い。
(8) *完全な行だけ*: 共役な事後分布もサンプラーも完全データのものなので、`missing` は `"listwise"` だけを受け付け、
`"pairwise"` は例外にする（`reliability_standard_errors()` と同じ）。欠測をサンプラーの中で補完すること
（Bayesrel の既定の動作。`missing="pairwise"`）はしない。Bayesrel にある最大下界（glb）と $\lambda_4$ も実装しない。
*$\lambda_6$ は各標本の共分散行列のもの*で、`guttman_lambda()` と同じ量である。Bayesrel は各標本の相関行列から
$\lambda_6$ を計算するので、項目の分散が違うと別の数になる（§10）。
(9) *実行できない場合*: $\Psi_n$ は正定値でなければならない。既定の事前分布では、完全な行が項目より多く、項目が
線形従属でないことが要る。そうでなければ `SpecificationError`（適正な `covariance_scale` を与えれば、この条件は
要らない）。$\omega$ には 3 項目が要る。(10) *診断*: Gelman et al. (2013, §11.4–11.5) の分割 $\hat R$ と有効標本
サイズ。各連鎖を半分に切り、$\widehat{\operatorname{var}}^+=\tfrac{n-1}{n}W+\tfrac1nB$、
$\hat R=\sqrt{\widehat{\operatorname{var}}^+/W}$、バリオグラム $V_t$ から
$\hat\rho_t=1-V_t/(2\,\widehat{\operatorname{var}}^+)$ を求め、$\hat\rho_{T+1}+\hat\rho_{T+2}<0$ となる最初の奇数 $T$
まで足して $n_{\mathrm{eff}}=mn/(1+2\sum_{t\le T}\hat\rho_t)$ とする。`mcse` は事後標準偏差を
$\sqrt{n_{\mathrm{eff}}}$ で割ったもの。$\hat R>1.1$（同じ出典の基準）なら `ConvergenceWarning` を出す。(11) *モデルは
正規分布である*。カテゴリの少ない項目得点は正規分布ではない。論文は連続量として扱い（例は 4 カテゴリ）、これを
限界として挙げている。区間は正規モデルのパラメータについての言明であり、`reliability_standard_errors()` の Wald の
区間のように分布によらないものではない。**含めないもの**: 最大下界（glb。標本ごとに半正定値計画を解く必要があり、
NumPy と SciPy にはその機能がない。論文も使用を勧めていない。20 項目では、区間が母集団の値を含んだ回が 1 つも
なかった）。$\lambda_4$（標本ごとに分け方についての最大をとる。20 項目では数万の分け方 × 数千の標本になる。論文は
偏りと計算量を理由に扱っていない）。ほかの $\lambda$ と Revelle の $\beta$。項目を除いたときの係数。1 因子モデルの
事後予測チェックと、負荷量・残差分散の標本。係数の事前分布。頻度論のブートストラップ区間。カテゴリカルなモデルに
よる $\omega$。**照合（V66）**: §10 を参照。

**`ten_berge_mu()`、$\lambda_5'$、`greatest_lower_bound()`**（`TenBergeMuResult`、
`GuttmanResult.lambda5_prime`、`GreatestLowerBoundResult`。オーナーの依頼で 2026-12-31 に追加。それまでは上の
「含めないもの」にあった）。3 つとも `guttman_lambda()` と同じ項目の共分散行列 $C$ から計算する。

*ten Berge & Zegers（1978）の系列。* 項目数を $J$、$p_h=\sum_{i\ne j}c_{ij}^{2^h}$ として

$$\mu_r=\frac{1}{\sigma_X^2}\Bigl(p_0+\bigl(p_1+\bigl(p_2+\dots+\bigl(p_{r-1}+
\bigl(\tfrac{J}{J-1}p_r\bigr)^{1/2}\bigr)^{1/2}\dots\bigr)^{1/2}\bigr)^{1/2}\Bigr),\qquad r=0,1,2,\dots$$

である。$\mu_0=\tfrac{J}{J-1}p_0/\sigma_X^2=\alpha$、$\mu_1=\lambda_2$ で、
$\mu_0\le\mu_1\le\mu_2\le\dots$ はどれも信頼性の下界になる。指数は $2^h$（1, 2, 4, 8, …）であって $2h$ ではない。
各段で、前の段の 2 乗に $t_it_j\ge c_{ij}^2$（$t_j$ は項目 $j$ の真の分散）を使うのがこの下界の導き方であり、
psych の `tenberge()` も $\mu_3$ で $2^h$ と一致し $2h$ とは一致しない（§10）。**決定**:
(1) *新しい関数にする。* `ten_berge_mu(data, *, max_order=3, missing="pairwise")` が `TenBergeMuResult` を返す。
フィールドは `mu`（`mu0` … `mu<max_order>` を添字とする Series）、`n_items`、`n_obs`。`max_order=3` は psych が
返す範囲で、系列は $\mu_2$ より先ではほとんど動かない。(2) *次数が大きくてもオーバーフローしない。*
$m=\max_{i\ne j}\lvert c_{ij}\rvert$、$q_h=\sum_{i\ne j}(c_{ij}/m)^{2^h}$、$s_r=(\tfrac{J}{J-1}q_r)^{1/2}$、
$s_h=(q_h+s_{h+1})^{1/2}$ とすると $\mu_r=(p_0+m\,s_1)/\sigma_X^2$ で、浮動小数点数の範囲を超える $c_{ij}$ の
べき乗を作らずに同じ値になる。共分散がすべて 0 のときは $\mu_r=0$。(3) 欠測の規則と検査は `guttman_lambda()` と
同じ。`mu0` と `mu1` はその `lambda3` と `lambda2` に等しい（$10^{-12}$ でテストする）。

*$\lambda_5'$。* Guttman の $\lambda_5=\lambda_1+2\sqrt{\bar C_2}/\sigma_X^2$
（$\bar C_2=\max_j\sum_{i\ne j}c_{ij}^2$）は、1 つの項目がほかの項目と大きな共分散をもち、ほかの項目どうしの
共分散が小さいときに $\lambda_2$ より良く、そうでなければ $\lambda_2$ を下回る。psych の `guttman()` はその隣に

$$\lambda_5'=\lambda_1+\frac{J}{J-1}\,\frac{2\sqrt{\bar C_2}}{\sigma_X^2}$$

を返す（`lambda.5p`。ヘルプには「$\lambda_3$ で使う補正にならうほうが良い推定になる」とあるが、そこの式は崩れて
いる。上の形は関数が返す値で、出力から確かめた。§10）。psych の文書（Revelle）のほかに出典は見つからなかった。
Guttman（1945）にはない。**これは信頼性の下界ではない。** Guttman の証明が与えるのは
$\sum_jt_j\ge2\sqrt{\bar C_2}$ で、係数 $J/(J-1)$ を掛けてよい根拠はない。信頼性が 1 の平行な $J$ 項目
（すべての $i,j$ で $c_{ij}=c$）では $(J-1)/J+2/(J\sqrt{J-1})$ になり、2 項目で 1.5、3 項目で 1.138、4 項目で
1.039、5 項目で 1 である。実際のデータでも最大下界を超えることがある（§10）。**決定**: (1) `GuttmanResult` の
フィールド `lambda5_prime` とし、既定値（NaN）つきで最後に加える。`GuttmanResult` を位置引数で作る・展開する
コードはそのまま動く。値は `guttman_lambda()` が入れる。$\lambda_5$ と同じ材料から作る値なので $\lambda_5$ の
そばに置く。1 つの数のために関数を作るのは大げさである。(2) プロパティ `lambdas` は 6 つのままにする。これは
「Guttman の 6 つの下界」であり、$\lambda_5'$ は Guttman のものでも下界でもない。(3) docstring とリファレンスに、
psych の係数であって下界ではないことを上の例とともに書く。残すことはオーナーが決めた（2026-12-31）。

*最大下界（glb）。* 合計点の信頼性は、未知の誤差分散 $\theta_j$ によって $1-\sum_j\theta_j/\sigma_X^2$ と書ける。
古典的テスト理論が言うのは、誤差が互いに無相関であること、したがって真の得点の共分散行列
$C-\operatorname{diag}(\boldsymbol\theta)$ が半正定値であることと、$\theta_j\ge0$ だけである。$C$ と両立する
最小の信頼性は（Jackson & Agunwamba, 1977; Woodhouse & Jackson, 1977; Bentler & Woodward, 1980;
ten Berge, Snijders & Zegers, 1981）

$$\mathrm{glb}=1-\frac{1}{\sigma_X^2}\max_{\mathbf u}\Bigl\{\sum_ju_j:\ C-\operatorname{diag}(\mathbf u)\succeq0,\ \mathbf u\ge\mathbf 0\Bigr\}$$

で、制約つきの最小トレース因子分析である。$u_j\le c_{jj}$ は最初の制約から出る。$C$ だけを使うほかの下界
（$\lambda_1$〜$\lambda_6$、$\mu_r$）はどれも glb 以下になる。これは半正定値計画で、NumPy と SciPy にはそれを解く
機能がない。
**アルゴリズム**（障壁法の理論から自分で組んだ。Nesterov & Nemirovskii, 1994; Boyd & Vandenberghe, 2004,
11 章）: $d_j=\sqrt{c_{jj}}$、$R=D^{-1}CD^{-1}$、$u_j=c_{jj}w_j$、$a_j=c_{jj}$ とすると、問題は
$M(\mathbf w)=R-\operatorname{diag}(\mathbf w)\succeq0$、$\mathbf w\ge0$ のもとでの
$\max\mathbf a^\top\mathbf w$ になる。$\mu>0$ に対して

$$f_\mu(\mathbf w)=\mathbf a^\top\mathbf w+\mu\log\det M(\mathbf w)+\mu\sum_j\log w_j$$

は内部で凹で、勾配は $g_j=a_j-\mu(M^{-1})_{jj}+\mu/w_j$、ヘッセ行列は $-H$、
$H=\mu\,(M^{-1}\circ M^{-1})+\mu\operatorname{diag}(w_j^{-2})$（$\circ$ は要素ごとの積）である。
$\mathbf w=\tfrac12\lambda_{\min}(R)\mathbf 1$、$\mu=\max_ja_j$ から始め、ニュートン方向 $\Delta=H^{-1}\mathbf g$ に進む。歩幅 $t$ は
1（または $\mathbf w>0$ を保つ最大の値）から、$f_\mu$ が十分に増え（Armijo、$10^{-4}$）$M$ がコレスキー分解できる
まで半分にするが、$1/(1+\delta)$ より小さくはしない。$\delta^2=\mathbf g^\top\Delta/\mu$ はニュートン減少量で、
この歩幅は自己整合な障壁関数では実行可能で $f_\mu$ を増やす。$\delta^2<1/4$ になったら障壁のパラメータに 0.2 を
掛ける。
**証明書。** 双対問題は、$Z\succeq0$、$z_{jj}\ge a_j$ のもとでの $\min\langle R,Z\rangle$ で、実行可能な
$\mathbf w$ と $Z$ について
$\langle R,Z\rangle-\mathbf a^\top\mathbf w=\langle M,Z\rangle+\sum_jw_j(z_{jj}-a_j)\ge0$ が成り立つ。$\delta<1$ の
反復点ごとに、ニュートン方向から双対の点 $Z=\mu M^{-1}(M+\operatorname{diag}\Delta)M^{-1}$ を作る。グラム行列として
作るので丸め誤差があっても半正定値であり、対角が $a_j$ を下回るところは $a_j$ まで上げる。この $Z$ は作り方から
実行可能なので、直接計算した
$\mathrm{gap}=(\langle R,Z\rangle-\mathbf a^\top\mathbf w)/\sigma_X^2$ は証明された上界になる。つまり、返す
$\mathrm{glb}=1-\sum_ju_j/\sigma_X^2$ に対して真の glb は $[\mathrm{glb}-\mathrm{gap},\ \mathrm{glb}]$ にある。
中心パスの上では gap は $2J\mu/\sigma_X^2$ である。gap が `tol`（既定 $10^{-10}$）以下になったら止める。
結果は `glb`、`unique_variances`（$\mathbf u$。Series）、`gap`、`min_eigenvalue`
（$C-\operatorname{diag}(\mathbf u)$ の最小固有値。反復点は内部にあるので、丸め誤差を除いて正）、`converged`、
`n_iter`、`n_items`、`n_obs` をもつ。`max_iter`（既定はニュートンの反復 500 回。実際には 40〜130 回）に達するか、
その前に歩幅がとれなくなったときは `ConvergenceWarning` を出す。そのときも結果は実行可能な $\mathbf u$ とその gap を
もつ。双対問題に内点（$Z=2\operatorname{diag}(\mathbf a)$）があるので強双対性が成り立ち、gap は 0 に近づけられる。
**決定**: (1) *新しい関数にする。* `greatest_lower_bound(data, *, missing="listwise", tol=1e-10,
max_iter=500)`。(2) *標準偏差で尺度を変えても*問題は変わらず、反復が項目の単位に左右されなくなる。(3) *境界の解も
解である。* $u_j\to0$（分散がすべて真の分散である項目。最小トレース因子分析の Heywood ケース）と
$u_j\to c_{jj}$（ほかの項目と無相関の項目）には、内点の極限として許容誤差の範囲で到達する。警告は出さない。標本では
こうした解のほうが普通だからである。(4) *特異な $C$*（線形従属な項目、または受検者数が項目数以下）:
$C\mathbf x=\mathbf 0$ なら $\mathbf x^\top(C-\operatorname{diag}\mathbf u)\mathbf x=-\sum_ju_jx_j^2\ge0$ から、
$x_j\ne0$ のすべての $j$ で $u_j=0$ になる。零空間の台に入る項目を $T$、残りを $S$ とすると、
$\mathbf u_T=\mathbf 0$ のもとでの制約は
$R_{SS}-R_{ST}R_{TT}^{+}R_{TS}-\operatorname{diag}(\mathbf w_S)\succeq0$（一般化シューア補行列）で、正定値行列に
ついての同じ形の問題になるので、上の方法で解く。$R$ の固有値が最大固有値の $10^{-13}$ 倍以下なら 0 とみなし、
零空間への射影行列の対角が $10^{-8}$ を超える項目を台に入れる。$C$ が特異であることは
`NotPositiveDefiniteWarning` で知らせる。しきい値をわざと丸め誤差の水準に置いている。解は特異な $C$ のところで
連続でない（項目 6 が項目 1 に標準偏差 $\varepsilon$ の雑音を足したものなら、$\varepsilon$ がどれだけ小さくても、
その雑音とほかの項目との標本共分散が解を左右する）。そのため、特異に近いだけの行列はそのまま解く。障壁法は、
最小固有値が最大固有値の $10^{-9}$ 倍程度までなら許容誤差に達する。そこから $10^{-13}$ 倍までの間では途中で
止まって警告することがあり、丸め誤差の範囲で特異だが厳密には特異でない行列では、従属を厳密なものとして扱った
代償が `min_eigenvalue` に出る（$-10^{-8}$ 程度まで）。受検者数が項目数以下なら $u_j$ はすべて 0 で glb は 1 になる。これは
標本での偏りの極端な場合である。(5) *欠測*: 既定は `"listwise"` で、`guttman_lambda()` と違う。問題が半正定値の
$C$ にしか定義されないからである。`"pairwise"` も受け付けるが、対ごとの共分散行列に（$R$ の）最大固有値の
$-10^{-8}$ 倍を下回る固有値があれば `SpecificationError` にする。平滑化はしない。答えが黙って変わるからである。
(6) *負の共分散*に特別な扱いは要らない。共分散が負の 2 項目の glb は 0 である。(7) *標本での偏り*: 標本の glb は
母集団の glb を過大に推定し、項目が多く受検者が少ないほど大きい（Shapiro & ten Berge, 2000; ten Berge & Sočan,
2004。後者は、項目が少ない場合を除いて千人程度の標本を勧めている）。docstring、リファレンス、ガイドに書く。偏りの
補正は実装しない（下）。(8) テストは、非公開の `_glb_from_covariance()` で行列を直接解く。公開の関数は、この
モジュールのほかの関数と同じくデータを受け取る。
**含めないもの**: $r\ge2$ の $\mu_r$、$\lambda_5'$、glb の標準誤差と区間。偏りを補正した
glb（たとえば Li & Bentler, 2011 や、Shapiro & ten Berge, 2000 の漸近的な偏り。ここでは照合できなかった）。
`bayesian_reliability()` の中の glb（標本ごとに 1 回解いても 10 項目で約 2 ms なので計算はできるが、照合に使う
Bayesrel がなかった）。$[0,c_{jj}]$ 以外の $\mathbf u$ の範囲（psych の `LoBounds`、`UpBounds`）。項目の重み。
$C-\operatorname{diag}(\mathbf u)$ の階数と ten Berge & Sočan の 1 次元性の検定。呼び出し側が与えた共分散行列からの
glb。**照合（V69）**: §10 を参照。

**`schmid_leiman()` と `hierarchical_omega()`**（`SchmidLeimanResult`、`HierarchicalOmegaResult`。V71）。`efa()` に
回転が入ったので（§5）、2026-12-31 に追加した。
**Schmid–Leiman 変換**（Schmid & Leiman, 1957）: パターン行列 $F$（$p\times k$）と因子間相関 $\Phi$ を持つ斜交の
1 次解に、一般因子 1 つの 2 次モデル
$\Phi=\boldsymbol\gamma\boldsymbol\gamma^\top+\operatorname{diag}(1-\gamma_r^2)$ をあてはめると、

$$\mathbf g=F\boldsymbol\gamma,\qquad F^{*}=F\operatorname{diag}\bigl(\sqrt{1-\gamma_r^2}\bigr)$$

が、互いに無相関な一般因子と $k$ 個の群因子への負荷になる。2 次モデルが適合していれば
$\mathbf g\mathbf g^\top+F^{*}F^{*\top}=F\Phi F^\top$。
**係数**（McDonald, 1999; Zinbarg, Revelle, Yovel & Li, 2005; Revelle & Zinbarg, 2009）:
$V_X=\mathbf s^\top R\,\mathbf s$ を標準化した項目の単純合計の分散、$s_j=\pm1$（下）、
$u_j^2=1-(F\Phi F^\top)_{jj}$ として、

$$\omega_h=\frac{(\sum_js_jg_j)^2}{V_X},\qquad \omega_t=1-\frac{\sum_ju_j^2}{V_X},\qquad
\mathrm{ECV}=\frac{\sum_jg_j^2}{\sum_jg_j^2+\sum_{j,r}f^{*2}_{jr}}.$$

群因子 $r$ ごとに、群負荷の絶対値が $r$ で最大になる項目を $I_r$、
$V_r=\mathbf s_{I_r}^\top R_{I_rI_r}\mathbf s_{I_r}$ として、`omega_general` $=(\sum_{I_r}s_jg_j)^2/V_r$、
`omega_group` $=(\sum_{I_r}s_jf^*_{jr})^2/V_r$、`omega_total` はその和（Reise の $\omega_{HS}$ と $\omega_S$。psych の
`omega.group`）。下位尺度の total は一般因子とその下位尺度自身の群因子だけを数えるので、項目がほかの群因子にも負荷
するときは $1-\sum_{I_r}u_j^2/V_r$ よりわずかに小さい。
**決定。** (1) *新しい関数* `hierarchical_omega(data, *, n_factors=3, rotation="oblimin", ...)` にする。
`coefficient_omega()` と `OmegaResult` は変えない。変換だけも `dimensionality.py` の
`schmid_leiman(loadings, factor_correlations)` として公開し、ほかで得た解にも使えるようにする。(2) *行列*: 項目の
相関行列。既定は対ごとの Pearson、または polychoric（`correlation="polychoric"`）で、正定値でなければ平滑化する。
`coefficient_omega()`（§9）とまったく同じで、psych の既定 `covar = FALSE` にあたる。係数は、標準化した項目の合計に
ついてのものである。(3) *推定法と回転*: 既定は ULS（minres）、ML も選べる（`method`）。回転は §5 の斜交回転
（`"oblimin"`、`"geomin"`、`"promax"`。既定は正規化なしの quartimin で、psych の既定）。直交回転は受け付けない。
$\Phi=I$ には一般因子がないからである。(4) *2 次因子*は、`efa()` の核による $\Phi$ の 1 因子 ULS 解（独自性の下限は
0.005）。一般因子の符号は任意なので、一般因子への負荷 $F\boldsymbol\gamma$ の和が非負になるよう
$\boldsymbol\gamma$ の符号を決める。この決め方は、1 次因子がたまたまどちら向きに反転しているかによらない（psych は
逆の符号を返して残りの項目をすべて反転することがある。係数は同じ）。**群因子が 3 つ**ならちょうど識別され、解が許容範囲にあれば
適合は厳密。**群因子が 2 つ**なら 2 つの負荷は識別されない（決まるのは $\gamma_1\gamma_2=\phi_{12}$ だけ）ので、
絶対値を等しく置く: $\gamma_1=\sqrt{|\phi_{12}|}$、$\gamma_2=\operatorname{sign}(\phi_{12})\sqrt{|\phi_{12}|}$。psych の
既定 `option = "equal"` と同じで、一般因子が識別されないことを `FlexpycttWarning` で知らせる。psych の `"first"` と
`"second"` は用意しない。**1 因子**（`n_factors=1`）なら $\gamma=1$ で、$\mathbf g$ は 1 因子解、群負荷はなく、
$\omega_t$ は `coefficient_omega().omega` に等しく、$\omega_h=(\sum_j|\lambda_j|)^2/V_X$ はそのモデルが含意する形になる
（psych も同じ 2 つの数を出し、この場合の $\omega_h$ は意味がないと言う）。(5) *2 次の Heywood ケース*: 2 次モデルでの
1 次因子の独自性が下限 0.005 にある（3 因子では $\phi_{12}\phi_{13}/\phi_{23}$ がほぼ 1 以上のとき）なら、
`HeywoodWarning` を出して `heywood=True` にする。負荷は固有ベクトルから求め、上を抑えないので、$\gamma_r$ は 1 以上に
なりうる。そのときは $1-\gamma_r^2$ を 0 とみなし、その因子には群負荷が残らない（psych が返すものと同じ）。NaN には
せず、境界の解をそのまま報告する。係数は定義されたままで、境界の解に基づくことはフラグでわかる。境界では psych と
flexpyctt が最小化する関数が違う（psych の minres は対角の残差を除く。§5）ので、一致は $10^{-3}$ 程度にとどまる
（V71）。各因子分析の `converged` は、L-BFGS-B のメッセージではなく、解での射影勾配から決める（§5「収束」）。(6) *一般因子への
負荷が負の項目*は反転する: $s_j=\operatorname{sign}(g_j)$（0 なら $+1$）。`coefficient_omega()` と同じで、psych の
既定 `flip = TRUE` にあたる。`FlexpycttWarning` で項目名を知らせ、`reversed_items` に並べ、表の負荷は採点されたままの
項目のものにする（psych は反転後の負荷を出し、項目名に `-` をつける）。§5 のどの基準も負荷行列の行の符号を変えても
値が変わらないので、分析をやり直さなくても反転は厳密である。(7) 表の*共通性と独自性*は 1 次解のもの
$h_j^2=(F\Phi F^\top)_{jj}$ で、psych の `schmid()$sl` と同じ。群因子が 4 つ以上だと 2 次モデルは厳密には適合せず、
$g_j^2+\sum_rf^{*2}_{jr}\ne h_j^2$ になる（V71 では最大 0.008）。$\omega_t$ は 1 次解の $u_j^2$ を、ECV は
Schmid–Leiman の負荷を使う。(8) *無作為な初期値*: `n_starts` と `rng` は回転に渡す。既定は決定的な単位行列からの
開始。`psych::omega()` は `fa()` の 20 個の無作為な初期値を使うので、スクリプトでは `n.rotations = 1` に固定するか、
回転済みの解を渡す。(9) `hierarchical_omega()` は `reliability.py` に置く。ただし $\omega_h$ は信頼性の下界ではなく、
合計得点の分散のうち一般因子による割合である。
**含めないもの**: psych の `option = "first"` / `"second"`。共分散の尺度（`covar = TRUE`）。漸近的な $\omega_h$
（`omega.lim`）。呼び出し側が与えるキー。確認的な双因子モデルによる推定（`omegaSem()`）と直接 Schmid–Leiman 回転
（`omegaDirect()`）。標準誤差とブートストラップ区間。`bayesian_reliability()` の中の $\omega_h$。
**照合（V71）**: §10 を参照。
