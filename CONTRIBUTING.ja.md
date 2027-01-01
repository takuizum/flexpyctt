# コントリビューションガイド

[English](CONTRIBUTING.md) | 日本語

flexpyctt は関連する 3 つのパッケージの 1 つで、それぞれが自分のリポジトリとバージョンを持つ。

| パッケージ | リポジトリ | 内容 |
|---|---|---|
| `flexpyirt` | [takuizum/flexpyirt](https://github.com/takuizum/flexpyirt) | IRT モデルの推定と、推定済みのモデルを使うものすべて。JAX と flexpyctt に依存 |
| `flexpyctt` | [takuizum/flexpyctt](https://github.com/takuizum/flexpyctt) | 推定済みのモデルを使わない項目・テスト分析。NumPy・SciPy・pandas のみ |
| `flexpyequate` | [takuizum/flexpyequate](https://github.com/takuizum/flexpyequate) | 得点分布の等化。NumPy・SciPy・pandas のみ。他の 2 つとは独立 |

- **flexpyctt は JAX も flexpyirt も import しない。**CI で、どちらもインストールされていないことを確認する。
  乱数を使う関数は `rng`（シードまたは `numpy.random.Generator`）を受け取る。
- 推定済みのモデル（`FitResult`）が要る道具は flexpyirt に、データだけで済む道具はここに置く。
- 設計は [docs/DESIGN.ja.md](docs/DESIGN.ja.md) にある（各道具が何を計算するか、決めたこと、照合ケース V24、V25、
  V27〜V30、V46、V47、V58〜V71）。先にそこで決めてから、コードを書く。docstring の「DESIGN.md §…」はこの文書を指す。
  文書の中の「flexpyirt §…」は flexpyirt の設計文書を指す（これらの道具の計画と、JAX 版ポリコリックの実装が
  そこにある）。
- flexpyirt は非公開のヘルパーを 4 つ import している: `correlation._coerce_ordinal` と
  `dimensionality._observed_correlation`、`_eigenvalues`、`_descending_eigenvalues`。これらのシグネチャと挙動は
  公開 API と同じに扱う（`tests/test_package.py` がシグネチャを確認する）。

## ブランチ

| ブランチ | 役割 | 作成元 / マージ先 |
|---|---|---|
| `main` | リリース済みの状態だけ。直接 push しない | `develop` からのリリース PR だけを受け付ける |
| `develop` | 統合ブランチ。次のリリースに入るものを集める | `feature/*` と `fix/*` からの PR を受け付ける |
| `feature/<slug>` | 機能、ドキュメント、リファクタリングなど | `develop` から作り、`develop` へ PR |
| `fix/<issue番号>-<slug>` | バグ修正。**必ず issue に紐づける** | `develop` から作り、`develop` へ PR |

- `<slug>` に使えるのは小文字、数字、`.`、`_`、`-` だけ。
- fix ブランチの PR の説明には `Closes #<issue番号>` を書き、その issue は open でなければならない
  （`develop` はデフォルトブランチではないので、issue はマージ時ではなく**リリース時**にワークフローが閉じる）。
- これらは `PR rules` チェック（`scripts/check_pr.py`）がすべての PR で確認する。

## PR とレビュー

- すべての変更は PR で入れる。`main` と `develop` はルールセットで保護されていて、CI（`test (3.12/3.13)`）と
  `pr-rules` が通るまでマージできない。
- PR はリポジトリのオーナーがレビューしてからマージする（自動マージはしない）。
- 数値計算のコードを変えるときは、R（lavaan, psych, ltm, polycor, EFAtools, GPArotation, EFA.dimensions, sirt, difR, csemTools, betafunctions, mirt, deltaPlotR, blox, coda, Bayesrel, Rcsdp, ordinal, MASS, VGAM）との照合テストが通ること。参照値は
  `tests/reference/` にコミットしてあり、CI では R を実行しない。

## リリース

バージョンは **git タグ**（`vX.Y.Z`、hatch-vcs）から決まる。`pyproject.toml` にはバージョンを書かない。
リリースとはタグを付けることである。タグのない開発中のコミットは `0.1.1.dev3+g1a2b3c4` のようなバージョンになる。

1. `develop` から `main` へ PR を開く。**タイトルでバージョンの上げ方が決まる**:
   - `release(major): ...` / `release(minor): ...` / `release(patch): ...`
   - **マージコミット**でマージする（`main` のルールセットはマージコミットだけを許可している）。
2. マージすると `.github/workflows/release.yml` が動く:
   1. `plan` ジョブ: PR のタイトルと最新の `vX.Y.Z` タグから次のバージョンを計算する。
   2. `publish` ジョブ: **承認を待たずに動く**（`release` 環境。`main` からしかデプロイしない）。`main` に
      タグ `vX.Y.Z` を打ってビルドし（`uv build`）、GitHub Release を作成する（wheel / sdist 添付、
      リリースノート自動生成）。このリリースに含まれる fix PR が `Closes` していた issue を閉じる。
   3. `pypi` ジョブ: **`pypi` 環境の承認待ちになる**。オーナーが Actions 画面で承認すると、同じ wheel / sdist を
      PyPI に公開する（Trusted Publishing。API トークンは使わない）。
3. **最初のリリース**（`v*` タグがまだないとき）は、タイトルの指定にかかわらず **v0.1.0** になる。
4. 手動実行（`workflow_dispatch`）はドライランだけで、次のバージョンの計算とビルドをする。

バージョンは [Semantic Versioning](https://semver.org/) に従う。1.0.0 より前は、マイナーリリース（`0.X.0`）で
公開 API を変えてよく、パッチリリース（`0.x.Y`）では変えてはならない。flexpyirt は
`flexpyctt>=0.X,<0.(X+1)` を要求し、flexpyctt の公開名を再公開しているので、ここで互換性を壊す変更をするには
マイナーリリースと、それに合わせた flexpyirt のリリースが要る。

## セキュリティ（誰がリリースできるか）

- **`main` を更新できるのはリポジトリの管理者だけ**（ルールセット `main-release-gate`）。PR と CI の要件
  （ルールセット `main`）は管理者にも適用される。
- **`publish` ジョブは `release` 環境で動き**、この環境は `main` からしかデプロイしない。必須レビュアーは
  付けていない。リリース PR のマージが、タグを打つ判断である。
- **PyPI へのアップロードは Trusted Publishing**（OIDC）。PyPI のプロジェクト `flexpyctt` は、
  「リポジトリ `takuizum/flexpyctt`、ワークフロー `release.yml`、環境 `pypi`」という発行者だけを信頼するので、
  リポジトリに API トークンは置かない。`pypi` 環境はオーナーの承認を必要とする。PyPI に一度アップロードした
  バージョン番号は、削除しても再利用できない。
- ワークフローの `GITHUB_TOKEN` は既定で読み取り専用で、書き込むのは `publish` ジョブだけである。

## ローカル開発

Python 環境は `uv` だけで管理する（pip は使わない）。

```bash
uv sync --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

参照値を書き出す R スクリプトは `validation/r/` にある（リポジトリのルートから実行する。例:
`Rscript validation/r/m5_polychoric_reference.R`）。出力先は `tests/reference/` である。
`validation/simulation/` には DIMTEST のシミュレーション研究がある。

## 命名

名前は PEP 8 に従い、R ではなく Python として読めるものにする。`ruff` が `N` ルールを確認する。

- 公開名は略さず、同じ概念には API 全体で同じ名前を使う（`n_factors`、`n_categories`）。R の引数名を
  持ち込まず、R での名前は docstring に書く。
- `Literal` の選択肢は小文字の `snake_case`。定着した頭字語は大文字のままにする。
- 公開関数・クラスには型ヒントと NumPy スタイルの docstring を付ける。数式を実装した関数は、docstring に
  その式と出典を書く。

## API の規約

flexpyctt は、公開名を再公開している [flexpyirt](https://github.com/takuizum/flexpyirt) と、flexpydcm の
規約に合わせる。2 つが違うところは flexpyirt に合わせる（`digits` を取る `summary()` と、それとは別の 1 行の
`str()`。フィールドは `Attributes` 節に書く）。新しい関数はここに書いたとおりにし、すでに名前のあるものに 2 つ目の
綴りを足さない。

**関数**

- 関数名は計算するものの名詞にする（`polychoric`、`split_half`、`conditional_sem`）。データを変換する関数は
  素直な動詞にする（`score_responses`）。`compute_`、`calc_`、`get_` を前に付けない。人名で知られた方法は
  名前を略さない（`guttman_lambda`、`revelle_beta`、`mantel_haenszel`）。
- 最初の引数は位置引数で、`data`（回答者 x 項目。DataFrame または 2 次元配列。欠測は NaN）か
  `correlation`（相関行列または `PolychoricResult`）である。その後ろはすべてキーワード専用（`*`）にする。
  妥当な既定値がないキーワード専用引数は、既定値なしでよい（`group`、`focal`、`key`）。
- 複数の関数に共通する引数は、名前も意味も 1 つにする。

  | 引数 | 意味 |
  |---|---|
  | `missing` | どの回答者を使うか。`"pairwise"` または `"listwise"`。片方しか扱えない関数も、この引数を取る |
  | `rng` | `numpy.random.Generator` または整数のシード。`_validation.as_generator()` で生成器にする。結果が再現できるべき判断であるときは必須（既定値なし）、それ以外は既定で `None` |
  | `alpha` | 有意水準 |
  | `confidence_level`、`credible_level` | 信頼区間、信用区間の水準 |
  | `n_replications` | シミュレーションまたは再抽出するデータセットの数 |
  | `n_draws` | 事後標本の数 |
  | `max_iter`、`tol` | 反復の上限と収束基準 |
  | `method` | 推定量またはアルゴリズムの選択 |
  | `correlation`（選択肢として） | 相関の種類。`"pearson"`、`"polychoric"` など |
  | `items`、`anchor_items`、`group`、`focal`、`matching`、`purify`、`p_adjust` | DIF の関数の引数。新しい DIF の関数は `dif._prepare()` を通してこれらを受け取る |
  | `n_factors`、`max_factors` | 因子数とその上限 |

- 選択肢は `Literal` にし、モジュールレベルに `CapWords` の別名を置いて、その下に 1 行の文字列を書く
  （`MissingRule = Literal["pairwise", "listwise"]`）。別名はパッケージから公開しない。enum は使わず、方法を
  切り替える真偽値のフラグも作らない。
- 引数やデータが不正なときは、計算を始める前に `SpecificationError` を投げる。メッセージは引数名と値を示す
  完全な文にする（`f"alpha must be in (0, 1), got {alpha!r}."`。選択肢は
  `f"Unknown method={method!r}; use 'a' or 'b'."`）。誤解を招きうる結果（収束しない、境界解、平滑化した行列）
  には `flexpyctt.errors` の警告を `stacklevel=2` で出す。表の中の 1 つの量だけが定義できないときは NaN にし、
  どういうときかを docstring に書く。

**結果**

- 表を 2 つ以上返す関数は、`<Name>Result` という名前の frozen なデータクラスを返す。このクラスは
  `_result.ResultMixin` を継承し、`summary(*, digits=4) -> str` と 1 行の `str()` を持つ。大きなフィールドの
  あるクラスは、要約に出すものを `_summary_fields` に並べる。結果が表 1 つの関数は DataFrame を返す。
- 結果の主な DataFrame は `table` とする。共通するフィールドは同じ名前にする: `n_items`、`n_obs`、`converged`、
  `n_iter`、`method`、`n_factors`。フィールドから導く値はプロパティにする（`DIFResult.flagged_items`）。
  新しいフィールドは最後に足して既定値を付け、位置引数でクラスを作れるままにする。リリース済みのクラスに足す
  `n_items`・`n_obs` は `int | None = None` にする（`None` は「記録されていない」か「`n_obs` が与えられなかった」）。
  ほかのコードが組み立てるクラス（flexpyirt が作る `PolychoricResult`）には、フィールドではなくプロパティを足す。
- 列名は小文字の `snake_case` にする: `item`、`estimate`、`se`、`lower`、`upper`、`chi2`、`df`、`p`、`adj_p`、
  `flagged`。
- 結果に作図のメソッドは持たせない。

**リリース済みのものの改名**

- リリース済みの引数の改名はマイナーリリースで行い、古いキーワードは **1 マイナーバージョンの間**そのまま使える
  ようにする。関数に `@_validation.renamed_arguments(old="new")` を付けると、古いキーワードを新しい名前に渡し、
  `DeprecationWarning`（`stacklevel=2`。呼び出し側の行を指す）を出し、両方の名前が渡されたら `SpecificationError` を
  出す。シグネチャには現在の名前だけが出る。docstring では `Notes` の `.. deprecated:: 0.X` に、リファレンスでは
  「*非推奨*」で始まる行に古い名前を書く。古い名前は次のマイナーリリースで削除する。
- 結果クラスのフィールドを改名するときは、古い名前を同じ警告を出す読み取り専用のプロパティとして、同じ期間残す。
- テスト、README、ガイドは現在の名前だけを使う。`pyproject.toml` が、テストの中でこの警告をエラーにする。改名する
  PR は、リリースノートと flexpyirt のために、古い名前の一覧を本文に書く。

**docstring**

- NumPy スタイル、英語で、次の順に書く: 1 行の要約。何を計算するか（数式は `.. math::` と行内の `:math:`、
  出典は著者と年、同じものを計算する R の関数）。`Parameters`。`Returns`。`Raises`。`Warns`。`Notes`。
  `References`。
- 引数の行は `name : type, default X` または `name : type, optional` とし、選択肢は
  `{"a", "b"}, default "a"` と書く。共通する引数は、どこでも同じ言葉で説明する。
- 実行できる例は docstring ではなく `docs/guide.md` に書く。そこのコードはテストが実行する。

**モジュール**

- 公開モジュールは主題で名付ける（`correlation`、`dimensionality`、`item_analysis`、`reliability`、
  `measurement_error`、`dif`、`errors`）。数値計算のカーネルと共通のヘルパーは非公開の `_name.py` に置き、
  関数名に下線は付けない。どのモジュールにも docstring と `__all__` を書く。`flexpyctt/__init__.py` は
  公開名を 1 つずつ明示的に import し、並べ替えた `__all__` を 1 つ持つ。

**新しい公開関数に要るもの**: テストでの R との照合（`CLAUDE.md` の原則 1）。`docs/reference.md` の項目
（シグネチャのブロック、説明、引数の表、**戻り値**、**例外**、**警告**）と、結果クラスの項目。
`docs/features.md` の行。`docs/guide.md` での説明。これらすべてを英日の両方に。

## ドキュメント

どの文書にも英語版（`*.md`）と日本語版（`*.ja.md`）があり、内容は同じである。片方を変えたら両方を直す。
`README.md` / `README.ja.md` は PyPI のプロジェクトページにも表示されるので、リンクは絶対 URL にし、
開発に関する情報は書かない。

`docs/index.md`、`docs/guide.md`、`docs/features.md`、`docs/reference.md`（と、それぞれの `.ja.md`）が、英日のドキュメントサイト
（<https://takuizum.github.io/flexpyctt/>、日本語は `/ja/`。MkDocs、`mkdocs.yml`）になる。`main` からデプロイするので、
サイトはリリース済みの状態を表示する。

```bash
uv run --group docs mkdocs serve           # プレビュー
uv run --group docs mkdocs build --strict  # CI と同じ検査（リンクやアンカーが切れていると失敗する）
```

- サイトはパッケージの利用者向けで、各関数の使い方と結果の読み方を書く。設計文書の節番号、照合ケースの ID、
  開発の手順は書かない。`docs/DESIGN.md` は開発者向けの文書で、サイトからは除外している。サイトのページから
  相対リンクでリンクしない。
- サイトのページどうしのリンクは相対リンクにする。`docs/index.md` は README のリンクを相対リンクにしたもので、
  2 つの内容をそろえておく。
- `docs/index.md` と `docs/guide.md` の Python のブロックはテストで実行する（`tests/test_docs.py`）。英日でコードは
  同じでなければならない。`docs/reference.md` にはすべての公開名の項目が、`docs/features.md` にはすべての公開関数の
  行が要る。
- flexpyirt はこれらの関数を再公開し、自分のガイドとリファレンスでも説明している。関数の挙動や引数を変えたら、
  両方のサイトを直す。
