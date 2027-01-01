# Contributing

English | [日本語](CONTRIBUTING.ja.md)

flexpyctt is one of three related packages, each in its own repository with its own version:

| Package | Repository | Contents |
|---|---|---|
| `flexpyirt` | [takuizum/flexpyirt](https://github.com/takuizum/flexpyirt) | Estimation of IRT models and everything that uses a fitted model. Depends on JAX and on flexpyctt |
| `flexpyctt` | [takuizum/flexpyctt](https://github.com/takuizum/flexpyctt) | Item and test analysis that needs no fitted model. NumPy, SciPy and pandas only |
| `flexpyequate` | [takuizum/flexpyequate](https://github.com/takuizum/flexpyequate) | Equating of score distributions. NumPy, SciPy and pandas only; independent of the other two |

- **flexpyctt never imports JAX or flexpyirt.** CI checks that neither is installed. Functions
  that draw random numbers take `rng` (a seed or `numpy.random.Generator`).
- A tool that needs a fitted model (`FitResult`) belongs in flexpyirt; one that needs only data
  belongs here.
- The design is in [docs/DESIGN.md](docs/DESIGN.md): what each tool computes, the decisions and
  the validation cases (V24, V25, V27–V30, V46, V47, V58–V71). Decide there first, then write the code.
  "DESIGN.md §…" in a docstring refers to it; "flexpyirt §…" inside it refers to flexpyirt's
  design document, where the plan for these tools and the JAX polychoric implementation are.
- flexpyirt imports four private helpers: `correlation._coerce_ordinal` and
  `dimensionality._observed_correlation`, `_eigenvalues`, `_descending_eigenvalues`. Treat their
  signatures and behaviour as public (`tests/test_package.py` checks the signatures).

## Branches

| Branch | Role | Created from / merged into |
|---|---|---|
| `main` | Released states only. No direct pushes | Accepts release PRs from `develop` only |
| `develop` | Integration branch; collects what goes into the next release | Accepts PRs from `feature/*` and `fix/*` |
| `feature/<slug>` | Features, documentation, refactoring and so on | From `develop`, PR into `develop` |
| `fix/<issue number>-<slug>` | Bug fixes. **Always tied to an issue** | From `develop`, PR into `develop` |

- `<slug>` uses lowercase letters, digits, `.`, `_` and `-` only.
- A fix branch's PR description contains `Closes #<issue number>`, and the issue must be open.
  (`develop` is not the default branch, so the workflow closes the issue **at release time**, not at
  merge time.)
- The `PR rules` check (`scripts/check_pr.py`) enforces these on every PR.

## PRs and reviews

- Every change goes in through a PR. `main` and `develop` are protected by rulesets and cannot be
  merged into until CI (`test (3.12/3.13)`) and `pr-rules` pass.
- The repository owner reviews PRs before merging them (no automatic merging).
- Changes to numerical code must pass the agreement tests against R (lavaan, psych, ltm, polycor, EFAtools, GPArotation, EFA.dimensions, sirt, difR, csemTools, betafunctions, mirt, deltaPlotR, blox, coda, Bayesrel, Rcsdp, ordinal, MASS, VGAM). The
  reference values are committed in `tests/reference/`; CI does not run R.

## Releases

The version comes from **git tags** (`vX.Y.Z`, via hatch-vcs). `pyproject.toml` holds no version;
releasing means tagging. Untagged development commits get versions like `0.1.1.dev3+g1a2b3c4`.

1. Open a PR from `develop` into `main`. **Its title decides the version bump**:
   - `release(major): ...` / `release(minor): ...` / `release(patch): ...`
   - Merge it with a **merge commit** (the `main` ruleset allows merge commits only).
2. The merge runs `.github/workflows/release.yml`:
   1. `plan` job: computes the next version from the PR title and the latest `vX.Y.Z` tag.
   2. `publish` job: runs **without waiting for approval** (`release` environment, which deploys
      from `main` only). It tags `main` with `vX.Y.Z`, builds (`uv build`) and creates a GitHub
      Release (wheel and sdist attached, release notes generated). It then closes the issues
      that fix PRs in this release `Closes`d.
   3. `pypi` job: **waits for approval in the `pypi` environment**. Once the owner approves it on
      the Actions page, it publishes the same wheel and sdist to PyPI (Trusted Publishing; no
      API token).
3. **The first release** (no `v*` tag yet) is **v0.1.0**, whatever bump the title asks for.
4. Manual runs (`workflow_dispatch`) are dry runs only: they compute the next version and build.

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0.0, a minor release
(`0.X.0`) may change the public API and a patch release (`0.x.Y`) must not: flexpyirt requires `flexpyctt>=0.X,<0.(X+1)` and re-exports flexpyctt's public names,
so a breaking change here needs a minor release and a matching flexpyirt release.

## Security (who can release)

- **Only repository admins can update `main`** (ruleset `main-release-gate`). The PR and CI
  requirements (ruleset `main`) apply to admins too.
- **The `publish` job runs in the `release` environment**, which deploys from `main` only and
  has no required reviewer: merging the release PR is the decision to tag.
- **PyPI uploads use Trusted Publishing** (OIDC). The PyPI project `flexpyctt` trusts only the
  publisher "repository `takuizum/flexpyctt`, workflow `release.yml`, environment `pypi`", so no API
  token lives in the repository. The `pypi` environment needs the owner's approval. A version
  number uploaded to PyPI can never be reused, even after deleting it.
- Workflow `GITHUB_TOKEN`s are read-only by default; only the `publish` job writes.

## Local development

Manage Python environments with `uv` only (no pip).

```bash
uv sync --dev
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

The R scripts that write the reference values are in `validation/r/` (run them from the
repository root, e.g. `Rscript validation/r/m5_polychoric_reference.R`); they write to
`tests/reference/`. `validation/simulation/` holds the simulation study of DIMTEST.

## Naming

Names follow PEP 8 and read as Python, not as R. `ruff` checks the `N` rules.

- Spell public names out, and use one name for one concept across the API (`n_factors`,
  `n_categories`). Do not copy R argument names; mention the R name in the docstring.
- `Literal` string options are lowercase `snake_case`. Established acronyms stay upper case.
- Public functions and classes have type hints and NumPy-style docstrings; a function that
  implements a formula gives the formula and its source in the docstring.

## API conventions

flexpyctt follows the conventions of [flexpyirt](https://github.com/takuizum/flexpyirt), which
re-exports its names, and of flexpydcm. Where those two differ, flexpyirt's way is used (a
`summary()` that takes `digits` and a separate one-line `str()`; fields documented in an
`Attributes` section). A new function follows what is written here; do not add a second spelling
of something that has a name already.

**Functions**

- A function is named after what it computes, as a noun (`polychoric`, `split_half`,
  `conditional_sem`), or with a plain verb when it transforms data (`score_responses`). No
  `compute_`, `calc_` or `get_` prefix. A method known by its author keeps the whole name
  (`guttman_lambda`, `revelle_beta`, `mantel_haenszel`).
- The first argument is positional: `data` (respondents x items; a DataFrame or a 2-D array, NaN
  for a missing response) or `correlation` (a correlation matrix or a `PolychoricResult`).
  Everything after it is keyword-only (`*`). A keyword-only argument without a default is fine
  when there is no sensible default (`group`, `focal`, `key`).
- Arguments that several functions share have one name and one meaning:

  | Argument | Meaning |
  |---|---|
  | `missing` | Which respondents are used: `"pairwise"` or `"listwise"`. A function that supports one rule only still takes the argument |
  | `rng` | A `numpy.random.Generator` or an integer seed, turned into a generator by `_validation.as_generator()`. Required (no default) when the result is a decision that should be reproducible, otherwise `None` by default |
  | `alpha` | A significance level |
  | `confidence_level`, `credible_level` | The level of a confidence or credible interval |
  | `n_replications` | The number of simulated or resampled data sets |
  | `n_draws` | The number of posterior draws |
  | `max_iter`, `tol` | The iteration limit and the convergence criterion |
  | `method` | The choice of estimator or algorithm |
  | `correlation` (as an option) | The kind of correlation: `"pearson"`, `"polychoric"`, ... |
  | `items`, `anchor_items`, `group`, `focal`, `matching`, `purify`, `p_adjust` | The DIF functions' arguments; a new DIF function takes them through `dif._prepare()` |
  | `n_factors`, `max_factors` | A number of factors and its upper limit |

- A choice is a `Literal` with a module-level alias in `CapWords` and a one-line string under it
  (`MissingRule = Literal["pairwise", "listwise"]`). The aliases are not exported from the
  package. No enums and no boolean flags that select between methods.
- Invalid arguments and data raise `SpecificationError` before anything is computed, in a full
  sentence that names the argument and shows the value (`f"alpha must be in (0, 1), got
  {alpha!r}."`; for a choice, `f"Unknown method={method!r}; use 'a' or 'b'."`). Results that may
  mislead (no convergence, a boundary solution, a smoothed matrix) give a warning from
  `flexpyctt.errors` with `stacklevel=2`. A single undefined quantity in a table is NaN, and the
  docstring says when.

**Results**

- A function that returns more than one table returns a frozen dataclass named `<Name>Result` that
  inherits `_result.ResultMixin`, which gives `summary(*, digits=4) -> str` and a one-line
  `str()`. A class with large fields lists what the summary prints in `_summary_fields`. A
  function whose result is one table returns the DataFrame.
- The main DataFrame of a result is `table`. Shared fields keep their names: `n_items`, `n_obs`,
  `converged`, `n_iter`, `method`, `n_factors`. Values derived from the fields are properties
  (`DIFResult.flagged_items`). New fields go last and have a default, so that the class can still
  be built positionally. `n_items` / `n_obs` added to a released class are `int | None = None`
  (`None`: not recorded, or `n_obs` was not given); a class that other code builds
  (`PolychoricResult`, which flexpyirt constructs) gets a property instead.
- Columns are lowercase `snake_case`: `item`, `estimate`, `se`, `lower`, `upper`, `chi2`, `df`,
  `p`, `adj_p`, `flagged`.
- Results have no plotting methods.

**Renaming something released**

- A released argument is renamed in a minor release, and the former keyword keeps working for
  **one minor version**: `@_validation.renamed_arguments(old="new")` on the function forwards it
  with a `DeprecationWarning` (`stacklevel=2`, so it points at the caller) and raises
  `SpecificationError` when both names are passed. The signature shows the current name only;
  the docstring describes the former one under `.. deprecated:: 0.X` in `Notes`, and the
  reference in a line that starts with *Deprecated*. The former name is removed in the next
  minor release.
- A renamed field of a result class keeps the former name as a read-only property that emits the
  same warning, for the same time.
- The tests, the README and the guide use the current names only: `pyproject.toml` turns these
  warnings into errors in the test suite. The PR that renames lists the former names in its
  body, for the release notes and for flexpyirt.

**Docstrings**

- NumPy style, in English, in this order: a one-line summary; what is computed, with the formula
  (`.. math::`, inline `:math:`) and the source as author and year, and the R function that
  computes the same thing; `Parameters`; `Returns`; `Raises`; `Warns`; `Notes`; `References`.
- A parameter line reads `name : type, default X` or `name : type, optional`; choices are written
  `{"a", "b"}, default "a"`. Shared arguments are described in the same words everywhere.
- Runnable examples are in `docs/guide.md`, where the tests run them, not in docstrings.

**Modules**

- Public modules are named by topic (`correlation`, `dimensionality`, `item_analysis`,
  `reliability`, `measurement_error`, `dif`, `errors`); numerical kernels and shared helpers are
  private `_name.py` modules with plain function names. Every module has a docstring and
  `__all__`. `flexpyctt/__init__.py` imports each public name explicitly and keeps one sorted
  `__all__`.

**What a new public function needs**: the R comparison in the tests (principle 1 of `CLAUDE.md`);
an entry in `docs/reference.md` (signature block, description, argument table, **Returns**,
**Raises**, **Warns**) and one for its result class; a row in `docs/features.md`; a place in
`docs/guide.md`; all of these in both languages.

## Documentation

Every document exists in English (`*.md`) and Japanese (`*.ja.md`) with the same content. Update
both when you change one. `README.md` / `README.ja.md` are also shown on the PyPI project page, so
their links are absolute and they hold no development information.

`docs/index.md`, `docs/guide.md`, `docs/features.md` and `docs/reference.md` (with their `.ja.md`
versions) make up the
bilingual documentation site (<https://takuizum.github.io/flexpyctt/>, Japanese under `/ja/`;
MkDocs, `mkdocs.yml`). It is deployed from `main`, so it shows the released state.

```bash
uv run --group docs mkdocs serve           # preview
uv run --group docs mkdocs build --strict  # the CI check (fails on broken links and anchors)
```

- The site is for package users: how to use each function and how to read its result. No
  design section numbers, validation case IDs or development steps. `docs/DESIGN.md` is the
  developer's document and is excluded from the site, so site pages must not link to it with a
  relative link.
- Links between site pages are relative. `docs/index.md` is the README with relative links: keep
  the two in step.
- Python blocks in `docs/index.md` and `docs/guide.md` run in the tests (`tests/test_docs.py`), and
  the two languages must have the same code. `docs/reference.md` needs an entry for every public
  name, and `docs/features.md` a row for every public function.
- flexpyirt re-exports these functions and documents them in its own guide and reference too. When
  a function's behaviour or arguments change, update both sites.
