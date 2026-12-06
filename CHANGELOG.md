# Changelog

All notable user-facing changes to `ggml-ot` are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.10.0a2] — pre-release

Pre-release; install with `pip install --pre ggml-ot`.

### Added

- `gene.enrichment(..., sources=...)` restricts the g:Profiler data sources
  (e.g. `["GO:BP", "REAC", "WP"]`), and `max_gene_set_size` hides broad terms annotated
  to more genes than the given size (p-values are unchanged).

### Fixed

- **Results change:** `gene.top_ranked` lists genes from the largest to the smallest
  contribution (absolute and positive rankings were returned in ascending order). This
  changes `gene.enrichment(..., ordered=True)`, which previously queried g:Profiler with
  the weakest of the top-ranked genes first.

## [0.10.0a1] — pre-release

Pre-release; install with `pip install --pre ggml-ot`.

### Added

- **Dataset shortcuts**: `ggml_ot.data.breastcancer()`, `covid()`, `myocardial_infarction()`
  and `kidney_injury()` download and prepare the example datasets, with optional
  `n_top_genes` and `normalize`.
- `ggml_ot.settings.datadir` sets a global cache directory for dataset downloads.
- **AnnData layers**: `AnnData_TripletDataset(..., layer=...)` / `from_anndata(..., layer=...)`
  use `adata.layers[layer]` instead of `.X`. Mutually exclusive with `use_rep`.
- **GMM fitting** (`fit_gmm`):
  - cell-type-anchored fitting: pass an `adata.obs` column name as `k_comps` to fit one
    component per cell type (AnnData datasets only);
  - `covariance_type="lowrank"` fits a mixture of factor analyzers (`factor_rank`);
  - `covariance_type="adaptive"` (anchored mode only) uses full covariances where the
    data supports them and falls back to diagonal otherwise.
- **Benchmarking**:
  - `ggml_ot.benchmark.train_test_external` benchmarks a ground metric learned by an
    external method under the same splits and scores as `train_test`;
  - `train_test` / `test` accept a list of ground metrics, one per split;
  - `split_strategy` (`"auto"`, `"shuffle"`, `"stratified"`) for train/test splits;
  - `cluster_linkage` accepts a list of linkages, evaluated in a single run;
  - `knn_weights` for the k-NN classifier;
  - `"silhouette"` scoring metric;
  - per-split evaluation metadata in the results;
  - `tune(..., tie_break=...)` (`"first"`, `"reg"`, `"mi_reg"`, `"both"`) chooses among
    hyperparameter combinations that tie on the scoring metrics;
  - `ggml_ot.benchmark.SCORING_LOWER_IS_BETTER` exposes the direction of each metric.
- `settings.init_strategy="xavier"` (Xavier/Glorot uniform initialization of `map_A`).

### Changed

- **Breaking:** `settings.init_strategy="random"` now draws i.i.d. standard normal entries.
  It previously used Xavier uniform initialization; use `"xavier"` for the old behaviour.
- **Results change:** k-NN scoring now defaults to `knn_weights="distance"` (previously
  uniform weights). Set `knn_weights="uniform"` to reproduce earlier k-NN accuracies.
- Train/test splits default to `split_strategy="auto"`: stratified when class sizes allow,
  otherwise shuffled (previously always stratified, which errored on very small classes).
- The dataset payload stored in AnnData moved from `adata.uns["ggml_preprocessed"]` to
  `adata.uns["ggml_dataset"]`. Only relevant if you read this entry directly.
- Plotting: `emb` / `clustermap` default `cmap`, `method` and `title` are now chosen
  automatically (`None`); the split legend is titled "Split" instead of "Condition".
- Dependencies: `pot` is capped at `<0.9.7`, because POT 0.9.7 deprecates the `numThreads`
  argument that `ggml-ot` passes to `ot.emd2`.

### Fixed

- Exact Bures–Wasserstein distance during training (differentiable path).
- Train/test splits with complementary `train_size`/`test_size` now cover all samples.
- Lower memory use when subsetting datasets.
