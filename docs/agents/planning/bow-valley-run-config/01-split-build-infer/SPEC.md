# SPEC: Stage 01, split build and infer

## 1. Overview

- **Goal:** `03` is the only cube writer and sweeps a list of days; `04` only infers from cubes
  on disk. Cube writes become atomic and the cache prune fires within a run.
- **Problem Statement:** Cube building is duplicated between `03` and `04`'s fused mode, `03`
  cannot sweep a window, a killed export leaves a truncated cube that `04` accepts, and the
  cache prune never fires mid-run so the cache grows for the whole run.

## 2. Requirements

### Functional Requirements

- [ ] FR-1: `parallel_export.export_days(cells, days, out_dir, archive_root, workers, placeholder, verify_s1_cache, cube_cache_dir, cache_max_entries) -> list[Path]` exports
  every `(cell, day)` cube, days in ascending order, one `export_cells_parallel` call per day.
- [ ] FR-2: When `cube_cache_dir` is set, `export_days` builds one parent `CubeCache` and calls
  `prune_before_day(day, window_days=CACHE_WINDOW_DAYS)` before each day's export. With no
  cache dir it never constructs a cache.
- [ ] FR-3: `CACHE_WINDOW_DAYS` lives in `parallel_export.py`; `driver.py` no longer defines it.
- [ ] FR-4: `CubeCache.prune_before_day` rebuilds its index from disk (`_scan_existing`)
  before the cap check, so entries written by other processes count toward the cap and can
  be pruned.
- [ ] FR-5: `LocalSourceExporter.export` writes to `out_dir/.partial/<name>` and moves it onto
  `out_dir/<name>` with `os.replace` only after the dataset is closed. Returned path and file
  bytes are unchanged.
- [ ] FR-6: `windows.parse_days(dates: str | None, dates_file: Path | None) -> list[date] | None`
  returns sorted unique days from a comma list or a file (`#` comments and blank lines
  ignored), `None` when both are `None`, and raises `ValueError` when both are given, a token
  is not ISO `YYYY-MM-DD`, the file is missing, or the result is empty.
- [ ] FR-7: `InferenceGridDriver.__init__` takes `cube_source: PrebuiltCubeSource | LocalSourceExporter` instead of `exporter`; `export_workers`, `_pre_export_day`,
  `_tif_for_cell` and the prune in `run()` are removed. Each cube path comes from
  `cube_source.export(cell=..., window_end=day)`.
- [ ] FR-8: `03 export` takes `--dates` / `--dates-file` (via `parse_days`) and falls back to
  `inference_days(window_start, window_end)` from `CubeSettings`; `--window-end` is removed.
  It resolves the cache policy once, then calls `export_days`. Workers come from
  `CubeSettings.export_workers`, overridden by `--workers`.
- [ ] FR-9: `04` always reads through `PrebuiltCubeSource(cube_dir or CubeSettings.cubes_dir)`,
  keeps the incomplete-day pre-flight and `missing_cubes.txt`, and has no `--cubes-only` or
  `--cache-policy`. `--cube-dir`, `--dates`, `--dates-file`, `--read-workers`, `--limit` stay.
  `parse_days` errors surface as `typer.BadParameter`.
- [ ] FR-10: `export_workers` is a `CubeSettings` field (default 8, `> 0`) and is removed from
  `InferenceSettings`. Old YAMLs that still set it under inference keep loading.

### Non-Functional Requirements

- **Performance:** No change to per-cube export cost. The prune rescan adds one directory walk
  per day; at ~2M entries that is expected in minutes against hours of export per day.
- **Correctness:** Cube and daily FSC bytes are identical to the `test_run` baseline.
- **Security:** No new surface; local paths only.

## 3. Technical Constraints & Assumptions

- No adapter, cube-assembly or `CACHE_VERSION` change. Cache clearing stays parent-only.
- `.partial/` sits inside `out_dir`, so `os.replace` stays on one filesystem (atomic).
- The rasterio write already passes `driver="GTiff"`, so the temp path's location does not
  change the format.
- Old `configs/bow_valley/*.yaml` stay untouched and loadable (`extra="ignore"`).
- `04`'s date parsing and `_complete_days` have no tests today; the `parse_days` tests are new,
  not moved.

## 4. Acceptance Criteria

- [ ] AC-1: Given 2 cells and 3 days with `placeholder=True`, `export_days` writes 6 cubes, and
  `InferenceGridDriver` over `PrebuiltCubeSource` of that dir writes 3 COGs.
- [ ] AC-2: Given days passed out of order, `export_days` calls `prune_before_day` once per day
  in ascending order, each before that day's `export_cells_parallel` call.
- [ ] AC-3: Given `cube_cache_dir=None`, `export_days` never constructs a `CubeCache`.
- [ ] AC-4: Given a cache dir and cap, `export_cells_parallel` receives that root and cap for
  every day.
- [ ] AC-5: Given cache A built on an empty root and entries then written by cache B on the
  same root past the cap, `A.prune_before_day` removes B's dead entries and keeps live ones.
- [ ] AC-6: After a successful export, the final tif exists and opens, and `.partial/` holds no
  file for it.
- [ ] AC-7: Given a write that raises after the dataset is opened, no file exists at the final
  `PR_*.tif` path.
- [ ] AC-8: Given a re-export over a leftover `.partial/<name>`, the export succeeds and the
  final tif is the new one.
- [ ] AC-9: `parse_days` returns sorted unique days for a comma list with duplicates, reads a
  file skipping comments and blanks, returns `None` when both inputs are `None`, and raises
  `ValueError` for both inputs, a non-ISO token, a missing file, and an empty result.
- [ ] AC-10: `InferenceGridDriver` has no `export_workers` parameter and no `_pre_export_day`
  attribute; `driver.py` does not import `export_cells_parallel`.
- [ ] AC-11: `03 export --dates X --dates-file Y` exits non-zero with a "not both" message.
- [ ] AC-12: `03 export` with no date flags exports every day of the config window
  (`export_days` called with `inference_days(window_start, window_end)`).
- [ ] AC-13: `04 --cubes-only` and `04 --cache-policy reuse` are rejected as unknown options.
- [ ] AC-14: `04` with no complete requested day exits non-zero and writes `missing_cubes.txt`.
- [ ] AC-15: `CubeSettings` loads `export_workers` from YAML and defaults to 8;
  `InferenceSettings.from_yaml(configs/bow_valley/inference_full_run.yaml)` still loads.
- [ ] AC-16: Regression: `04` over `data/bow_valley_fast_processing/test_run/cubes` into a scratch
  `out_dir` writes 3 COGs byte-identical to `test_run/daily_fsc/`.
- [ ] AC-17: Regression: `03 --limit 200` for 2025-04-06..08 into a scratch `processing_root`
  writes 600 cubes byte-identical to the same names in `test_run/cubes`.
- [ ] AC-18: Full test suite passes.

## 5. Dependencies

- `parallel_export.export_cells_parallel`, `cube_cache.CubeCache`, `cube_cache_cli .resolve_cache_policy`, `inference.prebuilt.PrebuiltCubeSource`, `inference.windows .inference_days`, `settings.CubeSettings` / `InferenceSettings`.
- Real-data regression needs `data/bow_valley_fast_processing/test_run/`, the clipped archive
  in `cube_test_run.yaml`, the checkpoint, and the GPU.

## 6. Out of Scope

- Run file, precedence change, CLI overrides beyond `--workers` (stage 02).
- Skip-existing / resume in `03`.
- Overlapping export with inference.
- Changes to `00`, `01`, `02` or the Fortress scripts.

## 7. Verification Plan

Ordered to match DESIGN §4.

01. **Tracer (Red first):** `test_export_days_then_infer_from_disk` in
    `tests/test_local_sources/test_inference_driver.py` (reuses its encoder and cell helpers)
    (AC-1).
02. **`export_days`:** `test_export_days_prunes_ascending_before_each_day` (AC-2),
    `test_export_days_without_cache_dir_builds_no_cache` (AC-3),
    `test_export_days_forwards_cache_root_and_cap` (AC-4); delete the driver's prune and
    pre-export tests (`test_driver_prunes_cache_once_per_ascending_day`,
    `test_driver_without_cache_does_not_prune`, `test_driver_forwards_cube_cache_to_parallel_export`).
03. **Driver strip:** `test_driver_has_no_export_path` (AC-10); remaining driver tests and
    `test_directory_contract.py` pass with `cube_source=`.
04. **`parse_days`:** parametrized cases in `test_inference_driver.py` next to the
    `inference_days` tests (AC-9).
05. **Settings:** extend `test_cube_settings.py` (AC-15).
06. **`03`:** `CliRunner` tests via `importlib`, as `test_clean_cache_cli.py` does, with
    `export_days` monkeypatched (AC-11, AC-12).
07. **`04`:** `CliRunner` tests with `build_model` monkeypatched (AC-13, AC-14).
08. **Atomic write:** placeholder-exporter tests in `test_parallel_export.py`; AC-7 by
    monkeypatching the dataset `write` to raise (AC-6, AC-7, AC-8).
09. **Prune rescan:** two-instance test in `test_cube_cache.py` (AC-5).
10. **Docs:** reviewed by hand (no AC).
11. **Regression:** manual, commands and results recorded in the stage's task log (AC-16,
    AC-17); then `uv run pytest` (AC-18).
