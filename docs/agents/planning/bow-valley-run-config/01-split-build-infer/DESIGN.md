# DESIGN: Stage 01, split build and infer

## 1. 🎯 Scope & Context

Cubes are built in two places: `03_export_bow_valley_cube.py export` builds one `window_end`
per call, and `04_infer_bow_valley_daily_fsc.py` (without `--cubes-only`) builds a full window
through `InferenceGridDriver._pre_export_day` before inferring. Both call
`export_cells_parallel`, both resolve the cache policy, and the day-frontier cache prune lives
only in the driver. Constraints: cube and FSC bytes must not change, cache clearing stays
parent-only, and stage 02 must be able to swap config loading without touching this logic
(PLAN §6).

## 2. 🧠 Architectural Approach (Trade-offs & Strategy)

```diff
 src/snow_galileo/data/local_sources/
   parallel_export.py
+    CACHE_WINDOW_DAYS                    # moved from inference/driver.py
+    export_days(...)                     # day loop: prune, then export_cells_parallel
   exporter.py
~    LocalSourceExporter.export           # atomic write: tmp file + rename
   cube_cache.py
~    CubeCache.prune_before_day           # rescan disk before the cap check
   settings.py
~    CubeSettings.export_workers          # moved from InferenceSettings
-    InferenceSettings.export_workers
 src/snow_galileo/inference/
   windows.py
+    parse_days(dates, dates_file)        # moved from 04's _resolve_days, raises ValueError
   driver.py
-    _pre_export_day, prune in run(), export_workers, CACHE_WINDOW_DAYS
~    exporter: -> cube_source: PrebuiltCubeSource | LocalSourceExporter
 scripts/.../bow_valley_inference_local/
~  03_export_bow_valley_cube.py           # --window-end -> --dates/--dates-file; calls export_days
~  04_infer_bow_valley_daily_fsc.py       # always PrebuiltCubeSource; -cubes-only, -cache-policy
```

```diff
 03 export
   resolve_cache_policy(root)                       # once, parent
+  days = parse_days(...) or inference_days(window)
+  export_days(cells, days, ...)
+    cache = CubeCache(root, max_entries)           # parent instance, prune only
+    for day in sorted(days):
+      cache.prune_before_day(day, CACHE_WINDOW_DAYS)
+      export_cells_parallel(cells, day, ...)
 04 main
-  LocalSourceExporter(...) or PrebuiltCubeSource(...)
+  PrebuiltCubeSource(cube_dir)
   _complete_days(...)                              # incomplete days skipped whole
   InferenceGridDriver(cube_source, model, grid, days, ...).run()
-    prune_before_day; _pre_export_day -> export_cells_parallel
     _run_batch: cube_source.export(cell, day) -> masked_output_for_tif -> model
```

- **Pattern: single producer, single consumer, joined by files.** `03` is the only cube writer,
  `04` the only reader; the cube directory plus `build_cube_filename` is the contract. Single
  responsibility: the driver stops owning export, workers and cache.
- **Day loop in the package, not the script** (KNOWLEDGE convention: CLIs are thin). It is
  testable without Typer and keeps prune-before-export ordering in one place.
- **Driver input typed as a union, no Protocol.** Production passes `PrebuiltCubeSource`;
  tests keep passing a placeholder `LocalSourceExporter`, which builds on the fly. Renaming
  `exporter` to `cube_source` makes the param stop claiming it exports.
  Stricter option, one line: accept only `PrebuiltCubeSource` and have tests pre-build with
  `export_days`; costs rewriting ~10 test call sites.
- **Rejected: keep fused mode as a thin wrapper over `export_days` + driver.** No disk saving
  (cubes are written either way) and no overlap of CPU export with GPU inference, so it only
  saves typing `03 && 04`. Overlap is in the PLAN Parking Lot.
- **Accepted trade-offs:** a fresh run is now two commands; `03 --window-end` is removed in
  favour of `--dates`/`--dates-file` (same parser as `04`); `export_workers` set in old
  `inference_*.yaml` files is silently ignored (`extra="ignore"`), so a rerun of an old pair
  uses `CubeSettings`' default 8 unless `--workers` is passed. Performance only, not bytes.

## 3. 🛡️ Verification & Failure Modes (FMEA)

**Test Strategy**

- **Tracer bullet (written first):** `export_days` with `placeholder=True` builds 2 cells x
  3 days into a tmp dir, then `InferenceGridDriver` over `PrebuiltCubeSource(tmp)` with the
  tiny untrained encoder writes 3 COGs. Proves the file contract end to end.
- **Unit, `export_days`:** prune is called once per day, before that day's export, in sorted
  day order (spy cache; moved from `test_inference_driver.py`); cache root/cap reach
  `export_cells_parallel` (moved from the driver's pre-export test).
- **Unit, prune rescan:** entries written by a second `CubeCache` instance on the same root
  (stands in for a pool worker) push the first instance over cap; its `prune_before_day`
  removes the dead ones. Red today.
- **Unit, atomic write:** a placeholder export leaves no file in `.partial/` and the final
  tif opens; a write that raises mid-way leaves no `PR_*.tif` at the final path.
- **Unit, `parse_days`:** moved `_resolve_days` cases (exclusive options, comments, dedupe,
  bad ISO, empty list) now raising `ValueError`.
- **CLI:** `03` rejects `--dates` with `--dates-file`; `04` no longer accepts `--cubes-only` /
  `--cache-policy`; `04` exits with a clear error when no requested day is complete.
- **Regression on real data (manual):** baseline is
  `data/bow_valley_fast_processing/test_run/` (65 955 cubes, 3 COGs).
  1. `04` over the existing `test_run/cubes` into a scratch `out_dir`: 3 COGs byte-identical
     to `test_run/daily_fsc/` (~1 h at ~20 cubes/s).
  2. `03 --limit 200` for 2025-04-06..08 into a scratch `processing_root`
     (`CUBE_PROCESSING_ROOT=...`): 600 cubes byte-identical to their baseline counterparts.
     Full rebuild of 65 955 cubes is not needed: same `export_cells_parallel` call per day.

**Known Risks**

- **Truncated cube accepted as complete (pre-existing, now more likely).**
  `LocalSourceExporter.export` writes straight to the final `PR_*.tif`. A `03` killed
  mid-write leaves a valid name with a truncated body; `04`'s pre-flight checks only
  existence, so it mosaics garbage or crashes in the loader. Splitting makes "kill 03, run 04"
  a normal path. Fix (in scope): write to `out_dir/.partial/<name>`, then `os.replace` onto
  the final path (same filesystem, atomic). A subdir, not a sibling suffix, so `PR_*.tif`
  globs never see a half-written file; a leftover from a killed run is overwritten on retry.
  Bytes unchanged.
- **Cache prune never fires within a run (pre-existing bug, found while answering a
  question).** The parent's `CubeCache._order` is the `.npz` scan taken at construction;
  pool workers write entries the parent never learns about, so `len(_order)` stays at the
  startup count and the `> max_entries` check never trips mid-run. Evidence,
  `full_run/scratch/`: `full_run2.log` ran 10 day pools with 0 prunes; each resume log pruned
  once, on its first day only (`full_run3_resume.log` removed 2 176 515 entries). The cache
  therefore grows for the whole run. Fix (in scope): `prune_before_day` rescans the cache
  dir (`_scan_existing`) before the cap check. Cost: one `rglob` + `stat` per day, ~2M files
  at Mode-B scale, against hours of export per day.
- **Prune order:** `prune_before_day` assumes ascending days. `export_days` sorts; an unsorted
  `--dates` list cannot evict a live entry.
- **Cache construction cost:** `CubeCache.__init__` scans every `.npz` (`rglob` + `stat`). The
  parent instance is built once per run; per-day worker construction is unchanged from fused
  mode, so no regression.
- **Writing into a baseline:** `03` overwrites cubes in `cubes_dir` (no skip-existing). The
  regression run must point `processing_root` at scratch; `inference_test_run.yaml` sets
  `out_dir` explicitly, so `04` needs `INFER_OUT_DIR` overridden too.
- **Security surface:** none new; local paths only.

## 4. 📋 Granular Implementation Steps

01. **Add tracer test**: placeholder `export_days` then driver over `PrebuiltCubeSource` (Red).
02. **Create `export_days`** in `parallel_export.py` with `CACHE_WINDOW_DAYS`; move prune and
    pre-export tests from the driver suite onto it.
03. **Strip the driver**: drop `_pre_export_day`, prune, `export_workers`; rename to
    `cube_source` with the union type; update driver tests and `test_directory_contract.py`.
04. **Move `_resolve_days`** to `windows.parse_days` (`ValueError`); 04 wraps it in
    `typer.BadParameter`.
05. **Rewire `03`**: `--dates`/`--dates-file` replace `--window-end`; call `export_days`;
    `export_workers` from `CubeSettings`, `--workers` overrides.
06. **Rewire `04`**: always `PrebuiltCubeSource`; remove `--cubes-only`, `--cache-policy`,
    exporter construction; update module docstring.
07. **Move `export_workers`** from `InferenceSettings` to `CubeSettings`; update settings tests.
08. **Make cube writes atomic** in `LocalSourceExporter.export`.
09. **Fix prune**: rescan in `CubeCache.prune_before_day` before the cap check.
10. **Update docs**: `docs/local_data_processing.md` (`--window-end`, `export_workers`,
    fused-mode text), `KNOWLEDGE.md` TASK-015 bullet, `prebuilt.py` docstring.
11. **Run the regression** (Section 3) and the full suite.

## 5. ⏭️ Next Step

> Shall I proceed to Phase 2: SPEC creation?
