# PLAN: Bow Valley run config and build/infer split

## 1. Problem & Why

Each script in `scripts/developer_scripts/bow_valley_inference_local/` (`00`..`04`) takes the
same run facts (AOI, window, archive and processing roots, grid mode/inset) again through its
own flags or YAML. A run means copying a `cube_*.yaml` + `inference_*.yaml` pair, which has
already produced stale headers, an `out_dir` restating `processing_root`, and a config whose
root no longer points at its cubes (`cube_mode_b.yaml`, hence `--cube-dir`). Separately, cube
building lives in two places: `03` exports one `window_end` per call, and `04`'s fused mode
re-implements a full-window build (same `export_cells_parallel`, same cache-policy handling)
before inferring.

## 2. Outcome & Success Criteria

- [ ] `03` is the only writer of cubes and sweeps every day of the run window in one call.
- [ ] `04` only reads cubes from disk (today's `--cubes-only` behaviour, now the sole mode);
  `--cubes-only`, `--cache-policy` and the driver's export path are gone.
- [ ] One YAML per run (`configs/bow_valley/runs/<run>.yaml`) holds every run fact once;
  `00`..`04` take `--run <file>` and read only their sections.
- [ ] No output path is restated: cube and FSC dirs derive from `processing_root`.
- [ ] Precedence is field defaults < env (`CUBE_`/`INFER_`/`LOCAL_`, `.env`) < run file < CLI
  flags. Every script runs with no run file (defaults + env); a run file holds only what
  differs; a CLI flag overrides one value without a new file.
- [ ] Re-running the `test_run` (2025-04-06..08) through `03` then `04` reproduces the
  existing cubes and daily FSC byte-for-byte (regression baseline).
- [ ] `docs/local_data_processing.md`, `data/BOW_VALLEY_DATA_LAYOUT.md` and
  `KNOWLEDGE.md` describe the new flow; the script-streamlining TODO is closed.
- [ ] Full test suite passes.

## 3. Constraints

- Cube bytes must not change (no adapter or cube-assembly edits; `CACHE_VERSION` untouched).
- Cache clearing stays parent-only; day-frontier pruning (`prune_before_day`) must still run
  once per day before that day's pool, now in `03`.
- `mode_b_inset_m` is load-bearing for matching cubes on disk; the run file that built the
  cubes must reproduce the same grid.
- Other consumers keep working: `fortress_mountain_basin/infer_aoi_cubes.py`
  (`InferenceSettings` + `configs/bow_valley/inference.yaml`), `inference/model.build_model`,
  `exporter.py`'s `CubeSettings()` fallback, viewer and spikes (`LocalPaths`).
- `00` and its CSV stay as is, `date` column and window flags included (see Decisions).
- Existing `configs/bow_valley/*.yaml` and `run_map.md` are left untouched: they record past
  runs and `fortress_mountain_basin/infer_aoi_cubes.py` still reads `inference.yaml`.
- pydantic-settings, Typer, structlog; no new dependencies.

## 4. Non-goals

- No fused build+infer convenience command (dropped; `03 && 04` is the replacement).
- No config inheritance or includes between run files.
- No change to `LocalPaths` / `LOCAL_*` for code outside these five scripts.
- No changes to the GEE/hybrid Fortress pipeline beyond keeping it working.
- No performance work (e.g. overlapping export with GPU inference).

## 5. Stages

| #   | Slug              | Goal                                                                     | Done when                                                                                                            | Depends on | Status |
| --- | ----------------- | ------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- | ---------- | ------ |
| 01  | split-build-infer | `03` sweeps the window; `04` is cubes-only; driver drops its export path | `test_run` cubes + FSC byte-identical via `03` then `04`; suite green                                                | -          | active |
| 02  | run-config        | One run YAML with sections read by `00`..`04`                            | Scripts take `--run`; precedence per §2 is tested; one new `runs/test_run.yaml` reproduces the baseline; suite green | 01         | later  |

### Stage 01 detail

- `03 export`: replace single `--window-end` with a loop over the config window (keep an
  option to restrict to a date list or range for partial rebuilds). Per day: `prune_before_day`
  in the parent, then `export_cells_parallel`. Cache policy resolved once, before the loop.
- `04`: always `PrebuiltCubeSource`; keep `--dates/--dates-file`, the incomplete-day
  pre-flight and `missing_cubes.txt`. Remove `--cubes-only`, `--cache-policy`,
  `LocalSourceExporter` construction.
- `InferenceGridDriver`: drop `_pre_export_day`, the cache prune and `export_workers`;
  `InferenceSettings.export_workers` moves to the cube side (stage 02 places it in the run
  file).
- Tests: move/adapt driver tests that exercised fused export; add a test that `03` prunes
  once per day before export.
- Also fixed here (pre-existing, user decision): atomic cube writes (`.partial/` + rename) and
  `prune_before_day` rescanning the cache dir so it fires mid-run. Details in
  `01-split-build-infer/DESIGN.md`.

## 6. Stage Contracts

### 01 → 02

- **01 provides:** `03` CLI that builds cubes for a window from `CubeSettings`; `04` CLI that
  infers from `CubeSettings.cubes_dir` (or `--cube-dir`) + `InferenceSettings`; driver with no
  export responsibility.
- **02 requires of 01:** every run fact `03`/`04` read comes from `CubeSettings` or
  `InferenceSettings` fields (no new ad-hoc flags carrying run facts), so 02 can swap the
  loading without touching logic.
- **Frozen:** cube filenames, `cubes_dir`/`daily_fsc_dir` derivation from `processing_root`,
  cache policy semantics.
- **Open:** how the sections are modelled (nest existing settings classes vs. new section
  models), whether `--cube-dir` survives, which fields get CLI flags (only per-run facts,
  not every field), how CLI values reach pydantic (passed as init kwargs, the top source).

## 7. Parking Lot

- `run` subcommand chaining `03` and `04` if `03 && 04` proves annoying.
- Overlap CPU export of day D+1 with GPU inference of day D.
- Rename `03_export_bow_valley_cube.py` to `03_build_cubes.py` (ripples through docs).
- Stray out-of-window cube `PR_20250510_...` in `bow_valley_processing/cubes` (`run_map.md`).

## 8. Decisions & Learnings

- 2026-12-03: Drop fused build+infer. It wrote the same cubes to disk via the same
  `export_cells_parallel`, with no export/GPU overlap, so it bought only a single command.
- 2026-12-03: One run file with sections, not base + per-stage files: per-stage files keep
  the copy-a-set-of-files problem that caused the drift.
- 2026-12-03: `00` left as is. The `date` column was designed (archived `010-plan.md` §3) so
  the cells CSV doubles as a classic `scripts/export_for_inference.py` /
  `export_from_csv_utm` input. Used once: TASK-001 exported 5-10 sampled rows as the GEE
  parity patches (`tests/fixtures/gee_reference_patches/PR_<date>_<utm_x>_<utm_y>.tif`; UTM
  in the filename was tolerated, parity matches by row). The local pipeline never read it:
  `grid.load_cells` ignores it and the window comes from `CubeSettings`. Inference-grade GEE
  cubes need degree filenames, so the hybrid pipeline uses `build_cube_dataframe_for_gee_utm`.
  The committed `cube_cells.csv` carries 53 days vs `cube.yaml`'s 21, harmlessly.
- 2026-12-03: Stage 01 driver takes `cube_source: PrebuiltCubeSource | LocalSourceExporter`
  (no Protocol); `export_workers` moves to `CubeSettings`; regression is 04 over existing
  `test_run/cubes` plus a 200-cell 03 rebuild, both byte-compared.
- 2026-12-03: Cache prune never fired within a run (parent index was a startup snapshot;
  `full_run2.log`: 10 days, 0 prunes). Fixed in stage 01, along with non-atomic cube writes.
- 2026-12-03: Precedence becomes defaults < env < file < CLI (user decision). This inverts
  today's env-over-file order (`settings_customise_sources`). Breaks: `test_env_override` in
  `tests/test_local_sources/test_cube_settings.py` (asserts env beats YAML), and
  `docs/hybrid_inference_pipeline.md:60`, which tells users to override the YAML checkpoint
  with `INFER_CHECKPOINT`; that would be silently ignored. Stage 02 updates both (doc points
  to a CLI flag or a run file instead).
- (to confirm) `01`/`02` (clip + audit) read `paths` from a run file even though the clipped
  archive is shared across runs.
