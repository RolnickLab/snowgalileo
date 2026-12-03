# PLAN: Generalize the grid CRS beyond UTM 11N

Research and code inventory: [RESEARCH.md](RESEARCH.md).

## 1. Problem & Why

The hybrid pipeline (`build_aoi_cubes_gee_url.py` builds GEE cubes, `infer_aoi_cubes.py` infers
and mosaics them) cannot run outside UTM 11N without editing code. The grid builder and the
output writers are welded to `EPSG:32611` through module constants (`grid.GRID_MATH_CRS`,
`base.CELL_TARGET_CRS`).

Two silent failure paths make this worse:

- The exporter and the mosaic label their output with the constant rather than `cell.crs`.
  Generalizing the grid alone would write correctly placed pixels labelled with the wrong CRS.
- Cube consumers never check the CRS of the cubes they read against the grid.

## 2. Outcome & Success Criteria

Two plan phases (not the planning workflow's design/spec/tasks phases):

- **Plan phase 1 (stages 01-02):** the hybrid pipeline takes the CRS as input and works in any
  projected metre CRS. The local pipeline (`00`-`05`) only adapts to the new signatures and stays
  on `EPSG:32611`.
- **Plan phase 2 (stages 03-05):** the local pipeline runs in any projected metre CRS too.

### Plan phase 1

- [x] Hybrid: `build_aoi_cubes_gee_url.py` takes a required `--cell-crs`; mode B tiles in it and
  the cube CSV `crs` column carries it.
- [x] Hybrid: `infer_aoi_cubes.py` reads the single CRS from the cube CSV, rejects a CSV mixing
  CRSs, and builds its grid and mosaic in that CRS: `_build_grid` passes it to
  `GridCell.from_utm_bounds`, and `DailyMosaicWriter` takes it from the cells (stage 01).
- [x] Mosaic and viewer: no code change in 02. Stage 01 already replaced the hardcoded
  `crs=CELL_TARGET_CRS` in `mosaic.write_day` with the grid's `cell.crs`; the viewer reads each
  file's own CRS. Docstrings that state EPSG:32611 as fact on the hybrid path are corrected
  (`mosaic.py`, `viewer/outputs.py`, `viewer/renderers.py`, `_loader_bridge.py`).
- [x] A geographic or non-metre CRS is rejected at both hybrid entry points.
- [x] The CRS is normalized once at entry (`EPSG:<code>`), so the CSV `crs`
  column, the GEE cube filenames and `GridCell.crs` all use one spelling.
- [x] `GRID_MATH_CRS` and `CELL_TARGET_CRS` are deleted. `GridCell.from_utm_bounds` takes `crs`
  as a required argument.
- [x] Exported cube tifs and daily mosaics carry `cell.crs`; the mosaic writer rejects a mixed-CRS
  grid.
- [x] `infer_aoi_cubes.py` and 04 `--cubes-only` check each cube's CRS against `cell.crs` and fail
  loudly on a mismatch.
- [x] Local pipeline, light wiring only:
  - `03`/`04` pass `CubeSettings.cell_crs` (default stays `EPSG:32611`) to `build_grid`;
  - mode A raises unless the CRS is `EPSG:32611`, as `load_cells` does today.
- [x] `build_aoi_cubes_gee_url.py` warns and asks to confirm before any GEE call when the AOI
  tiles to more than 100 cells (4x the 25-cell Fortress basin).
- [x] Today's 32611 output is unchanged:
  - cube tifs and the mosaic keep the same CRS and transform, checked on Fortress cells;
  - local pipeline only, no GEE call: the Bow Valley mode A and mode B cube CSVs from
    `build_grid` / `build_cube_dataframe` are byte-identical and the `GridCell` lists are equal.
- [x] A test builds a mode B grid and a GEE cube CSV in a second CRS and asserts the CSV `crs`
  column and `GridCell.crs`.

### Plan phase 2

- [ ] Mode A validates the cells CSV `crs` against `cell_crs` (normalized), not a hardcoded 32611.
- [ ] `00_generate_grid_csv.py` takes a required `--cell-crs`; `cell_crs` becomes required.
- [ ] Two runs with different grids cannot share one cube cache.
- [ ] SNAP terrain-corrects each S1 granule into its own UTM zone; S1 parity vs GEE no worse.
- [ ] Adapters carry no hardcoded zone (RESEARCH §4), so a local cube builds outside zone 11.

## 3. Constraints

- The three Bow Valley cube YAMLs and the full-run cubes (`full_run/cubes`, 461,685 files) must
  keep working. The mode-B grid must stay a bijection with them.
- One CRS per run. No mixed-CRS cells within one grid.
- Plan phase 1: local pipeline work stays light, new arguments where signatures change.
- `make mypy` stays clean, and no new test failures.
- **The hybrid pipeline never runs on the full Bow Valley AOI.** GEE usage is limited, and that
  AOI is far too large to build GEE cubes for. Hybrid testing and validation use the Fortress
  basin AOI only. The full Bow Valley AOI is for the local pipeline, in plan phase 2.

## 4. Non-goals

- Running a real second region end to end.
- Mixed-CRS grids.
- Deriving the CRS from the AOI centroid (wrong at zone boundaries, RESEARCH §3).
- A unified local pipeline.

## 5. Stages

| #   | Slug              | Goal                                                                                                | Done when                                                                                                                                                                                                               | Depends on | Status |
| --- | ----------------- | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- | ------ |
| 01  | output-crs-label  | Outputs write `cell.crs`; cube consumers check the CRS of cubes they read. Zero behaviour change.   | Exporter and mosaic write `cell.crs`. The mosaic writer rejects a mixed-CRS grid. `infer_aoi_cubes.py` and 04 `--cubes-only` fail loudly on a cube CRS mismatch. GEE size prompt above 100 cells. 32611 tifs unchanged. | -          | done   |
| 02  | thread-grid-crs   | The hybrid scripts take the CRS as input; grid functions, `infer_aoi_cubes` grid and mosaic use it. | All plan phase 1 criteria pass                                                                                                                                                                                          | 01         | done   |
| 03  | local-crs-wiring  | Local pipeline takes the CRS from config end to end.                                                | Mode A validates against `cell_crs`; `00 --cell-crs`; `cell_crs` required; cube cache carries a grid fingerprint                                                                                                        | 02         | next   |
| 04  | s1-native-crs     | SNAP terrain-corrects each granule into its own UTM zone.                                           | SNAP cache rebuilt; S1 adapter handles mixed-zone same-date granules; S1 parity vs GEE no worse than today                                                                                                              | 03         | later  |
| 05  | adapter-crs-audit | No adapter assumes zone 11 (RESEARCH §4).                                                           | A local cube builds for a fixture cell outside zone 11                                                                                                                                                                  | 03         | later  |

## 6. Stage Contracts

### 01 → 02

- **01 provides:**
  - `exporter.py` and `mosaic.write_day` write `cell.crs`.
  - `DailyMosaicWriter` holds the grid's single CRS and raises on a mixed-CRS grid.
  - `check_cube_crs(*, cube, crs)` in `inference/prebuilt.py`, called per cube by
    `infer_aoi_cubes.py` and `PrebuiltCubeSource.export`.
  - No signature changes in `grid.py` or `base.py`.
- **02 requires of 01:**
  - No output path or handoff check reads `CELL_TARGET_CRS`; all of them use `cell.crs`.
  - 02 can therefore delete the constant without touching the writers or the checks.
- **Frozen:** writers and checks take the CRS from `GridCell.crs`, and `GridCell` is unchanged.
- **Delivered (2026-11-30, `7574c8c1`..`7a9e7363`):** as promised. The only remaining reader of
  `CELL_TARGET_CRS` outside `base.py` is `infer_aoi_cubes._load_cube_csv` (cube CSV `crs` column,
  owned by 02) plus docstrings.
- **Open:**
  - How the CRS reaches the grid functions (02 decides).
  - The cube CSV `crs` column (`build_cube_dataframe*`) belongs to 02.

### 02 → 03

- **02 provides:**
  - `grid.normalize_grid_crs(crs) -> str`: `EPSG:<code>`; `ValueError` on an unparsable,
    geographic, non-metre or non-EPSG CRS.
  - `tile_aoi_to_cells`, `cells_from_aoi`, `build_cells`, `build_grid`, `build_cube_dataframe*`
    take a required keyword `crs`. `build_grid` passes it to the cells as given (callers
    normalize).
  - `grid.MODE_A_CRS = "EPSG:32611"`: `load_cells`, `_make_transformer`, `generate` use it;
    `build_cells`/`build_grid` raise when mode A gets another `crs`.
  - `GridCell.from_utm_bounds(..., crs)` with no default; `CELL_TARGET_CRS` and `GRID_MATH_CRS`
    are gone.
  - `03`/`04` call `build_grid(..., crs=<settings>.cell_crs)`; `CubeSettings.cell_crs` still
    defaults to `EPSG:32611`.
- **03 requires of 02:** one place to change for mode A (`MODE_A_CRS` and the `build_*` guard),
  and a single CRS entry point for the local pipeline (`cell_crs`).
- **Frozen:** the hybrid CLI (`--cell-crs`, cube CSV `crs` column as the CRS carrier) and the
  `crs` keyword on the grid functions.
- **Delivered (2026-11-30, `af2b937d`..`db656134`):** as promised.
- **Open (03):** normalizing `cell_crs` at load (today a lowercase value reaches `GridCell.crs`
  as written), mode A in another CRS, the cache fingerprint.

### Plan phase 2 notes (stages 03-05, designed when active)

- Stage 03 (local-crs-wiring):
  - Mode A: `load_cells` validates the cells CSV `crs` against `cell_crs` (normalized) instead of
    the hardcoded 32611. Only `00`, `03`, `04` (`build_grid(cube_cells_csv=...)`) use mode A.
  - `00_generate_grid_csv.py --cell-crs` (`00` builds a mode A grid).
  - `cell_crs` required (no default), plus the mode-B area-of-use warning question (RESEARCH §3).
  - Cube-cache grid fingerprint: `CubeCache` keys by positional `cell_id`, so two grids sharing
    one cache root serve each other's arrays. Until fixed, use one `processing_root` per region.
    Changing the stamp format clears every existing cache once.
  - Rename `GridCell.from_utm_bounds` to `from_bounds` (it takes any grid CRS; 21 call sites),
    and the `to_utm`/`aoi_utm` locals in `grid.tile_aoi_to_cells`.
- Stage 04 (s1-native-crs): SNAP terrain-corrects each granule into its own UTM zone; the
  S1 adapter reprojects to `cell.crs`.
  - Today a SNAP tif in another CRS is still read correctly (`cell_window` and
    `reproject_to_cell` use the tif's CRS), at the cost of one extra bilinear resample.
  - Hazard: `_scene_ops.mosaic_tiles` merges same-date granules with `rasterio.merge`, which needs
    one shared CRS and does not reproject. Per-granule zones need grouping by CRS or reprojection
    before the merge.
  - A SNAP-tif CRS pre-flight check belongs here if still wanted.
  - Verify GEE's native S1 projection first (needs EE credentials):
    ```bash
    uv run python -c "import ee; ee.Initialize(); print(ee.ImageCollection('COPERNICUS/S1_GRD').filterBounds(ee.Geometry.Point(-115.6,51.2)).filterDate('2025-04-06','2025-04-08').first().select('VV').projection().getInfo())"
    ```
- Stage 05 (adapter-crs-audit): RESEARCH §4, e.g. the S2 `T11U**` tile-zone assumption.

## 7. Parking Lot

- A unified local pipeline, likely once source download is automated. If built, orchestrate the
  existing scripts rather than merge them, and keep the handoff checks: files on disk may come
  from older runs.
- Docstrings that state EPSG:32611 as a fact outside the hybrid path (adapters, `s1_snap.py`,
  parity): fix those touched by each stage; the rest in stage 05.
- Tests outside this plan that still read `data/`: `test_dataset`, `test_end_to_end`,
  `test_retrieve_season_from_filename`, `test_snowgalileo`, `test_clip_dataset`,
  `test_local_sources/test_exporter_parity`, `test_landsat_adapter`, `test_cube_cache_wiring`.
  Move their inputs to small fixtures under `tests/fixtures/`, or to the downloadable test
  package (`tests/fixtures/clipped/README.md`).

## 8. Decisions & Learnings

- 2026-11-27: Scope is "expressible", not a real second region.
- 2026-11-27: Output hardening (RESEARCH §4c) ships first because it removes the silent-mislabel
  path and has no behaviour change.
- 2026-11-27: Hybrid pipeline: the cube CSV is the CRS carrier, as it already is for the grid.
  `build_aoi_cubes_gee_url.py` takes a required `--cell-crs`; `infer_aoi_cubes.py` reads the
  single CRS from the CSV and rejects a CSV mixing CRSs.
- 2026-11-27: Where the target CRS is used: the AOI is 4326; the clip stage reprojects the AOI
  into each source's native CRS (`clip/clippers.py`) and needs no target CRS. The target CRS is
  used only by grid building, the adapters' reprojection at export, and the outputs. SNAP is the
  one upstream exception, a weld rather than a need.
- 2026-11-27: S1 has no native map CRS (radar geometry). The CRS-neutral equivalent is the
  granule's own UTM zone, mirroring Landsat and S2. Accepts that Bow Valley S1 values change for
  non-zone-11 granules and that the SNAP cache must be rebuilt. Expected to improve GEE parity;
  the parity spike attributed most of the S1 residual to resampling. Stage 04.
- 2026-11-27: Pipelines stay separate scripts (steps differ by hours of runtime and hardware).
  CRS agreement is enforced by consumer-side checks on GeoTIFF headers; the cube checks are
  permanent.
- 2026-11-30: Focus is the hybrid pipeline with the CRS as input. The local pipeline only adapts
  to new signatures. Moved to plan phase 2 as a result: S1, mode A generalization, `00 --cell-crs`, the cube-cache fingerprint, and a required `cell_crs`. Supersedes the 2026-11-27
  decisions that made `cell_crs` required, put the cache fix in 02, and validated mode A against
  `cell_crs`.
- 2026-11-30: `cell_crs` keeps its `EPSG:32611` default in plan phase 1: only the local pipeline
  reads it, and the local pipeline stays on 32611. Stage 03 makes it required.
- 2026-11-30: The 04 `--cubes-only` cube check stays in stage 01 despite being local work: small,
  and it guards the same handoff as the hybrid check.
- 2026-11-30: Two plan phases: phase 1 (stages 01-02) hybrid + light local wiring, phase 2
  (stages 03-05) brings the local pipeline all the way. The parked local and S1 items became
  stages 03-04.
- 2026-11-30: `infer_aoi_cubes.py` checks each GEE cube's CRS against `cell.crs` (stage 01).
- 2026-11-30: The `--cubes-only` check runs per cube in `PrebuiltCubeSource.export` (one header
  open, ms vs ~180 ms read), not as a pre-flight over all cubes.
- 2026-11-30: Stage 02 mosaic/viewer wiring checked: `DailyMosaicWriter` takes the CRS from the
  cells (stage 01) and the viewer warps from each file's own CRS, so the only code change is
  `infer_aoi_cubes._build_grid` passing the CSV CRS. Docstrings on the hybrid path are fixed in 02.
- 2026-11-30: Hybrid testing and validation use the Fortress basin AOI only, never the full Bow
  Valley AOI (limited GEE usage). Full Bow Valley runs are local-pipeline only, in plan phase 2.
- 2026-11-30: GEE quota guard in stage 01: `build_aoi_cubes_gee_url.py` prompts above 100 cells
  (4x Fortress). Counts cells, not cubes; no `--yes` bypass.
- 2026-11-30 (stage 02 review): the GEE prompt also fires above 31 window-end days
  (`GEE_DAY_WARNING_THRESHOLD`): 25 Fortress cells over a year is ~9,000 cubes and passed the
  cell-only guard. One prompt for either limit.
- 2026-12-03: The GEE prompt counts total cubes (above 1,000; ~3 h, ~4 EECU-h) instead of
  cells and days, prints a cost estimate (15 EECU-s, 10 s per cube, measured over 200 cubes),
  and `--yes` skips it for non-interactive jobs.
- 2026-12-03: `--max-workers` defaults to 16 (was 4): wall time scales linearly to 16 and
  peaks at ~2,600 of the 6,000 requests/min project quota, leaving room for a second job. Cost
  estimate updated to 17 EECU-s and 2.1 s per cube at 16 workers (455 cubes, 6 dates).
- 2026-12-01 (stage 02 review): `normalize_grid_crs` returns `EPSG:<code>` and rejects a CRS
  without one: `to_string()` kept PROJ strings and ESRI codes, which reached the CSV, the GEE
  filenames and `ee.Projection` (EPSG or WKT only). The grid expects UTM or similar; the user
  picks a sane CRS, so there is no distortion check (EPSG:3857 passes, documented).
- 2026-11-30: Stage 01 done (TASK-001..003).
  - `check_cube_crs` reads the GeoTIFF header, not the filename: a Fortress cube named
    `..._EPSG:32611.tif` but labelled 32612 was caught. Median 1.08 ms per cube.
  - Fortress basin: 25 cells; one CPU inference day takes ~50 s. Use it for hybrid validation.
  - Scripts under `scripts/` are tested by loading them with `importlib` and driving `app` with
    `CliRunner`; `load_aoi_polygon` needs a one-feature `FeatureCollection`. Reuse in stage 02.
  - Stage 02 must replace `_load_cube_csv`'s constant check and keep the CRS spelling identical
    between the cube CSV and GEE filenames (`..._{crs}.tif`).
- 2026-11-30: Stage 02 done (TASK-004..006). Plan phase 1 criteria all pass.
  - Fortress dry-run CSV byte-identical with `--cell-crs EPSG:32611`; one Fortress inference day
    pixel-identical to `de928fe6`; Bow Valley mode A CSV and mode B grid identical (geometry
    only, no GEE).
  - `pyproj` raises `CRSError` (a `RuntimeError`) on an unknown CRS, not `ValueError`;
    `normalize_grid_crs` converts it so a bad `--cell-crs` is a clean CLI error.
  - mypy listed every call site broken by the required `crs` (22, all tests), but it skips
    untyped test bodies: the full test run is the backstop.
  - Tests must be self-contained: no reads from `data/`; inputs are built in `tmp_path` or are
    small committed fixtures under `tests/fixtures/`. Tests that drive `scripts/` live under
    `tests/scripts/`.
