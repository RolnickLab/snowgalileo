# SPEC: 02 thread-grid-crs

## 1. Overview

- **Goal:** the hybrid pipeline takes the grid CRS as input (`--cell-crs` to build, the cube CSV
  `crs` column to infer) and works in any projected metre CRS. The local pipeline passes
  `CubeSettings.cell_crs` and stays on 32611.
- **Problem Statement:** `grid.GRID_MATH_CRS` and `base.CELL_TARGET_CRS` fix the tiling CRS, the
  cube CSV `crs` column and the default `GridCell.crs` to EPSG:32611, and `infer_aoi_cubes.py`
  rejects any other CSV CRS. A region outside UTM 11N cannot be built or inferred without editing
  code.

## 2. Requirements

### Functional Requirements

- [x] FR-1: `grid.normalize_grid_crs(crs: str) -> str` returns `EPSG:<pyproj CRS.to_epsg()>`
  and raises `ValueError` unless the CRS parses, is projected, its first axis unit is `metre`
  and it has an EPSG code.
- [x] FR-2: `tile_aoi_to_cells(aoi, *, crs, inset_m=0.0)` reprojects the AOI to `crs` and tiles
  there; it raises `ValueError` for a CRS `normalize_grid_crs` rejects.
- [x] FR-3: `cells_from_aoi`, `build_cells`, `build_grid`, `_cell_to_gridcell`,
  `build_cube_dataframe` and `build_cube_dataframe_for_gee_utm` take a required keyword `crs`;
  the cube CSV `crs` column and every `GridCell.crs` equal it; the GEE CSV centre is reprojected
  from it.
- [x] FR-4: `GRID_MATH_CRS` is renamed `MODE_A_CRS = "EPSG:32611"` and used only on the mode A
  path (`load_cells`, `_make_transformer`, `generate`). `build_cells` and `build_grid` raise
  `ValueError` when `mode == "A"` and `crs` is not `MODE_A_CRS`.
- [x] FR-5: `base.CELL_TARGET_CRS` is deleted; `GridCell.from_utm_bounds` takes `crs` with no
  default.
- [x] FR-6: `build_aoi_cubes_gee_url.py` takes a required `--cell-crs`, normalizes it once with
  `normalize_grid_crs`, and passes the result to tiling and the CSV builder.
- [x] FR-7: `infer_aoi_cubes._load_cube_csv` returns `(frame, crs)`: it raises `ValueError` on a
  CSV with more than one `crs` value, and `crs` is the normalized single value.
  `_build_grid(frame, *, crs)` builds every `GridCell` with it. `_gee_cube_name` keeps the row's
  raw `crs` string (the join key with the GEE filename).
- [x] FR-8: `03_export_bow_valley_cube.py` and `04_infer_bow_valley_daily_fsc.py` call
  `build_grid(..., crs=cube.cell_crs)`. `CubeSettings.cell_crs` keeps its `EPSG:32611` default.
- [x] FR-9: docstrings and comments stop stating EPSG:32611 / UTM 11N as fact in `grid.py`,
  `base.py`, `settings.py` (`cell_crs`), `_scene_ops.py`, `_loader_bridge.py`,
  `viewer/outputs.py`, `viewer/renderers.py`, `build_aoi_cubes_gee_url.py` (including the usage
  example) and `infer_aoi_cubes.py`. Mode A docstrings say it is 32611-only.

### Non-Functional Requirements

- **Behaviour:** EPSG:32611 output is unchanged (Fortress CSV byte-identical, Fortress COG
  pixel-identical, Bow Valley geometry identical).
- **GEE usage:** no Earth Engine call anywhere in tests or validation.
- **Security:** none; `--cell-crs` is parsed by `pyproj`, never evaluated.

## 3. Technical Constraints & Assumptions

- Stage 01 delivered: writers and cube checks read `cell.crs`; `DailyMosaicWriter.crs` comes from
  the cells; `check_cube_crs` in `inference/prebuilt.py`.
- `export_from_csv_utm_native` (GEE) already reads `crs` per CSV row; unchanged.
- `normalize_grid_crs("EPSG:32611") == "EPSG:32611"`, so normalizing does not change the 32611
  spelling.
- Hybrid validation uses the Fortress basin only (main checkout:
  `data/fortress_mountain_basin_aoi.geojson`, `configs/fortress_basin/cube_cells_2025-04.csv`,
  `data/fortress_mountain_basin_2025-04/`). Bow Valley data is used for local geometry only.
- Scripts are tested by loading them with `importlib` and driving `app` with `CliRunner`.

## 4. Acceptance Criteria

- [x] AC-1 (tracer): Given a lon/lat AOI in UTM zone 12, when `build_aoi_cubes_gee_url.py --cell-crs epsg:32612 --dry-run` runs, then every CSV `crs` value is `EPSG:32612`; and when
  `infer_aoi_cubes._load_cube_csv` + `_build_grid` read that CSV, then every `GridCell.crs` is
  `EPSG:32612` and the cell bounds equal the CSV bounds.
- [x] AC-2: `normalize_grid_crs("epsg:32612") == "EPSG:32612"`; `EPSG:4326` and `EPSG:2263` (US
  feet) raise `ValueError`.
- [x] AC-3: Given one AOI, when tiled with `crs="EPSG:32611"` and `crs="EPSG:32612"`, then each
  lattice is snapped to 1000 m in its own CRS and the two cell lists differ; `crs="EPSG:4326"`
  raises `ValueError`.
- [x] AC-4: `build_grid(mode="A", crs="EPSG:32612", cube_cells_csv=...)` raises `ValueError`.
- [x] AC-5: `_load_cube_csv` on a CSV holding `EPSG:32611` and `EPSG:32612` rows raises
  `ValueError` naming both.
- [x] AC-6: `build_aoi_cubes_gee_url.py` without `--cell-crs` exits non-zero (missing option).
- [x] AC-7: `grep -rn "CELL_TARGET_CRS\|GRID_MATH_CRS" src scripts tests` returns nothing.
- [x] AC-8 (hybrid regression): `build_aoi_cubes_gee_url.py --aoi <Fortress AOI> --start-date 2025-04-01 --end-date 2025-04-30 --cell-crs EPSG:32611 --dry-run` writes a CSV byte-identical
  to `configs/fortress_basin/cube_cells_2025-04.csv`.
- [x] AC-9 (hybrid regression): `infer_aoi_cubes.py --limit-days 1 --device cpu` on the Fortress
  April 2025 cubes writes a COG whose CRS, transform and pixel array equal the same run at
  `de928fe6`.
- [x] AC-10 (local regression, geometry only): at `de928fe6` and after the change, the mode A cube
  CSV from `generate` (Bow Valley `cube_cells.csv` + AOI) is byte-identical, and the mode B
  `build_grid` (Bow Valley AOI, inset 5000 m) gives equal `GridCell` lists (id, bounds,
  transform, crs, shape).
- [x] AC-11: full suite passes (no new failures); `make mypy` clean; `ruff check` and
  `ruff format --check` clean on touched files.

## 5. Dependencies

- `pyproj` (already used by `grid.py`), `typer.testing.CliRunner`.
- Main-checkout data listed in §3, plus `configs/bow_valley/cube_cells.csv` (in the repo) and
  `data/bow_valley_inference_aoi.geojson`; the inference checkpoint from
  `configs/bow_valley/inference.yaml`.

## 6. Out of Scope

- Mode A in another CRS, `00 --cell-crs`, a required `cell_crs`, the cube-cache fingerprint
  (stage 03); S1 SNAP (stage 04); adapter zone assumptions (stage 05).
- Any GEE export.
- Rewriting historical planning docs that mention 32611.

## 7. Verification Plan

Tests in `tests/test_local_sources/test_grid_crs.py` (src) and
`tests/scripts/test_fortress_mountain_basin.py` (hybrid scripts), in DESIGN §4 order:

1. `normalize_grid_crs` (AC-2); tiling in two CRSs and the geographic reject (AC-3); mode A
   guard (AC-4). Existing grid tests pass `crs="EPSG:32611"` (TASK-004).
2. Tracer (AC-1), Red before the hybrid wiring; mixed cube CSV (AC-5); missing `--cell-crs`
   (AC-6) (TASK-005).
3. Required `crs` in `GridCell.from_utm_bounds`: every remaining test call site passes it
   (TASK-006).
4. Gate commands:

```bash
uv run pytest tests/test_local_sources/test_grid_crs.py tests/scripts -v   # AC-1..AC-6
grep -rn "CELL_TARGET_CRS\|GRID_MATH_CRS" src scripts tests     # AC-7: no output
uv run pytest                                                   # AC-11
make mypy                                                       # AC-11
```

5. AC-8: dry-run on the Fortress AOI into the scratchpad, then `cmp` against the committed CSV.
6. AC-9 and AC-10: scratchpad scripts run once in a worktree at `de928fe6` and once on the branch.
   AC-9 compares the two COGs (CRS, transform, `np.array_equal` on the band). AC-10 writes the
   mode A CSV and a text dump of the mode B grid, then `cmp`s both. The scripts pass `crs` only
   when the function signature has it (`inspect.signature`), so one script runs on both commits.

______________________________________________________________________

## Pre-Approval Checklist

- [x] SPEC stored next to `DESIGN.md`
- [x] Requirements are measurable and falsifiable
- [x] Every AC has a pass/fail state
- [x] Every AC maps to a Verification Plan step
- [x] User has explicitly approved this SPEC
