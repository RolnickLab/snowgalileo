# DESIGN: 02 thread-grid-crs

## 1. 🎯 Scope & Context

The hybrid pipeline cannot run outside UTM 11N: `grid.GRID_MATH_CRS` fixes the tiling CRS and the
cube CSV `crs` column, `base.CELL_TARGET_CRS` is the silent default of `GridCell.from_utm_bounds`,
and `infer_aoi_cubes._load_cube_csv` rejects any CSV CRS other than 32611. Stage 01 made every
writer and cube check read `cell.crs`, so this stage only has to get the right CRS into the cells.
Constraints: the hybrid pipeline is validated on the Fortress basin only (never the full Bow
Valley AOI); local pipeline work stays light; Bow Valley geometry output is unchanged.

## 2. 🧠 Architectural Approach (Trade-offs & Strategy)

```diff
 src/snow_galileo/data/local_sources/base.py
-  CELL_TARGET_CRS = "EPSG:32611"
   GridCell.from_utm_bounds(*, cell_id, min_x, min_y, max_x, max_y,
-                           crs: str = CELL_TARGET_CRS, px=...)
+                           crs: str, px=...)
 src/snow_galileo/data/local_sources/grid.py
-  GRID_MATH_CRS = "EPSG:32611"
+  MODE_A_CRS = "EPSG:32611"                       # mode A stays 11N-only (plan phase 2)
+  normalize_grid_crs(crs: str) -> str             # pyproj; rejects geographic / non-metre
   load_cells, _make_transformer, generate         # mode A: GRID_MATH_CRS -> MODE_A_CRS
-  tile_aoi_to_cells(aoi, inset_m=0.0)
+  tile_aoi_to_cells(aoi, *, crs, inset_m=0.0)     # tiles in crs; validates it
-  cells_from_aoi(aoi_path, inset_m=0.0)
+  cells_from_aoi(aoi_path, *, crs, inset_m=0.0)
-  build_cells(mode, ...) / build_grid(mode, ...)
+  build_cells(mode, *, crs, ...) / build_grid(mode, *, crs, ...)   # mode A: crs must be MODE_A_CRS
-  _cell_to_gridcell(cell)
+  _cell_to_gridcell(cell, *, crs)
-  build_cube_dataframe(kept, ...) / build_cube_dataframe_for_gee_utm(kept, ...)
+  build_cube_dataframe(kept, *, crs, ...) / build_cube_dataframe_for_gee_utm(kept, *, crs, ...)
 scripts/.../fortress_mountain_basin/build_aoi_cubes_gee_url.py
+  --cell-crs (required) -> normalize_grid_crs -> tile_aoi_to_cells / build_cube_dataframe_for_gee_utm
 scripts/.../fortress_mountain_basin/infer_aoi_cubes.py
-  _load_cube_csv: reject crs != CELL_TARGET_CRS
+  _load_cube_csv -> (frame, crs): reject a CSV mixing CRSs; normalize_grid_crs
+  _build_grid(frame, *, crs) -> GridCell.from_utm_bounds(..., crs=crs)
 scripts/.../bow_valley_inference_local/03_*.py, 04_*.py
+  build_grid(..., crs=cube.cell_crs)
```

- **Strategy: explicit argument threading, no global.** One `crs: str` keyword argument enters at
  each entry point (CLI flag, CSV column, `CubeSettings.cell_crs`) and is passed down. No
  `crs` field on `CellGeometry`: one CRS per run (RESEARCH §3). A required argument lets mypy find
  every call site; a default would be a silent fallback to 32611 (Explicit Over Implicit).
- **Validation and normalization in one function, `normalize_grid_crs`.** Rejects unless
  `CRS.is_projected` and `axis_info[0].unit_name == "metre"` (a feet CRS would tile 1000-ft
  cells), and returns `CRS.to_string()`. Entry points call it and pass the result down, so the
  cube CSV, the GEE filenames and `GridCell.crs` share one spelling. `tile_aoi_to_cells` also
  calls it, because a non-metre CRS is its own bug (1000-unit cells).
- **Hybrid filename join key stays the raw CSV `crs`.** `infer_aoi_cubes._gee_cube_name` keeps
  using the row's `crs` string, because GEE named the file from that same string; the grid uses
  the normalized one. For CSVs the build step writes, both are equal.
- **Mode A stays 32611.** `GRID_MATH_CRS` becomes `MODE_A_CRS`, used only by the mode-A path
  (`load_cells`, its AOI filter, `generate`). `build_cells`/`build_grid` raise when mode A gets
  any other CRS, so the local config cannot silently disagree with the mode-A CSV.
- **Rejected: deriving the CRS from the AOI centroid** (wrong at zone boundaries, PLAN Non-goals)
  and **a `crs` field on `CellGeometry`** (redundant with one CRS per run).
- **Accepted trade-off:** test churn, all mechanical (`crs="EPSG:32611"` added): 17 test calls
  of `GridCell.from_utm_bounds`, 27 test calls of the grid functions, and 10 test files that
  import one of the two constants.

## 3. 🛡️ Verification & Failure Modes (FMEA)

**Test Strategy**

- **Tracer bullet (Red first), second CRS through the hybrid path, no GEE:** a small lon/lat AOI
  in UTM zone 12 goes through `build_aoi_cubes_gee_url.py --cell-crs EPSG:32612 --dry-run`
  (`importlib` + `CliRunner`); the CSV `crs` column is `EPSG:32612`; `infer_aoi_cubes._load_cube_csv`
  - `_build_grid` on that CSV give `GridCell`s with `crs == "EPSG:32612"` on the same bounds.
- **Unit, `normalize_grid_crs`:** `epsg:32612` → `EPSG:32612`; `EPSG:4326` and a feet CRS
  (`EPSG:2263`) raise `ValueError`.
- **Unit, mode B tiling:** the same AOI tiled in 32611 and 32612 gives different, metre-snapped
  lattices; `tile_aoi_to_cells(crs="EPSG:4326")` raises.
- **Unit, mode A guard:** `build_grid(mode="A", crs="EPSG:32612", ...)` raises.
- **Unit, mixed cube CSV:** `_load_cube_csv` raises on a CSV with two CRSs.
- **Regression, hybrid (Fortress, no GEE):** `build_aoi_cubes_gee_url.py --cell-crs EPSG:32611 --dry-run` on the Fortress AOI for April 2025 is byte-identical to the committed
  `configs/fortress_basin/cube_cells_2025-04.csv` (verified before the change). One Fortress
  inference day gives a COG pixel-identical to the stage 01 run.
- **Regression, local (Bow Valley geometry only, no GEE, no export):** the mode A cube CSV
  (`generate`) and the mode B grid (`build_grid` on `cube_mode_b.yaml`) are byte-identical / equal
  before and after.

**Known Risks**

- `CRS.to_string()` of a WKT-only input may return WKT, not `EPSG:xxxx`, which would then appear
  in the CSV and the GEE filename. Mitigation: entry points take EPSG codes in practice; the
  byte-identical Fortress CSV proves the 32611 spelling is unchanged.
- A cube CSV written before this stage carries `EPSG:32611`, which normalizes to itself: old
  Fortress CSVs and cubes keep working.
- `--cell-crs` becomes required in `build_aoi_cubes_gee_url.py`: existing commands must add it.
  The script docstring example is updated.
- The GEE exporter (`export_from_csv_utm_native`) already reads `crs` per row; not changed.

## 4. 📋 Granular Implementation Steps

1. **Write the tracer test**: zone-12 AOI through the build dry-run and `infer_aoi_cubes` grid
   helpers; assert `crs` column and `GridCell.crs` (Red).
2. **Add `normalize_grid_crs`** with its unit tests.
3. **Thread `crs` through `grid.py`**: `tile_aoi_to_cells`, `cells_from_aoi`, `build_cells`,
   `build_grid` (mode A guard), `_cell_to_gridcell`, `build_cube_dataframe*`; rename
   `GRID_MATH_CRS` to `MODE_A_CRS` on the mode-A path.
4. **Make `crs` required in `GridCell.from_utm_bounds`** and delete `CELL_TARGET_CRS`; fix every
   call site mypy reports (tests included).
5. **Wire the hybrid scripts**: `--cell-crs` in `build_aoi_cubes_gee_url.py`;
   `_load_cube_csv` / `_build_grid` in `infer_aoi_cubes.py` (tracer green).
6. **Wire the local scripts**: `03`/`04` pass `cube.cell_crs` to `build_grid`.
7. **Fix docstrings that state EPSG:32611 as fact** on touched code and the hybrid path:
   `grid.py`, `base.py`, `settings.py` (`cell_crs`), `_scene_ops.py`, `_loader_bridge.py`,
   `viewer/outputs.py`, `viewer/renderers.py`, both hybrid scripts.
8. **Run the regression gate**: suite, `make mypy`, Fortress CSV byte check, Fortress inference
   day, Bow Valley geometry check.

## 5. ⏭️ Next Step

> Shall I proceed to Phase 2: SPEC creation?
