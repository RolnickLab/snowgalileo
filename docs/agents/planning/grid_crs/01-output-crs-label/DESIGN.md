# DESIGN: 01 output-crs-label

## 1. 🎯 Scope & Context

Two writers label their output with the constant `base.CELL_TARGET_CRS` instead of `cell.crs`:
the cube exporter (`exporter.py`, `LocalSourceExporter.export`) and the daily mosaic
(`mosaic.DailyMosaicWriter.write_day`). Two cube consumers never check the CRS of the cubes they
read: 04 `--cubes-only` (`PrebuiltCubeSource`) and the hybrid `infer_aoi_cubes.py` (GEE cubes).
Constraints: zero behaviour change for today's 32611 outputs (every `cell.crs` is `EPSG:32611` today), no
signature change in `grid.py` or `base.py`, `CELL_TARGET_CRS` stays until stage 02.

## 2. 🧠 Architectural Approach (Trade-offs & Strategy)

```diff
 src/snow_galileo/data/local_sources/exporter.py
   LocalSourceExporter.export
-    rasterio.open(..., crs=CELL_TARGET_CRS)
+    rasterio.open(..., crs=cell.crs)
 src/snow_galileo/inference/mosaic.py
   DailyMosaicWriter.__init__
+    self.crs = <the grid's single cell.crs>; ValueError on a mixed-CRS grid
   DailyMosaicWriter.write_day
-    rasterio.open(..., crs=CELL_TARGET_CRS)
+    rasterio.open(..., crs=self.crs)
 src/snow_galileo/inference/prebuilt.py
+  check_cube_crs(*, cube: Path, crs: str) -> None      # ValueError on mismatch
   PrebuiltCubeSource.export
+    check_cube_crs(cube=cube, crs=cell.crs)
 scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py
   main (after tiling, before EarthEngineExporterEval)
+    > GEE_CELL_WARNING_THRESHOLD cells: warn + typer.confirm(abort=True)
 scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py
   main (per cube, next to _check_cube_shape)
+    check_cube_crs(cube=cube, crs=<the cell's crs>)
```

- **Strategy: consumer-side handoff checks on the GeoTIFF header.** The file on disk is the only
  contract between separately run scripts (PLAN §8), so the reader checks it; the writer cannot
  vouch for files from older runs.
- **One shared `check_cube_crs`** in `inference/prebuilt.py`: two call sites (04 and the hybrid
  script), and the scripts are not importable by tests, so the logic must live in `src`.
- **Comparison:** `rasterio.crs.CRS.from_user_input(crs) != src.crs`. Verified on a real local
  full-run cube and a real Fortress GEE cube: both carry an `EPSG:32611` authority and compare
  equal.
- **Per cube at read time, not a pre-flight sweep** (PLAN §8, 2026-11-30): one header open per
  cube (ms vs ~180 ms read); a pre-flight over 461,685 cubes would add minutes.
- **Mosaic mixed-CRS guard compares `cell.crs` strings as-is.** All cells come from one
  constructor with one string today; stage 02 normalizes at entry. A spelling difference fails
  loud, the safe direction.
- **Rejected:** a custom exception class (`CubeCrsMismatchError`). `ValueError` matches the
  neighbouring guards (`_check_cube_shape`, `DailyMosaicWriter.__init__`) and no caller catches
  it selectively.

## 3. 🛡️ Verification & Failure Modes (FMEA)

**Test Strategy**

- **Tracer bullet (Red first):** a placeholder `LocalSourceExporter` exports a cell built with
  `crs="EPSG:32612"`; the cube tif header reads `EPSG:32612`. Then a `DailyMosaicWriter` over
  32612 cells writes a COG whose header reads `EPSG:32612`. Fails today (both write 32611).
- **Unit, `check_cube_crs`:** matching tif passes; a 32612 tif checked against `EPSG:32611` raises
  `ValueError` naming the cube and both CRSs.
- **Integration, `PrebuiltCubeSource.export`:** a tif written at the 32611 cell's expected name
  with a 32612 header raises; a matching one returns its path.
- **Unit, mosaic guard:** a grid mixing 32611 and 32612 cells raises `ValueError` in `__init__`.
- **32611 regression (Fortress cells):** existing `test_tracer_end_to_end` (`crs == CELL_TARGET_CRS`) and
  driver/mosaic tests stay green; a placeholder cube and a mosaic written before and after the
  change have identical CRS and transform (headers compared, not md5).
- **Hybrid wiring:** no test harness loads `infer_aoi_cubes.py`; verify by one real run on the
  Fortress April 2025 cubes on disk.

**Known Risks**

- A writer that tags CRS as WKT without an EPSG authority could make the check reject a correct
  cube. Both real sources checked are EPSG-tagged; the failure is loud, not silent.
- Extra header open per cube in `--cubes-only`: expected under 2% of the ~180 ms read. Measure on
  one batch before closing the stage.
- `PrebuiltCubeSource.export` runs serially in the main process (the driver's process pool only
  engages for `LocalSourceExporter`), so the `ValueError` is not masked by `BrokenProcessPool`.

## 4. 📋 Granular Implementation Steps

1. ✅ **Write the tracer test**: placeholder export + mosaic in `EPSG:32612`, assert both headers (Red).
2. ✅ **Switch the exporter to `cell.crs`**: `exporter.py` writes `crs=cell.crs` (exporter half green).
3. ✅ **Hold the grid CRS in `DailyMosaicWriter`**: `__init__` derives `self.crs`, rejects a mixed
   grid; `write_day` writes it; module and class docstrings stop stating 32611 as fact (tracer green).
4. ✅ **Add `check_cube_crs` and wire `PrebuiltCubeSource.export`**: unit + integration tests first.
5. ✅ **Guard GEE usage in `build_aoi_cubes_gee_url.py`**: above 100 cells (4x Fortress), warn and
   `typer.confirm(abort=True)` before any Earth Engine call; `--dry-run` skips it. Test first.
6. ✅ **Wire `infer_aoi_cubes.py`**: call `check_cube_crs` per cube next to `_check_cube_shape`;
   validate with one real Fortress run.
7. ✅ **Run the regression gate**: full test suite, `make mypy`, Fortress header comparison, and
   the `--cubes-only` per-cube timing check.

## 5. ⏭️ Next Step

> Shall I proceed to Phase 2: SPEC creation?
