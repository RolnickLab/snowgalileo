# SPEC: 01 output-crs-label

## 1. Overview

- **Goal:** cube tifs and daily mosaics are labelled with `cell.crs`, and both cube consumers
  (`infer_aoi_cubes.py`, 04 `--cubes-only`) reject a cube whose CRS differs from its cell's.
- **Problem Statement:** `exporter.py` and `mosaic.write_day` write `crs=CELL_TARGET_CRS`
  (`EPSG:32611`) whatever the cell's CRS, so a non-11N grid would produce correctly placed pixels
  labelled with the wrong CRS. No cube consumer checks the CRS of what it reads.

## 2. Requirements

### Functional Requirements

- [x] FR-1: `LocalSourceExporter.export` writes the cube tif with `crs=cell.crs`.
- [x] FR-2: `DailyMosaicWriter.__init__` sets `self.crs` to the grid's single `cell.crs` and raises
  `ValueError` when the grid holds more than one distinct `cell.crs` string.
- [x] FR-3: `DailyMosaicWriter.write_day` writes the COG with `crs=self.crs`.
- [ ] FR-4: `check_cube_crs(*, cube: Path, crs: str) -> None` in `inference/prebuilt.py` opens the
  cube header and raises `ValueError` naming the cube, its CRS and the expected CRS when
  `src.crs != rasterio.crs.CRS.from_user_input(crs)`.
- [ ] FR-5: `PrebuiltCubeSource.export` calls `check_cube_crs(cube=..., crs=cell.crs)` on the cube
  it returns.
- [ ] FR-6: `infer_aoi_cubes.py` calls `check_cube_crs` on every cube it reads, next to
  `_check_cube_shape`, against that cube's cell `crs`.
- [x] FR-7: `mosaic.py` module and `DailyMosaicWriter` docstrings describe the CRS as the grid's
  `cell.crs`, not as EPSG:32611.
- [ ] FR-8: `build_aoi_cubes_gee_url.py`, after tiling and before any Earth Engine call, warns
  when the AOI tiles to more than `GEE_CELL_WARNING_THRESHOLD = 100` cells (4x the 25-cell
  Fortress basin) and asks to confirm with `typer.confirm(abort=True)`. The message gives cells,
  days and cubes to export and names the GEE quota. Declining (or no input) aborts with no GEE
  call. `--dry-run` never prompts.

### Non-Functional Requirements

- **Behaviour:** today's 32611 cube tifs and mosaics keep the same CRS and transform.
- **Performance:** `check_cube_crs` median under 5 ms per cube on the real Fortress cubes (the cube
  read it precedes is ~180 ms).
- **Security:** none; no new inputs or trust boundaries.

## 3. Technical Constraints & Assumptions

- No signature change in `grid.py` or `base.py`; `CELL_TARGET_CRS` stays until stage 02.
- `rasterio` `CRS` equality is the comparison. Verified: a local full-run cube and a Fortress GEE
  cube both read `EPSG:32611` with an EPSG authority and compare equal to
  `CRS.from_user_input("EPSG:32611")`.
- The mosaic mixed-CRS guard compares raw `cell.crs` strings; all cells of one grid come from one
  constructor call site with one string.
- `PrebuiltCubeSource.export` runs serially in the main process, so its `ValueError` is not masked
  by `BrokenProcessPool`.

## 4. Acceptance Criteria

- [x] AC-1: Given a placeholder `LocalSourceExporter` and a `GridCell` built with
  `crs="EPSG:32612"`, when the cube is exported, then its header CRS equals `EPSG:32612`.
- [x] AC-2: Given a `DailyMosaicWriter` over `EPSG:32612` cells, when `write_day` runs, then the COG
  header CRS equals `EPSG:32612` and its transform is unchanged from today's formula.
- [x] AC-3: Given a grid with one `EPSG:32611` and one `EPSG:32612` cell, when `DailyMosaicWriter`
  is constructed, then it raises `ValueError` mentioning both CRSs.
- [ ] AC-4: Given a cube tif in `EPSG:32611`, when `check_cube_crs(crs="EPSG:32611")` runs, then it
  returns; with `crs="EPSG:32612"` it raises `ValueError` naming the cube file and both CRSs.
- [ ] AC-5: Given a cube in `EPSG:32612` stored under the name `PrebuiltCubeSource` expects for an
  `EPSG:32611` cell, when `export` is called for that cell, then it raises `ValueError`; with a
  matching `EPSG:32611` cube it returns the cube path.
- [ ] AC-6: Given the existing suite, when it runs, then every test passes (including
  `test_exported_cube_is_308_band_utm_grid`, which asserts `EPSG:32611` for a default cell).
- [x] AC-7: Given a placeholder cube and a mosaic written for the same Fortress cells at commit
  `63c33935` and after the change, when their headers are compared, then CRS and transform are
  equal.
- [ ] AC-8: Given the Fortress April 2025 GEE cubes on disk, when `infer_aoi_cubes.py` runs with
  `--limit-days 1 --device cpu`, then it checks every cube of that day and writes one COG
  labelled `EPSG:32611`.
- [ ] AC-11: Given an AOI that tiles to more than 100 cells, when `build_aoi_cubes_gee_url.py`
  runs without `--dry-run` and the answer is `n`, then it exits non-zero, prints the cell count
  and the quota warning, and never constructs `EarthEngineExporterEval`. With `--dry-run` it
  writes the CSV and does not prompt. The Fortress basin AOI (25 cells) does not prompt.
- [ ] AC-9: `make mypy` is clean.
- [ ] AC-10: `check_cube_crs` median time over the Fortress April 2025 cubes is under 5 ms.

## 5. Dependencies

- `rasterio` (`rasterio.crs.CRS`), already used by every touched module.
- Real data for AC-8 and AC-10 (main checkout): `configs/fortress_basin/cube_cells_2025-04.csv`,
  `data/fortress_mountain_basin_2025-04/`, plus the inference checkpoint named in
  `configs/bow_valley/inference.yaml`. No Bow Valley data is read in stage 01.

## 6. Out of Scope

- Threading the CRS into the grid, the cube CSV `crs` column, the hybrid CLIs (stage 02).
- Deleting `CELL_TARGET_CRS` / `GRID_MATH_CRS` and updating tests that import them (stage 02).
- Any S1 or SNAP CRS check (plan phase 2, stage 04).
- Viewer and other docstrings (stage 02).
- A `--yes` bypass for the GEE size prompt, and a threshold on cube count (cells x days).

## 7. Verification Plan

Tests live in a new `tests/test_local_sources/test_output_crs.py`, in DESIGN §4 order:

1. Tracer (AC-1, AC-2): placeholder export + mosaic of `EPSG:32612` cells; Red before steps 2-3.
2. Mixed-grid guard (AC-3).
3. `check_cube_crs` match and mismatch (AC-4).
4. `PrebuiltCubeSource.export` match and mismatch (AC-5).
5. GEE size guard (AC-11): `typer.testing.CliRunner` on the script's `app` (loaded with
   `importlib`), synthetic AOIs of ~150 and 25 cells, input `n`; `EarthEngineExporterEval`
   patched to fail the test if constructed (external service, mocked at the boundary).
6. Gate commands:

```bash
uv run pytest tests/test_local_sources/test_output_crs.py -v      # AC-1..AC-5, AC-11
uv run pytest                                                     # AC-6
make mypy                                                         # AC-9
```

7. AC-7: a scratchpad script builds the grid from the Fortress cube CSV, writes a placeholder
   cube for two cells and a one-day mosaic over all cells (synthetic FSC), run once in a worktree at `63c33935` and once on the branch; it prints and
   compares `crs` and `transform` of both outputs.
8. AC-8: the worktree has no checkpoints, so copy `configs/bow_valley/inference.yaml` to the
   scratchpad with `checkpoint` pointing at `../presto-v3/logging_checkpoints/...`, then run
   `uv run python scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py --cube-csv ../presto-v3/configs/fortress_basin/cube_cells_2025-04.csv --cube-dir ../presto-v3/data/fortress_mountain_basin_2025-04 --config <scratch yaml> --out-dir <scratchpad> --limit-days 1 --device cpu` and read the COG header.
9. AC-10: a scratchpad script times `check_cube_crs` over every Fortress April 2025 cube and
   prints the median.

______________________________________________________________________

## Pre-Approval Checklist

- [x] SPEC stored next to `DESIGN.md`
- [x] Requirements are measurable and falsifiable
- [x] Every AC has a pass/fail state
- [x] Every AC maps to a Verification Plan step
- [ ] User has explicitly approved this SPEC
