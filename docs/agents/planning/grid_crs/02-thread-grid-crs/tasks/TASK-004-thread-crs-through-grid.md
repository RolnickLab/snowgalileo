# TASK-004: Tile and build cube CSVs in a CRS given as argument

## 1. Goal

The grid builder tiles an AOI and writes the cube CSV in any projected metre CRS passed as a
required `crs` argument, rejects a geographic or non-metre CRS, and keeps mode A on 32611. The
local scripts `03`/`04` pass `cube.cell_crs`; Bow Valley geometry is unchanged.

## 2. Context & References

- **Plan section:** SPEC FR-1, FR-2, FR-3, FR-4, FR-8; AC-2, AC-3, AC-4, AC-10, AC-11. DESIGN §4
  steps 1-3.
- **Upstream tasks:** none
  - Stage 01 (done) provides: exporter, mosaic and cube checks read `cell.crs`.
- **Key files:**
  - `src/snow_galileo/data/local_sources/grid.py`. Today:
    - `GRID_MATH_CRS: str = "EPSG:32611"`; `GEOGRAPHIC_CRS = "EPSG:4326"`; `CELL_SIZE_M = 1000.0`.
    - `load_cells(cube_cells_csv)` raises if any row `crs` is not `GRID_MATH_CRS` (mode A).
    - `_make_transformer()` builds `GRID_MATH_CRS -> GEOGRAPHIC_CRS` (mode A AOI filter only).
    - `_cell_to_gridcell(cell)` calls `GridCell.from_utm_bounds(..., crs=GRID_MATH_CRS)`.
    - `tile_aoi_to_cells(aoi: Polygon, inset_m: float = 0.0)` reprojects the AOI
      `GEOGRAPHIC_CRS -> GRID_MATH_CRS`, optionally buffers by `-inset_m`, snaps a 1000 m lattice,
      keeps intersecting tiles.
    - `cells_from_aoi(aoi_path, inset_m=0.0)`; `cells_from_csv(...)` (mode A);
      `build_cells(mode, cube_cells_csv=None, aoi_path=None, require_fully_inside=False, mode_b_inset_m=0.0)`; `build_grid(...)` same args, returns `[_cell_to_gridcell(c) ...]`.
    - `build_cube_dataframe(kept, window_start=None, window_end=None, days=None)` writes
      `"crs": GRID_MATH_CRS` per row; `build_cube_dataframe_for_gee_utm(...)` wraps it and
      reprojects centres `GRID_MATH_CRS -> GEOGRAPHIC_CRS`.
    - `generate(...)` (mode A, used by `00_generate_grid_csv.py`) calls `load_cells`,
      `_filter_cells`, `build_cube_dataframe`.
    - Module docstring paragraph "**One CRS only.**" and `CellGeometry`/`tile_aoi_to_cells`/
      `build_grid` docstrings state UTM 11N.
  - `scripts/developer_scripts/bow_valley_inference_local/03_export_bow_valley_cube.py` and
    `04_infer_bow_valley_daily_fsc.py`: both call
    `build_grid(mode=..., cube_cells_csv=..., aoi_path=..., mode_b_inset_m=...)` from a
    `CubeSettings` (`settings` in 03, `cube` in 04) that has `cell_crs: str = "EPSG:32611"`.
  - `scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py` calls
    `tile_aoi_to_cells(aoi=...)` and `build_cube_dataframe_for_gee_utm(list_of_cells, days=...)`:
    pass the literal `"EPSG:32611"` for now; TASK-005 replaces it with `--cell-crs`.
  - Tests calling grid functions: `tests/test_local_sources/test_grid.py`, `test_cube_csv.py`,
    `test_output_crs.py` (the GEE guard tests call `tile_aoi_to_cells`).
  - New: `tests/test_local_sources/test_grid_crs.py`.
- **Relevant skills:** `software-dev` (Python), `geospatial`.

Signatures after this task:

```python
MODE_A_CRS: str = "EPSG:32611"

def normalize_grid_crs(crs: str) -> str: ...
def tile_aoi_to_cells(aoi: Polygon, *, crs: str, inset_m: float = 0.0) -> list[CellGeometry]: ...
def cells_from_aoi(aoi_path: Path, *, crs: str, inset_m: float = 0.0) -> list[CellGeometry]: ...
def build_cells(mode: SweepMode, *, crs: str, cube_cells_csv=None, aoi_path=None,
                require_fully_inside=False, mode_b_inset_m=0.0) -> list[CellGeometry]: ...
def build_grid(mode: SweepMode, *, crs: str, ...same...) -> list[GridCell]: ...
def _cell_to_gridcell(cell: CellGeometry, *, crs: str) -> GridCell: ...
def build_cube_dataframe(kept, *, crs: str, window_start=None, window_end=None, days=None): ...
def build_cube_dataframe_for_gee_utm(kept, *, crs: str, window_start=None, window_end=None,
                                     days=None): ...
```

## 3. Subtasks

- [x] 1. Write tests (Red) in `test_grid_crs.py`:
  - `normalize_grid_crs("epsg:32612") == "EPSG:32612"`; `EPSG:4326` and `EPSG:2263` raise.
  - one lon/lat AOI near (-114.0, 51.0) tiled with `crs="EPSG:32611"` and `"EPSG:32612"`:
    every cell's `min_x`, `min_y` is a multiple of 1000, and the two lists differ;
    `crs="EPSG:4326"` raises.
  - `build_cube_dataframe(cells, crs="EPSG:32612", days=[...])["crs"]` is all `EPSG:32612`.
  - `build_grid(mode="B", crs="EPSG:32612", aoi_path=...)`: every `GridCell.crs == "EPSG:32612"`.
  - `build_grid(mode="A", crs="EPSG:32612", cube_cells_csv=...)` raises.
- [x] 2. Implement `normalize_grid_crs` (`pyproj.CRS.from_user_input`; reject unless
  `is_projected` and `axis_info[0].unit_name == "metre"`; return `to_string()`).
- [x] 3. Thread `crs` per the signatures above. `tile_aoi_to_cells` calls `normalize_grid_crs`
  (raise path) and reprojects to `crs`. `build_cells`/`build_grid` raise if `mode == "A"` and
  `crs != MODE_A_CRS`. `generate` passes `crs=MODE_A_CRS`. Rename `GRID_MATH_CRS` to `MODE_A_CRS`
  on the mode-A path.
- [x] 4. Update callers: `03`/`04` pass `crs=<settings>.cell_crs`; `build_aoi_cubes_gee_url.py`
  passes `crs="EPSG:32611"` (temporary, TASK-005 replaces it); existing tests pass
  `crs="EPSG:32611"` (or `MODE_A_CRS` for mode A).
- [x] 5. Update `grid.py` docstrings touched here: mode B tiles in the given CRS; mode A is
  32611-only (plan phase 2).
- [x] 6. Run AC-10 (Section 6). Refactor on green.

## 4. Requirements & Constraints

- **Technical:** no `crs` field on `CellGeometry`. `CubeSettings.cell_crs` keeps its default.
  `GridCell.from_utm_bounds` keeps its default here (TASK-006 removes it).
- **Business:** Bow Valley data is read for geometry only: no GEE call, no cube export.
- **Out of scope:** hybrid CLI flags and `infer_aoi_cubes.py` (TASK-005); deleting
  `CELL_TARGET_CRS` (TASK-006).

## 5. Acceptance Criteria

- [x] AC-2, AC-3, AC-4: the `test_grid_crs.py` tests above pass.
- [x] AC-10: mode A cube CSV byte-identical and mode B `GridCell` dump identical at `de928fe6`
  and on the branch.
- [x] AC-11: full suite passes; `make mypy` clean; ruff check/format clean on touched files.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_grid_crs.py tests/test_local_sources/test_grid.py tests/test_local_sources/test_cube_csv.py -v
uv run pytest            # exit 0
make mypy                # exit 0

# AC-10
SCRATCH=/tmp/claude-1000/-home-dev-projects-snowgalileo-crs/1ec9da9a-87ea-43ca-bd9e-fa4a7f4eaa75/scratchpad
git worktree add --detach "$SCRATCH/base02" de928fe6
(cd "$SCRATCH/base02" && uv run python "$SCRATCH/ac10_geometry.py" "$SCRATCH/ac10_old")
uv run python "$SCRATCH/ac10_geometry.py" "$SCRATCH/ac10_new"
cmp "$SCRATCH/ac10_old/mode_a.csv" "$SCRATCH/ac10_new/mode_a.csv"     # no output
cmp "$SCRATCH/ac10_old/mode_b.txt" "$SCRATCH/ac10_new/mode_b.txt"     # no output
git worktree remove --force "$SCRATCH/base02"
```

`ac10_geometry.py` (scratchpad): mode A = `generate(cube_cells_csv=<repo>/configs/bow_valley/cube_cells.csv, aoi_path=/home/dev/projects/presto-v3/data/bow_valley_inference_aoi.geojson, ...)` with the
`00` default window; mode B = `build_grid(mode="B", aoi_path=<same AOI>, mode_b_inset_m=5000)`,
one line per cell (`cell_id`, bounds, `transform`, `crs`, `shape`). Passes `crs="EPSG:32611"`
only when `inspect.signature(build_grid)` has it.

## Deviations

- `build_grid` passes `crs` to the cells as given (no normalization): entry points normalize
  (FR-6/FR-7); `tile_aoi_to_cells` validates it. `CubeSettings.cell_crs` is already `EPSG:32611`.
- Mode B tests in `test_grid.py` pass the file's `TARGET_CRS`; mode A tests pass `MODE_A_CRS`.
- AC-10 result: mode A CSV (18,232 rows) and mode B grid (21,985 cells) identical at `de928fe6`
  and on the branch. Suite: 361 passed, 25 skipped.

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run Section 6 and confirm the expected output.
3. Check off subtasks; note deviations here.
4. Summarize, propose the commit, and wait for approval:
   ```bash
   git add src/snow_galileo/data/local_sources/grid.py scripts/developer_scripts tests/test_local_sources docs/agents/planning/grid_crs/02-thread-grid-crs
   git commit -m "Tile and build cube CSVs in a CRS given as argument (closes TASK-004)"
   ```
