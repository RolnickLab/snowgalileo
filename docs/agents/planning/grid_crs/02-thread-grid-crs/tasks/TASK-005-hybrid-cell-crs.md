# TASK-005: Build and infer hybrid cubes in a CRS given as input

## 1. Goal

`build_aoi_cubes_gee_url.py` takes a required `--cell-crs` and writes it to the cube CSV;
`infer_aoi_cubes.py` reads the single CRS from that CSV and builds its grid, cube checks and
mosaic in it. EPSG:32611 Fortress output is unchanged.

## 2. Context & References

- **Plan section:** SPEC FR-6, FR-7; AC-1, AC-5, AC-6, AC-8, AC-9, AC-11. DESIGN §4 step 4.
- **Upstream tasks:** TASK-004
  - TASK-004 provides: `grid.normalize_grid_crs(crs: str) -> str` (raises `ValueError` on a
    geographic or non-metre CRS, returns `pyproj` `to_string()`);
    `tile_aoi_to_cells(aoi, *, crs, inset_m=0.0)`;
    `build_cube_dataframe_for_gee_utm(kept, *, crs, window_start=None, window_end=None, days=None)`
    (CSV `crs` column = `crs`). `build_aoi_cubes_gee_url.py` currently passes `crs="EPSG:32611"`.
- **Key files:**
  - `scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py`: Typer `main`
    with `--aoi` (required), dates, `--out-csv`, `--dry-run`, ... Flow: tile → CSV →
    `--dry-run` return → GEE size guard (stage 01) → `EarthEngineExporterEval`.
  - `scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py`:
    - `_load_cube_csv(cube_csv) -> pd.DataFrame`: checks `_REQUIRED_COLUMNS`, then rejects any
      `crs` not `CELL_TARGET_CRS`, parses `date`.
    - `_build_grid(frame) -> (grid, cell_id_by_origin)`: `GridCell.from_utm_bounds(cell_id=..., min_x=..., ...)` with no `crs` (falls back to 32611 today).
    - `main`: per row `_gee_cube_name(day=, lat=, lon=, crs=str(row["crs"]))`,
      `_check_cube_shape`, `check_cube_crs(cube=cube, crs=grid[cell_id].crs)`;
      `DailyMosaicWriter(grid=grid, ...)` takes its CRS from the cells.
  - `tests/test_local_sources/test_output_crs.py`: the stage 01 GEE guard tests invoke the build
    script without `--cell-crs`; they must add `--cell-crs EPSG:32611`.
  - `tests/test_local_sources/test_grid_crs.py` (created by TASK-004).
- **Relevant skills:** `software-dev` (Python), `geospatial`.

Script test pattern (from stage 01): load with
`importlib.util.spec_from_file_location(name, path)` + `exec_module`, drive `module.app` with
`typer.testing.CliRunner().invoke(app, args, input=...)`. The AOI GeoJSON must be a one-feature
`FeatureCollection` (`load_aoi_polygon`).

## 3. Subtasks

- [x] 1. Write tests (Red):
  - tracer: zone-12 lon/lat AOI (~3 x 3 km near -111.0, 50.8) through the build script with
    `--cell-crs epsg:32612 --dry-run`; every CSV `crs` is `EPSG:32612`; `_load_cube_csv` +
    `_build_grid` of `infer_aoi_cubes` on that CSV give cells with `crs == "EPSG:32612"` and
    bounds equal to the CSV's;
  - a CSV with `EPSG:32611` and `EPSG:32612` rows makes `_load_cube_csv` raise, naming both;
  - the build script without `--cell-crs` exits non-zero.
- [x] 2. Add required `--cell-crs` to `build_aoi_cubes_gee_url.py`; normalize with
  `normalize_grid_crs` (turn its `ValueError` into `typer.BadParameter`); pass it to
  `tile_aoi_to_cells` and `build_cube_dataframe_for_gee_utm`. Update the docstring usage example.
- [x] 3. `_load_cube_csv` returns `(frame, crs)`: reject more than one distinct `crs`; `crs` =
  `normalize_grid_crs(single value)`. `_build_grid(frame, *, crs)` passes `crs` to every
  `GridCell`. Keep `_gee_cube_name` on the raw row string. Update docstrings (no "32611 only").
- [x] 4. Add `--cell-crs EPSG:32611` to the stage 01 GEE guard tests.
- [x] 5. Run AC-8 and AC-9 (Section 6). Refactor on green.

## 4. Requirements & Constraints

- **Technical:** the GEE filename join key stays the CSV's raw `crs` string.
- **Business:** never call Earth Engine; validate on the Fortress basin only.
- **Out of scope:** removing the `from_utm_bounds` default and `CELL_TARGET_CRS` (TASK-006).

## 5. Acceptance Criteria

- [x] AC-1, AC-5, AC-6: tests above pass.
- [x] AC-8: Fortress dry-run CSV with `--cell-crs EPSG:32611` is byte-identical to the committed
  `cube_cells_2025-04.csv`.
- [x] AC-9: one Fortress inference day: CRS, transform and pixels equal the run at `de928fe6`.
- [x] AC-11: full suite passes; `make mypy` clean; ruff check/format clean on touched files.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_grid_crs.py tests/test_local_sources/test_output_crs.py -v
uv run pytest            # exit 0
make mypy                # exit 0

SCRATCH=/tmp/claude-1000/-home-dev-projects-snowgalileo-crs/1ec9da9a-87ea-43ca-bd9e-fa4a7f4eaa75/scratchpad
P3=/home/dev/projects/presto-v3
# AC-8
uv run python scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py \
  --aoi $P3/data/fortress_mountain_basin_aoi.geojson --start-date 2025-04-01 --end-date 2025-04-30 \
  --cell-crs EPSG:32611 --out-csv "$SCRATCH/fortress_new.csv" --dry-run
cmp "$SCRATCH/fortress_new.csv" $P3/configs/fortress_basin/cube_cells_2025-04.csv   # no output

# AC-9 ($SCRATCH/inference.yaml: inference.yaml with an absolute checkpoint under $P3)
INFER="scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py --cube-csv $P3/configs/fortress_basin/cube_cells_2025-04.csv --cube-dir $P3/data/fortress_mountain_basin_2025-04 --config $SCRATCH/inference.yaml --limit-days 1 --device cpu"
git worktree add --detach "$SCRATCH/base02" de928fe6
(cd "$SCRATCH/base02" && uv run python $INFER --out-dir "$SCRATCH/ac9_old")
uv run python $INFER --out-dir "$SCRATCH/ac9_new"
git worktree remove --force "$SCRATCH/base02"
uv run python -c "
import rasterio, numpy as np
a = rasterio.open('$SCRATCH/ac9_old/fsc_20250401.tif'); b = rasterio.open('$SCRATCH/ac9_new/fsc_20250401.tif')
print(a.crs == b.crs, a.transform == b.transform, np.array_equal(a.read(), b.read()))"
# expect: True True True
```

## Deviations

- `normalize_grid_crs` also turns an unparsable CRS (pyproj `CRSError`, a `RuntimeError`) into
  `ValueError`, so a typo in `--cell-crs` gives a `BadParameter`, not a traceback. Test case
  `EPSG:9999999` added. SPEC FR-1 updated.
- AC-9 compares pixels with `np.array_equal(..., equal_nan=True)` (NaN nodata).
- Results: AC-8 `cmp` silent; AC-9 `EPSG:32611 EPSG:32611 True True True`. Suite: 365 passed,
  25 skipped.

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run Section 6 and confirm the expected output.
3. Check off subtasks; note deviations here.
4. Summarize, propose the commit, and wait for approval:
   ```bash
   git add scripts/developer_scripts/fortress_mountain_basin tests/test_local_sources docs/agents/planning/grid_crs/02-thread-grid-crs
   git commit -m "Build and infer hybrid cubes in a CRS given as input (closes TASK-005)"
   ```
