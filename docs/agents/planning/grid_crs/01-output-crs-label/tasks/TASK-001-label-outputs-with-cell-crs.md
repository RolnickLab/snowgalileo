# TASK-001: Label cube tifs and daily mosaics with the cell CRS

## 1. Goal

A cube exported for a cell in any CRS, and a daily mosaic over such cells, carry that CRS in
their GeoTIFF header. A mosaic grid that mixes CRSs is rejected. Today's 32611 outputs keep the
same CRS and transform.

## 2. Context & References

- **Plan section:** SPEC FR-1, FR-2, FR-3, FR-7; AC-1, AC-2, AC-3, AC-6, AC-7, AC-9. DESIGN §4
  steps 1-3.
- **Upstream tasks:** none
- **Key files:**
  - `src/snow_galileo/data/local_sources/exporter.py`: `LocalSourceExporter.export` writes the
    cube with `rasterio.open(..., crs=CELL_TARGET_CRS, transform=cell.transform, ...)`.
  - `src/snow_galileo/inference/mosaic.py`: `DailyMosaicWriter.__init__(*, grid, out_dir, fsc_px_per_cell=10)` computes bounds and `self.transform`; `write_day(day, fsc_by_cell)`
    writes `rasterio.open(..., driver="COG", crs=CELL_TARGET_CRS, transform=self.transform, ...)`.
    Its module docstring says the mosaic is "in EPSG:32611" and the CRS comes from "`cube.yaml`
    `cell_crs`"; both are wrong.
  - `src/snow_galileo/data/local_sources/base.py`: `GridCell.from_utm_bounds(*, cell_id, min_x, min_y, max_x, max_y, crs: str = CELL_TARGET_CRS, px=CELL_TARGET_PX)`. Do not change it.
  - New: `tests/test_local_sources/test_output_crs.py`.
  - Test patterns to reuse: `tests/test_local_sources/test_inference_driver.py` (`_cell` helper,
    `_CELL_M = 1_000.0`, `DailyMosaicWriter` tests); `test_tracer_end_to_end.py`
    (`LocalSourceExporter(out_dir=tmp_path, placeholder=True).export(cell=..., window_end=...)`).
- **Relevant skills:** `software-dev` (Python references), `geospatial`.

## 3. Subtasks

- [x] 1. Write the tracer test (Red): placeholder export of a cell built with
  `crs="EPSG:32612"` (bounds around easting 500000, northing 5600000) reads back `EPSG:32612`;
  a `DailyMosaicWriter` over 2x2 `EPSG:32612` cells writes a COG reading `EPSG:32612` with
  transform `from_origin(min_x, max_y, 100, 100)`.
- [x] 2. Write the mixed-grid test (Red): one 32611 and one 32612 cell raise `ValueError` in
  `DailyMosaicWriter.__init__`, message naming both CRSs.
- [x] 3. Change `exporter.py` to write `crs=cell.crs`; drop the now-unused import if unused.
- [x] 4. In `DailyMosaicWriter.__init__`, collect the set of `cell.crs`; raise on more than one;
  store `self.crs`. In `write_day`, write `crs=self.crs`.
- [x] 5. Rewrite the `mosaic.py` module and class docstrings: CRS is the grid's `cell.crs`.
- [x] 6. Run AC-7: header comparison against commit `63c33935` (Section 6).
- [x] 7. Refactor on green.

## 4. Requirements & Constraints

- **Technical:** CRS compared as raw `cell.crs` strings in the mixed-grid guard. No signature
  change in `grid.py` or `base.py`. `CELL_TARGET_CRS` stays (stage 02 deletes it).
- **Business:** zero behaviour change for 32611 grids. No Bow Valley data is read; AC-7 uses
  Fortress cells (main checkout `../presto-v3/configs/fortress_basin/cube_cells_2025-04.csv`).
- **Out of scope:** cube CRS checks (TASK-002), GEE size guard (TASK-003), viewer docstrings
  (stage 02).

## 5. Acceptance Criteria

- [x] AC-1: Exported cube for an `EPSG:32612` cell has header CRS `EPSG:32612`.
- [x] AC-2: Mosaic over `EPSG:32612` cells has header CRS `EPSG:32612` and the expected transform.
- [x] AC-3: Mixed 32611/32612 grid raises `ValueError` naming both CRSs.
- [x] AC-6: Full suite passes.
- [x] AC-7: Placeholder cube and one-day mosaic over Fortress cells have equal CRS and transform
  at `63c33935` and on the branch.
- [x] AC-9: `make mypy` clean; `ruff check` clean on touched files.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_output_crs.py -v     # Red before step 3, green after 4
uv run pytest                                                    # AC-6: exit 0
make mypy                                                        # AC-9: exit 0
uv run ruff check src/snow_galileo/inference/mosaic.py src/snow_galileo/data/local_sources/exporter.py tests/test_local_sources/test_output_crs.py

# AC-7: same scratchpad script, old and new code
SCRATCH=/tmp/claude-1000/-home-dev-projects-snowgalileo-crs/1ec9da9a-87ea-43ca-bd9e-fa4a7f4eaa75/scratchpad
CSV=/home/dev/projects/presto-v3/configs/fortress_basin/cube_cells_2025-04.csv
git worktree add "$SCRATCH/base" 63c33935
(cd "$SCRATCH/base" && uv run python "$SCRATCH/ac7_headers.py" "$CSV" "$SCRATCH/ac7_old")
uv run python "$SCRATCH/ac7_headers.py" "$CSV" "$SCRATCH/ac7_new"
diff "$SCRATCH/ac7_old/headers.txt" "$SCRATCH/ac7_new/headers.txt"   # expect no output
git worktree remove "$SCRATCH/base"
```

`ac7_headers.py` (scratchpad, not committed): builds `GridCell`s from the CSV's unique
`min_x,min_y,max_x,max_y` with `GridCell.from_utm_bounds`, exports placeholder cubes for the
first two cells, writes one mosaic with `np.full((10, 10), 0.5)` per cell, and writes
`crs.to_string()` and `transform` of each output to `headers.txt`.

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run Section 6 and confirm the expected output.
3. Check off subtasks; note deviations here.
4. Summarize, propose the commit, and wait for approval:
   ```bash
   git add src/snow_galileo/data/local_sources/exporter.py src/snow_galileo/inference/mosaic.py tests/test_local_sources/test_output_crs.py
   git commit -m "Label cube tifs and daily mosaics with the cell CRS (closes TASK-001)"
   ```

## Deviations

- Test fixture dict annotated `dict[int, npt.NDArray[np.floating] | None]` (dict invariance under
  mypy).
- AC-7 script passed `verify_s1_cache=False` (placeholder mode skips it anyway). Result: the two
  placeholder cubes and the 25-cell mosaic have identical CRS, transform and shape at `63c33935`
  and on the branch.
- Suite: 346 passed, 25 skipped (fixture-gated), 0 failed.
