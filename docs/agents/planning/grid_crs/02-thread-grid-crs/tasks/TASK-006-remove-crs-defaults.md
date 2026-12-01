# TASK-006: Remove the 32611 default and the stale CRS docs

## 1. Goal

No code path can fall back to EPSG:32611 silently: `GridCell.from_utm_bounds` requires `crs`,
`base.CELL_TARGET_CRS` is gone, and docstrings on the hybrid path and touched code no longer
state 32611 as fact.

## 2. Context & References

- **Plan section:** SPEC FR-5, FR-9; AC-7, AC-11. DESIGN §4 steps 5-7.
- **Upstream tasks:** TASK-005
  - TASK-004 provides: every `grid.py` function passes `crs` explicitly to
    `GridCell.from_utm_bounds` (`_cell_to_gridcell(cell, *, crs)`); `MODE_A_CRS` replaces
    `GRID_MATH_CRS`.
  - TASK-005 provides: `infer_aoi_cubes._build_grid(frame, *, crs)` passes `crs` explicitly.
- **Key files:**
  - `src/snow_galileo/data/local_sources/base.py`: `CELL_TARGET_CRS: str = "EPSG:32611"` with a
    `# TODO Generalize CRS management for other regions` marker; `GridCell` docstring cites it;
    `from_utm_bounds(*, cell_id, min_x, min_y, max_x, max_y, crs: str = CELL_TARGET_CRS, px: int = CELL_TARGET_PX)`.
  - Test files that call `from_utm_bounds` without `crs` or import `CELL_TARGET_CRS`:
    `test_landsat_adapter`, `test_filename_contract`, `test_inference_driver`, `test_s2_adapter`,
    `test_tracer_end_to_end`, `test_s1_adapter`, `test_scene_ops_window`,
    `test_worldcover_adapter`, `test_loader_bridge_normalizer`, `test_cube_cache_wiring`,
    `test_parallel_export`, `test_era5_adapter`, `test_directory_contract`, `test_viirs_adapter`,
    `test_modis_adapter`, `test_dem_adapter`, `test_s3_adapter` (all under
    `tests/test_local_sources/`). mypy lists the exact sites.
  - Docstrings (FR-9): `base.py`, `settings.py` (`cell_crs`: "UTM 11N"), `_scene_ops.py:55`
    (`cell_window`), `inference/_loader_bridge.py:73`, `viewer/outputs.py:9,12`,
    `viewer/renderers.py:528,550`, plus any `grid.py` / hybrid-script text left by TASK-004/005.
- **Relevant skills:** `software-dev` (Python).

## 3. Subtasks

- [x] 1. Remove the `crs` default from `from_utm_bounds` and delete `CELL_TARGET_CRS` (with its
  TODO marker); run `make mypy` to list every broken call site (this is the Red step: the type
  checker is the failing check).
- [x] 2. Fix each site: production code must already pass `crs`; tests pass
  `crs="EPSG:32611"` (a module-level `_CRS = "EPSG:32611"` where a file uses it more than once).
  Assertions `== CELL_TARGET_CRS` compare to the cell's own `crs` or the literal.
- [x] 3. Rewrite the FR-9 docstrings: the CRS is the cell's / grid's `crs`; mode A is 32611-only.
- [x] 4. Run the gate (Section 6). Refactor on green.

## 4. Requirements & Constraints

- **Technical:** no behaviour change; only defaults, constants, tests and docs.
- **Out of scope:** adapter docstrings off the hybrid path that describe archive zones (e.g.
  Landsat 32611/32612, S2 `T11U**`): those are facts about the Bow Valley archive (stage 05).

## 5. Acceptance Criteria

- [x] AC-7: `grep -rn "CELL_TARGET_CRS\|GRID_MATH_CRS" src scripts tests` prints nothing.
- [x] AC-11: full suite passes; `make mypy` clean; ruff check/format clean on touched files.

## 6. Testing & Validation

```bash
grep -rn "CELL_TARGET_CRS\|GRID_MATH_CRS" src scripts tests     # no output
uv run pytest            # exit 0, same pass count as after TASK-005
make mypy                # exit 0
uv run ruff check src scripts tests && uv run ruff format --check src scripts tests
```

## Deviations

- Every touched test file uses a module `_CRS = "EPSG:32611"`, also where it is used once
  (one rule, mechanical edit). `test_tracer_end_to_end` asserts the cube CRS against
  `cell.crs` instead.
- mypy found 22 sites (16 files) and none in `src`/`scripts`: production code already passed
  `crs` after TASK-004/005.
- Two docstrings outside the FR-9 list also stated 32611 as fact and were fixed:
  `inference/__init__.py` (mosaic) and `local_sources/exporter.py` (cube grid).
- Left as is (archive facts, stage 05): `viewer/renderers.py` S2 jp2 and S1 SNAP tif comments.
- Review follow-up (user request):
  - Removed the tautological `assert cell.crs == _CRS` from 6 adapter tests (dem, modis, viirs,
    s3, era5, worldcover).
  - Tests that drive scripts moved to `tests/scripts/test_fortress_mountain_basin.py`: the 3
    hybrid tests from `test_grid_crs.py` (tracer, mixed CSV, missing `--cell-crs`) and the 3
    GEE size-guard tests from `test_output_crs.py`.
  - `test_grid.py` and `test_cube_csv.py` read the AOI from a committed copy,
    `tests/fixtures/bow_valley_inference_aoi.geojson` (4 KB), not `data/`.
- Results: AC-7 grep empty; suite 365 passed, 25 skipped; mypy and ruff clean.

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run Section 6 and confirm the expected output.
3. Check off subtasks; note deviations here.
4. Summarize, propose the commit, and wait for approval:
   ```bash
   git add src tests docs/agents/planning/grid_crs/02-thread-grid-crs
   git commit -m "Remove the 32611 default and the stale CRS docs (closes TASK-006)"
   ```
