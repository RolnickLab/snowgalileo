# TASK-002: Reject cubes whose CRS differs from their cell's

## 1. Goal

`infer_aoi_cubes.py` (GEE cubes) and 04 `--cubes-only` (`PrebuiltCubeSource`) fail loudly, naming
the cube and both CRSs, when a cube's header CRS differs from its cell's `crs`.

## 2. Context & References

- **Plan section:** SPEC FR-4, FR-5, FR-6; AC-4, AC-5, AC-8, AC-10, AC-6, AC-9. DESIGN §4 steps 4
  and 6.
- **Upstream tasks:** TASK-001
  - TASK-001 provides: cube tifs written with `crs=cell.crs`, so a cube exported for a cell
    always passes this check; `DailyMosaicWriter.crs` is the grid's single `cell.crs`.
- **Key files:**
  - `src/snow_galileo/inference/prebuilt.py`: `PrebuiltCubeSource(*, cube_dir)`;
    `cube_name(*, cell, window_end)` (via `layout.cell_centre_lat_lon` +
    `layout.build_cube_filename`); `export(*, cell, window_end) -> Path` raises
    `CubeNotFoundError` when absent, else returns `cube_dir / cube_name(...)`. Runs serially in
    the main process.
  - `scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py`: in `main`, per CSV
    row: `cube = cube_dir / _gee_cube_name(...)`; `_check_cube_shape(cube)`; then
    `cell_id = cell_id_by_origin[(min_x, min_y)]`. `grid` comes from `_build_grid(frame)`, so the
    cell is `grid[cell_id]`.
  - `tests/test_local_sources/test_output_crs.py` (created by TASK-001).
- **Relevant skills:** `software-dev` (Python references), `geospatial`.

Function to add, in `inference/prebuilt.py`:

```python
def check_cube_crs(*, cube: Path, crs: str) -> None:
    """Raise ValueError if the cube's header CRS differs from ``crs``."""
```

Comparison: `src.crs != rasterio.crs.CRS.from_user_input(crs)`. Verified equal for a real local
full-run cube and a real Fortress GEE cube against `"EPSG:32611"`.

## 3. Subtasks

- [x] 1. Write tests (Red): `check_cube_crs` passes on a matching tif and raises `ValueError`
  naming the file and both CRSs on a 32612 tif checked against `EPSG:32611`;
  `PrebuiltCubeSource.export` raises for a 32612 tif stored under a 32611 cell's expected name
  and returns the path for a matching one.
- [x] 2. Implement `check_cube_crs` and call it in `PrebuiltCubeSource.export` (Green).
- [x] 3. In `infer_aoi_cubes.py`, call `check_cube_crs(cube=cube, crs=grid[cell_id].crs)` right
  after `_check_cube_shape(cube)` (move the `cell_id` lookup up one line).
- [x] 4. Run AC-8 (real Fortress day) and AC-10 (timing) from Section 6.
- [x] 5. Refactor on green.

## 4. Requirements & Constraints

- **Technical:** plain `ValueError`, like `_check_cube_shape`. One header open per cube; no
  pre-flight sweep. Median under 5 ms per cube.
- **Business:** hybrid validation on the Fortress basin only, never the full Bow Valley AOI.
- **Out of scope:** the cube CSV `crs` check in `_load_cube_csv` (stage 02); SNAP/S1 checks.

## 5. Acceptance Criteria

- [x] AC-4: `check_cube_crs` passes on a match and raises `ValueError` (file + both CRSs) on a
  mismatch.
- [x] AC-5: `PrebuiltCubeSource.export` raises on a mismatched cube and returns a matching one.
- [x] AC-8: one Fortress day through `infer_aoi_cubes.py` writes a COG labelled `EPSG:32611`.
- [x] AC-10: `check_cube_crs` median over the Fortress April 2025 cubes is under 5 ms.
- [x] AC-6: full suite passes. AC-9: `make mypy` clean; `ruff check` clean on touched files.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_output_crs.py -v     # AC-4, AC-5
uv run pytest                                                    # AC-6: exit 0
make mypy                                                        # AC-9: exit 0
uv run ruff check src/snow_galileo/inference/prebuilt.py scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py

SCRATCH=/tmp/claude-1000/-home-dev-projects-snowgalileo-crs/1ec9da9a-87ea-43ca-bd9e-fa4a7f4eaa75/scratchpad
# AC-8: scratch config = configs/bow_valley/inference.yaml with checkpoint made absolute under
# /home/dev/projects/presto-v3/logging_checkpoints/ (the worktree has no checkpoints)
uv run python scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py \
  --cube-csv /home/dev/projects/presto-v3/configs/fortress_basin/cube_cells_2025-04.csv \
  --cube-dir /home/dev/projects/presto-v3/data/fortress_mountain_basin_2025-04 \
  --config "$SCRATCH/inference.yaml" --out-dir "$SCRATCH/ac8" --limit-days 1 --device cpu
uv run python -c "import rasterio,glob; [print(p, rasterio.open(p).crs) for p in glob.glob('$SCRATCH/ac8/fsc_*.tif')]"
# expect: one fsc_20250401.tif ... EPSG:32611

# AC-10
uv run python - <<'EOF'
import glob, statistics, time
from pathlib import Path
from snow_galileo.inference.prebuilt import check_cube_crs
cubes = sorted(glob.glob("/home/dev/projects/presto-v3/data/fortress_mountain_basin_2025-04/*.tif"))
times = []
for cube in cubes:
    start = time.perf_counter()
    check_cube_crs(cube=Path(cube), crs="EPSG:32611")
    times.append(time.perf_counter() - start)
print(len(cubes), "cubes, median ms:", round(statistics.median(times) * 1000, 2))
EOF
# expect: median ms < 5
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run Section 6 and confirm the expected output.
3. Check off subtasks; note deviations here.
4. Summarize, propose the commit, and wait for approval:
   ```bash
   git add src/snow_galileo/inference/prebuilt.py scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py tests/test_local_sources/test_output_crs.py
   git commit -m "Reject cubes whose CRS differs from their cell's (closes TASK-002)"
   ```

## Deviations

- Added a negative real-data run (not in the task): the Fortress cube dir symlinked, one
  2025-04-01 cube replaced by a copy relabelled EPSG:32612. `infer_aoi_cubes.py` exits 1 with
  `ValueError: Cube PR_20250401_...tif_EPSG:32611.tif is in EPSG:32612, but its cell is in EPSG:32611` and writes no COG.
- AC-8: `fsc_20250401.tif`, `EPSG:32611`, 50x50, 25 cells, CPU run ~50 s.
- AC-10: 75 cubes, median 1.08 ms (max 35 ms, first cold open).
- Suite: 350 passed, 25 skipped, 0 failed.
