# TASK-003: Ask before a large GEE cube export

## 1. Goal

`build_aoi_cubes_gee_url.py` warns about GEE quota and asks for confirmation before any Earth
Engine call when the AOI tiles to more than 100 cells (4x the 25-cell Fortress basin). Declining
aborts with no GEE call.

## 2. Context & References

- **Plan section:** SPEC FR-8; AC-11, AC-6, AC-9. DESIGN §4 step 5. PLAN constraint: the hybrid
  pipeline never runs on the full Bow Valley AOI (limited GEE usage).
- **Upstream tasks:** none
- **Key files:**
  - `scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py`: Typer `app`,
    `main(aoi, start_date, end_date, days, tifs_folder, out_csv, mode, max_workers, limit, check_gcp, dry_run)`. Flow: `list_of_cells = tile_aoi_to_cells(aoi=_load_aoi_geographic(aoi))`
    → `frame = build_cube_dataframe_for_gee_utm(list_of_cells, days=date_list)` → optional
    `--limit` → write CSV → `if dry_run: echo + return` → `EarthEngineExporterEval(...)`.
  - `tests/test_local_sources/test_output_crs.py` (shared stage file; create if TASK-001 has not).
- **Relevant skills:** `software-dev` (Python references).

## 3. Subtasks

- [x] 1. Write tests (Red), loading the script with `importlib.util.spec_from_file_location` and
  driving `app` with `typer.testing.CliRunner`. Synthetic 4326 AOI GeoJSONs near
  (-115.2, 50.8): one tiling to more than 100 cells, one to at most 100 (assert the counts with
  `tile_aoi_to_cells` first). Patch the module's `EarthEngineExporterEval` with a `MagicMock`
  (external service, mocked at the boundary).
  - large AOI, input `n`: non-zero exit, output names the cell count and GEE quota, exporter not
    built;
  - large AOI with `--dry-run`: exit 0, CSV written, no prompt;
  - small AOI: exit 0, no prompt text in output, mock called once.
- [x] 2. Add `GEE_CELL_WARNING_THRESHOLD: int = 100` with a comment (4x the 25-cell Fortress
  basin, GEE quota) and, after the `dry_run` return and before `EarthEngineExporterEval`, warn
  and `typer.confirm(..., abort=True)` when `len(list_of_cells)` exceeds it. Message: cells,
  days, cubes to export (`len(frame)`), and that GEE usage is limited (Green).
- [x] 3. Refactor on green.

## 4. Requirements & Constraints

- **Technical:** counts cells (pre-`--limit`), as decided. No `--yes` bypass. `typer.confirm`
  aborts on EOF, so a non-interactive run above the threshold stops.
- **Business:** never call Earth Engine in tests.
- **Out of scope:** a threshold on cube count (cells x days); a `--yes` flag.

## 5. Acceptance Criteria

- [x] AC-11: large AOI + `n` aborts non-zero with the warning and no exporter; `--dry-run` never
  prompts; an AOI of at most 100 cells never prompts.
- [x] AC-6: full suite passes. AC-9: `make mypy` clean; `ruff check` clean on touched files.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_output_crs.py -v -k gee   # AC-11
uv run pytest                                                          # AC-6: exit 0
make mypy                                                              # AC-9: exit 0
uv run ruff check scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run Section 6 and confirm the expected output.
3. Check off subtasks; note deviations here.
4. Summarize, propose the commit, and wait for approval:
   ```bash
   git add scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py tests/test_local_sources/test_output_crs.py
   git commit -m "Ask before a large GEE cube export (closes TASK-003)"
   ```

## Deviations

- Test AOIs are written as a one-feature `FeatureCollection` (`load_aoi_polygon` requires it).
- The dry-run test passed before the change too; it guards against the prompt moving above the
  `--dry-run` return.
- Suite: 353 passed, 25 skipped, 0 failed.
