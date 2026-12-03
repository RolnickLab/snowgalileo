# TASK-001: Add `export_days`, the day-ordered cube build sweep

## 1. Goal

One package function builds every `(cell, day)` cube for a list of days, pruning the cube cache
before each day, and its cubes can be read back by the inference driver from disk.

## 2. Context & References

- **Plan section:** DESIGN §2 (day loop in the package), §4 steps 1-2; SPEC FR-1, FR-2, FR-3,
  AC-1..AC-4.
- **Upstream tasks:** none
- **Key files:**
  - `src/snow_galileo/data/local_sources/parallel_export.py`: add `export_days` and
    `CACHE_WINDOW_DAYS`. Existing call to reuse:
    ```python
    def export_cells_parallel(*, cells: list[GridCell], window_end: datetime.date,
        out_dir: Path, archive_root: Path, workers: int | None = None,
        placeholder: bool = False, verify_s1_cache: bool = True,
        cube_cache_dir: Path | None = None,
        cache_max_entries: int = DEFAULT_MAX_ENTRIES) -> list[Path]
    ```
  - `src/snow_galileo/inference/driver.py`: today defines
    `CACHE_WINDOW_DAYS: int = (NUM_TIMESTEPS - 1) * DAYS_PER_TIMESTEP` and prunes in `run()`.
    This task moves the constant; the driver imports it from `parallel_export` until TASK-002
    removes its prune.
  - `src/snow_galileo/data/local_sources/cube_cache.py`:
    `CubeCache(root, max_entries, *, overwrite=False)`,
    `prune_before_day(current_day, *, window_days) -> int`.
  - `src/snow_galileo/inference/prebuilt.py`: `PrebuiltCubeSource(cube_dir=...)` with
    `export(*, cell, window_end) -> Path` (finds, never builds).
  - `tests/test_local_sources/test_inference_driver.py`: helpers `_cell(cell_id, col, row)`,
    `_tiny_encoder_with_head()`, `_SpyCache`, and `test_driver_end_to_end_drops_an_empty_cube_to_nodata`
    (pattern for the tracer).
  - `tests/test_local_sources/test_parallel_export.py`.
- **Relevant skills:** `software-dev`, `geospatial`.

Target signature:

```python
CACHE_WINDOW_DAYS: int = (NUM_TIMESTEPS - 1) * DAYS_PER_TIMESTEP

def export_days(*, cells: list[GridCell], days: list[datetime.date], out_dir: Path,
    archive_root: Path, workers: int | None = None, placeholder: bool = False,
    verify_s1_cache: bool = True, cube_cache_dir: Path | None = None,
    cache_max_entries: int = DEFAULT_MAX_ENTRIES) -> list[Path]
```

Body: if `cube_cache_dir` is set, build one `CubeCache(cube_cache_dir, cache_max_entries)`
(never `overwrite=True`; clearing is the CLI's job). For each day in `sorted(days)`: prune if a
cache exists, then `export_cells_parallel(...)` for that day; collect paths.

## 3. Subtasks

- [ ] 1. Write the tracer test `test_export_days_then_infer_from_disk` in
  `test_inference_driver.py`: `export_days(placeholder=True)` for 2 cells x 3 days into
  `tmp/cubes`, then `InferenceGridDriver(exporter=PrebuiltCubeSource(cube_dir=tmp/cubes), ...)`
  with `_tiny_encoder_with_head()` writes 3 COGs (Red).
- [ ] 2. Write `test_export_days_prunes_ascending_before_each_day` (days passed unsorted; a
  monkeypatched `export_cells_parallel` asserts the prune for its day already happened;
  `CubeCache` monkeypatched to `_SpyCache`-like recorder) (Red).
- [ ] 3. Write `test_export_days_without_cache_dir_builds_no_cache` (monkeypatched `CubeCache`
  raises if constructed) (Red).
- [ ] 4. Write `test_export_days_forwards_cache_root_and_cap` (recorded
  `export_cells_parallel` kwargs carry `cube_cache_dir` and `cache_max_entries` every day)
  (Red).
- [ ] 5. Implement `CACHE_WINDOW_DAYS` and `export_days` in `parallel_export.py`; point
  `driver.py` at the moved constant (Green).
- [ ] 6. Refactor: docstring (Google style), log one `export_days_start` / per-day progress
  line with structlog.

## 4. Requirements & Constraints

- **Technical:** Keyword-only args. No new class. Days are sorted internally.
- **Business:** Prune strictly before that day's export (cache invariant). Cache is never
  cleared here.
- **Out of scope:** Removing the driver's own prune/export path (TASK-002); prune
  correctness mid-run (TASK-008); CLI wiring (TASK-005).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-1): tracer writes 6 cubes and 3 COGs.
- [ ] AC-2 (SPEC AC-2): prune called once per day, ascending, before that day's export.
- [ ] AC-3 (SPEC AC-3): no `CubeCache` constructed when `cube_cache_dir=None`.
- [ ] AC-4 (SPEC AC-4): cache root and cap forwarded for every day.
- [ ] AC-5: ruff and mypy clean on touched files.
- [ ] AC-6: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_inference_driver.py tests/test_local_sources/test_parallel_export.py -v -k "export_days"
uv run ruff check src/snow_galileo/data/local_sources/parallel_export.py src/snow_galileo/inference/driver.py tests/test_local_sources
uv run mypy src/snow_galileo/data/local_sources/parallel_export.py src/snow_galileo/inference/driver.py
uv run pytest -x
```

Expected: 4 new tests pass; ruff/mypy exit 0; suite green.

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file (subtasks, ACs, deviations); check off SPEC FR-1..FR-3, AC-1..AC-4; mark
   DESIGN §4 steps 1-2 ✅.
4. Summarize and propose:
   ```bash
   git add src/snow_galileo/data/local_sources/parallel_export.py src/snow_galileo/inference/driver.py tests/test_local_sources/test_inference_driver.py tests/test_local_sources/test_parallel_export.py docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "feat(local-sources): add export_days day-ordered cube sweep (closes TASK-001)"
   ```
   Commit only when the user says so.
