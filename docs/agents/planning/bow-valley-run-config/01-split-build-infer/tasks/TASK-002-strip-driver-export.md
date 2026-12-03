# TASK-002: Strip export and cache duties from `InferenceGridDriver`

## 1. Goal

The inference driver only reads cubes from an injected source and runs the model; it no longer
exports, spawns export workers or prunes the cache.

## 2. Context & References

- **Plan section:** DESIGN §2 (driver input typed as a union, renamed `cube_source`), §4 step 3;
  SPEC FR-7, AC-10.
- **Upstream tasks:** TASK-001
  - TASK-001 provides `parallel_export.CACHE_WINDOW_DAYS` and `export_days(...)`; the prune and
    pre-export responsibilities now live there, with their tests.
- **Key files:**
  - `src/snow_galileo/inference/driver.py`: remove `_pre_export_day`, `_tif_for_cell`,
    `export_workers` param, the `prune_before_day` block in `run()`, imports of
    `export_cells_parallel`, `DEFAULT_MAX_ENTRIES`, `build_cube_filename`,
    `cell_centre_lat_lon`, and the `CACHE_WINDOW_DAYS` import. `_run_batch` gets each tif from
    `self.cube_source.export(cell=cell, window_end=day)`. Update the module and class
    docstrings (no "exports every cell's cube").
  - New param: `cube_source: PrebuiltCubeSource | LocalSourceExporter`.
  - `tests/test_local_sources/test_inference_driver.py`: rename `exporter=` to
    `cube_source=` at every call site; delete `test_driver_prunes_cache_once_per_ascending_day`,
    `test_driver_without_cache_does_not_prune`,
    `test_driver_forwards_cube_cache_to_parallel_export` (covered by TASK-001 tests).
  - `tests/test_local_sources/test_directory_contract.py` (`InferenceGridDriver(exporter=...)`).
  - `scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py`:
    minimal call-site fix only (`cube_source=`, drop `export_workers=`) so the script keeps
    running between tasks; full rewire is TASK-006.
  - `src/snow_galileo/inference/prebuilt.py`: docstring mentions `_pre_export_day` and
    `_cache`; update to the new contract.
- **Relevant skills:** `software-dev`, `ml`.

## 3. Subtasks

- [ ] 1. Write `test_driver_has_no_export_path`: `InferenceGridDriver` signature has no
  `export_workers`; instance has no `_pre_export_day`; `driver` module has no
  `export_cells_parallel` attribute (Red).
- [ ] 2. Rename the parameter and remove the export/prune code (Green).
- [ ] 3. Update tests and `test_directory_contract.py` call sites; delete the three moved
  tests.
- [ ] 4. Fix the 04 call site minimally.
- [ ] 5. Refactor: docstrings in `driver.py` and `prebuilt.py`.

## 4. Requirements & Constraints

- **Technical:** Union type, no Protocol (user-approved). Keep `read_workers` behaviour and the
  order-preserving `ex.map`.
- **Business:** Driver output bytes unchanged for the same cubes.
- **Out of scope:** 04 CLI flags (TASK-006); `export_workers` setting move (TASK-004).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-10): no `export_workers` param, no `_pre_export_day`, no
  `export_cells_parallel` import in `driver.py`.
- [ ] AC-2: all remaining driver and directory-contract tests pass with `cube_source=`.
- [ ] AC-3: `uv run python <04 script> --help` exits 0.
- [ ] AC-4: ruff and mypy clean on touched files (the 04 `type: ignore[arg-type]` is gone).
- [ ] AC-5: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_inference_driver.py tests/test_local_sources/test_directory_contract.py -v
grep -n "export_cells_parallel\|_pre_export_day\|export_workers" src/snow_galileo/inference/driver.py   # expect no output
uv run python scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py --help
uv run ruff check src/snow_galileo/inference tests/test_local_sources scripts/developer_scripts/bow_valley_inference_local
uv run mypy src/snow_galileo/inference/driver.py src/snow_galileo/inference/prebuilt.py
uv run pytest -x
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-7, AC-10; mark DESIGN §4 step 3 ✅.
4. Summarize and propose:
   ```bash
   git add src/snow_galileo/inference/ tests/test_local_sources/test_inference_driver.py tests/test_local_sources/test_directory_contract.py scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "refactor(inference): driver reads cubes only, no export or prune (closes TASK-002)"
   ```
   Commit only when the user says so.
