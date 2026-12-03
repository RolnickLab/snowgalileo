# TASK-005: Make `03 export` build cubes for every requested day

## 1. Goal

`03_export_bow_valley_cube.py export` builds the cubes for the whole configured window, or for
an explicit `--dates` / `--dates-file` list, in one call.

## 2. Context & References

- **Plan section:** DESIGN §2 call-tree diff (`03 export`), §4 step 6; SPEC FR-8, AC-11, AC-12.
- **Upstream tasks:** TASK-001, TASK-003, TASK-004
  - TASK-001: `export_days(*, cells, days, out_dir, archive_root, workers=None, placeholder=False, verify_s1_cache=True, cube_cache_dir=None, cache_max_entries=...) -> list[Path]` in `snow_galileo.data.local_sources.parallel_export`.
  - TASK-003: `parse_days(*, dates, dates_file) -> list[date] | None` in
    `snow_galileo.inference.windows` (raises `ValueError`); `inference_days(start, end)` in the
    same module.
  - TASK-004: `CubeSettings.export_workers: int = 8`.
- **Key files:**
  - `scripts/developer_scripts/bow_valley_inference_local/03_export_bow_valley_cube.py`:
    today `export(config, limit, window_end, workers, verify_s1_cache, cache_policy)`; it calls
    `resolve_cache_policy` once, then `export_cells_parallel` for a single day. Module
    docstring and examples mention `--window-end`.
  - `tests/test_local_sources/test_clean_cache_cli.py`: loads the script with
    `importlib.util.spec_from_file_location` and drives it with `typer.testing.CliRunner`
    (pattern to copy).
- **Relevant skills:** `software-dev`.

## 3. Subtasks

- [ ] 1. Write CLI tests (new file `tests/scripts/test_export_cube_cli.py` per the
  tests-under-`tests/scripts/` convention, or next to `test_clean_cache_cli.py` if that
  directory does not exist yet): `--dates` with `--dates-file` exits non-zero with "not both";
  no date flags calls a monkeypatched `export_days` with `inference_days(window_start, window_end)` from a tmp `cube.yaml`; `--workers 3` overrides `export_workers`; cache policy
  resolved before `export_days` (Red).
- [ ] 2. Replace `--window-end` with `--dates` / `--dates-file`; call `parse_days`, fall back to
  the window; map `ValueError` to `typer.BadParameter` (Green).
- [ ] 3. Call `export_days` with `workers = workers if given, else settings.export_workers`
  (assign default then override in an `if`; no inline ternary).
- [ ] 4. Refactor: module docstring and examples; log `cube_export_start` with day count and
  span.

## 4. Requirements & Constraints

- **Technical:** Script stays thin: parsing plus one `export_days` call.
- **Business:** Cache policy resolved once, in the parent, before any export. `clean-cache`
  command unchanged.
- **Out of scope:** Skip-existing / resume; run-file loading (stage 02).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-11): both date options together exit non-zero with "not both".
- [ ] AC-2 (SPEC AC-12): no date flags exports every day of the config window.
- [ ] AC-3: `--workers` overrides `CubeSettings.export_workers`; absent, the setting is used.
- [ ] AC-4: `test_clean_cache_cli.py` still passes.
- [ ] AC-5: ruff and mypy clean.
- [ ] AC-6: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/scripts tests/test_local_sources/test_clean_cache_cli.py -v
uv run python scripts/developer_scripts/bow_valley_inference_local/03_export_bow_valley_cube.py export --help   # shows --dates, --dates-file; no --window-end
uv run ruff check scripts/developer_scripts/bow_valley_inference_local tests
uv run pytest -x
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-8, AC-11, AC-12; mark DESIGN §4 step 6 ✅.
4. Summarize and propose:
   ```bash
   git add scripts/developer_scripts/bow_valley_inference_local/03_export_bow_valley_cube.py tests/ docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "feat(bow-valley): 03 builds cubes for a window or date list (closes TASK-005)"
   ```
   Commit only when the user says so.
