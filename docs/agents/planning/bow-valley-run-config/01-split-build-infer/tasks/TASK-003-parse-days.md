# TASK-003: Move day-list parsing into `windows.parse_days`

## 1. Goal

Both `03` and `04` can turn `--dates` / `--dates-file` into a sorted day list through one
tested package function.

## 2. Context & References

- **Plan section:** DESIGN §4 step 4; SPEC FR-6, AC-9.
- **Upstream tasks:** none
- **Key files:**
  - `scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py`:
    `_resolve_days(*, dates, dates_file, cube)` today. Behaviour to keep: mutually exclusive
    options; comma split with whitespace strip; file lines stripped, blanks and `#` lines
    skipped; dedupe; sort; error on non-ISO token or empty result; missing file error. Falls
    back to `inference_days(cube.window_start, cube.window_end)` when neither is given.
  - `src/snow_galileo/inference/windows.py`: has `inference_days(start, end)`.
  - `src/snow_galileo/data/local_sources/paths.py`: `resolve_existing_path(path)` raises
    `FileNotFoundError`.
  - `tests/test_local_sources/test_inference_driver.py`: hosts the `inference_days` tests.
- **Relevant skills:** `software-dev`.

Target:

```python
def parse_days(*, dates: str | None, dates_file: Path | None) -> list[datetime.date] | None:
    """None when both are None (caller falls back to its window)."""
```

Raises `ValueError` for: both given; non-ISO token; missing file; empty result. 04 keeps a thin
`_resolve_days` that calls `parse_days`, falls back to the window on `None`, and re-raises
`ValueError` as `typer.BadParameter`.

## 3. Subtasks

- [ ] 1. Write parametrized `test_parse_days_*` cases (comma list with duplicates and spaces,
  file with comments and blanks, both None, both given, bad token, missing file, empty list)
  (Red).
- [ ] 2. Implement `parse_days` in `windows.py` (Green). No walrus in the file comprehension
  (CLAUDE.md readability rule).
- [ ] 3. Replace the body of 04's `_resolve_days` with a call to `parse_days`.
- [ ] 4. Refactor: docstring.

## 4. Requirements & Constraints

- **Technical:** No Typer import in `windows.py`.
- **Business:** Same accepted inputs and same errors as today's `_resolve_days`.
- **Out of scope:** 03 wiring (TASK-005).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-9): all `parse_days` cases pass.
- [ ] AC-2: 04 `--dates 2025-04-06,bad` exits non-zero with the "not an ISO date" message.
- [ ] AC-3: ruff and mypy clean.
- [ ] AC-4: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_inference_driver.py -v -k parse_days
uv run python scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py --dates 2025-04-06,bad; echo "exit=$?"   # expect exit=2 before any model load
uv run ruff check src/snow_galileo/inference/windows.py scripts/developer_scripts/bow_valley_inference_local
uv run mypy src/snow_galileo/inference/windows.py
uv run pytest -x
```

Note: the AC-2 command only exits early if day parsing runs before `build_model`; today it
does (`_resolve_days` is called right after loading settings).

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-6, AC-9; mark DESIGN §4 step 4 ✅.
4. Summarize and propose:
   ```bash
   git add src/snow_galileo/inference/windows.py tests/test_local_sources/test_inference_driver.py scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "refactor(inference): move day-list parsing to windows.parse_days (closes TASK-003)"
   ```
   Commit only when the user says so.
