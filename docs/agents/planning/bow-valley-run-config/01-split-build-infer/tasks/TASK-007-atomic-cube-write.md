# TASK-007: Write cubes atomically

## 1. Goal

A cube file only ever appears at its final `PR_*.tif` path complete; an interrupted export leaves
nothing there.

## 2. Context & References

- **Plan section:** DESIGN §3 Known Risks (truncated cube), §4 step 8; SPEC FR-5, AC-6..AC-8.
- **Upstream tasks:** none
- **Key files:**
  - `src/snow_galileo/data/local_sources/exporter.py`: `LocalSourceExporter.export(*, cell, window_end) -> Path` (~line 373). Today: `out_path = self.out_dir / filename`, then
    `with rasterio.open(out_path, "w", driver="GTiff", ...) as dst: dst.write(cube)`, returns
    `out_path`.
  - `src/snow_galileo/data/local_sources/s1_snap.py`: prior art for the same pattern (temp in a
    `.partial/` subdir, publish by rename).
  - `tests/test_local_sources/test_parallel_export.py`, `tests/test_local_sources/test_exporter_parity.py`.
- **Relevant skills:** `software-dev`, `geospatial`.

Change: write to `self.out_dir / ".partial" / filename` (mkdir `parents=True, exist_ok=True`),
close the dataset, then `os.replace(tmp, out_path)`. Return `out_path`. A leftover temp from a
killed run is overwritten by the next write of the same name.

## 3. Subtasks

- [ ] 1. Write tests with a `placeholder=True` exporter in `tmp_path`: after export the final tif
  opens with 308 bands and `.partial/` holds no file for it (AC-6); monkeypatch the rasterio
  dataset `write` to raise, export raises and no final tif exists (AC-7); pre-create a junk
  `.partial/<name>`, export succeeds and the final tif is valid (AC-8) (Red).
- [ ] 2. Implement the temp-then-replace write (Green).
- [ ] 3. Refactor: one comment on why the temp lives in a subdir (globs of `PR_*.tif`).

## 4. Requirements & Constraints

- **Technical:** Temp dir inside `out_dir` (same filesystem, so `os.replace` is atomic). Use
  `pathlib` for paths.
- **Business:** Cube bytes and returned path unchanged; `CACHE_VERSION` untouched.
- **Out of scope:** Cleaning stale `.partial/` files; skip-existing.

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-6): final tif opens, no temp left.
- [ ] AC-2 (SPEC AC-7): failed write leaves no final tif.
- [ ] AC-3 (SPEC AC-8): leftover temp does not block a re-export.
- [ ] AC-4: existing exporter parity and placeholder tests pass unchanged.
- [ ] AC-5: ruff and mypy clean.
- [ ] AC-6: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_parallel_export.py -v -k atomic
uv run pytest tests/test_local_sources -v -k "exporter or placeholder"
uv run ruff check src/snow_galileo/data/local_sources/exporter.py tests/test_local_sources
uv run mypy src/snow_galileo/data/local_sources/exporter.py
uv run pytest -x
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-5, AC-6..AC-8; mark DESIGN §4 step 8 ✅.
4. Summarize and propose:
   ```bash
   git add src/snow_galileo/data/local_sources/exporter.py tests/test_local_sources/test_parallel_export.py docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "fix(local-sources): write cubes atomically via .partial and rename (closes TASK-007)"
   ```
   Commit only when the user says so.
