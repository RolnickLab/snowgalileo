# TASK-008: Make the cube-cache prune see entries written by workers

## 1. Goal

During a multi-day build, the parent's day-frontier prune fires once the cache on disk passes
its cap, including entries written by pool workers.

## 2. Context & References

- **Plan section:** DESIGN §3 Known Risks (prune never fires within a run), §4 step 9; SPEC FR-4,
  AC-5.
- **Upstream tasks:** none
- **Key files:**
  - `src/snow_galileo/data/local_sources/cube_cache.py`: `CubeCache.__init__` sets
    `self._order = self._scan_existing()` once (`rglob("*.npz")` sorted by mtime).
    `prune_before_day(current_day, *, window_days)` returns 0 when
    `len(self._order) <= self.max_entries`, else deletes entries whose key day is
    `< current_day - window_days`. Workers write through their own `CubeCache` instances, so
    the parent's `_order` never grows.
  - `tests/test_local_sources/test_cube_cache.py`: existing prune tests (lazy no-op under cap,
    frontier removal, never evicts live window).
  - Evidence: `data/bow_valley_processing/full_run/scratch/full_run2.log` (10 day pools, 0
    prunes); `full_run3_resume.log` (1 prune, 2 176 515 removed, at start).
- **Relevant skills:** `software-dev`, `root-cause-analysis`.

Change: first line of `prune_before_day` refreshes `self._order = self._scan_existing()`, then
the existing logic runs unchanged.

## 3. Subtasks

- [ ] 1. Write `test_prune_counts_entries_written_by_another_instance`: cache A on an empty root
  with a small cap; cache B on the same root `put`s entries for old and live days past the
  cap; `A.prune_before_day(live_day, window_days=7)` removes the old ones and keeps the live
  ones (Red: today it returns 0).
- [ ] 2. Add the rescan (Green).
- [ ] 3. Refactor: update the method docstring (index refreshed from disk each call; cost is one
  directory walk).

## 4. Requirements & Constraints

- **Technical:** Reuse `_scan_existing`; no new index structure.
- **Business:** Never evicts the live window; still parent-only; still lazy under the cap.
- **Out of scope:** Faster scanning (e.g. per-day shard dirs).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-5): cross-instance entries are counted and dead ones pruned.
- [ ] AC-2: existing `test_cube_cache.py` tests pass unchanged.
- [ ] AC-3: ruff and mypy clean.
- [ ] AC-4: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_cube_cache.py -v
uv run ruff check src/snow_galileo/data/local_sources/cube_cache.py tests/test_local_sources/test_cube_cache.py
uv run mypy src/snow_galileo/data/local_sources/cube_cache.py
uv run pytest -x
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-4, AC-5; mark DESIGN §4 step 9 ✅.
4. Summarize and propose:
   ```bash
   git add src/snow_galileo/data/local_sources/cube_cache.py tests/test_local_sources/test_cube_cache.py docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "fix(cube-cache): rescan disk before pruning so worker entries count (closes TASK-008)"
   ```
   Commit only when the user says so.
