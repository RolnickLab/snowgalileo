# TASK-006: Make `04` infer only from cubes on disk

## 1. Goal

`04_infer_bow_valley_daily_fsc.py` always reads prebuilt cubes; it never builds cubes or touches
the cube cache.

## 2. Context & References

- **Plan section:** DESIGN §2 call-tree diff (`04 main`), §4 step 7; SPEC FR-9, AC-13, AC-14.
- **Upstream tasks:** TASK-002, TASK-003
  - TASK-002: `InferenceGridDriver(*, cube_source: PrebuiltCubeSource | LocalSourceExporter, model, grid, days, out_dir, device="cpu", batch_size=8, fsc_px_per_cell=10, read_workers=1)`; no `export_workers`.
  - TASK-003: 04's `_resolve_days` already delegates to `windows.parse_days`.
- **Key files:**
  - `scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py`:
    remove `--cubes-only`, `--cache-policy`, the `LocalSourceExporter` branch,
    `resolve_cache_policy` / `CachePolicy` imports, and the `--cube-dir only applies with --cubes-only` check. Always build `PrebuiltCubeSource(cube_dir=cube_dir or cube.cubes_dir)` (default-then-override, no ternary), run `_complete_days`, then the
    driver. Keep `--cube-config`, `--config`, `--limit`, `--dates`, `--dates-file`,
    `--cube-dir`, `--read-workers`. Rewrite the module docstring ("Two cube sources" section
    goes; say cubes come from `03`).
  - `src/snow_galileo/inference/model.py`: `build_model(infer)` (monkeypatch in tests).
- **Relevant skills:** `software-dev`, `ml`.

## 3. Subtasks

- [ ] 1. Write CLI tests (same location as TASK-005): `--cubes-only` and `--cache-policy reuse`
  rejected as unknown options; with an empty tmp `cube_dir`, the run exits non-zero and
  writes `missing_cubes.txt` (`build_model` monkeypatched to a stub) (Red).
- [ ] 2. Remove the options and the exporter branch (Green).
- [ ] 3. (to confirm) Move `build_model` after `_complete_days` so a run with no complete day
  fails before loading the checkpoint.
- [ ] 4. Refactor: docstring and examples.

## 4. Requirements & Constraints

- **Technical:** No import of `LocalSourceExporter` or `cube_cache_cli` left in 04.
- **Business:** Incomplete days are still skipped whole and listed; no partial COG.
- **Out of scope:** Precedence and run file (stage 02).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-13): `--cubes-only` and `--cache-policy` rejected.
- [ ] AC-2 (SPEC AC-14): no complete day exits non-zero and writes `missing_cubes.txt`.
- [ ] AC-3: `grep -n "LocalSourceExporter\|cache_policy\|cubes_only" <04 script>` returns
  nothing.
- [ ] AC-4: ruff and mypy clean.
- [ ] AC-5: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/scripts -v -k infer
grep -n "LocalSourceExporter\|cache_policy\|cubes_only" scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py   # expect no output
uv run python scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py --help
uv run ruff check scripts/developer_scripts/bow_valley_inference_local tests
uv run pytest -x
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-9, AC-13, AC-14; mark DESIGN §4 step 7 ✅.
4. Summarize and propose:
   ```bash
   git add scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py tests/ docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "feat(bow-valley): 04 infers from prebuilt cubes only (closes TASK-006)"
   ```
   Commit only when the user says so.
