# TASK-004: Move `export_workers` from `InferenceSettings` to `CubeSettings`

## 1. Goal

The number of cube-export workers is a cube-build setting, read by `03`, and no longer an
inference setting.

## 2. Context & References

- **Plan section:** DESIGN §2 accepted trade-offs, §4 step 5; SPEC FR-10, AC-15.
- **Upstream tasks:** none
- **Key files:**
  - `src/snow_galileo/data/local_sources/settings.py`: `CubeSettings` (env prefix `CUBE_`,
    `extra="ignore"`, frozen); `InferenceSettings` (env prefix `INFER_`, `extra="ignore"`) has
    `export_workers: Annotated[int, Field(gt=0)] = 8` and its docstring entry.
  - `tests/test_local_sources/test_cube_settings.py`.
  - `configs/bow_valley/inference_full_run.yaml` sets `export_workers: 14` (left untouched; it
    must still load).
  - `configs/bow_valley/*.yaml` stay untouched (PLAN constraint); old cube configs get the
    default.
- **Relevant skills:** `software-dev`.

Target: `CubeSettings.export_workers: Annotated[int, Field(gt=0)] = 8`, docstring entry moved
with it; field and docstring removed from `InferenceSettings`.

## 3. Subtasks

- [ ] 1. Write tests: `CubeSettings` default is 8; YAML value is loaded; `0` is rejected;
  `InferenceSettings.from_yaml(configs/bow_valley/inference_full_run.yaml)` still loads and has
  no `export_workers` attribute (Red).
- [ ] 2. Move the field (Green).
- [ ] 3. Fix any remaining reader of `infer.export_workers` (04 after TASK-002 should have none;
  grep to confirm).

## 4. Requirements & Constraints

- **Technical:** Keep `Field(gt=0)` validation.
- **Business:** Old YAMLs keep loading (`extra="ignore"`).
- **Out of scope:** Reading it in 03 (TASK-005).

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-15): default 8, YAML override, `0` rejected, old inference YAML loads.
- [ ] AC-2: `grep -rn "infer.export_workers\|InferenceSettings.*export_workers" src scripts`
  returns nothing.
- [ ] AC-3: ruff and mypy clean.
- [ ] AC-4: Test suite passes with no regressions.

## 6. Testing & Validation

```bash
uv run pytest tests/test_local_sources/test_cube_settings.py -v
grep -rn "infer.export_workers" src scripts   # expect no output
uv run ruff check src/snow_galileo/data/local_sources/settings.py tests/test_local_sources/test_cube_settings.py
uv run mypy src/snow_galileo/data/local_sources/settings.py
uv run pytest -x
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; check off SPEC FR-10, AC-15; mark DESIGN §4 step 5 ✅.
4. Summarize and propose:
   ```bash
   git add src/snow_galileo/data/local_sources/settings.py tests/test_local_sources/test_cube_settings.py docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "refactor(settings): move export_workers to CubeSettings (closes TASK-004)"
   ```
   Commit only when the user says so.
