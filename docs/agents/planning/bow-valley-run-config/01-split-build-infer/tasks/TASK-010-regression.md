# TASK-010: Prove byte-identical output on the test-run baseline

## 1. Goal

Cubes built by the new `03` and daily FSC written by the new `04` are byte-identical to the
existing `test_run` outputs.

## 2. Context & References

- **Plan section:** DESIGN §3 regression; SPEC AC-16, AC-17, AC-18.
- **Upstream tasks:** TASK-005, TASK-006, TASK-007, TASK-008, TASK-009
  - TASK-005: `03 export --config <cube.yaml> [--dates|--dates-file] [--limit N] [--workers N] --cache-policy {prompt,reuse,overwrite}`.
  - TASK-006: `04 --cube-config <cube.yaml> --config <inference.yaml> [--cube-dir DIR]`.
  - TASK-007/008: atomic writes and prune rescan; must not change bytes.
- **Key files / data:**
  - Baseline: `data/bow_valley_fast_processing/test_run/cubes/` (65 955 cubes =
    21 985 cells x 3 days, 2025-04-06..08) and `test_run/daily_fsc/fsc_2025040{6,7,8}.tif`.
  - Configs: `configs/bow_valley/cube_test_run.yaml` (`processing_root: data/bow_valley_fast_processing/test_run`, mode B, inset 5000),
    `configs/bow_valley/inference_test_run.yaml` (`out_dir` set explicitly to the baseline
    `daily_fsc`, so it must be overridden).
  - Env overrides still win over YAML in stage 01: `CUBE_PROCESSING_ROOT`, `INFER_OUT_DIR`.
  - Memory: Dec test_run == June full_run byte-for-byte (prior regression baseline).
- **Relevant skills:** `ml`, `geospatial`.

**Never point a run at the baseline paths**: `03` overwrites cubes.

## 3. Subtasks

- [ ] 1. FSC: run `04` over the baseline cubes into scratch; `cmp` the 3 COGs.
- [ ] 2. Cubes: run `03 --limit 200` into a scratch `processing_root` for the 3 days; `cmp` the
  600 cubes against same-named baseline cubes. Check `.partial/` is empty afterwards.
- [ ] 3. Run the full suite.
- [ ] 4. Record commands, wall times and results in Section 7 of this file.

## 4. Requirements & Constraints

- **Technical:** GPU (`device: cuda`); ~1 h for step 1.
- **Business:** Baseline directories are read-only for this task.
- **Out of scope:** Full 65 955-cube rebuild.

## 5. Acceptance Criteria

- [ ] AC-1 (SPEC AC-16): 3 COGs byte-identical.
- [ ] AC-2 (SPEC AC-17): 600 cubes byte-identical; `.partial/` empty.
- [ ] AC-3 (SPEC AC-18): full suite passes.

## 6. Testing & Validation

```bash
S=data/bow_valley_fast_processing/regression_stage01   # scratch on the data disk: ~7 GB of cubes
B=data/bow_valley_fast_processing/test_run

# 1. FSC from existing cubes
INFER_OUT_DIR=$S/daily_fsc uv run python scripts/developer_scripts/bow_valley_inference_local/04_infer_bow_valley_daily_fsc.py \
  --cube-config configs/bow_valley/cube_test_run.yaml --config configs/bow_valley/inference_test_run.yaml \
  --cube-dir $B/cubes
for d in 20250406 20250407 20250408; do cmp $S/daily_fsc/fsc_$d.tif $B/daily_fsc/fsc_$d.tif && echo "fsc $d OK"; done

# 2. Cubes, 200 cells x 3 days
CUBE_PROCESSING_ROOT=$S/proc uv run python scripts/developer_scripts/bow_valley_inference_local/03_export_bow_valley_cube.py \
  export --config configs/bow_valley/cube_test_run.yaml --limit 200 --cache-policy overwrite
n=0; bad=0; for f in $S/proc/cubes/PR_*.tif; do n=$((n+1)); cmp -s "$f" "$B/cubes/$(basename "$f")" || bad=$((bad+1)); done; echo "cubes=$n mismatched=$bad"
ls -A $S/proc/cubes/.partial | wc -l   # expect 0

# 3. Suite
uv run pytest
```

Expected: three `fsc ... OK`; `cubes=600 mismatched=0`; `0`; suite green.

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Record here: commands run, wall times, outputs.
3. Check off SPEC AC-16..AC-18; mark DESIGN §4 step 11 ✅; stage-close steps per PLAN.
4. Summarize and propose:
   ```bash
   git add docs/agents/planning/bow-valley-run-config/
   git commit -m "test(bow-valley): byte-identical regression for build/infer split (closes TASK-010)"
   ```
   Commit only when the user says so.
