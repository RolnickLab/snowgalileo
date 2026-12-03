# TASK-009: Update docs for the build/infer split

## 1. Goal

Operator docs and tribal knowledge describe `03` as the only cube builder and `04` as
cubes-only, with no stale `--window-end`, `--cubes-only` or `export_workers` instructions.

## 2. Context & References

- **Plan section:** DESIGN §4 step 10; PLAN §2 docs criterion.
- **Upstream tasks:** TASK-005, TASK-006, TASK-007, TASK-008
  - TASK-005: `03 export [--dates | --dates-file] [--workers N] [--limit N] [--cache-policy ...]`;
    no `--window-end`; workers default from `CubeSettings.export_workers` (8).
  - TASK-006: `04` flags: `--cube-config --config --limit --dates --dates-file --cube-dir --read-workers`; no `--cubes-only`, no `--cache-policy`.
  - TASK-007: cubes written to `cubes/.partial/<name>` then renamed.
  - TASK-008: prune rescans the cache dir each day.
- **Key files:**
  - `docs/local_data_processing.md`: lines ~79, ~279-290 (`--window-end`), ~358 and ~433
    (`export_workers` in `inference_full_run.yaml`), any fused-mode text.
  - `docs/agents/KNOWLEDGE.md`: TASK-015 bullet ("Inference driver/mosaic"), cube-cache
    eviction bullet (prune is now correct mid-run), cache-policy bullet (`04` no longer takes
    `--cache-policy`).
  - `data/BOW_VALLEY_DATA_LAYOUT.md`: check for `04` building cubes.
  - `CHANGES.md` if present: one line per change.
- **Relevant skills:** `documentation`.

## 3. Subtasks

- [ ] 1. Grep for stale mentions and list them.
- [ ] 2. Update each doc; keep it short (no history narration).
- [ ] 3. Note that old `inference_*.yaml` `export_workers` values are now ignored; pass
  `--workers` to `03`.

## 4. Requirements & Constraints

- **Technical:** No em dashes. Diátaxis placement unchanged.
- **Out of scope:** Run-file docs (stage 02); `run_map.md` (untouched per PLAN).

## 5. Acceptance Criteria

- [ ] AC-1: the grep below returns only intentional mentions (e.g. a "removed" note).
- [ ] AC-2: mdformat passes on touched files.

## 6. Testing & Validation

```bash
grep -rn "cubes-only\|cubes_only\|window-end\|export_workers\|fused" docs/local_data_processing.md docs/agents/KNOWLEDGE.md data/BOW_VALLEY_DATA_LAYOUT.md
uv run pre-commit run mdformat --files docs/local_data_processing.md docs/agents/KNOWLEDGE.md data/BOW_VALLEY_DATA_LAYOUT.md
```

## 7. Completion Protocol

1. Check off every AC in Section 5.
2. Run all Section 6 commands; confirm expected output.
3. Update this file; mark DESIGN §4 step 10 ✅.
4. Summarize and propose:
   ```bash
   git add docs/ data/BOW_VALLEY_DATA_LAYOUT.md docs/agents/planning/bow-valley-run-config/01-split-build-infer/
   git commit -m "docs(bow-valley): describe 03 as cube builder, 04 as cubes-only (closes TASK-009)"
   ```
   Commit only when the user says so.
