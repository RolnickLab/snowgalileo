# Potential Future Work

Known-suboptimal designs that are **not** currently paying rent in bugs. Each entry records
the diagnosis, the fix, what blocks it, and the trigger that would make it worth doing — so a
future session can act without re-deriving the analysis.

Nothing here is scheduled. An entry earning a schedule should graduate to its own `PLAN.md`.

Last updated: 2026-12-03

______________________________________________________________________

## 1. The cube filename is the transport channel for a model input

Status: **Diagnosed, low urgency. Do it the next time the loader is already being touched and
parity is being re-baselined.**

### Symptom

`LandsatEvalDataset._tif_to_array` (`src/snow_galileo/fsc/landsat_eval.py:259-267`) parses the
cell centre lat/lon **out of the cube's filename**, then feeds it to `to_cartesian`
(`landsat_eval.py:357`) to build the model's `static_x` location channels. The filename is
therefore not metadata — it is the wire carrying a tensor into the encoder.

Consequences:

- **Renaming or copying a cube silently changes its prediction.** Nothing about that should be
  true.
- Parsing is positional (`parts[2]`, `parts[3]`) and branches on an `LC`/`LE` prefix, with a
  TODO at `landsat_eval.py:258` already admitting the convention is brittle.
- The 4 dp rounding in `layout.cell_centre_lat_lon` is a silent ~11 m quantization of a model
  input, chosen so **filenames stay compact**. A storage concern picked the precision of a
  tensor.
- Producer and consumer must derive the same string independently, or a cube becomes
  unfindable — or worse, paired with the wrong cell.

The last point was the live one and is **already fixed** (2026-07-16): the derivation is now a
single `layout.cell_centre_lat_lon`, called by the exporter, the driver, and
`PrebuiltCubeSource`, pinned by a contract test in
`tests/test_local_sources/test_filename_contract.py`. That removed the drift risk. It did not
remove the layering inversion below.

### What is *not* the problem

The UTM→4326 reprojection itself is irreducible — do not "optimize" it away.

The model needs a **global** position: `to_cartesian` maps lat/lon onto the unit sphere. The
cell grid is UTM, i.e. zone-local metres, and the Landsat archive is genuinely mixed
32611/32612 — easting 600000 in zone 11 and in zone 12 are different places on Earth. A
globally-consistent location encoding therefore *requires* leaving zone-local metres. lat/lon
is only the waypoint to xyz because pyproj speaks lat/lon. The transform is one point per
cube and is `lru_cache`d. It costs nothing.

The real defect is a **layering inversion**: a file-organization artifact carries model
semantics.

### The fix

The raster already knows. Every cube carries `crs` + `transform`; the centre is derivable from
the file itself with no side channel:

```python
with rasterio.open(tif) as src:
    x, y = src.xy(src.height // 2, src.width // 2)
    lon, lat = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True).transform(x, y)
```

The position is currently stored **twice** — once properly in the georeferencing, once lossily
in a string — and the model reads the lossy copy. This is the "native platform feature already
covers it" case: GeoTIFF georeferencing solves this and we re-solve it in the filename.

Target end state: **filename stays, semantics leave.** Keep the human-readable names — eyeballing
a cube directory is useful, and the name is a fine deterministic lookup key where a wrong guess
fails loudly with "file not found" — but have the loader take lat/lon from the transform. Then
rounding is harmless, renames are harmless, and the name is a label rather than a tensor. As a
bonus it deletes the `LC`/`LE` branch, since it works identically for GEE-era Landsat tifs.

### Alternatives considered and rejected

- **lat/lon in GeoTIFF tags** — strictly dominated. If the loader is being edited anyway, read
  the transform; do not add a second side channel.
- **Sidecar manifest (parquet/json) mapping cube → cell_id, lat, lon, day** — introduces a
  second source of truth that can drift from the directory; trades one consistency problem for
  another. Only worth it if a *catalog* is independently wanted (with ~84 GB of cubes and a
  per-day pre-flight in `PrebuiltCubeSource.missing`, plausibly — but that is a different
  motivation and should be argued on its own).
- **cell_id in the filename instead of lat/lon** — makes the cube non-self-describing, dependent
  on an external grid config matching. Worse than reading the transform.

### Blockers

1. **Bit-exact parity (the real one).** Dropping the 4 dp rounding shifts `static_x` by ~1.7e-6
   — physically meaningless (roughly 10× float32 epsilon, on a 1 km-resolution location prior)
   but enough to break bit-exactness against the GEE reference, which is what the AC-27 parity
   tests assert. Any attempt must re-baseline those, and should **measure** the embedding delta
   rather than assume it is negligible.
2. **"Downstream is sacred" (soft).** `_tif_to_array` is unmodified GEE-era code by policy. The
   change is ~6 lines and would improve both the GEE and direct-source paths, so this is a
   convention to renegotiate, not a technical barrier.

### Trigger

Do it when the loader is being modified for another reason **and** a parity re-baseline is
already on the table. Not worth a standalone change: post-consolidation this design is contained
and is not producing bugs.

______________________________________________________________________

## 2. Two band-description vocabularies for the same 308-band cube

Status: **Diagnosed. Step A (viewer reads both) is the agreed near-term unblocker; the `TS`
convention in `full_band_order()` is the agreed target end state, gated on an archive
migration.**

### Symptom

The same 308-band cube layout is described with two incompatible naming conventions, and a
third artifact carries no descriptions at all.

| Producer                                                           | Artifact                              | Convention                       | Example                                                    |
| ------------------------------------------------------------------ | ------------------------------------- | -------------------------------- | ---------------------------------------------------------- |
| `local_sources/exporter.py:391-406` (via `layout.full_band_order`) | hybrid cube `PR_*.tif`                | `<band>_t<idx>`, 0-based         | `VV_t0`, `B2_landsat_t3`, `QA60_t7`, `DEM`                 |
| `fsc/landsat_eval.py:1387-1701` (hardcoded 309-entry list)         | classic prediction `*_with_preds.tif` | `TS<n> <SENSOR> <band>`, 1-based | `TS1 S1 VV`, `TS4 LS B2`, `TS8 S2 cloud_flag`, `elevation` |
| `earthengine/eo_eval.py:485-488` (url-mode download)               | GEE cube `PR_*.tif_EPSG:*.tif`        | **none**                         | `(None, None, ...)`                                        |

The third row is the one that prompted this entry. `_export_for_polygon`'s `url` branch is a
raw `shutil.copyfileobj(r.raw, f)` of the GEE `GEO_TIFF` response. Earth Engine writes no band
descriptions and no `nodata` tag, and nothing reopens the file, so every cube produced by
`scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py` lands bare.

Verified on disk (2026-09-02):

- `data/fortress_mountain_basin_2025-04/PR_20250401_*.tif` — 308 bands, float64, EPSG:32611, 100x100, all
  descriptions `None`, `nodata=None` **despite** `img.unmask(-9999)` at `eo_eval.py:423`.
- `data/fortress_validation_classic/raw/*.tif` — identical gap, so this is a url-mode exporter
  gap, not a hybrid-vs-classic difference.
- `data/output_tifs/fortress_validation_classic/*_with_preds.tif` — 309 descriptions present,
  plus dataset tags `description` / `prediction_model` / `processing_date` / `units`.

### Why it is not merely cosmetic

`local_sources/viewer/outputs.py` parses descriptions as its **only** band catalogue:

- `cube_variables()` (`:165`) — `raise ValueError(f"cube {path.name} has no band descriptions to catalogue")`
- `cube_availability()` (`:259`) — same guard
- `band_index()` (`:203`) — resolves `(var, timestep)` to a 1-based band **by description**;
  the docstring states this is deliberate, "never an arithmetic offset", so a future band-order
  change cannot silently mis-map a variable.
- parser: `_TIMESTEP_SUFFIX = re.compile(r"_t(\d+)$")` (`:39`), used at `:192` and `:290`.

Callers: `viewer/renderers.py:583-585` (`render_cube_band`) and
`scripts/developer_scripts/bow_valley_inference_local/data_viewer.py:93`.

Consequence: **GEE-URL cubes cannot be opened in the data viewer at all** — all three entry
points raise on descriptionless input. Descriptions are a functional dependency here, not
documentation.

### What is *not* the problem

**The classic hardcoded list is not out of order.** It was diffed against
`layout.full_band_order()` on 2026-09-02: all 308 input bands agree positionally. The only
differences are naming aliases, not sequence:

| `full_band_order()` | `landsat_eval.py` list |
| ------------------- | ---------------------- |
| `state_1km_t0`      | `TS1 MODIS cloud_flag` |
| `QA60_t0`           | `TS1 S2 cloud_flag`    |
| `QA_PIXEL_t0`       | `TS1 LS cloud_flag`    |
| `B2_landsat_t0`     | `TS1 LS B2`            |
| `DEM`               | `elevation`            |
| `Map`               | `ESA Worldcover Map`   |

It is nonetheless a **drift hazard**: 309 hand-typed strings duplicating a list that
`eo_eval.py:135` already derives from `MODALITIES`. It breaks silently if a modality is added,
removed, or reordered. Replace it with the derived list whenever `landsat_eval.py` is next
touched.

**The loader is indifferent.** `LandsatEvalDataset` keys off band *position*, never
descriptions (`rioxarray.open_rasterio` at `landsat_eval.py:252`). Naming is therefore free
from the model's point of view — the constraint comes entirely from the viewer and from human
readers of the deliverable.

### The fix

Two steps, deliberately separated because they have very different blast radii.

#### Step A — the viewer accepts both conventions (agreed, near-term)

One parse helper in `viewer/outputs.py` recognising both `_t(\d+)$` and `^TS(\d+)\s+`,
normalising to the viewer's existing **0-based** timestep axis (`TS<n>` maps to `n-1`), and a
`band_index()` that tries both spellings. Roughly 15 lines, one module, no data migration.

This is safe because the viewer holds **no hardcoded variable names**. Verified: var strings
flow out of the description parse into the `data_viewer.py` dropdowns (`:379`, `:386`, `:430`)
and straight back into `band_index()`. Only a docstring at `outputs.py:213` names `"VV"` /
`"DEM"`. Nothing else needs editing.

Off-by-one to respect: `TS` is 1-based; the viewer axis is 0-based throughout
(`_ts_label` renders `"t0"`, `data_viewer.py:426` parses back with `int(label[1:])`,
`render_cube_band` labels `@ t{timestep}`). Normalise at the parse boundary and nothing
downstream moves.

#### Step B — `TS` becomes the single convention (agreed target, gated)

`layout.full_band_order()` emits `TS<n> <SENSOR> <band>`; `exporter.py` and every new GEE cube
follow; `landsat_eval.py`'s hardcoded list is deleted in favour of the derived one. One
vocabulary across input cubes, prediction tifs, and the viewer.

`TS` is the better target for three reasons:

1. **It is the customer-facing vocabulary.** `*_with_preds.tif` is the deliverable; `TS1 S1 VV`
   is legible to a stakeholder opening it in QGIS, `VV_t0` is not.
2. **It carries the sensor**, which `_t<idx>` drops. That removes the need for the
   `B2_landsat` disambiguation suffix — `TS1 S2 B2` and `TS1 LS B2` are naturally distinct —
   and it groups the viewer's variable dropdown by sensor for free.
3. **It already exists and is shipped.** Adopting it is convergence, not a third invention.

Vocabulary decisions Step B must settle explicitly (these are *not* mechanical reformatting):

- **Cloud flags keep their EE band names — DECIDED 2026-09-02.** Use `TS1 S2 QA60`,
  `TS1 MODIS state_1km`, `TS1 LS QA_PIXEL`, and accept a documented divergence from the current
  `landsat_eval.py` strings (`MODIS cloud_flag` / `S2 cloud_flag` / `LS cloud_flag`).

  Three reasons, in increasing order of force:

  1. `QA60` **is** the GEE name, not a local invention. `earthengine/s2.py:44` sets
     `S2_CLOUD_FLAG_BANDS = ["QA60"]` and `get_s2_cloud_flag` (`s2.py:64-78`) selects it
     directly off `COPERNICUS/S2_HARMONIZED`. `state_1km` and `QA_PIXEL` are likewise genuine
     product band names. `<sensor> cloud_flag` is invented in exactly one place —
     `landsat_eval.py:1423-1425` — and nowhere else in the codebase.
  2. The reconstruction is the whole point of TASK-013c. `local_sources/s2.py:279-297` packs
     `MSK_CLASSI_B00.jp2` as `opaque<<10 | cirrus<<11` **to match that GEE band bit-for-bit**,
     and `test_s2_adapter.py:492-521` gates it at >=90 % pixel-exact agreement (AC-2). The name
     is what pins down what is being reproduced.
  3. **The rename is actively misleading, not merely lossy.** The three flags are three
     unrelated 16-bit layouts, not one schema across three sensors. Observed in one cube:
     `QA60` in `{0, 1024}` (bit 10 opaque, bit 11 cirrus); `state_1km` in
     `{1033, 1545, 1801, 32777, 36872}`; `QA_PIXEL` in `{22280, 23826, 23888, 24144}`. A common
     `cloud_flag` suffix invites decoding one with another's bit layout.

  **Caveat worth carrying into any use of QA60** (measured 2026-09-02, not a design issue —
  a property of the source): QA60 is present-but-identically-zero across the whole 2022-2023
  fortress archive. Scanned 7 dates from `20220309` to `20230524`: 264 QA60 bands carry data,
  **zero** of them non-zero. `data/fortress_mountain_basin_2025-04` `20250401`: 39 of 48 bands non-zero (`1024`).
  This is ESA Processing Baseline 04.00 (2022-01-25) ceasing QA60 production, reinstated
  ~PB 05.11 in early 2024. QA60 is a usable diagnostic for 2024+ cubes and carries no
  information for the 2022-2023 ones — do not read clear-sky from it there.

- **Statics**: `DEM` vs `elevation`, `Map` vs `ESA Worldcover Map`. Statics carry no `TS`
  prefix under either convention, so the viewer parses them identically; pick one spelling and
  state it in `layout.py`.

- The `MODALITIES` loop at `eo_eval.py:135` already knows each band's owning modality, so the
  `<SENSOR>` token is derivable — do **not** hand-type a second 308-entry list. A small
  modality-to-label map (`landsat` to `LS`, `viirs_fine` to `VIIRS`, ...) is the only literal
  needed.

#### Also in scope: metadata beyond descriptions

While `eo_eval.py:485-488` is open, three gaps close in the same edit:

1. **`nodata` is unset** on every GEE-URL cube. `img.unmask(-9999)` fills the gaps but the tif
   never declares the value, so any rasterio consumer masks nothing. This is arguably a more
   serious defect than the missing descriptions. Setting it is safe for the loader:
   `rioxarray.open_rasterio` defaults to `masked=False, mask_and_scale=False`, so raw values
   are preserved.
2. **Dataset tags** mirroring `landsat_eval.py`'s: `description`, `processing_date`,
   `source="Google Earth Engine"`, `window_start` / `window_end`, `nodata_value`.
3. **Per-band tags** — `sensor`, `acquisition_date` (the real calendar date, derivable from
   `window_end` and `DAYS_PER_TIMESTEP`), `native_resolution_m` (from
   `MODALITIES[...]["original_resolution"]`). Strictly richer than the classic artifact, which
   encodes the timestep only positionally in a prose blurb. GDAL band tags do not collide with
   the description parse.

#### Where the write belongs

Preferred: **`eo_eval._export_for_polygon`, `url` branch (`:485-488`)** — reopen the downloaded
file `r+` and stamp descriptions, `nodata`, and tags. It is the single point where the file is
created, so it covers `export_from_csv_utm_native` (the
`build_aoi_cubes_gee_url.py` path) *and* the classic `export_from_csv_utm`, for about 20 lines.

Guard it: only stamp when `src.count == len(names)`, otherwise log a warning and leave the file
alone. A silent mislabel is worse than no label.

Note `cloud` and `drive` modes write to GCS/Drive and cannot be post-processed this way; they
would keep landing bare until separately addressed.

Rejected alternative: a post-pass loop inside `build_aoi_cubes_gee_url.py`. It re-reads every
cube a second time, fixes only one of the two callers, and puts a data-format contract in an
operator script instead of in the exporter that owns it.

#### Second-order fix: `crop_classic_cubes.py` drops descriptions

`scripts/developer_scripts/fortress_mountain_basin/crop_classic_cubes.py:114-122` builds
`profile = src.profile | {...}` and writes. `src.profile` does **not** carry band descriptions,
so any metadata added upstream is silently lost on crop and never reaches
`data/fsc_inference_fortress_100m_cropped`. Needs `dst.descriptions = src.descriptions` (and
the dataset tags) forwarded — one line, but without it the whole change is invisible at the end
of the chain.

### Blockers

1. **5.9 TB of existing cubes, for Step B only.** `data/bow_valley_processing` is a symlink to
   `/archive/data/ai4snow/bow_valley_processing`: **476,135 cubes, 5.9 TB**, every one carrying
   `_t<idx>` descriptions written by `exporter.py:406`. Sample verified 2026-09-02:
   `('VV_t0', 'VH_t0', 'angle_t0', ...)` through `('QA60_t7', 'QA_PIXEL_t7', 'DEM', 'slope', 'aspect', 'Map')`, `nodata=-9999.0`. A `TS`-only viewer stops reading all of them.
   Rewriting is metadata-only (`rasterio.open(path, "r+")`, no pixel touch) so it is cheap per
   file, but it is 476k opens against archive storage and wants an idempotent, resumable,
   dry-runnable migration script. **Step A exists precisely so this migration is not on the
   critical path.**
2. **Test fixtures encode the convention.** `tests/test_local_sources/test_viewer_outputs.py`
   (`:223`, `:248`), `test_viewer_output_renderers.py:49`,
   `test_tracer_end_to_end.py:146`, `test_exporter_parity.py:84-88`. The last one derives its
   index via `full_band_order().index(f"{name}_t{ts}")`, so it follows automatically once the
   list changes; the viewer fixtures need explicit both-convention cases under Step A.
3. **Vocabulary decisions above are unresolved** and should not be made mid-implementation.

### Trigger

- **Step A**: as soon as anyone needs to inspect a GEE-URL cube in the data viewer. Currently
  blocking — `data/fortress_mountain_basin_2025-04` and `data/fortress_mountain_basin` (550 cubes) are unopenable.
  Independent of Step B; no migration.
- **Metadata stamping in `eo_eval.py`** (descriptions + `nodata` + tags): next time AOI cubes
  are generated. It is additive, and the missing `nodata` is a live correctness gap on every
  cube produced so far.
- **Step B**: when an archive re-generation or migration window is already open for another
  reason. Not worth standing up a 476k-file migration on its own; Step A removes the pressure.

______________________________________________________________________

## 3. The AC-28 mask check is only tested with uniform masks

Status: **Diagnosed, test-only gap. Small, standalone; do it on `main`.**

### Symptom

`has_no_spacetime_observation` (`src/snow_galileo/inference/_loader_bridge.py:97`) decides
whether a cell is dropped to nodata. Its rule: drop only when all three **space-time** masks
are `1` everywhere; the `space`, `time` and `static` masks are ignored.

Every test feeds it uniform masks. `_masked_output(mask_value=...)` in
`tests/test_local_sources/test_inference_driver.py` sets all six masks to the same value
(`patched_loader` uses `0.0`; `test_driver_drops_fully_masked_cell_to_nodata` uses `1.0` for
cell 0). No test calls the function directly.

With uniform inputs, these wrong implementations all pass the suite:

- checking all six masks instead of the three space-time ones;
- `or` across the space-time groups instead of `and`;
- `.any()` instead of `.all()`.

### Why it matters

The real cube never looks uniform. `mask_prediction_era5` forces `t_m[-1, 3:] = 1` on every
cube (`_loader_bridge.py:90` enables `exclude_prediction_era5`), and the static masks derive
from the cell centre and are never nodata. The previous guard (fixed in `049d29bf`) failed
exactly on this mixed state and was a constant `False`. The current tests would not have
caught that bug, and would not catch its return.

### The fix

Direct unit tests on `has_no_spacetime_observation`, built from a real `MaskedOutput`:

1. Space-time all `1`, `time` mask with a forced `1`, `static` all `0`: returns `True`.
2. Space-time all `1`, `space` and `time` all `0`: returns `True` (other groups are ignored).
3. Two space-time groups all `1`, one with a single `0`: returns `False` (`and`, not `or`).
4. Space-time with one `0` pixel among the `1`s: returns `False` (`.all()`, not `.any()`).

Optionally, one integration case: an all-nodata cube through `masked_output_for_tif`, asserting
`True`. This pins the loader's polarity end to end, not only the function's logic.

### Blockers

None. The code lives on `main` (PR #83), so the tests belong there, not in a refactor branch.

### Trigger

Next change to `_loader_bridge.py`, the masking code, or the loader's `exclude_prediction_*`
flags, or before the full-run cubes are re-measured against the check.

______________________________________________________________________

## 4. The raw-processing stage is silent for hours on non-S1 sources

Status: **Requested, not diagnosed. Small, standalone.**

### Symptom

`01_process_raw_dataset.py clip-source` / `clip-all` / `process-all` log one line per source
(`clip-source`, `src/snow_galileo/data/local_sources/clip/orchestrator.py:148`) and then loop
over every product with no further output. Some sources take an hour or more, so a frozen run
and a working one look the same. S1 (`process-s1`) is not affected.

### The fix

Inside the per-product loop in `clip_one_source` (`orchestrator.py:151`):

- one log line per product: `source`, `i/n`, product name, resulting `action`, elapsed seconds;
- a running summary per source at the end (counts by action, total time). `_summarize` in the
  CLI already counts by action, so reuse it.

Log per product, not per N products: product counts are small (hundreds) and each product is
slow, so the volume is fine. A progress bar (`rich`/`tqdm`) does not mix with structlog
output and does not show up in a `nohup` log, so do not use one.

### Blockers

None.

### Trigger

The next time the clip stage is run on a new region or re-run after a clipper change.

______________________________________________________________________

## 5. Optimization pass on the local-inference pipeline

Status: **Requested, not measured. Profile before changing anything.**

### Symptom

Several stages take hours: clip (entry 4), S1 SNAP (`process-s1`), and the cube export inside
the fused build+infer sweep. The inference forward pass is not the bottleneck. The driver
measured 6.3 → 20.8 cubes/s from 1 → 4 export workers, plateauing past 4
(`src/snow_galileo/inference/driver.py:87`, `:253`), and `04_infer_bow_valley_daily_fsc.py`
already states that export, not the forward pass, dominates the sweep.

### The fix

No candidate fixes yet: nobody has measured where the time goes. Steps:

1. Add timing per stage and per modality (entry 4's per-product timing covers clip; add the
   same to the exporter, per adapter `fetch`).
2. Profile one representative day of the fused sweep (`py-spy record` on parent and workers).
3. Only then pick targets. Likely suspects, unverified: repeated opens of the same scene across
   cells (the scene adapters window per cell, see memory `s2-landsat-windowed-read-oom`), the
   4-worker plateau (I/O or GIL bound?), and cube-cache hit rate.

Any change to an adapter's `fetch` must bump `CACHE_VERSION` (`cube_cache.py:53`) and keep
the AC-27 parity tests green.

### Blockers

None technical. Profiling needs a real archive run, not the test fixtures.

### Trigger

Before the next full Bow Valley run, or when a run's wall-clock blocks iteration.

______________________________________________________________________

## 6. Virtual cubes: build on a CPU job, infer on a GPU job

Status: **Requested. Half built: the per-day store exists; cubes are still materialized, and
build and inference run in one process.**

### Goal

Split the local-inference pipeline into two SLURM jobs:

1. **CPU job (long):** archive → cache. Fills every block the requested `(cell, day)` cubes
   need. No GPU, no cube tifs.
2. **GPU job (short):** cache → `MaskedOutput` → model → daily FSC COGs. Never touches the raw
   or clipped archive.

Chained with `sbatch --dependency=afterok:<cpu_job>`. A "cube" becomes virtual: the key
`(cell_id, window_end)`, resolved against the cache and the grid.

### Symptom

- **GPU held during CPU work.** The fused sweep (`04_infer_bow_valley_daily_fsc.py` without
  `--cubes-only`) assembles cubes and runs the model in one process, so a GPU allocation sits
  idle for the export, which dominates the sweep (entry 5).
- **Storage.** The only split available today is `03_export` (CPU) + `--cubes-only` (GPU),
  which materializes every cube as a 308-band `PR_*.tif`. Consecutive days share 7 of 8
  timesteps, so the cubes hold each day's data about 8 times over: 476,135 cubes, 5.9 TB in
  `data/bow_valley_processing` (entry 2), against a 14 GB per-day cache. Growth is linear in
  cells × days, with that ~8× constant.

### What already exists

- **The per-day store.** `CubeCache` (`src/snow_galileo/data/local_sources/cube_cache.py`)
  stores each dynamic block per `(modality, cell, day)` as `.npz`, built specifically to avoid
  the 8× duplication. `adapter.fetch(cell, day)` does not depend on the window, so one block
  serves all 8 windows that include its day (`exporter.py:349-354`).
- **The cell location.** `layout.cell_centre_lat_lon(cell)` derives the lat/lon from the grid
  cell. The grid CSV (`configs/bow_valley/cube_cells.csv`) plus the day list already identify
  every virtual cube. No pointer file or manifest is needed to carry the location.

### The gaps

1. **Statics are not cached.** `_assemble` refetches DEM/slope/aspect/WorldCover on every cube
   (`exporter.py:331-335`). A GPU job that must not touch the archive needs them in the cache:
   one entry per cell, day-independent.
2. **No cache-only assembly.** `export` always goes through the adapters on a miss and always
   writes a tif (`exporter.py:372-416`). The GPU side needs an assembly that reads the cache
   only and **fails on a miss**. Falling back to the adapters would need the archive, SNAP and
   the S1 cache on the GPU node, and would quietly turn the GPU job back into a CPU job.
3. **The loader only takes a file**, and reads two model inputs from its **name**: lat/lon
   (`landsat_eval.py:259-267`, entry 1) and the prediction month (`month_array_from_file`,
   `:225`). The driver reaches it via `masked_output_for_tif(path)`
   (`inference/_loader_bridge.py:58`).
4. **No completeness pre-flight.** The CPU job can stop partway. The GPU job must check per day
   that every block of every cell is present and skip incomplete days whole, as
   `--cubes-only` already does for missing cubes (`missing_cubes.txt`).
5. **Eviction must be off in the build job.** Day-frontier eviction prunes past
   `max_entries`; the cache is now the deliverable, so the build job must never evict.

### The fix

GPU side, simplest first:

- **Option A, no loader change (do this first).** The GPU job assembles each cube from the
  cache and writes it as a tif to node-local disk (`$SLURM_TMPDIR`), named with the existing
  `build_cube_filename`. It feeds the tif to `masked_output_for_tif`, then deletes it. Bit-exact
  with today by construction: same bytes, same filename, same loader. Cost: one ~12 MB local
  write + read per cube, on local SSD, against a forward pass that runs at ~20 cubes/s.
- **Option B, loader seam (only if A's round-trip shows up in the entry 5 profile).** Split
  `_tif_to_array` into "read the file" and "array + lat/lon + month → `DatasetOutput`", and
  build the `MaskedOutput` in memory. Parity holds as long as the caller passes the same
  4 dp lat/lon from `cell_centre_lat_lon`. This touches the "downstream is sacred" loader;
  entry 1 becomes a follow-up, not a blocker.

CPU side: a build command (a flag on `03_export` or a new subcommand) that runs the adapters
for every `(cell, day)` in the run, caches dynamic blocks and statics, writes no tifs, and
evicts nothing. It parallelizes across SLURM array tasks by **day range**; per-cell
directories plus atomic writes keep concurrent tasks from clobbering each other.

### Blockers

1. **File count on the cluster (likely the real blocker).** The cache stores one file per
   `(modality, cell, day)`. The full grid is ~18k cells (`cube_cells.csv`), so with ~9
   modalities and ~100 days that is on the order of **10^7 files**. DRAC file-count quotas sit
   around 10^5 to 10^6 per filesystem, and Lustre handles millions of small files badly.
   Measure the real count first. If confirmed, pack the store into **one file per day**
   (e.g. zarr or HDF5, holding all cells and modalities for that day). That is also the
   literal "one cube per day" layout, and it gives array tasks a natural one-task-per-file
   write boundary. This means changing `CubeCache`'s storage format, so bump `CACHE_VERSION`.
2. **Viewer and `PrebuiltCubeSource` read materialized cubes.** Keep a "materialize days X..Y"
   path (Option A's assembly with a persistent `out_dir`) for debugging and the viewer Cube tab.
3. **CPU cost on the GPU job is unmeasured.** Cache reads, stacking and normalization run on the
   GPU job's CPUs. Request enough CPUs per GPU; measure before sizing.
4. **Option B only:** loader change under the "downstream is sacred" policy; re-run AC-27.

### Trigger

Before running the local pipeline on a SLURM cluster, or before the next full Bow Valley run.
Measure blocker 1 first, since it decides the cache's storage format.

______________________________________________________________________

## 7. `docs/agents/KNOWLEDGE.md` does not scale to a team or to agents

Status: **Requested. Diagnosed below; the best-practice research is not done.**

### Symptom

Measured 2026-11-30:

- **One file, 406 lines, ~4.5k words**, mixing four kinds of content: GEE-era domain notes,
  dated decisions ("Decided 2026-06-01", "user-ruled"), gotchas, and long incident write-ups
  (S1 dropout, S3 scale factor, sinusoidal shear).
- **Nothing loads it.** There is no repo `CLAUDE.md` / `AGENTS.md` and no `.claude/rules/`.
  It reaches an agent only through one person's user-level `~/CLAUDE.md` rule. A
  collaborator's agent never sees it.
- **14 `[[...]]` links point into one person's private Claude auto-memory**
  (`~/.claude/projects/.../memory/`), which is not in the repo. They are dead links for
  everyone else, and the same facts are kept in two places that drift apart.
- **Stale.** 13 paths still use the pre-rename `src/data/`, `src/fsc/`, `src/inference/`
  layout; line 1 names the `ablations` branch; the last section says `scr/snow_galileo`.
- **One author in history** (`git log`): there is no review or ownership. Entries are
  appended, never pruned.

### Direction (to verify by research before acting)

Split by **where the reader is working**, not into one file per fact with frontmatter.
Frontmatter only pays when a tool reads it; otherwise it is decoration on a file sprawl.
Candidates, simplest first:

1. **Repo-level entry point.** A short checked-in `CLAUDE.md` (or `AGENTS.md`, which other
   agent tools also read) that names the hard invariants and points to the topic files. This
   alone fixes "nothing loads it".
2. **Topic files next to the code they describe.** For example, the clip gotchas go with
   `clip/`, the cube cache rules with `cube_cache.py`, and the TASK-016 invariants with the
   loader bridge. Options: nested `CLAUDE.md` per package directory (loaded when an agent works
   there), or Claude Code's path-scoped rules (`.claude/rules/*.md` with a `paths:` glob in
   the frontmatter). The second is the one case where frontmatter does real work. Confirm
   current behaviour in the Claude Code docs before choosing.
3. **Decisions become ADRs** (`docs/adr/NNNN-*.md`, one decision each, with status and
   date). That gives the "decided / superseded" history a home and stops it bloating the
   gotcha files.
4. **Incident write-ups move to `docs/agents/bugs/`** (already exists) or to the ADRs; the
   topic file keeps one line plus a link.
5. **Personal memory stays personal.** Shared facts get promoted into the repo files; the
   `[[...]]` links are replaced by repo-relative links.

Questions the research must answer: how nested `CLAUDE.md` and path-scoped rules are actually
loaded (and their token cost), whether `AGENTS.md` is needed for collaborators on other
tools, and how comparable multi-person repos keep these files short (review on PR, an owner
per file, pruning).

### Blockers

1. Agreeing with collaborators on the layout. It changes how everyone's agents get context.
2. The migration is one manual pass: re-verify every entry against current code (13 stale paths
   prove some are wrong), and drop what the code or tests already state.

### Trigger

Before a second person or agent starts working in the repo regularly, or the next time an
entry is added and the file grows past about 500 lines.

______________________________________________________________________

## 8. Archive-gated tests bypass the fixture resolver and skip silently

Status: **Diagnosed 2026-12-03. Deferred.**

### Symptom

`tests/_archive_fixtures.py` states "No adapter test reads `data/` directly" and resolves data
under `tests/fixtures/{clipped,archive}/`. Four test files ignore it:

| File                                                     | Path read                                            | Anchor       |
| -------------------------------------------------------- | ---------------------------------------------------- | ------------ |
| `tests/test_clip_dataset.py:34`                          | `data/bow_valley_selection_raw`                      | `REPO_ROOT`  |
| `tests/test_local_sources/test_cube_cache_wiring.py:28`  | `data/clipped_bow_valley_selection_raw`              | CWD-relative |
| `tests/test_local_sources/test_exporter_parity.py:43`    | `data/clipped_bow_valley_selection_raw`              | CWD-relative |
| `tests/test_local_sources/test_landsat_adapter.py:42-43` | `data/clipped_bow_valley_selection_raw/landsat{8,9}` | CWD-relative |

`test_s1_parity.py:67-71` also builds `tests/fixtures/archive/sentinel1_snap/...` by hand instead
of going through the resolver.

Consequences:

- **Silent skip reads as green.** A worktree or CI runner without `data/` skips ~25 tests,
  including the AC-27 exporter parity, and the run still passes. Measured on `plan-grid-crs`:
  385 passed / 25 skipped without the data, 410 passed / 0 skipped with it.
- **CWD-relative paths** skip when pytest runs from any directory other than the repo root.

Workaround in use: symlink the two `data/*raw` directories and `tests/fixtures/archive` from
the main checkout. The `tests/fixtures/archive/` ignore rule has a trailing slash and does not
match a symlink, so `/tests/fixtures/archive` goes in `.git/info/exclude`.

### The fix

Route all four through `tests/_archive_fixtures.py` (or at least anchor on `REPO_ROOT`), and
make the absence visible: a session-end summary of archive skips, or an opt-in marker
(`-m archive`) that fails instead of skipping when the data is missing.

### Blockers

None. The clipped-archive tests need the full clip layout, which may not fit the
`fixtures/clipped/` slim excerpts; check before moving them.

### Trigger

Next change to these test files, or when CI is expected to run the parity tests.
