# Hybrid Inference Pipeline — AOI Cubes via GEE + Local FSC Inference

How to produce daily fractional-snow-cover (FSC) COGs over an arbitrary AOI using
the **hybrid** pipeline: cubes are downloaded from Google Earth Engine (GEE), then
the finetuned model is run **locally** over them. This is the counterpart to the
fully-local `docs/local_data_processing.md` pipeline — use this one when you do not
have the raw sensor archive on disk but do have GEE access.

> **Two commands, one hand-off.** Step 1 downloads cubes; step 2 runs inference over
> them. They are split on purpose — download is slow, network-bound and GEE-throttled;
> inference is local, fast, and re-run constantly (new checkpoint, new threshold, mosaic
> fix). **The cubes on disk plus the cube CSV are the entire contract between the two.**

Scripts live in `scripts/developer_scripts/fortress_mountain_basin/`. Both are thin
Typer CLIs run with `uv run python …`.

## At a glance

| #   | Stage           | Script                       | Output                                                                 |
| --- | --------------- | ---------------------------- | ---------------------------------------------------------------------- |
| 1   | Build cubes     | `build_aoi_cubes_gee_url.py` | cube CSV + `data/<tifs-folder>/PR_<date>_<lat>_<lon>.tif_<crs>.tif`    |
| 2   | Daily FSC infer | `infer_aoi_cubes.py`         | one `fsc_YYYYMMDD.tif` per day (100 m px, cell CRS, COG, nodata −9999) |

```
build_aoi_cubes_gee_url.py  --aoi … --cell-crs … --start-date … --end-date … --tifs-folder … --out-csv …
        │  cube CSV  (date, crs, center_lat, center_lon, min_x, min_y, max_x, max_y)
        │  cube dir  (data/<tifs-folder>/PR_{date}_{lat:.16f}_{lon:.16f}.tif_{crs}.tif)
        ▼
infer_aoi_cubes.py          --cube-csv … --cube-dir … --out-dir …
        │  fsc_YYYYMMDD.tif  (one stitched COG per day)
```

The cube CSV is the **single source of truth** for step 2: the grid, each cube's
filename, and the cell centre in true degrees are all derived from it. Inference never
re-tiles the AOI, so the mosaic grid cannot drift from the grid the cubes were built on.

## Requirements

### 1. Python environment

`uv` manages the project. All commands are `uv run python …` — no manual venv activation.

### 2. Model checkpoint (step 2 only)

Step 2 loads the finetuned `EncoderWithHead` named in `configs/bow_valley/inference.yaml`:

```
checkpoint: logging_checkpoints/snowgalileo_finetune/clouds_pretrained_42_lfdciemu.pth
```

The checkpoint is **required** — if it is absent the script fails loudly with
`FileNotFoundError` rather than silently initialising random weights (an all-random sweep
produces a plausible-looking but meaningless COG). Confirm it resolves before running:

```
ls -l logging_checkpoints/snowgalileo_finetune/clouds_pretrained_42_lfdciemu.pth
```

If it lives elsewhere, override rather than edit the YAML:
`INFER_CHECKPOINT=/path/to/model.pth uv run python …`.

### 3. Google Cloud + Earth Engine (step 1 only)

Step 1 calls `ee.Initialize(project=EE_PROJECT, …)`. Two things must be true:

- **An Earth-Engine-enabled GCP project.** Set via the `EE_PROJECT` env var; it defaults
  to `ee-marlena` (`src/snow_galileo/data/config.py:232`). The account you authenticate
  with must be **registered for Earth Engine** and have access to that project
  (https://console.cloud.google.com/earth-engine).

  ```
  export EE_PROJECT=your-ee-enabled-project     # skip to use the ee-marlena default
  ```

- **Credentials.** `get_ee_credentials()` (`src/snow_galileo/data/earthengine/utils.py:21`)
  picks one of two paths:

  1. **Service account** — if `GCP_SA_KEY` holds a service-account key JSON, it is used
     directly (best for headless/server runs).

  2. **Application Default Credentials (ADC)** — otherwise it falls back to the persistent
     `gcloud` credential. Set this up once, interactively:

     ```
     gcloud auth application-default login      # in a Claude Code session: ! gcloud auth application-default login
     gcloud config set project your-ee-enabled-project
     ```

  Sanity check auth + project before a full run:

  ```
  uv run python -c "import ee; ee.Initialize(); print(ee.Number(1).getInfo())"   # prints 1 when good
  ```

Downloaded cubes land under `DATA_FOLDER/<tifs-folder>`, where `DATA_FOLDER` is the
repo's `data/` directory (`config.py:244`). `--tifs-folder` is a folder **name** (it may
contain subdirs, e.g. `my_aoi/cubes`), not an absolute path.

## Step 1 — build cubes

Tiles the AOI into a gapless 1 km lattice in `--cell-crs` (the **Mode B** tiler), writes the
cube CSV, then downloads one 8-day, 308-band cube per `(cell, day)` in GEE `url` mode.

```
uv run python scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py \
  --aoi data/fortress_mountain_basin_aoi.geojson \
  --cell-crs EPSG:32611 \
  --days data/fortress_mountain_basin/date_file.txt \
  --tifs-folder fortress_mountain_basin \
  --out-csv configs/fortress_basin/cube_cells.csv
```

For a contiguous range, replace `--days …` with `--start-date 2025-04-01 --end-date 2025-04-30`.

`--aoi` also takes a STAC Item. `data/aoi_swi_example.json` is one (Valais, Switzerland, 1,254
cells): its geometry is lon/lat, and its `proj:code` (EPSG:2056) is the grid of its assets, so
pass the grid CRS yourself:

```
uv run python scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py \
  --aoi data/aoi_swi_example.json \
  --cell-crs EPSG:2056 \
  --start-date 2026-02-15 --end-date 2026-02-15 \
  --tifs-folder swi_cubes --out-csv configs/aoi_cubes/swi_cells.csv --dry-run
```

Key options:

| Option          | Default                            | Notes                                                                                                                |
| --------------- | ---------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `--aoi`         | (required)                         | GeoJSON or STAC Item, single Polygon, any declared CRS (reprojected to lon/lat). A STAC `proj:code` is ignored.      |
| `--cell-crs`    | (required)                         | Projected metre CRS of the grid and cubes, as an EPSG code, e.g. `EPSG:32611` (UTM 11N) or `EPSG:2056` (Swiss LV95). |
| `--start-date`  | `None`                             | First window-end day, `YYYY-MM-DD`, inclusive. Needs `--end-date`.                                                   |
| `--end-date`    | `None`                             | Last window-end day, `YYYY-MM-DD`, inclusive.                                                                        |
| `--days`        | `None`                             | File of `YYYY-MM-DD` dates, one per line, no blank lines. Overrides `--start-date/--end-date`.                       |
| `--tifs-folder` | `aoi_cubes`                        | Download folder **name** under `data/`.                                                                              |
| `--out-csv`     | `configs/aoi_cubes/cube_cells.csv` | Where the cube CSV is written.                                                                                       |
| `--mode`        | `url`                              | `url` (download) / `cloud` / `drive`. `url` is the hybrid default.                                                   |
| `--max-workers` | `16`                               | Parallel download threads (`url` only). Bounded by the GEE request quota: see gotcha 5.                              |
| `--limit`       | `None`                             | Cap CSV rows for a smoke run.                                                                                        |
| `--check-gcp`   | `False`                            | Skip already-exported tifs (needs a configured bucket).                                                              |
| `--dry-run`     | `False`                            | Write the CSV only; do not touch Earth Engine.                                                                       |
| `--yes`         | `False`                            | Export without the confirmation prompt above 1,000 cubes (non-interactive jobs).                                     |

**Smoke first.** Verify the CSV before spending quota:

```
# CSV only, no download:
uv run python scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py \
  --aoi data/fortress_mountain_basin_aoi.geojson \
  --cell-crs EPSG:32611 \
  --start-date 2025-04-01 --end-date 2025-04-01 \
  --tifs-folder fortress_smoke --out-csv configs/aoi_cubes/fortress_smoke.csv --dry-run

# then one real cube:
… --start-date 2025-04-01 --end-date 2025-04-01 --tifs-folder fortress_smoke --limit 1
```

### Cost: time and GEE quota

A run exports `cells × dates` cubes. Measured on 2026-12-03 on the Valais AOI
(`data/aoi_swi_example.json`, EPSG:2056, window ends 2026-02-15 to 2026-02-19):

| `--max-workers` | Wall time per cube (50 / 150 cubes) | Per 1,000 cubes | Peak requests/min |
| --------------- | ----------------------------------- | --------------- | ----------------- |
| 4               | 10.7 s / 8.9 s                      | ~2.5 h          | not measured      |
| 8               | 6.1 s / –                           | ~1.7 h          | ~1,000            |
| 16 (default)    | 3.1 s / 2.1 s                       | ~35 min         | ~2,600            |

Wall time scales linearly with workers up to 16. Small runs are slower per cube because the
last workers sit idle. GEE compute is ~17 EECU-s per cube (~4.7 EECU-h per 1,000 cubes): 7,500
EECU-s over 455 cubes on 6 dates. Single runs ranged from 12 to 20 EECU-s per cube, varying with
the date, not with the worker count.

GEE noncommercial quotas apply per project and reset on the 1st of each month:

| Tier        | Monthly quota | Cubes per month |
| ----------- | ------------- | --------------- |
| Community   | 150 EECU-h    | ~32,000         |
| Contributor | 1,000 EECU-h  | ~210,000        |

Estimates for the Valais AOI (1,254 cells):

| Run                              | Cubes  | Wall time (16 workers) | EECU-h | Community | Contributor |
| -------------------------------- | ------ | ---------------------- | ------ | --------- | ----------- |
| 1 date                           | 1,254  | ~45 min                | ~5.9   | 3.9%      | 0.6%        |
| 4 weeks, every day (28 dates)    | 35,112 | ~20 h                  | ~166   | ~110%     | ~17%        |
| 4 weeks, every 8th day (4 dates) | 5,016  | ~3 h                   | ~24    | ~16%      | ~2.4%       |

On a Community quota the EECU budget is the limit (4 weeks of daily dates does not fit in one
month); on a Contributor quota it is wall time.
Consecutive dates have overlapping 8-day
windows, so a daily run uses each scene up to 8 times; one date every 8 days covers the same
period with non-overlapping windows, if one FSC map per window is enough.

Every run prints the estimate for its own cube count and `--max-workers`. Above 1,000 cubes the export asks for
confirmation first; pass `--yes` to skip it in a non-interactive job.

**Interrupted or partial runs.** Rerun the same command: cubes already in `--tifs-folder` are
skipped by file name (a rerun of 5 downloaded cubes took 4 s and started no export). A failed
download (e.g. HTTP 429) is logged and skipped, not retried, so rerun until the export reports
`0/N started`. Each cube is downloaded to a temp file (`.download-*.part`) and renamed when
complete, so an interrupted run never leaves a truncated cube; a hard kill can leave a stray
`.part` file, which is safe to delete.

Cost per cube grows with the number of scenes in each 8-day window, so expect variation
between seasons and regions. The GEE console's usage figures lag by several minutes or
more.

## Step 2 — run inference

Reads the cubes, runs the model batched, and stitches the per-cell FSC patches into one
daily COG with `DailyMosaicWriter`.

```
uv run python scripts/developer_scripts/fortress_mountain_basin/infer_aoi_cubes.py \
  --cube-csv configs/fortress_basin/cube_cells.csv \
  --cube-dir data/fortress_mountain_basin \
  --out-dir data/fortress_mountain_basin/daily_fsc \
  --device cuda
```

Key options:

| Option         | Default                                 | Notes                                                                                          |
| -------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `--cube-csv`   | `configs/fortress_basin/cube_cells.csv` | The CSV step 1 wrote (single source of truth).                                                 |
| `--cube-dir`   | `data/fortress_mountain_basin`          | Where step 1 downloaded the cubes.                                                             |
| `--out-dir`    | `data/outputs/aoi_fsc`                  | Daily FSC COG output dir.                                                                      |
| `--config`     | `configs/bow_valley/inference.yaml`     | Checkpoint, eval config, batch size, device.                                                   |
| `--device`     | config value (`cuda`)                   | Override, e.g. `cpu`. **No automatic CPU fallback** — set `cpu` explicitly on a GPU-less host. |
| `--batch-size` | config value (`16`)                     | Cells per forward pass; override for VRAM.                                                     |
| `--limit-days` | `None`                                  | Process the first N days only (smoke run).                                                     |

**Smoke on CPU first** to isolate plumbing bugs from CUDA/VRAM ones:

```
… --device cpu --batch-size 5 --limit-days 1
```

Output: one `fsc_YYYYMMDD.tif` per day — a single-band float32 COG in the cell CRS, 100 m px,
nodata −9999. For the Fortress AOI (25 cells over a 5×5 km area) each mosaic is 50×50 px.

## Worked example — Fortress Mountain Basin (verified run)

The pipeline was run end to end with the two commands above, over
`data/fortress_mountain_basin_aoi.geojson` for the 19 dates in
`data/fortress_mountain_basin/date_file.txt` (2022-03-09 to 2023-05-24):

- **Cube CSV** (`configs/fortress_basin/cube_cells.csv`): 25 cells × 19 dates = 475 rows.
- **Cubes** (`data/fortress_mountain_basin/`): **475** cubes, each 100×100 px, 308 bands,
  EPSG:32611.
- **FSC** (`data/fortress_mountain_basin/daily_fsc/`): **19** daily COGs, 50×50 px. Spot
  check of `fsc_20220309.tif`: all 2500 px valid (no interior nodata), values in
  `[0.019, 1.000]`, mean ≈ 0.89.

A second, partial run lives in `data/fortress_mountain_basin_2025-04/`: CSV
`configs/fortress_basin/cube_cells_2025-04.csv` (same 25 cells, 2025-04-01 to 2025-04-30, 750
rows), but only 2025-04-01 to 04-03 were downloaded (75 cubes) and no FSC was produced.

## Things to know (gotchas)

1. **Cubes are always 100×100 (no export buffer).** An oversized cube is randomly cropped
   to 100×100 by the loader's **unseeded** `np.random.choice` offset
   (`dataset.subset_image`), so a 108×108 cube yields a prediction for a randomly shifted
   window — silently misregistered by up to 80 m, differently on every tile and every day.
   Step 1 pins the export buffer to 0 for this reason (the underlying exporter's 40 m
   default is overridden), and step 2 guards it: `_check_cube_shape` refuses to run on any
   cube that is not exactly 100×100.

2. **A missing cube is a hard failure, not a hole.** If any `(cell, day)` cube is absent
   from `--cube-dir`, step 2 aborts that run rather than writing a partial day. A mosaic
   with a nodata hole renders as a plausible COG that nothing downstream can tell is
   incomplete. Re-run step 1 for the missing date.

3. **Inputs are normalized — do not regress this.** The local inference path applies the
   same `Normalizer(std=True, …)` (from `configs/normalizing_dict.json`) that the GEE/eval
   path uses. An earlier version skipped normalization and fed the encoder raw physical
   units against a std-normalized checkpoint — every FSC output was invalid-but-plausible.
   The Fortress run above post-dates that fix. If you regenerate `normalizing_dict.json`
   for a new dataset, you silently mis-normalize this (and every) existing checkpoint — the
   dict is a frozen training-time constant, not fitted at inference.

4. **Filename mismatch is handled by read-only symlinks.** The GEE exporter names cubes
   `PR_{date}_{lat:.16f}_{lon:.16f}.tif_{crs}.tif` (doubled extension), which the
   loader cannot parse. Step 2 symlinks each cube (read-only, into a `TemporaryDirectory`
   deleted on exit) to a loader-parsable name whose lat/lon come **from the CSV**. No cube
   on disk is renamed or moved.

5. **Workers are bounded by the GEE request quota.** Each cube makes many Earth Engine API
   requests: 16 workers peaked at ~2,600 requests/min against the default project quota of
   6,000/min. Wall time scales linearly with `--max-workers` up to 16, the default. Above
   that it is unmeasured, and near the quota GEE answers 429, which the exporter logs and
   skips (see "Interrupted or partial runs"). Check the project's quota (Cloud console, IAM &
   Admin, Quotas & System Limits, Earth Engine API) before raising it, and lower it when
   other jobs share the project.

6. **The seam guard is a bare `assert`.** `DailyMosaicWriter` asserts tiles are
   non-overlapping (`mosaic.py`). Do not run step 2 under `python -O` — `-O` strips asserts.

## Output QC — do not skip

Green plumbing does not mean a correct result. Before trusting a mosaic, check:

- **Values in `[0, 1]`.** Anything outside means the sigmoid/head config is wrong.
- **No `-9999` blocks in the interior.** A nodata block is a fully-masked cell — investigate,
  don't accept it.
- **Extent matches the AOI**, and the snow pattern is physically plausible against terrain
  (snow on the basin and upper slopes, less in the treed valley). A plausible-looking but
  *spatially shifted* pattern is the failure mode gotcha #1 warns about.
