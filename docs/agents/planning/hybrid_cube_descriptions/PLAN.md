# PLAN: Hybrid Cube Band Descriptions and Metadata

## 1. Problem & Why

Hybrid-pipeline cubes built via `build_aoi_cubes_gee_url.py` (`eo_eval.py` `url` mode) land on disk with no band descriptions (`None`), no declared GeoTIFF `nodata` tag (despite `img.unmask(-9999)`), and no dataset or per-band metadata tags. Because `viewer/outputs.py` catalogues cube bands strictly from descriptions and `list_cubes()` only accepts local-pipeline filenames (`PR_*_SC*.tif`), hybrid cubes cannot be opened in the data viewer at all, and rasterio consumers do not automatically mask `-9999` fill pixels.

At the same time, the classic prediction writer (`landsat_eval.py:_predict_and_store_output`) maintains a hand-typed 309-entry list of `TS1..TS8` band descriptions that duplicates `MODALITIES` / `eo_eval` and can silently drift, while local-source cubes use a separate 0-based `<band>_t<idx>` convention across a 5.9 TB / 476k-cube Bow Valley archive.

## 2. Outcome & Success Criteria

- [ ] A single derived helper builds the 308 classic `TS1..TS8 <SENSOR> <band>` and static band descriptions (plus per-band metadata) directly from `MODALITIES` and `eo_eval` band lists, matching `landsat_eval.py:1387-1695` entry-for-entry and falling back to raw product band names for any future unspecified modality or band.
- [ ] `EarthEngineExporterEval._export_for_polygon` (`url` mode) stamps band descriptions, `nodata=-9999`, dataset tags, and per-band tags onto the temp download file before atomic rename, with a band-count guard (`src.count == len(descriptions)`).
- [ ] `LandsatEval._predict_and_store_output` replaces its hardcoded 309-entry `band_descriptions` list with the shared derived helper plus the band-309 FSC prediction description, producing identical 309 descriptions.
- [ ] Downstream inference loading (`LandsatEvalDataset`, `infer_aoi_cubes.py`, `_loader_bridge.py`) reads stamped GEE-URL cubes identically (raw pixel arrays preserved; `rioxarray.open_rasterio` defaults to `masked=False`).
- [ ] `viewer/outputs.py` (`cube_variables`, `cube_availability`, `band_index`) parses both `TS<1..N> <var>` (normalised to 0-based `0..N-1` at the parse boundary) and `<var>_t<0..N-1>`, keeping the viewer UI timestep axis 0-based (`t0..t7`).
- [ ] `viewer/outputs.py:list_cubes` lists both local (`PR_<YYYYMMDD>_<lat>_<lon>_SC<cc>.tif`) and GEE-URL (`PR_<YYYYMMDD>_<lat>_<lon>.tif_<crs>.tif`) cube filenames so hybrid cube folders open directly in the viewer.
- [ ] Existing local-source cubes (`_t<idx>` descriptions) continue to load and render identically; `local_sources/exporter.py` and `layout.full_band_order()` remain unchanged.
- [ ] `mypy` and `pytest` pass with no regressions.

## 3. Constraints

- **Archive compatibility:** The 5.9 TB / 476,135-cube Bow Valley archive uses `_t<idx>` descriptions; local exporter and viewer support for `_t<idx>` must not break.
- **No circular imports:** `local_sources/layout.py` imports `earthengine/eo_eval.py`. The shared metadata helper must live in `eo_eval.py` or a neutral module under `snow_galileo.data`, never in `local_sources/layout.py`.
- **Atomic download guarantee:** Commit `a336f32b` writes `url`-mode downloads to `.download-*.part` before renaming into place. Metadata stamping must preserve this guarantee so an interrupted download or failed write never leaves a partial or unlabeled `*.tif*` file on disk.
- **Loader parity:** `LandsatEvalDataset` keys off band position with `masked=False`; stamping metadata and `nodata=-9999` must not alter decoded tensor values.
- **GEE quota:** Automated tests use synthetic local GeoTIFF fixtures and mocks; no live Earth Engine calls in CI.

## 4. Non-goals

- Changing `local_sources/layout.py` (`full_band_order()`) or `local_sources/exporter.py` to emit `TS` descriptions (deferred until a future archive migration window).
- Migrating the 476k-cube Bow Valley archive.
- Providing a backfill CLI script for already-downloaded bare GEE-URL cubes on disk.
- Stamping cubes exported via GEE `cloud` or `drive` modes (those write directly to GCS or Google Drive).
- Changing viewer UI timestep labels from 0-based (`t0..t7`) to 1-based (`TS1..TS8`).
- Changing `LandsatEvalDataset._tif_to_array` or cube filename conventions.
- Changing `landsat_eval.py`'s existing `new_attrs` prose or `nodata` handling beyond replacing the hardcoded `band_descriptions` list and preventing `rioxarray`'s `long_name` band-count clash when reading stamped 308-band cubes (to confirm).

## 5. Stages

| #   | Slug                   | Goal                                                                                                                                                                  | Done when                                                                                                                                                                                                                                  | Depends on | Status |
| --- | ---------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- | ------ |
| 01  | gee-url-metadata       | Derive classic `TS` descriptions + cube metadata from `MODALITIES`, stamp GEE-URL cubes atomically before rename, and deduplicate `landsat_eval.py`'s hardcoded list. | Shared helper matches all 308 classic descriptions; `eo_eval.py` `url` mode stamps descriptions, `nodata=-9999`, dataset tags, and per-band tags atomically with band-count guard; `landsat_eval.py` uses the helper; tests and mypy pass. | -          | active |
| 02  | viewer-dual-convention | Extend `viewer/outputs.py` to parse both `TS<1..N>` and `_t<0..N-1>` descriptions and list GEE-URL cube filenames (`PR_*.tif_EPSG:*.tif`).                            | `list_cubes`, `cube_variables`, `cube_availability`, `band_index`, and `render_cube_band` work on both stamped GEE-URL cubes and legacy `_t<idx>` local cubes with 0-based viewer timesteps; tests and mypy pass.                          | 01         | later  |

## 6. Stage Contracts

### 01 -> 02

- **01 provides:**
  - Stamped GEE-URL GeoTIFF cubes named `PR_<YYYYMMDD>_<lat>_<lon>.tif_<crs>.tif` containing:
    - 308 band descriptions: dynamic bands formatted `TS<n> <SENSOR> <band>` (1-based `n` from `1` to `NUM_TIMESTEPS`, matching `landsat_eval.py:1387-1691`, e.g. `TS1 S1 VV`, `TS1 LS B2`, `TS1 MODIS cloud_flag`), followed by un-prefixed statics (`elevation`, `slope`, `aspect`, `ESA Worldcover Map`).
    - `nodata = -9999` (`NO_DATA_VALUE`).
    - Dataset tags: `description`, `processing_date`, `source`, `window_start`, `window_end`, `nodata_value`.
    - Per-band tags: `sensor`, `source_band`, `timestep` (dynamic only, 1-based), `acquisition_date` (dynamic only, ISO `YYYY-MM-DD`), `native_resolution_m`.
  - Shared derived band-description helper under `snow_galileo.data`, consumed by both `eo_eval.py` and `landsat_eval.py`.
- **02 requires of 01:**
  - Every dynamic band description matches `^TS([1-9]\d*)\s+(.+)$` with a unique variable string `<SENSOR> <band>` per timestep, and no static band description matches `^TS\d+\s+` or `_t\d+$`.
  - `nodata` is written as `-9999` so `cube_availability` detects fill bands cleanly.
  - Per-band and dataset GDAL tags do not collide with or alter `src.descriptions`.
- **Frozen:**
  - Exact classic `TS<1..8> <SENSOR> <band>` and static (`elevation`, `slope`, `aspect`, `ESA Worldcover Map`) band description strings.
  - Existing local cube `_t<0..7>` band descriptions and `PR_<YYYYMMDD>_<lat>_<lon>_SC<cc>.tif` filenames.
  - GEE-URL cube filename format `PR_<YYYYMMDD>_<lat>_<lon>.tif_<crs>.tif`.
  - Viewer internal timestep axis remains 0-based (`0..N-1`, UI labels `t0..t7`).
- **Open:**
  - Exact module placement and Python API of the Stage 01 metadata helper (decided in Stage 01 DESIGN).
  - Internal parsing helper API in `viewer/outputs.py` and filename regex details for GEE-URL CRS suffixes (decided in Stage 02 DESIGN).

## 7. Parking Lot

- Unify `local_sources/layout.py` (`full_band_order()`) and `local_sources/exporter.py` onto `TS` descriptions, paired with an idempotent migration script for the 5.9 TB / 476k-cube Bow Valley archive (Step B in `potential_future_work.md` section 2).
- Small idempotent CLI backfill script to retroactively stamp already-downloaded bare GEE-URL cubes on disk (e.g. `data/fortress_mountain_basin*`).
- Set `nodata=-9999` and fix the "8 days before" prose typo in `landsat_eval.py:_predict_and_store_output` (`*_with_preds.tif`).
- Post-download metadata stamping for GEE `cloud` and `drive` export modes.
- Surface per-band tags (`acquisition_date`, `source_band`, `native_resolution_m`) in the data viewer metadata card.
- Update `docs/agents/planning/upcoming/potential_future_work.md` section 2 status and remove its stale `crop_classic_cubes.py` note after this plan ships.

## 8. Decisions & Learnings

- 2026-12-04: Target GEE-URL band descriptions match classic `landsat_eval.py` (`TS1..TS8 <SENSOR> <band>`, `MODIS/S2/LS cloud_flag`, `elevation`, `slope`, `aspect`, `ESA Worldcover Map`) for uniformity with classic outputs; future unspecified modalities/bands default to raw product band names.
- 2026-12-04: Classic pipeline metadata is insufficient on input cubes (none) and incomplete on `*_with_preds.tif` (no `nodata`, no per-band tags, no `window_start`/`window_end`), so GEE-URL cubes stamp descriptions + `nodata=-9999` + dataset tags + per-band tags.
- 2026-12-04: `landsat_eval.py`'s hardcoded 309-entry `band_descriptions` list will be replaced with the shared derived helper in Stage 01.
- 2026-12-04: Existing local exporter (`_t<idx>`) and Bow Valley archive stay untouched; backfill of bare GEE-URL cubes on disk is deferred to Parking Lot.
- 2026-12-04: Viewer stays 0-based (`t0..t7`) in UI, normalising `TS1..TS8` at parse boundary, and `list_cubes` will accept GEE-URL filenames (`PR_*.tif_EPSG:*.tif`).
- 2026-12-04: Split into two stages (`01-gee-url-metadata` -> `02-viewer-dual-convention`).
- 2026-12-04: Stamp metadata on `.download-*.part` before atomic rename in `_write_atomically` so no unlabeled `*.tif*` ever lands on disk.
- 2026-12-04: On band-count mismatch (`src.count != len(descriptions)`), log a warning and skip stamping rather than raising or mislabelling.
- 2026-12-04: Include per-band `source_band` tag (raw EE band name, e.g. `QA60`, `state_1km`, `QA_PIXEL`, `B2_landsat`, `DEM`, `Map`) alongside `sensor`, `timestep`, `acquisition_date`, and `native_resolution_m` so classic `cloud_flag` descriptions do not hide distinct 16-bit layouts.
- 2026-12-04: Dataset tags are `description`, `processing_date`, `source="Google Earth Engine"`, `window_start`, `window_end`, and `nodata_value`.
- 2026-12-04: Keep `landsat_eval.py` edits surgical (replace hardcoded `band_descriptions` list only; defer `nodata` and prose typo to Parking Lot).
- 2026-12-04: Update `docs/hybrid_inference_pipeline.md` (and `potential_future_work.md` section 2) to reflect stamped metadata and viewer support.
- 2026-12-04 (to confirm): Strip stale `long_name` from `new_attrs` in `landsat_eval.py:_predict_and_store_output` before `new.rio.to_raster(outfile)` because `rioxarray.open_rasterio` populates `attrs["long_name"]` with 308 entries on stamped input cubes and raises `RioXarrayError` when writing the 309-band prediction stack.
