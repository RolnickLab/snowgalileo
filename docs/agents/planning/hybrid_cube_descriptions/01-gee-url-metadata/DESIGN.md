# DESIGN: 01 gee-url-metadata

## 1. 🎯 Scope & Context

GEE-URL cubes written by `EarthEngineExporterEval._export_for_polygon` (`url` mode, called by `build_aoi_cubes_gee_url.py` and classic `export_from_csv_utm`) currently land on disk with `descriptions=(None, ...)`, `nodata=None` (despite `img.unmask(-9999)`), and no dataset or per-band GDAL tags. Meanwhile, `LandsatEval._predict_and_store_output` duplicates the 308 input band names in a hand-typed 309-entry list (`landsat_eval.py:1387-1697`) that can drift from `MODALITIES`. Constraints: preserve the atomic temp-file download invariant from commit `a336f32b`, keep `local_sources/layout.py` and `local_sources/exporter.py` (`_t<idx>`) untouched, avoid circular imports (`layout.py` imports `eo_eval.py`), preserve bit-exact decoded tensors in `LandsatEvalDataset` (`rioxarray.open_rasterio` with `masked=False`), and honour the `PLAN.md` Stage 01 -> 02 contract.

## 2. 🧠 Architectural Approach (Trade-offs & Strategy)

```diff
 src/snow_galileo/data/
+  cube_metadata.py
+    BandMetadata (frozen dataclass: description, sensor, source_band,
+                  native_resolution_m, timestep, acquisition_date; .to_gdal_tags())
+    build_cube_band_metadata(*, window_start=None, num_timesteps=NUM_TIMESTEPS,
+                             days_per_timestep=DAYS_PER_TIMESTEP) -> list[BandMetadata]
+    classic_cube_band_descriptions(*, num_timesteps=NUM_TIMESTEPS) -> list[str]
+    build_cube_dataset_tags(*, window_start, window_end, no_data_val=NO_DATA_VALUE,
+                            source="Google Earth Engine", processing_date=None) -> dict[str, str]
+    stamp_cube_metadata(*, path, window_start, window_end, no_data_val=NO_DATA_VALUE,
+                        source="Google Earth Engine", processing_date=None) -> bool
 src/snow_galileo/data/earthengine/eo_eval.py
   module import guard:
+    assert derived dynamic/static source_band sequence == EO_ALL_DYNAMIC_IN_TIME_BANDS / EE_SPACE_BANDS
   _write_atomically(stream, local_path,
+                    post_write: Callable[[Path], None] | None = None)
     write stream -> tmp_path (.download-*.part)
+    if post_write is not None: post_write(tmp_path)   # runs before atomic rename
     tmp_path.replace(local_path)
   EarthEngineExporterEval._export_for_polygon (mode == "url")
     _write_atomically(stream=r.raw, local_path=local_path,
+                      post_write=stamp_cube_metadata(...))
 src/snow_galileo/fsc/landsat_eval.py
   LandsatEval._predict_and_store_output
+    new_attrs.pop("long_name", None)                  # prevents RioXarrayError on stamped 308-band cubes
-    band_descriptions = ["TS1 S1 VV", ... 309 literals ...]
+    band_descriptions = [*classic_cube_band_descriptions(), _FSC_PREDICTION_BAND_DESCRIPTION]
 docs/hybrid_inference_pipeline.md
+  document stamped band descriptions, nodata=-9999, dataset and per-band tags
 tests/
+  test_cube_metadata.py                               # tracer, unit, contract, rioxarray parity
   test_eo_eval_download.py
+    post_write hook success + failure cleanup tests
```

- **Pattern: single-source pure metadata derivation + atomic pre-publish stamping (Functional Core / Imperative Shell).** All naming, alias resolution, timestep date math, and GDAL tag formatting live as pure functions in a new module `src/snow_galileo/data/cube_metadata.py` (to confirm). Only `stamp_cube_metadata` performs file I/O (`rasterio.open(path, "r+")`).
- **Single Responsibility & Dependency Direction (SOLID):** `cube_metadata.py` depends only on `snow_galileo.data.config` (`MODALITIES`, `NUM_TIMESTEPS`, `DAYS_PER_TIMESTEP`, `NO_DATA_VALUE`) and the leaf modality band constants (`S1_BANDS`, `S2_BANDS`, ..., `EE_WC_BANDS`), never on `eo_eval.py` or `local_sources/layout.py`. Both `eo_eval.py` and `landsat_eval.py` import `cube_metadata.py`, eliminating circular imports and removing the 309-line drift hazard in `landsat_eval.py`.
- **Canonical ordering without duplication:** `build_cube_band_metadata` iterates `MODALITIES` filtered by `active and export` and groups modalities in the exact canonical `shape_type` order (`s_t_h_x`, `s_t_m_x`, `s_t_l_x`, `t_x`, `clouds` for dynamic; `sp_x` for static). Each band's sensor label comes from a small modality-to-sensor map (fallback `modality.upper()`), and classic display aliases (`_landsat` suffix strip, cloud flags -> `cloud_flag`, `DEM` -> `elevation`, `Map` -> `ESA Worldcover Map`) come from a small alias table (fallback: raw band name). An import-time assertion in `eo_eval.py` verifies exact positional equality of `source_band` against `EO_ALL_DYNAMIC_IN_TIME_BANDS` and `EE_SPACE_BANDS`.
- **Atomic pre-rename stamping via `post_write` hook:** `_write_atomically` takes an optional `post_write: Callable[[Path], None] | None = None` callback invoked after the download stream is closed and before `tmp_path.replace(local_path)`. Empirically verified with the repo's rasterio/GDAL stack: `rasterio.open(".download-*.part", "r+")` writes `nodata`, band descriptions, dataset tags, and per-band tags directly inside the GeoTIFF IFD with zero `.aux.xml` sidecar files, so `tmp_path.replace(local_path)` publishes a complete, self-contained GeoTIFF atomically.
- **Required compatibility fix in `landsat_eval.py` (to confirm):** Empirically verified that `rioxarray.open_rasterio` populates `data.attrs["long_name"]` with a 308-tuple on a stamped cube; when `_predict_and_store_output` appends band 309 and copies `new_attrs = data.attrs.copy()`, `new.rio.to_raster(outfile)` raises `RioXarrayError: Number of names in the 'long_name' attribute does not equal the number of bands`. Stripping `new_attrs.pop("long_name", None)` before `to_raster` fixes this cleanly while keeping the `landsat_eval.py` edit surgical.
- **Window length derivation (to confirm):** `stamp_cube_metadata` computes `num_timesteps = ((window_end - window_start).days // DAYS_PER_TIMESTEP) + 1` (validating `window_end >= window_start`), which yields 8 for standard 8-day windows (`window_start = window_end - 7 days`) and stays accurate if `_export_for_polygon` is ever invoked with another window length.
- **Rejected alternatives:**
  1. *Post-processing loop in `build_aoi_cubes_gee_url.py`:* misses classic `export_from_csv_utm` / `export_from_csv_wgs84` / `export_from_filename_for_folder` callers, splits format invariants into an operator script, and reopens cubes after publication (breaking atomicity).
  2. *Putting the helper inside `local_sources/layout.py`:* `layout.py` imports `eo_eval.py`, so `eo_eval.py` importing `layout.py` would create a circular import and couple the GEE package to `local_sources`.
  3. *Setting `new_attrs["long_name"]` in `landsat_eval.py` instead of `pop` + `set_band_description`:* `pop("long_name", None)` preserves the existing explicit rasterio `set_band_description` path and works identically whether the input cube is bare or stamped.
- **Accepted trade-offs:** One extra in-place GeoTIFF header open (`r+`) per downloaded cube (~1-2 ms on local disk vs ~2,100 ms GEE download wall time, negligible); `cloud` and `drive` export modes remain unstamped (documented Non-goal).

## 3. 🛡️ Verification & Failure Modes (FMEA)

**Test Strategy**

- **Tracer-bullet integration test (Red first):** Write a synthetic 308-band `float64` GeoTIFF (mimicking a bare GEE `GEO_TIFF` download with `-9999` fill values, `nodata=None`, `descriptions=(None, ...)`) into an `io.BytesIO` stream, run `_write_atomically` with the `stamp_cube_metadata` `post_write` callback for `window_start=2025-03-25`, `window_end=2025-04-01`, and assert on the published file:
  - exact 308 classic `TS1..TS8` + static descriptions;
  - `src.nodata == -9999.0`;
  - dataset tags (`description`, `processing_date`, `source`, `window_start`, `window_end`, `nodata_value`);
  - representative per-band tags (`sensor`, `source_band`, `timestep`, `acquisition_date`, `native_resolution_m`) across S1, S2, LS, cloud flags (`QA60`, `state_1km`, `QA_PIXEL`), and statics (`DEM`, `Map`);
  - zero leftover `.part` or `.aux.xml` files in the output directory;
  - bit-exact `rioxarray.open_rasterio` raw array parity (`np.array_equal` before vs after stamping).
- **Unit tests (`tests/test_cube_metadata.py`):**
  - Golden contract test pinning all 308 strings returned by `classic_cube_band_descriptions()` against the exact classic `landsat_eval.py` sequence and asserting positional alignment with `eo_eval.EO_ALL_DYNAMIC_IN_TIME_BANDS` + `EE_SPACE_BANDS`.
  - Unspecified modality/band fallback test: verify a synthetic future modality/band defaults to `<MODALITY.upper()> <raw_band>` (dynamic) or `<raw_band>` (static) without error.
  - Per-band date math test: `TS1` -> `window_start`, `TS8` -> `window_end`, statics carry no `timestep`/`acquisition_date`; `window_end < window_start` raises `ValueError`.
  - Band-count mismatch guard test: `stamp_cube_metadata` on a 10-band GeoTIFF logs a warning, returns `False`, leaves `descriptions` and `nodata` untouched, and does not raise.
- **Boundary / download atomicity tests (`tests/test_eo_eval_download.py`):**
  - `_write_atomically` with a `post_write` that raises (simulating corrupt/non-GeoTIFF GEE response bytes) cleans up `.download-*.part` and leaves zero files in `tmp_path` (to confirm).
  - `_export_for_polygon` (`mode="url"`) with mocked `create_ee_image` + `requests.get` (mocking only external GEE/HTTP boundaries per mocking strategy) delivers a stamped 308-band cube on disk.
- **Classic stacking regression test (`tests/test_cube_metadata.py`):**
  - Stack a 309th prediction band onto a stamped 308-band GeoTIFF using the exact `rioxarray` + `new_attrs.pop("long_name", None)` + `classic_cube_band_descriptions()` pattern from `landsat_eval.py`, asserting no `RioXarrayError` and exact 309 band descriptions.
- **Regression gate:** `uv run pytest -m "not slow"`, `uv run mypy src tests`, `uv run ruff check src tests`.

**Known Risks**

- **Corrupt / HTML 200 response from GEE:** If Earth Engine returns non-GeoTIFF bytes with HTTP 200, `rasterio.open(tmp_path, "r+")` raises `RasterioIOError` inside `post_write`, causing `_write_atomically` to delete the `.part` file and abort publishing a corrupt cube (to confirm).
- **Unexpected band count from future `MODALITIES` / GEE mismatch:** Handled by `dst.count != len(band_meta)` guard (logs `structlog` warning, skips stamping, leaves cube unlabeled rather than mislabelled).
- **GDAL `.aux.xml` sidecar risk:** Verified empirically on current rasterio/GDAL stack that GTiff `r+` writes descriptions, `nodata`, and tags inside the TIFF IFD with zero sidecar files; pinned by the tracer test asserting directory contents after rename.
- **Multi-threaded GEE downloads (`max_workers=16`):** Each worker thread operates on an independent temp file and calls only pure metadata builders; no shared mutable state.
- **`rioxarray` `long_name` mismatch in `landsat_eval.py`:** Mitigated by `new_attrs.pop("long_name", None)` and pinned by a dedicated regression test.
- **Security surface:** No credentials, secrets, or user-supplied paths executed in `cube_metadata.py`; GDAL tag values are strictly derived from internal config constants and typed `datetime.date` objects (no raw network strings written to TIFF tags).

## 4. 📋 Granular Implementation Steps

1. **Create `src/snow_galileo/data/cube_metadata.py` and tracer + unit tests (`tests/test_cube_metadata.py`)**: write the Red tracer and pure-function unit tests first, then implement `BandMetadata`, `build_cube_band_metadata`, `classic_cube_band_descriptions`, `build_cube_dataset_tags`, and `stamp_cube_metadata` (including band-count guard and `structlog` warning).
2. **Extend `_write_atomically` and wire `EarthEngineExporterEval._export_for_polygon` (`url` mode) in `src/snow_galileo/data/earthengine/eo_eval.py`**: add `post_write` hook tests (success + corrupt-download cleanup) and mocked-boundary `_export_for_polygon` test in `tests/test_eo_eval_download.py`, add import-time band-order assertion, and wire `stamp_cube_metadata` into `_export_for_polygon`.
3. **Deduplicate `landsat_eval.py:_predict_and_store_output` and guard `long_name`**: add regression test for stacking band 309 onto a stamped 308-band cube, replace the 309-entry literal list with `classic_cube_band_descriptions()`, and strip stale `long_name` from `new_attrs` before `to_raster`.
4. **Update `docs/hybrid_inference_pipeline.md` and run full Stage 01 validation gate**: document stamped metadata (`TS1..TS8` descriptions, `nodata=-9999`, dataset and per-band tags) and run `uv run pytest -m "not slow"`, `uv run mypy src tests`, and `uv run ruff check src tests`.

## 5. ⏭️ Next Step

> Shall I proceed to Phase 2: SPEC creation?
