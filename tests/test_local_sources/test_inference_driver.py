"""Tests for the Stage-2 inference orchestration (TASK-015).

Covers ``src/snow_galileoinference/{windows,mosaic,driver}.py``:

- **windows** — sliding 8-day window + inference-day enumeration (pure date math).
- **DailyMosaicWriter** (AC-28, AC-29) — per-day FSC COG in EPSG:32611, disjoint
  seams, NN-only placement, all-masked → nodata, coverage-fraction tag.
- **InferenceGridDriver** (AC-31) — iterates the caller-resolved ``days`` × all in-AOI
  cells, never the legacy CSV ``date`` column.

Everything is synthetic: a tiny untrained ``EncoderWithHead`` (or a stub model)
and a placeholder/monkeypatched exporter, so the suite needs **no** GPU and **no**
checkpoint — mirroring ``test_tracer_end_to_end.py``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import rasterio
import torch

from snow_galileo.data.config import NO_DATA_VALUE, NUM_TIMESTEPS
from snow_galileo.data.local_sources.base import GridCell
from snow_galileo.inference.mosaic import DailyMosaicWriter
from snow_galileo.inference.windows import eight_day_window, inference_days
from snow_galileo.masking import MaskedOutput

_CRS = "EPSG:32611"

# A 1 km cell at 100 m FSC px → 10×10 block per cell.
_CELL_M = 1_000.0
_FSC_PX = 10
_BASE_X = 450_000.0
_BASE_Y = 5_621_000.0


def _cell(cell_id: int, col: int, row: int) -> GridCell:
    """Build a 1 km UTM cell at grid position ``(col, row)`` (row grows south)."""
    min_x = _BASE_X + col * _CELL_M
    max_y = _BASE_Y - row * _CELL_M
    return GridCell.from_utm_bounds(
        cell_id=cell_id,
        min_x=min_x,
        min_y=max_y - _CELL_M,
        max_x=min_x + _CELL_M,
        max_y=max_y,
        crs=_CRS,
    )


def _masked_output(*, mask_value: float) -> MaskedOutput:
    """Build a minimal ``MaskedOutput`` whose six masks are uniformly ``mask_value``.

    The loader's convention is ``0 = valid, 1 = masked`` (``landsat_eval.py:630-631``), so
    ``0.0`` stands for a fully observed cell and ``1.0`` for one with no observation at
    all. Fakes must be real ``MaskedOutput``s: the guard reads named fields, and the bug
    it guards against survived precisely because a plain-tuple double could disagree with
    the loader's polarity without anything failing.

    Args:
        mask_value: The value every mask tensor is filled with.

    Returns:
        A 13-field ``MaskedOutput`` of one-element tensors; the inputs are unused by the
        stub model.
    """
    tensor_list = [
        *[torch.zeros(1) for _ in range(6)],
        *[torch.full((1,), mask_value) for _ in range(6)],
        torch.zeros(1, dtype=torch.long),
    ]

    return MaskedOutput(*tensor_list)


# --------------------------------------------------------------------------- #
# windows.py
# --------------------------------------------------------------------------- #


def test_eight_day_window_is_ascending_and_ends_at_window_end() -> None:
    """``eight_day_window`` yields ``NUM_TIMESTEPS`` ascending days ending at d."""
    window_end = date(2025, 4, 6)
    days = eight_day_window(window_end)

    assert len(days) == NUM_TIMESTEPS == 8
    assert days == sorted(days)
    assert days[-1] == window_end
    assert days[0] == date(2025, 3, 30)  # window_end - 7
    # Contiguous, 1-day stride.
    assert all((days[i + 1] - days[i]).days == 1 for i in range(len(days) - 1))


def test_inference_days_inclusive_span() -> None:
    """``inference_days`` enumerates every day in [start, end] inclusive."""
    start, end = date(2025, 4, 6), date(2025, 5, 28)
    days = inference_days(start, end)

    assert days[0] == start
    assert days[-1] == end
    assert len(days) == (end - start).days + 1 == 53
    assert days == sorted(days)


def test_inference_days_single_day() -> None:
    """A one-day window yields exactly that day."""
    d = date(2025, 4, 6)
    assert inference_days(d, d) == [d]


def test_inference_days_rejects_reversed_range() -> None:
    """``window_end`` before ``window_start`` is a hard error."""
    with pytest.raises(ValueError, match="precedes"):
        inference_days(date(2025, 5, 28), date(2025, 4, 6))


# --------------------------------------------------------------------------- #
# mosaic.py — DailyMosaicWriter (AC-28, AC-29)
# --------------------------------------------------------------------------- #


@pytest.fixture()
def grid_2x2() -> list[GridCell]:
    """Four adjacent 1 km cells in a 2×2 block."""
    return [
        _cell(0, col=0, row=0),
        _cell(1, col=1, row=0),
        _cell(2, col=0, row=1),
        _cell(3, col=1, row=1),
    ]


def test_mosaic_2x2_disjoint_seams_no_double_write(
    grid_2x2: list[GridCell], tmp_path: Path
) -> None:
    """Four adjacent cells place four 10×10 blocks at disjoint offsets (AC-29).

    Each cell gets a distinct constant FSC so we can prove placement is exact and
    no pixel is shared. The writer's internal seam guard asserts no double-write.
    """
    writer = DailyMosaicWriter(grid=grid_2x2, out_dir=tmp_path, fsc_px_per_cell=_FSC_PX)
    # 20×20 mosaic (2 cells × 10 px each side).
    assert (writer.height, writer.width) == (20, 20)

    fsc_by_cell: dict[int, npt.NDArray[np.floating] | None] = {
        cid: np.full((10, 10), 0.1 * (cid + 1), dtype=np.float32) for cid in range(4)
    }
    out = writer.write_day(date(2025, 4, 6), fsc_by_cell)

    with rasterio.open(out) as src:
        data = src.read(1)
    # Expected quadrant offsets: cell0=TL, cell1=TR, cell2=BL, cell3=BR.
    assert np.allclose(data[0:10, 0:10], 0.1)
    assert np.allclose(data[0:10, 10:20], 0.2)
    assert np.allclose(data[10:20, 0:10], 0.3)
    assert np.allclose(data[10:20, 10:20], 0.4)
    # Every pixel written exactly once → no nodata, full coverage.
    assert not np.any(data == NO_DATA_VALUE)


def test_mosaic_placement_is_nn_only_no_invented_values(
    grid_2x2: list[GridCell], tmp_path: Path
) -> None:
    """Placed FSC values are bit-identical to the input patches — no interpolation.

    A patch with sharp internal structure (a 0/1 checkerboard) must survive
    placement unchanged: a bilinear/averaging mosaic would create intermediate
    values; nearest/direct placement cannot.
    """
    writer = DailyMosaicWriter(grid=[grid_2x2[0]], out_dir=tmp_path, fsc_px_per_cell=_FSC_PX)
    checker = np.indices((10, 10)).sum(axis=0) % 2  # 0/1 checkerboard
    patch = checker.astype(np.float32)
    out = writer.write_day(date(2025, 4, 6), {0: patch})

    with rasterio.open(out) as src:
        data = src.read(1)
    # Only 0.0 and 1.0 survive — no invented intermediate FSC.
    assert set(np.unique(data)).issubset({0.0, 1.0})
    np.testing.assert_array_equal(data[0:10, 0:10], patch)


def test_mosaic_all_masked_cell_is_nodata_and_coverage_recorded(
    grid_2x2: list[GridCell], tmp_path: Path
) -> None:
    """A ``None`` (all-masked) cell stays nodata; coverage fraction is tagged (AC-28)."""
    writer = DailyMosaicWriter(grid=grid_2x2, out_dir=tmp_path, fsc_px_per_cell=_FSC_PX)
    # Only two of four cells predict; the other two are None → nodata.
    fsc_by_cell: dict[int, np.ndarray | None] = {
        0: np.full((10, 10), 0.5, dtype=np.float32),
        1: None,
        2: np.full((10, 10), 0.5, dtype=np.float32),
        3: None,
    }
    out = writer.write_day(date(2025, 4, 6), fsc_by_cell)

    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 32611
        assert src.nodata == NO_DATA_VALUE
        data = src.read(1)
        coverage = float(src.tags()["aoi_coverage_fraction"])

    # Cell1 (TR) and cell3 (BR) blocks are nodata.
    assert np.all(data[0:10, 10:20] == NO_DATA_VALUE)
    assert np.all(data[10:20, 10:20] == NO_DATA_VALUE)
    # 2 of 4 cells valid → 0.5 coverage.
    assert coverage == pytest.approx(0.5)


def test_mosaic_rejects_wrong_patch_shape(grid_2x2: list[GridCell], tmp_path: Path) -> None:
    """A patch that is not ``fsc_px_per_cell`` square is rejected."""
    writer = DailyMosaicWriter(grid=grid_2x2, out_dir=tmp_path, fsc_px_per_cell=_FSC_PX)
    with pytest.raises(ValueError, match="patch shape"):
        writer.write_day(date(2025, 4, 6), {0: np.zeros((5, 5), dtype=np.float32)})


def test_mosaic_requires_non_empty_grid(tmp_path: Path) -> None:
    """An empty grid is a construction error."""
    with pytest.raises(ValueError, match="non-empty grid"):
        DailyMosaicWriter(grid=[], out_dir=tmp_path)


# --------------------------------------------------------------------------- #
# driver.py — InferenceGridDriver (AC-31)
# --------------------------------------------------------------------------- #


class _StubExporter:
    """Records every ``(cell_id, window_end)`` it is asked to export.

    Returns a sentinel path; the loader is stubbed in these tests so the path is
    never opened — we are asserting the *loop semantics*, not the cube bytes.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[int, date]] = []

    def export(self, *, cell: GridCell, window_end: date) -> Path:
        self.calls.append((cell.cell_id, window_end))
        return Path(f"/tmp/cube_{cell.cell_id}_{window_end:%Y%m%d}.tif")


class _StubModel:
    """A stand-in ``EncoderWithHead``: returns a fixed ``(B, 100, 1)`` logits map."""

    def __init__(self) -> None:
        self.seen_batch_sizes: list[int] = []

    def to(self, _device: object) -> _StubModel:
        return self

    def eval(self) -> _StubModel:
        return self

    def __call__(self, *batched: object, **_kw: object):
        batch = batched[0]
        b = batch.shape[0]  # type: ignore[attr-defined]
        self.seen_batch_sizes.append(b)
        return torch.full((b, 100, 1), 0.5)


@pytest.fixture()
def patched_loader(monkeypatch: pytest.MonkeyPatch):
    """Stub the loader bridge so the driver never opens a real cube tif.

    Returns a real :class:`MaskedOutput` whose six masks are all-**zero** — the loader's
    convention is ``0 = valid, 1 = masked``, so this is a fully observed cell that the
    driver must predict on. The type is deliberate, not incidental: the guard reads named
    fields, so a plain tuple here fails loudly rather than quietly answering wrong. The
    driver imports the symbol into its own namespace, so we patch it there.
    """
    monkeypatch.setattr(
        "snow_galileo.inference.driver.masked_output_for_tif",
        lambda _tif: _masked_output(mask_value=0.0),
    )


def test_driver_rejects_empty_days(grid_2x2: list[GridCell], tmp_path: Path) -> None:
    """An empty ``days`` fails at construction rather than sweeping nothing.

    A driver built with no days would ``run()`` cleanly and return zero COGs — a
    success-shaped result for what is always a caller bug.
    """
    from snow_galileo.inference.driver import InferenceGridDriver

    with pytest.raises(ValueError, match="nothing to infer"):
        InferenceGridDriver(
            exporter=_StubExporter(),  # type: ignore[arg-type]
            model=_StubModel(),  # type: ignore[arg-type]
            grid=grid_2x2,
            days=[],
            out_dir=tmp_path,
        )


def test_driver_sorts_days(grid_2x2: list[GridCell], patched_loader: None, tmp_path: Path) -> None:
    """Days are swept ascending however they arrive.

    The cube cache's day-frontier prune assumes a day-ordered sweep, so an unsorted
    ``days`` (a hand-written ``--dates`` list) must not be taken at face value.
    """
    from snow_galileo.inference.driver import InferenceGridDriver

    exporter = _StubExporter()
    driver = InferenceGridDriver(
        exporter=exporter,  # type: ignore[arg-type]
        model=_StubModel(),  # type: ignore[arg-type]
        grid=grid_2x2,
        days=[date(2025, 4, 8), date(2025, 4, 6), date(2025, 4, 7)],
        out_dir=tmp_path,
        batch_size=4,
    )
    driver.run()

    swept = [day for _, day in exporter.calls]
    assert swept == sorted(swept)


def test_driver_iterates_window_x_cells_ignoring_csv_date(
    grid_2x2: list[GridCell], patched_loader: None, tmp_path: Path
) -> None:
    """Driver predicts window-days × all cells; CSV ``date`` never enters the loop (AC-31).

    The grid cells carry only geometry — no per-cell date. Two cells (which in the
    legacy CSV would have *different* sampled dates) are both exported for every
    configured day. We assert the export call set is exactly the cross-product of
    the configured window × cells.
    """
    from snow_galileo.inference.driver import InferenceGridDriver

    exporter = _StubExporter()
    model = _StubModel()
    start, end = date(2025, 4, 6), date(2025, 4, 8)  # 3-day window

    driver = InferenceGridDriver(
        exporter=exporter,  # type: ignore[arg-type]
        model=model,  # type: ignore[arg-type]
        grid=grid_2x2,
        days=inference_days(start, end),
        out_dir=tmp_path,
        batch_size=2,
    )
    outputs = driver.run()

    # One COG per configured day.
    assert len(outputs) == 3
    # Exactly the cross-product window-days × cells was exported.
    expected = {
        (cid, day)
        for day in (date(2025, 4, 6), date(2025, 4, 7), date(2025, 4, 8))
        for cid in range(4)
    }
    assert set(exporter.calls) == expected
    assert len(exporter.calls) == 12  # 3 days × 4 cells, no CSV-date filtering
    # Each cell is predicted on every day (not gated by any per-cell date).
    for cid in range(4):
        days_for_cell = {d for (c, d) in exporter.calls if c == cid}
        assert days_for_cell == {date(2025, 4, 6), date(2025, 4, 7), date(2025, 4, 8)}


class _SpyCache:
    """Records ``prune_before_day`` invocations (day, window_days)."""

    def __init__(self) -> None:
        self.prune_calls: list[tuple[date, int]] = []

    def prune_before_day(self, current_day: date, *, window_days: int) -> int:
        self.prune_calls.append((current_day, window_days))
        return 0


def test_driver_prunes_cache_once_per_ascending_day(
    grid_2x2: list[GridCell], patched_loader: None, tmp_path: Path
) -> None:
    """The driver prunes the cache once per day, in ascending order, before export.

    Guards the Mode-B day-frontier eviction hook (PLAN-CUBE-CACHE-DAY-EVICTION): the
    parent prunes between days, with the exporter's backlook window, and the prune for
    day D precedes that day's export (recorded interleaving).
    """
    from snow_galileo.inference.driver import CACHE_WINDOW_DAYS, InferenceGridDriver

    spy_cache = _SpyCache()

    class _CachingStubExporter(_StubExporter):
        _cache = spy_cache

        def export(self, *, cell: GridCell, window_end: date) -> Path:
            # Prune for this day must have happened before any export of it.
            assert (window_end, CACHE_WINDOW_DAYS) in spy_cache.prune_calls
            return super().export(cell=cell, window_end=window_end)

    driver = InferenceGridDriver(
        exporter=_CachingStubExporter(),  # type: ignore[arg-type]
        model=_StubModel(),  # type: ignore[arg-type]
        grid=grid_2x2,
        days=inference_days(date(2025, 4, 6), date(2025, 4, 8)),
        out_dir=tmp_path,
        batch_size=2,
    )
    driver.run()

    # Pruned once per day, ascending, with the exporter's backlook window.
    assert spy_cache.prune_calls == [
        (date(2025, 4, 6), CACHE_WINDOW_DAYS),
        (date(2025, 4, 7), CACHE_WINDOW_DAYS),
        (date(2025, 4, 8), CACHE_WINDOW_DAYS),
    ]


def test_driver_without_cache_does_not_prune(
    grid_2x2: list[GridCell], patched_loader: None, tmp_path: Path
) -> None:
    """A stub exporter with no ``_cache`` is fine — the driver simply skips pruning."""
    from snow_galileo.inference.driver import InferenceGridDriver

    # _StubExporter has no _cache attribute; getattr(..., None) → no prune, no error.
    driver = InferenceGridDriver(
        exporter=_StubExporter(),  # type: ignore[arg-type]
        model=_StubModel(),  # type: ignore[arg-type]
        grid=grid_2x2,
        days=inference_days(date(2025, 4, 6), date(2025, 4, 7)),
        out_dir=tmp_path,
        batch_size=2,
    )
    outputs = driver.run()
    assert len(outputs) == 2


def test_driver_drops_fully_masked_cell_to_nodata(
    grid_2x2: list[GridCell], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A cell whose space-time masks are all-one yields no prediction → nodata (AC-28)."""
    from snow_galileo.inference.driver import InferenceGridDriver

    def _fake(tif: Path) -> MaskedOutput:
        # cell_0 carries no observation (masks all-one); the rest are fully valid (all-zero).
        cid = int(tif.stem.split("_")[1])
        return _masked_output(mask_value=1.0 if cid == 0 else 0.0)

    monkeypatch.setattr("snow_galileo.inference.driver.masked_output_for_tif", _fake)

    driver = InferenceGridDriver(
        exporter=_StubExporter(),  # type: ignore[arg-type]
        model=_StubModel(),  # type: ignore[arg-type]
        grid=grid_2x2,
        days=[date(2025, 4, 6)],
        out_dir=tmp_path,
        batch_size=4,
    )
    (out,) = driver.run()

    with rasterio.open(out) as src:
        data = src.read(1)
    # cell_0 is the top-left 10×10 block → all nodata; the rest are 0.5.
    assert np.all(data[0:10, 0:10] == NO_DATA_VALUE)
    assert np.all(data[0:10, 10:20] == 0.5)


def _tiny_encoder_with_head() -> object:
    """Build the untrained ``EncoderWithHead`` the end-to-end tests drive.

    Seeded, CPU-only, no checkpoint: the predictions are meaningless, only the plumbing
    (loader bridge → encoder → mosaic block) is under test.

    Returns:
        A ready ``EncoderWithHead`` on the tiny Bow River inference eval config.
    """
    import json

    from snow_galileo.fsc.patch_predict import EncoderWithHead
    from snow_galileo.snowgalileo import Encoder
    from snow_galileo.utils import config_dir

    with (config_dir / "eval" / "fsc_inference_bow_river_tiny.json").open() as fh:
        eval_config = json.load(fh)["finetune"]

    torch.manual_seed(0)
    return EncoderWithHead(
        encoder=Encoder(),
        patch_size_high_res=10,
        inputs_per_target=10,
        num_patches_per_dim=10,
        sigmoid_slope=1.0,
        eval_config=eval_config,
    )


def test_driver_end_to_end_drops_an_empty_cube_to_nodata(tmp_path: Path) -> None:
    """Real exporter + real loader bridge + real encoder on an **empty** cube → nodata.

    A ``placeholder=True`` exporter writes a structurally valid 308-band cube in which
    every pixel is ``-9999``, i.e. exactly the input AC-28 exists for. Through the real
    bridge its three space-time masks come back all-ones, so the guard must fire and the
    day's COG must be entirely nodata with zero coverage — never a finite, plausible FSC
    derived from the cell's coordinates alone, which is what the inverted guard this
    replaces produced. Mirrors ``test_tracer_end_to_end.py``.
    """
    from snow_galileo.data.local_sources.exporter import LocalSourceExporter
    from snow_galileo.inference.driver import InferenceGridDriver

    cube_dir = tmp_path / "cubes"
    fsc_dir = tmp_path / "daily_fsc"
    exporter = LocalSourceExporter(out_dir=cube_dir, placeholder=True)

    grid = [_cell(0, col=0, row=0)]
    driver = InferenceGridDriver(
        exporter=exporter,
        model=_tiny_encoder_with_head(),  # type: ignore[arg-type]
        grid=grid,
        days=[date(2025, 5, 28)],
        out_dir=fsc_dir,
        batch_size=1,
    )
    (out,) = driver.run()

    assert out.exists()
    with rasterio.open(out) as src:
        assert src.crs.to_epsg() == 32611
        assert src.nodata == NO_DATA_VALUE
        assert "aoi_coverage_fraction" in src.tags()
        # The guard fired: no fabricated value anywhere, and the day claims no coverage.
        assert np.all(src.read(1) == NO_DATA_VALUE)
        assert float(src.tags()["aoi_coverage_fraction"]) == 0.0


def test_driver_end_to_end_predicts_from_a_real_cube(tmp_path: Path) -> None:
    """Real (committed) cube + real loader bridge + real encoder → a written FSC block.

    The counterpart to the empty-cube test above, and the only coverage of the
    *predict-and-write* path through the real bridge: a placeholder cube can no longer
    reach it, since the AC-28 guard now (correctly) drops it to nodata.

    The cube is derived at test time from a committed GEE reference patch — no ``data/``
    dependency, nothing new in git. Two adjustments are needed to satisfy the cube
    contract: the patches are slightly oversized (the loader random-crops anything bigger
    than 100x100, which misregisters the prediction), and their filenames carry UTM
    easting/northing where the loader parses lat/lon, so the crop is rewritten under the
    exporter's own naming — the same name ``PrebuiltCubeSource`` reconstructs.
    """
    from rasterio.windows import Window

    from snow_galileo.data.local_sources.base import CELL_TARGET_PX
    from snow_galileo.data.local_sources.layout import build_cube_filename, cell_centre_lat_lon
    from snow_galileo.inference.driver import InferenceGridDriver
    from snow_galileo.inference.prebuilt import PrebuiltCubeSource

    source_cube = (
        Path(__file__).parents[1]
        / "fixtures"
        / "gee_reference_patches"
        / "PR_20250406_562863.8459204244427383_5653083.7883343594148755.tif"
    )
    assert source_cube.exists(), f"Missing committed fixture {source_cube}."

    day = date(2025, 4, 6)
    cube_dir = tmp_path / "cubes"
    cube_dir.mkdir()

    with rasterio.open(source_cube) as src:
        window = Window(0, 0, CELL_TARGET_PX, CELL_TARGET_PX)
        data = src.read(window=window).astype(np.float32)
        transform = src.window_transform(window)
        descriptions = src.descriptions

    # The cell the crop covers, so cube and grid cannot drift.
    min_x, max_y = transform.c, transform.f
    cell = GridCell.from_utm_bounds(
        cell_id=0,
        min_x=min_x,
        min_y=max_y - _CELL_M,
        max_x=min_x + _CELL_M,
        max_y=max_y,
        crs=_CRS,
    )
    lat, lon = cell_centre_lat_lon(cell=cell)
    cube = cube_dir / build_cube_filename(window_end=day, lat=lat, lon=lon)

    # Same profile the real exporter writes (exporter.py: float32, -9999, 100x100).
    with rasterio.open(
        cube,
        "w",
        driver="GTiff",
        height=CELL_TARGET_PX,
        width=CELL_TARGET_PX,
        count=data.shape[0],
        dtype="float32",
        crs=_CRS,
        transform=transform,
        nodata=NO_DATA_VALUE,
    ) as dst:
        dst.write(data)
        dst.descriptions = descriptions

    driver = InferenceGridDriver(
        exporter=PrebuiltCubeSource(cube_dir=cube_dir),  # type: ignore[arg-type]
        model=_tiny_encoder_with_head(),  # type: ignore[arg-type]
        grid=[cell],
        days=[day],
        out_dir=tmp_path / "daily_fsc",
        batch_size=1,
    )
    (out,) = driver.run()

    with rasterio.open(out) as src:
        fsc = src.read(1)
        assert src.crs.to_epsg() == 32611
        # The cube carries observations, so the guard must NOT fire: a full 10x10 block
        # of finite FSC, and a day that claims full coverage.
        assert fsc.shape == (_FSC_PX, _FSC_PX)
        assert not np.any(fsc == NO_DATA_VALUE)
        assert np.all(np.isfinite(fsc))
        assert float(src.tags()["aoi_coverage_fraction"]) == 1.0


def test_driver_forwards_cube_cache_to_parallel_export(
    grid_2x2: list[GridCell], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Driver shares the injected exporter's cube cache with the worker pool (step 4).

    With ``export_workers > 1`` and a real ``LocalSourceExporter`` carrying a cache,
    ``_pre_export_day`` must call ``export_cells_parallel`` with that cache's root and
    cap — otherwise the workers each build an uncached exporter and the sweep gains
    nothing. Monkeypatch ``export_cells_parallel`` to capture its kwargs (no pool, no
    archive).
    """
    from snow_galileo.data.local_sources.exporter import LocalSourceExporter
    from snow_galileo.inference.driver import InferenceGridDriver

    captured: dict[str, object] = {}

    def _fake_parallel(**kwargs: object) -> list[Path]:
        captured.update(kwargs)
        return []  # empty map → _run_batch falls back to serial .export (also cached)

    monkeypatch.setattr("snow_galileo.inference.driver.export_cells_parallel", _fake_parallel)
    monkeypatch.setattr(
        "snow_galileo.inference.driver.masked_output_for_tif",
        lambda _t: _masked_output(mask_value=0.0),
    )

    cache_dir = tmp_path / "cube_cache"
    exporter = LocalSourceExporter(
        out_dir=tmp_path / "cubes",
        placeholder=False,
        archive_root=tmp_path / "arch",
        verify_s1_cache=False,
        cube_cache_dir=cache_dir,
        cache_max_entries=4242,
    )
    # Serial .export would read the (empty) archive; stub it — we only assert the
    # pre-export forwarded the cache, not the cube bytes.
    monkeypatch.setattr(
        exporter, "export", lambda *, cell, window_end: tmp_path / f"PR_{cell.cell_id}.tif"
    )

    driver = InferenceGridDriver(
        exporter=exporter,
        model=_StubModel(),  # type: ignore[arg-type]
        grid=grid_2x2,
        days=[date(2025, 4, 6)],
        out_dir=tmp_path / "fsc",
        batch_size=4,
        export_workers=2,  # >1 → engages the parallel pre-export path
    )
    driver.run()

    assert captured["cube_cache_dir"] == cache_dir
    assert captured["cache_max_entries"] == 4242
