"""Inference grid driver (TASK-015, SPEC FR-21 / AC-31).

:class:`InferenceGridDriver` is the **additive** direct-source inference entry
point: for each day in the configured window it exports every cell's 8-day cube,
runs an (injected) ``EncoderWithHead`` over the cells, and hands the per-cell
10×10 FSC predictions to :class:`~snow_galileo.inference.mosaic.DailyMosaicWriter`.

**Downstream is sacred.** The driver injects a ready ``EncoderWithHead`` (built by
the TASK-016 entry-point script from a checkpoint) and a ready
``LocalSourceExporter``; it edits no downstream code. It drives the loader only
through :func:`snow_galileo.inference._loader_bridge.masked_output_for_tif`, which calls
the unchanged ``LandsatEvalDataset`` inference path. The GEE
``_predict_and_store_output`` runner is untouched and keeps working in parallel.

**The driver takes days, not a window (AC-31).** ``days`` is the work list, already
resolved by the caller — a contiguous ``[window_start, window_end]`` sweep expanded via
:func:`~snow_galileo.inference.windows.inference_days`, an explicit ``--dates`` subset, or
a CSV's ``date`` column. A window is one way to *produce* a day list, so it is the
caller's concern; the driver only executes the list. The cells are ``GridCell`` objects
(geometry only) and their legacy CSV ``date`` is never read: two cells whose CSV ``date``
differ are predicted on the *same* day.
"""

from __future__ import annotations

import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import numpy.typing as npt
import structlog
import torch
from einops import rearrange

from snow_galileo.data.config import DAYS_PER_TIMESTEP, NUM_TIMESTEPS
from snow_galileo.data.local_sources.base import GridCell
from snow_galileo.data.local_sources.cube_cache import DEFAULT_MAX_ENTRIES
from snow_galileo.data.local_sources.exporter import LocalSourceExporter
from snow_galileo.data.local_sources.layout import build_cube_filename, cell_centre_lat_lon
from snow_galileo.data.local_sources.parallel_export import export_cells_parallel
from snow_galileo.fsc.patch_predict import EncoderWithHead
from snow_galileo.inference._loader_bridge import (
    has_no_spacetime_observation,
    masked_output_for_tif,
)
from snow_galileo.inference.mosaic import DEFAULT_FSC_PX_PER_CELL, DailyMosaicWriter

logger = structlog.get_logger(__name__)

#: Cube-cache backlook span (days). Each cube for day ``D`` reads cache entries for
#: ``[D - CACHE_WINDOW_DAYS … D]`` (the exporter's 8-day window). The day-ordered sweep
#: makes anything older than this frontier dead, so the parent prunes it between days.
CACHE_WINDOW_DAYS: int = (NUM_TIMESTEPS - 1) * DAYS_PER_TIMESTEP

#: Encoder forward patch sizes for the FSC head (10×10 high-res → 10×10 output),
#: matching ``_predict_and_store_output`` and ``test_tracer_end_to_end.py``.
_PATCH_SIZE_HIGH_RES: int = 10
_PATCH_SIZE_MED_RES: int = 1
_PATCH_SIZE_LOW_RES: int = 1


class InferenceGridDriver:
    """Drives per-day, per-cell FSC inference and daily mosaicking.

    Args:
        exporter: Cube exporter (assembles a cell's 308-band cube tif). Injected so
            production passes a real-adapter exporter and tests pass a placeholder one.
        model: A ready ``EncoderWithHead`` (eval mode is set internally). Injected so
            tests pass a tiny untrained encoder — no checkpoint, no GPU required.
        grid: The inference grid cells (geometry only; CSV ``date`` is never read).
        days: The inference (window-end) days to run. Need not be contiguous — each cube
            carries its own 8-day input window — so a validation run over a handful of
            days is the same code path as a full sweep. Sorted internally; the day-ordered
            sweep is an invariant the cube cache's day-frontier prune depends on. Callers
            resolve these: from a window via
            :func:`~snow_galileo.inference.windows.inference_days`, from an explicit
            ``--dates`` list, or from a CSV column.
        out_dir: Daily-FSC COG output directory (the deliverable).
        device: Torch device for inference (default CPU).
        batch_size: Cells per encoder forward pass.
        fsc_px_per_cell: FSC pixels per cell side (10 → 100 m px on a 1 km cell).
        read_workers: Threads reading a batch's cubes through
            :func:`masked_output_for_tif`. ``1`` (default) reads serially — every existing
            caller is unchanged. Worth raising only when the cubes are **prebuilt**, where
            the ~180 ms/cube read dominates and the GPU starves. Throughput plateaus around
            4 workers and degrades past 8 (measured: 6.3 → 19.0 → 20.8 → 18.6 cubes/s at
            1/2/4/8), so more is not better.

    Raises:
        ValueError: If ``days`` is empty — a sweep over no days writes no COG and is
            always a caller bug, so it fails here rather than succeeding vacuously.
    """

    def __init__(
        self,
        *,
        exporter: LocalSourceExporter,
        model: EncoderWithHead,
        grid: list[GridCell],
        days: list[datetime.date],
        out_dir: Path,
        device: str | torch.device = "cpu",
        batch_size: int = 8,
        fsc_px_per_cell: int = DEFAULT_FSC_PX_PER_CELL,
        export_workers: int | None = None,
        read_workers: int = 1,
    ) -> None:
        if not days:
            raise ValueError("days is empty — nothing to infer.")
        self.exporter = exporter
        self.model = model.to(device).eval()
        self.grid = grid
        self.days = sorted(days)
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.fsc_px_per_cell = fsc_px_per_cell
        self.export_workers = export_workers
        self.read_workers = read_workers
        #: Per-day ``cell_id -> cube tif`` map filled by the parallel pre-export (cleared
        #: each day). Empty → ``_run_batch`` falls back to the injected exporter's serial
        #: ``.export`` (the path tests with a stub exporter rely on).
        self._tif_for_cell: dict[int, Path] = {}
        self.mosaic = DailyMosaicWriter(
            grid=grid, out_dir=out_dir, fsc_px_per_cell=fsc_px_per_cell
        )

    def run(self) -> list[Path]:
        """Run the full sweep; return the daily-FSC COG paths (one per day).

        Returns:
            The written daily-FSC COG paths in ascending day order.
        """
        outputs: list[Path] = []
        for day in self.days:
            # Day-frontier cache prune, in the parent, BEFORE this day's worker pool
            # spawns: drop entries older than the live window so the cache stays bounded
            # at Mode-B scale without any worker ever evicting (PLAN-CUBE-CACHE-DAY-EVICTION).
            # Lazy — a no-op while under the cap, so Mode A is unchanged. Only a real
            # exporter owns a cache; a stub exporter (tests) has none → nothing to prune.
            cache = getattr(self.exporter, "_cache", None)
            if cache is not None:
                cache.prune_before_day(day, window_days=CACHE_WINDOW_DAYS)
            logger.info("beginning_inference", day=day.isoformat())
            fsc_by_cell = self._predict_day(day)
            logger.info("inference_day_complete", day=day.isoformat())
            outputs.append(self.mosaic.write_day(day, fsc_by_cell))
        logger.info(
            "inference_sweep_complete",
            days=len(outputs),
            cells=len(self.grid),
            span=f"{self.days[0].isoformat()}..{self.days[-1].isoformat()}",
        )
        return outputs

    def _predict_day(self, day: datetime.date) -> dict[int, npt.NDArray[np.float32] | None]:
        """Export, batch, and run the encoder for every cell on one day.

        Args:
            day: The inference (window-end) day.

        Returns:
            Map ``cell_id -> 10×10 FSC array`` (or ``None`` for a cell whose space-time
            observations are masked everywhere → no prediction, left as nodata in the
            mosaic; see :func:`has_no_spacetime_observation`).
        """
        self._tif_for_cell = self._pre_export_day(day)

        fsc_by_cell: dict[int, npt.NDArray[np.float32] | None] = {}
        batch: list[GridCell] = []

        def flush() -> None:
            if batch:
                self._run_batch(batch, day, fsc_by_cell)
                batch.clear()

        for cell in self.grid:
            batch.append(cell)
            if len(batch) >= self.batch_size:
                flush()
        flush()

        # Once per day, not once per cell: the condition this reports is exactly the one
        # that would fire for every cell of a sparsely-covered AOI, and a per-cell warning
        # at grid scale (thousands of cells x every day) buries the run log.
        dropped = sum(1 for patch in fsc_by_cell.values() if patch is None)
        if dropped:
            logger.warning(
                "cells_dropped_all_masked",
                day=day.isoformat(),
                dropped=dropped,
                cells=len(self.grid),
            )
        return fsc_by_cell

    def _pre_export_day(self, day: datetime.date) -> dict[int, Path]:
        """Export every cell's cube for ``day`` up front, in parallel where possible.

        Only engages the process pool when ``export_workers`` resolves to >1 **and** the
        injected exporter is a real :class:`LocalSourceExporter` (the pool rebuilds an
        exporter per worker from its ``out_dir``/``archive_root``, which a stub lacks).
        Otherwise returns an empty map and ``_run_batch`` exports serially through the
        injected exporter — the path the stub-exporter tests exercise.
        """
        if (
            self.export_workers is None
            or self.export_workers <= 1
            or not isinstance(self.exporter, LocalSourceExporter)
        ):
            return {}

        # Share the injected exporter's cube cache (if any) with the worker pool so the
        # per-(modality, cell, day) memo is reused across the sweep's overlapping windows.
        # The exporter is the single source of truth — derive the cache root/cap from it
        # rather than re-plumbing settings through the driver.
        cache = self.exporter._cache
        paths = export_cells_parallel(
            cells=self.grid,
            window_end=day,
            out_dir=self.exporter.out_dir,
            archive_root=self.exporter.archive_root,
            workers=self.export_workers,
            cube_cache_dir=cache.root if cache is not None else None,
            cache_max_entries=cache.max_entries if cache is not None else DEFAULT_MAX_ENTRIES,
        )
        # Map back to cell_id by the filename the exporter wrote (PR_<date>_<lat>_<lon>).
        by_name = {p.name: p for p in paths}
        tif_for_cell: dict[int, Path] = {}
        for cell in self.grid:
            lat, lon = cell_centre_lat_lon(cell=cell)
            name = build_cube_filename(window_end=day, lat=lat, lon=lon)
            if name in by_name:
                tif_for_cell[cell.cell_id] = by_name[name]
        return tif_for_cell

    def _run_batch(
        self,
        cells: list[GridCell],
        day: datetime.date,
        fsc_by_cell: dict[int, npt.NDArray[np.float32] | None],
    ) -> None:
        """Export+infer one batch of cells, writing results into ``fsc_by_cell``."""
        tifs: list[Path] = []
        for cell in cells:
            # Prefer the parallel pre-export's tif; else export serially (stub-exporter path).
            tif = self._tif_for_cell.get(cell.cell_id)
            if tif is None:
                tif = self.exporter.export(cell=cell, window_end=day)
            tifs.append(tif)

        # Reading a cube (open 308 bands, decode, normalize) costs ~180 ms serially and is
        # the bottleneck when the cubes are prebuilt — the GPU starves between batches.
        # The read is I/O-dominated and holds no shared mutable state (verified: identical
        # tensors vs serial across 3 trials x 64 cubes x 13 tensors), so threads are safe.
        # Measured scaling: 1->6.3 cubes/s, 2->19.0, 4->20.8, 8->18.6, 16->17.0. It plateaus
        # at ~4 and *degrades* beyond 8 on contention, hence the low default — more is worse.
        # `ex.map` preserves input order, which is load-bearing: logits row i is attributed
        # back to `cells[i]` below.
        if self.read_workers > 1:
            with ThreadPoolExecutor(max_workers=self.read_workers) as ex:
                masked_outputs = list(ex.map(masked_output_for_tif, tifs))
        else:
            masked_outputs = [masked_output_for_tif(tif) for tif in tifs]
        all_masked: list[bool] = [has_no_spacetime_observation(mo) for mo in masked_outputs]

        # Stack each of the 13 tensors across the batch dim, move to device.
        batched = [
            torch.stack([torch.as_tensor(mo[i]) for mo in masked_outputs]).to(self.device)
            for i in range(len(masked_outputs[0]))
        ]

        with torch.no_grad():
            logits = self.model(
                *batched,
                patch_size_high_res=_PATCH_SIZE_HIGH_RES,
                patch_size_med_res=_PATCH_SIZE_MED_RES,
                patch_size_low_res=_PATCH_SIZE_LOW_RES,
            )

        n = self.fsc_px_per_cell
        for row, (cell, masked) in enumerate(zip(cells, all_masked, strict=True)):
            if masked:
                fsc_by_cell[cell.cell_id] = None
                continue
            patch = (
                rearrange(logits[row].squeeze(-1), "(h w) -> h w", h=n, w=n)
                .float()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            fsc_by_cell[cell.cell_id] = patch
