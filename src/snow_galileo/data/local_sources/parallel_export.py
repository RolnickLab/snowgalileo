"""Parallel per-cell cube export (SPEC NFR — ``multiprocessing.Pool`` per-cell export).

Per-cell cube assembly is embarrassingly parallel: each cell produces its own
``PR_*.tif`` from read-only archives, sharing no state. With the windowed-read fix each
worker holds only ~600 MB, so a 16-core / 62 GB host can run many in parallel.

**Why a process pool with a worker-built exporter (not a pickled one).** The adapters hold
rasterio/h5py state and are cheap to rebuild but awkward to pickle, and JP2/GDAL decode is
CPU-bound (a thread pool would serialize on the GIL). So each worker process builds **one**
:class:`~snow_galileo.data.local_sources.exporter.LocalSourceExporter` on its first task and reuses
it for every cell it draws — only the tiny ``(GridCell, date)`` work items cross the process
boundary. ``GridCell`` (a frozen dataclass of affine/polygon/ints) and ``datetime.date`` are
picklable; the exporter is not sent.

This module is **additive orchestration** — it constructs and drives the unchanged exporter,
touching no adapter or downstream code.
"""

from __future__ import annotations

import datetime
import functools
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import structlog

from snow_galileo.data.local_sources.base import GridCell
from snow_galileo.data.local_sources.cube_cache import DEFAULT_MAX_ENTRIES
from snow_galileo.data.local_sources.exporter import LocalSourceExporter

logger = structlog.get_logger(__name__)

#: Default worker count: leave a couple of cores for I/O / the OS. Capped by cell count
#: and ``os.cpu_count()`` at call time.
_DEFAULT_WORKERS = 8

# --- per-worker process state (one exporter per worker process) -------------- #
# The initializer only stores a factory; the exporter is built on the worker's first task.
# Building it inside a task, not the initializer, makes a construction error surface through
# ``Future.result()`` with its real traceback. An initializer error instead breaks the pool
# (``BrokenProcessPool``) and leaves the cause only on the worker's stderr.
_WORKER_EXPORTER_FACTORY: Callable[[], LocalSourceExporter] | None = None
_WORKER_EXPORTER: LocalSourceExporter | None = None


def _init_worker(
    out_dir: Path,
    archive_root: Path,
    placeholder: bool,
    verify_s1_cache: bool,
    cube_cache_dir: Path | None,
    cache_max_entries: int,
) -> None:
    """Store this worker process's exporter factory (pool initializer, runs once per process).

    All workers pass the **same** ``cube_cache_dir``; the cache is file-based, so they
    share it through the filesystem (atomic ``put`` makes concurrent writes safe). FIFO
    eviction is per-process, so callers must size ``cache_max_entries`` above the run's
    working set to keep eviction from racing across workers (PLAN §Concurrency).
    """
    global _WORKER_EXPORTER_FACTORY, _WORKER_EXPORTER
    _WORKER_EXPORTER_FACTORY = functools.partial(
        LocalSourceExporter,
        out_dir=out_dir,
        placeholder=placeholder,
        archive_root=archive_root,
        verify_s1_cache=verify_s1_cache,
        cube_cache_dir=cube_cache_dir,
        cache_max_entries=cache_max_entries,
    )
    _WORKER_EXPORTER = None


def _worker_exporter() -> LocalSourceExporter:
    """Return this worker's exporter, building it on first use.

    Raises:
        RuntimeError: If :func:`_init_worker` never ran in this process.
    """
    global _WORKER_EXPORTER
    if _WORKER_EXPORTER is not None:
        return _WORKER_EXPORTER
    if _WORKER_EXPORTER_FACTORY is None:
        raise RuntimeError("Worker exporter not initialized: _init_worker never ran.")
    _WORKER_EXPORTER = _WORKER_EXPORTER_FACTORY()
    return _WORKER_EXPORTER


def _export_one(item: tuple[GridCell, datetime.date]) -> tuple[int, str]:
    """Export one ``(cell, window_end)`` in the worker; return ``(cell_id, path)``."""
    cell, window_end = item
    logger.debug("exporting %s", cell.cell_id)
    exporter = _worker_exporter()
    path = exporter.export(cell=cell, window_end=window_end)
    logger.debug("export of %s successful", cell.cell_id)
    return cell.cell_id, str(path)


def _resolve_workers(requested: int | None, n_items: int) -> int:
    """Clamp the worker count to ``[1, min(cpu_count, n_items)]``."""
    cores = os.cpu_count() or 1
    base = requested if requested is not None else _DEFAULT_WORKERS
    return max(1, min(base, cores, n_items))


def export_cells_parallel(
    *,
    cells: list[GridCell],
    window_end: datetime.date,
    out_dir: Path,
    archive_root: Path,
    workers: int | None = None,
    placeholder: bool = False,
    verify_s1_cache: bool = True,
    cube_cache_dir: Path | None = None,
    cache_max_entries: int = DEFAULT_MAX_ENTRIES,
) -> list[Path]:
    """Export one cube per cell across a process pool; return the written paths.

    Each worker process builds its own exporter once (see :func:`_worker_exporter`) and
    processes cells as they are scheduled. Falls back to a **serial** loop when only one
    worker is resolved (single cell, or ``workers=1``) so a small ``--limit`` run pays no
    pool-spawn cost.

    Args:
        cells: The grid cells to export (each yields one ``PR_*.tif``).
        window_end: The 8-day window's end (prediction) day for every cell.
        out_dir: Cube output directory (the workers write here).
        archive_root: The clipped archive every worker's adapters read.
        workers: Requested worker count; ``None`` → :data:`_DEFAULT_WORKERS`, clamped to
            ``[1, min(cpu_count, len(cells))]``.
        placeholder: Build placeholder (all-``-9999``) exporters in the workers — the
            archive-free tracer mode (default ``False`` = real adapters).
        verify_s1_cache: Have each worker's exporter **verify** (not build) that the
            offline per-granule S1 SNAP cache covers each cell's window, failing loud if a
            needed tif is missing. **Default ``True``** — the check is cheap (a cache-dir
            glob, no SNAP) and catches a missing/incomplete cache before a long bulk run
            silently emits all-``-9999`` S1. Build the cache once up front with
            ``scripts/developer_scripts/bow_valley_inference_local/01_process_raw_dataset.py
            process-s1``;
            set ``False`` only to deliberately allow S1-free cubes.
        cube_cache_dir: Optional per-(modality, cell, day) ``.npz`` cache root shared by
            every worker (file-based, so no IPC). ``None`` (default) disables it — each
            worker's exporter assembles uncached, behaviour-identical to before. Across a
            multi-day sweep this reuses the ~7/8 of dynamic blocks shared between
            overlapping windows.
        cache_max_entries: FIFO cap for the cube cache; size it above the run's working
            set so per-process eviction never races across workers (PLAN §Concurrency).

    Returns:
        The written cube paths (order not guaranteed — sort if needed).
    """
    if not cells:
        return []

    n_workers = _resolve_workers(workers, len(cells))

    if n_workers == 1:
        # A local exporter, not the worker global: this runs in the caller's process, so
        # the global would outlive the call and duplicate the caller's own cube cache.
        exporter = LocalSourceExporter(
            out_dir=out_dir,
            placeholder=placeholder,
            archive_root=archive_root,
            verify_s1_cache=verify_s1_cache,
            cube_cache_dir=cube_cache_dir,
            cache_max_entries=cache_max_entries,
        )
        paths = [exporter.export(cell=cell, window_end=window_end) for cell in cells]
        logger.info("exported_cells_serial", cells=len(paths), out_dir=str(out_dir))
        return paths

    out_dir.mkdir(parents=True, exist_ok=True)
    items = [(cell, window_end) for cell in cells]
    pool_paths: list[Path] = []
    logger.info(
        "export_pool_start",
        cells=len(cells),
        workers=n_workers,
        window_end=window_end.isoformat(),
    )
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(
            out_dir,
            archive_root,
            placeholder,
            verify_s1_cache,
            cube_cache_dir,
            cache_max_entries,
        ),
    ) as pool:
        futures = [pool.submit(_export_one, item) for item in items]
        done = 0
        for fut in as_completed(futures):
            _cell_id, path = fut.result()
            pool_paths.append(Path(path))
            done += 1
            if done % 25 == 0 or done == len(items):
                logger.info("export_progress", done=done, total=len(items))
    logger.info("export_pool_complete", cells=len(pool_paths), workers=n_workers)
    return pool_paths
