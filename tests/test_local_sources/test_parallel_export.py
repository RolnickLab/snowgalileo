"""Tests for the parallel per-cell cube export helper (perf, SPEC NFR).

Uses the **placeholder** exporter (all-``-9999``, no archive reads) so the test is fast and
archive-free while still exercising the real process-pool path: worker initializer builds an
exporter per process, work items are the picklable ``(GridCell, date)`` pairs, and every
cell's ``PR_*.tif`` lands in ``out_dir``. Also covers the serial fallback (``workers=1``)
and the empty-grid no-op.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from snow_galileo.data.local_sources import parallel_export
from snow_galileo.data.local_sources.base import GridCell
from snow_galileo.data.local_sources.parallel_export import (
    _init_worker,
    _resolve_workers,
    _worker_exporter,
    export_cells_parallel,
)

_CRS = "EPSG:32611"

_CELL_M = 1_000.0
_BASE_X = 450_000.0
_BASE_Y = 5_621_000.0


def _cell(cell_id: int, col: int) -> GridCell:
    min_x = _BASE_X + col * _CELL_M
    return GridCell.from_utm_bounds(
        cell_id=cell_id,
        min_x=min_x,
        min_y=_BASE_Y - _CELL_M,
        max_x=min_x + _CELL_M,
        max_y=_BASE_Y,
        crs=_CRS,
    )


def test_resolve_workers_clamps_to_cores_and_items() -> None:
    """Worker count is clamped to ``[1, min(cpu_count, n_items)]``."""
    assert _resolve_workers(8, n_items=2) == 2  # never more workers than items
    assert _resolve_workers(1, n_items=100) == 1
    assert _resolve_workers(None, n_items=1) == 1
    assert _resolve_workers(1000, n_items=1000) <= (1000)  # capped by cpu_count internally


def test_empty_grid_is_noop(tmp_path: Path) -> None:
    """No cells → no work, empty result, no pool spawned."""
    out = export_cells_parallel(
        cells=[],
        window_end=date(2025, 5, 19),
        out_dir=tmp_path / "cubes",
        archive_root=tmp_path / "arch",
        workers=4,
    )
    assert out == []


def test_serial_path_writes_all_cubes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``workers=1`` exports every cell serially and leaves the worker globals untouched.

    The serial path runs in the caller's process: setting the worker global there would
    keep a second exporter (and cube cache) alive after the call.
    """
    monkeypatch.setattr(parallel_export, "_WORKER_EXPORTER_FACTORY", None)
    monkeypatch.setattr(parallel_export, "_WORKER_EXPORTER", None)
    cubes = tmp_path / "cubes"
    grid = [_cell(0, 0), _cell(1, 1), _cell(2, 2)]
    out = export_cells_parallel(
        cells=grid,
        window_end=date(2025, 5, 19),
        out_dir=cubes,
        archive_root=tmp_path / "arch",
        workers=1,
        placeholder=True,
    )
    assert len(out) == len(grid)
    assert all(p.exists() and p.name.startswith("PR_") for p in out)
    assert parallel_export._WORKER_EXPORTER_FACTORY is None
    assert parallel_export._WORKER_EXPORTER is None


def test_parallel_path_writes_all_cubes(tmp_path: Path) -> None:
    """``workers>1`` spawns the pool and writes one cube per cell."""
    cubes = tmp_path / "cubes"
    grid = [_cell(i, i) for i in range(4)]
    out = export_cells_parallel(
        cells=grid,
        window_end=date(2025, 5, 19),
        out_dir=cubes,
        archive_root=tmp_path / "arch",
        workers=4,
        placeholder=True,
    )
    assert len(out) == len(grid)
    assert len({p.name for p in out}) == len(grid)  # distinct files
    assert all(p.exists() for p in out)


def test_init_worker_threads_cache_into_exporter(tmp_path: Path) -> None:
    """``cube_cache_dir``/``cache_max_entries`` reach the worker's exporter (step 3).

    Calls the worker initializer directly (no pool) and inspects the exporter it builds.
    Guards the param plumbing — the actual Step-3 risk — without an archive: real mode +
    a cache dir → the exporter owns a ``CubeCache`` with the requested cap; ``None`` →
    no cache.
    """
    from snow_galileo.data.local_sources.cube_cache import CubeCache

    # Real mode + cache dir → exporter owns a CubeCache with the given cap.
    _init_worker(
        tmp_path / "cubes",
        tmp_path / "arch",
        False,
        False,
        tmp_path / "cube_cache",
        1234,
    )
    exp = _worker_exporter()
    assert isinstance(exp._cache, CubeCache)
    assert exp._cache.max_entries == 1234
    assert exp._cache.root == tmp_path / "cube_cache"

    # No cache dir → no cache (behaviour-identical to pre-step-3).
    _init_worker(tmp_path / "cubes", tmp_path / "arch", False, False, None, 1234)
    exp2 = _worker_exporter()
    assert exp2._cache is None


def test_worker_exporter_construction_error_raises_in_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing exporter build raises from the task, never from the pool initializer.

    An initializer error breaks the whole pool (``BrokenProcessPool``) and hides the
    cause on the worker's stderr; raising in the task surfaces it via ``Future.result()``.
    """

    def _failing_exporter(**_kwargs: object) -> None:
        raise ValueError("bad archive config")

    monkeypatch.setattr(parallel_export, "LocalSourceExporter", _failing_exporter)
    _init_worker(tmp_path / "cubes", tmp_path / "arch", True, False, None, 10)

    with pytest.raises(ValueError, match="bad archive config"):
        _worker_exporter()


def test_worker_exporter_uninitialized_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Using the worker exporter without the initializer fails loud, even under ``-O``."""
    monkeypatch.setattr(parallel_export, "_WORKER_EXPORTER_FACTORY", None)
    monkeypatch.setattr(parallel_export, "_WORKER_EXPORTER", None)

    with pytest.raises(RuntimeError, match="not initialized"):
        _worker_exporter()


def test_init_worker_never_clears_an_existing_cache(tmp_path: Path) -> None:
    """A worker exporter never clears the cache (PLAN-INVALIDATION test #5).

    ``_init_worker`` has no ``overwrite`` arg by construction — clearing happens only
    once in the parent (the CLI), never per-worker, so a worker building over a populated
    dir must leave every entry intact. This is the plan's single most important
    correctness constraint.
    """
    import numpy as np

    from snow_galileo.data.local_sources.cube_cache import CubeCache

    cache_root = tmp_path / "cube_cache"
    seed = CubeCache(root=cache_root, max_entries=100)
    seed.put(
        modality="s2",
        cell_id=0,
        day=date(2025, 4, 6),
        array=np.ones((1, 2, 2), dtype=np.float32),
    )
    assert len(list(cache_root.rglob("*.npz"))) == 1

    _init_worker(tmp_path / "cubes", tmp_path / "arch", False, False, cache_root, 100)
    _worker_exporter()

    # Entry survived — the worker reused, did not clear.
    assert len(list(cache_root.rglob("*.npz"))) == 1
