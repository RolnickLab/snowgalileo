"""Output CRS labelling and cube CRS checks (grid_crs stage 01).

Every test uses a non-32611 CRS on purpose: today every grid is EPSG:32611, so a writer that
ignores ``cell.crs`` and writes the module constant would pass any 32611-only test.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import rasterio
from rasterio.transform import from_origin

from snow_galileo.data.config import NO_DATA_VALUE
from snow_galileo.data.local_sources.base import GridCell
from snow_galileo.data.local_sources.exporter import LocalSourceExporter
from snow_galileo.inference.mosaic import DailyMosaicWriter
from snow_galileo.inference.prebuilt import PrebuiltCubeSource, check_cube_crs

_CELL_M = 1_000.0
# A UTM 12N location (any zone other than 11 exposes a hardcoded 32611).
_ZONE_12_CRS = "EPSG:32612"
_ZONE_11_CRS = "EPSG:32611"
_BASE_X = 500_000.0
_BASE_Y = 5_600_000.0
_DAY = date(2025, 4, 6)


def _cell(*, cell_id: int, col: int, row: int, crs: str) -> GridCell:
    """A 1 km cell on a regular lattice, ``col``/``row`` cells from the base corner."""
    min_x = _BASE_X + col * _CELL_M
    max_y = _BASE_Y - row * _CELL_M
    return GridCell.from_utm_bounds(
        cell_id=cell_id,
        min_x=min_x,
        min_y=max_y - _CELL_M,
        max_x=min_x + _CELL_M,
        max_y=max_y,
        crs=crs,
    )


def test_exported_cube_carries_cell_crs(tmp_path: Path) -> None:
    """A cube exported for a zone-12 cell is labelled zone 12, not the 32611 constant."""
    cell = _cell(cell_id=0, col=0, row=0, crs=_ZONE_12_CRS)
    exporter = LocalSourceExporter(out_dir=tmp_path, placeholder=True)

    cube = exporter.export(cell=cell, window_end=_DAY)

    with rasterio.open(cube) as src:
        assert src.crs.to_string() == _ZONE_12_CRS
        assert src.transform == cell.transform


def test_mosaic_carries_grid_crs(tmp_path: Path) -> None:
    """A mosaic over zone-12 cells is labelled zone 12, on the 100 m lattice of the grid."""
    grid = [
        _cell(cell_id=0, col=0, row=0, crs=_ZONE_12_CRS),
        _cell(cell_id=1, col=1, row=0, crs=_ZONE_12_CRS),
        _cell(cell_id=2, col=0, row=1, crs=_ZONE_12_CRS),
        _cell(cell_id=3, col=1, row=1, crs=_ZONE_12_CRS),
    ]
    writer = DailyMosaicWriter(grid=grid, out_dir=tmp_path)
    fsc_by_cell: dict[int, npt.NDArray[np.floating] | None] = {
        cell.cell_id: np.full((10, 10), 0.5, dtype=np.float32) for cell in grid
    }

    cog = writer.write_day(_DAY, fsc_by_cell)

    with rasterio.open(cog) as src:
        assert src.crs.to_string() == _ZONE_12_CRS
        assert src.transform == from_origin(_BASE_X, _BASE_Y, 100.0, 100.0)


def test_mosaic_rejects_mixed_crs_grid(tmp_path: Path) -> None:
    """Integer-offset placement cannot mix CRSs: the writer refuses the grid up front."""
    grid = [
        _cell(cell_id=0, col=0, row=0, crs=_ZONE_11_CRS),
        _cell(cell_id=1, col=1, row=0, crs=_ZONE_12_CRS),
    ]

    with pytest.raises(ValueError, match=r"EPSG:32611.*EPSG:32612"):
        DailyMosaicWriter(grid=grid, out_dir=tmp_path)


def _write_tif(path: Path, *, crs: str) -> Path:
    """A tiny single-band GeoTIFF labelled ``crs``: only the header matters to the check."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(_BASE_X, _BASE_Y, 10.0, 10.0),
        nodata=NO_DATA_VALUE,
    ) as dst:
        dst.write(np.zeros((1, 2, 2), dtype=np.float32))
    return path


def test_check_cube_crs_accepts_matching_crs(tmp_path: Path) -> None:
    """Spelling differences do not matter: the header and the cell CRS are compared as CRSs."""
    cube = _write_tif(tmp_path / "cube.tif", crs=_ZONE_11_CRS)

    check_cube_crs(cube=cube, crs="epsg:32611")


def test_check_cube_crs_rejects_other_crs(tmp_path: Path) -> None:
    """A cube from another zone is refused, naming the file and both CRSs."""
    cube = _write_tif(tmp_path / "cube.tif", crs=_ZONE_12_CRS)

    with pytest.raises(ValueError, match=r"cube\.tif.*EPSG:32612.*EPSG:32611"):
        check_cube_crs(cube=cube, crs=_ZONE_11_CRS)


def test_prebuilt_source_rejects_cube_in_another_crs(tmp_path: Path) -> None:
    """--cubes-only: a zone-12 cube found under a zone-11 cell's name is not used."""
    cell = _cell(cell_id=0, col=0, row=0, crs=_ZONE_11_CRS)
    source = PrebuiltCubeSource(cube_dir=tmp_path)
    _write_tif(tmp_path / source.cube_name(cell=cell, window_end=_DAY), crs=_ZONE_12_CRS)

    with pytest.raises(ValueError, match="EPSG:32612"):
        source.export(cell=cell, window_end=_DAY)


def test_prebuilt_source_returns_cube_in_cell_crs(tmp_path: Path) -> None:
    """--cubes-only: a cube in its cell's CRS is returned as before."""
    cell = _cell(cell_id=0, col=0, row=0, crs=_ZONE_11_CRS)
    source = PrebuiltCubeSource(cube_dir=tmp_path)
    cube = _write_tif(tmp_path / source.cube_name(cell=cell, window_end=_DAY), crs=_ZONE_11_CRS)

    assert source.export(cell=cell, window_end=_DAY) == cube
