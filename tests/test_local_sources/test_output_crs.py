"""Output CRS labelling and cube CRS checks (grid_crs stage 01).

Every test uses a non-32611 CRS on purpose: today every grid is EPSG:32611, so a writer that
ignores ``cell.crs`` and writes the module constant would pass any 32611-only test.
"""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from typer.testing import CliRunner

from snow_galileo.data.config import NO_DATA_VALUE
from snow_galileo.data.local_sources.base import GridCell
from snow_galileo.data.local_sources.exporter import LocalSourceExporter
from snow_galileo.data.local_sources.grid import tile_aoi_to_cells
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


# --- GEE size guard (build_aoi_cubes_gee_url.py) ---------------------------- #

_BUILD_SCRIPT = (
    Path(__file__).parents[2]
    / "scripts"
    / "developer_scripts"
    / "fortress_mountain_basin"
    / "build_aoi_cubes_gee_url.py"
)
# lon/lat boxes near the Fortress basin: ~14 x 13 km (well over 100 cells) and ~3 x 3 km.
_LARGE_AOI = (-115.30, 50.75, -115.10, 50.87)
_SMALL_AOI = (-115.22, 50.80, -115.18, 50.83)


@pytest.fixture(scope="module")
def build_script() -> ModuleType:
    """The GEE build script, loaded from its path (``scripts/`` is not a package)."""
    spec = importlib.util.spec_from_file_location("build_aoi_cubes_gee_url", _BUILD_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_aoi(path: Path, bounds: tuple[float, float, float, float]) -> Path:
    geometry = box(*bounds).__geo_interface__
    feature = {"type": "Feature", "properties": {}, "geometry": geometry}
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    return path


def _run_build(
    *, module: ModuleType, aoi: Path, out_csv: Path, extra: list[str], user_input: str
) -> tuple[int, str]:
    args = [
        "--aoi",
        str(aoi),
        "--start-date",
        "2025-04-01",
        "--end-date",
        "2025-04-01",
        "--out-csv",
        str(out_csv),
        "--cell-crs",
        "EPSG:32611",
        *extra,
    ]
    result = CliRunner().invoke(module.app, args, input=user_input)
    return result.exit_code, result.output


def test_gee_guard_aborts_large_aoi_when_declined(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Above the threshold, a 'no' stops the run before Earth Engine is touched."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _LARGE_AOI)
    n_cells = len(tile_aoi_to_cells(box(*_LARGE_AOI), crs="EPSG:32611"))
    assert n_cells > build_script.GEE_CELL_WARNING_THRESHOLD
    exporter = MagicMock()
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", exporter)

    code, output = _run_build(
        module=build_script, aoi=aoi, out_csv=tmp_path / "cubes.csv", extra=[], user_input="n\n"
    )

    assert code != 0
    assert str(n_cells) in output
    assert "GEE" in output
    exporter.assert_not_called()


def test_gee_guard_skipped_on_dry_run(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run never calls Earth Engine, so it never asks."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _LARGE_AOI)
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", MagicMock())
    out_csv = tmp_path / "cubes.csv"

    code, output = _run_build(
        module=build_script, aoi=aoi, out_csv=out_csv, extra=["--dry-run"], user_input=""
    )

    assert code == 0
    assert out_csv.exists()
    assert "GEE" not in output


def test_gee_guard_silent_for_small_aoi(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Fortress-sized AOI exports without a prompt."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _SMALL_AOI)
    assert (
        len(tile_aoi_to_cells(box(*_SMALL_AOI), crs="EPSG:32611"))
        <= build_script.GEE_CELL_WARNING_THRESHOLD
    )
    exporter = MagicMock()
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", exporter)

    code, output = _run_build(
        module=build_script, aoi=aoi, out_csv=tmp_path / "cubes.csv", extra=[], user_input=""
    )

    assert code == 0
    assert "GEE" not in output
    exporter.assert_called_once()
