"""Grid CRS threading (grid_crs stage 02): tiling and cube CSVs in a CRS given as argument."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
from shapely.geometry import Polygon, box

from snow_galileo.data.local_sources.grid import (
    CELL_SIZE_M,
    build_cube_dataframe,
    build_grid,
    normalize_grid_crs,
    tile_aoi_to_cells,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_CSV = REPO_ROOT / "tests/fixtures/sampled_cells_bow_river_with_dates.csv"

# ~3 x 2 km near the UTM 11/12 boundary (-114.0), so both zones project it sanely.
_AOI_BOUNDS = (-114.02, 50.99, -113.98, 51.01)


def _aoi() -> Polygon:
    return box(*_AOI_BOUNDS)


def _write_aoi(path: Path, bounds: tuple[float, float, float, float] = _AOI_BOUNDS) -> Path:
    feature = {"type": "Feature", "properties": {}, "geometry": box(*bounds).__geo_interface__}
    collection = {"type": "FeatureCollection", "features": [feature]}
    path.write_text(json.dumps(collection))
    return path


def test_normalize_grid_crs_upper_cases_epsg() -> None:
    assert normalize_grid_crs("epsg:32612") == "EPSG:32612"


def test_normalize_grid_crs_maps_a_proj_string_to_its_epsg_code() -> None:
    """One spelling per CRS: the cube CSV, GEE filenames and ee.Projection all get EPSG."""
    assert normalize_grid_crs("+proj=utm +zone=11 +datum=WGS84 +units=m") == "EPSG:32611"


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263", "EPSG:9999999", "ESRI:102001"])
def test_normalize_grid_crs_rejects_invalid_geographic_feet_and_non_epsg(crs: str) -> None:
    with pytest.raises(ValueError, match=crs):
        normalize_grid_crs(crs)


def test_tiling_snaps_to_the_lattice_of_each_crs() -> None:
    cells_11 = tile_aoi_to_cells(_aoi(), crs="EPSG:32611")
    cells_12 = tile_aoi_to_cells(_aoi(), crs="EPSG:32612")

    for cell in [*cells_11, *cells_12]:
        assert cell.min_x % CELL_SIZE_M == 0
        assert cell.min_y % CELL_SIZE_M == 0
    origins_11 = [(cell.min_x, cell.min_y) for cell in cells_11]
    origins_12 = [(cell.min_x, cell.min_y) for cell in cells_12]
    assert origins_11 != origins_12


def test_tiling_rejects_a_geographic_crs() -> None:
    with pytest.raises(ValueError, match="EPSG:4326"):
        tile_aoi_to_cells(_aoi(), crs="EPSG:4326")


def test_cube_dataframe_crs_column_is_the_given_crs() -> None:
    cells = tile_aoi_to_cells(_aoi(), crs="EPSG:32612")
    frame = build_cube_dataframe(cells, crs="EPSG:32612", days=[date(2025, 4, 1)])
    assert (frame["crs"] == "EPSG:32612").all()


def test_mode_b_grid_cells_carry_the_given_crs(tmp_path: Path) -> None:
    aoi_path = _write_aoi(tmp_path / "aoi.geojson")
    grid = build_grid(mode="B", crs="EPSG:32612", aoi_path=aoi_path)
    assert grid
    assert {cell.crs for cell in grid} == {"EPSG:32612"}


def test_mode_a_rejects_a_crs_other_than_32611() -> None:
    with pytest.raises(ValueError, match="EPSG:32612"):
        build_grid(mode="A", crs="EPSG:32612", cube_cells_csv=LEGACY_CSV)
