"""Grid CRS threading (grid_crs stage 02): tiling and cube CSVs in a CRS given as argument."""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from shapely.geometry import Polygon, box
from typer.testing import CliRunner

from snow_galileo.data.local_sources.grid import (
    CELL_SIZE_M,
    build_cube_dataframe,
    build_grid,
    normalize_grid_crs,
    tile_aoi_to_cells,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LEGACY_CSV = REPO_ROOT / "tests/fixtures/sampled_cells_bow_river_with_dates.csv"
_HYBRID_DIR = REPO_ROOT / "scripts" / "developer_scripts" / "fortress_mountain_basin"

# ~3 x 3 km inside UTM zone 12 (-114 to -108).
_ZONE_12_AOI_BOUNDS = (-111.02, 50.79, -110.98, 50.82)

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


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263", "EPSG:9999999"])
def test_normalize_grid_crs_rejects_invalid_geographic_and_feet(crs: str) -> None:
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


# --- Hybrid pipeline (scripts are not a package: load them from their path) ---


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _HYBRID_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def build_script() -> ModuleType:
    return _load_script("build_aoi_cubes_gee_url")


@pytest.fixture(scope="module")
def infer_script() -> ModuleType:
    return _load_script("infer_aoi_cubes")


def _dry_run_args(*, aoi: Path, out_csv: Path) -> list[str]:
    args = [
        "--aoi",
        str(aoi),
        "--start-date",
        "2025-04-01",
        "--end-date",
        "2025-04-02",
        "--out-csv",
        str(out_csv),
        "--dry-run",
    ]
    return args


def test_hybrid_pipeline_builds_and_reads_a_zone_12_grid(
    build_script: ModuleType, infer_script: ModuleType, tmp_path: Path
) -> None:
    """Tracer: --cell-crs reaches the cube CSV, and the inference grid is rebuilt in it."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI_BOUNDS)
    out_csv = tmp_path / "cubes.csv"
    args = [*_dry_run_args(aoi=aoi, out_csv=out_csv), "--cell-crs", "epsg:32612"]

    result = CliRunner().invoke(build_script.app, args)

    assert result.exit_code == 0, result.output
    written = pd.read_csv(out_csv)
    assert set(written["crs"]) == {"EPSG:32612"}

    frame, crs = infer_script._load_cube_csv(out_csv)
    grid, _ = infer_script._build_grid(frame, crs=crs)
    assert {cell.crs for cell in grid} == {"EPSG:32612"}
    grid_bounds = {tuple(cell.polygon.bounds) for cell in grid}
    csv_bounds = {
        (row.min_x, row.min_y, row.max_x, row.max_y)
        for row in written[["min_x", "min_y", "max_x", "max_y"]].itertuples()
    }
    assert grid_bounds == csv_bounds


def test_infer_rejects_a_cube_csv_mixing_crs(
    build_script: ModuleType, infer_script: ModuleType, tmp_path: Path
) -> None:
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI_BOUNDS)
    out_csv = tmp_path / "cubes.csv"
    args = [*_dry_run_args(aoi=aoi, out_csv=out_csv), "--cell-crs", "EPSG:32612"]
    CliRunner().invoke(build_script.app, args)
    mixed = pd.read_csv(out_csv)
    mixed.loc[0, "crs"] = "EPSG:32611"
    mixed.to_csv(out_csv, index=False)

    with pytest.raises(ValueError, match="EPSG:32611.*EPSG:32612"):
        infer_script._load_cube_csv(out_csv)


def test_build_requires_cell_crs(build_script: ModuleType, tmp_path: Path) -> None:
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI_BOUNDS)
    out_csv = tmp_path / "cubes.csv"

    result = CliRunner().invoke(build_script.app, _dry_run_args(aoi=aoi, out_csv=out_csv))

    assert result.exit_code != 0
    assert not out_csv.exists()
