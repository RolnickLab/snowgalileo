"""Hybrid pipeline scripts (``scripts/developer_scripts/fortress_mountain_basin/``).

The scripts are not a package, so each is loaded from its path. No test calls Earth Engine:
the exporter is mocked, or ``--dry-run`` stops before it.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pandas as pd
import pytest
from shapely.geometry import box
from typer.testing import CliRunner

from snow_galileo.data.local_sources.grid import tile_aoi_to_cells

_SCRIPT_DIR = (
    Path(__file__).parents[2] / "scripts" / "developer_scripts" / "fortress_mountain_basin"
)

# lon/lat boxes near the Fortress basin: ~14 x 13 km (well over 100 cells) and ~3 x 3 km.
_LARGE_AOI = (-115.30, 50.75, -115.10, 50.87)
_SMALL_AOI = (-115.22, 50.80, -115.18, 50.83)
# ~3 x 3 km inside UTM zone 12 (-114 to -108).
_ZONE_12_AOI = (-111.02, 50.79, -110.98, 50.82)
# Slack for edge-cell centres outside the AOI box (half a 1 km cell is ~0.007 deg here).
_CENTRE_MARGIN_DEG = 0.05


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, _SCRIPT_DIR / f"{name}.py")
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


def _write_aoi(path: Path, bounds: tuple[float, float, float, float]) -> Path:
    geometry = box(*bounds).__geo_interface__
    feature = {"type": "Feature", "properties": {}, "geometry": geometry}
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [feature]}))
    return path


def _run_build(
    *,
    module: ModuleType,
    aoi: Path,
    out_csv: Path,
    cell_crs: str | None = "EPSG:32611",
    end_date: str = "2025-04-01",
    extra: list[str] | None = None,
    user_input: str = "",
) -> tuple[int, str]:
    args = [
        "--aoi",
        str(aoi),
        "--start-date",
        "2025-04-01",
        "--end-date",
        end_date,
        "--out-csv",
        str(out_csv),
    ]
    if cell_crs is not None:
        args += ["--cell-crs", cell_crs]
    if extra is not None:
        args += extra
    result = CliRunner().invoke(module.app, args, input=user_input)
    return result.exit_code, result.output


# --- Grid CRS as input (grid_crs stage 02) ----------------------------------- #


def test_hybrid_pipeline_builds_and_reads_a_zone_12_grid(
    build_script: ModuleType, infer_script: ModuleType, tmp_path: Path
) -> None:
    """Tracer: --cell-crs reaches the cube CSV, and the inference grid is rebuilt in it."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI)
    out_csv = tmp_path / "cubes.csv"

    code, output = _run_build(
        module=build_script, aoi=aoi, out_csv=out_csv, cell_crs="epsg:32612", extra=["--dry-run"]
    )

    assert code == 0, output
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
    # The centres name the GEE files and feed the model's location channels: converted
    # from zone 11 instead of 12, they would land ~6 degrees off. Edge tiles only touch the
    # AOI, so their centres may sit up to half a cell outside it.
    min_lon, min_lat, max_lon, max_lat = _ZONE_12_AOI
    lon_ok = written["center_lon"].between(
        min_lon - _CENTRE_MARGIN_DEG, max_lon + _CENTRE_MARGIN_DEG
    )
    lat_ok = written["center_lat"].between(
        min_lat - _CENTRE_MARGIN_DEG, max_lat + _CENTRE_MARGIN_DEG
    )
    assert lon_ok.all()
    assert lat_ok.all()


def test_infer_rejects_an_empty_cube_csv(
    build_script: ModuleType, infer_script: ModuleType, tmp_path: Path
) -> None:
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI)
    out_csv = tmp_path / "cubes.csv"
    _run_build(
        module=build_script,
        aoi=aoi,
        out_csv=out_csv,
        cell_crs="EPSG:32612",
        extra=["--dry-run", "--limit", "0"],
    )

    with pytest.raises(ValueError, match="no rows"):
        infer_script._load_cube_csv(out_csv)


def test_infer_rejects_a_cube_csv_mixing_crs(
    build_script: ModuleType, infer_script: ModuleType, tmp_path: Path
) -> None:
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI)
    out_csv = tmp_path / "cubes.csv"
    _run_build(
        module=build_script, aoi=aoi, out_csv=out_csv, cell_crs="EPSG:32612", extra=["--dry-run"]
    )
    mixed = pd.read_csv(out_csv)
    mixed.loc[0, "crs"] = "EPSG:32611"
    mixed.to_csv(out_csv, index=False)

    with pytest.raises(ValueError, match="EPSG:32611.*EPSG:32612"):
        infer_script._load_cube_csv(out_csv)


def test_build_requires_cell_crs(build_script: ModuleType, tmp_path: Path) -> None:
    aoi = _write_aoi(tmp_path / "aoi.geojson", _ZONE_12_AOI)
    out_csv = tmp_path / "cubes.csv"

    code, _ = _run_build(
        module=build_script, aoi=aoi, out_csv=out_csv, cell_crs=None, extra=["--dry-run"]
    )

    assert code != 0
    assert not out_csv.exists()


# --- GEE size guard (grid_crs stage 01) -------------------------------------- #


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
        module=build_script, aoi=aoi, out_csv=tmp_path / "cubes.csv", user_input="n\n"
    )

    assert code != 0
    assert str(n_cells) in output
    assert "GEE" in output
    exporter.assert_not_called()


def test_gee_guard_aborts_long_date_range_when_declined(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small AOI over more than a month still asks, and a 'no' stops before Earth Engine."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _SMALL_AOI)
    exporter = MagicMock()
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", exporter)

    # 2025-04-01..2025-05-02 is 32 days, one over the threshold.
    code, output = _run_build(
        module=build_script,
        aoi=aoi,
        out_csv=tmp_path / "cubes.csv",
        end_date="2025-05-02",
        user_input="n\n",
    )

    assert code != 0
    assert "32 days" in output
    exporter.assert_not_called()


def test_gee_guard_silent_for_one_month(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exactly the threshold (31 days) on a small AOI exports without a prompt."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _SMALL_AOI)
    exporter = MagicMock()
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", exporter)

    code, output = _run_build(
        module=build_script, aoi=aoi, out_csv=tmp_path / "cubes.csv", end_date="2025-05-01"
    )

    assert code == 0
    assert "GEE" not in output
    exporter.assert_called_once()


def test_gee_guard_skipped_on_dry_run(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--dry-run never calls Earth Engine, so it never asks."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _LARGE_AOI)
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", MagicMock())
    out_csv = tmp_path / "cubes.csv"

    code, output = _run_build(module=build_script, aoi=aoi, out_csv=out_csv, extra=["--dry-run"])

    assert code == 0
    assert out_csv.exists()
    assert "GEE" not in output


def test_gee_guard_silent_for_small_aoi(
    build_script: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Fortress-sized AOI exports without a prompt."""
    aoi = _write_aoi(tmp_path / "aoi.geojson", _SMALL_AOI)
    n_cells = len(tile_aoi_to_cells(box(*_SMALL_AOI), crs="EPSG:32611"))
    assert n_cells <= build_script.GEE_CELL_WARNING_THRESHOLD
    exporter = MagicMock()
    monkeypatch.setattr(build_script, "EarthEngineExporterEval", exporter)

    code, output = _run_build(module=build_script, aoi=aoi, out_csv=tmp_path / "cubes.csv")

    assert code == 0
    assert "GEE" not in output
    exporter.assert_called_once()
