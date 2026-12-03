r"""Operator entry point — build FSC input cubes over an AOI via the GEE URL pipeline.

Given an AOI GeoJSON and a ``[start_date, end_date]`` range of window-end days, this
script tiles the AOI into a regular 1 km lattice in ``--cell-crs`` (the **Mode B** tiler, the
same one :func:`snow_galileo.data.local_sources.grid.build_grid` uses), emits the cube
CSV in the exact schema the **original GEE exporter** consumes, and runs
:meth:`EarthEngineExporterEval.export_from_csv_utm` in ``url`` mode to download one 8-day
cube per ``(cell, day)`` pair.

**Why Mode B (not the legacy sampled cells).** A continuous AOI needs a gapless,
lattice-aligned tiling so the downloaded cubes tile seamlessly. Mode B snaps every tile to
a whole-``CELL_SIZE_M`` origin, guaranteeing a common lattice and uniform 1 km cells — the
prerequisite for stitching the results later like ``InferenceGridDriver`` /
``DailyMosaicWriter`` do. The legacy sampled-cell CSV (Mode A) is a scatter with holes and
must not be used for continuous coverage.

**CSV contract (verified against the live reader).**
:meth:`EarthEngineExporterEval.export_from_csv_utm` reads
``date, crs, center_lat, center_lon, min_x, max_x, min_y, max_y`` (``eo_eval.py:611-618``).
It uses ``center_lat`` / ``center_lon`` only to name the output file and derives the export
geometry from the UTM ``min/max`` bounds + per-row ``crs`` (reprojecting to 4326 itself).
NOTE: this differs from :func:`grid.build_cube_dataframe`, which emits ``center_x`` / ``center_y``.
This script delegates to :func:`grid.build_cube_dataframe_for_gee_utm` — the adapter that emits
what the reader consumes, with ``center_lat`` / ``center_lon`` populated with the cell
centre reprojected to true decimal degrees (CRS-correct, not mislabelled eastings).

**Downstream stitching seam (not handled here).** The GEE url output is named
``PR_{date}_{lat:.16f}_{lon:.16f}.tif_{crs}.tif``, which does **not** match the driver's
``build_cube_filename`` (``PR_{date}_{lat}_{lon}_SC00.tif``). A future stitcher must parse
these filenames (or map by the CSV's UTM bounds / ``cell_id``) itself. Cube download is
unaffected.

Example:
    uv run python scripts/developer_scripts/fortress_mountain_basin/build_aoi_cubes_gee_url.py \\
        --aoi data/fortress_mountain_basin_aoi.geojson \\
        --start-date 2025-04-06 --end-date 2025-04-13 \\
        --cell-crs EPSG:32611 \\
        --tifs-folder fortress_cubes --dry-run
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Optional

import structlog
import typer
from pyproj import CRS, Transformer
from shapely.geometry import Polygon
from shapely.ops import transform as shapely_transform

from snow_galileo.data import EarthEngineExporterEval

# Reuse the canonical Mode-B tiler and the GEE-UTM cube-CSV builder — never re-implement
# the lattice-snap or the centre-reprojection logic (a second copy would be a
# seam-alignment / wrong-projection bug waiting to happen).
from snow_galileo.data.local_sources.grid import (
    GEOGRAPHIC_CRS,
    build_cube_dataframe_for_gee_utm,
    generate_date_list,
    load_aoi_polygon,
    normalize_grid_crs,
    tile_aoi_to_cells,
)

logger = structlog.get_logger(__name__)

app = typer.Typer(add_completion=False, help="Build AOI FSC cubes via the GEE URL pipeline.")

#: The GeoJSON default CRS (RFC 7946): WGS84 lon/lat.
_DEFAULT_GEOJSON_CRS: str = "EPSG:4326"

#: Measured cost per cube on 2026-12-03 (see docs/hybrid_inference_pipeline.md, "Cost: time
#: and GEE quota"): EECU over 455 cubes on 6 dates, wall time over 150 cubes at 16 workers. Wall time
#: scaled linearly with workers from 4 to 16; above 16 it is unmeasured and nears the
#: 6,000 requests/min project quota (16 workers peaked at ~2,600).
EECU_SECONDS_PER_CUBE: float = 17.0
WALL_SECONDS_PER_CUBE: float = 2.1
WALL_MEASURED_WORKERS: int = 16
DEFAULT_MAX_WORKERS: int = 16

#: GEE noncommercial monthly quotas, per project.
COMMUNITY_QUOTA_EECU_HOURS: float = 150.0
CONTRIBUTOR_QUOTA_EECU_HOURS: float = 1000.0

#: Cube count above which the export asks for confirmation: about 4.7 EECU-h (3% of a
#: Community quota), ~35 min at 16 workers.
GEE_CUBE_WARNING_THRESHOLD: int = 1000

_SECONDS_PER_HOUR: int = 3600


def _load_aoi_geographic(aoi_path: Path) -> Polygon:
    """Load the AOI as a lon/lat (:data:`GEOGRAPHIC_CRS`) polygon, honouring its CRS.

    Reads the GeoJSON's declared CRS (``crs.properties.name``; default WGS84 lon/lat per
    RFC 7946) and reprojects the polygon to EPSG:4326 if it is anything else, so the AOI is
    always handed to the Mode-B tiler in the CRS it expects. CRS is law: a UTM AOI fed in
    as if it were degrees would produce garbage tiles.

    Args:
        aoi_path: Path to a GeoJSON with exactly one ``Polygon`` feature.

    Returns:
        The AOI as a shapely :class:`~shapely.geometry.Polygon` in lon/lat.

    Raises:
        ValueError: If the file does not hold exactly one ``Polygon`` feature.
    """
    raw = json.loads(aoi_path.read_text())
    poly = load_aoi_polygon(aoi_path=aoi_path)

    crs_name = raw.get("crs", {}).get("properties", {}).get("name")
    src_crs = (
        CRS.from_user_input(crs_name) if crs_name else CRS.from_user_input(_DEFAULT_GEOJSON_CRS)
    )
    if src_crs != CRS.from_user_input(GEOGRAPHIC_CRS):
        # always_xy=True: keep (lon, lat) order regardless of the source's declared axes.
        to_geo = Transformer.from_crs(src_crs, GEOGRAPHIC_CRS, always_xy=True)
        poly = shapely_transform(lambda xs, ys: to_geo.transform(xs, ys), poly)
        logger.info("reprojected_aoi", src_crs=src_crs.to_string(), dst_crs=GEOGRAPHIC_CRS)

    return poly


def _read_date_file(filename: str) -> list[date]:
    with open(filename, "r", encoding="utf-8") as f:
        lines = []
        for line in f:
            line = line.strip()
            lines.append(date.fromisoformat(line))
        return lines


@app.command()
def main(
    aoi: Annotated[Path, typer.Option(help="AOI GeoJSON (single Polygon; any declared CRS).")],
    cell_crs: Annotated[
        str,
        typer.Option(help="Projected metre CRS of the cell grid and cubes, e.g. EPSG:32611."),
    ],
    start_date: Annotated[
        str | None, typer.Option(help="First window-end day, YYYY-MM-DD (inclusive).")
    ] = None,
    end_date: Annotated[
        str | None, typer.Option(help="Last window-end day, YYYY-MM-DD (inclusive).")
    ] = None,
    days: Annotated[
        str | None,
        typer.Option(
            help="File of dates, newline separated, format 'YYYY-MM-DD' . Using this option overrides 'start_date' and 'end_date'."
        ),
    ] = None,
    tifs_folder: Annotated[
        str,
        typer.Option(help="Cube download folder NAME (created under the configured DATA_FOLDER)."),
    ] = "aoi_cubes",
    out_csv: Annotated[Path, typer.Option(help="Where to write the generated cube CSV.")] = Path(
        "configs/aoi_cubes/cube_cells.csv"
    ),
    mode: Annotated[
        str, typer.Option(help="GEE export mode: 'url' (download), 'cloud', or 'drive'.")
    ] = "url",
    max_workers: Annotated[
        int,
        typer.Option(
            min=1,
            help="Parallel download threads (url mode only). 16 uses ~43% of the default "
            "6,000 requests/min GEE project quota; more risks 429s. 1 = serial.",
        ),
    ] = DEFAULT_MAX_WORKERS,
    limit: Annotated[
        Optional[int],
        typer.Option(help="Cap the number of CSV rows (smoke run); None = all (cell, day) pairs."),
    ] = None,
    check_gcp: Annotated[
        bool, typer.Option(help="Check Google Cloud Storage for already-exported tifs first.")
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(help="Only build/write the cube CSV; do not touch Earth Engine."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            help="Export without asking, even above the cube threshold (non-interactive jobs).",
        ),
    ] = False,
) -> None:
    """Tile the AOI, emit the cube CSV, and (unless ``--dry-run``) download cubes via GEE."""
    if mode not in {"url", "cloud", "drive"}:
        raise typer.BadParameter(f"mode must be url/cloud/drive, got {mode!r}.")

    if not start_date and not end_date and not days:
        raise typer.BadParameter("Either 'start_date' and 'end_date', or 'days' are required.")

    try:
        grid_crs = normalize_grid_crs(cell_crs)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--cell-crs") from exc

    date_list = []
    if start_date and end_date:
        date_list = generate_date_list(
            date.fromisoformat(start_date), date.fromisoformat(end_date)
        )

    if days:
        date_list = _read_date_file(days)

    # Tile the polygon, not the path: _load_aoi_geographic honours the declared CRS.
    list_of_cells = tile_aoi_to_cells(aoi=_load_aoi_geographic(aoi), crs=grid_crs)

    if not list_of_cells:
        raise typer.BadParameter(f"AOI {aoi} tiled to zero cells (check CRS).")

    frame = build_cube_dataframe_for_gee_utm(list_of_cells, crs=grid_crs, days=date_list)

    if limit is not None:
        frame = frame.head(limit)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    logger.info(
        "wrote_cube_csv",
        path=str(out_csv),
        cells=len(list_of_cells),
        days=len(date_list),
        cubes_to_export=len(frame),
    )

    cube_count = len(frame)
    # ponytail: linear in workers, measured 4 to 16; optimistic above 16.
    wall_seconds_per_cube = WALL_SECONDS_PER_CUBE * WALL_MEASURED_WORKERS / max_workers
    wall_hours = cube_count * wall_seconds_per_cube / _SECONDS_PER_HOUR
    eecu_hours = cube_count * EECU_SECONDS_PER_CUBE / _SECONDS_PER_HOUR
    community_percent = 100 * eecu_hours / COMMUNITY_QUOTA_EECU_HOURS
    contributor_percent = 100 * eecu_hours / CONTRIBUTOR_QUOTA_EECU_HOURS
    typer.echo(
        f"Estimate for {cube_count} cubes: ~{wall_hours:.1f} h of downloading at "
        f"--max-workers {max_workers}, ~{eecu_hours:.1f} EECU-h ({community_percent:.1f}% of a "
        f"Community quota, {contributor_percent:.1f}% of a Contributor quota)."
    )

    if dry_run:
        typer.echo(
            f"[dry-run] Wrote {cube_count} rows ({len(list_of_cells)} cells x {len(date_list)} days) "
            f"to {out_csv}. No cubes downloaded."
        )
        return

    if cube_count > GEE_CUBE_WARNING_THRESHOLD and not yes:
        typer.echo(
            f"WARNING: {cube_count} cubes is over the {GEE_CUBE_WARNING_THRESHOLD}-cube threshold. "
            "GEE usage is limited; check the estimate above against the project's quota. "
            "Pass --yes to skip this prompt."
        )
        typer.confirm("Export these cubes from GEE?", abort=True)

    exporter = EarthEngineExporterEval(check_gcp=check_gcp, mode=mode, tifs_folder=tifs_folder)
    logger.info(
        "export_start",
        mode=mode,
        tifs_folder=tifs_folder,
        cubes=len(frame),
        max_workers=max_workers,
    )
    # Native-UTM export: pins every tile to the shared UTM lattice (no EPSG:4326 round-trip)
    # and exports each cell at its exact canonical bounds — no overlap halo, so every cube is
    # exactly 100x100 (an oversized cube would be randomly cropped and misregistered; see
    # export_from_csv_utm_native and infer_aoi_cubes._check_cube_shape).
    exporter.export_from_csv_utm_native(csv_file=str(out_csv), max_workers=max_workers)
    logger.info("export_complete", mode=mode, tifs_folder=tifs_folder, cubes=len(frame))


if __name__ == "__main__":
    app()
