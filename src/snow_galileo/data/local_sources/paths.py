"""Centralized data-root paths for the Bow Valley local-source pipeline.

Every stage (clip, audit, viewer, STAC, future cube assembly) resolves its data
roots from :class:`LocalPaths` rather than hardcoding them, so the pipeline can
be repointed at a different region or storage layout without editing code: set
the ``LOCAL_*`` environment variables (or a repo-root ``.env``) and/or repoint
the ``data/`` symlinks.

See ``data/BOW_VALLEY_DATA_LAYOUT.md`` for the full path contract and the symlink/portability
notes.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchored on this file, not the CWD, so scripts run from any directory resolve
# the same roots. Assumes an editable install (the package lives in the repo).
REPO_ROOT: Path = Path(__file__).resolve().parents[4]

#: Absolute, so it is found from any CWD (a bare ".env" is silently skipped elsewhere).
ENV_FILE: Path = REPO_ROOT / ".env"


def anchor_to_repo_root(path: Path) -> Path:
    """Return ``path`` unchanged if absolute, else ``REPO_ROOT / path``.

    For config values (inputs and outputs alike): a relative path in a settings
    file or env var means repo-relative, never CWD-relative.
    """
    if path.is_absolute():
        return path
    anchored = REPO_ROOT / path
    return anchored


def resolve_existing_path(path: str | Path) -> Path:
    """Return ``path`` as given if it exists, else anchored to the repo root.

    Lets scripts accept repo-relative paths from any working directory. For
    inputs only: an output path that does not exist yet will raise.

    Args:
        path: Absolute, CWD-relative or repo-relative path.

    Returns:
        The first existing candidate: ``path`` as given, then ``REPO_ROOT / path``.

    Raises:
        FileNotFoundError: If neither candidate exists.
    """
    as_given = Path(path)
    if as_given.exists():
        return as_given

    from_repo_root: Path = anchor_to_repo_root(as_given)
    if from_repo_root.exists():
        return from_repo_root

    raise FileNotFoundError(f"Path not found as given or under {REPO_ROOT}: {path}")


class LocalPaths(BaseSettings):
    """Resolvable data roots for the local-source pipeline.

    All paths default to the repo's standard ``data/`` layout. Relative values,
    whether defaults or ``LOCAL_*`` overrides, resolve against :data:`REPO_ROOT`,
    never the process CWD. Override any of them via the ``LOCAL_`` environment
    prefix, e.g. ``LOCAL_RAW_ROOT=/mnt/region2/raw``.

    Attributes:
        raw_root: Untouched per-modality download archive (read-only input).
        clipped_root: AOI-clipped archive; the single root every downstream
            adapter reads.
        processing_root: Stage-2 cube-assembly tree (intermediate cache +
            assembled cubes under ``cubes/`` + daily FSC COGs). The cubes are the
            durable end-product; there is no separate cube-archive root.
        aoi_path: Authoritative AOI polygon (EPSG:4326, single-Polygon GeoJSON).
    """

    model_config = SettingsConfigDict(
        env_prefix="LOCAL_",
        env_file=ENV_FILE,
        extra="ignore",
        frozen=True,
        validate_default=True,
    )

    raw_root: Path = Path("data/bow_valley_selection_raw")
    clipped_root: Path = Path("data/clipped_bow_valley_selection_raw")
    processing_root: Path = Path("data/bow_valley_processing")
    aoi_path: Path = Path("data/bow_valley_inference_aoi.geojson")

    @field_validator("raw_root", "clipped_root", "processing_root", "aoi_path", mode="after")
    @classmethod
    def _anchor_to_repo_root(cls, value: Path) -> Path:
        return anchor_to_repo_root(value)
