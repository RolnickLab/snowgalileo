"""LocalPaths resolves against the repo root, never the process CWD."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from snow_galileo.data.local_sources.paths import (
    ENV_FILE,
    REPO_ROOT,
    LocalPaths,
    resolve_existing_path,
)


def test_repo_root_is_the_repo() -> None:
    assert (REPO_ROOT / "pyproject.toml").is_file()


def test_defaults_resolve_from_any_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    paths = LocalPaths()

    assert paths.raw_root == REPO_ROOT / "data/bow_valley_selection_raw"
    assert paths.clipped_root == REPO_ROOT / "data/clipped_bow_valley_selection_raw"
    assert paths.processing_root == REPO_ROOT / "data/bow_valley_processing"
    assert paths.aoi_path == REPO_ROOT / "data/bow_valley_inference_aoi.geojson"


def test_relative_env_override_anchors_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCAL_RAW_ROOT", "data/other_raw")

    paths = LocalPaths()

    assert paths.raw_root == REPO_ROOT / "data/other_raw"


def test_absolute_env_override_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_PROCESSING_ROOT", str(tmp_path))

    paths = LocalPaths()

    assert paths.processing_root == tmp_path


def test_env_file_is_anchored_to_repo_root() -> None:
    # A bare ".env" would be looked up in the CWD and silently skipped elsewhere.
    assert ENV_FILE == REPO_ROOT / ".env"


def test_local_env_file_never_reaches_the_suite(tmp_path: Path) -> None:
    """Neither .env reader sees a developer's .env (isolation set in tests/conftest.py)."""
    probe = "SNOW_GALILEO_DOTENV_PROBE"
    env_file = tmp_path / ".env"
    env_file.write_text(f"{probe}=leaked\n")

    load_dotenv(env_file)
    leaked = os.environ.pop(probe, None)  # pop so a regression cannot leak into other tests

    assert leaked is None
    assert LocalPaths.model_config["env_file"] is None


def test_resolve_existing_path_prefers_path_as_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pyproject.toml exists both in the CWD and at the repo root; the CWD copy must win.
    (tmp_path / "pyproject.toml").write_text("")
    monkeypatch.chdir(tmp_path)

    resolved = resolve_existing_path("pyproject.toml")

    assert resolved.resolve() == tmp_path / "pyproject.toml"


def test_resolve_existing_path_falls_back_to_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    resolved = resolve_existing_path(Path("pyproject.toml"))

    assert resolved == REPO_ROOT / "pyproject.toml"


def test_resolve_existing_path_raises_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError):
        resolve_existing_path("does/not/exist.geojson")
