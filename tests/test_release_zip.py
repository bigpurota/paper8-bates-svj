"""Check atomic publication of the research release archives."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from src.release_zip import verified_zip


def test_overlapping_writers_publish_only_complete_archives(tmp_path: Path) -> None:
    destination = tmp_path / "release.zip"
    with verified_zip(destination) as first:
        first.writestr("first.txt", "first")
        with verified_zip(destination) as second:
            second.writestr("second.txt", "second")
        with ZipFile(destination) as published:
            assert published.namelist() == ["second.txt"]
    with ZipFile(destination) as published:
        assert published.namelist() == ["first.txt"]
    assert list(tmp_path.iterdir()) == [destination]


def test_failed_integrity_check_preserves_existing_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    destination = tmp_path / "release.zip"
    with verified_zip(destination) as archive:
        archive.writestr("stable.txt", "stable")
    original = destination.read_bytes()

    monkeypatch.setattr(ZipFile, "testzip", lambda archive: "bad.txt")
    with pytest.raises(ValueError, match="bad.txt"):
        with verified_zip(destination) as archive:
            archive.writestr("bad.txt", "bad")
    assert destination.read_bytes() == original
    assert list(tmp_path.iterdir()) == [destination]
