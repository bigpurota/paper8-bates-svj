"""Write verified release archives without exposing partial files."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


@contextmanager
def verified_zip(destination: Path, *, compresslevel: int | None = None) -> Iterator[ZipFile]:
    """Atomically replace the destination after the caller writes a verified ZIP.

    Args:
        destination: Final archive path.
        compresslevel: Deflate compression level. Defaults to the ZIP library's level.

    Yields:
        An open ZIP file in a temporary directory on the destination filesystem.

    Raises:
        ValueError: ZIP verification detects a corrupt member.
        OSError: The archive cannot be written or published.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".release-", dir=destination.parent) as scratch:
        temporary = Path(scratch) / destination.name
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=compresslevel) as archive:
            yield archive
        with ZipFile(temporary) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"ZIP integrity check failed for {bad_member}")
        temporary.replace(destination)
