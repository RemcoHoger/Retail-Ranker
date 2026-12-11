"""Download and extract the UCI Online Retail II dataset to the raw data path.

Fetches the upstream Online Retail II ZIP archive, extracts the single ``.xlsx``
workbook directly into ``PathsConfig.raw_data_path`` without relying on unsafe
relative-path extraction, and streams bytes atomically via a temporary file.

Examples:
    python -m scripts.download_dataset
    python -m scripts.download_dataset --output data/raw/data.xlsx --force

Dependencies:
    - Python standard library (``argparse``, ``math``, ``pathlib``, ``shutil``,
      ``tempfile``, ``urllib``, ``zipfile``).
    - ``configs.configs.PathsConfig`` for the default raw dataset destination.
"""

import argparse
import math
from pathlib import Path
import shutil
import tempfile
from urllib.parse import urlparse
import urllib.request
import zipfile

from configs.configs import PathsConfig

DATASET_ZIP_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DEFAULT_RAW_DATA_PATH = Path(PathsConfig.raw_data_path)
DEFAULT_TIMEOUT_SECONDS = 120.0
ALLOWED_URL_SCHEMES = frozenset({"http", "https"})
CHUNK_SIZE_BYTES = 1024 * 1024
USER_AGENT = "retail-ranker-dataset-downloader/1.0"
XLSX_SUFFIX = ".xlsx"
MACOSX_METADATA_PREFIX = "__MACOSX/"
APPLEDOUBLE_PREFIX = "._"


def _validate_download_url(url: str) -> str:
    """Validate that a download URL uses an allowed HTTP(S) scheme and host.

    Args:
        url: Download URL to validate.

    Returns:
        Stripped URL string.

    Raises:
        ValueError: If ``url`` is not a non-empty string with an HTTP/HTTPS
            scheme and non-empty network location.
    """
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Download URL must be a non-empty string.")

    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise ValueError(f"Download URL must use http or https with a valid host, got {url!r}")
    return cleaned


def _validate_timeout(timeout_seconds: float) -> float:
    """Validate that a network timeout is a finite strictly positive number.

    Args:
        timeout_seconds: Request timeout in seconds.

    Returns:
        Validated timeout as a float.

    Raises:
        ValueError: If ``timeout_seconds`` is a boolean, non-numeric,
            non-finite, or ``<= 0``.
    """
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not math.isfinite(timeout_seconds)
        or timeout_seconds <= 0
    ):
        raise ValueError(f"timeout_seconds must be a finite positive number, got {timeout_seconds!r}")
    return float(timeout_seconds)


def _validate_output_path(output_path: str | Path) -> Path:
    """Validate that an output path is non-empty and not an existing directory.

    Args:
        output_path: Destination file path.

    Returns:
        Validated ``Path`` instance.

    Raises:
        ValueError: If ``output_path`` is not a ``str`` or ``Path``, is blank,
            or points to an existing directory.
    """
    if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
        raise ValueError("output_path must not be empty.")

    target = Path(output_path)
    if target.is_dir():
        raise ValueError(f"output_path points to an existing directory: {target}")
    return target


def _select_xlsx_member(archive: zipfile.ZipFile) -> zipfile.ZipInfo:
    """Return the single Excel workbook member inside a ZIP archive.

    Ignores macOS metadata entries (``__MACOSX/`` and ``._*`` AppleDouble files).

    Args:
        archive: Open ``ZipFile`` instance.

    Returns:
        The matching ``ZipInfo`` entry for the workbook.

    Raises:
        ValueError: If zero or more than one ``.xlsx`` workbook exists in the archive.
    """
    candidates = [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and not info.filename.startswith(MACOSX_METADATA_PREFIX)
        and not Path(info.filename).name.startswith(APPLEDOUBLE_PREFIX)
        and info.filename.lower().endswith(XLSX_SUFFIX)
    ]
    if len(candidates) != 1:
        names = [info.filename for info in candidates]
        raise ValueError(f"Expected exactly one {XLSX_SUFFIX} file in archive, found {len(candidates)}: {names}")
    return candidates[0]


def extract_xlsx_from_zip(archive_path: str | Path, destination_path: str | Path) -> Path:
    """Extract the single ``.xlsx`` workbook from a ZIP archive to ``destination_path``.

    Streams bytes directly from the selected archive member into a sibling
    temporary file before atomically replacing ``destination_path``, avoiding
    ``ZipFile.extract`` relative-path traversal risks.

    Args:
        archive_path: Path to the downloaded ZIP archive.
        destination_path: Destination file path for the extracted ``.xlsx`` file.

    Returns:
        Path to the extracted workbook file.

    Raises:
        FileNotFoundError: If ``archive_path`` does not exist or is not a file.
        ValueError: If ``destination_path`` is invalid or the archive does not
            contain exactly one ``.xlsx`` workbook.
        zipfile.BadZipFile: If ``archive_path`` is not a valid ZIP archive.
    """
    source_archive = Path(archive_path)
    if not source_archive.is_file():
        raise FileNotFoundError(f"ZIP archive not found: {source_archive}")

    target = _validate_output_path(destination_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(source_archive, mode="r") as archive:
        member = _select_xlsx_member(archive)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".tmp") as tmp_file:
            temp_path = Path(tmp_file.name)
        try:
            with archive.open(member, mode="r") as src_stream, temp_path.open("wb") as dst_stream:
                shutil.copyfileobj(src_stream, dst_stream, length=CHUNK_SIZE_BYTES)
            temp_path.replace(target)
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise

    return target


def download_file(
    url: str,
    destination_path: str | Path,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Path:
    """Stream a remote HTTP(S) resource to ``destination_path``.

    Args:
        url: HTTP or HTTPS URL to fetch.
        destination_path: Local file path to write.
        timeout_seconds: Network socket timeout in seconds.

    Returns:
        Path to the downloaded file.

    Raises:
        ValueError: If ``url``, ``destination_path``, or ``timeout_seconds`` is invalid.
    """
    validated_url = _validate_download_url(url)
    validated_timeout = _validate_timeout(timeout_seconds)
    target = _validate_output_path(destination_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    request = urllib.request.Request(validated_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=validated_timeout) as response, target.open("wb") as output_stream:
        shutil.copyfileobj(response, output_stream, length=CHUNK_SIZE_BYTES)

    return target


def download_dataset(
    output_path: str | Path = DEFAULT_RAW_DATA_PATH,
    *,
    url: str = DATASET_ZIP_URL,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Path:
    """Download the Online Retail II ZIP archive and extract it to ``output_path``.

    Args:
        output_path: Destination path for the extracted ``.xlsx`` workbook.
        url: Upstream ZIP archive URL.
        timeout_seconds: HTTP request timeout in seconds.

    Returns:
        Path to the extracted ``.xlsx`` workbook.

    Raises:
        ValueError: If ``output_path``, ``url``, ``timeout_seconds``, or archive
            contents are invalid.
    """
    target = _validate_output_path(output_path)
    _validate_download_url(url)
    _validate_timeout(timeout_seconds)

    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_path = Path(tmp_dir) / "dataset.zip"
        download_file(url, archive_path, timeout_seconds=timeout_seconds)
        return extract_xlsx_from_zip(archive_path, target)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``download_dataset.py``."""
    parser = argparse.ArgumentParser(description="Download and unpack the UCI Online Retail II dataset.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_RAW_DATA_PATH),
        help=f"Destination path for the extracted .xlsx workbook (default: {DEFAULT_RAW_DATA_PATH}).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=DATASET_ZIP_URL,
        help="Upstream ZIP archive URL for the Online Retail II dataset.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite the output file if it already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint to download and extract the raw Online Retail II dataset."""
    args = build_parser().parse_args(argv)
    target = _validate_output_path(args.output)
    if target.is_file() and not args.force:
        print(f"Dataset already exists at {target}; skipping download (use --force to overwrite).")
        return 0

    downloaded_path = download_dataset(target, url=args.url, timeout_seconds=args.timeout)
    print(f"Downloaded and extracted dataset to {downloaded_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
