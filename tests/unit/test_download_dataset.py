"""Unit tests for ``scripts/download_dataset.py``.

Covers URL/timeout/output-path validation, safe ZIP extraction (including
macOS metadata filtering, Zip Slip protection, and temporary-file cleanup),
streamed HTTP downloads, and CLI flags without making live network calls.

Dependencies:
    - ``pytest``
"""

import io
from pathlib import Path
import shutil
import urllib.request
import zipfile

import pytest

from scripts.download_dataset import (
    USER_AGENT,
    download_dataset,
    download_file,
    extract_xlsx_from_zip,
    main,
)


class _DummyResponse(io.BytesIO):
    """Minimal context-manager BytesIO stream emulating ``urlopen`` responses."""

    def __enter__(self) -> "_DummyResponse":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def _build_zip(archive_path: Path, members: dict[str, bytes]) -> Path:
    """Create a ZIP archive at ``archive_path`` containing ``members``."""
    with zipfile.ZipFile(archive_path, mode="w") as archive:
        for member_name, payload in members.items():
            archive.writestr(member_name, payload)
    return archive_path


def test_extract_xlsx_from_zip_ignores_metadata_and_creates_parents(tmp_path: Path) -> None:
    archive_path = _build_zip(
        tmp_path / "online_retail_II.zip",
        {
            "nested/": b"",
            "__MACOSX/._online_retail_II.xlsx": b"apple-resource-fork",
            "nested/._online_retail_II.xlsx": b"appledouble-sidecar",
            "nested/README.txt": b"ignore me",
            "nested/online_retail_II.xlsx": b"PK\x03\x04fake-xlsx-payload",
        },
    )
    destination = tmp_path / "data" / "raw" / "data.xlsx"

    result = extract_xlsx_from_zip(archive_path, destination)

    assert result == destination
    assert destination.is_file()
    assert destination.read_bytes() == b"PK\x03\x04fake-xlsx-payload"


def test_extract_xlsx_from_zip_prevents_zip_slip_traversal(tmp_path: Path) -> None:
    archive_path = _build_zip(
        tmp_path / "traversal.zip",
        {"../../evil/online_retail_II.xlsx": b"safe-payload"},
    )
    destination = tmp_path / "sandbox" / "raw" / "data.xlsx"

    extract_xlsx_from_zip(archive_path, destination)

    assert destination.read_bytes() == b"safe-payload"
    assert not (tmp_path / "evil").exists()


def test_extract_xlsx_from_zip_raises_for_missing_or_corrupt_archive(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ZIP archive not found"):
        extract_xlsx_from_zip(tmp_path / "missing.zip", tmp_path / "data.xlsx")

    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not a zip archive")
    with pytest.raises(zipfile.BadZipFile):
        extract_xlsx_from_zip(bad_zip, tmp_path / "data.xlsx")


def test_extract_xlsx_from_zip_rejects_zero_or_multiple_workbooks(tmp_path: Path) -> None:
    empty_xlsx_zip = _build_zip(tmp_path / "no_xlsx.zip", {"README.txt": b"hello"})
    with pytest.raises(ValueError, match="Expected exactly one .xlsx file"):
        extract_xlsx_from_zip(empty_xlsx_zip, tmp_path / "data.xlsx")

    multi_xlsx_zip = _build_zip(
        tmp_path / "two_xlsx.zip",
        {"first.xlsx": b"1", "second.xlsx": b"2"},
    )
    with pytest.raises(ValueError, match="Expected exactly one .xlsx file"):
        extract_xlsx_from_zip(multi_xlsx_zip, tmp_path / "data.xlsx")


def test_extract_xlsx_from_zip_cleans_temp_file_on_copy_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_path = _build_zip(tmp_path / "valid.zip", {"online_retail_II.xlsx": b"xlsx-bytes"})
    target_dir = tmp_path / "out"
    destination = target_dir / "data.xlsx"

    def _fail_copy(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copyfileobj", _fail_copy)

    with pytest.raises(OSError, match="disk full"):
        extract_xlsx_from_zip(archive_path, destination)

    assert not destination.exists()
    assert list(target_dir.glob("*.tmp")) == []


def test_download_file_streams_bytes_with_expected_request_headers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    payload = b"chunk-1-" + b"x" * 2048

    def _fake_urlopen(request: urllib.request.Request, timeout: float) -> _DummyResponse:
        captured["url"] = request.full_url
        captured["user_agent"] = request.get_header("User-agent")
        captured["timeout"] = timeout
        return _DummyResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    destination = tmp_path / "downloads" / "archive.zip"

    result = download_file("  https://example.com/retail.zip  ", destination, timeout_seconds=30)

    assert result == destination
    assert destination.read_bytes() == payload
    assert captured["url"] == "https://example.com/retail.zip"
    assert captured["user_agent"] == USER_AGENT
    assert captured["timeout"] == 30.0


@pytest.mark.parametrize(
    "bad_url",
    ["", "   ", "file:///etc/passwd", "ftp://example.com/data.zip", "https://", "not-a-url"],
)
def test_download_file_rejects_invalid_urls(tmp_path: Path, bad_url: str) -> None:
    with pytest.raises(ValueError, match="Download URL"):
        download_file(bad_url, tmp_path / "out.zip")


@pytest.mark.parametrize("bad_timeout", [0, -5, 0.0, float("nan"), float("inf"), True, "10"])
def test_download_file_rejects_invalid_timeouts(tmp_path: Path, bad_timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout_seconds"):
        download_file("https://example.com/data.zip", tmp_path / "out.zip", timeout_seconds=bad_timeout)  # type: ignore[arg-type]


def test_download_dataset_downloads_and_extracts_workbook(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_zip = _build_zip(tmp_path / "upstream.zip", {"online_retail_II.xlsx": b"workbook-content"})
    output_path = tmp_path / "data" / "raw" / "data.xlsx"

    def _fake_download_file(url: str, destination_path: str | Path, timeout_seconds: float = 120.0) -> Path:
        assert url == "https://example.com/online+retail+ii.zip"
        assert timeout_seconds == 45.0
        dest = Path(destination_path)
        dest.write_bytes(source_zip.read_bytes())
        return dest

    monkeypatch.setattr("scripts.download_dataset.download_file", _fake_download_file)

    result = download_dataset(
        output_path,
        url="https://example.com/online+retail+ii.zip",
        timeout_seconds=45.0,
    )

    assert result == output_path
    assert output_path.read_bytes() == b"workbook-content"


def test_download_dataset_rejects_blank_or_directory_output_path(tmp_path: Path) -> None:
    for bad_path in ("", "   "):
        with pytest.raises(ValueError, match="output_path must not be empty"):
            download_dataset(bad_path)

    existing_dir = tmp_path / "existing_dir"
    existing_dir.mkdir()
    with pytest.raises(ValueError, match="existing directory"):
        download_dataset(existing_dir)


def test_main_skips_existing_without_force_and_overwrites_with_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    target = tmp_path / "data" / "raw" / "data.xlsx"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"existing-data")

    calls: list[tuple[Path, str, float]] = []

    def _fake_download_dataset(
        output_path: str | Path,
        *,
        url: str,
        timeout_seconds: float,
    ) -> Path:
        path = Path(output_path)
        calls.append((path, url, timeout_seconds))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fresh-data")
        return path

    monkeypatch.setattr("scripts.download_dataset.download_dataset", _fake_download_dataset)

    exit_skip = main(["--output", str(target)])
    assert exit_skip == 0
    assert calls == []
    assert target.read_bytes() == b"existing-data"
    assert "skipping download" in capsys.readouterr().out

    exit_force = main(["--output", str(target), "--force", "--timeout", "15"])
    assert exit_force == 0
    assert len(calls) == 1
    assert calls[0][0] == target
    assert calls[0][2] == 15.0
    assert target.read_bytes() == b"fresh-data"
    assert "Downloaded and extracted dataset" in capsys.readouterr().out

    fresh_target = tmp_path / "data" / "raw" / "new_data.xlsx"
    exit_fresh = main(["--output", str(fresh_target)])
    assert exit_fresh == 0
    assert len(calls) == 2
    assert fresh_target.read_bytes() == b"fresh-data"
