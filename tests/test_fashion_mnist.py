from __future__ import annotations

import errno
import gzip
import hashlib
import os
import stat
import struct
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from email.message import Message
from pathlib import Path
from types import SimpleNamespace, TracebackType
from typing import IO, Final, Literal, Self, cast

import pytest

import shardlift.fashion_mnist as fashion_mnist_module
from shardlift.fashion_mnist import (
    FASHION_MNIST_COMMIT,
    FASHION_MNIST_RAW_ROOT,
    FASHION_MNIST_RESOURCES,
    IMAGE_MAGIC,
    LABEL_MAGIC,
    TEST_IMAGES_RESOURCE,
    TEST_LABELS_RESOURCE,
    TRAIN_IMAGES_RESOURCE,
    TRAIN_LABELS_RESOURCE,
    FashionMNISTCacheError,
    FashionMNISTDownloadError,
    FashionMNISTGzipError,
    FashionMNISTIDXError,
    FashionMNISTIntegrityError,
    FashionMNISTLabels,
    FashionMNISTResource,
    FashionMNISTSplit,
    IDXLimits,
    acquire_resource,
    decompress_gzip,
    load_fashion_mnist,
    parse_fashion_mnist_split,
    parse_idx_images,
    parse_idx_labels,
)

TINY_COUNT: Final = 3
TINY_ROWS: Final = 2
TINY_COLUMNS: Final = 3
TINY_PIXELS: Final = bytes(range(TINY_COUNT * TINY_ROWS * TINY_COLUMNS))
TINY_LABELS: Final = bytes((0, 9, 4))
TINY_LIMITS: Final = IDXLimits(
    max_samples=TINY_COUNT,
    max_rows=TINY_ROWS,
    max_columns=TINY_COLUMNS,
    max_image_idx_bytes=16 + len(TINY_PIXELS) + 8,
    max_label_idx_bytes=8 + len(TINY_LABELS) + 8,
)


def image_idx(
    *,
    magic: int = IMAGE_MAGIC,
    count: int = TINY_COUNT,
    rows: int = TINY_ROWS,
    columns: int = TINY_COLUMNS,
    pixels: bytes = TINY_PIXELS,
) -> bytes:
    return struct.pack(">IIII", magic, count, rows, columns) + pixels


def label_idx(
    *,
    magic: int = LABEL_MAGIC,
    count: int = TINY_COUNT,
    labels: bytes = TINY_LABELS,
) -> bytes:
    return struct.pack(">II", magic, count) + labels


def gzip_member(payload: bytes) -> bytes:
    return gzip.compress(payload, compresslevel=9, mtime=0)


def tiny_resource(
    data: bytes,
    *,
    filename: str = "tiny-images.gz",
    kind: Literal["images", "labels"] = "images",
    compressed_limit: int | None = None,
    decompressed_limit: int = 1_024,
) -> FashionMNISTResource:
    return FashionMNISTResource(
        split="train",
        kind=kind,
        filename=filename,
        url=f"https://example.invalid/{filename}",
        sha256=hashlib.sha256(data).hexdigest(),
        expected_count=TINY_COUNT,
        max_compressed_bytes=compressed_limit or max(1, len(data)),
        max_decompressed_bytes=decompressed_limit,
    )


class FakeDownloader:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = payloads
        self.calls: list[tuple[str, int]] = []

    def __call__(self, url: str, *, max_bytes: int) -> bytes:
        self.calls.append((url, max_bytes))
        return self.payloads[url]


class FakeHTTPResponse:
    def __init__(
        self,
        url: str,
        chunks: list[object],
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._url = url
        self._chunks = chunks
        self.headers = Message()
        for key, value in (headers or {}).items():
            self.headers[key] = value

    def geturl(self) -> str:
        return self._url

    def read(self, size: int) -> bytes:
        assert size > 0
        if not self._chunks:
            return b""
        value = self._chunks.pop(0)
        if isinstance(value, BaseException):
            raise value
        return cast(bytes, value)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback


class FakeOpener:
    def __init__(self, response: FakeHTTPResponse) -> None:
        self.response = response
        self.request: urllib.request.Request | None = None

    def open(self, request: urllib.request.Request, *, timeout: float) -> FakeHTTPResponse:
        assert timeout == 30.0
        self.request = request
        return self.response


def install_fake_opener(
    monkeypatch: pytest.MonkeyPatch,
    response: FakeHTTPResponse,
) -> FakeOpener:
    opener = FakeOpener(response)
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *_handlers: opener,
    )
    return opener


def test_declared_resources_are_exact_commit_pinned_identities() -> None:
    assert FASHION_MNIST_COMMIT == "b2617bb6d3ffa2e429640350f613e3291e10b141"
    assert FASHION_MNIST_RAW_ROOT.endswith(f"/{FASHION_MNIST_COMMIT}/data/fashion")
    assert FASHION_MNIST_RESOURCES == (
        TRAIN_IMAGES_RESOURCE,
        TRAIN_LABELS_RESOURCE,
        TEST_IMAGES_RESOURCE,
        TEST_LABELS_RESOURCE,
    )
    assert {resource.filename: resource.sha256 for resource in FASHION_MNIST_RESOURCES} == {
        "train-images-idx3-ubyte.gz": (
            "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84"
        ),
        "train-labels-idx1-ubyte.gz": (
            "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845"
        ),
        "t10k-images-idx3-ubyte.gz": (
            "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"
        ),
        "t10k-labels-idx1-ubyte.gz": (
            "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5"
        ),
    }
    assert all(
        resource.url == f"{FASHION_MNIST_RAW_ROOT}/{resource.filename}"
        for resource in FASHION_MNIST_RESOURCES
    )


def test_tiny_split_is_parsed_into_immutable_raw_bytes() -> None:
    split = parse_fashion_mnist_split(
        "train",
        image_idx(),
        label_idx(),
        expected_count=TINY_COUNT,
        expected_rows=TINY_ROWS,
        expected_columns=TINY_COLUMNS,
        limits=TINY_LIMITS,
    )

    assert split.count == TINY_COUNT
    assert split.rows == TINY_ROWS
    assert split.columns == TINY_COLUMNS
    assert split.pixels == TINY_PIXELS
    assert split.labels == TINY_LABELS
    assert isinstance(split.pixels, bytes)
    with pytest.raises(FrozenInstanceError):
        split.count = 4  # type: ignore[misc]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "invalid"},
        {"count": 0},
        {"pixels": bytearray(TINY_PIXELS)},
        {"pixels": TINY_PIXELS[:-1]},
        {"labels": TINY_LABELS[:-1]},
    ],
)
def test_split_record_rejects_mutable_or_inconsistent_payloads(
    kwargs: dict[str, object],
) -> None:
    values: dict[str, object] = {
        "name": "train",
        "count": TINY_COUNT,
        "rows": TINY_ROWS,
        "columns": TINY_COLUMNS,
        "pixels": TINY_PIXELS,
        "labels": TINY_LABELS,
    }
    values.update(kwargs)

    with pytest.raises((TypeError, ValueError)):
        FashionMNISTSplit(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (image_idx(magic=0), "magic"),
        (image_idx(count=2), "count"),
        (image_idx(count=0, pixels=b""), "count"),
        (image_idx(rows=1), "dimensions"),
        (image_idx(columns=4), "dimensions"),
        (image_idx()[:-1], "truncated"),
        (image_idx() + b"x", "trailing"),
    ],
)
def test_image_idx_rejects_corruption(data: bytes, message: str) -> None:
    with pytest.raises(FashionMNISTIDXError, match=message):
        parse_idx_images(
            data,
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=TINY_LIMITS,
        )


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (label_idx(magic=0), "magic"),
        (label_idx(count=2), "count"),
        (label_idx(count=0, labels=b""), "count"),
        (label_idx(labels=b"\x00\x0a\x02"), "range"),
        (label_idx()[:-1], "truncated"),
        (label_idx() + b"x", "trailing"),
    ],
)
def test_label_idx_rejects_corruption(data: bytes, message: str) -> None:
    with pytest.raises(FashionMNISTIDXError, match=message):
        parse_idx_labels(data, expected_count=TINY_COUNT, limits=TINY_LIMITS)


def test_idx_limits_are_enforced_before_payload_use() -> None:
    too_small = IDXLimits(
        max_samples=2,
        max_rows=TINY_ROWS,
        max_columns=TINY_COLUMNS,
        max_image_idx_bytes=16 + len(TINY_PIXELS),
        max_label_idx_bytes=8 + len(TINY_LABELS),
    )
    with pytest.raises(FashionMNISTIDXError, match="count"):
        parse_idx_images(
            image_idx(),
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=too_small,
        )

    byte_limited = IDXLimits(
        max_samples=TINY_COUNT,
        max_rows=TINY_ROWS,
        max_columns=TINY_COLUMNS,
        max_image_idx_bytes=16 + len(TINY_PIXELS) - 1,
        max_label_idx_bytes=8 + len(TINY_LABELS) - 1,
    )
    with pytest.raises(FashionMNISTIDXError, match="byte budget"):
        parse_idx_images(
            image_idx(),
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=byte_limited,
        )
    with pytest.raises(FashionMNISTIDXError, match="byte budget"):
        parse_idx_labels(label_idx(), expected_count=TINY_COUNT, limits=byte_limited)


def test_gzip_round_trip_and_all_output_limits() -> None:
    payload = image_idx()
    compressed = gzip_member(payload)

    assert (
        decompress_gzip(
            compressed,
            max_compressed_bytes=len(compressed),
            max_decompressed_bytes=len(payload),
        )
        == payload
    )
    with pytest.raises(FashionMNISTGzipError, match="compressed byte budget"):
        decompress_gzip(
            compressed,
            max_compressed_bytes=len(compressed) - 1,
            max_decompressed_bytes=len(payload),
        )
    with pytest.raises(FashionMNISTGzipError, match="decompressed byte budget"):
        decompress_gzip(
            gzip_member(b"x" * 4_096),
            max_compressed_bytes=1_024,
            max_decompressed_bytes=128,
        )


def gzip_with_optional_header_fields(payload: bytes) -> bytes:
    original = gzip_member(payload)
    header = bytearray(original[:10])
    header[3] = 0x04 | 0x08 | 0x10 | 0x02
    optional = b"\x03\x00xyz" + b"fixture.bin\x00" + b"comment\x00"
    header_crc = (zlib.crc32(header + optional) & 0xFFFF).to_bytes(2, "little")
    return bytes(header) + optional + header_crc + original[10:]


def test_gzip_optional_header_fields_are_bounded_and_validated() -> None:
    payload = label_idx()
    compressed = gzip_with_optional_header_fields(payload)

    assert (
        decompress_gzip(
            compressed,
            max_compressed_bytes=len(compressed),
            max_decompressed_bytes=len(payload),
        )
        == payload
    )

    malformed_headers = (
        bytes(bytearray(compressed[:3]) + bytes((compressed[3] | 0x04,)))
        + compressed[4:10]
        + compressed[-8:],
        compressed[:10] + b"\xff\xff" + compressed[-8:],
        compressed[:10] + b"unterminated" + compressed[-8:],
    )
    for malformed in malformed_headers:
        with pytest.raises(FashionMNISTGzipError):
            decompress_gzip(
                malformed,
                max_compressed_bytes=len(malformed),
                max_decompressed_bytes=len(payload),
            )

    missing_body = bytearray(gzip_member(payload))
    missing_body[3] = 0
    missing_body = missing_body[:10] + missing_body[-8:]
    with pytest.raises(FashionMNISTGzipError, match="body is missing"):
        decompress_gzip(
            bytes(missing_body),
            max_compressed_bytes=len(missing_body),
            max_decompressed_bytes=len(payload),
        )

    filename_header = bytearray(gzip_member(payload)[:10])
    filename_header[3] = 0x08
    unterminated_filename = bytes(filename_header) + b"unterminated" + compressed[-8:]
    with pytest.raises(FashionMNISTGzipError, match="filename field"):
        decompress_gzip(
            unterminated_filename,
            max_compressed_bytes=len(unterminated_filename),
            max_decompressed_bytes=len(payload),
        )

    crc_header = bytearray(gzip_member(payload)[:10])
    crc_header[3] = 0x02
    truncated_header_crc = bytes(crc_header) + compressed[-8:]
    with pytest.raises(FashionMNISTGzipError, match="header CRC"):
        decompress_gzip(
            truncated_header_crc,
            max_compressed_bytes=len(truncated_header_crc),
            max_decompressed_bytes=len(payload),
        )


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (lambda data: b"\x00" + data[1:], "magic"),
        (lambda data: data[:2] + b"\x00" + data[3:], "DEFLATE"),
        (lambda data: data[:3] + bytes((data[3] | 0x20,)) + data[4:], "reserved"),
        (lambda data: data[:9], "truncated"),
        (lambda data: data[:-1], "truncated|invalid"),
        (lambda data: data[:-8] + bytes((data[-8] ^ 1,)) + data[-7:], "invalid"),
        (lambda data: data + b"trailing", "trailing"),
        (lambda data: data + data, "multiple members"),
    ],
)
def test_gzip_rejects_header_body_trailer_and_trailing_data(
    mutator: Callable[[bytes], bytes],
    message: str,
) -> None:
    compressed = gzip_member(image_idx())
    corrupted = mutator(compressed)

    with pytest.raises(FashionMNISTGzipError, match=message):
        decompress_gzip(
            corrupted,
            max_compressed_bytes=max(len(corrupted), 1),
            max_decompressed_bytes=1_024,
        )


def test_parsers_require_bytes_and_complete_headers() -> None:
    with pytest.raises(TypeError, match="gzip input"):
        decompress_gzip(
            cast(bytes, bytearray(gzip_member(b"x"))),
            max_compressed_bytes=128,
            max_decompressed_bytes=1,
        )
    with pytest.raises(TypeError, match="image input"):
        parse_idx_images(
            cast(bytes, bytearray(image_idx())),
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=TINY_LIMITS,
        )
    with pytest.raises(FashionMNISTIDXError, match="header is truncated"):
        parse_idx_images(
            b"\x00" * 15,
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=TINY_LIMITS,
        )
    with pytest.raises(TypeError, match="label input"):
        parse_idx_labels(
            cast(bytes, bytearray(label_idx())),
            expected_count=TINY_COUNT,
            limits=TINY_LIMITS,
        )
    with pytest.raises(FashionMNISTIDXError, match="header is truncated"):
        parse_idx_labels(b"\x00" * 7, expected_count=TINY_COUNT, limits=TINY_LIMITS)


def test_idx_declared_payload_must_fit_limit_even_when_input_is_only_a_header() -> None:
    image_limit = IDXLimits(
        max_samples=TINY_COUNT,
        max_rows=TINY_ROWS,
        max_columns=TINY_COLUMNS,
        max_image_idx_bytes=16 + len(TINY_PIXELS) - 1,
        max_label_idx_bytes=8 + len(TINY_LABELS) - 1,
    )
    with pytest.raises(FashionMNISTIDXError, match="payload exceeds"):
        parse_idx_images(
            image_idx(pixels=b""),
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=image_limit,
        )
    with pytest.raises(FashionMNISTIDXError, match="payload exceeds"):
        parse_idx_labels(
            label_idx(labels=b""),
            expected_count=TINY_COUNT,
            limits=image_limit,
        )


def test_split_join_defensively_rechecks_image_label_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        fashion_mnist_module,
        "parse_idx_labels",
        lambda *_args, **_kwargs: FashionMNISTLabels(count=2, values=b"\x00\x01"),
    )

    with pytest.raises(FashionMNISTIDXError, match="counts differ"):
        parse_fashion_mnist_split(
            "train",
            image_idx(),
            label_idx(),
            expected_count=TINY_COUNT,
            expected_rows=TINY_ROWS,
            expected_columns=TINY_COLUMNS,
            limits=TINY_LIMITS,
        )


def test_acquisition_publishes_once_and_reuses_verified_cache(tmp_path: Path) -> None:
    data = gzip_member(image_idx())
    resource = tiny_resource(data)
    downloader = FakeDownloader({resource.url: data})

    assert acquire_resource(resource, tmp_path, downloader=downloader) == data
    assert (tmp_path / resource.filename).read_bytes() == data
    assert acquire_resource(resource, tmp_path, downloader=FakeDownloader({})) == data
    assert downloader.calls == [(resource.url, resource.max_compressed_bytes)]
    assert not list(tmp_path.glob(".*.tmp"))


def test_download_hash_mismatch_and_oversize_never_publish(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected, compressed_limit=len(expected))
    wrong_hash = bytes((expected[0] ^ 1,)) + expected[1:]

    with pytest.raises(FashionMNISTIntegrityError, match="SHA-256"):
        acquire_resource(
            resource,
            tmp_path,
            downloader=FakeDownloader({resource.url: wrong_hash}),
        )
    assert not (tmp_path / resource.filename).exists()

    with pytest.raises(FashionMNISTDownloadError, match="byte budget"):
        acquire_resource(
            resource,
            tmp_path,
            downloader=FakeDownloader({resource.url: b"x" * (len(expected) + 1)}),
        )
    assert not (tmp_path / resource.filename).exists()


def test_existing_mismatch_is_never_overwritten_or_downloaded(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    cached_path = tmp_path / resource.filename
    cached_path.write_bytes(b"mismatch")
    downloader = FakeDownloader({resource.url: expected})

    with pytest.raises(FashionMNISTIntegrityError, match="cached"):
        acquire_resource(resource, tmp_path, downloader=downloader)

    assert cached_path.read_bytes() == b"mismatch"
    assert downloader.calls == []


def test_cache_root_and_resource_symlinks_are_rejected(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    real_cache = tmp_path / "real"
    real_cache.mkdir()
    symlink_cache = tmp_path / "cache-link"
    symlink_cache.symlink_to(real_cache, target_is_directory=True)

    with pytest.raises(FashionMNISTCacheError, match="real accessible directory"):
        acquire_resource(
            resource, symlink_cache, downloader=FakeDownloader({resource.url: expected})
        )

    target = tmp_path / "target"
    target.write_bytes(expected)
    (real_cache / resource.filename).symlink_to(target)
    with pytest.raises(FashionMNISTCacheError, match="regular file"):
        acquire_resource(resource, real_cache, downloader=FakeDownloader({resource.url: expected}))


def test_concurrent_cache_publishers_converge_without_overwrite(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)

    def acquire() -> bytes:
        return acquire_resource(
            resource,
            tmp_path,
            downloader=FakeDownloader({resource.url: expected}),
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(executor.map(lambda _: acquire(), range(2)))

    assert results == (expected, expected)
    assert (tmp_path / resource.filename).read_bytes() == expected
    assert not list(tmp_path.glob(".*.tmp"))


def test_racing_mismatched_file_is_not_replaced(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    racing_bytes = b"racing-mismatch"

    def race_downloader(url: str, *, max_bytes: int) -> bytes:
        assert url == resource.url
        assert max_bytes == resource.max_compressed_bytes
        (tmp_path / resource.filename).write_bytes(racing_bytes)
        return expected

    with pytest.raises(FashionMNISTIntegrityError, match="cached"):
        acquire_resource(resource, tmp_path, downloader=race_downloader)

    assert (tmp_path / resource.filename).read_bytes() == racing_bytes


def test_racing_valid_file_is_reused_before_publication(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)

    def race_downloader(url: str, *, max_bytes: int) -> bytes:
        assert url == resource.url
        assert max_bytes == resource.max_compressed_bytes
        (tmp_path / resource.filename).write_bytes(expected)
        return expected

    assert acquire_resource(resource, tmp_path, downloader=race_downloader) == expected
    assert (tmp_path / resource.filename).read_bytes() == expected


def test_downloader_must_return_immutable_bytes(tmp_path: Path) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)

    def mutable_downloader(url: str, *, max_bytes: int) -> bytes:
        assert url == resource.url
        assert max_bytes == resource.max_compressed_bytes
        return cast(bytes, bytearray(expected))

    with pytest.raises(FashionMNISTDownloadError, match="immutable bytes"):
        acquire_resource(resource, tmp_path, downloader=mutable_downloader)


def test_cache_metadata_and_read_limits_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_fstat = os.fstat
    monkeypatch.setattr(
        os,
        "fstat",
        lambda _fd: SimpleNamespace(st_mode=stat.S_IFREG, st_uid=os.geteuid()),
    )
    with pytest.raises(FashionMNISTCacheError, match="not a directory"):
        fashion_mnist_module._open_owned_cache_directory(tmp_path / "not-directory")

    monkeypatch.setattr(
        os,
        "fstat",
        lambda _fd: SimpleNamespace(st_mode=stat.S_IFDIR, st_uid=os.geteuid() + 1),
    )
    with pytest.raises(FashionMNISTCacheError, match="owned"):
        fashion_mnist_module._open_owned_cache_directory(tmp_path / "wrong-owner")
    monkeypatch.setattr(os, "fstat", original_fstat)

    read_fd, write_fd = os.pipe()
    try:
        os.write(write_fd, b"abcd")
        os.close(write_fd)
        write_fd = -1
        with pytest.raises(FashionMNISTCacheError, match="byte budget"):
            fashion_mnist_module._read_fd_bounded(read_fd, max_bytes=3)
    finally:
        os.close(read_fd)
        if write_fd >= 0:
            os.close(write_fd)


def test_cached_resource_rejects_size_inspection_open_and_type_faults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        (tmp_path / resource.filename).write_bytes(b"")
        with pytest.raises(FashionMNISTCacheError, match="size"):
            fashion_mnist_module._read_cached_resource(directory_fd, resource)

        (tmp_path / resource.filename).write_bytes(expected)
        original_stat = os.stat

        def deny_stat(*args: object, **kwargs: object) -> os.stat_result:
            del args, kwargs
            raise PermissionError("denied")

        monkeypatch.setattr(os, "stat", deny_stat)
        with pytest.raises(FashionMNISTCacheError, match="inspect"):
            fashion_mnist_module._read_cached_resource(directory_fd, resource)
        monkeypatch.setattr(os, "stat", original_stat)

        original_open = os.open

        def deny_open(*args: object, **kwargs: object) -> int:
            del args, kwargs
            raise PermissionError("denied")

        monkeypatch.setattr(os, "open", deny_open)
        with pytest.raises(FashionMNISTCacheError, match="safely open"):
            fashion_mnist_module._read_cached_resource(directory_fd, resource)
        monkeypatch.setattr(os, "open", original_open)

        original_fstat = os.fstat
        monkeypatch.setattr(
            os,
            "fstat",
            lambda _fd: SimpleNamespace(st_mode=stat.S_IFDIR),
        )
        with pytest.raises(FashionMNISTCacheError, match="not a regular file"):
            fashion_mnist_module._read_cached_resource(directory_fd, resource)
        monkeypatch.setattr(os, "fstat", original_fstat)
    finally:
        os.close(directory_fd)


def test_write_and_temporary_cleanup_faults_are_explicit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_fd = os.open(tmp_path / "write-target", os.O_WRONLY | os.O_CREAT, 0o600)
    original_write = os.write
    calls = iter((InterruptedError(), 0))

    def interrupted_then_stalled(file_fd: int, data: object) -> int:
        del file_fd, data
        result = next(calls)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(os, "write", interrupted_then_stalled)
    try:
        with pytest.raises(FashionMNISTCacheError, match="no write progress"):
            fashion_mnist_module._write_all(target_fd, b"x")
    finally:
        os.close(target_fd)
        monkeypatch.setattr(os, "write", original_write)

    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fashion_mnist_module._remove_temporary(directory_fd, "absent.tmp", strict=True)
        original_unlink = os.unlink

        def deny_unlink(*args: object, **kwargs: object) -> None:
            del args, kwargs
            raise PermissionError("denied")

        monkeypatch.setattr(os, "unlink", deny_unlink)
        fashion_mnist_module._remove_temporary(directory_fd, "ignored.tmp", strict=False)
        with pytest.raises(FashionMNISTCacheError, match="durably remove"):
            fashion_mnist_module._remove_temporary(directory_fd, "strict.tmp", strict=True)
        monkeypatch.setattr(os, "unlink", original_unlink)
    finally:
        os.close(directory_fd)


@pytest.mark.parametrize(
    ("error_number", "message"),
    [(errno.EXDEV, "does not support"), (errno.EIO, "atomically publish")],
)
def test_publication_rejects_link_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_number: int,
    message: str,
) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)

    def fail_link(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError(error_number, "link failure")

    monkeypatch.setattr(os, "link", fail_link)
    try:
        with pytest.raises(FashionMNISTCacheError, match=message):
            fashion_mnist_module._publish_cached_resource(directory_fd, resource, expected)
    finally:
        os.close(directory_fd)


def test_publication_handles_create_write_race_and_cleanup_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    original_open = os.open
    try:
        monkeypatch.setattr(
            os, "open", lambda *_args, **_kwargs: (_ for _ in ()).throw(PermissionError())
        )
        with pytest.raises(FashionMNISTCacheError, match="temporary file"):
            fashion_mnist_module._publish_cached_resource(directory_fd, resource, expected)
        monkeypatch.setattr(os, "open", original_open)

        monkeypatch.setattr(
            fashion_mnist_module,
            "_write_all",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                FashionMNISTCacheError("injected write failure")
            ),
        )
        with pytest.raises(FashionMNISTCacheError, match="injected write"):
            fashion_mnist_module._publish_cached_resource(directory_fd, resource, expected)
        monkeypatch.undo()

        original_link = os.link

        def racing_link(*args: object, **kwargs: object) -> None:
            del args, kwargs
            raise FileExistsError("raced")

        monkeypatch.setattr(os, "link", racing_link)
        monkeypatch.setattr(fashion_mnist_module, "_read_cached_resource", lambda *_args: None)
        with pytest.raises(FashionMNISTCacheError, match="disappeared"):
            fashion_mnist_module._publish_cached_resource(directory_fd, resource, expected)
        monkeypatch.setattr(os, "link", original_link)
    finally:
        os.close(directory_fd)


def test_publication_reuses_race_winner_and_surfaces_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = gzip_member(image_idx())
    resource = tiny_resource(expected)
    directory_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        (tmp_path / resource.filename).write_bytes(expected)
        assert (
            fashion_mnist_module._publish_cached_resource(directory_fd, resource, expected)
            == expected
        )

        (tmp_path / resource.filename).unlink()
        cleanup_calls: list[bool] = []

        def fail_strict_cleanup(_directory_fd: int, _name: str, *, strict: bool) -> None:
            cleanup_calls.append(strict)
            if strict:
                raise FashionMNISTCacheError("injected cleanup failure")

        monkeypatch.setattr(
            fashion_mnist_module,
            "_remove_temporary",
            fail_strict_cleanup,
        )
        with pytest.raises(FashionMNISTCacheError, match="injected cleanup"):
            fashion_mnist_module._publish_cached_resource(directory_fd, resource, expected)
        assert cleanup_calls == [True, False]
    finally:
        os.close(directory_fd)


def test_default_downloader_rejects_undeclared_resource_without_network(tmp_path: Path) -> None:
    data = gzip_member(image_idx())
    resource = tiny_resource(data)

    with pytest.raises(FashionMNISTDownloadError, match="four declared"):
        acquire_resource(resource, tmp_path)


def test_default_http_reader_is_bounded_and_disables_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resource = TRAIN_LABELS_RESOURCE
    response = FakeHTTPResponse(
        resource.url,
        [b"abc", b"def"],
        headers={"Content-Length": "6", "Content-Encoding": "identity"},
    )
    opener = install_fake_opener(monkeypatch, response)

    assert (
        fashion_mnist_module._download_declared_resource(
            resource,
            max_bytes=resource.max_compressed_bytes,
        )
        == b"abcdef"
    )
    assert opener.request is not None
    assert opener.request.get_header("Accept-encoding") == "identity"
    fashion_mnist_module._RejectRedirects().redirect_request(
        opener.request,
        cast(IO[bytes], object()),
        302,
        "redirect",
        Message(),
        "https://undeclared.invalid/file",
    )


@pytest.mark.parametrize(
    ("response_url", "headers", "chunks", "message"),
    [
        ("https://other.invalid/file", {}, [b"x"], "URL changed"),
        (TRAIN_LABELS_RESOURCE.url, {"Content-Encoding": "gzip"}, [b"x"], "encoding"),
        (TRAIN_LABELS_RESOURCE.url, {"Content-Length": "invalid"}, [b"x"], "Content-Length"),
        (TRAIN_LABELS_RESOURCE.url, {"Content-Length": "-1"}, [b"x"], "byte budget"),
        (
            TRAIN_LABELS_RESOURCE.url,
            {"Content-Length": str(TRAIN_LABELS_RESOURCE.max_compressed_bytes + 1)},
            [b"x"],
            "byte budget",
        ),
        (TRAIN_LABELS_RESOURCE.url, {}, ["not-bytes"], "non-byte"),
        (TRAIN_LABELS_RESOURCE.url, {}, [OSError("read failed")], "download failed"),
    ],
)
def test_default_http_reader_rejects_response_ambiguity(
    monkeypatch: pytest.MonkeyPatch,
    response_url: str,
    headers: dict[str, str],
    chunks: list[object],
    message: str,
) -> None:
    install_fake_opener(
        monkeypatch,
        FakeHTTPResponse(response_url, chunks, headers=headers),
    )

    with pytest.raises(FashionMNISTDownloadError, match=message):
        fashion_mnist_module._download_declared_resource(
            TRAIN_LABELS_RESOURCE,
            max_bytes=TRAIN_LABELS_RESOURCE.max_compressed_bytes,
        )


def test_default_http_reader_rejects_wrong_budget_and_stream_overflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"abc"
    resource = tiny_resource(data, compressed_limit=len(data))
    monkeypatch.setattr(fashion_mnist_module, "FASHION_MNIST_RESOURCES", (resource,))

    with pytest.raises(FashionMNISTDownloadError, match="budget differs"):
        fashion_mnist_module._download_declared_resource(resource, max_bytes=2)

    install_fake_opener(monkeypatch, FakeHTTPResponse(resource.url, [b"abcd"]))
    with pytest.raises(FashionMNISTDownloadError, match="download exceeds"):
        fashion_mnist_module._download_declared_resource(resource, max_bytes=3)


def test_full_loader_assembles_four_tiny_pinned_resources_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = TINY_COUNT
    pixels = bytes(index % 256 for index in range(count * 28 * 28))
    images = gzip_member(image_idx(count=count, rows=28, columns=28, pixels=pixels))
    labels = gzip_member(label_idx(count=count, labels=TINY_LABELS))

    resources = (
        tiny_resource(
            images,
            filename="train-images.gz",
            kind="images",
            decompressed_limit=16 + len(pixels),
        ),
        tiny_resource(
            labels,
            filename="train-labels.gz",
            kind="labels",
            decompressed_limit=8 + len(TINY_LABELS),
        ),
        FashionMNISTResource(
            split="test",
            kind="images",
            filename="test-images.gz",
            url="https://example.invalid/test-images.gz",
            sha256=hashlib.sha256(images).hexdigest(),
            expected_count=count,
            max_compressed_bytes=len(images),
            max_decompressed_bytes=16 + len(pixels),
        ),
        FashionMNISTResource(
            split="test",
            kind="labels",
            filename="test-labels.gz",
            url="https://example.invalid/test-labels.gz",
            sha256=hashlib.sha256(labels).hexdigest(),
            expected_count=count,
            max_compressed_bytes=len(labels),
            max_decompressed_bytes=8 + len(TINY_LABELS),
        ),
    )
    monkeypatch.setattr(fashion_mnist_module, "FASHION_MNIST_RESOURCES", resources)
    downloader = FakeDownloader(
        {
            resources[0].url: images,
            resources[1].url: labels,
            resources[2].url: images,
            resources[3].url: labels,
        }
    )

    dataset = load_fashion_mnist(tmp_path, downloader=downloader)

    assert dataset.source_commit == FASHION_MNIST_COMMIT
    assert dataset.train.pixels == dataset.test.pixels == pixels
    assert dataset.train.labels == dataset.test.labels == TINY_LABELS
    assert len(downloader.calls) == 4


def test_resource_selector_rejects_missing_or_duplicate_kind() -> None:
    with pytest.raises(FashionMNISTIntegrityError, match="exactly one"):
        fashion_mnist_module._resource((), "train", "images")
    with pytest.raises(FashionMNISTIntegrityError, match="exactly one"):
        fashion_mnist_module._resource(
            (TRAIN_IMAGES_RESOURCE, TRAIN_IMAGES_RESOURCE),
            "train",
            "images",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"split": "validation"},
        {"kind": "masks"},
        {"filename": "../escape.gz"},
        {"filename": "nested/file.gz"},
        {"url": "http://example.invalid/file.gz"},
        {"sha256": "A" * 64},
        {"sha256": 1},
        {"expected_count": 0},
        {"max_compressed_bytes": 0},
    ],
)
def test_resource_contract_rejects_bad_inputs(kwargs: dict[str, object]) -> None:
    values: dict[str, object] = {
        "split": "train",
        "kind": "images",
        "filename": "valid.gz",
        "url": "https://example.invalid/valid.gz",
        "sha256": "a" * 64,
        "expected_count": 1,
        "max_compressed_bytes": 1,
        "max_decompressed_bytes": 1,
    }
    values.update(kwargs)

    with pytest.raises(ValueError):
        FashionMNISTResource(**values)  # type: ignore[arg-type]
