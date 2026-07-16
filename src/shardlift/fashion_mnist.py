"""Bounded, fail-closed Fashion-MNIST acquisition and IDX parsing.

The package core stays independent of NumPy, Torch, and torchvision.  Cached
resources are immutable compressed blobs.  Publication uses a same-directory,
fsynced temporary file followed by an atomic no-replace hard link; this is the
Linux/local-filesystem equivalent of a no-clobber rename and deliberately fails
if hard-link publication is unsupported.
"""

from __future__ import annotations

import errno
import hashlib
import os
import secrets
import stat
import struct
import urllib.error
import urllib.request
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import IO, Final, Literal, Protocol
from urllib.parse import urlsplit

FASHION_MNIST_COMMIT: Final = "b2617bb6d3ffa2e429640350f613e3291e10b141"
FASHION_MNIST_RAW_ROOT: Final = (
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/"
    f"{FASHION_MNIST_COMMIT}/data/fashion"
)

IMAGE_MAGIC: Final = 2_051
LABEL_MAGIC: Final = 2_049
IMAGE_ROWS: Final = 28
IMAGE_COLUMNS: Final = 28
LABEL_CLASSES: Final = 10

_IMAGE_HEADER_BYTES: Final = 16
_LABEL_HEADER_BYTES: Final = 8
_GZIP_MINIMUM_BYTES: Final = 18
_READ_CHUNK_BYTES: Final = 64 * 1_024
_DOWNLOAD_TIMEOUT_SECONDS: Final = 30.0
_LOWER_HEX: Final = frozenset("0123456789abcdef")

SplitName = Literal["train", "test"]
ResourceKind = Literal["images", "labels"]


class FashionMNISTError(ValueError):
    """Base class for dataset acquisition and validation failures."""


class FashionMNISTDownloadError(FashionMNISTError):
    """Raised when an exact pinned resource cannot be downloaded safely."""


class FashionMNISTCacheError(FashionMNISTError):
    """Raised when the immutable local cache violates its contract."""


class FashionMNISTIntegrityError(FashionMNISTError):
    """Raised when resource bytes do not match their declared identity."""


class FashionMNISTGzipError(FashionMNISTError):
    """Raised when a gzip member is invalid, trailing, or over budget."""


class FashionMNISTIDXError(FashionMNISTError):
    """Raised when decompressed IDX bytes violate the dataset schema."""


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _sha256_digest(value: object, *, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    if len(value) != 64 or any(character not in _LOWER_HEX for character in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


@dataclass(frozen=True, slots=True)
class FashionMNISTResource:
    """One immutable compressed IDX resource and all of its byte budgets."""

    split: SplitName
    kind: ResourceKind
    filename: str
    url: str
    sha256: str
    expected_count: int
    max_compressed_bytes: int
    max_decompressed_bytes: int

    def __post_init__(self) -> None:
        if self.split not in ("train", "test"):
            raise ValueError("resource split must be train or test")
        if self.kind not in ("images", "labels"):
            raise ValueError("resource kind must be images or labels")
        if (
            not self.filename
            or self.filename in (".", "..")
            or Path(self.filename).name != self.filename
            or "\x00" in self.filename
        ):
            raise ValueError("resource filename must be one safe path component")

        parsed = urlsplit(self.url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("resource URL must be an absolute credential-free HTTPS URL")
        _sha256_digest(self.sha256, name="resource sha256")
        _positive_int(self.expected_count, name="expected_count")
        _positive_int(self.max_compressed_bytes, name="max_compressed_bytes")
        _positive_int(self.max_decompressed_bytes, name="max_decompressed_bytes")


TRAIN_IMAGES_RESOURCE: Final = FashionMNISTResource(
    split="train",
    kind="images",
    filename="train-images-idx3-ubyte.gz",
    url=f"{FASHION_MNIST_RAW_ROOT}/train-images-idx3-ubyte.gz",
    sha256="3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    expected_count=60_000,
    max_compressed_bytes=32 * 1_024 * 1_024,
    max_decompressed_bytes=_IMAGE_HEADER_BYTES + 60_000 * IMAGE_ROWS * IMAGE_COLUMNS,
)
TRAIN_LABELS_RESOURCE: Final = FashionMNISTResource(
    split="train",
    kind="labels",
    filename="train-labels-idx1-ubyte.gz",
    url=f"{FASHION_MNIST_RAW_ROOT}/train-labels-idx1-ubyte.gz",
    sha256="a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
    expected_count=60_000,
    max_compressed_bytes=1 * 1_024 * 1_024,
    max_decompressed_bytes=_LABEL_HEADER_BYTES + 60_000,
)
TEST_IMAGES_RESOURCE: Final = FashionMNISTResource(
    split="test",
    kind="images",
    filename="t10k-images-idx3-ubyte.gz",
    url=f"{FASHION_MNIST_RAW_ROOT}/t10k-images-idx3-ubyte.gz",
    sha256="346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    expected_count=10_000,
    max_compressed_bytes=8 * 1_024 * 1_024,
    max_decompressed_bytes=_IMAGE_HEADER_BYTES + 10_000 * IMAGE_ROWS * IMAGE_COLUMNS,
)
TEST_LABELS_RESOURCE: Final = FashionMNISTResource(
    split="test",
    kind="labels",
    filename="t10k-labels-idx1-ubyte.gz",
    url=f"{FASHION_MNIST_RAW_ROOT}/t10k-labels-idx1-ubyte.gz",
    sha256="67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    expected_count=10_000,
    max_compressed_bytes=1 * 1_024 * 1_024,
    max_decompressed_bytes=_LABEL_HEADER_BYTES + 10_000,
)

FASHION_MNIST_RESOURCES: Final = (
    TRAIN_IMAGES_RESOURCE,
    TRAIN_LABELS_RESOURCE,
    TEST_IMAGES_RESOURCE,
    TEST_LABELS_RESOURCE,
)


@dataclass(frozen=True, slots=True)
class IDXLimits:
    """Allocation and structural bounds applied before IDX payload slicing."""

    max_samples: int = 60_000
    max_rows: int = IMAGE_ROWS
    max_columns: int = IMAGE_COLUMNS
    max_image_idx_bytes: int = _IMAGE_HEADER_BYTES + 60_000 * IMAGE_ROWS * IMAGE_COLUMNS
    max_label_idx_bytes: int = _LABEL_HEADER_BYTES + 60_000

    def __post_init__(self) -> None:
        _positive_int(self.max_samples, name="max_samples")
        _positive_int(self.max_rows, name="max_rows")
        _positive_int(self.max_columns, name="max_columns")
        _positive_int(self.max_image_idx_bytes, name="max_image_idx_bytes")
        _positive_int(self.max_label_idx_bytes, name="max_label_idx_bytes")


DEFAULT_IDX_LIMITS: Final = IDXLimits()


@dataclass(frozen=True, slots=True)
class FashionMNISTImages:
    """Validated immutable row-major uint8 image payload."""

    count: int
    rows: int
    columns: int
    pixels: bytes


@dataclass(frozen=True, slots=True)
class FashionMNISTLabels:
    """Validated immutable uint8 class-label payload."""

    count: int
    values: bytes


@dataclass(frozen=True, slots=True)
class FashionMNISTSplit:
    """A complete immutable image/label split with no tensor conversion."""

    name: SplitName
    count: int
    rows: int
    columns: int
    pixels: bytes
    labels: bytes

    def __post_init__(self) -> None:
        if self.name not in ("train", "test"):
            raise ValueError("split name must be train or test")
        _positive_int(self.count, name="count")
        _positive_int(self.rows, name="rows")
        _positive_int(self.columns, name="columns")
        if not isinstance(self.pixels, bytes) or not isinstance(self.labels, bytes):
            raise TypeError("split pixels and labels must be immutable bytes")
        if len(self.pixels) != self.count * self.rows * self.columns:
            raise ValueError("split pixel payload length does not match its dimensions")
        if len(self.labels) != self.count:
            raise ValueError("split label payload length does not match its count")


@dataclass(frozen=True, slots=True)
class FashionMNISTDataset:
    """The fully validated train and test splits from the pinned source."""

    source_commit: str
    train: FashionMNISTSplit
    test: FashionMNISTSplit


class Downloader(Protocol):
    """Injectable bounded byte downloader used by acquisition tests and clients."""

    def __call__(self, url: str, *, max_bytes: int) -> bytes: ...


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        del req, fp, code, msg, headers, newurl
        return None


def _download_declared_resource(resource: FashionMNISTResource, *, max_bytes: int) -> bytes:
    if resource not in FASHION_MNIST_RESOURCES:
        raise FashionMNISTDownloadError("default downloader accepts only four declared resources")
    if max_bytes != resource.max_compressed_bytes:
        raise FashionMNISTDownloadError("download byte budget differs from the resource contract")

    request = urllib.request.Request(
        resource.url,
        headers={"Accept-Encoding": "identity", "User-Agent": "shardlift/0.1"},
        method="GET",
    )
    opener = urllib.request.build_opener(_RejectRedirects())
    try:
        with opener.open(request, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
            if response.geturl() != resource.url:
                raise FashionMNISTDownloadError("resource response URL changed unexpectedly")
            content_encoding = response.headers.get("Content-Encoding")
            if content_encoding not in (None, "", "identity"):
                raise FashionMNISTDownloadError("HTTP content encoding must be identity")
            declared_length = response.headers.get("Content-Length")
            if declared_length is not None:
                try:
                    parsed_length = int(declared_length, 10)
                except ValueError as error:
                    raise FashionMNISTDownloadError("invalid HTTP Content-Length") from error
                if parsed_length < 0 or parsed_length > max_bytes:
                    raise FashionMNISTDownloadError("HTTP Content-Length exceeds the byte budget")

            parts: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(min(_READ_CHUNK_BYTES, max_bytes + 1 - total))
                if not chunk:
                    break
                if not isinstance(chunk, bytes):
                    raise FashionMNISTDownloadError("HTTP response returned non-byte content")
                parts.append(chunk)
                total += len(chunk)
                if total > max_bytes:
                    raise FashionMNISTDownloadError("download exceeds the compressed byte budget")
            return b"".join(parts)
    except FashionMNISTDownloadError:
        raise
    except (OSError, urllib.error.URLError) as error:
        raise FashionMNISTDownloadError("pinned resource download failed") from error


def _open_owned_cache_directory(cache_directory: Path) -> int:
    try:
        cache_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
        directory_fd = os.open(cache_directory, flags)
    except OSError as error:
        raise FashionMNISTCacheError("cache root must be a real accessible directory") from error

    try:
        metadata = os.fstat(directory_fd)
        if not stat.S_ISDIR(metadata.st_mode):
            raise FashionMNISTCacheError("cache root is not a directory")
        if metadata.st_uid != os.geteuid():
            raise FashionMNISTCacheError("cache root must be owned by the current user")
    except BaseException:
        os.close(directory_fd)
        raise
    return directory_fd


def _read_fd_bounded(file_fd: int, *, max_bytes: int) -> bytes:
    parts: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(file_fd, min(_READ_CHUNK_BYTES, max_bytes + 1 - total))
        if not chunk:
            break
        parts.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise FashionMNISTCacheError("cached resource exceeds its compressed byte budget")
    return b"".join(parts)


def _read_cached_resource(
    directory_fd: int,
    resource: FashionMNISTResource,
) -> bytes | None:
    try:
        metadata = os.stat(resource.filename, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise FashionMNISTCacheError("cannot inspect cached resource") from error

    if not stat.S_ISREG(metadata.st_mode):
        raise FashionMNISTCacheError("cached resource must be a regular file, never a symlink")
    if metadata.st_size < 1 or metadata.st_size > resource.max_compressed_bytes:
        raise FashionMNISTCacheError("cached resource size violates its compressed byte budget")

    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        file_fd = os.open(resource.filename, flags, dir_fd=directory_fd)
    except OSError as error:
        raise FashionMNISTCacheError("cannot safely open cached resource") from error
    try:
        opened_metadata = os.fstat(file_fd)
        if not stat.S_ISREG(opened_metadata.st_mode):
            raise FashionMNISTCacheError("opened cache resource is not a regular file")
        data = _read_fd_bounded(file_fd, max_bytes=resource.max_compressed_bytes)
    finally:
        os.close(file_fd)

    actual_sha256 = hashlib.sha256(data).hexdigest()
    if actual_sha256 != resource.sha256:
        raise FashionMNISTIntegrityError(
            f"cached {resource.filename} SHA-256 does not match the pinned identity"
        )
    return data


def _write_all(file_fd: int, data: bytes) -> None:
    written = 0
    view = memoryview(data)
    while written < len(view):
        try:
            count = os.write(file_fd, view[written:])
        except InterruptedError:
            continue
        if count <= 0:
            raise FashionMNISTCacheError("cache temporary file made no write progress")
        written += count


def _remove_temporary(directory_fd: int, name: str, *, strict: bool) -> None:
    try:
        os.unlink(name, dir_fd=directory_fd)
        os.fsync(directory_fd)
    except FileNotFoundError:
        return
    except OSError as error:
        if strict:
            raise FashionMNISTCacheError("cannot durably remove cache temporary file") from error


def _publish_cached_resource(
    directory_fd: int,
    resource: FashionMNISTResource,
    data: bytes,
) -> bytes:
    temporary_name = f".{resource.filename}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        temporary_fd = os.open(temporary_name, flags, 0o600, dir_fd=directory_fd)
    except OSError as error:
        raise FashionMNISTCacheError("cannot create private cache temporary file") from error

    try:
        _write_all(temporary_fd, data)
        os.fsync(temporary_fd)
    except BaseException:
        os.close(temporary_fd)
        _remove_temporary(directory_fd, temporary_name, strict=False)
        raise
    os.close(temporary_fd)

    try:
        os.link(
            temporary_name,
            resource.filename,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except FileExistsError:
        _remove_temporary(directory_fd, temporary_name, strict=True)
        raced = _read_cached_resource(directory_fd, resource)
        if raced is None:  # defensive: the racing name disappeared
            raise FashionMNISTCacheError("racing cache publication disappeared") from None
        return raced
    except OSError as error:
        _remove_temporary(directory_fd, temporary_name, strict=False)
        if error.errno in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS):
            raise FashionMNISTCacheError(
                "cache filesystem does not support atomic no-replace hard-link publication"
            ) from error
        raise FashionMNISTCacheError("cannot atomically publish cached resource") from error

    try:
        os.fsync(directory_fd)
        _remove_temporary(directory_fd, temporary_name, strict=True)
    except BaseException:
        _remove_temporary(directory_fd, temporary_name, strict=False)
        raise
    return data


def acquire_resource(
    resource: FashionMNISTResource,
    cache_directory: str | os.PathLike[str],
    *,
    downloader: Downloader | None = None,
) -> bytes:
    """Return exact compressed bytes from an immutable, owned local cache."""

    directory_fd = _open_owned_cache_directory(Path(cache_directory))
    try:
        cached = _read_cached_resource(directory_fd, resource)
        if cached is not None:
            return cached

        if downloader is None:
            data = _download_declared_resource(
                resource,
                max_bytes=resource.max_compressed_bytes,
            )
        else:
            data = downloader(resource.url, max_bytes=resource.max_compressed_bytes)
        if not isinstance(data, bytes):
            raise FashionMNISTDownloadError("downloader must return immutable bytes")
        if not data or len(data) > resource.max_compressed_bytes:
            raise FashionMNISTDownloadError("download violates the compressed byte budget")
        actual_sha256 = hashlib.sha256(data).hexdigest()
        if actual_sha256 != resource.sha256:
            raise FashionMNISTIntegrityError(
                f"downloaded {resource.filename} SHA-256 does not match the pinned identity"
            )

        raced = _read_cached_resource(directory_fd, resource)
        if raced is not None:
            return raced
        return _publish_cached_resource(directory_fd, resource, data)
    finally:
        os.close(directory_fd)


def _gzip_header_length(data: bytes) -> int:
    if len(data) < _GZIP_MINIMUM_BYTES:
        raise FashionMNISTGzipError("gzip resource is truncated before its header and trailer")
    if data[0:2] != b"\x1f\x8b":
        raise FashionMNISTGzipError("gzip magic is invalid")
    if data[2] != 8:
        raise FashionMNISTGzipError("gzip compression method is not DEFLATE")
    flags = data[3]
    if flags & 0xE0:
        raise FashionMNISTGzipError("gzip header has reserved flags")

    cursor = 10
    trailer_start = len(data) - 8
    if flags & 0x04:
        if cursor + 2 > trailer_start:
            raise FashionMNISTGzipError("gzip extra-field length is truncated")
        extra_length = int.from_bytes(data[cursor : cursor + 2], "little")
        cursor += 2
        if cursor + extra_length > trailer_start:
            raise FashionMNISTGzipError("gzip extra field is truncated")
        cursor += extra_length
    for mask, field_name in ((0x08, "filename"), (0x10, "comment")):
        if flags & mask:
            terminator = data.find(b"\x00", cursor, trailer_start)
            if terminator < 0:
                raise FashionMNISTGzipError(f"gzip {field_name} field is not terminated")
            cursor = terminator + 1
    if flags & 0x02:
        if cursor + 2 > trailer_start:
            raise FashionMNISTGzipError("gzip header CRC is truncated")
        cursor += 2
    if cursor >= trailer_start:
        raise FashionMNISTGzipError("gzip body is missing")
    return cursor


def decompress_gzip(
    data: bytes,
    *,
    max_compressed_bytes: int,
    max_decompressed_bytes: int,
) -> bytes:
    """Validate and decompress exactly one bounded gzip member."""

    if not isinstance(data, bytes):
        raise TypeError("gzip input must be bytes")
    compressed_limit = _positive_int(max_compressed_bytes, name="max_compressed_bytes")
    decompressed_limit = _positive_int(max_decompressed_bytes, name="max_decompressed_bytes")
    if not data or len(data) > compressed_limit:
        raise FashionMNISTGzipError("gzip resource exceeds its compressed byte budget")
    _gzip_header_length(data)

    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        output = decompressor.decompress(data, decompressed_limit + 1)
    except zlib.error as error:
        raise FashionMNISTGzipError("gzip header, body, CRC, or size trailer is invalid") from error
    if len(output) > decompressed_limit or decompressor.unconsumed_tail:
        raise FashionMNISTGzipError("gzip output exceeds its decompressed byte budget")
    if not decompressor.eof:
        raise FashionMNISTGzipError("gzip body or trailer is truncated")
    if decompressor.unused_data:
        raise FashionMNISTGzipError("gzip resource contains trailing bytes or multiple members")
    return output


def parse_idx_images(
    data: bytes,
    *,
    expected_count: int,
    expected_rows: int = IMAGE_ROWS,
    expected_columns: int = IMAGE_COLUMNS,
    limits: IDXLimits = DEFAULT_IDX_LIMITS,
) -> FashionMNISTImages:
    """Parse one exact unsigned-byte IDX image object without tensor conversion."""

    if not isinstance(data, bytes):
        raise TypeError("IDX image input must be bytes")
    count_contract = _positive_int(expected_count, name="expected_count")
    rows_contract = _positive_int(expected_rows, name="expected_rows")
    columns_contract = _positive_int(expected_columns, name="expected_columns")
    if len(data) > limits.max_image_idx_bytes:
        raise FashionMNISTIDXError("IDX image object exceeds its byte budget")
    if len(data) < _IMAGE_HEADER_BYTES:
        raise FashionMNISTIDXError("IDX image header is truncated")

    magic, count, rows, columns = struct.unpack(">IIII", data[:_IMAGE_HEADER_BYTES])
    if magic != IMAGE_MAGIC:
        raise FashionMNISTIDXError("IDX image magic is invalid")
    if count < 1 or count > limits.max_samples or count != count_contract:
        raise FashionMNISTIDXError("IDX image count violates the expected count or limit")
    if (
        rows < 1
        or columns < 1
        or rows > limits.max_rows
        or columns > limits.max_columns
        or rows != rows_contract
        or columns != columns_contract
    ):
        raise FashionMNISTIDXError("IDX image dimensions violate the expected shape or limits")

    expected_length = _IMAGE_HEADER_BYTES + count * rows * columns
    if expected_length > limits.max_image_idx_bytes:
        raise FashionMNISTIDXError("IDX image payload exceeds its byte budget")
    if len(data) < expected_length:
        raise FashionMNISTIDXError("IDX image payload is truncated")
    if len(data) > expected_length:
        raise FashionMNISTIDXError("IDX image object has trailing bytes")
    return FashionMNISTImages(count=count, rows=rows, columns=columns, pixels=data[16:])


def parse_idx_labels(
    data: bytes,
    *,
    expected_count: int,
    limits: IDXLimits = DEFAULT_IDX_LIMITS,
) -> FashionMNISTLabels:
    """Parse one exact unsigned-byte IDX label object and enforce classes 0..9."""

    if not isinstance(data, bytes):
        raise TypeError("IDX label input must be bytes")
    count_contract = _positive_int(expected_count, name="expected_count")
    if len(data) > limits.max_label_idx_bytes:
        raise FashionMNISTIDXError("IDX label object exceeds its byte budget")
    if len(data) < _LABEL_HEADER_BYTES:
        raise FashionMNISTIDXError("IDX label header is truncated")

    magic, count = struct.unpack(">II", data[:_LABEL_HEADER_BYTES])
    if magic != LABEL_MAGIC:
        raise FashionMNISTIDXError("IDX label magic is invalid")
    if count < 1 or count > limits.max_samples or count != count_contract:
        raise FashionMNISTIDXError("IDX label count violates the expected count or limit")

    expected_length = _LABEL_HEADER_BYTES + count
    if expected_length > limits.max_label_idx_bytes:
        raise FashionMNISTIDXError("IDX label payload exceeds its byte budget")
    if len(data) < expected_length:
        raise FashionMNISTIDXError("IDX label payload is truncated")
    if len(data) > expected_length:
        raise FashionMNISTIDXError("IDX label object has trailing bytes")
    values = data[_LABEL_HEADER_BYTES:]
    if any(label >= LABEL_CLASSES for label in values):
        raise FashionMNISTIDXError("IDX label is outside the Fashion-MNIST range 0..9")
    return FashionMNISTLabels(count=count, values=values)


def parse_fashion_mnist_split(
    name: SplitName,
    image_idx: bytes,
    label_idx: bytes,
    *,
    expected_count: int,
    expected_rows: int = IMAGE_ROWS,
    expected_columns: int = IMAGE_COLUMNS,
    limits: IDXLimits = DEFAULT_IDX_LIMITS,
) -> FashionMNISTSplit:
    """Join independently validated image and label IDX objects."""

    images = parse_idx_images(
        image_idx,
        expected_count=expected_count,
        expected_rows=expected_rows,
        expected_columns=expected_columns,
        limits=limits,
    )
    labels = parse_idx_labels(label_idx, expected_count=expected_count, limits=limits)
    if images.count != labels.count:  # defensive if parser contracts ever diverge
        raise FashionMNISTIDXError("image and label counts differ")
    return FashionMNISTSplit(
        name=name,
        count=images.count,
        rows=images.rows,
        columns=images.columns,
        pixels=images.pixels,
        labels=labels.values,
    )


def _resource(
    resources: Sequence[FashionMNISTResource],
    split: SplitName,
    kind: ResourceKind,
) -> FashionMNISTResource:
    matches = [
        resource for resource in resources if resource.split == split and resource.kind == kind
    ]
    if len(matches) != 1:
        raise FashionMNISTIntegrityError(f"resource set must contain exactly one {split} {kind}")
    return matches[0]


def load_fashion_mnist(
    cache_directory: str | os.PathLike[str],
    *,
    downloader: Downloader | None = None,
) -> FashionMNISTDataset:
    """Acquire, verify, decompress, and parse the four pinned resources."""

    blobs = {
        (resource.split, resource.kind): acquire_resource(
            resource,
            cache_directory,
            downloader=downloader,
        )
        for resource in FASHION_MNIST_RESOURCES
    }

    def decompressed(resource: FashionMNISTResource) -> bytes:
        return decompress_gzip(
            blobs[(resource.split, resource.kind)],
            max_compressed_bytes=resource.max_compressed_bytes,
            max_decompressed_bytes=resource.max_decompressed_bytes,
        )

    train_images = _resource(FASHION_MNIST_RESOURCES, "train", "images")
    train_labels = _resource(FASHION_MNIST_RESOURCES, "train", "labels")
    test_images = _resource(FASHION_MNIST_RESOURCES, "test", "images")
    test_labels = _resource(FASHION_MNIST_RESOURCES, "test", "labels")
    train = parse_fashion_mnist_split(
        "train",
        decompressed(train_images),
        decompressed(train_labels),
        expected_count=train_images.expected_count,
    )
    test = parse_fashion_mnist_split(
        "test",
        decompressed(test_images),
        decompressed(test_labels),
        expected_count=test_images.expected_count,
    )
    return FashionMNISTDataset(source_commit=FASHION_MNIST_COMMIT, train=train, test=test)


__all__ = [
    "DEFAULT_IDX_LIMITS",
    "FASHION_MNIST_COMMIT",
    "FASHION_MNIST_RAW_ROOT",
    "FASHION_MNIST_RESOURCES",
    "IMAGE_COLUMNS",
    "IMAGE_MAGIC",
    "IMAGE_ROWS",
    "LABEL_CLASSES",
    "LABEL_MAGIC",
    "TEST_IMAGES_RESOURCE",
    "TEST_LABELS_RESOURCE",
    "TRAIN_IMAGES_RESOURCE",
    "TRAIN_LABELS_RESOURCE",
    "Downloader",
    "FashionMNISTCacheError",
    "FashionMNISTDataset",
    "FashionMNISTDownloadError",
    "FashionMNISTError",
    "FashionMNISTGzipError",
    "FashionMNISTIDXError",
    "FashionMNISTImages",
    "FashionMNISTIntegrityError",
    "FashionMNISTLabels",
    "FashionMNISTResource",
    "FashionMNISTSplit",
    "IDXLimits",
    "acquire_resource",
    "decompress_gzip",
    "load_fashion_mnist",
    "parse_fashion_mnist_split",
    "parse_idx_images",
    "parse_idx_labels",
]
