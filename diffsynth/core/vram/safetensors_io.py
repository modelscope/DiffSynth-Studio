"""A small, memory-mapping-free reader for ``.safetensors`` files.

Why this module exists
----------------------
DiffSynth-Studio streams tensors from checkpoint files on demand (``DiskMap``,
CPU offload, disk offload).  The upstream ``safetensors.safe_open`` is designed
for "load the whole file once" workloads and behaves poorly for streaming:

* ``safe_open`` calls ``mmap`` on the *entire* file, so simply opening a 25 GB
  checkpoint increases ``VIRT`` by 25 GB, even if no tensor is read.  This
  confuses the OS memory scheduler and makes ``top`` useless.
* ``get_tensor`` returns a zero-copy view into that mapping.  The tensors are
  therefore owned by the mapping, which means they cannot be released one by
  one: the only way to give the memory back is to drop the ``safe_open``
  handle (``DiskMap.flush_files``), which invalidates every outstanding view.
  That is why callers have to ``clone`` tensors and flush periodically.
* Flushing repeatedly re-``mmap``s the file, and the process accumulates a
  large amount of virtual memory that is never touched again.

This reader parses the header with a few ``pread`` calls and then copies
exactly the requested tensor into a freshly allocated buffer.  There is no
mapping, no cache and no global state, so:

* opening a file only costs one file descriptor plus the header (a few KB);
* dropping a tensor gives the memory back immediately, no flush needed;
* returned tensors own their memory, so callers never need to ``clone`` and
  the file may even be closed while tensors stay alive;
* only the requested bytes are read, so an idle handle is essentially free.

Large tensors are read with several ``pread`` calls in parallel, because a
single ``pread`` only reaches a fraction of the memory bandwidth of a
``mmap`` + ``memcpy``; the parallel path makes streaming as fast as the
mapping based implementation that it replaces.

The public surface intentionally mirrors the subset of ``safe_open`` that
DiffSynth-Studio uses: ``keys()``, ``metadata``, ``get_tensor()``,
``get_slice()`` and ``close()``.
"""

import json
import os
import struct
import threading
from concurrent.futures import ThreadPoolExecutor

import torch


_HEADER_LENGTH_BYTES = 8

# ``pread`` reads at an explicit offset without moving the file position, which
# lets several threads read disjoint parts of the same tensor concurrently.
# ``preadv`` additionally reads straight into the destination buffer.
_HAS_PREADV = hasattr(os, "preadv")
_HAS_PREAD = hasattr(os, "pread")

# Tensors are split into chunks of at least this size, so that each worker has
# enough work to hide the syscall overhead.
_MIN_CHUNK_BYTES = 8 << 20
_MAX_READ_THREADS = max(1, int(os.environ.get("DIFFSYNTH_SAFETENSORS_IO_THREADS", "8")))

# Reusable per-thread staging buffer, so that streaming does not fault in a
# fresh anonymous mapping for every tensor.  Larger reads bypass it.
_MAX_STAGING_BYTES = int(os.environ.get("DIFFSYNTH_SAFETENSORS_IO_MAX_STAGING", str(512 << 20)))

# ``.safetensors`` dtype tag -> attribute name on ``torch``.
_DTYPE_TAG_TO_TORCH_ATTR = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "U16": "uint16",
    "I32": "int32",
    "U32": "uint32",
    "I64": "int64",
    "U64": "uint64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "F8_E8M0": "float8_e8m0fnu",
    # Packed low precision formats (F4/F6) have no plain torch equivalent and
    # are not used by DiffSynth-Studio checkpoints; callers fall back to the
    # upstream ``safetensors`` implementation for such files.
}

_executor = None
_executor_lock = threading.Lock()
_staging = threading.local()


def _get_executor():
    global _executor
    if _MAX_READ_THREADS <= 1:
        return None
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(
                    max_workers=_MAX_READ_THREADS, thread_name_prefix="safetensors-io"
                )
    return _executor


def _staging_buffer(nbytes):
    """Return a reusable ``uint8`` buffer of exactly ``nbytes`` for this thread.

    The memory is never handed out to callers; it is overwritten by the next
    read on the same thread, which is safe because every returned tensor is a
    copy (or a synchronous device transfer).
    """
    buffer = getattr(_staging, "buffer", None)
    if buffer is None or buffer.numel() < nbytes:
        if nbytes > _MAX_STAGING_BYTES:
            return torch.empty(nbytes, dtype=torch.uint8)
        # Round up so that a growing sequence of tensors does not reallocate often.
        capacity = max(nbytes, 1 << 20)
        capacity = (capacity + _MIN_CHUNK_BYTES - 1) // _MIN_CHUNK_BYTES * _MIN_CHUNK_BYTES
        buffer = torch.empty(capacity, dtype=torch.uint8)
        _staging.buffer = buffer
    return buffer[:nbytes]


class UnsupportedSafetensorsDtype(NotImplementedError):
    """Raised when the file uses a dtype this reader cannot interpret."""


def torch_dtype_from_safetensors_tag(tag):
    """Map a safetensors dtype tag (e.g. ``"F32"``) to a ``torch.dtype``."""
    attribute = _DTYPE_TAG_TO_TORCH_ATTR.get(tag)
    if attribute is None:
        raise UnsupportedSafetensorsDtype(f"Unsupported safetensors dtype tag: {tag}")
    dtype = getattr(torch, attribute, None)
    if dtype is None:
        raise UnsupportedSafetensorsDtype(
            f"torch has no dtype for safetensors tag {tag} (needs attribute torch.{attribute})"
        )
    return dtype


class SafetensorsTensorInfo:
    """Header entry of a single tensor, with byte offsets relative to the data section."""

    __slots__ = ("name", "dtype_tag", "shape", "start", "end")

    def __init__(self, name, dtype_tag, shape, start, end):
        self.name = name
        self.dtype_tag = dtype_tag
        self.shape = tuple(shape)
        self.start = start
        self.end = end

    @property
    def nbytes(self):
        return self.end - self.start

    @property
    def torch_dtype(self):
        return torch_dtype_from_safetensors_tag(self.dtype_tag)

    def __repr__(self):
        return f"SafetensorsTensorInfo(name={self.name!r}, dtype={self.dtype_tag}, shape={self.shape})"


def _read_exact(fd, size, offset):
    """Read exactly ``size`` bytes at ``offset`` using ``pread`` (never moves the file offset)."""
    chunks = []
    while size > 0:
        chunk = os.pread(fd, size, offset)
        if not chunk:
            raise ValueError("Unexpected end of safetensors file (truncated header).")
        chunks.append(chunk)
        size -= len(chunk)
        offset += len(chunk)
    return b"".join(chunks)


def _read_into_view_preadv(fd, view, offset, path):
    """Fill ``view`` from ``fd`` with a single ``preadv`` loop (zero-copy)."""
    total, position = len(view), 0
    while position < total:
        chunk = os.preadv(fd, [view[position:]], offset + position)
        if chunk <= 0:
            raise ValueError(
                f"Unexpected end of safetensors file while reading {total} bytes from "
                f"{path} at offset {offset}."
            )
        position += chunk


def _read_into_view_pread(fd, view, offset, path):
    """Portable variant for platforms without ``preadv`` (one extra copy)."""
    total, position = len(view), 0
    while position < total:
        chunk = os.pread(fd, total - position, offset + position)
        if not chunk:
            raise ValueError(
                f"Unexpected end of safetensors file while reading {total} bytes from "
                f"{path} at offset {offset}."
            )
        view[position:position + len(chunk)] = chunk
        position += len(chunk)


def _read_into_view_stream(stream, lock, view, offset, path):
    """Portable variant for platforms without ``pread`` (e.g. Windows)."""
    total, position = len(view), 0
    with lock:
        stream.seek(offset)
        while position < total:
            chunk = stream.readinto(view[position:])
            if not chunk:
                raise ValueError(
                    f"Unexpected end of safetensors file while reading {total} bytes from "
                    f"{path} at offset {offset}."
                )
            position += chunk


def _parse_header_fd(fd, path, file_size=None):
    """Parse the safetensors header from an already-open file descriptor."""
    if file_size is None:
        file_size = os.fstat(fd).st_size
    header_length = struct.unpack("<Q", _read_exact(fd, _HEADER_LENGTH_BYTES, 0))[0]
    if header_length <= 0 or header_length > file_size - _HEADER_LENGTH_BYTES:
        raise ValueError(f"Invalid safetensors header length {header_length} in {path}")
    header = json.loads(_read_exact(fd, header_length, _HEADER_LENGTH_BYTES).decode("utf-8"))
    return _build_header(header, path, header_length)


def _parse_header_stream(stream, path):
    """Parse the safetensors header from a seekable binary stream (portable fallback)."""
    stream.seek(0, os.SEEK_END)
    file_size = stream.tell()
    stream.seek(0)
    prefix = stream.read(_HEADER_LENGTH_BYTES)
    if len(prefix) < _HEADER_LENGTH_BYTES:
        raise ValueError(f"Truncated safetensors file: {path}")
    header_length = struct.unpack("<Q", prefix)[0]
    if header_length <= 0 or header_length > file_size - _HEADER_LENGTH_BYTES:
        raise ValueError(f"Invalid safetensors header length {header_length} in {path}")
    raw_header = stream.read(header_length)
    if len(raw_header) < header_length:
        raise ValueError(f"Truncated safetensors header in {path}")
    return _build_header(json.loads(raw_header.decode("utf-8")), path, header_length)


def _build_header(header, path, header_length):
    """Convert the decoded JSON header into tensor entries."""
    metadata = header.pop("__metadata__", None)
    entries = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        entries[name] = SafetensorsTensorInfo(name, entry["dtype"], entry["shape"], start, end)
    return entries, metadata, _HEADER_LENGTH_BYTES + header_length


def read_safetensors_header(path):
    """Parse only the header of a safetensors file.

    Returns ``(entries, metadata, data_offset)`` where ``entries`` maps tensor
    names to :class:`SafetensorsTensorInfo`, ``metadata`` is the
    ``__metadata__`` dict (or ``None``) and ``data_offset`` is the absolute
    offset of the first tensor byte.  No mapping is created and no tensor data
    is read, so this is cheap even for very large files.
    """
    if _HAS_PREAD:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
        try:
            return _parse_header_fd(fd, path)
        finally:
            os.close(fd)
    with open(path, "rb", buffering=0) as stream:
        return _parse_header_stream(stream, path)


class SafetensorsFile:
    """A ``safe_open``-compatible handle that never maps the file into memory.

    All reads go through ``pread``/``preadv`` straight into a freshly allocated
    buffer, so the file descriptor stays open (which is basically free) while
    tensors are owned by the caller and can be freed at any time.
    """

    def __init__(self, path, device="cpu"):
        self.path = path
        self.device = torch.device(device)
        self._fd = -1
        self._stream = None
        # ``pread``/``preadv`` keep the file offset out of the way, so reads can
        # run in parallel.  Platforms without them fall back to a locked stream.
        if _HAS_PREADV or _HAS_PREAD:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            try:
                self.entries, self.metadata, self.data_offset = _parse_header_fd(fd, path)
            except Exception:
                os.close(fd)
                raise
            self._fd = fd
        else:
            stream = open(path, "rb", buffering=0)
            try:
                self.entries, self.metadata, self.data_offset = _parse_header_stream(stream, path)
            except Exception:
                stream.close()
                raise
            self._stream = stream
            self._stream_lock = threading.Lock()

    # ------------------------------------------------------------------ utils
    @property
    def closed(self):
        return self._fd < 0 and self._stream is None

    def _check_open(self):
        if self.closed:
            raise RuntimeError(f"safetensors file {self.path} is already closed.")

    def _read_chunk(self, view, offset):
        if _HAS_PREADV:
            _read_into_view_preadv(self._fd, view, offset, self.path)
        elif _HAS_PREAD:
            _read_into_view_pread(self._fd, view, offset, self.path)
        else:
            _read_into_view_stream(self._stream, self._stream_lock, view, offset, self.path)

    def _read_into(self, buffer, offset):
        """Fill the writable ``uint8`` tensor ``buffer`` with ``buffer.numel()`` bytes at ``offset``."""
        self._check_open()
        total = buffer.numel()
        if total == 0:
            return
        view = memoryview(buffer.numpy())
        workers = min(_MAX_READ_THREADS, max(1, total // _MIN_CHUNK_BYTES))
        # The stream fallback serializes on a lock, so only parallelize with pread.
        if workers <= 1 or self._fd < 0:
            self._read_chunk(view, offset)
            del view
            return
        executor = _get_executor()
        if executor is None:
            self._read_chunk(view, offset)
            del view
            return
        chunk = total // workers + 1
        futures = [
            executor.submit(self._read_chunk, view[start:min(start + chunk, total)], offset + start)
            for start in range(0, total, chunk)
        ]
        try:
            for future in futures:
                future.result()
        finally:
            del view

    # --------------------------------------------------------------- safetensors API
    def keys(self):
        return self.entries.keys()

    def get_slice(self, name):
        """Return a lightweight handle exposing shape/dtype without reading data."""
        if name not in self.entries:
            raise KeyError(name)
        return SafetensorsSlice(self, name)

    def get_tensor(self, name, dtype=None, device=None):
        """Read one tensor.

        ``dtype`` casts after reading and ``device`` moves it, so that a caller
        asking for ``dtype=torch.bfloat16, device="cuda"`` performs a single
        device transfer with the cast applied on the way.  The returned tensor
        always owns its storage.
        """
        try:
            info = self.entries[name]
        except KeyError:
            raise KeyError(f"Tensor {name} not found in {self.path}") from None
        source_dtype = info.torch_dtype
        target_dtype = source_dtype if dtype is None else dtype
        target_device = self.device if device is None else torch.device(device)

        if info.nbytes == 0:
            return torch.empty(info.shape, dtype=target_dtype, device=target_device)

        buffer = _staging_buffer(info.nbytes)
        self._read_into(buffer, self.data_offset + info.start)
        source = buffer.view(source_dtype).reshape(info.shape)

        if target_device.type == "cpu":
            # The staging buffer is reused by the next read, so hand out a copy.
            return source.to(target_dtype) if target_dtype != source_dtype else source.clone()
        # ``to()`` on a pageable CPU tensor synchronizes the copy with the host,
        # so the staging buffer can be reused as soon as this returns.
        return source.to(dtype=target_dtype, device=target_device)

    def get_rows(self, name, start, stop):
        """Read rows ``start:stop`` along dim 0, without reading the rest of the tensor."""
        info = self.entries[name]
        if not info.shape:
            raise TypeError(f"Tensor {name} in {self.path} has no rows")
        row_nbytes = info.nbytes // info.shape[0] if info.shape[0] else 0
        out_shape = (stop - start,) + info.shape[1:]
        nbytes = (stop - start) * row_nbytes
        if nbytes == 0:
            tensor = torch.empty(out_shape, dtype=info.torch_dtype)
        else:
            buffer = torch.empty(nbytes, dtype=torch.uint8)
            self._read_into(buffer, self.data_offset + info.start + start * row_nbytes)
            tensor = buffer.view(info.torch_dtype).view(out_shape)
        return tensor if self.device.type == "cpu" else tensor.to(self.device)

    def metadata_dict(self):
        return dict(self.metadata) if self.metadata else {}

    def close(self):
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
        if self._stream is not None:
            try:
                self._stream.close()
            except OSError:
                pass
            self._stream = None

    # ----------------------------------------------------------------- plumbing
    def __len__(self):
        return len(self.entries)

    def __contains__(self, name):
        return name in self.entries

    def __iter__(self):
        return iter(self.entries)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self):
        return f"SafetensorsFile(path={self.path!r}, tensors={len(self.entries)}, closed={self.closed})"


class SafetensorsSlice:
    """Subset of ``safetensors.safe_open().get_slice()`` used inside DiffSynth-Studio."""

    __slots__ = ("_file", "_name")

    def __init__(self, file, name):
        self._file = file
        self._name = name

    def get_shape(self):
        return list(self._file.entries[self._name].shape)

    def get_dtype(self):
        return self._file.entries[self._name].dtype_tag

    def get_tensor(self, dtype=None, device=None):
        return self._file.get_tensor(self._name, dtype=dtype, device=device)

    def __getitem__(self, key):
        shape = self._file.entries[self._name].shape
        if not isinstance(key, slice) or not shape:
            raise TypeError(f"Only row slices are supported, got {key!r}")
        start, stop, step = key.indices(shape[0])
        if step != 1:
            raise ValueError(f"Only contiguous row slices are supported, got step {step}")
        return self._file.get_rows(self._name, start, stop)

    def __repr__(self):
        info = self._file.entries[self._name]
        return f"SafetensorsSlice(name={self._name!r}, dtype={info.dtype_tag}, shape={info.shape})"
