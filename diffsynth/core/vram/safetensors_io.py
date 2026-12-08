"""Safetensors reader that copies tensors out with ``pread``: no memory mapping, no cache."""

import json
import os
import struct
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import torch


_HEADER_LENGTH_BYTES = 8
_HAS_PREADV = hasattr(os, "preadv")
_HAS_PREAD = hasattr(os, "pread")
_MIN_CHUNK_BYTES = 8 << 20
_MAX_READ_THREADS = max(1, int(os.environ.get("DIFFSYNTH_SAFETENSORS_IO_THREADS", "8")))
_MAX_STAGING_BYTES = int(os.environ.get("DIFFSYNTH_SAFETENSORS_IO_MAX_STAGING", str(512 << 20)))
_MATERIALIZE_CHUNK_BYTES = int(os.environ.get("DIFFSYNTH_SAFETENSORS_IO_CHUNK", str(512 << 20)))
_MATERIALIZE_SEGMENT_BYTES = int(os.environ.get("DIFFSYNTH_SAFETENSORS_IO_SEGMENT", str(1 << 30)))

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
}

_executor = None
_executor_lock = threading.Lock()
_staging = threading.local()


def _get_executor():
    global _executor
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(
                    max_workers=_MAX_READ_THREADS, thread_name_prefix="safetensors-io"
                )
    return _executor


def _staging_buffer(nbytes):
    buffer = getattr(_staging, "buffer", None)
    if buffer is None or buffer.numel() < nbytes:
        if nbytes > _MAX_STAGING_BYTES:
            return torch.empty(nbytes, dtype=torch.uint8)
        capacity = max(nbytes, 1 << 20)
        capacity = (capacity + _MIN_CHUNK_BYTES - 1) // _MIN_CHUNK_BYTES * _MIN_CHUNK_BYTES
        buffer = torch.empty(capacity, dtype=torch.uint8)
        _staging.buffer = buffer
    return buffer[:nbytes]


class UnsupportedSafetensorsDtype(NotImplementedError):
    pass


def pin_host_tensor(tensor):
    if tensor.is_pinned():
        return tensor
    if not torch.cuda.is_available():
        return tensor.pin_memory()
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes > 0 and int(torch.cuda.cudart().cudaHostRegister(tensor.data_ptr(), nbytes, 0)) == 0:
        weakref.finalize(tensor.untyped_storage(), torch.cuda.cudart().cudaHostUnregister, tensor.data_ptr())
        return tensor
    else:
        return tensor.pin_memory()


def _torch_dtype_or_none(tag):
    attribute = _DTYPE_TAG_TO_TORCH_ATTR.get(tag)
    return None if attribute is None else getattr(torch, attribute, None)


def torch_dtype_from_safetensors_tag(tag):
    dtype = _torch_dtype_or_none(tag)
    if dtype is None:
        raise UnsupportedSafetensorsDtype(f"Unsupported safetensors dtype tag: {tag}")
    return dtype


class SafetensorsTensorInfo:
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


def _read_into_view_preadv(fd, view, offset, path):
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


def _build_header(header, header_length):
    metadata = header.pop("__metadata__", None)
    entries = {}
    for name, entry in header.items():
        start, end = entry["data_offsets"]
        entries[name] = SafetensorsTensorInfo(name, entry["dtype"], entry["shape"], start, end)
    return entries, metadata, _HEADER_LENGTH_BYTES + header_length


def _parse_header_stream(stream, path):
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
    return _build_header(json.loads(raw_header.decode("utf-8")), header_length)


def read_safetensors_header(path):
    with open(path, "rb", buffering=0) as stream:
        return _parse_header_stream(stream, path)


class SafetensorsFile:

    def __init__(self, path, device="cpu"):
        self.path = path
        self.device = torch.device(device)
        self._stream = open(path, "rb", buffering=0)
        self._fd = self._stream.fileno()
        self._lock = threading.Lock()
        self.entries, self.metadata, self.data_offset = _parse_header_stream(self._stream, path)

    @property
    def closed(self):
        return self._stream is None

    @property
    def supported(self):
        return all(_torch_dtype_or_none(info.dtype_tag) is not None for info in self.entries.values())

    def _check_open(self):
        if self.closed:
            raise RuntimeError(f"safetensors file {self.path} is already closed.")

    def _read_chunk(self, view, offset):
        if _HAS_PREADV:
            _read_into_view_preadv(self._fd, view, offset, self.path)
        elif _HAS_PREAD:
            _read_into_view_pread(self._fd, view, offset, self.path)
        else:
            _read_into_view_stream(self._stream, self._lock, view, offset, self.path)

    def _read_into(self, buffer, offset):
        self._check_open()
        total = buffer.numel()
        if total == 0:
            return
        view = memoryview(buffer.numpy())
        workers = min(_MAX_READ_THREADS, max(1, total // _MIN_CHUNK_BYTES))
        if workers <= 1 or not _HAS_PREAD:
            self._read_chunk(view, offset)
            return
        executor = _get_executor()
        chunk = total // workers + 1
        futures = [
            executor.submit(self._read_chunk, view[start:min(start + chunk, total)], offset + start)
            for start in range(0, total, chunk)
        ]
        for future in futures:
            future.result()

    def keys(self):
        return self.entries.keys()

    def get_slice(self, name):
        if name not in self.entries:
            raise KeyError(name)
        return SafetensorsSlice(self, name)

    def get_tensor(self, name, dtype=None, device=None):
        info = self.entries.get(name)
        if info is None:
            raise KeyError(f"Tensor {name} not found in {self.path}")
        source_dtype = info.torch_dtype
        target_dtype = source_dtype if dtype is None else dtype
        target_device = self.device if device is None else torch.device(device)
        if info.nbytes == 0:
            return torch.empty(info.shape, dtype=target_dtype, device=target_device)
        if target_device.type == "cpu" and target_dtype == source_dtype:
            tensor = torch.empty(info.shape, dtype=source_dtype)
            self._read_into(tensor.reshape(-1).view(torch.uint8), self.data_offset + info.start)
            return tensor
        buffer = _staging_buffer(info.nbytes)
        self._read_into(buffer, self.data_offset + info.start)
        source = buffer.view(source_dtype).reshape(info.shape)
        if target_device.type == "cpu":
            # The staging buffer is reused by the next read, so return a copy.
            return source.to(target_dtype)
        # Pageable host-to-device copies are synchronous, so the buffer can be reused.
        return source.to(dtype=target_dtype, device=target_device)

    def get_rows(self, name, start, stop):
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

    def materialize(self, dtype=None, device=None, pin_memory=False):
        device = self.device if device is None else torch.device(device)
        pin_memory = pin_memory and torch.cuda.is_available()
        segments, run, run_bytes = [], None, 0
        for info in sorted(self.entries.values(), key=lambda entry: entry.start):
            if run is not None and info.dtype_tag == run[-1].dtype_tag and info.start == run[-1].end \
                    and run_bytes + info.nbytes <= _MATERIALIZE_SEGMENT_BYTES:
                run.append(info)
                run_bytes += info.nbytes
                continue
            run = [info]
            run_bytes = info.nbytes
            segments.append(run)
        result, buffer = {}, None
        for segment in segments:
            source_dtype = segment[0].torch_dtype
            target_dtype = source_dtype if dtype is None else dtype
            segment_bytes = segment[-1].end - segment[0].start
            slab = torch.empty(segment_bytes // source_dtype.itemsize, dtype=target_dtype)
            slab = pin_host_tensor(slab) if pin_memory else slab
            base = self.data_offset + segment[0].start
            if target_dtype == source_dtype:
                self._read_into(slab.view(torch.uint8).reshape(-1), base)
            else:
                for pos in range(0, segment_bytes, _MATERIALIZE_CHUNK_BYTES):
                    size = min(_MATERIALIZE_CHUNK_BYTES, segment_bytes - pos)
                    if buffer is None or buffer.numel() < size:
                        buffer = torch.empty(size, dtype=torch.uint8)
                    chunk = buffer[:size]
                    self._read_into(chunk, base + pos)
                    slab[pos // source_dtype.itemsize:(pos + size) // source_dtype.itemsize].copy_(
                        chunk.view(source_dtype))
            if device.type != "cpu":
                slab = slab.to(device)
            for info in segment:
                offset = (info.start - segment[0].start) // source_dtype.itemsize
                count = info.nbytes // source_dtype.itemsize
                result[info.name] = slab[offset:offset + count].view(info.shape)
        return result

    def close(self):
        if self._stream is not None:
            self._stream.close()
            self._stream = None
            self._fd = -1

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

    def __repr__(self):
        return f"SafetensorsFile(path={self.path!r}, tensors={len(self.entries)}, closed={self.closed})"


class SafetensorsSlice:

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
