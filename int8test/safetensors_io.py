"""Minimal safetensors reader (standard library + numpy only).

A .safetensors file is: 8-byte little-endian header length, a JSON header
describing every tensor (dtype, shape, byte offsets), then raw tensor bytes.
"""

import json
import struct

import numpy as np

_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
}


class SafetensorsFile:
    """Lazy reader: tensors are memory-mapped only when requested."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as handle:
            (header_len,) = struct.unpack("<Q", handle.read(8))
            self.header = json.loads(handle.read(header_len).decode("utf-8"))
            self.data_start = 8 + header_len
        if not isinstance(self.header, dict):
            raise ValueError("invalid safetensors header")

    def names(self):
        return sorted(k for k in self.header if k != "__metadata__")

    def info(self, name):
        return self.header[name]

    def load(self, name):
        """Return the tensor as a numpy array (float32 for BF16 sources)."""
        meta = self.header[name]
        shape = tuple(meta["shape"])
        offset = self.data_start + meta["data_offsets"][0]
        dtype = meta["dtype"]
        if dtype == "BF16":
            raw = np.memmap(self.path, dtype=np.uint16, mode="r",
                            offset=offset, shape=shape)
            # BF16 is the top 16 bits of IEEE-754 float32.
            return (raw.astype(np.uint32) << 16).view(np.float32)
        if dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype {dtype!r} for tensor {name!r}")
        return np.asarray(np.memmap(self.path, dtype=_DTYPES[dtype], mode="r",
                                    offset=offset, shape=shape))
