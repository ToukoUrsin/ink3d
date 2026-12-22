#!/usr/bin/env python3
"""Download the three weight files incrop_3d_ink.py needs into weights/ (about 0.5 GB) and verify them.

Two are ordinary files. The third, the DINOvol backbone, sits inside a 2.6 GB training checkpoint: only the part that is
needed (256 MB) is read, using HTTP range requests. Nothing stored in that checkpoint is executed. Finished files are
checked and skipped, so the script can be run again after an interruption.
"""
import argparse
import collections
import hashlib
import io
import os
import pickle
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

HUB = "https://huggingface.co/"
FILES = {
    "reader-v3.pth": (
        HUB + "domenicor046/reader-v3/resolve/"
        "aee1d64bced4eb35546348f3d276b9e2a0b99c46/reader-v3.pth",
        "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
    ),
    "atlas-mini-h.safetensors": (
        HUB + "AlexSychovUN/atlas-mini-h-allowed/resolve/"
        "0a1df90a37f9c93fb75cebde00498dd961ba8b25/atlas-mini-h.safetensors",
        "d08057e3e56edddb9e074e906c6e3e8c666eb333bdb0698c87c338f118b91926",
    ),
}
BACKBONE = "dinovol_teacher_backbone.pt"
CHECKPOINT = (
    HUB + "scrollprize/g256_compassrope_qknorm_step_781000/resolve/"
    "b84d07080a77ae12a76df6bd3e5a46a6e302b0ae/g256_compass_qknorm_checkpoint_step_781000.pt"
)
# over tensor names, shapes and values; see digest()
BACKBONE_DIGEST = "e18b358fdefa82ac1940ced74c8487f281099f667bed4872d9105856e918f116"
DTYPES = {
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "BoolStorage": np.bool_,
}
MERGE_GAP = 200_000  # tensors closer together than this (bytes) are fetched in one request

Tensor = collections.namedtuple("Tensor", "storage offset shape stride")


def open_url(url, headers=None, tries=4):
    """urlopen with a few retries for dropped connections and server errors."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", **(headers or {})})
    for attempt in range(tries):
        try:
            return urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == tries - 1:
                raise
        except urllib.error.URLError:
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)


def sha256(path):
    """SHA-256 of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch_file(url, path, expected):
    """Download one file and check it before giving it its final name."""
    if path.is_file() and sha256(path) == expected:
        print(path.name, "already there")
        return
    part = path.with_name(path.name + ".part")
    with open_url(url) as response, open(part, "wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
    if sha256(part) != expected:
        part.unlink()
        raise SystemExit(f"{path.name}: checksum differs from the tested file")
    os.replace(part, path)
    print(path.name, path.stat().st_size, "bytes, checksum OK")


class RemoteZip:
    """Reads single members of an uncompressed zip (a torch checkpoint) over HTTP."""

    def __init__(self, url):
        self.url = url
        self.received = 0
        with open_url(url, {"Range": "bytes=0-0"}) as response:
            if response.status != 206:
                raise SystemExit("the server does not support range requests")
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.members = self._directory()

    def read(self, start, stop):
        """Bytes start..stop of the remote file."""
        with open_url(self.url, {"Range": f"bytes={start}-{stop - 1}"}) as response:
            if response.status != 206:
                raise SystemExit("the server ignored a range request")
            data = response.read()
        if len(data) != stop - start:
            raise SystemExit("a download was cut short; run the script again")
        self.received += len(data)
        return data

    def _directory(self):
        """{member name: (header offset, size)} from the zip64 central directory."""
        tail = self.read(self.size - 65536, self.size)
        end = tail.rfind(b"PK\x06\x06")
        if end < 0:
            raise SystemExit("unexpected checkpoint layout (no zip64 directory)")
        length, start = struct.unpack("<QQ", tail[end + 40 : end + 56])
        directory = self.read(start, start + length)
        members, pos = {}, 0
        while directory[pos : pos + 4] == b"PK\x01\x02":
            method = struct.unpack("<H", directory[pos + 10 : pos + 12])[0]
            packed, unpacked, n_name, n_extra, n_comment = struct.unpack("<IIHHH", directory[pos + 20 : pos + 34])
            offset = struct.unpack("<I", directory[pos + 42 : pos + 46])[0]
            name_end = pos + 46 + n_name
            name = directory[pos + 46 : name_end].decode()
            packed, offset = self._zip64(directory[name_end : name_end + n_extra], unpacked, packed, offset)
            if method != 0:
                raise SystemExit(f"unexpected checkpoint layout ({name} is compressed)")
            members[name] = (offset, packed)
            pos = name_end + n_extra + n_comment
        return members

    @staticmethod
    def _zip64(extra, unpacked, packed, offset):
        """Replace 32-bit placeholders by the 64-bit values in the extra field."""
        pos = 0
        while pos + 4 <= len(extra):
            kind, length = struct.unpack("<HH", extra[pos : pos + 4])
            if kind == 1:
                count = length // 8
                wide = list(struct.unpack(f"<{count}Q", extra[pos + 4 : pos + 4 + 8 * count]))
                if unpacked == 0xFFFFFFFF:
                    wide.pop(0)
                if packed == 0xFFFFFFFF:
                    packed = wide.pop(0)
                if offset == 0xFFFFFFFF:
                    offset = wide.pop(0)
            pos += 4 + length
        return packed, offset

    @staticmethod
    def data_start(header):
        """Length of a local file header, including name and padding."""
        if header[:4] != b"PK\x03\x04":
            raise SystemExit("unexpected checkpoint layout (no file header)")
        return 30 + sum(struct.unpack("<HH", header[26:30]))

    def member(self, name):
        """Content of one member."""
        offset, size = self.members[name]
        start = offset + self.data_start(self.read(offset, offset + 30))
        return self.read(start, start + size)

    def many(self, names):
        """Content of several members, fetching neighbours together."""
        slack = 1024  # room for the header and alignment padding
        runs = []
        for name in sorted(names, key=lambda n: self.members[n][0]):
            offset, size = self.members[name]
            stop = min(offset + size + slack, self.size)
            if runs and offset - runs[-1][1] < MERGE_GAP:
                runs[-1][1] = stop
                runs[-1][2].append(name)
            else:
                runs.append([offset, stop, [name]])
        out = {}
        for start, stop, group in runs:
            data = self.read(start, stop)
            for name in group:
                offset, size = self.members[name]
                begin = offset - start + self.data_start(data[offset - start : offset - start + 30])
                out[name] = data[begin : begin + size]
                if len(out[name]) != size:
                    out[name] = self.member(name)
        return out


class Ignored:
    """Stands in for every class in the checkpoint that is not a tensor."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


class TensorIndex(pickle.Unpickler):
    """Reads the checkpoint's table of contents without running any code from it."""

    def find_class(self, module, name):
        """Map tensors to descriptions and everything else to a harmless stand-in."""
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if name == "_rebuild_tensor_v2":
            return lambda storage, offset, shape, stride, *rest: Tensor(storage, offset, shape, stride)
        if name == "_rebuild_parameter":
            return lambda data, *rest: data
        if module.startswith("torch") and name.endswith("Storage"):
            return name
        return Ignored

    def persistent_load(self, pid):
        """(storage type, key, device, length)."""
        return pid[1:]


def digest(tensors):
    """Checksum over names, types, shapes and values. Unlike a file hash it does not depend on the torch version."""
    total = hashlib.sha256()
    for name in sorted(tensors):
        array = tensors[name].contiguous().numpy()
        total.update(f"{name} {array.dtype} {array.shape}".encode())
        total.update(array.tobytes())
    return total.hexdigest()


def fetch_backbone(path):
    """Extract the teacher backbone from the remote DINOvol checkpoint."""
    if path.is_file() and digest(torch.load(path, weights_only=True)) == BACKBONE_DIGEST:
        print(path.name, "already there")
        return
    archive = RemoteZip(CHECKPOINT)
    index = next(name for name in archive.members if name.endswith("/data.pkl"))
    folder = index.removesuffix("data.pkl") + "data/"
    contents = TensorIndex(io.BytesIO(archive.member(index))).load()
    teacher = contents["method"]["state"]["teacher"]
    prefix = "backbone."
    wanted = {name.removeprefix(prefix): t for name, t in teacher.items() if name.startswith(prefix)}
    storages = archive.many({folder + t.storage[1] for t in wanted.values()})
    tensors = {}
    for name, t in wanted.items():
        kind, key = t.storage[:2]
        flat = np.frombuffer(storages[folder + key], DTYPES[kind])[t.offset :]
        strides = [step * flat.itemsize for step in t.stride]
        tensors[name] = torch.from_numpy(np.lib.stride_tricks.as_strided(flat, t.shape, strides).copy())
    if digest(tensors) != BACKBONE_DIGEST:
        raise SystemExit("the extracted backbone differs from the tested one")
    part = path.with_name(path.name + ".part")
    torch.save(tensors, part)
    os.replace(part, path)
    used, total = archive.received / 1e6, archive.size / 1e6
    print(f"{path.name}: {len(tensors)} tensors, checksum OK ({used:.0f} of {total:.0f} MB downloaded)")


def main():
    """Fetch and verify all three files."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "weights")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        fetch_file(url, args.out / name, expected)
    fetch_backbone(args.out / BACKBONE)


if __name__ == "__main__":
    main()
