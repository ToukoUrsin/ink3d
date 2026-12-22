"""Volume access (OME-Zarr over HTTP or local), crop reads with zero padding, reserved-region guard."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
RESERVED_JSON = Path(__file__).with_name("reserved.json")


class ReservedRegionError(RuntimeError):
    pass


def load_reserved(path: Path | str = RESERVED_JSON) -> dict[str, dict]:
    """volume-id -> {"scroll", "z_reserved_from", "shape"}: every z >= z_reserved_from is eval-only."""
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())["volumes"]


_RESERVED = None


def assert_trainable(volume_url: str, bbox_zyx: tuple[int, int, int, int, int, int], level: int = 0,
                     reserved: dict | None = None) -> None:
    """Raise if a training read touches a reserved region: z >= z_reserved_from of a listed volume (top third by z of
    a reserved scroll's 8-9 um scan, with a 256-slice margin), or any volume flagged whole_volume_reserved (the other
    scans listed in reserved.json "blocked_other_scans"). Volumes are matched by id substring of the URL; scan ids not
    listed are not checked. Call this in EVERY training/target-building read."""
    global _RESERVED
    if reserved is None:
        if _RESERVED is None:
            _RESERVED = load_reserved()
        reserved = _RESERVED
    for key, info in reserved.items():
        if key in volume_url:
            if info.get("whole_volume_reserved"):
                raise ReservedRegionError(f"{volume_url}: whole volume is reserved ({info.get('why','')})")
            z1_level0 = bbox_zyx[3] * (1 << level)
            if z1_level0 > int(info["z_reserved_from"]):
                raise ReservedRegionError(
                    f"{volume_url}: bbox z1={z1_level0} reaches reserved z>={info['z_reserved_from']}")


@dataclass
class Volume:
    """One OME-Zarr pyramid level. Reads return uint8/float arrays padded with fill outside bounds."""
    url: str
    level: int = 0
    _arr: object = None

    def open(self):
        if self._arr is None:
            import zarr
            if self.url.startswith("http") or self.url.startswith("s3://"):
                self._arr = open_remote_array(self.url.rstrip("/") + f"/{self.level}")
            else:
                self._arr = zarr.open_array(str(Path(self.url) / str(self.level)), mode="r")
        return self._arr

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.open().shape)

    def read(self, z0: int, y0: int, x0: int, dz: int, dy: int, dx: int, fill=0) -> np.ndarray:
        return read_padded(self.open(), (z0, y0, x0, z0 + dz, y0 + dy, x0 + dx), fill)


def open_remote_array(url: str):
    import zarr
    errs = []
    try:
        from zarr.storage import FsspecStore
        return zarr.open_array(FsspecStore.from_url(url, read_only=True), mode="r")
    except Exception as e:  # zarr 2 fallback
        errs.append(e)
    try:
        import fsspec
        return zarr.open_array(store=fsspec.get_mapper(url), mode="r")
    except Exception as e:
        errs.append(e)
    raise RuntimeError(f"cannot open {url}: {errs}")


def read_padded(arr, bbox, fill=0) -> np.ndarray:
    z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox)
    out = np.full((z1 - z0, y1 - y0, x1 - x0), fill, dtype=getattr(arr, "dtype", np.uint8))
    shp = arr.shape
    s = [max(0, z0), max(0, y0), max(0, x0)]
    e = [min(shp[0], z1), min(shp[1], y1), min(shp[2], x1)]
    if any(a >= b for a, b in zip(s, e)):
        return out
    out[s[0] - z0:e[0] - z0, s[1] - y0:e[1] - y0, s[2] - x0:e[2] - x0] = arr[s[0]:e[0], s[1]:e[1], s[2]:e[2]]
    return out


def umbilicus_xy_at(umbilicus: np.ndarray | None, z: float) -> np.ndarray | None:
    """umbilicus: (N,3) ZYX points along the scroll axis (level-0). Returns interpolated (y,x) at z."""
    if umbilicus is None or len(umbilicus) == 0:
        return None
    u = np.asarray(umbilicus, dtype=np.float64)
    u = u[np.argsort(u[:, 0])]
    return np.array([np.interp(z, u[:, 0], u[:, 1]), np.interp(z, u[:, 0], u[:, 2])])
