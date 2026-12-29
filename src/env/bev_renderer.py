from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any, Iterable, Mapping
import zlib

import numpy as np


@dataclass(frozen=True)
class BEVBounds:
    minimum_x: float
    maximum_x: float
    minimum_y: float
    maximum_y: float

    def __post_init__(self) -> None:
        if not self.minimum_x < self.maximum_x or not self.minimum_y < self.maximum_y:
            raise ValueError("BEV bounds are invalid.")


class BEVRenderer:
    """Deterministic current-state raster for the low-frequency VLM."""

    def __init__(self, bounds: BEVBounds, *, width: int = 256, height: int = 256) -> None:
        if min(width, height) < 32:
            raise ValueError("BEV image must be at least 32x32.")
        self.bounds = bounds
        self.width = int(width)
        self.height = int(height)

    def render(
        self,
        vehicles: Iterable[Any],
        *,
        conflict_polygons: Iterable[Iterable[tuple[float, float]]] = (),
        grants: Mapping[str, int] | None = None,
    ) -> np.ndarray:
        image = np.full((self.height, self.width, 3), 245, dtype=np.uint8)
        image[self.height // 2 - 14 : self.height // 2 + 14, :] = (70, 74, 78)
        image[:, self.width // 2 - 14 : self.width // 2 + 14] = (70, 74, 78)
        for polygon in conflict_polygons:
            points = [self._pixel(x, y) for x, y in polygon]
            if points:
                xs, ys = zip(*points)
                image[max(0, min(ys)) : min(self.height, max(ys) + 1), max(0, min(xs)) : min(self.width, max(xs) + 1)] = (120, 120, 105)
        grant_map = grants or {}
        for vehicle in vehicles:
            x = float(_field(vehicle, "x", 0.0))
            y = float(_field(vehicle, "y", 0.0))
            px, py = self._pixel(x, y)
            vehicle_id = str(_field(vehicle, "vehicle_id", ""))
            vehicle_type = str(_field(vehicle, "vehicle_type", "HDV")).upper()
            color = (26, 130, 205) if vehicle_type == "ICV" else (205, 70, 55)
            if int(grant_map.get(vehicle_id, 0)) == 1:
                color = (35, 165, 85)
            x0, x1 = max(0, px - 3), min(self.width, px + 4)
            y0, y1 = max(0, py - 3), min(self.height, py + 4)
            image[y0:y1, x0:x1] = color
        return image

    def _pixel(self, x: float, y: float) -> tuple[int, int]:
        x_ratio = (x - self.bounds.minimum_x) / (self.bounds.maximum_x - self.bounds.minimum_x)
        y_ratio = (y - self.bounds.minimum_y) / (self.bounds.maximum_y - self.bounds.minimum_y)
        px = int(round(np.clip(x_ratio, 0.0, 1.0) * (self.width - 1)))
        py = int(round((1.0 - np.clip(y_ratio, 0.0, 1.0)) * (self.height - 1)))
        return px, py


def encode_png_rgb(image: np.ndarray) -> bytes:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("PNG encoder requires an RGB array.")
    array = np.clip(array, 0, 255).astype(np.uint8, copy=False)
    height, width, _ = array.shape
    raw = b"".join(b"\x00" + array[row].tobytes() for row in range(height))
    signature = b"\x89PNG\r\n\x1a\n"
    return signature + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + _chunk(
        b"IDAT", zlib.compress(raw, 9)
    ) + _chunk(b"IEND", b"")


def _chunk(kind: bytes, payload: bytes) -> bytes:
    checksum = zlib.crc32(kind + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", checksum)


def _field(value: Any, name: str, default: Any) -> Any:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)
