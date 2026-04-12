from __future__ import annotations

from typing import Final

import numpy as np

IGNORE_INDEX: Final[int] = 255

CLASS_INFO: Final[list[dict[str, object]]] = [
    {"index": 0, "raw_id": 100, "name": "Trees", "color": (34, 139, 34)},
    {"index": 1, "raw_id": 200, "name": "Lush Bushes", "color": (46, 184, 88)},
    {"index": 2, "raw_id": 300, "name": "Dry Grass", "color": (197, 177, 88)},
    {"index": 3, "raw_id": 500, "name": "Dry Bushes", "color": (145, 98, 57)},
    {"index": 4, "raw_id": 550, "name": "Ground Clutter", "color": (110, 92, 64)},
    {"index": 5, "raw_id": 600, "name": "Flowers", "color": (212, 110, 166)},
    {"index": 6, "raw_id": 700, "name": "Logs", "color": (112, 72, 40)},
    {"index": 7, "raw_id": 800, "name": "Rocks", "color": (133, 137, 145)},
    {"index": 8, "raw_id": 7100, "name": "Landscape", "color": (191, 121, 76)},
    {"index": 9, "raw_id": 10000, "name": "Sky", "color": (103, 180, 232)},
]

NUM_CLASSES: Final[int] = len(CLASS_INFO)
CLASS_NAMES: Final[list[str]] = [item["name"] for item in CLASS_INFO]
RAW_IDS: Final[list[int]] = [int(item["raw_id"]) for item in CLASS_INFO]
RAW_TO_TRAIN: Final[dict[int, int]] = {
    int(item["raw_id"]): int(item["index"]) for item in CLASS_INFO
}
TRAIN_TO_RAW: Final[dict[int, int]] = {
    int(item["index"]): int(item["raw_id"]) for item in CLASS_INFO
}
PALETTE: Final[np.ndarray] = np.asarray(
    [item["color"] for item in CLASS_INFO],
    dtype=np.uint8,
)

