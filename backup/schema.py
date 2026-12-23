"""Common annotation schema shared by every source.

One row per bounding box. Boxes are stored YOLO-style (normalized centre/size) so
Roboflow YOLO data passes through untouched; spreadsheet data is converted to it.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, re

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

COLUMNS = ["image", "sha256", "source", "split", "class_name",
           "x_center", "y_center", "width", "height", "img_w", "img_h"]


@dataclass
class ImageRecord:
    sha256: str
    path: str            # path relative to the dataset root, e.g. images/ab12cd34_cat.jpg
    local_path: str      # where the bytes currently live on disk
    source: str
    split: str = ""
    img_w: int = 0
    img_h: int = 0
    folder: str = ""      # per-source folder in the backup; defaults to the source name
    rel: str = ""         # path to keep under that folder (e.g. "cats/001.jpg"); blank = just the file name


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def xyxy_to_yolo(x1, y1, x2, y2, w, h):
    x1, x2 = sorted((float(x1), float(x2)))
    y1, y2 = sorted((float(y1), float(y2)))
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def xywh_to_yolo(x, y, bw, bh, w, h):
    return ((float(x) + float(bw) / 2) / w, (float(y) + float(bh) / 2) / h,
            float(bw) / w, float(bh) / h)


def safe_folder(name: str) -> str:
    """Turn a source/project name into a single safe folder name (no slashes, no '..')."""
    return re.sub(r"[^\w.\-]+", "_", str(name).strip()).strip("._") or "source"
