"""Hand-delivered data (API uploads, GUI uploads): validate, merge into the backup, commit."""
from __future__ import annotations
import json, os, tempfile, threading
import pandas as pd
from PIL import Image

from .cli import load_existing, push
from .merge import merge, write_tables
from .schema import ImageRecord, safe_folder, sha256_file, xyxy_to_yolo, xywh_to_yolo

MAX_IMAGE_BYTES = 25 * 1024 * 1024
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
BBOX_FORMATS = ("xyxy_px", "xywh_px", "yolo_norm")
# One merge+commit at a time, or concurrent runs would overwrite each other's commits.
LOCK = threading.Lock()


class IngestError(Exception):
    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


def load_label_file(path: str, bbox_cols=("xmin", "ymin", "xmax", "ymax"),
                    image_col="image", class_col="class") -> list[dict]:
    """Read labels from .json ([{image, class, bbox}]), .csv or .xlsx into the same list form."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise IngestError("labels JSON must be a list")
        return data
    if ext not in (".csv", ".xlsx", ".xls"):
        raise IngestError(f"unsupported labels file type: {ext}")
    df = pd.read_csv(path) if ext == ".csv" else pd.read_excel(path)
    missing = [c for c in (image_col, class_col, *bbox_cols) if c not in df.columns]
    if missing:
        raise IngestError(f"labels file is missing columns: {', '.join(missing)}")
    return [{"image": str(r[image_col]), "class": str(r[class_col]),
             "bbox": [r[c] for c in bbox_cols]} for _, r in df.iterrows()]


def ingest(repo, cfg: dict, images: list[tuple[str, bytes]], labels: list[dict], source: str,
           bbox_format: str = "xyxy_px", split: str = "", folder: str | None = None) -> dict:
    """images: [(filename, bytes)]; labels: [{"image": name, "class": str, "bbox": [4 numbers]}]."""
    if bbox_format not in BBOX_FORMATS:
        raise IngestError(f"bbox_format must be one of {', '.join(BBOX_FORMATS)}")
    if not str(source).strip():
        raise IngestError("source name is required")
    if not images:
        raise IngestError("no images given")
    folder = safe_folder(folder or source)
    work = tempfile.mkdtemp(prefix="ingest_")
    recs: dict[str, ImageRecord] = {}
    for filename, data in images:
        name = os.path.basename(filename or "")
        if os.path.splitext(name)[1].lower() not in ALLOWED_EXT:
            raise IngestError(f"unsupported file type: {name!r}")
        if len(data) > MAX_IMAGE_BYTES:
            raise IngestError(f"{name} exceeds {MAX_IMAGE_BYTES // 2**20}MB", 413)
        path = os.path.join(work, name)
        with open(path, "wb") as f:
            f.write(data)
        try:
            with Image.open(path) as im:
                w, h = im.size
        except Exception:
            raise IngestError(f"{name} is not a readable image")
        recs[name] = ImageRecord(sha256_file(path), "", path, source, split, w, h, folder)

    rows = []
    for i, lb in enumerate(labels):
        try:
            rec = recs[os.path.basename(str(lb["image"]))]
            a, b, c, d = map(float, lb["bbox"])
            cls = str(lb["class"]).strip()
            assert cls
        except KeyError as e:
            raise IngestError(f"label {i}: missing field or image not in this upload: {e}")
        except Exception:
            raise IngestError(f"label {i}: needs image, class and 4 numeric bbox values")
        if bbox_format == "xyxy_px":
            box = xyxy_to_yolo(a, b, c, d, rec.img_w, rec.img_h)
        elif bbox_format == "xywh_px":
            box = xywh_to_yolo(a, b, c, d, rec.img_w, rec.img_h)
        else:
            box = (a, b, c, d)
        rows.append(dict(sha256=rec.sha256, source=source, split=rec.split, class_name=cls,
                         x_center=box[0], y_center=box[1], width=box[2], height=box[3],
                         img_w=rec.img_w, img_h=rec.img_h))

    with LOCK:
        ex_ann, ex_imgs = load_existing(repo)
        ann, imgs, new_files = merge(ex_ann, ex_imgs, [(list(recs.values()), rows)], cfg.get("classes"))
        out = os.path.join(work, "dataset")
        write_tables(out, ann, imgs)
        changed = push(repo, out, new_files, f"Ingest from {source}: {len(new_files)} new images")
    return {"new_images": len(new_files), "duplicate_images": len(recs) - len(new_files),
            "boxes_received": len(rows), "total_images": len(imgs), "total_boxes": len(ann),
            "files_committed": changed, "folder": f"images/{folder}/"}
