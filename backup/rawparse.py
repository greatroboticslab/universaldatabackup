"""Read a dataset folder whose exact layout we don't control: a Roboflow "search export", an unzipped download,
a YOLO or COCO folder on your disk, or just a folder of pictures.

Rules:  every image is kept. Labels are attached where they can be found (COCO .json, YOLO .txt). Images without
labels come through as unlabeled. Nothing outside the folder is ever read.
"""
from __future__ import annotations
import json, os
import yaml
from PIL import Image

from .schema import IMG_EXT, ImageRecord, sha256_file, xywh_to_yolo

SPLITS = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}


def _split_of(root: str, path: str) -> str:
    segs = os.path.relpath(path, root).replace(os.sep, "/").lower().split("/")[:-1]
    return next((SPLITS[s] for s in segs if s in SPLITS), "")


def _under(root: str, path: str) -> bool:
    root = os.path.abspath(root)
    try:
        return os.path.commonpath([root, os.path.abspath(path)]) == root
    except ValueError:  # different drives on Windows
        return False


def _names(root: str):
    """Class names from the shallowest data.yaml, if any."""
    found = sorted((p for dp, _, fns in os.walk(root) for f in fns if f in ("data.yaml", "data.yml")
                    for p in [os.path.join(dp, f)]), key=lambda p: p.count(os.sep))
    for p in found:
        try:
            names = (yaml.safe_load(open(p, encoding="utf-8")) or {}).get("names")
        except Exception:
            continue
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if isinstance(names, list):
            return [str(n) for n in names]
    return None


def _yolo_box(parts: list[str]):
    """One YOLO label line -> (class_id, xc, yc, w, h) or None. Accepts boxes (5 values, or 6 with a
    confidence) and polygons (class then x y pairs), which are reduced to their bounding box."""
    if not parts:
        return None
    try:
        cid = int(float(parts[0]))
        vals = [float(x) for x in parts[1:]]
    except ValueError:
        return None
    if len(vals) in (4, 5):
        return (cid, *vals[:4])
    if len(vals) >= 6 and len(vals) % 2 == 0:
        xs, ys = vals[0::2], vals[1::2]
        return (cid, (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys))
    return None


def parse_export_dir(root: str, source: str, grab: str = "images_and_labels"):
    root = os.path.abspath(root)
    files = sorted(os.path.join(dp, f) for dp, _, fns in os.walk(root) for f in fns)
    images = [p for p in files if os.path.splitext(p)[1].lower() in IMG_EXT]
    by_base: dict[str, list[str]] = {}
    for p in images:
        by_base.setdefault(os.path.basename(p), []).append(p)

    recs: dict[str, ImageRecord | None] = {}
    bad = 0

    def rec(path: str):
        nonlocal bad
        if path not in recs:
            try:
                with Image.open(path) as im:
                    w, h = im.size
                recs[path] = ImageRecord(sha256_file(path), "", path, source, _split_of(root, path), w, h,
                                         rel=os.path.relpath(path, root).replace(os.sep, "/"))
            except Exception:
                bad += 1
                recs[path] = None
        return recs[path]

    rows: list[dict] = []

    def add_row(r: ImageRecord, cls: str, xc, yc, w, h):
        rows.append(dict(sha256=r.sha256, source=source, split=r.split, class_name=cls, x_center=xc, y_center=yc,
                         width=w, height=h, img_w=r.img_w, img_h=r.img_h))

    labeled: set[str] = set()
    if grab == "images_and_labels":
        # ---- COCO: any .json with "images" and "annotations"
        for jp in (p for p in files if p.lower().endswith(".json")):
            try:
                d = json.load(open(jp, encoding="utf-8"))
            except Exception:
                continue
            if not (isinstance(d, dict) and isinstance(d.get("images"), list) and isinstance(d.get("annotations"), list)):
                continue
            cats = {c.get("id"): str(c.get("name")) for c in d.get("categories", []) if isinstance(c, dict)}
            entries, path_of = {}, {}
            for im in d["images"]:
                if not (isinstance(im, dict) and im.get("file_name")):
                    continue
                cand = os.path.normpath(os.path.join(os.path.dirname(jp), str(im["file_name"])))
                if not (_under(root, cand) and os.path.isfile(cand)):
                    alts = by_base.get(os.path.basename(str(im["file_name"])), [])
                    same = [a for a in alts if _split_of(root, a) == _split_of(root, jp)] or alts
                    cand = same[0] if same else None
                if cand and rec(cand):
                    entries[im.get("id")], path_of[im.get("id")] = im, cand
                    labeled.add(cand)
            for a in d["annotations"]:
                im, path = entries.get(a.get("image_id")), path_of.get(a.get("image_id"))
                bb = a.get("bbox")
                if not im or not path or not (isinstance(bb, list) and len(bb) == 4):
                    continue
                try:
                    x, y, bw, bh = (float(v) for v in bb)
                    iw, ih = float(im.get("width") or recs[path].img_w), float(im.get("height") or recs[path].img_h)
                except (TypeError, ValueError):
                    continue
                cid = a.get("category_id")
                add_row(recs[path], cats.get(cid, str(cid)), *xywh_to_yolo(x, y, bw, bh, iw, ih))
        # ---- YOLO: a .txt next to the image, or in a parallel labels/ folder
        names = _names(root)
        for p in images:
            if p in labeled:
                continue
            stem = os.path.splitext(p)[0]
            cands = [stem + ".txt"]
            parts = stem.split(os.sep)
            if "images" in parts:
                i = len(parts) - 1 - parts[::-1].index("images")
                cands.insert(0, os.sep.join(parts[:i] + ["labels"] + parts[i + 1:]) + ".txt")
            lbl = next((c for c in cands if os.path.isfile(c) and _under(root, c)), None)
            if not lbl:
                continue
            r = rec(p)
            if not r:
                continue
            for line in open(lbl, encoding="utf-8", errors="replace"):
                box = _yolo_box(line.split())
                if box:
                    cid, xc, yc, w, h = box
                    add_row(r, names[cid] if names and 0 <= cid < len(names) else str(cid), xc, yc, w, h)

    out = [r for r in (rec(p) for p in images) if r]   # every readable image, labeled or not
    if bad:
        print(f"  WARNING: {bad} file(s) with an image extension could not be read and were skipped")
    return out, rows
