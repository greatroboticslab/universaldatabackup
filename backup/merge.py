"""Merge rows/images from all sources (plus the existing backup) into one dataset."""
from __future__ import annotations
import os, posixpath
import pandas as pd
from .schema import COLUMNS, safe_folder

IMG_MANIFEST_COLS = ["image", "sha256", "source", "folder", "split", "img_w", "img_h"]


def _norm_map(class_cfg: dict | None):
    m = {}
    for canon, aliases in (class_cfg or {}).items():
        for a in [canon, *(aliases or [])]:
            m[str(a).strip().lower()] = canon
    return m


def merge(existing_ann: pd.DataFrame | None, existing_imgs: pd.DataFrame | None,
          fetched: list[tuple[list, list]], class_cfg: dict | None = None):
    """Returns (annotations_df, images_df, new_files{repo_path: local_path}).

    Every source keeps its own folder: images/<folder>/<name>. Duplicates are removed
    *within* a folder (same bytes = one file); the same image arriving from two different
    sources is stored in both folders, so each source stays a self-contained backup.
    """
    cmap = _norm_map(class_cfg)
    ann = existing_ann.copy() if existing_ann is not None else pd.DataFrame(columns=COLUMNS)
    imgs = existing_imgs.copy() if existing_imgs is not None else pd.DataFrame(columns=IMG_MANIFEST_COLS)
    imgs = imgs.drop(columns=["has_labels"], errors="ignore")  # derived column, recomputed on write
    if "folder" not in imgs.columns:  # backup written by an older version
        imgs["folder"] = imgs["source"].map(safe_folder) if len(imgs) else []
    imgs = imgs[IMG_MANIFEST_COLS]
    known = {(f, s): p for f, s, p in zip(imgs["folder"], imgs["sha256"], imgs["image"])}
    used_paths = set(imgs["image"])
    new_files: dict[str, str] = {}
    new_rows = []

    for images, rows in fetched:
        if not images:
            continue
        folder = safe_folder(images[0].folder or images[0].source)
        for rec in images:
            if (folder, rec.sha256) in known:
                continue
            name = rec.rel or os.path.basename(rec.local_path)
            rp = f"images/{folder}/{name}"
            if rp in used_paths:  # same path, different content
                d, b = posixpath.split(name)
                rp = f"images/{folder}/" + (d + "/" if d else "") + f"{rec.sha256[:8]}_{b}"
            used_paths.add(rp)
            known[(folder, rec.sha256)] = rp
            new_files[rp] = rec.local_path
            imgs.loc[len(imgs)] = [rp, rec.sha256, rec.source, folder, rec.split, rec.img_w, rec.img_h]
        for r in rows:
            r = dict(r)
            r.pop("_orig_name", None)
            r["image"] = known[(folder, r["sha256"])]
            r["class_name"] = cmap.get(str(r["class_name"]).strip().lower(), str(r["class_name"]).strip())
            new_rows.append(r)

    if new_rows:
        ann = pd.concat([ann, pd.DataFrame(new_rows)], ignore_index=True) if len(ann) else pd.DataFrame(new_rows)
    ann = ann[COLUMNS]
    key = ann.assign(_x=ann.x_center.round(4), _y=ann.y_center.round(4),
                     _w=ann.width.round(4), _h=ann.height.round(4))
    ann = ann[~key.duplicated(subset=["image", "class_name", "_x", "_y", "_w", "_h"])]
    ann = ann.sort_values(["image", "class_name", "x_center", "y_center"]).reset_index(drop=True)
    imgs = imgs.drop_duplicates("image").sort_values("image").reset_index(drop=True)
    return ann, imgs, new_files


def write_tables(out_dir: str, ann: pd.DataFrame, imgs: pd.DataFrame):
    os.makedirs(out_dir, exist_ok=True)
    imgs = imgs.assign(has_labels=imgs.image.isin(set(ann.image)))  # False = raw image, no labels yet
    ann.to_csv(os.path.join(out_dir, "annotations.csv"), index=False)
    imgs.to_csv(os.path.join(out_dir, "images.csv"), index=False)
    with pd.ExcelWriter(os.path.join(out_dir, "annotations.xlsx")) as xw:
        ann.to_excel(xw, sheet_name="annotations", index=False)
        imgs.to_excel(xw, sheet_name="images", index=False)
        ann.groupby("class_name").size().rename("boxes").reset_index().to_excel(xw, sheet_name="class_counts", index=False)
    # YOLO-format class list (index = row order), handy for training from the backup
    with open(os.path.join(out_dir, "classes.txt"), "w") as f:
        f.write("\n".join(sorted(ann.class_name.unique())) + "\n")
