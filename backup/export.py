"""Download-only mode: fetch sources and save each one into its own local folder, ready to push by hand.

    <out>/<folder>/images/<name>      the images
    <out>/<folder>/annotations.csv    that source's labels (also .xlsx), YOLO-normalised boxes
    <out>/<folder>/images.csv         image list (has_labels column)
    <out>/<folder>/classes.txt
    <out>/HOW_TO_PUSH.txt             git commands for pushing a folder to GitHub

Nothing is uploaded, and no backup-repo token is needed.
"""
from __future__ import annotations

if __package__ in (None, ""):
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    __package__ = "backup"
import os, shutil, tempfile, zipfile

import pandas as pd

from .cli import fetch_sources
from .config import only_chosen, problems
from .merge import merge, write_tables
from .publish import MAX_FILE
from .schema import safe_folder
from .sources import _download_zipball

PUSH_HELP = """Each folder here holds one source and can be pushed to GitHub by itself.

With git (recommended). Make an empty repo on GitHub first, then, in a terminal:

    cd <folder>
    git init -b main
    git add .
    git commit -m "Add data"
    git remote add origin https://github.com/<you>/<repo>.git
    git push -u origin main

Good to know
  - GitHub rejects any single file over 100 MB, and repos get slow beyond a few GB (consider Git LFS).
  - Dragging files onto the GitHub website works for small sets only: about 100 files per upload,
    25 MB per file. Use git for anything bigger.
  - Folders in this export: {folders}
  - Running the export again overwrites files with the same names; files you deleted from a source stay here
    until you delete them.
"""


def _human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def export(cfg: dict, out_dir: str, grab: str | None = None, only: list[str] | None = None) -> dict:
    """Returns {folder: {"path", "images", "boxes", "bytes", "too_big": [...], "duplicates_skipped"}}."""
    issues = problems(only_chosen(cfg, only), need_backup_repo=False)
    if issues:
        raise SystemExit("Config problems:\n  - " + "\n  - ".join(issues))
    work = tempfile.mkdtemp(prefix="export_")
    fetched = fetch_sources(cfg, work, grab, only)
    if not fetched:
        raise SystemExit("no sources fetched successfully; nothing to save")

    groups: dict[str, list] = {}  # sources that share a folder name are saved together
    for folder, images, rows in fetched:
        groups.setdefault(folder, []).append((images, rows))

    os.makedirs(out_dir, exist_ok=True)
    result = {}
    for folder, parts in groups.items():
        ann, imgs, new_files = merge(None, None, parts, cfg.get("classes"))
        dest = os.path.join(out_dir, folder)
        prefix = f"images/{folder}/"
        strip = lambda p: "images/" + p[len(prefix):] if p.startswith(prefix) else p
        total, too_big = 0, []
        for rp, local in new_files.items():
            rel = strip(rp)
            target = os.path.join(dest, *rel.split("/"))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(local, target)
            size = os.path.getsize(target)
            total += size
            if size > MAX_FILE:
                too_big.append(rel)
        ann["image"] = ann["image"].map(strip)
        imgs["image"] = imgs["image"].map(strip)
        write_tables(dest, ann, imgs)
        dupes = sum(len(images) for images, _ in parts) - len(imgs)
        result[folder] = {"path": dest, "images": len(imgs), "boxes": len(ann), "bytes": total,
                          "too_big": too_big, "duplicates_skipped": dupes}
        print(f"saved {folder}/: {len(imgs)} images, {len(ann)} boxes, {_human(total)}")
        if dupes:
            print(f"  note: {dupes} file(s) skipped because another file in this folder has identical contents")
        for rel in too_big:
            print(f"  WARNING: {rel} is over 95 MB; GitHub will refuse to push it")

    with open(os.path.join(out_dir, "HOW_TO_PUSH.txt"), "w", encoding="utf-8") as f:
        folders = sorted(d for d in os.listdir(out_dir) if os.path.isdir(os.path.join(out_dir, d)))
        f.write(PUSH_HELP.format(folders=", ".join(folders)))
    print(f"done -> {os.path.abspath(out_dir)}  (see HOW_TO_PUSH.txt there)")
    return result


LAYOUTS = ("mirror", "per-source")


def _safe_join(dest: str, rel: str) -> str:
    """dest/rel, refusing anything that would land outside dest (the table comes from a remote repo)."""
    target = os.path.abspath(os.path.join(dest, *rel.split("/")))
    base = os.path.abspath(dest)
    if os.path.commonpath([base, target]) != base:
        raise ValueError(f"unsafe path in backup tables: {rel}")
    return target


def export_backup(cfg: dict, out: str, folders: list[str] | None = None, layout: str = "mirror",
                  as_zip: bool = False) -> dict:
    """Download the backup repo and save it on this computer.

    layout "mirror":     the same layout as the repo (images/<folder>/..., annotations.csv, images.csv, ...)
    layout "per-source": one self-contained folder per source, like the download-only export
    folders:             only these source folders (names as in the repo's images/ folder); None = all
    as_zip:              `out` is the .zip file to create instead of a folder
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}")
    br = cfg.get("backup_repo") or {}
    if not (br.get("repo") and br.get("token")):
        raise SystemExit("Set the backup repo and its token first (Settings tab, or backup_repo in config.yaml).")
    work = tempfile.mkdtemp(prefix="exportbk_")
    zp = os.path.join(work, "backup.zip")
    print(f"downloading {br['repo']} ...")
    try:
        _download_zipball(br["repo"], br.get("branch", "main"), br["token"], zp)
    except RuntimeError as e:
        raise SystemExit(str(e))

    z = zipfile.ZipFile(zp)
    members = {i.filename for i in z.infolist() if not i.is_dir()}
    top = z.namelist()[0].split("/")[0] + "/"
    if top + "annotations.csv" not in members or top + "images.csv" not in members:
        raise SystemExit("The backup repo has no data yet (no annotations.csv / images.csv). Run a backup first.")
    ann = pd.read_csv(z.open(top + "annotations.csv"))
    imgs = pd.read_csv(z.open(top + "images.csv"))
    if "folder" not in imgs.columns:   # a backup written by an older version
        imgs["folder"] = imgs["source"].map(safe_folder)
    available = sorted(imgs["folder"].unique())
    wanted = list(folders) if folders else available
    unknown = [f for f in wanted if f not in available]
    if unknown:
        raise SystemExit(f"unknown folder(s): {', '.join(unknown)}. In the backup: {', '.join(available)}")

    stage = os.path.join(work, "tree") if as_zip else out
    os.makedirs(stage, exist_ok=True)
    result, missing = {}, 0
    for folder in wanted:
        sub = imgs[imgs["folder"] == folder].copy()
        a = ann[ann["image"].isin(set(sub["image"]))].copy()
        prefix = f"images/{folder}/"
        if layout == "per-source":
            dest = os.path.join(stage, safe_folder(folder))
            rename = lambda p, prefix=prefix: "images/" + p[len(prefix):] if p.startswith(prefix) else p
        else:
            dest, rename = stage, (lambda p: p)
        total = 0
        for path in sub["image"]:
            if top + path not in members:
                missing += 1
                continue
            target = _safe_join(dest, rename(path))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with z.open(top + path) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            total += os.path.getsize(target)
        result[folder] = {"images": len(sub), "boxes": len(a), "bytes": total}
        print(f"exported {folder}/: {len(sub)} images, {len(a)} boxes, {_human(total)}")
        if layout == "per-source":
            sub["image"], a["image"] = sub["image"].map(rename), a["image"].map(rename)
            write_tables(dest, a, sub.drop(columns=["has_labels"], errors="ignore"))
    if layout == "mirror":
        keep = imgs[imgs["folder"].isin(wanted)].drop(columns=["has_labels"], errors="ignore")
        write_tables(stage, ann[ann["image"].isin(set(keep["image"]))], keep)
    else:
        folders_here = ", ".join(sorted(os.listdir(stage)))
        with open(os.path.join(stage, "HOW_TO_PUSH.txt"), "w", encoding="utf-8") as f:
            f.write(PUSH_HELP.format(folders=folders_here))
    if missing:
        print(f"  WARNING: {missing} image(s) listed in the backup tables were not found in the repo and were skipped")
    if as_zip:
        base = out[:-4] if out.lower().endswith(".zip") else out
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        out = shutil.make_archive(base, "zip", stage)
    print(f"done -> {os.path.abspath(out)}")
    return {"path": os.path.abspath(out), "folders": result, "missing": missing}


if __name__ == "__main__":
    from .cli import main
    main()
