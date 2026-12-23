"""Command line entry point:  python -m backup.cli run --config config.yaml [--dry-run]"""
from __future__ import annotations

if __package__ in (None, ""):  # started as a plain script, e.g. VS Code "Run Python File" or double-click
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    __package__ = "backup"
import argparse, io, os, tempfile
import pandas as pd
from .config import load_config, only_chosen, problems, redact
from .sources import FETCHERS
from .merge import merge, write_tables, IMG_MANIFEST_COLS
from .publish import GitHubRepo
from .schema import safe_folder


TABLES = ("annotations.csv", "images.csv", "annotations.xlsx", "classes.txt")


def load_existing(repo):
    """Current merged tables from the backup repo, or (None, None) if it is empty."""
    a, i = repo.read_file("annotations.csv"), repo.read_file("images.csv")
    if a and i:
        return pd.read_csv(io.BytesIO(a)), pd.read_csv(io.BytesIO(i))
    return None, None


def push(repo, out: str, new_files: dict, message: str) -> int:
    files = dict(new_files)
    for fn in TABLES:
        files[fn] = os.path.join(out, fn)
    return repo.upload(files, message)


GRAB_MODES = ("images", "images_and_labels")


def resolve_grab(src: dict, cfg: dict, override: str | None) -> str:
    """Precedence: command-line/API override > per-source `grab` > top-level `grab` > images_and_labels."""
    mode = override or src.get("grab") or cfg.get("grab") or "images_and_labels"
    if mode not in GRAB_MODES:
        raise ValueError(f"grab must be one of {GRAB_MODES}, got {mode!r}")
    return mode


def fetch_sources(cfg: dict, work: str, grab: str | None = None, only: list[str] | None = None):
    """Fetch every (or only the named) source. Returns [(folder, images, rows)].
    One broken source is reported and skipped; it does not stop the others."""
    names = [s["name"] for s in cfg["sources"]]
    unknown = [n for n in (only or []) if n not in names]
    if unknown:
        raise SystemExit(f"unknown source(s): {', '.join(unknown)}. Available: {', '.join(names)}")
    out = []
    for src in cfg["sources"]:
        if only and src["name"] not in only:
            continue
        mode = resolve_grab(src, cfg, grab)
        folder = safe_folder(src.get("folder") or src["name"])
        print(f"fetching {src['name']} ({src['type']}, grab={mode}) ...")
        try:
            images, rows = FETCHERS[src["type"]](src, work, mode)
        except Exception as e:  # one broken source must not stop the others
            print(f"  FAILED: {redact(e, cfg)}")
            continue
        for rec in images:
            rec.folder = folder
        print(f"  {len(images)} images, {len(rows)} boxes")
        out.append((folder, images, rows))
    return out


def run(cfg: dict, dry_run: bool = False, out_dir: str | None = None, grab: str | None = None,
        only: list[str] | None = None):
    issues = problems(only_chosen(cfg, only), need_backup_repo=not dry_run)
    if issues:
        raise SystemExit("Config problems:\n  - " + "\n  - ".join(issues))
    work = tempfile.mkdtemp(prefix="backup_")
    out = out_dir or os.path.join(work, "dataset")
    target = cfg["backup_repo"]
    repo = None if dry_run else GitHubRepo(target["repo"], target["token"], target.get("branch", "main"))

    existing_ann = existing_imgs = None
    if repo:  # pull the current merged tables so the run is incremental
        existing_ann, existing_imgs = load_existing(repo)
        if existing_ann is not None:
            print(f"existing backup: {len(existing_imgs)} images, {len(existing_ann)} boxes")

    fetched = [(images, rows) for _, images, rows in fetch_sources(cfg, work, grab, only)]
    if not fetched:
        raise SystemExit("no sources fetched successfully; nothing to do")

    ann, imgs, new_files = merge(existing_ann, existing_imgs, fetched, cfg.get("classes"))
    write_tables(out, ann, imgs)
    print(f"merged: {len(imgs)} images ({len(new_files)} new), {len(ann)} boxes, "
          f"{ann.class_name.nunique()} classes -> {out}")

    if dry_run:
        print("dry run: nothing uploaded")
        return out
    n = push(repo, out, new_files, "Automated data backup merge")
    print(f"uploaded {n} changed files to {target['repo']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default="config.yaml")
    r.add_argument("--dry-run", action="store_true", help="fetch+merge locally, no upload")
    r.add_argument("--grab", choices=GRAB_MODES,
                   help="override every source: 'images' = raw images only, 'images_and_labels' = both")
    r.add_argument("--out", help="keep merged tables in this directory")
    r.add_argument("--only", nargs="+", metavar="NAME", help="only these sources")
    e = sub.add_parser("export", help="download sources into one local folder each; nothing is uploaded")
    e.add_argument("out", help="folder to create the per-source folders in")
    e.add_argument("--config", default="config.yaml")
    e.add_argument("--grab", choices=GRAB_MODES)
    e.add_argument("--only", nargs="+", metavar="NAME", help="only these sources")
    b = sub.add_parser("export-backup", help="save the backup repo on this computer (folder or .zip)")
    b.add_argument("out", help="folder to create (or the .zip file with --zip)")
    b.add_argument("--config", default="config.yaml")
    b.add_argument("--folders", nargs="+", metavar="NAME", help="only these source folders")
    b.add_argument("--layout", choices=("mirror", "per-source"), default="mirror")
    b.add_argument("--zip", action="store_true", help="write one .zip file instead of a folder")
    args = ap.parse_args()
    if args.cmd == "export-backup":
        from .export import export_backup
        export_backup(load_config(args.config), args.out, args.folders, args.layout, args.zip)
    elif args.cmd == "export":
        from .export import export
        export(load_config(args.config), args.out, args.grab, args.only)
    else:
        run(load_config(args.config), args.dry_run, args.out, args.grab, args.only)


if __name__ == "__main__":
    main()
