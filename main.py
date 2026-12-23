"""Headless backup: no window, no server. Good for the command line, Task Scheduler / cron, GitHub Actions.

    python main.py                       # real run using ./config.yaml (no backup repo set -> saves to ./backup)
    python main.py --dry-run             # merge locally into ./preview, upload nothing
    python main.py --grab images         # raw images only, for this run
    python main.py --export ./export     # download only: one folder per source, nothing uploaded
    python main.py --export ./export --only lab-repo roboflow-main
    python main.py --export-backup ./my-backup-copy                    # copy of the backup repo (same layout)
    python main.py --export-backup ./by-source --layout per-source --folders lab field
    python main.py --export-backup ./backup.zip --zip
    python main.py --config other.yaml
"""
import argparse
import os

from backup.cli import GRAB_MODES, run
from backup.config import has_backup_repo, load_config, read_secrets
from backup.settings import stale_secrets


def main():
    ap = argparse.ArgumentParser(description="Headless image data backup")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="fetch + merge locally, upload nothing")
    ap.add_argument("--grab", choices=GRAB_MODES,
                    help="override every source: 'images' = raw images only, 'images_and_labels' = both")
    ap.add_argument("--out", help="folder for the merged tables (default: ./preview on a dry run)")
    ap.add_argument("--export", metavar="DIR",
                    help="download only: save each source into its own folder under DIR; nothing is uploaded")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="only these sources (names from your settings)")
    ap.add_argument("--export-backup", metavar="DIR",
                    help="save the backup repo on this computer (with --zip, DIR is the .zip file to create)")
    ap.add_argument("--folders", nargs="+", metavar="NAME", help="with --export-backup: only these source folders")
    ap.add_argument("--layout", choices=("mirror", "per-source"), default="mirror",
                    help="with --export-backup: 'mirror' = same layout as the repo, 'per-source' = one folder per source")
    ap.add_argument("--zip", action="store_true", help="with --export-backup: write a single .zip file")
    a = ap.parse_args()
    if not os.path.exists(a.config):
        raise SystemExit(f"{a.config} not found. Open the desktop app (python gui.py) to create it, "
                         "or copy config.example.yaml to config.yaml.")
    out = a.out or ("preview" if a.dry_run else None)
    cfg = load_config(a.config)
    if a.export_backup:
        from backup.export import export_backup
        export_backup(cfg, a.export_backup, a.folders, a.layout, a.zip)
        return
    if a.export:
        from backup.export import export
        export(cfg, a.export, a.grab, a.only)
        return
    if not (a.dry_run or has_backup_repo(cfg)):
        print("No backup repo set, so saving to ./backup instead (one folder per source).")
        from backup.export import export
        export(cfg, "backup", a.grab, a.only)
        return
    for var, age in stale_secrets(a.config, read_secrets(a.config)):
        print(f"Reminder: {var} is {age} days old. Consider creating a new one and replacing it.")
    run(cfg, a.dry_run, out, a.grab, a.only)


if __name__ == "__main__":
    main()
