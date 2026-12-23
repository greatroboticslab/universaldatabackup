# Image data backup

Pulls image datasets from **Roboflow** (YOLO labels) and **other GitHub repos** (images + Excel/CSV
label sheets), merges them into one deduplicated dataset, and uploads it to a **backup GitHub repo**
through the GitHub API.

## What lands in the backup repo
| File | Contents |
|---|---|
| `images/<source folder>/<name>` | the images, **one folder per source/project** (identical files within a source are stored once; a name clash gets a short hash prefix) |
| `annotations.csv` / `annotations.xlsx` | combined spreadsheet: one row per box (`image, sha256, source, split, class_name, x_center, y_center, width, height, img_w, img_h`), YOLO-normalised |
| `images.csv` | image manifest (path, source, folder, split, size, `has_labels`) |
| `classes.txt` | sorted class list |

Spreadsheet boxes (pixels) are converted to YOLO-normalised; to get YOLO label files back, group
`annotations.csv` by `image` and write `class_index xc yc w h` lines using `classes.txt`.

## Desktop app (GUI)
Open it with `python gui.py` (or Run on `gui.py` in your editor; `python -m backup.gui` also works)
(optionally `--config path/to/config.yaml`; by default `config.yaml` in the folder you start it from). Four tabs:
- **Settings & sources**: backup repo + token, default grab mode, class aliases, and add/edit/remove sources
  (Roboflow projects; GitHub repos with spreadsheet + images-folder pointers, box format and column names).
- **Run backup**: pick images-only or images-and-labels, optional dry run, live log.
- **Upload by hand**: choose images (and an optional `.csv`/`.xlsx`/`.json` labels file) and send them to the backup.
- **Browse backup**: per-folder / per-class counts and the list of images that still have no labels, read from the
  backup repo or from a local dry-run `preview` folder.

The app writes the same `config.yaml` the command line reads, and keeps API keys and tokens in a hidden local folder
`.secrets/` next to it (never inside `config.yaml`, never uploaded to git); the command line reads them from there automatically. So whatever you set up in the
GUI also runs headless: `python main.py` (or `python -m backup.cli run`). In GitHub Actions use repository secrets (environment variables) instead.
Tkinter ships with Python on Windows and macOS; on Debian/Ubuntu install it with `sudo apt install python3-tk`.

## Screenshots

These are real screens from the app running on a small demo set (a YOLO-labelled folder and a folder of unlabeled
photos, both added as `local` sources). Retake them after a visual change with the demo steps in `docs/README-screenshots.txt`.

**Settings & sources.** The backup repo, your sources (each into its own folder) and the class-name merge list.
With no backup repo set, a normal run saves to `backup/` instead.

![Settings and sources](docs/images/settings.png)

**Adding a source.** One dialog per source type: a GitHub link, a Roboflow project (version export or every original
image, optionally including Unassigned / Annotating images), or folders and files on this computer.

| GitHub link | Roboflow, original images | Local folders and files |
|---|---|---|
| ![GitHub source](docs/images/dialog-github.png) | ![Roboflow source](docs/images/dialog-roboflow.png) | ![Local source](docs/images/dialog-local.png) |

**Run backup.** Choose sources (or none for all), dry run, or download only. The log is the same text the command line prints.

![Run backup tab](docs/images/run.png)

**The same run from the command line** (`python main.py`), and what it leaves in `backup/`:

![Terminal run](docs/images/terminal-run.png)

**Browse backup.** Totals per source folder and class, and the images that have no labels. From a GitHub backup repo or a
local folder. The bar at the bottom exports the backup (or the selected folders) to this computer.

![Browse backup tab](docs/images/browse.png)

**Upload by hand.** Add images and an optional label file to a source folder without running a backup.

![Upload by hand tab](docs/images/upload.png)

## Setup
1. `pip install -r requirements.txt`
2. `cp config.example.yaml config.yaml` and fill in sources.
3. Export secrets: `BACKUP_GH_TOKEN` (fine-grained token, Contents read/write on the backup repo),
   `ROBOFLOW_API_KEY`, and `SOURCE_GH_TOKEN` if a source repo is private.

## Grabbing from GitHub: paste a link
Add a GitHub source and paste one or more links, one per line (`urls:` in `config.yaml`). A link can be:

| Link | Grabs |
|---|---|
| `https://github.com/owner/repo` (or just `owner/repo`) | every image in the repo |
| `https://github.com/owner/repo/tree/main/images/batch1` | every image in that folder, including sub-folders |
| `https://github.com/owner/repo/blob/main/photos/cover.png` (or a `raw.githubusercontent.com` link) | that one image |

Folder structure below the linked folder is kept (`cats/001.jpg` stays `cats/001.jpg`), so class folders survive.
Add a token for private repos. A branch whose name contains a `/` can't be read from a link; put it in the Branch field.
GitHub is asked for one archive of the repo per run, so grabbing a small folder from a huge repo still downloads the whole
repo archive first (only the images you asked for are kept).

**Labels are optional and can come later.** With links only, just the images are grabbed. When you are ready to read labels
from spreadsheets, open the same source, tick "Also read labels from spreadsheets" and add pointers, one per line, relative to
the repo root: `spreadsheet path | images folder | Excel tab (optional)`. The labels attach to the images you already backed up
and nothing is stored twice. Per-pointer `sheet`, `bbox_format` and `columns` can override the source-level defaults, and a
wrong path stops that source with a clear message naming the pointer. (A source with only `repo:` + pointers and no link
still works, as does the older `spreadsheets:` + `images_dir:` form.)

## Images only vs images + labels
Setting `grab` chooses what gets pulled:
- `images`: raw images only. Labels and spreadsheets are not read; for GitHub sources every image behind the links (or
  in the pointed `images` folders) is taken, not just the ones a spreadsheet lists. A source with links but no spreadsheet
  pointers always grabs images only.
- `images_and_labels` (default): images and labels, merged into the combined spreadsheet.

Set it top-level in `config.yaml`, override per source, or override everything for one run with
`--grab images` (CLI) or `POST /sync?grab=images` (API). Precedence: flag/API > source > top-level.
Raw images are listed in `images.csv` with `has_labels = False`. If you later switch that source to
`images_and_labels`, the labels attach to the images already stored and nothing is re-uploaded.

## No backup repo? It saves to `backup/`

If the backup repo or its token is not set, a normal run (the **Run backup** button, or `python main.py`) does not
stop with an error: it downloads every source into its own folder under `backup/` instead (`backup/<source>/images/...`
plus that source's tables), and uploads nothing. Set the repo and token later to start uploading. In the app the
folder is the one in the "Download only" box (default `backup`). Note `backup/` is also where this tool's code lives,
so give each source a name that is not a Python file name (e.g. not `config` or `cli`), or pick another folder there.

## Download only (save to your computer, push by hand)
Fetches your sources and saves each one into its own folder instead of uploading. No backup-repo token is needed.

    python main.py --export ./export                       # every source
    python main.py --export ./export --only lab-repo       # just the ones you name

or in the app: Run backup tab -> tick **Download only**, pick the sources and a folder, press **Download**, then **Open folder**.

    export/
      lab/                     one folder per source (the source's `folder:` setting, default its name)
        images/                the images
        annotations.csv|xlsx   that source's labels (YOLO-normalised boxes)
        images.csv             image list, with a has_labels column
        classes.txt
      roboflow-main/ ...
      HOW_TO_PUSH.txt          the git commands to push a folder to GitHub

Each folder is self-contained, so it can be its own GitHub repo (`cd lab`, `git init -b main`, `git add .`, `git commit`,
`git remote add origin <url>`, `git push -u origin main`). Notes: GitHub rejects files over 100 MB (the export warns about
anything over 95 MB); the website's drag-and-drop upload only handles about 100 files at a time, so use git for real datasets;
files with identical contents inside one folder are saved once, and the export tells you how many it skipped;
running it again overwrites same-named files but never deletes anything.
`--grab images` saves raw images only; `--only` also works for normal backup runs.

## Roboflow: every original image (not just a version export)

```yaml
- name: my-roboflow-all
  type: roboflow
  mode: original          # instead of "version: 3"
  workspace: my-ws
  project: my-project
  api_key: ${ROBOFLOW_API_KEY_MY_ROBOFLOW_ALL}
  query: ""               # optional Roboflow search (RoboQL, e.g. tag:new); blank = everything. "*" is NOT valid
  include_unassigned: true   # optional: also fetch images still in Unassigned / Annotating (not in the Dataset yet)
```

Roboflow's export only covers what is in the project's **Dataset**. `include_unassigned: true` also lists the project's
images through the image-search API, takes those that are not in the Dataset and downloads them as unlabeled images
(folder `unassigned/`). Not verified against the live service: it relies on the search endpoint returning staged images
and a download `url` per image. The log shows "project has N images; X in the Dataset, Y unassigned/annotating" so you can
compare with the numbers on Roboflow.

This asks Roboflow to export the raw images in your project (your own account only), including images that
have no labels yet. The export is requested as COCO (it describes itself), then read with a tolerant parser.
Roboflow does not document the exact zip layout, so **this mode has not been tried against the live service**;
if a download looks wrong, run it with `--only my-roboflow-all` and tell me what the zip looks like.
In the app: Source type `roboflow` -> Download `original`.

## Local folders and files

```yaml
- name: unlabeled-photos
  type: local
  paths:                       # folders and/or single image files
    - 'C:\Users\me\Pictures\batch1'   # single quotes keep Windows backslashes safe
    - /home/me/more/photo.jpg
```

Folders are scanned recursively (sub-folders are kept). Labels are picked up automatically from YOLO `.txt`
files (beside the image or in a parallel `labels/` folder, with `data.yaml` names) or COCO `.json` files;
images with no labels are still backed up. Local sources are only read, never changed. Spreadsheet labels
(`datasets:` pointers, with absolute paths) also work for local sources in `config.yaml`; the app only edits
folders/files. In the app: Source type `local` -> Add folder... / Add files...

## Export the backup repo to your computer

Copy what is in the backup repo (images + tables) to a local folder or one `.zip`:

```
python main.py --export-backup ./backup-copy                       # same layout as the repo
python main.py --export-backup ./by-source --layout per-source     # one self-contained folder per source
python main.py --export-backup ./by-source --folders lab field     # only some source folders
python main.py --export-backup ./backup.zip --zip
```

`per-source` writes `<folder>/images/...` plus tables for each source, ready to push as separate repos
(see `HOW_TO_PUSH.txt` in the output). In the app: Browse backup tab -> select rows in "By source folder"
(or none for everything) -> layout -> Export.... It downloads the whole backup repo archive first, so a
very large repo takes a while. Needs the backup repo + token in your settings.

## Keys and tokens
- **Where they live (two separate places):**
  1. `config.yaml` = all the settings (sources, folder names, paths). It only has `${NAME}` placeholders where a key goes, so it is safe to share.
  2. `.secrets/api_keys.env` = the key/token values, in a hidden folder (hidden attribute on Windows) next to `config.yaml`.
     The folder contains its own `.gitignore` (`*`) and the repo's `.gitignore` lists `.secrets/`, so git will not upload it.
     Also in there: `dates.json` (key names + dates only, for the rotation reminder).
  Lookup when running: real environment variables first, then `.secrets/api_keys.env`.
  Files from older versions (`secrets.env`, `secrets.dates.json`) are moved into `.secrets/` automatically.
  It is plain text, protected only by your user account (chmod 600 on Linux/macOS), so don't copy the folder around, zip it or sync it.
- **Backup-repo token:** the **Create token on GitHub…** button opens GitHub's page and lists the settings to pick
  (fine-grained token, only the backup repo, Contents read/write, 90-day expiry).
- **Upload-API key:** **Generate** makes a random 256-bit key and saves it as `BACKUP_API_KEY` in `.secrets/api_keys.env` for `server.py`;
  **Copy** puts it on the clipboard for the apps that call the API. Use a different key from your GitHub token.
- **Rotation reminder:** the app records the date each secret was set (names and dates only, in `.secrets/dates.json`, never the
  values) and warns, in the Settings tab and at the start of `main.py`, once one is 90 days old.
- Errors and logs mask keys/tokens. If one is ever pasted or committed somewhere public, revoke it and make a new one.

## The three entry points
| File | What it does |
|---|---|
| `main.py` | headless backup run: `python main.py [--dry-run] [--grab images] [--only NAME...]`, or `--export DIR` to download only (also what the Actions workflow uses) |
| `gui.py` | the desktop app |
| `server.py` | the upload API for other apps |
All three read the same `config.yaml` + `.secrets/api_keys.env`. You can run the GUI and the server at the same time, but let only one
of them write to the backup repo at a time: the processes do not coordinate, and if two commit simultaneously one of them
fails with a "not a fast forward" error (nothing is lost; just run it again).

## Run
- Preview locally, no upload: `python main.py --dry-run`
- Real run: `python main.py`
- Scheduled / manual in GitHub: put this project in a repo, add the three secrets, commit a
  `config.yaml` (it holds only `${ENV}` placeholders, no secrets) and use `.github/workflows/backup.yml`
  (weekly + "Run workflow" button).

Runs are incremental: the existing `annotations.csv`/`images.csv` are read from the backup repo,
new data is merged in, and only changed files are uploaded (matched by git blob SHA).
Failure of one source is logged and skipped; the others still merge.

## API for other apps (push data in)
Run `python server.py` after setting `BACKUP_API_KEY` to a long random secret, either as an environment variable or as a
`BACKUP_API_KEY=...` line in `.secrets/api_keys.env` (it refuses to start without one). It listens on this computer only
(`127.0.0.1:8000`); add `--host 0.0.0.0` to accept other machines. Interactive docs are at `/docs`. Put it behind HTTPS (reverse proxy or
a host such as Render/Fly/a VPS) before exposing it, since the key travels in a header.

```bash
curl -X POST http://HOST:8000/ingest -H "X-API-Key: $KEY" \
  -F source=my-phone-app -F bbox_format=xyxy_px \
  -F 'labels=[{"image":"a.jpg","class":"cat","bbox":[10,5,50,25]}]' \
  -F images=@a.jpg -F images=@b.jpg
```
- `POST /ingest`: images + labels are validated, deduped against the backup, merged and committed.
- `POST /sync`: re-pulls Roboflow and the configured repos now.
- `GET /health`: no key needed.
Requests are processed one at a time so concurrent uploads cannot overwrite each other's commits.
Images are capped at 25 MB each.

## Limits / notes
- Plain git, as chosen: files >95 MB are skipped, and the repo gets heavy past a few GB. Switching to
  Git LFS or release archives later would only change `publish.py`.
- Segmentation polygons in YOLO labels are ignored (boxes only).
- Each source is its own self-contained backup folder, so the same picture arriving from two sources is stored in both
  folders (labels are kept separately per source).
- Tests: `python -m pytest tests` (GUI tests need Tkinter and a display; headless: `xvfb-run -a python -m pytest tests`)
