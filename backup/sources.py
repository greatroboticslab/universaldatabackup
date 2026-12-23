"""Fetchers. Each returns (images: list[ImageRecord], rows: list[dict], class_names_seen)."""
from __future__ import annotations
import glob, io, os, shutil, time, zipfile
from urllib.parse import urlsplit
import pandas as pd
import requests
import yaml
from PIL import Image

from .github_url import parse_github_url
from .rawparse import parse_export_dir
from .schema import IMG_EXT, ImageRecord, safe_folder, sha256_file, xyxy_to_yolo, xywh_to_yolo



def _extract_zip_bytes(content: bytes, dest: str):
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        for m in z.namelist():  # guard against zip-slip
            if os.path.commonpath([os.path.abspath(dest), os.path.abspath(os.path.join(dest, m))]) != os.path.abspath(dest):
                raise ValueError(f"unsafe path in archive: {m}")
        z.extractall(dest)


# ---------------------------------------------------------------- Roboflow (YOLO)
_sleep = time.sleep  # replaced in tests
EXPORT_WAIT_SECONDS = 5
EXPORT_MAX_WAITS = 60   # about 5 minutes


def _roboflow_export_link(cfg: dict) -> str:
    """Ask Roboflow for the dataset export. A big export is built on demand: the API answers
    202 (not ready yet) with a progress value, and the request has to be repeated until it has a link."""
    fmt = cfg.get("format", "yolov8")
    url = f"https://api.roboflow.com/{cfg['workspace']}/{cfg['project']}/{cfg['version']}/{fmt}"
    for attempt in range(EXPORT_MAX_WAITS):
        r = requests.get(url, params={"api_key": cfg["api_key"]}, timeout=60)
        try:
            r.raise_for_status()
        except requests.HTTPError:
            code = getattr(r, "status_code", "error")
            hint = {401: "the API key was rejected", 403: "the API key has no access to this project",
                    404: "workspace, project or version not found; check the names and the version number"
                    }.get(code, "request failed")
            raise RuntimeError(f"Roboflow {code} for {cfg['workspace']}/{cfg['project']} v{cfg['version']}: {hint}") from None
        data = r.json()
        link = (data.get("export") or {}).get("link")
        if link:
            return link
        progress = data.get("progress")
        print(f"  Roboflow is preparing the export{f' ({float(progress):.0%})' if progress is not None else ''} ...")
        _sleep(EXPORT_WAIT_SECONDS)
    raise RuntimeError("Roboflow did not finish preparing the export in time; try again in a few minutes")


ORIGINAL_MAX_WAITS = 360   # x EXPORT_WAIT_SECONDS = 30 minutes, like the official SDK


def _roboflow_error(r, what: str) -> RuntimeError:
    code = getattr(r, "status_code", "error")
    hint = {401: "the API key was rejected", 403: "the API key has no access to this workspace/project",
            404: "workspace or project not found; check the names"}.get(code, "request failed")
    detail = ""
    try:   # Roboflow explains most 400s in the response body; show it (keys are masked later by redact())
        j = r.json()
        msg = j.get("error") or j.get("message") or j if isinstance(j, dict) else j
        detail = str(msg.get("message") if isinstance(msg, dict) else msg)[:300]
    except Exception:
        detail = (getattr(r, "text", "") or "")[:300].strip()
    return RuntimeError(f"Roboflow {code} while {what}: {hint}" + (f" -- Roboflow said: {detail}" if detail else ""))


def _safe_json(r):
    try:
        return r.json()
    except Exception:
        return ""


def _roboflow_list(ws: str, project: str, key: str, **filters) -> list[dict]:
    """Page through POST /{ws}/{project}/search (max 250 per page)."""
    out, offset = [], 0
    while True:
        body = {"offset": offset, "limit": 250, "fields": ["id", "name", "filename", "url"], **filters}
        r = requests.post(f"https://api.roboflow.com/{ws}/{project}/search", params={"api_key": key}, json=body, timeout=120)
        if r.status_code != 200:
            raise _roboflow_error(r, "listing the project's images")
        d = r.json()
        got = d.get("results") or []
        out += got
        offset += len(got)
        if not got or offset >= int(d.get("total", offset)):
            return out


def _roboflow_staged(cfg: dict, dest: str):
    """Images that are in the project but NOT in its Dataset (Unassigned / Annotating / in a batch or job):
    list everything, list the Dataset images, and download the difference. They have no usable labels yet."""
    ws, project, key = cfg["workspace"], cfg["project"], cfg["api_key"]
    everything = _roboflow_list(ws, project, key)
    in_ds = {x["id"] for x in _roboflow_list(ws, project, key, in_dataset=True)}
    staged = [x for x in everything if x.get("id") not in in_ds and x.get("url")]
    print(f"  project has {len(everything)} image(s); {len(in_ds)} in the Dataset, {len(staged)} unassigned/annotating")
    os.makedirs(dest, exist_ok=True)
    for n, x in enumerate(staged, 1):
        ext = os.path.splitext(urlsplit(x["url"]).path)[1].lower()
        ext = ext if ext in IMG_EXT else ".jpg"
        base = safe_folder(os.path.splitext(x.get("filename") or x.get("name") or x["id"])[0])
        # the signed link is not a Roboflow API call: never send the API key to it
        resp = requests.get(x["url"], timeout=120)
        resp.raise_for_status()
        with open(os.path.join(dest, f"{base}_{x['id'][:6]}{ext}"), "wb") as f:
            f.write(resp.content)
        if n % 100 == 0:
            print(f"  downloaded {n}/{len(staged)} unassigned/annotating images ...")


def _roboflow_original(cfg: dict, workdir: str, grab: str):
    """Every ORIGINAL image of a project, with its annotations, without generating a version.
    Same calls as the official SDK's Workspace.search_export: start an export, poll until ready, download the zip."""
    name, ws, key = cfg["name"], cfg["workspace"], cfg["api_key"]
    query = (cfg.get("query") or "").strip()
    if query == "*":        # "*" is not valid RoboQL; an empty query is how Roboflow says "everything"
        query = ""
    project = cfg.get("project")
    # Attempt 1: query + the SDK's separate `dataset` field. Attempt 2 (only if Roboflow rejects the query's
    # syntax): fold the project into the query itself with RoboQL's own `dataset:` filter.
    attempts = [{"query": query, "format": "coco", **({"dataset": project} if project else {})}]
    if project:
        attempts.append({"query": " ".join(x for x in (f"dataset:{project}", query) if x), "format": "coco"})
    for i, body in enumerate(attempts):
        r = requests.post(f"https://api.roboflow.com/{ws}/search/export", params={"api_key": key}, json=body, timeout=60)
        if r.status_code == 202:
            break
        if i == len(attempts) - 1 or r.status_code != 400 or "roboql" not in (getattr(r, "text", "") or str(_safe_json(r))).lower():
            raise _roboflow_error(r, "starting the export")
    export_id = r.json()["link"]            # the API calls the export id "link"
    status_url = f"https://api.roboflow.com/{ws}/search/export/{export_id}"
    for _ in range(ORIGINAL_MAX_WAITS):
        st = requests.get(status_url, params={"api_key": key}, timeout=60)
        if st.status_code != 200:
            raise _roboflow_error(st, "checking the export")
        data = st.json()
        if data.get("ready") and data.get("link"):
            break
        print("  Roboflow is preparing the export of the original images ...")
        _sleep(EXPORT_WAIT_SECONDS)
    else:
        raise RuntimeError("Roboflow did not finish preparing the export in 30 minutes; try again later")
    dest = os.path.join(workdir, safe_folder(name))
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest)
    zp = os.path.join(workdir, safe_folder(name) + "_original.zip")
    z = requests.get(data["link"], stream=True, timeout=600)
    z.raise_for_status()
    with open(zp, "wb") as f:
        for chunk in z.iter_content(1 << 20):
            f.write(chunk)
    _extract_zip(zp, dest)
    if cfg.get("include_unassigned") and cfg.get("project"):
        _roboflow_staged(cfg, os.path.join(dest, "unassigned"))
    on_disk = sum(1 for _, _, fns in os.walk(dest) for f in fns if os.path.splitext(f)[1].lower() in IMG_EXT)
    print(f"  Roboflow's download contained {on_disk} image file(s)"
          f"{' (query: ' + query + ')' if query else ' (no query = everything in the project)'}")
    images, rows = parse_export_dir(dest, name, grab)
    shas = {r["sha256"] for r in rows}
    labeled = sum(1 for i in images if i.sha256 in shas)
    print(f"  read {len(images)} image(s): {labeled} with labels, {len(images) - labeled} without")
    return images, rows


def fetch_roboflow(cfg: dict, workdir: str, grab: str = "images_and_labels"):
    name = cfg["name"]
    if cfg.get("mode") == "original":
        return _roboflow_original(cfg, workdir, grab)
    link = _roboflow_export_link(cfg)
    z = requests.get(link, timeout=600)
    z.raise_for_status()
    dest = os.path.join(workdir, safe_folder(name))
    shutil.rmtree(dest, ignore_errors=True)
    _extract_zip_bytes(z.content, dest)
    return parse_yolo_dir(dest, name, grab)


def parse_yolo_dir(root: str, source: str, grab: str = "images_and_labels"):
    with open(os.path.join(root, "data.yaml")) as f:
        names = yaml.safe_load(f)["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    images, rows = [], []
    for split_dir, split in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        img_dir = os.path.join(root, split_dir, "images")
        lbl_dir = os.path.join(root, split_dir, "labels")
        if not os.path.isdir(img_dir):
            continue
        for fn in sorted(os.listdir(img_dir)):
            if os.path.splitext(fn)[1].lower() not in IMG_EXT:
                continue
            p = os.path.join(img_dir, fn)
            with Image.open(p) as im:
                w, h = im.size
            rec = ImageRecord(sha256_file(p), "", p, source, split, w, h)
            images.append(rec)
            if grab == "images":
                continue
            lbl = os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".txt")
            if os.path.exists(lbl):
                for line in open(lbl):
                    parts = line.split()
                    if len(parts) < 5:
                        continue  # skip blank/malformed; segmentation polygons not handled
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    rows.append(dict(sha256=rec.sha256, source=source, split=split,
                                     class_name=names[cid], x_center=xc, y_center=yc,
                                     width=bw, height=bh, img_w=w, img_h=h,
                                     _orig_name=fn))
    return images, rows


# ---------------------------------------------------------------- GitHub repos
def _urls(cfg: dict) -> list[str]:
    urls = cfg.get("urls") or ([cfg["url"]] if cfg.get("url") else [])
    return [urls] if isinstance(urls, str) else list(urls)


def has_pointers(cfg: dict) -> bool:
    """True when the source says where its label spreadsheets are (optional; can be added later)."""
    return bool(cfg.get("datasets") or cfg.get("spreadsheets") or "images_dir" in cfg)


def _download_zipball(repo: str, ref: str, token: str, dest_zip: str):
    """Stream a repo archive to disk (no whole-repo-in-memory). One API call for public or private repos."""
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.get(f"https://api.github.com/repos/{repo}/zipball/{ref}".rstrip("/"),
                     headers=headers, timeout=600, stream=True)
    try:
        r.raise_for_status()
    except requests.HTTPError:
        code = getattr(r, "status_code", "error")
        hint = {404: "not found; a private repo needs a token that can read it, and the owner/name and branch must be right",
                401: "the token was rejected", 403: "access denied or rate limit reached; add a token"}.get(code, "request failed")
        raise RuntimeError(f"GitHub {code} for {repo}{'@' + ref if ref else ''}: {hint}") from None
    with open(dest_zip, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)


def _extract_zip(zpath: str, dest: str, keep=None):
    """Extract an archive file; `keep(member_name)` limits what is written. Refuses unsafe paths."""
    base = os.path.abspath(dest)
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if os.path.commonpath([base, os.path.abspath(os.path.join(dest, info.filename))]) != base:
                raise ValueError(f"unsafe path in archive: {info.filename}")
            if info.is_dir() or (keep and not keep(info.filename)):
                continue
            z.extract(info, dest)


def _is_image(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMG_EXT


def _first_dir(dest: str):
    """GitHub archives wrap everything in one top-level folder (owner-repo-<sha>)."""
    kids = os.listdir(dest) if os.path.isdir(dest) else []
    return os.path.join(dest, kids[0]) if kids else None


def _images_from_target(root: str, t, source: str):
    """Every image at a URL target. Folder structure below the linked folder is kept (rel)."""
    base = os.path.join(root, *t.path.split("/")) if t.path else root
    found = []
    if t.kind == "blob":
        files = [(base, os.path.basename(base))] if os.path.isfile(base) else []
    else:
        files = []
        for dp, _, fns in os.walk(base):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                files.append((p, os.path.relpath(p, base).replace(os.sep, "/")))
    bad = 0
    for p, rel in sorted(files, key=lambda x: x[1]):
        if not _is_image(p):
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            bad += 1
            continue
        found.append(ImageRecord(sha256_file(p), "", p, source, "", w, h, rel=rel))
    if bad:
        print(f"  WARNING: {bad} file(s) with an image extension could not be read and were skipped")
    return found


def fetch_github(cfg: dict, workdir: str, grab: str = "images_and_labels"):
    """A GitHub source is any mix of:
      - url/urls: links to a repo, a folder or a single image  -> the images (labels are optional, see below)
      - datasets/spreadsheets pointers                         -> labels read from spreadsheets (can be added later)
    """
    name = cfg["name"]
    key = safe_folder(name)
    token = cfg.get("token") or ""
    targets = [parse_github_url(u) for u in _urls(cfg)]
    for t in targets:
        if t.kind == "blob" and not _is_image(t.path):
            raise ValueError(f"[{name}] {t.path!r} is not an image file")
    zips: dict[tuple[str, str], str] = {}

    def zip_for(repo: str, ref: str) -> str:
        if (repo, ref) not in zips:
            print(f"  downloading {repo}{'@' + ref if ref else ''} ...")
            zp = os.path.join(workdir, f"{key}_{len(zips)}.zip")
            _download_zipball(repo, ref, token, zp)
            zips[(repo, ref)] = zp
        return zips[(repo, ref)]

    images, rows = [], []
    groups: dict[tuple[str, str], list] = {}
    for t in targets:
        groups.setdefault((t.repo, t.ref or cfg.get("ref", "")), []).append(t)
    for n, ((repo, ref), ts) in enumerate(groups.items()):
        paths = [t.path for t in ts]

        def keep(member, paths=paths):
            rel = member.split("/", 1)[1] if "/" in member else ""
            return _is_image(rel) and any(not p or rel == p or rel.startswith(p + "/") for p in paths)

        dest = os.path.join(workdir, f"{key}_u{n}")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(dest)
        _extract_zip(zip_for(repo, ref), dest, keep)
        root = _first_dir(dest)
        for t in ts:
            found = _images_from_target(root, t, name) if root else []
            if not found:
                print(f"  WARNING: no images found at {t.path or '(whole repo)'} in {repo}")
            images += found

    if has_pointers(cfg):
        repo = cfg.get("repo") or (targets[0].repo if targets else "")
        if not repo:
            raise ValueError(f"[{name}] give a GitHub URL (or a repo) so the spreadsheets can be found")
        ref = cfg.get("ref", "") or ("" if cfg.get("repo") or not targets else targets[0].ref)
        dest = os.path.join(workdir, f"{key}_sheets")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(dest)
        _extract_zip(zip_for(repo, ref), dest)
        li, lr = parse_spreadsheets(_first_dir(dest), cfg, name, grab)
        images += li
        rows += lr
    elif grab == "images_and_labels" and targets:
        print(f"  [{name}] no spreadsheet pointers set, so only the images are grabbed (add them later for labels)")
    if not targets and not has_pointers(cfg):
        raise ValueError(f"[{name}] add a GitHub URL, or a spreadsheet pointer")
    if not images and not rows:
        raise RuntimeError(f"[{name}] no images found")
    return images, rows


def _inside(root: str, rel: str, local: bool = False) -> str:
    """Resolve a pointer relative to the repo root; refuse paths that escape it.
    With local=True the pointer is a path on this computer (absolute, ~, or relative to the working folder)."""
    if local:
        return os.path.abspath(os.path.expanduser(os.path.join(root, rel)))
    full = os.path.abspath(os.path.join(root, rel))
    if os.path.commonpath([os.path.abspath(root), full]) != os.path.abspath(root):
        raise ValueError(f"pointer escapes the repo: {rel}")
    return full


def _pairs(cfg: dict):
    """Each pair = one spreadsheet pointer + the images folder it refers to.

    New style:  datasets: [{spreadsheet: path, images: folder, sheet?, bbox_format?, columns?}]
    Old style (still works): spreadsheets: [globs], images_dir: folder
    """
    if cfg.get("datasets"):
        return cfg["datasets"]
    return [{"spreadsheet": g, "images": cfg.get("images_dir", "")}
            for g in cfg.get("spreadsheets", ["**/*.xlsx", "**/*.csv"])]


def _all_images(root: str, cfg: dict, source: str, local: bool = False):
    """images-only mode: every image under each pointed-to folder; spreadsheets are not read."""
    seen, out = set(), []
    for pair in _pairs(cfg):
        folder = _inside(root, pair.get("images", ""), local)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"[{source}] images folder not found {'on this computer' if local else 'in repo'}: {pair.get('images', '')!r}")
        for dp, _, fns in os.walk(folder):
            for fn in sorted(fns):
                p = os.path.join(dp, fn)
                if os.path.splitext(fn)[1].lower() not in IMG_EXT or p in seen:
                    continue
                seen.add(p)
                with Image.open(p) as im:
                    w, h = im.size
                out.append(ImageRecord(sha256_file(p), "", p, source, "", w, h))
    return out, []


def parse_spreadsheets(root: str, cfg: dict, source: str, grab: str = "images_and_labels", local: bool = False):
    where = "on this computer" if local else "in repo"
    if grab == "images":
        return _all_images(root, cfg, source, local)
    by_name: dict[tuple, ImageRecord] = {}
    rows = []
    for pair in _pairs(cfg):
        cols = {**cfg.get("columns", {}), **pair.get("columns", {})}
        c_img, c_cls = cols.get("image", "image"), cols.get("class", "class")
        c_split = cols.get("split", "split")
        bb = cols.get("bbox", ["xmin", "ymin", "xmax", "ymax"])
        fmt = pair.get("bbox_format", cfg.get("bbox_format", "xyxy_px"))  # xyxy_px | xywh_px | yolo_norm
        images_root = _inside(root, pair.get("images", ""), local)
        if not os.path.isdir(images_root):
            raise FileNotFoundError(f"[{source}] images folder not found {where}: {pair.get('images', '')!r}")
        sheets = sorted(glob.glob(_inside(root, pair["spreadsheet"], local), recursive=True))
        if not sheets:
            raise FileNotFoundError(f"[{source}] spreadsheet not found {where}: {pair['spreadsheet']!r}")
        for sheet in sheets:
            if sheet.endswith(".csv"):
                df = pd.read_csv(sheet)
            else:
                df = pd.read_excel(sheet, sheet_name=pair.get("sheet", 0))
            for _, r in df.iterrows():
                fname = str(r[c_img])
                p = os.path.join(images_root, fname)
                if not os.path.exists(p):
                    print(f"  [{source}] missing image {fname}, skipped")
                    continue
                key = (images_root, fname)
                if key not in by_name:
                    with Image.open(p) as im:
                        w, h = im.size
                    by_name[key] = ImageRecord(sha256_file(p), "", p, source,
                                               str(r.get(c_split, "") or ""), w, h)
                rec = by_name[key]
                a, b, c, d = (r[x] for x in bb)
                if fmt == "xyxy_px":
                    xc, yc, bw, bh = xyxy_to_yolo(a, b, c, d, rec.img_w, rec.img_h)
                elif fmt == "xywh_px":
                    xc, yc, bw, bh = xywh_to_yolo(a, b, c, d, rec.img_w, rec.img_h)
                else:
                    xc, yc, bw, bh = map(float, (a, b, c, d))
                rows.append(dict(sha256=rec.sha256, source=source, split=rec.split,
                                 class_name=str(r[c_cls]), x_center=xc, y_center=yc,
                                 width=bw, height=bh, img_w=rec.img_w, img_h=rec.img_h,
                                 _orig_name=fname))
    return list(by_name.values()), rows


# ---------------------------------------------------------------- local folders and files
def fetch_local(cfg: dict, workdir: str, grab: str = "images_and_labels"):
    """Folders and image files on this computer. Nothing is modified: files are only read (and copied
    into the backup). Labels come from YOLO .txt / COCO .json found in the folder, and/or spreadsheet pointers."""
    name = cfg["name"]
    paths = cfg.get("paths") or ([cfg["path"]] if cfg.get("path") else [])
    paths = [paths] if isinstance(paths, str) else list(paths)
    if not paths and not has_pointers(cfg):
        raise ValueError(f"[{name}] add a folder or image path, or a spreadsheet pointer")
    images, rows = [], []
    for p in paths:
        full = os.path.abspath(os.path.expanduser(str(p)))
        if os.path.isfile(full):
            if not _is_image(full):
                raise ValueError(f"[{name}] {p!r} is not an image file")
            with Image.open(full) as im:
                w, h = im.size
            images.append(ImageRecord(sha256_file(full), "", full, name, "", w, h, rel=os.path.basename(full)))
        elif os.path.isdir(full):
            i, r = parse_export_dir(full, name, grab)
            if not i:
                print(f"  WARNING: no images found in {p}")
            images += i
            rows += r
        else:
            raise FileNotFoundError(f"[{name}] path not found: {p!r}")
    if has_pointers(cfg):
        li, lr = parse_spreadsheets("", cfg, name, grab, local=True)
        images += li
        rows += lr
    if not images and not rows:
        raise RuntimeError(f"[{name}] no images found")
    return images, rows


FETCHERS = {"roboflow": fetch_roboflow, "github": fetch_github, "local": fetch_local}
