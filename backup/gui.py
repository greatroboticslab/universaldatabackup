"""Desktop app for the image backup.   Start:  python -m backup.gui [--config config.yaml]

Four tabs: Settings & sources, Run, Upload by hand, Browse backup.
It edits the same config.yaml (+ a hidden .secrets/api_keys.env for keys) that the command-line tool reads,
so anything you set up here also runs without the GUI:  python -m backup.cli run
"""
from __future__ import annotations

if __package__ in (None, ""):  # started as a plain script, e.g. VS Code "Run Python File" or double-click
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    __package__ = "backup"
import argparse, contextlib, copy, os, queue, subprocess, sys, threading, traceback, webbrowser
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import settings
from .browse import load_tables, summarize
from .cli import load_existing, run
from .config import has_backup_repo, load_config, only_chosen, problems, redact
from .export import LAYOUTS, export, export_backup
from .github_url import parse_github_url
from .ingest import BBOX_FORMATS, IngestError, ingest, load_label_file
from .publish import GitHubRepo

GRABS = ("images_and_labels", "images")
USE_SETTINGS = "(use settings)"
TOKEN_URL = "https://github.com/settings/personal-access-tokens/new"
TOKEN_HELP = (
    "On the GitHub page that opens:\n\n"
    "1. Token name: image-backup\n"
    "2. Expiration: 90 days (then make a new one)\n"
    "3. Repository access: Only select repositories -> pick your backup repo\n"
    "4. Permissions -> Repository permissions -> Contents: Read and write\n"
    "5. Generate token, copy it, and paste it into the Access token box here.\n\n"
    "Copy it right away: GitHub only shows it once.")


# ---------------------------------------------------------------- pure helpers (unit-tested)
def parse_classes(text: str) -> dict:
    """'cat: Cat, kitty' per line  ->  {'cat': ['Cat', 'kitty']}"""
    out = {}
    for line in text.splitlines():
        if ":" in line:
            canon, _, rest = line.partition(":")
            if canon.strip():
                out[canon.strip()] = [a.strip() for a in rest.split(",") if a.strip()]
    return out


def format_classes(classes: dict) -> str:
    return "\n".join(f"{k}: {', '.join(v or [])}" for k, v in (classes or {}).items())


def pointers_to_text(src: dict) -> str:
    if src.get("datasets"):
        return "\n".join(_pointer_line(d) for d in src["datasets"])
    # older style: spreadsheets globs + one images_dir
    return "\n".join(f"{g} | {src.get('images_dir', '')}" for g in src.get("spreadsheets", []))


def _pointer_line(d: dict) -> str:
    parts = [d.get("spreadsheet", ""), d.get("images", "")]
    if d.get("sheet") not in (None, ""):
        parts.append(str(d["sheet"]))
    return " | ".join(parts)


def parse_pointers(text: str, old: list | None = None) -> list[dict]:
    """'sheet.xlsx | images/folder | optional tab' per line -> datasets list (keeps old per-pair overrides)."""
    out = []
    for n, line in enumerate((l for l in text.splitlines() if l.strip()), 1):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"pointer line {n}: write it as  spreadsheet path | images folder  (| tab name, optional)")
        d = copy.deepcopy(old[n - 1]) if old and n - 1 < len(old) else {}
        d["spreadsheet"], d["images"] = parts[0], parts[1]
        if len(parts) > 2 and parts[2]:
            d["sheet"] = int(parts[2]) if parts[2].isdigit() else parts[2]
        else:
            d.pop("sheet", None)
        out.append(d)
    return out


def _url_list(src: dict) -> list[str]:
    urls = src.get("urls") or ([src["url"]] if src.get("url") else [])
    return [urls] if isinstance(urls, str) else list(urls)


def _path_list(src: dict) -> list[str]:
    p = src.get("paths") or src.get("path") or []
    return [p] if isinstance(p, str) else list(p)


def _has_pointers(src: dict) -> bool:
    return bool(src.get("datasets") or src.get("spreadsheets") or "images_dir" in src)


def open_folder(path: str):
    """Show a folder in Explorer / Finder / the Linux file manager. Failure to open is not an error."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def _set_or_pop(d: dict, key: str, value):
    if value in ("", None) or value == []:
        d.pop(key, None)
    else:
        d[key] = value


class _Writer:
    """File-like object that forwards print() output from a worker thread to a log widget."""
    def __init__(self, q, widget):
        self.q, self.widget = q, widget

    def write(self, s):
        if s:
            self.q.put(("log", self.widget, s))
        return len(s)

    def flush(self):
        pass


# ---------------------------------------------------------------- add / edit a source
class SourceDialog(tk.Toplevel):
    def __init__(self, parent, source: dict | None, secrets: dict, other_names=()):
        super().__init__(parent)
        self.title("Edit source" if source else "Add source")
        self.secrets, self.orig, self.other_names = secrets, copy.deepcopy(source or {}), set(other_names)
        self.result = None
        o = self.orig
        cols = o.get("columns", {})
        self.v = {k: tk.StringVar(value=str(val)) for k, val in {
            "type": o.get("type", "roboflow"), "name": o.get("name", ""), "folder": o.get("folder", ""),
            "grab": o.get("grab", ""),
            "workspace": o.get("workspace", ""), "project": o.get("project", ""),
            "version": o.get("version", ""), "mode": o.get("mode", "version"), "query": o.get("query", ""), "format": o.get("format", "yolov8"),
            "api_key": settings.reveal(o.get("api_key", ""), secrets),
            "repo": o.get("repo", ""), "ref": o.get("ref", ""),
            "token": settings.reveal(o.get("token", ""), secrets),
            "bbox_format": o.get("bbox_format", "xyxy_px"),
            "c_image": cols.get("image", "image"), "c_class": cols.get("class", "class"),
            "c_bbox": ",".join(cols.get("bbox", ["xmin", "ymin", "xmax", "ymax"])),
            "c_split": cols.get("split", "split"),
        }.items()}

        f = ttk.Frame(self, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        r = 0

        def row(parent, label, key, show=None, values=None, hint=None):
            nonlocal r
            ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=3, padx=(0, 8))
            w = (ttk.Combobox(parent, textvariable=self.v[key], values=values, state="readonly")
                 if values else ttk.Entry(parent, textvariable=self.v[key], show=show))
            w.grid(row=r, column=1, sticky="ew", pady=3)
            if hint:
                ttk.Label(parent, text=hint, foreground="#666").grid(row=r + 1, column=1, sticky="w")
                r += 1
            r += 1
            return w

        row(f, "Source type", "type", values=("roboflow", "github", "local")).bind("<<ComboboxSelected>>", lambda e: self._switch())
        row(f, "Name", "name")
        row(f, "Backup folder (blank = name)", "folder")
        row(f, "What to grab (blank = default)", "grab", values=("", *GRABS))

        self.rf = ttk.LabelFrame(f, text="Roboflow", padding=8)
        self.gh = ttk.LabelFrame(f, text="GitHub", padding=8)
        self.lc = ttk.LabelFrame(f, text="Folders and files on this computer", padding=8)
        for fr in (self.rf, self.gh, self.lc):
            fr.grid(row=r, column=0, columnspan=2, sticky="ew", pady=8)
            fr.columnconfigure(1, weight=1)
        r_main = r + 1

        r = 0
        row(self.rf, "Workspace", "workspace")
        row(self.rf, "Project", "project")
        row(self.rf, "Download", "mode", values=("version", "original")).bind(
            "<<ComboboxSelected>>", lambda e: self._rf_mode())
        self.rf_version = row(self.rf, "Version (version mode)", "version")
        self.rf_format = row(self.rf, "Export format (YOLO)", "format")
        self.v_staged = tk.BooleanVar(value=bool(o.get("include_unassigned")))
        self.rf_staged = ttk.Checkbutton(self.rf, text="Also download Unassigned / Annotating images (original mode)",
                                         variable=self.v_staged)
        self.rf_staged.grid(row=r, column=0, columnspan=2, sticky="w", pady=2)
        r += 1
        self.rf_query = row(self.rf, "Search query (original mode)", "query",
                            hint="original = every uploaded image, labeled or not; blank query = all")
        row(self.rf, "API key", "api_key", show="*")

        r = 0
        ttk.Label(self.gh, text="GitHub links, one per line: a repo, a folder or an image").grid(
            row=r, column=0, columnspan=2, sticky="w")
        self.urls = tk.Text(self.gh, height=3, width=52)
        self.urls.grid(row=r + 1, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        self.urls.insert("1.0", "\n".join(_url_list(o)))
        r += 2
        ttk.Label(self.gh, text="e.g. https://github.com/owner/repo/tree/main/images/batch1", foreground="#666").grid(
            row=r, column=0, columnspan=2, sticky="w")
        r += 1
        row(self.gh, "Token (private repos only)", "token", show="*")
        row(self.gh, "Branch / tag (if the link has none)", "ref")
        self.v_labels = tk.BooleanVar(value=_has_pointers(o))
        ttk.Checkbutton(self.gh, text="Also read labels from spreadsheets (optional, can be added later)",
                        variable=self.v_labels, command=self._labels_toggled).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
        r += 1
        self.lbl = ttk.LabelFrame(self.gh, text="Labels", padding=8)
        self.lbl.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.lbl.columnconfigure(1, weight=1)
        r = 0
        row(self.lbl, "Repo (blank = the one in the links)", "repo")
        row(self.lbl, "Box format", "bbox_format", values=BBOX_FORMATS)
        cf = ttk.Frame(self.lbl)
        cf.grid(row=r, column=0, columnspan=2, sticky="w", pady=3)
        for lab, key in (("Image col", "c_image"), ("Class col", "c_class"), ("Split col", "c_split")):
            ttk.Label(cf, text=lab).pack(side="left")
            ttk.Entry(cf, textvariable=self.v[key], width=10).pack(side="left", padx=(3, 12))
        r += 1
        row(self.lbl, "Box columns (4, comma-separated)", "c_bbox")
        ttk.Label(self.lbl, text="Pointers (one per line, from the repo root): spreadsheet | images folder | tab (optional)",
                  wraplength=440, justify="left").grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 2))
        self.pointers = tk.Text(self.lbl, height=3, width=52)
        self.pointers.grid(row=r + 1, column=0, columnspan=2, sticky="ew")
        self.pointers.insert("1.0", pointers_to_text(o))

        r = 0
        ttk.Label(self.lc, text="One folder or image file per line (full paths)").grid(row=r, column=0, columnspan=2, sticky="w")
        self.paths = tk.Text(self.lc, height=4, width=52)
        self.paths.grid(row=r + 1, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        self.paths.insert("1.0", "\n".join(_path_list(o)))
        pb = ttk.Frame(self.lc)
        pb.grid(row=r + 2, column=0, columnspan=2, sticky="w")
        ttk.Button(pb, text="Add folder…", command=self._add_folder).pack(side="left")
        ttk.Button(pb, text="Add files…", command=self._add_files).pack(side="left", padx=6)
        ttk.Label(self.lc, text="Labels are picked up automatically from YOLO .txt or COCO .json files in the folder.",
                  foreground="#666", wraplength=440, justify="left").grid(row=r + 3, column=0, columnspan=2, sticky="w", pady=(4, 0))

        bar = ttk.Frame(f)
        bar.grid(row=r_main, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(bar, text="Cancel", command=self.destroy).pack(side="right", padx=4)
        ttk.Button(bar, text="OK", command=self._ok).pack(side="right")
        self._switch()
        self.transient(parent)
        self.bind("<Escape>", lambda e: self.destroy())

    def _switch(self):
        t = self.v["type"].get()
        for key, fr in (("roboflow", self.rf), ("github", self.gh), ("local", self.lc)):
            (fr.grid if key == t else fr.grid_remove)()
        self._labels_toggled()
        self._rf_mode()

    def _rf_mode(self):
        orig = self.v["mode"].get() == "original"
        self.rf_version.configure(state="disabled" if orig else "normal")
        self.rf_format.configure(state="disabled" if orig else "normal")
        self.rf_query.configure(state="normal" if orig else "disabled")
        self.rf_staged.configure(state="normal" if orig else "disabled")

    def _add_folder(self):
        d = filedialog.askdirectory(parent=self)
        if d:
            self.paths.insert("end", ("\n" if self.paths.get("1.0", "end").strip() else "") + d)

    def _add_files(self):
        fs = filedialog.askopenfilenames(parent=self)
        if fs:
            self.paths.insert("end", ("\n" if self.paths.get("1.0", "end").strip() else "") + "\n".join(fs))

    def _labels_toggled(self):
        (self.lbl.grid if self.v_labels.get() else self.lbl.grid_remove)()

    def _err(self, msg):
        messagebox.showerror("Source", msg, parent=self)

    def _ok(self):
        v, t = self.v, self.v["type"].get()
        name = v["name"].get().strip()
        if not name:
            return self._err("Give the source a name.")
        if name in self.other_names:
            return self._err(f"There is already a source called {name!r}.")
        src = dict(self.orig)
        src.update(name=name, type=t)
        _set_or_pop(src, "folder", v["folder"].get().strip())
        _set_or_pop(src, "grab", v["grab"].get().strip())
        if t == "local":
            for k in ("workspace", "project", "version", "format", "api_key", "repo", "ref", "token", "urls", "url",
                      "mode", "query"):
                src.pop(k, None)
            paths = [p.strip().strip('"') for p in self.paths.get("1.0", "end").splitlines() if p.strip()]
            if not paths:
                return self._err("Add at least one folder or image file.")
            missing = [p for p in paths if not os.path.exists(p)]
            if missing:
                return self._err("Not found on this computer:\n" + "\n".join(missing))
            src["paths"] = paths
            src.pop("path", None)
        elif t == "roboflow":
            for k in ("repo", "ref", "token", "datasets", "spreadsheets", "images_dir", "bbox_format", "columns",
                      "paths", "path"):
                src.pop(k, None)
            for k in ("workspace", "project"):
                src[k] = v[k].get().strip()
            if v["mode"].get() == "original":
                src["mode"] = "original"
                src.pop("version", None)
                src.pop("format", None)
                _set_or_pop(src, "query", v["query"].get().strip())
                if self.v_staged.get():
                    src["include_unassigned"] = True
                else:
                    src.pop("include_unassigned", None)
            else:
                src.pop("mode", None)
                src.pop("query", None)
                src.pop("include_unassigned", None)
                src["format"] = v["format"].get().strip()
                ver = v["version"].get().strip()
                src["version"] = int(ver) if ver.isdigit() else ver
            src["api_key"] = settings.conceal(v["api_key"].get(), self.orig.get("api_key", ""),
                                              settings.env_name("ROBOFLOW_API_KEY", name), self.secrets)
        else:
            for k in ("workspace", "project", "version", "format", "api_key", "spreadsheets", "images_dir", "url",
                      "mode", "query", "paths", "path"):
                src.pop(k, None)
            urls = [u.strip() for u in self.urls.get("1.0", "end").splitlines() if u.strip()]
            for u in urls:
                try:
                    parse_github_url(u)
                except ValueError as e:
                    return self._err(str(e))
            _set_or_pop(src, "urls", urls)
            _set_or_pop(src, "ref", v["ref"].get().strip())
            tok = settings.conceal(v["token"].get(), self.orig.get("token", ""),
                                   settings.env_name("SOURCE_GH_TOKEN", name), self.secrets)
            _set_or_pop(src, "token", tok)
            if self.v_labels.get():
                repo = v["repo"].get().strip()
                if not (repo or urls):
                    return self._err("Paste a GitHub link, or enter the repo, so the spreadsheets can be found.")
                _set_or_pop(src, "repo", repo)
                src["bbox_format"] = v["bbox_format"].get()
                bbox = [c.strip() for c in v["c_bbox"].get().split(",") if c.strip()]
                if len(bbox) != 4:
                    return self._err("Box columns needs exactly 4 comma-separated names.")
                src["columns"] = {"image": v["c_image"].get().strip(), "class": v["c_class"].get().strip(), "bbox": bbox}
                _set_or_pop(src["columns"], "split", v["c_split"].get().strip())
                try:
                    src["datasets"] = parse_pointers(self.pointers.get("1.0", "end"), self.orig.get("datasets"))
                except ValueError as e:
                    return self._err(str(e))
                if not src["datasets"]:
                    return self._err("Add at least one spreadsheet | images folder pointer, or untick the labels box.")
            else:
                for k in ("repo", "datasets", "columns", "bbox_format"):
                    src.pop(k, None)
                if not urls:
                    return self._err("Paste at least one GitHub link (repo, folder or image), "
                                     "or tick the labels box and add a spreadsheet pointer.")
        self.result = src
        self.destroy()


# ---------------------------------------------------------------- main window
class App(tk.Tk):
    def __init__(self, config_path: str = "config.yaml"):
        super().__init__()
        self.title("Image data backup")
        self.geometry("960x680")
        self.minsize(820, 560)
        self.config_path = os.path.abspath(config_path)
        self.q: queue.Queue = queue.Queue()
        self.running = False
        self.cfg: dict = {}
        self.secrets: dict = {}

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=8, pady=8)
        self._build_settings()
        self._build_run()
        self._build_upload()
        self._build_browse()
        self.load_state()
        self.after(100, self._pump)

    # ---- plumbing
    def _pump(self):
        try:
            while True:
                item = self.q.get_nowait()
                if item[0] == "log":
                    self._append(item[1], item[2])
                else:
                    item[1](*item[2])
        except queue.Empty:
            pass
        self.after(100, self._pump)

    @staticmethod
    def _append(widget, text):
        widget.configure(state="normal")
        widget.insert("end", text)
        widget.see("end")
        widget.configure(state="disabled")

    def log(self, widget, text):
        self._append(widget, text if text.endswith("\n") else text + "\n")

    def bg(self, fn, done):
        """Run fn() in a thread; call done(result, error) back on the Tk thread."""
        def work():
            try:
                res, err = fn(), None
            except (Exception, SystemExit) as e:  # reported to the user, not swallowed
                res, err = None, e
            self.q.put(("call", done, (res, err)))
        threading.Thread(target=work, daemon=True).start()

    def _log_box(self, parent, height=12):
        box = ScrolledText(parent, height=height, state="disabled", font=("TkFixedFont", 9), wrap="word")
        return box

    # ---- Settings tab
    def _build_settings(self):
        t = ttk.Frame(self.nb, padding=10)
        self.nb.add(t, text="Settings & sources")
        t.columnconfigure(1, weight=1)

        top = ttk.Frame(t)
        top.grid(row=0, column=0, columnspan=3, sticky="ew")
        self.lbl_path = ttk.Label(top, foreground="#555")
        self.lbl_path.pack(side="left")
        ttk.Button(top, text="Open another config…", command=self.open_config).pack(side="right")

        box = ttk.LabelFrame(t, text="Backup repository (where everything is uploaded)", padding=8)
        box.grid(row=1, column=0, columnspan=3, sticky="ew", pady=8)
        box.columnconfigure(1, weight=1)
        self.v_repo, self.v_branch = tk.StringVar(), tk.StringVar()
        self.v_token, self.v_grab = tk.StringVar(), tk.StringVar()
        for i, (lab, var, show) in enumerate((("Repo (owner/name)", self.v_repo, None), ("Branch", self.v_branch, None),
                                              ("Access token", self.v_token, "*"))):
            ttk.Label(box, text=lab).grid(row=i, column=0, sticky="w", pady=3, padx=(0, 8))
            ttk.Entry(box, textvariable=var, show=show).grid(row=i, column=1, sticky="ew", pady=3)
        ttk.Button(box, text="Create token on GitHub…", command=self.create_token).grid(row=2, column=2, padx=(8, 0))
        ttk.Label(box, text="Contents read/write on that repo only. Saved in the hidden .secrets folder.",
                  foreground="#666").grid(row=3, column=1, sticky="w")
        ttk.Label(box, text="Grab by default").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Combobox(box, textvariable=self.v_grab, values=GRABS, state="readonly", width=20).grid(row=4, column=1, sticky="w")
        self.v_server_key = tk.StringVar()
        ttk.Label(box, text="Upload-API key (server.py)").grid(row=5, column=0, sticky="w", pady=3, padx=(0, 8))
        ttk.Entry(box, textvariable=self.v_server_key, show="*").grid(row=5, column=1, sticky="ew", pady=3)
        kb = ttk.Frame(box)
        kb.grid(row=5, column=2, padx=(8, 0))
        ttk.Button(kb, text="Generate", command=self.generate_server_key).pack(side="left")
        ttk.Button(kb, text="Copy", command=self.copy_server_key).pack(side="left", padx=(4, 0))

        sf = ttk.LabelFrame(t, text="Sources (each one backs up into its own images/<folder>/)", padding=8)
        sf.grid(row=2, column=0, columnspan=3, sticky="nsew")
        t.rowconfigure(2, weight=1)
        sf.columnconfigure(0, weight=1)
        sf.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(sf, columns=("type", "folder", "grab", "where"), show="tree headings", height=6)
        self.tree.heading("#0", text="Name")
        for c, w in (("type", 80), ("folder", 220), ("grab", 130), ("where", 280)):
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=w)
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda e: self.edit_source())
        btns = ttk.Frame(sf)
        btns.grid(row=0, column=1, sticky="n", padx=(8, 0))
        for text, cmd in (("Add…", self.add_source), ("Edit…", self.edit_source), ("Remove", self.remove_source)):
            ttk.Button(btns, text=text, command=cmd).pack(fill="x", pady=2)

        cf = ttk.LabelFrame(t, text="Class names to merge (optional): canonical: alias, alias", padding=8)
        cf.grid(row=3, column=0, columnspan=3, sticky="ew", pady=8)
        cf.columnconfigure(0, weight=1)
        self.txt_classes = tk.Text(cf, height=3)
        self.txt_classes.grid(row=0, column=0, sticky="ew")

        bar = ttk.Frame(t)
        bar.grid(row=4, column=0, columnspan=3, sticky="ew")
        self.lbl_status = ttk.Label(bar, foreground="#2a6")
        self.lbl_status.pack(side="left")
        self.lbl_rotate = ttk.Label(t, foreground="#b45309", wraplength=860, justify="left")
        self.lbl_rotate.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Button(bar, text="Save settings", command=self.save).pack(side="right")
        ttk.Button(bar, text="Check settings", command=self.check).pack(side="right", padx=6)

    def load_state(self):
        self.cfg = settings.load_raw(self.config_path)
        self.secrets = settings.load_secrets(self.config_path)
        br = self.cfg["backup_repo"]
        self.v_repo.set(br.get("repo", ""))
        self.v_branch.set(br.get("branch", "main"))
        self.v_token.set(settings.reveal(br.get("token", ""), self.secrets))
        self.v_grab.set(self.cfg.get("grab", "images_and_labels"))
        self.v_server_key.set(self.secrets.get("BACKUP_API_KEY", ""))
        self.txt_classes.delete("1.0", "end")
        self.txt_classes.insert("1.0", format_classes(self.cfg.get("classes")))
        self.lbl_path.configure(text=f"Config: {self.config_path}" + ("" if os.path.exists(self.config_path) else "  (new; created on save)"))
        self.refresh_sources()
        self.refresh_rotation()

    def refresh_rotation(self):
        old = settings.stale_secrets(self.config_path, self.secrets)
        self.lbl_rotate.configure(text=("Time to rotate: " + ", ".join(f"{v} ({d} days old)" for v, d in old) +
                                        ". Create a new key/token, replace it above, and revoke the old one.") if old else "")

    def create_token(self):
        webbrowser.open(TOKEN_URL)
        messagebox.showinfo("Create a GitHub token", TOKEN_HELP, parent=self)

    def generate_server_key(self):
        if self.v_server_key.get().strip() and not messagebox.askyesno(
                "Replace key?", "This replaces the current upload-API key. Apps using the old one will stop working. Continue?",
                parent=self):
            return
        self.v_server_key.set(settings.new_server_key())
        self.lbl_status.configure(text="New key generated (click Save settings to keep it)")

    def copy_server_key(self):
        self.clipboard_clear()
        self.clipboard_append(self.v_server_key.get())
        self.lbl_status.configure(text="Upload-API key copied to the clipboard")

    def refresh_sources(self):
        self.tree.delete(*self.tree.get_children())
        for i, s in enumerate(self.cfg["sources"]):
            pl = _path_list(s)
            where = (f"{s.get('workspace', '')}/{s.get('project', '')} " +
                     ("(original images)" if s.get("mode") == "original" else f"v{s.get('version', '')}")
                     if s.get("type") == "roboflow" else
                     (pl[0] + (f" (+{len(pl) - 1})" if len(pl) > 1 else ""))
                     if s.get("type") == "local" else
                     (_url_list(s)[0] + (f" (+{len(_url_list(s)) - 1})" if len(_url_list(s)) > 1 else "")
                      if _url_list(s) else s.get("repo", "")))
            self.tree.insert("", "end", iid=str(i), text=s.get("name", ""),
                             values=(s.get("type", ""), settings_folder(s), s.get("grab") or "(default)", where))
        self.refresh_run_sources()

    def _selected(self):
        sel = self.tree.selection()
        return int(sel[0]) if sel else None

    def _dialog(self, idx):
        sources = self.cfg["sources"]
        others = [s["name"] for j, s in enumerate(sources) if j != idx and s.get("name")]
        dlg = SourceDialog(self, sources[idx] if idx is not None else None, self.secrets, others)
        dlg.grab_set()
        self.wait_window(dlg)
        return dlg.result

    def add_source(self):
        res = self._dialog(None)
        if res:
            self.cfg["sources"].append(res)
            self.refresh_sources()
            self.lbl_status.configure(text="Source added (not saved yet)")

    def edit_source(self):
        idx = self._selected()
        if idx is None:
            return
        res = self._dialog(idx)
        if res:
            self.cfg["sources"][idx] = res
            self.refresh_sources()
            self.lbl_status.configure(text="Source updated (not saved yet)")

    def remove_source(self):
        idx = self._selected()
        if idx is not None and messagebox.askyesno("Remove", f"Remove {self.cfg['sources'][idx].get('name')}?\n"
                                                    "Its already-backed-up images stay in the backup repo."):
            del self.cfg["sources"][idx]
            self.refresh_sources()

    def open_config(self):
        p = filedialog.askopenfilename(title="Open config", filetypes=[("YAML", "*.yaml *.yml"), ("All", "*.*")])
        if p:
            self.config_path = os.path.abspath(p)
            self.load_state()

    def collect(self):
        br = self.cfg["backup_repo"]
        br["repo"] = self.v_repo.get().strip()
        br["branch"] = self.v_branch.get().strip() or "main"
        br["token"] = settings.conceal(self.v_token.get(), br.get("token", ""), "BACKUP_GH_TOKEN", self.secrets)
        self.cfg["grab"] = self.v_grab.get() or "images_and_labels"
        self.cfg["classes"] = parse_classes(self.txt_classes.get("1.0", "end"))
        key = self.v_server_key.get().strip()
        if key:
            self.secrets["BACKUP_API_KEY"] = key
        else:
            self.secrets.pop("BACKUP_API_KEY", None)

    def save(self):
        self.collect()
        settings.save_raw(self.config_path, self.cfg)
        where = settings.save_secrets(self.config_path, self.secrets)
        self.lbl_status.configure(text=f"Saved {os.path.basename(self.config_path)}; keys saved in {where} (hidden, never uploaded)")
        self.lbl_path.configure(text=f"Config: {self.config_path}")
        self.refresh_rotation()
        return True

    def check(self):
        self.save()
        try:
            issues = problems(load_config(self.config_path))
        except Exception as e:
            issues = [str(e)]
        if issues:
            messagebox.showwarning("Settings need attention", "\n".join("• " + i for i in issues))
        else:
            messagebox.showinfo("Settings", "Everything needed is filled in.")

    # ---- Run tab
    def _build_run(self):
        t = ttk.Frame(self.nb, padding=10)
        self.nb.add(t, text="Run backup")
        t.columnconfigure(0, weight=1)
        t.rowconfigure(4, weight=1)
        ttk.Label(t, text="Pulls your sources, merges them and uploads to the backup repo "
                          "(or, with Download only, just saves them on this computer).").grid(row=0, column=0, sticky="w")
        opt = ttk.Frame(t)
        opt.grid(row=1, column=0, sticky="ew", pady=8)
        self.v_run_grab = tk.StringVar(value=USE_SETTINGS)
        ttk.Label(opt, text="Grab:").pack(side="left")
        ttk.Combobox(opt, textvariable=self.v_run_grab, values=(USE_SETTINGS, *GRABS), state="readonly", width=20).pack(side="left", padx=6)
        self.v_dry = tk.BooleanVar(value=False)
        self.chk_dry = ttk.Checkbutton(opt, text="Dry run (merge locally into ./preview, upload nothing)", variable=self.v_dry)
        self.chk_dry.pack(side="left", padx=12)
        self.btn_run = ttk.Button(opt, text="Run backup", command=self.start_run)
        self.btn_run.pack(side="right")

        sf = ttk.LabelFrame(t, text="Sources to include (click to choose some; choose none for all)", padding=6)
        sf.grid(row=2, column=0, sticky="ew")
        sf.columnconfigure(0, weight=1)
        self.lb_src = tk.Listbox(sf, height=4, selectmode="extended", exportselection=False)
        self.lb_src.grid(row=0, column=0, sticky="ew")
        ttk.Button(sf, text="Select all", command=lambda: self.lb_src.selection_set(0, "end")).grid(row=0, column=1, padx=(6, 0), sticky="n")
        ttk.Button(sf, text="Clear", command=lambda: self.lb_src.selection_clear(0, "end")).grid(row=0, column=2, padx=(4, 0), sticky="n")

        df = ttk.LabelFrame(t, text="Download only: save each source into its own folder, push it yourself later", padding=6)
        df.grid(row=3, column=0, sticky="ew", pady=8)
        df.columnconfigure(1, weight=1)
        self.v_export = tk.BooleanVar(value=False)
        self.v_export_dir = tk.StringVar(value=os.path.join(os.path.dirname(self.config_path), "backup"))
        ttk.Checkbutton(df, text="Download only (nothing is uploaded)", variable=self.v_export).grid(row=0, column=0, sticky="w")
        ttk.Entry(df, textvariable=self.v_export_dir).grid(row=0, column=1, sticky="ew", padx=6)
        ttk.Button(df, text="Choose…", command=lambda: self.v_export_dir.set(
            filedialog.askdirectory(title="Save to folder") or self.v_export_dir.get())).grid(row=0, column=2)
        self.btn_open = ttk.Button(df, text="Open folder", state="disabled",
                                   command=lambda: open_folder(self.last_export))
        self.btn_open.grid(row=0, column=3, padx=(6, 0))
        self.last_export = ""
        self.v_export.trace_add("write", lambda *a: self._export_toggled())

        self.run_log = self._log_box(t, 14)
        self.run_log.grid(row=4, column=0, sticky="nsew")

    def _export_toggled(self):
        on = self.v_export.get()
        self.btn_run.configure(text="Download" if on else "Run backup")
        self.chk_dry.configure(state="disabled" if on else "normal")

    def refresh_run_sources(self):
        """Keep the Run tab's source list in step with Settings, remembering what was selected."""
        chosen = {self.lb_src.get(i) for i in self.lb_src.curselection()}
        self.lb_src.delete(0, "end")
        for i, s in enumerate(self.cfg.get("sources", [])):
            self.lb_src.insert("end", s.get("name", ""))
            if s.get("name") in chosen:
                self.lb_src.selection_set(i)

    def start_run(self):
        if self.running:
            return
        self.save()
        try:
            cfg = load_config(self.config_path)
        except Exception as e:
            return messagebox.showerror("Config", str(e))
        export_mode = self.v_export.get()
        dry = self.v_dry.get() and not export_mode
        no_repo = not (export_mode or dry or has_backup_repo(cfg))
        if no_repo:   # no GitHub backup repo set up: save to the local backup folder instead of failing
            export_mode = True
        pick = self.v_run_grab.get()
        grab = None if pick == USE_SETTINGS else pick
        only = [self.lb_src.get(i) for i in self.lb_src.curselection()] or None
        issues = problems(only_chosen(cfg, only), need_backup_repo=not (dry or export_mode))
        if issues:
            return self.log(self.run_log, "Fix these in Settings first:\n" + "\n".join("  - " + i for i in issues))
        base = os.path.dirname(self.config_path)
        preview = os.path.join(base, "preview")
        export_dir = os.path.abspath(os.path.join(base, self.v_export_dir.get().strip() or "backup"))
        self.running = True
        self.btn_run.configure(state="disabled")
        what = "download" if export_mode else ("dry run" if dry else "backup")
        if no_repo:
            self.log(self.run_log, "No backup repo set, so saving to a local folder instead (one folder per source): "
                                   + export_dir)
        self.log(self.run_log, f"--- {what} started ({', '.join(only) if only else 'all sources'}) ---")
        w = _Writer(self.q, self.run_log)

        def job():
            kind = None
            with contextlib.redirect_stdout(w):
                try:
                    if export_mode:
                        export(cfg, export_dir, grab, only)
                        kind = ("export", export_dir)
                    else:
                        run(cfg, dry, preview if dry else None, grab, only)
                        kind = ("preview", preview) if dry else None
                    print("Done.")
                except SystemExit as e:
                    print(e)
                except Exception:
                    print(redact(traceback.format_exc(), cfg))
            return kind

        def finished(res, err):
            self.running = False
            self.btn_run.configure(state="normal")
            if res and res[0] == "preview":
                self.v_local.set(res[1])
            elif res and res[0] == "export":
                self.last_export = res[1]
                self.btn_open.configure(state="normal")

        self.bg(job, finished)

    # ---- Upload tab
    def _build_upload(self):
        t = ttk.Frame(self.nb, padding=10)
        self.nb.add(t, text="Upload by hand")
        t.columnconfigure(1, weight=1)
        t.rowconfigure(10, weight=1)
        self.u = {k: tk.StringVar(value=d) for k, d in (("source", ""), ("folder", ""), ("bbox_format", "xyxy_px"),
                                                       ("split", ""), ("labels", ""), ("c_image", "image"),
                                                       ("c_class", "class"), ("c_bbox", "xmin,ymin,xmax,ymax"))}
        self.upload_paths: list[str] = []
        ttk.Label(t, text="Send images (and optionally a labels file) straight into the backup repo.").grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(t, text="Source / project name").grid(row=1, column=0, sticky="w", pady=3)
        self.cb_source = ttk.Combobox(t, textvariable=self.u["source"])
        self.cb_source.grid(row=1, column=1, sticky="ew", pady=3)
        self.cb_source.configure(postcommand=lambda: self.cb_source.configure(
            values=[s["name"] for s in self.cfg["sources"] if s.get("name")]))
        ttk.Label(t, text="Backup folder (blank = name)").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(t, textvariable=self.u["folder"]).grid(row=2, column=1, sticky="ew")
        ttk.Label(t, text="Box format").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Combobox(t, textvariable=self.u["bbox_format"], values=BBOX_FORMATS, state="readonly").grid(row=3, column=1, sticky="ew")
        ttk.Label(t, text="Split (optional)").grid(row=4, column=0, sticky="w", pady=3)
        ttk.Entry(t, textvariable=self.u["split"]).grid(row=4, column=1, sticky="ew")

        ttk.Label(t, text="Images").grid(row=5, column=0, sticky="nw", pady=3)
        self.lst = tk.Listbox(t, height=4)
        self.lst.grid(row=5, column=1, sticky="ew")
        ib = ttk.Frame(t)
        ib.grid(row=5, column=2, padx=6, sticky="n")
        ttk.Button(ib, text="Add images…", command=self.add_images).pack(fill="x")
        ttk.Button(ib, text="Clear", command=self.clear_images).pack(fill="x", pady=2)

        ttk.Label(t, text="Labels file (optional)").grid(row=6, column=0, sticky="w", pady=3)
        ttk.Entry(t, textvariable=self.u["labels"]).grid(row=6, column=1, sticky="ew")
        ttk.Button(t, text="Browse…", command=self.pick_labels).grid(row=6, column=2, padx=6)
        lc = ttk.Frame(t)
        lc.grid(row=7, column=1, sticky="ew")
        for lab, key, w in (("image col", "c_image", 8), ("class col", "c_class", 8), ("box cols", "c_bbox", 22)):
            ttk.Label(lc, text=lab).pack(side="left")
            ttk.Entry(lc, textvariable=self.u[key], width=w).pack(side="left", padx=(2, 10))
        ttk.Label(t, text=".csv / .xlsx with those columns, or .json: [{\"image\",\"class\",\"bbox\":[…]}]. "
                          "Leave the labels file empty to upload the images only.",
                  foreground="#666", wraplength=540, justify="left").grid(row=8, column=1, sticky="w")
        self.btn_up = ttk.Button(t, text="Upload to backup", command=self.start_upload)
        self.btn_up.grid(row=9, column=2, padx=6, pady=(8, 0), sticky="e")
        self.up_log = self._log_box(t, 8)
        self.up_log.grid(row=10, column=0, columnspan=3, sticky="nsew", pady=(8, 0))

    def add_images(self):
        ps = filedialog.askopenfilenames(title="Choose images", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"), ("All", "*.*")])
        for p in ps:
            if p not in self.upload_paths:
                self.upload_paths.append(p)
                self.lst.insert("end", p)

    def clear_images(self):
        self.upload_paths.clear()
        self.lst.delete(0, "end")

    def pick_labels(self):
        p = filedialog.askopenfilename(title="Labels file", filetypes=[("Labels", "*.csv *.xlsx *.xls *.json"), ("All", "*.*")])
        if p:
            self.u["labels"].set(p)

    def start_upload(self):
        if self.running:
            return
        source = self.u["source"].get().strip()
        if not source or not self.upload_paths:
            return self.log(self.up_log, "Enter a source name and add at least one image.")
        self.save()
        try:
            cfg = load_config(self.config_path)
        except Exception as e:
            return messagebox.showerror("Config", str(e))
        issues = problems({**cfg, "sources": cfg.get("sources") or [{"name": "x", "type": "github", "repo": "x", "datasets": [{"images": "x"}]}]})
        issues = [i for i in issues if i.startswith("backup")]
        if issues:
            return self.log(self.up_log, "Fix these in Settings first:\n" + "\n".join("  - " + i for i in issues))
        paths, lpath = list(self.upload_paths), self.u["labels"].get().strip()
        bbox_cols = [c.strip() for c in self.u["c_bbox"].get().split(",") if c.strip()]
        args = (self.u["bbox_format"].get(), self.u["split"].get().strip(), self.u["folder"].get().strip() or None)
        icol, ccol = self.u["c_image"].get().strip(), self.u["c_class"].get().strip()
        br = cfg["backup_repo"]
        self.running = True
        self.btn_up.configure(state="disabled")
        self.log(self.up_log, f"Uploading {len(paths)} image(s) from {source!r} ...")

        def job():
            files = []
            for p in paths:
                with open(p, "rb") as f:
                    files.append((os.path.basename(p), f.read()))
            labels = load_label_file(lpath, bbox_cols, icol, ccol) if lpath else []
            repo = GitHubRepo(br["repo"], br["token"], br.get("branch", "main"))
            return ingest(repo, cfg, files, labels, source, *args)

        def finished(res, err):
            self.running = False
            self.btn_up.configure(state="normal")
            if err:
                self.log(self.up_log, f"Failed: {redact(err, cfg)}")
            else:
                self.log(self.up_log, "Done: " + ", ".join(f"{k}={v}" for k, v in res.items()))
                self.clear_images()

        self.bg(job, finished)

    # ---- Browse tab
    def _build_browse(self):
        t = ttk.Frame(self.nb, padding=10)
        self.nb.add(t, text="Browse backup")
        t.columnconfigure(0, weight=1)
        t.rowconfigure(2, weight=1)
        top = ttk.Frame(t)
        top.grid(row=0, column=0, sticky="ew")
        self.v_from = tk.StringVar(value="repo")
        self.v_local = tk.StringVar(value=os.path.join(os.path.dirname(self.config_path), "preview"))
        ttk.Radiobutton(top, text="Backup repo on GitHub", variable=self.v_from, value="repo").pack(side="left")
        ttk.Radiobutton(top, text="Local folder:", variable=self.v_from, value="local").pack(side="left", padx=(12, 2))
        ttk.Entry(top, textvariable=self.v_local, width=36).pack(side="left")
        ttk.Button(top, text="…", width=3, command=lambda: self.v_local.set(filedialog.askdirectory() or self.v_local.get())).pack(side="left")
        self.btn_load = ttk.Button(top, text="Load", command=self.load_browse)
        self.btn_load.pack(side="right")
        self.lbl_totals = ttk.Label(t, text="Not loaded yet.")
        self.lbl_totals.grid(row=1, column=0, sticky="w", pady=6)
        ex = ttk.Frame(t)
        ex.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(ex, text="Export the backup repo to this computer:").pack(side="left")
        self.v_layout = tk.StringVar(value="mirror")
        ttk.Combobox(ex, textvariable=self.v_layout, values=LAYOUTS, state="readonly", width=11).pack(side="left", padx=6)
        self.v_bzip = tk.BooleanVar(value=False)
        ttk.Checkbutton(ex, text="one .zip", variable=self.v_bzip).pack(side="left")
        self.btn_bexport = ttk.Button(ex, text="Export…", command=self.start_backup_export)
        self.btn_bexport.pack(side="left", padx=8)
        self.lbl_bexport = ttk.Label(ex, text="Select rows in “By source folder” to export only those.", foreground="#666")
        self.lbl_bexport.pack(side="left")
        inner = ttk.Notebook(t)
        inner.grid(row=2, column=0, sticky="nsew")
        self.trees = {}
        for key, title in (("folder", "By source folder"), ("class", "By class"), ("unlabeled", "Images without labels")):
            fr = ttk.Frame(inner)
            tv = ttk.Treeview(fr, show="headings")
            sb = ttk.Scrollbar(fr, orient="vertical", command=tv.yview)
            tv.configure(yscrollcommand=sb.set)
            tv.pack(side="left", fill="both", expand=True)
            sb.pack(side="right", fill="y")
            inner.add(fr, text=title)
            self.trees[key] = tv

    @staticmethod
    def fill_tree(tv, df, limit=3000):
        tv.delete(*tv.get_children())
        tv["columns"] = list(df.columns)
        for c in df.columns:
            tv.heading(c, text=str(c))
            tv.column(c, width=120, anchor="w")
        for row in df.head(limit).itertuples(index=False):
            tv.insert("", "end", values=[str(x) for x in row])

    def start_backup_export(self):
        self.save()
        try:
            cfg = load_config(self.config_path)
        except Exception as e:
            return messagebox.showerror("Config", str(e))
        tv = self.trees["folder"]
        cols = list(tv["columns"])
        names = [tv.item(i, "values")[cols.index("folder")] for i in tv.selection()] if "folder" in cols else []
        zipped = self.v_bzip.get()
        if zipped:
            out = filedialog.asksaveasfilename(defaultextension=".zip", filetypes=[("Zip file", "*.zip")],
                                               initialfile="backup-export.zip")
        else:
            out = filedialog.askdirectory(title="Choose an empty folder to export into")
        if not out:
            return
        layout = self.v_layout.get()

        def job():
            return export_backup(cfg, out, names or None, layout, zipped)

        def finished(res, err):
            self.btn_bexport.configure(state="normal")
            if err:
                return self.lbl_bexport.configure(text=f"Export failed: {redact(str(err), cfg)}")
            n = sum(f["images"] for f in res["folders"].values())
            note = f" ({res['missing']} missing)" if res["missing"] else ""
            self.lbl_bexport.configure(text=f"Exported {n} images{note} to {res['path']}")
            if not zipped:
                open_folder(res["path"])

        self.btn_bexport.configure(state="disabled")
        self.lbl_bexport.configure(text="Exporting… (downloads the whole backup repo)")
        self.bg(job, finished)

    def load_browse(self):
        from_repo = self.v_from.get() == "repo"
        local = self.v_local.get().strip()
        if from_repo:
            self.save()
            try:
                cfg = load_config(self.config_path)
            except Exception as e:
                return messagebox.showerror("Config", str(e))
            br = cfg["backup_repo"]
            if not (br.get("repo") and br.get("token")):
                return self.lbl_totals.configure(text="Set the backup repo and token in Settings first.")

        def job():
            if from_repo:
                ann, imgs = load_existing(GitHubRepo(br["repo"], br["token"], br.get("branch", "main")))
                if ann is None:
                    raise RuntimeError("the backup repo has no data yet")
            else:
                ann, imgs = load_tables(local)
            return ann, imgs, summarize(ann, imgs)

        def finished(res, err):
            self.btn_load.configure(state="normal")
            if err:
                return self.lbl_totals.configure(text=f"Could not load: {err}")
            ann, imgs, (pf, pc, un) = res
            self.lbl_totals.configure(text=f"{len(imgs)} images · {len(ann)} boxes · {ann['class_name'].nunique()} classes · "
                                           f"{len(un)} images without labels")
            self.fill_tree(self.trees["folder"], pf)
            self.fill_tree(self.trees["class"], pc)
            self.fill_tree(self.trees["unlabeled"], un)

        self.btn_load.configure(state="disabled")
        self.lbl_totals.configure(text="Loading…")
        self.bg(job, finished)


def settings_folder(src: dict) -> str:
    from .schema import safe_folder
    return "images/" + safe_folder(src.get("folder") or src.get("name") or "") + "/"


def main():
    ap = argparse.ArgumentParser(description="Image data backup desktop app")
    ap.add_argument("--config", default="config.yaml")
    App(ap.parse_args().config).mainloop()


if __name__ == "__main__":
    main()
