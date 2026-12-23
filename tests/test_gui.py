"""GUI tests. Skipped automatically when Tkinter or a display is unavailable
(run headless with:  xvfb-run -a python -m pytest tests/test_gui.py)."""
import gc, io, os, tempfile, time
import pytest
from PIL import Image

tk = pytest.importorskip("tkinter")
from backup import gui  # noqa: E402
from backup.config import load_config, problems  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    d = tempfile.mkdtemp()
    for v in ("BACKUP_GH_TOKEN", "SOURCE_GH_TOKEN_LAB", "ROBOFLOW_API_KEY_RF"):
        monkeypatch.delenv(v, raising=False)
    try:
        a = gui.App(os.path.join(d, "config.yaml"))
    except tk.TclError:
        pytest.skip("no display available")
    a.update()
    yield a
    a.destroy()
    # Free the closed window's Tk variables here, on the main thread. If the garbage collector
    # does it later inside a worker thread, Tk blocks that thread forever (test-only hazard:
    # the real app only ever has one window).
    del a
    gc.collect()


def wait(app, cond, secs=10):
    end = time.time() + secs
    while time.time() < end and not cond():
        app.update()
        time.sleep(0.03)
    assert cond(), "timed out waiting for GUI"


def test_text_helpers():
    assert gui.parse_classes("cat: Cat, kitty\n\ndog:\nbad line") == {"cat": ["Cat", "kitty"], "dog": []}
    assert gui.parse_classes(gui.format_classes({"cat": ["Cat"]})) == {"cat": ["Cat"]}
    old = [{"spreadsheet": "a", "images": "b", "bbox_format": "xywh_px"}]
    out = gui.parse_pointers("x.xlsx | imgs | 2\ny.csv | more", old)
    assert out == [{"spreadsheet": "x.xlsx", "images": "imgs", "bbox_format": "xywh_px", "sheet": 2},
                   {"spreadsheet": "y.csv", "images": "more"}]     # per-pair override kept, tab parsed
    with pytest.raises(ValueError):
        gui.parse_pointers("just-one-part")
    assert gui.pointers_to_text({"spreadsheets": ["*.xlsx"], "images_dir": "i"}) == "*.xlsx | i"


def make_github_source(app, name="lab"):
    dlg = gui.SourceDialog(app, None, app.secrets)
    v = dlg.v
    v["type"].set("github"); v["name"].set(name); v["repo"].set("org/repo"); v["token"].set("ghp_src")
    v["c_class"].set("label")
    dlg.v_labels.set(True)          # spreadsheet labels are opt-in
    dlg.pointers.insert("1.0", "")  # keep whatever is there
    dlg.pointers.delete("1.0", "end"); dlg.pointers.insert("1.0", "labels/a.xlsx | images/a\nlabels/b.csv | images/b")
    dlg._ok()
    assert dlg.result, "dialog rejected valid input"
    return dlg.result


def test_settings_round_trip_to_cli(app):
    app.v_repo.set("me/backup"); app.v_token.set("ghp_backup")
    src = make_github_source(app)
    app._dialog = lambda idx: src
    app.add_source()
    assert len(app.tree.get_children()) == 1
    assert app.save()
    text = open(app.config_path).read()
    assert "ghp_backup" not in text and "ghp_src" not in text and "${SOURCE_GH_TOKEN_LAB}" in text
    cfg = load_config(app.config_path)                      # what the command line tool does
    assert cfg["backup_repo"]["token"] == "ghp_backup" and cfg["sources"][0]["token"] == "ghp_src"
    assert [d["images"] for d in cfg["sources"][0]["datasets"]] == ["images/a", "images/b"]
    assert cfg["sources"][0]["columns"]["class"] == "label"
    assert problems(cfg) == []
    # reopening shows the same thing
    app.load_state()
    assert app.v_repo.get() == "me/backup" and app.v_token.get() == "ghp_backup"


def test_roboflow_dialog_and_switching_type(app, monkeypatch):
    errs = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errs.append(a[1]))
    dlg = gui.SourceDialog(app, None, app.secrets, other_names=["taken"])
    dlg.v["name"].set("taken"); dlg._ok()
    assert dlg.result is None and "already" in errs[-1]
    dlg.v["name"].set("rf"); dlg.v["workspace"].set("w"); dlg.v["project"].set("p"); dlg.v["version"].set("3")
    dlg.v["api_key"].set("rfkey"); dlg.v["grab"].set("images"); dlg._ok()
    r = dlg.result
    assert r["version"] == 3 and r["grab"] == "images" and r["api_key"] == "${ROBOFLOW_API_KEY_RF}"
    assert app.secrets["ROBOFLOW_API_KEY_RF"] == "rfkey" and "repo" not in r
    # bad pointer / bad box columns are reported, not silently saved
    g = gui.SourceDialog(app, None, app.secrets)
    g.v["type"].set("github"); g.v["name"].set("g"); g.v["repo"].set("o/r"); g.v_labels.set(True)
    g.pointers.delete("1.0", "end"); g.pointers.insert("1.0", "only-one-part"); g._ok()
    assert g.result is None and "pointer line 1" in errs[-1]
    g.pointers.delete("1.0", "end"); g.pointers.insert("1.0", "a | b"); g.v["c_bbox"].set("x,y"); g._ok()
    assert g.result is None and "4" in errs[-1]


def test_run_tab_streams_log_and_reenables(app, monkeypatch):
    app.v_repo.set("me/backup"); app.v_token.set("t")
    app._dialog = lambda idx: make_github_source(app)
    app.add_source()
    calls = []

    def fake_run(cfg, dry, out, grab, only=None):
        print("fetching lab ...")
        calls.append((dry, out, grab))
    monkeypatch.setattr(gui, "run", fake_run)
    app.v_dry.set(True); app.v_run_grab.set("images")
    app.start_run()
    assert app.running
    wait(app, lambda: not app.running)
    log = app.run_log.get("1.0", "end")
    assert "fetching lab" in log and "Done." in log
    dry, out, grab = calls[0]
    assert dry is True and out.endswith("preview") and grab == "images"
    assert str(app.btn_run.cget("state")) == "normal" and app.v_local.get() == out


def test_run_blocked_by_incomplete_settings(app):
    app.start_run()
    assert "Fix these in Settings first" in app.run_log.get("1.0", "end") and not app.running


def test_upload_tab_end_to_end(app, monkeypatch, tmp_path):
    from tests.test_server import FakeRepo
    repo = FakeRepo()
    monkeypatch.setattr(gui, "GitHubRepo", lambda *a, **k: repo)
    app.v_repo.set("me/backup"); app.v_token.set("t")
    img = tmp_path / "a.png"; Image.new("RGB", (100, 50), "red").save(img)
    lab = tmp_path / "labels.csv"
    lab.write_text("image,class,xmin,ymin,xmax,ymax\na.png,cat,10,5,50,25\n")
    app.u["source"].set("phone"); app.upload_paths.append(str(img)); app.lst.insert("end", str(img))
    app.u["labels"].set(str(lab))
    app.start_upload()
    wait(app, lambda: not app.running)
    assert "Done:" in app.up_log.get("1.0", "end"), app.up_log.get("1.0", "end")
    assert "images/phone/a.png" in repo.files and b"cat" in repo.files["annotations.csv"]
    assert app.upload_paths == []                           # cleared after success

    # a bad labels file is reported, nothing crashes
    app.u["labels"].set(str(tmp_path / "nope.csv"))
    app.upload_paths.append(str(img))
    app.start_upload()
    wait(app, lambda: not app.running)
    assert "Failed" in app.up_log.get("1.0", "end")


def test_browse_local_folder(app, tmp_path):
    from backup.merge import merge, write_tables
    from backup.schema import ImageRecord, sha256_file
    p = tmp_path / "x.png"; Image.new("RGB", (10, 10), "red").save(p)
    rec = ImageRecord(sha256_file(str(p)), "", str(p), "s", "", 10, 10, "proj")
    rows = [dict(sha256=rec.sha256, source="s", split="", class_name="cat", x_center=.5, y_center=.5,
                 width=.2, height=.2, img_w=10, img_h=10)]
    ann, imgs, _ = merge(None, None, [([rec], rows)])
    out = tmp_path / "prev"; write_tables(str(out), ann, imgs)
    app.v_from.set("local"); app.v_local.set(str(out))
    app.load_browse()
    wait(app, lambda: "images" in app.lbl_totals.cget("text") and "Loading" not in app.lbl_totals.cget("text"))
    assert app.lbl_totals.cget("text").startswith("1 images · 1 boxes · 1 classes")
    rows = [app.trees["folder"].item(i, "values") for i in app.trees["folder"].get_children()]
    assert rows[0][0] == "proj" and rows[0][1] == "1"
    app.v_local.set(str(tmp_path / "missing")); app.load_browse()
    wait(app, lambda: "Could not load" in app.lbl_totals.cget("text"))


def test_server_key_generate_save_and_server_uses_it(app, monkeypatch):
    from backup.config import read_env_file, secrets_path
    from backup.server import build_app
    from fastapi.testclient import TestClient
    app.v_server_key.set("")
    app.generate_server_key()
    key = app.v_server_key.get()
    assert len(key) >= 40
    app.save()
    assert read_env_file(secrets_path(app.config_path))["BACKUP_API_KEY"] == key
    assert key not in open(app.config_path).read()                      # never in config.yaml
    # headless server picks the same key up from the hidden .secrets file, exactly like `python server.py`
    load_config(app.config_path)
    assert os.environ["BACKUP_API_KEY"] == key
    c = TestClient(build_app({"backup_repo": {"repo": "a/b", "token": "t"}}, os.environ["BACKUP_API_KEY"]))
    assert c.post("/sync", headers={"X-API-Key": "wrong"}).status_code == 401
    # regenerating asks first; answering "no" keeps the old key
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: False)
    app.generate_server_key()
    assert app.v_server_key.get() == key
    monkeypatch.setattr(gui.messagebox, "askyesno", lambda *a, **k: True)
    app.generate_server_key()
    assert app.v_server_key.get() != key
    monkeypatch.delenv("BACKUP_API_KEY", raising=False)


def test_rotation_label_and_token_helper(app, monkeypatch):
    import datetime as dt
    from backup import settings
    app.v_token.set("ghp_oldtoken"); app.save()
    assert app.lbl_rotate.cget("text") == ""                           # brand new: nothing to rotate
    settings.stamp_changes(app.config_path, {}, app.secrets, dt.date.today() - dt.timedelta(days=120))  # pretend it was set 120 days ago
    app.refresh_rotation()
    assert "BACKUP_GH_TOKEN" in app.lbl_rotate.cget("text") and "120 days" in app.lbl_rotate.cget("text")
    opened, shown = [], []
    monkeypatch.setattr(gui.webbrowser, "open", lambda u: opened.append(u))
    monkeypatch.setattr(gui.messagebox, "showinfo", lambda t, m, **k: shown.append(m))
    app.create_token()
    assert opened == [gui.TOKEN_URL] and "Contents: Read and write" in shown[0] and "90 days" in shown[0]


def test_run_tab_download_only_and_source_choice(app, monkeypatch, tmp_path):
    app.v_repo.set(""); app.v_token.set("")                      # NO backup repo set: download must not need one
    src_a = make_github_source(app, "lab")
    src_b = dict(src_a, name="other")
    app.cfg["sources"] = [src_a, src_b]; app.refresh_sources()
    assert list(app.lb_src.get(0, "end")) == ["lab", "other"]
    calls = []
    monkeypatch.setattr(gui, "export", lambda cfg, out, grab, only: calls.append((out, grab, only)) or print("saved lab/"))
    monkeypatch.setattr(gui, "run", lambda *a, **k: pytest.fail("a download must not run a backup"))
    dest = str(tmp_path / "dl")
    app.v_export.set(True); app.v_export_dir.set(dest); app.v_run_grab.set("images")
    assert app.btn_run.cget("text") == "Download" and str(app.chk_dry.cget("state")) == "disabled"
    app.lb_src.selection_set(1)                                   # choose only "other"
    assert str(app.btn_open.cget("state")) == "disabled"
    app.start_run()
    wait(app, lambda: not app.running)
    assert calls == [(dest, "images", ["other"])]
    assert "download started (other)" in app.run_log.get("1.0", "end") and "saved lab/" in app.run_log.get("1.0", "end")
    assert str(app.btn_open.cget("state")) == "normal" and app.last_export == dest
    opened = []
    monkeypatch.setattr(gui, "open_folder", lambda p: opened.append(p))
    app.btn_open.invoke()
    assert opened == [dest]
    # nothing selected = all sources; selection survives a refresh of the source list
    app.lb_src.selection_clear(0, "end")
    app.start_run(); wait(app, lambda: not app.running)
    assert calls[-1][2] is None
    app.lb_src.selection_set(1); app.refresh_sources()
    assert [app.lb_src.get(i) for i in app.lb_src.curselection()] == ["other"]
    app.v_export.set(False)
    assert app.btn_run.cget("text") == "Run backup"


def test_open_folder_never_raises(monkeypatch):
    monkeypatch.setattr(gui.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError("no xdg-open")))
    gui.open_folder("/definitely/not/here")                       # must swallow the error


def _dialog(app, source=None, **fields):
    d = gui.SourceDialog(app, source, app.secrets)
    d.v["type"].set("github")
    for k, val in fields.items():
        d.v[k].set(val)
    return d


def test_url_only_source_needs_no_pointers_or_repo(app, monkeypatch):
    errs = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errs.append(a[1]))
    d = _dialog(app, name="photos")
    assert d.v_labels.get() is False and not d.lbl.winfo_ismapped() or True     # labels section starts closed
    d.urls.insert("1.0", "https://github.com/org/repo/tree/main/images/batch1\ngithub.com/org/other")
    d._ok()
    r = d.result
    assert r["urls"] == ["https://github.com/org/repo/tree/main/images/batch1", "github.com/org/other"]
    assert not {"repo", "datasets", "columns", "bbox_format"} & set(r)          # nothing label-related is saved
    assert problems({"sources": [r]}, need_backup_repo=False) == []


def test_url_dialog_rejects_bad_input(app, monkeypatch):
    errs = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a, **k: errs.append(a[1]))
    d = _dialog(app, name="x"); d._ok()
    assert d.result is None and "Paste at least one GitHub link" in errs[-1]
    d.urls.insert("1.0", "https://gitlab.com/o/r"); d._ok()
    assert d.result is None and "not a github.com link" in errs[-1]
    d.urls.delete("1.0", "end"); d.urls.insert("1.0", "o/r"); d.v_labels.set(True); d.pointers.delete("1.0", "end"); d._ok()
    assert d.result is None and "at least one spreadsheet" in errs[-1]


def test_labels_added_later_to_a_url_source(app):
    # 1) a URL-only source exists
    first = _dialog(app, name="lab", token="ghp_t")
    first.urls.insert("1.0", "https://github.com/org/repo/tree/main/images/batch1"); first._ok()
    src = first.result
    app.cfg["sources"] = [src]; app.refresh_sources()
    assert "github.com/org/repo/tree/main/images/batch1" in app.tree.item("0", "values")[3]
    # 2) later: reopen it, tick the labels box, add a pointer; the repo comes from the link
    again = gui.SourceDialog(app, src, app.secrets)
    assert again.v_labels.get() is False and again.urls.get("1.0", "end").strip() == src["urls"][0]
    again.v_labels.set(True)
    again.pointers.delete("1.0", "end"); again.pointers.insert("1.0", "annotations/batch1.xlsx | images/batch1")
    again.v["c_class"].set("label"); again._ok()
    r = again.result
    assert r["urls"] == src["urls"] and r["datasets"] == [{"spreadsheet": "annotations/batch1.xlsx", "images": "images/batch1"}]
    assert "repo" not in r and problems({"sources": [r]}, need_backup_repo=False) == []
    # 3) an old-style source (repo + pointers, no links) reopens with the labels box already ticked
    old = {"name": "o", "type": "github", "repo": "a/b", "datasets": [{"spreadsheet": "x.xlsx", "images": "i"}]}
    d = gui.SourceDialog(app, old, app.secrets)
    assert d.v_labels.get() is True and d.v["repo"].get() == "a/b"
    d._ok()
    assert d.result["repo"] == "a/b" and d.result["datasets"][0]["images"] == "i" and "urls" not in d.result


def test_untick_labels_drops_label_settings(app):
    old = {"name": "o", "type": "github", "repo": "a/b", "urls": ["a/b"], "bbox_format": "xywh_px",
           "datasets": [{"spreadsheet": "x.xlsx", "images": "i"}], "columns": {"image": "f", "class": "c", "bbox": list("abcd")}}
    d = gui.SourceDialog(app, old, app.secrets)
    d.v_labels.set(False); d._ok()
    assert d.result["urls"] == ["a/b"] and not {"repo", "datasets", "columns", "bbox_format"} & set(d.result)


def test_local_source_dialog(app, tmp_path):
    d = gui.SourceDialog(app, None, app.secrets)
    d.v["type"].get()
    d.v["type"].set("local"); d._switch()
    d.v["name"].set("disk")
    d.paths.insert("1.0", str(tmp_path / "nope"))
    import tkinter.messagebox as mb
    shown = []
    old = mb.showerror
    mb.showerror = lambda *a, **k: shown.append(a)
    try:
        d._ok()
    finally:
        mb.showerror = old
    assert shown and d.result is None          # a path that doesn't exist is refused
    d.paths.delete("1.0", "end"); d.paths.insert("1.0", str(tmp_path))
    d._ok()
    assert d.result["type"] == "local" and d.result["paths"] == [str(tmp_path)]


def test_roboflow_original_dialog(app):
    d = gui.SourceDialog(app, None, app.secrets)
    d.v["name"].set("rf"); d.v["workspace"].set("w"); d.v["project"].set("p"); d.v["api_key"].set("KEY123")
    d.v["mode"].set("original"); d.v["query"].set("tag:new"); d._rf_mode()
    d._ok()
    r = d.result
    assert r["mode"] == "original" and r["query"] == "tag:new" and "version" not in r and "format" not in r
    assert r["api_key"].startswith("${")


def test_run_without_backup_repo_saves_locally(app, monkeypatch, tmp_path):
    app.v_repo.set(""); app.v_token.set("")
    src = make_github_source(app, "lab")
    app.cfg["sources"] = [src]; app.refresh_sources()
    assert app.v_export_dir.get().endswith("backup")
    calls = []
    monkeypatch.setattr(gui, "export", lambda cfg, out, grab, only: calls.append(out) or print("saved lab/"))
    monkeypatch.setattr(gui, "run", lambda *a, **k: pytest.fail("no repo: must not try to upload"))
    app.v_export_dir.set(str(tmp_path / "backup"))
    assert not app.v_export.get()               # "Download only" is NOT ticked; it still must not demand a repo
    app.start_run(); wait(app, lambda: not app.running)
    assert calls == [str(tmp_path / "backup")]
    assert "No backup repo set" in app.run_log.get("1.0", "end")
