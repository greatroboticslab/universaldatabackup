import os, tempfile
import pandas as pd
import pytest
from PIL import Image

from backup import cli, export as export_mod
from backup.sources import parse_yolo_dir


def make_yolo(root, color, names=("a.jpg", "b.jpg"), distinct=True):
    os.makedirs(f"{root}/train/images"); os.makedirs(f"{root}/train/labels")
    open(f"{root}/data.yaml", "w").write("names: ['cat']\n")
    base = Image.new("RGB", (1, 1), color).getpixel((0, 0))
    for i, n in enumerate(names):
        px = tuple((c + 37 * i) % 256 for c in base) if distinct else base   # different pictures => different bytes
        Image.new("RGB", (100, 50), px).save(f"{root}/train/images/{n}")
        open(f"{root}/train/labels/{os.path.splitext(n)[0]}.txt", "w").write("0 0.5 0.5 0.2 0.4\n")


class FakeZip:
    """Stands in for requests' streamed response to a GitHub zipball download."""
    status_code = 200
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def iter_content(self, n): yield self.data


@pytest.fixture
def cfg(monkeypatch):
    d = tempfile.mkdtemp()
    sets = {}
    for name, color in (("alpha", "red"), ("beta", "blue"), ("gamma", "green")):
        make_yolo(f"{d}/{name}", color)
        sets[name] = f"{d}/{name}"

    def fake(src, work, grab="images_and_labels"):
        if src["name"] == "broken":
            raise RuntimeError("404 for url https://x?api_key=SECRETKEY99")
        return parse_yolo_dir(sets[src["name"]], src["name"], grab)

    monkeypatch.setitem(cli.FETCHERS, "roboflow", fake)
    monkeypatch.setattr(cli, "GitHubRepo", lambda *a, **k: pytest.fail("export must never touch the backup repo"))
    rf = lambda n, **kw: {"name": n, "type": "roboflow", "workspace": "w", "project": "p", "version": 1,
                          "api_key": "SECRETKEY99", **kw}
    return {"sources": [rf("alpha"), rf("beta", folder="Beta Project"), rf("gamma", folder="alpha"), rf("broken")]}


def test_each_source_gets_its_own_folder(cfg):
    out = tempfile.mkdtemp()
    res = export_mod.export(cfg, out)                 # note: no backup_repo in the config at all
    assert sorted(res) == ["Beta_Project", "alpha"]   # folder names sanitised; gamma shares alpha's folder
    assert sorted(os.listdir(f"{out}/Beta_Project")) == ["annotations.csv", "annotations.xlsx", "classes.txt", "images", "images.csv"]
    assert sorted(os.listdir(f"{out}/Beta_Project/images")) == ["a.jpg", "b.jpg"]
    # alpha + gamma saved together in one folder; same file names with different pictures both survive
    assert len(os.listdir(f"{out}/alpha/images")) == 4
    ann = pd.read_csv(f"{out}/Beta_Project/annotations.csv")
    assert set(ann.image) == {"images/a.jpg", "images/b.jpg"} and set(ann.source) == {"beta"}
    assert all(os.path.exists(f"{out}/Beta_Project/{p}") for p in ann.image)   # table paths resolve inside the folder
    assert res["Beta_Project"]["images"] == 2 and res["Beta_Project"]["boxes"] == 2
    # push instructions list the folders
    help_text = open(f"{out}/HOW_TO_PUSH.txt").read()
    assert "git push -u origin main" in help_text and "Beta_Project" in help_text and "alpha" in help_text


def test_only_filter_and_unknown_names(cfg, capsys):
    out = tempfile.mkdtemp()
    res = export_mod.export(cfg, out, only=["beta"])
    assert list(res) == ["Beta_Project"] and not os.path.exists(f"{out}/alpha")
    with pytest.raises(SystemExit) as e:
        export_mod.export(cfg, out, only=["nope"])
    assert "unknown source" in str(e.value) and "alpha" in str(e.value)


def test_images_only_grab_and_broken_source_is_skipped_and_redacted(cfg, capsys):
    out = tempfile.mkdtemp()
    res = export_mod.export(cfg, out, grab="images")
    text = capsys.readouterr().out
    assert "FAILED" in text and "SECRETKEY99" not in text            # broken source reported, key masked
    assert res["Beta_Project"]["boxes"] == 0
    assert not pd.read_csv(f"{out}/Beta_Project/images.csv").has_labels.any()


def test_rerun_is_safe_and_big_files_are_flagged(cfg, monkeypatch, capsys):
    out = tempfile.mkdtemp()
    export_mod.export(cfg, out, only=["beta"])
    monkeypatch.setattr(export_mod, "MAX_FILE", 10)                  # pretend anything over 10 bytes is too big
    res = export_mod.export(cfg, out, only=["beta"])                 # second run over the same folder
    assert sorted(os.listdir(f"{out}/Beta_Project/images")) == ["a.jpg", "b.jpg"]
    assert len(res["Beta_Project"]["too_big"]) == 2 and "over 95 MB" in capsys.readouterr().out


def test_config_problems_stop_export_early():
    with pytest.raises(SystemExit) as e:
        export_mod.export({"sources": []}, tempfile.mkdtemp())
    assert "no sources configured" in str(e.value)


def test_all_sources_failing_saves_nothing(cfg):
    out = tempfile.mkdtemp()
    with pytest.raises(SystemExit) as e:
        export_mod.export(cfg, out, only=["broken"])
    assert "nothing to save" in str(e.value) and not os.path.exists(f"{out}/HOW_TO_PUSH.txt")


def test_cli_export_subcommand(cfg, monkeypatch):
    import sys
    from backup import config as config_mod
    out = tempfile.mkdtemp()
    monkeypatch.setattr(config_mod, "load_config", lambda p: cfg)
    monkeypatch.setattr(cli, "load_config", lambda p: cfg)
    monkeypatch.setattr(sys, "argv", ["cli", "export", out, "--only", "beta"])
    cli.main()
    assert os.path.exists(f"{out}/Beta_Project/images/a.jpg")


def test_identical_files_are_reported_not_silently_dropped(monkeypatch, capsys):
    d = tempfile.mkdtemp()
    make_yolo(f"{d}/dup", "red", distinct=False)                     # a.jpg and b.jpg are byte-identical
    monkeypatch.setitem(cli.FETCHERS, "roboflow", lambda s, w, g="x": parse_yolo_dir(f"{d}/dup", s["name"], g))
    src = {"name": "dup", "type": "roboflow", "workspace": "w", "project": "p", "version": 1, "api_key": "kkkk"}
    out = tempfile.mkdtemp()
    res = export_mod.export({"sources": [src]}, out)
    assert res["dup"]["images"] == 1 and res["dup"]["duplicates_skipped"] == 1
    assert "skipped because another file in this folder has identical contents" in capsys.readouterr().out


def test_github_repo_end_to_end_through_the_real_fetcher(monkeypatch):
    """Real fetch_github + spreadsheet parsing + export; only the HTTP download is faked.
    GitHub zipballs wrap everything in one top-level folder named owner-repo-<sha>."""
    import io, zipfile
    from backup import sources
    from backup.export import export

    def png(color):
        b = io.BytesIO(); Image.new("RGB", (100, 50), color).save(b, "PNG"); return b.getvalue()

    sheet = io.BytesIO()
    pd.DataFrame([{"filename": "x.png", "label": "Cat", "xmin": 10, "ymin": 5, "xmax": 50, "ymax": 25},
                  {"filename": "y.png", "label": "dog", "xmin": 0, "ymin": 0, "xmax": 100, "ymax": 50}]
                 ).to_excel(sheet, index=False)
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf:
        top = "org-repo-abc123/"
        zf.writestr(top + "annotations/batch1.xlsx", sheet.getvalue())
        zf.writestr(top + "images/batch1/x.png", png("red"))
        zf.writestr(top + "images/batch1/y.png", png("blue"))
        zf.writestr(top + "images/batch1/unlisted.png", png("green"))   # in the folder, not in the sheet
        zf.writestr(top + "README.md", "hello")
    asked = []

    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: asked.append(url) or FakeZip(z.getvalue()))
    src = {"name": "lab", "type": "github", "repo": "org/repo", "ref": "main",
           "columns": {"image": "filename", "class": "label", "bbox": ["xmin", "ymin", "xmax", "ymax"]},
           "datasets": [{"spreadsheet": "annotations/batch1.xlsx", "images": "images/batch1"}]}
    cfg = {"sources": [src], "classes": {"cat": ["Cat"]}}

    out = tempfile.mkdtemp()
    res = export(cfg, out)                                            # labels + images
    assert asked == ["https://api.github.com/repos/org/repo/zipball/main"]
    assert res["lab"]["images"] == 2 and res["lab"]["boxes"] == 2     # only the images the sheet lists
    ann = pd.read_csv(f"{out}/lab/annotations.csv")
    assert sorted(ann.class_name) == ["cat", "dog"]                   # alias applied
    assert sorted(os.listdir(f"{out}/lab/images")) == ["x.png", "y.png"]
    cat = ann[ann.class_name == "cat"].iloc[0]
    assert abs(cat.x_center - 0.3) < 1e-6 and abs(cat.width - 0.4) < 1e-6   # 10,5,50,25 px on 100x50 -> YOLO

    out2 = tempfile.mkdtemp()
    res2 = export(cfg, out2, grab="images")                           # raw images: every image in the folder
    assert res2["lab"]["images"] == 3 and res2["lab"]["boxes"] == 0
    assert "unlisted.png" in os.listdir(f"{out2}/lab/images")


def test_main_without_backup_repo_saves_to_backup_folder(cfg, monkeypatch, tmp_path):
    import sys, yaml, main
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"sources": [s for s in cfg["sources"] if s["name"] == "alpha"]}))
    monkeypatch.setattr(sys, "argv", ["main.py"])
    main.main()
    assert any((tmp_path / "backup" / "alpha").rglob("*.jpg"))


def test_problem_in_unchosen_source_does_not_block(cfg, tmp_path):
    from backup import export as ex
    cfg["sources"].append({"name": "half-set-up", "type": "roboflow", "workspace": "w"})   # incomplete, not chosen
    res = ex.export(cfg, str(tmp_path / "o"), None, ["alpha"])
    assert "alpha" in res
