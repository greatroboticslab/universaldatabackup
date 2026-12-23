import io, os, zipfile
import pandas as pd
import pytest
from backup import export as ex

ANN = "image,sha256,source,split,class_name,x_center,y_center,width,height,img_w,img_h\n" \
      "images/lab/a.jpg,h1,lab,train,cat,.5,.5,.2,.2,10,10\n" \
      "images/field/sub/b.jpg,h2,field,val,dog,.5,.5,.2,.2,10,10\n"
IMG = "image,sha256,source,folder,split,img_w,img_h,has_labels\n" \
      "images/lab/a.jpg,h1,lab,lab,train,10,10,True\n" \
      "images/field/sub/b.jpg,h2,field,field,val,10,10,True\n" \
      "images/field/gone.jpg,h3,field,field,val,10,10,False\n"


class FakeZip:
    status_code = 200
    def __init__(self, data): self.data = data
    def raise_for_status(self): pass
    def iter_content(self, n): yield self.data


def repo_zip(extra=None):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("o-r-abc/annotations.csv", ANN)
        z.writestr("o-r-abc/images.csv", IMG)
        z.writestr("o-r-abc/images/lab/a.jpg", b"AAA")
        z.writestr("o-r-abc/images/field/sub/b.jpg", b"BBBB")
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return b.getvalue()


@pytest.fixture
def cfg(monkeypatch):
    from backup import sources
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: FakeZip(repo_zip()))
    return {"backup_repo": {"repo": "o/r", "token": "ghp_x"}}


def test_mirror_all(cfg, tmp_path):
    r = ex.export_backup(cfg, str(tmp_path / "o"))
    assert (tmp_path / "o/images/lab/a.jpg").read_bytes() == b"AAA"
    assert (tmp_path / "o/images/field/sub/b.jpg").exists()
    assert (tmp_path / "o/annotations.csv").exists() and (tmp_path / "o/images.csv").exists()
    assert r["missing"] == 1


def test_subset_and_per_source(cfg, tmp_path):
    ex.export_backup(cfg, str(tmp_path / "o"), folders=["field"], layout="per-source")
    assert (tmp_path / "o/field/images/sub/b.jpg").exists()
    assert not (tmp_path / "o/lab").exists()
    t = pd.read_csv(tmp_path / "o/field/images.csv")
    assert list(t["image"]) == ["images/sub/b.jpg", "images/gone.jpg"]
    assert (tmp_path / "o/HOW_TO_PUSH.txt").exists()


def test_zip_and_unknown_folder(cfg, tmp_path):
    r = ex.export_backup(cfg, str(tmp_path / "x.zip"), as_zip=True)
    assert "images/lab/a.jpg" in zipfile.ZipFile(r["path"]).namelist()
    with pytest.raises(SystemExit, match="unknown folder"):
        ex.export_backup(cfg, str(tmp_path / "y"), folders=["nope"])


def test_empty_repo_and_traversal(cfg, tmp_path, monkeypatch):
    from backup import sources
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("o-r-abc/README.md", "x")
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: FakeZip(b.getvalue()))
    with pytest.raises(SystemExit, match="no data yet"):
        ex.export_backup(cfg, str(tmp_path / "e"))
    evil = IMG.replace("images/lab/a.jpg", "images/lab/../../../evil.jpg")
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: FakeZip(repo_zip({"o-r-abc/images.csv": evil, "o-r-abc/images/lab/../../../evil.jpg": b"x"})))
    with pytest.raises(ValueError):
        ex.export_backup(cfg, str(tmp_path / "t"))
    assert not (tmp_path / "evil.jpg").exists()
