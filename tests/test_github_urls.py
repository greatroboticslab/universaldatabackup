import io, os, tempfile, zipfile
import pandas as pd
import pytest
from PIL import Image

from backup import sources
from backup.export import export
from backup.github_url import parse_github_url
from backup.merge import merge
from tests.test_export import FakeZip


def png(color, size=(100, 50)):
    b = io.BytesIO(); Image.new("RGB", size, color).save(b, "PNG"); return b.getvalue()


def make_zip(files: dict, top="org-repo-abc123/") -> bytes:
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf:
        for path, data in files.items():
            zf.writestr(top + path, data)
    return z.getvalue()


REPO = {
    "README.md": "hi", "notes.txt": "x",
    "images/batch1/a.png": png("red"), "images/batch1/b.png": png((0, 0, 200)),
    "images/batch1/cats/c1.png": png("green"), "images/batch1/dogs/d1.png": png("yellow"),
    "images/batch2/z.png": png("purple"),
    "root.png": png("black"), "images/batch1/broken.png": b"not really a png",
}


@pytest.fixture
def net(monkeypatch):
    calls = []
    def fake_get(url, **kw):
        calls.append((url, kw.get("headers", {})))
        return FakeZip(make_zip(REPO))
    monkeypatch.setattr(sources.requests, "get", fake_get)
    return calls


def src(**kw):
    return {"name": "lab", "type": "github", **kw}


def test_folder_url_grabs_only_that_folder_and_keeps_subfolders(net):
    images, rows = sources.fetch_github(src(url="https://github.com/org/repo/tree/main/images/batch1"), tempfile.mkdtemp())
    assert rows == []
    assert sorted(r.rel for r in images) == ["a.png", "b.png", "cats/c1.png", "dogs/d1.png"]   # batch2, README, root.png excluded
    assert net[0][0] == "https://api.github.com/repos/org/repo/zipball/main"
    assert "Authorization" not in net[0][1]                                                    # no token, public repo


def test_repo_url_file_url_and_multiple_urls_share_one_download(net):
    work = tempfile.mkdtemp()
    s = src(token="ghp_x", urls=["https://github.com/org/repo/tree/main/images/batch2",
                                 "https://github.com/org/repo/blob/main/root.png"])
    images, _ = sources.fetch_github(s, work)
    assert sorted(r.rel for r in images) == ["root.png", "z.png"]
    assert len(net) == 1 and net[0][1]["Authorization"] == "Bearer ghp_x"                    # one archive, token sent
    net.clear()
    whole, _ = sources.fetch_github(src(url="org/repo"), tempfile.mkdtemp())
    assert net[0][0] == "https://api.github.com/repos/org/repo/zipball"                       # default branch
    assert "images/batch2/z.png" in {r.rel for r in whole} and "root.png" in {r.rel for r in whole}


def test_only_wanted_files_are_written_to_disk(net):
    work = tempfile.mkdtemp()
    sources.fetch_github(src(url="https://github.com/org/repo/tree/main/images/batch2"), work)
    written = [os.path.join(dp, f) for dp, _, fs in os.walk(work) for f in fs if not f.endswith(".zip")]
    assert [os.path.basename(p) for p in written] == ["z.png"]                                # no README, no other folders


def test_config_ref_is_used_when_url_has_none_and_url_ref_wins_otherwise(net):
    sources.fetch_github(src(url="org/repo", ref="dev"), tempfile.mkdtemp())
    sources.fetch_github(src(url="https://github.com/org/repo/tree/v2/images/batch2", ref="dev"), tempfile.mkdtemp())
    assert net[0][0].endswith("/zipball/dev") and net[1][0].endswith("/zipball/v2")


def test_bad_inputs_fail_clearly(net, monkeypatch):
    with pytest.raises(ValueError, match="not an image"):
        sources.fetch_github(src(url="https://github.com/org/repo/blob/main/README.md"), tempfile.mkdtemp())
    with pytest.raises(RuntimeError, match="no images found"):
        sources.fetch_github(src(url="https://github.com/org/repo/tree/main/does/not/exist"), tempfile.mkdtemp())
    with pytest.raises(ValueError, match="add a GitHub URL"):
        sources.fetch_github(src(), tempfile.mkdtemp())
    with pytest.raises(ValueError, match="not a github.com link"):
        sources.fetch_github(src(url="https://example.com/x"), tempfile.mkdtemp())


def test_private_repo_error_names_the_fix_and_hides_the_token(monkeypatch):
    import requests
    class Denied(FakeZip):
        status_code = 404
        def raise_for_status(self): raise requests.HTTPError("404 Client Error for url: https://api.github.com/x")
    monkeypatch.setattr(sources.requests, "get", lambda *a, **k: Denied(b""))
    with pytest.raises(RuntimeError) as e:
        sources.fetch_github(src(url="org/secret", token="ghp_SECRET"), tempfile.mkdtemp())
    assert "private repo needs a token" in str(e.value) and "ghp_SECRET" not in str(e.value)


def test_unreadable_images_are_skipped_with_a_warning(net, capsys):
    images, _ = sources.fetch_github(src(url="https://github.com/org/repo/tree/main/images/batch1"), tempfile.mkdtemp())
    assert "broken.png" not in {os.path.basename(r.local_path) for r in images}
    assert "1 file(s) with an image extension could not be read" in capsys.readouterr().out


def test_labels_can_be_added_later_and_attach_to_images_already_saved(monkeypatch):
    """Step 1: grab by URL only. Step 2: add a spreadsheet pointer; labels attach, nothing is re-stored."""
    sheet = io.BytesIO()
    pd.DataFrame([{"filename": "a.png", "label": "Cat", "xmin": 10, "ymin": 5, "xmax": 50, "ymax": 25}]).to_excel(sheet, index=False)
    files = dict(REPO, **{"annotations/batch1.xlsx": sheet.getvalue()})
    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: FakeZip(make_zip(files)))
    url = "https://github.com/org/repo/tree/main/images/batch1"
    s1 = src(url=url, folder="lab")
    imgs1, rows1 = sources.fetch_github(s1, tempfile.mkdtemp())
    for r in imgs1: r.folder = "lab"
    ann1, im1, new1 = merge(None, None, [(imgs1, rows1)])
    assert len(ann1) == 0 and not im1.empty and all(p.startswith("images/lab/") for p in new1)
    assert "images/lab/cats/c1.png" in new1

    s2 = dict(s1, columns={"image": "filename", "class": "label", "bbox": ["xmin", "ymin", "xmax", "ymax"]},
              datasets=[{"spreadsheet": "annotations/batch1.xlsx", "images": "images/batch1"}])
    imgs2, rows2 = sources.fetch_github(s2, tempfile.mkdtemp())
    for r in imgs2: r.folder = "lab"
    ann2, im2, new2 = merge(ann1, im1.drop(columns=[], errors="ignore"), [(imgs2, rows2)])
    assert new2 == {} and len(im2) == len(im1)                    # no image stored twice
    assert list(ann2.class_name) == ["Cat"] and ann2.image.iloc[0] == "images/lab/a.png"


def test_export_keeps_folder_structure_end_to_end(net):
    out = tempfile.mkdtemp()
    res = export({"sources": [src(url="https://github.com/org/repo/tree/main/images/batch1")]}, out)
    assert res["lab"]["images"] == 4 and res["lab"]["boxes"] == 0
    assert sorted(os.listdir(f"{out}/lab/images")) == ["a.png", "b.png", "cats", "dogs"]
    assert os.path.exists(f"{out}/lab/images/cats/c1.png")
    tbl = pd.read_csv(f"{out}/lab/images.csv")
    assert "images/cats/c1.png" in set(tbl.image) and not tbl.has_labels.any()


def test_same_path_different_content_gets_a_hash_prefix_inside_subfolders():
    from backup.schema import ImageRecord, sha256_file
    d = tempfile.mkdtemp()
    for n, c in (("p1.png", "red"), ("p2.png", "blue")):
        Image.new("RGB", (10, 10), c).save(f"{d}/{n}")
    mk = lambda n: ImageRecord(sha256_file(f"{d}/{n}"), "", f"{d}/{n}", "s", "", 10, 10, "f", rel="cats/x.png")
    _, _, new = merge(None, None, [([mk("p1.png"), mk("p2.png")], [])])
    paths = sorted(new)
    assert paths[0] == "images/f/cats/x.png" or paths[1] == "images/f/cats/x.png"
    assert any(p.startswith("images/f/cats/") and p.endswith("_x.png") for p in paths)
