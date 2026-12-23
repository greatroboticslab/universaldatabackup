import io, json, os, tempfile, zipfile
import pandas as pd
import pytest
from PIL import Image

from backup import sources
from backup.config import problems
from backup.export import export
from backup.rawparse import parse_export_dir
from tests.test_export import FakeZip


def save(path, color, size=(100, 50)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, color).save(path)


def coco(images, annotations, cats=("rf-project", "cat", "dog")):
    return json.dumps({"categories": [{"id": i, "name": n} for i, n in enumerate(cats)],
                       "images": images, "annotations": annotations})


# ------------------------------------------------------------------ parser: layouts we can't see in advance
def test_coco_per_split_with_unlabeled_images_and_dummy_category():
    d = tempfile.mkdtemp()
    save(f"{d}/train/a.jpg", "red"); save(f"{d}/train/b.jpg", "blue"); save(f"{d}/valid/c.jpg", "green")
    open(f"{d}/train/_annotations.coco.json", "w").write(coco(
        [{"id": 0, "file_name": "a.jpg", "width": 100, "height": 50}, {"id": 1, "file_name": "b.jpg", "width": 100, "height": 50}],
        [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [10, 5, 40, 20]}]))            # b.jpg has NO annotation
    open(f"{d}/valid/_annotations.coco.json", "w").write(coco(
        [{"id": 0, "file_name": "c.jpg", "width": 100, "height": 50}], []))
    images, rows = parse_export_dir(d, "src")
    assert sorted(r.rel for r in images) == ["train/a.jpg", "train/b.jpg", "valid/c.jpg"]   # unlabeled ones are kept
    assert {r.rel: r.split for r in images} == {"train/a.jpg": "train", "train/b.jpg": "train", "valid/c.jpg": "val"}
    assert len(rows) == 1 and rows[0]["class_name"] == "cat"
    assert abs(rows[0]["x_center"] - 0.3) < 1e-6 and abs(rows[0]["width"] - 0.4) < 1e-6    # 10,5,40,20 px on 100x50


def test_coco_single_json_with_images_in_a_subfolder_and_names_resolved_by_basename():
    d = tempfile.mkdtemp()
    save(f"{d}/images/x.png", "red")
    open(f"{d}/labels.json", "w").write(coco(
        [{"id": 7, "file_name": "somewhere/else/x.png", "width": 100, "height": 50}],           # path in json doesn't match the disk
        [{"id": 1, "image_id": 7, "category_id": 2, "bbox": [0, 0, 100, 50]}]))
    images, rows = parse_export_dir(d, "src")
    assert [r.rel for r in images] == ["images/x.png"] and rows[0]["class_name"] == "dog"
    assert rows[0]["width"] == 1.0


def test_yolo_folder_boxes_polygons_and_unlabeled():
    d = tempfile.mkdtemp()
    for n, c in (("a", "red"), ("b", "blue"), ("c", "green")):
        save(f"{d}/train/images/{n}.jpg", c)
    os.makedirs(f"{d}/train/labels")
    open(f"{d}/data.yaml", "w").write("names: ['cat', 'dog']\n")
    open(f"{d}/train/labels/a.txt", "w").write("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.1 0.1 0.9\n")      # box, box + confidence
    open(f"{d}/train/labels/b.txt", "w").write("1 0.2 0.2 0.6 0.2 0.6 0.6 0.2 0.6\n\ngarbage line\n")  # polygon, blank, junk
    images, rows = parse_export_dir(d, "src")                                                   # c.jpg has no label file
    assert len(images) == 3 and len(rows) == 3
    poly = [r for r in rows if r["class_name"] == "dog" and abs(r["width"] - 0.4) < 1e-6][0]
    assert abs(poly["x_center"] - 0.4) < 1e-6 and abs(poly["height"] - 0.4) < 1e-6              # polygon -> bounding box


def test_yolo_without_data_yaml_uses_class_numbers_and_label_beside_image():
    d = tempfile.mkdtemp()
    save(f"{d}/p/one.jpg", "red")
    open(f"{d}/p/one.txt", "w").write("3 0.5 0.5 0.1 0.1\n")
    _, rows = parse_export_dir(d, "src")
    assert rows[0]["class_name"] == "3"


def test_plain_folder_of_pictures_and_images_only_mode():
    d = tempfile.mkdtemp()
    save(f"{d}/cats/1.jpg", "red"); save(f"{d}/dogs/deep/2.png", "blue")
    open(f"{d}/notes.txt", "w").write("hi")
    images, rows = parse_export_dir(d, "src")
    assert sorted(r.rel for r in images) == ["cats/1.jpg", "dogs/deep/2.png"] and rows == []
    d2 = tempfile.mkdtemp(); save(f"{d2}/a.jpg", "red")
    open(f"{d2}/a.txt", "w").write("0 0.5 0.5 0.2 0.2\n")
    imgs, rows = parse_export_dir(d2, "src", grab="images")
    assert len(imgs) == 1 and rows == []                                                         # labels ignored on request


def test_a_hostile_coco_file_cannot_pull_in_files_from_outside_the_folder():
    base = tempfile.mkdtemp()
    save(f"{base}/private/secret_photo.jpg", "red")
    root = f"{base}/export"; save(f"{root}/ok.jpg", "blue")
    open(f"{root}/evil.json", "w").write(coco(
        [{"id": 1, "file_name": "../private/secret_photo.jpg", "width": 100, "height": 50}],
        [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 5, 5]}]))
    images, rows = parse_export_dir(root, "src")
    assert [r.rel for r in images] == ["ok.jpg"] and rows == []


def test_unreadable_images_are_skipped_not_fatal(capsys):
    d = tempfile.mkdtemp(); save(f"{d}/good.jpg", "red")
    open(f"{d}/broken.jpg", "wb").write(b"nope")
    images, _ = parse_export_dir(d, "src")
    assert [r.rel for r in images] == ["good.jpg"] and "1 file(s)" in capsys.readouterr().out


# ------------------------------------------------------------------ Roboflow: original images, no version
def rf_zip():
    z = io.BytesIO()
    img = io.BytesIO(); Image.new("RGB", (100, 50), "red").save(img, "JPEG")
    img2 = io.BytesIO(); Image.new("RGB", (100, 50), "blue").save(img2, "JPEG")
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("train/a.jpg", img.getvalue()); zf.writestr("train/unlabeled.jpg", img2.getvalue())
        zf.writestr("train/_annotations.coco.json", coco(
            [{"id": 0, "file_name": "a.jpg", "width": 100, "height": 50}],
            [{"id": 0, "image_id": 0, "category_id": 1, "bbox": [10, 5, 40, 20]}]))
    return z.getvalue()


class Api:
    def __init__(self, status=200, body=None): self.status_code, self._b = status, body or {}
    def json(self): return self._b


def test_roboflow_original_mode_follows_the_sdk_flow_and_keeps_unlabeled_images(monkeypatch):
    seen = {"post": None, "gets": []}
    states = iter([{"ready": False}, {"ready": False}, {"ready": True, "link": "https://dl.example/export.zip"}])

    def post(url, **kw):
        seen["post"] = (url, kw["params"], kw["json"])
        return Api(202, {"link": "EXPORT123"})            # the API returns the export id under the name "link"

    def get(url, **kw):
        seen["gets"].append(url)
        return Api(200, next(states)) if "search/export/" in url else FakeZip(rf_zip())

    sleeps = []
    monkeypatch.setattr(sources.requests, "post", post); monkeypatch.setattr(sources.requests, "get", get)
    monkeypatch.setattr(sources, "_sleep", lambda s: sleeps.append(s))
    cfg = {"name": "mine", "type": "roboflow", "mode": "original", "workspace": "ws", "project": "proj", "api_key": "KEY123"}
    images, rows = sources.fetch_roboflow(cfg, tempfile.mkdtemp())
    url, params, body = seen["post"]
    assert url == "https://api.roboflow.com/ws/search/export" and params == {"api_key": "KEY123"}
    assert body == {"query": "", "format": "coco", "dataset": "proj"}
    assert seen["gets"][:3] == ["https://api.roboflow.com/ws/search/export/EXPORT123"] * 3 and len(sleeps) == 2
    assert seen["gets"][-1] == "https://dl.example/export.zip"
    assert sorted(r.rel for r in images) == ["train/a.jpg", "train/unlabeled.jpg"] and len(rows) == 1   # the unlabeled image survives
    # a custom search query is passed through
    cfg["query"] = "tag:annotate"; states = iter([{"ready": True, "link": "https://dl.example/e.zip"}])
    sources.fetch_roboflow(cfg, tempfile.mkdtemp())
    assert seen["post"][2]["query"] == "tag:annotate"


@pytest.mark.parametrize("code,words", [(401, "key was rejected"), (404, "not found")])
def test_roboflow_original_errors_name_the_problem_without_the_key(monkeypatch, code, words):
    monkeypatch.setattr(sources.requests, "post", lambda url, **kw: Api(code))
    cfg = {"name": "m", "type": "roboflow", "mode": "original", "workspace": "ws", "project": "p", "api_key": "SECRETKEY"}
    with pytest.raises(RuntimeError) as e:
        sources.fetch_roboflow(cfg, tempfile.mkdtemp())
    assert words in str(e.value) and "SECRETKEY" not in str(e.value)


def test_roboflow_original_gives_up_eventually(monkeypatch):
    monkeypatch.setattr(sources.requests, "post", lambda url, **kw: Api(202, {"link": "X"}))
    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: Api(200, {"ready": False}))
    monkeypatch.setattr(sources, "_sleep", lambda s: None); monkeypatch.setattr(sources, "ORIGINAL_MAX_WAITS", 3)
    with pytest.raises(RuntimeError, match="did not finish"):
        sources.fetch_roboflow({"name": "m", "mode": "original", "workspace": "w", "project": "p", "api_key": "k"}, tempfile.mkdtemp())


# ------------------------------------------------------------------ local folders and files
def test_local_source_folder_file_and_spreadsheet_pointer(tmp_path):
    save(f"{tmp_path}/batch1/cats/1.jpg", "red"); save(f"{tmp_path}/batch1/2.jpg", "blue")
    save(f"{tmp_path}/loose/cover.png", "green"); save(f"{tmp_path}/other/s.png", "yellow")
    pd.DataFrame([{"image": "s.png", "class": "Dog", "xmin": 0, "ymin": 0, "xmax": 50, "ymax": 25}]).to_csv(f"{tmp_path}/labels.csv", index=False)
    before = {p: os.path.getmtime(p) for p in map(str, tmp_path.rglob("*.*"))}
    cfg = {"name": "mine", "type": "local",
           "paths": [f"{tmp_path}/batch1", f"{tmp_path}/loose/cover.png"],
           "datasets": [{"spreadsheet": f"{tmp_path}/labels.csv", "images": f"{tmp_path}/other"}]}
    images, rows = sources.fetch_local(cfg, tempfile.mkdtemp())
    assert sorted(r.rel or os.path.basename(r.local_path) for r in images) == ["2.jpg", "cats/1.jpg", "cover.png", "s.png"]
    assert [r["class_name"] for r in rows] == ["Dog"] and abs(rows[0]["width"] - 0.5) < 1e-6
    assert before == {p: os.path.getmtime(p) for p in map(str, tmp_path.rglob("*.*"))}      # nothing on disk was touched


def test_local_source_reads_a_yolo_folder_straight_from_disk_and_exports_it(tmp_path):
    for n, c in (("a", "red"), ("b", "blue")):
        save(f"{tmp_path}/ds/train/images/{n}.jpg", c)
    os.makedirs(f"{tmp_path}/ds/train/labels")
    open(f"{tmp_path}/ds/data.yaml", "w").write("names: ['cat']\n")
    open(f"{tmp_path}/ds/train/labels/a.txt", "w").write("0 0.5 0.5 0.2 0.4\n")
    out = tempfile.mkdtemp()
    res = export({"sources": [{"name": "mine", "type": "local", "path": f"{tmp_path}/ds"}]}, out)
    assert res["mine"]["images"] == 2 and res["mine"]["boxes"] == 1
    t = pd.read_csv(f"{out}/mine/images.csv")
    assert sorted(t.has_labels) == [False, True]                                             # the unlabeled one is still saved


def test_local_source_errors_are_specific(tmp_path):
    save(f"{tmp_path}/a.jpg", "red"); open(f"{tmp_path}/n.txt", "w").write("x")
    w = tempfile.mkdtemp()
    with pytest.raises(FileNotFoundError, match="path not found"):
        sources.fetch_local({"name": "m", "paths": [f"{tmp_path}/nope"]}, w)
    with pytest.raises(ValueError, match="not an image file"):
        sources.fetch_local({"name": "m", "paths": [f"{tmp_path}/n.txt"]}, w)
    with pytest.raises(ValueError, match="add a folder or image path"):
        sources.fetch_local({"name": "m"}, w)
    with pytest.raises(FileNotFoundError, match="spreadsheet not found on this computer"):
        sources.fetch_local({"name": "m", "paths": [str(tmp_path)], "datasets": [{"spreadsheet": f"{tmp_path}/x.xlsx", "images": str(tmp_path)}]}, w)
    with pytest.raises(RuntimeError, match="no images found"):
        sources.fetch_local({"name": "m", "paths": [str(tmp_path / "empty")]}, w) if os.makedirs(tmp_path / "empty") is None else None


def test_validation_for_local_and_original(tmp_path):
    ok = lambda s: problems({"sources": [s]}, need_backup_repo=False)
    assert ok({"name": "a", "type": "local", "paths": [str(tmp_path)]}) == []
    assert "path not found on this computer" in ok({"name": "a", "type": "local", "paths": [str(tmp_path / "x")]})[0]
    assert "add a folder or image path" in ok({"name": "a", "type": "local"})[0]
    base = {"name": "a", "type": "roboflow", "workspace": "w", "project": "p", "api_key": "k"}
    assert "version is empty" in ok(base)[0]                                  # a versioned download needs a version ...
    assert ok({**base, "mode": "original"}) == []                             # ... original images do not
    assert "project is empty" in ok({**base, "mode": "original", "project": ""})[0]
    assert "mode must be" in ok({**base, "mode": "weird", "version": 1})[0]


def test_roboflow_original_retries_with_dataset_filter_on_query_syntax_error(monkeypatch):
    posts = []

    def post(url, **kw):
        posts.append(kw["json"])
        if len(posts) == 1:
            return Api(400, {"error": "Invalid RoboQL syntax at line 1, column 29"})
        return Api(202, {"link": "E1"})

    def get(url, **kw):
        return Api(200, {"ready": True, "link": "https://dl.example/e.zip"}) if "search/export/" in url else FakeZip(rf_zip())

    monkeypatch.setattr(sources.requests, "post", post); monkeypatch.setattr(sources.requests, "get", get)
    monkeypatch.setattr(sources, "_sleep", lambda s: None)
    cfg = {"name": "m", "type": "roboflow", "mode": "original", "workspace": "ws", "project": "proj",
           "api_key": "K", "query": "*"}
    sources.fetch_roboflow(cfg, tempfile.mkdtemp(), "images_and_labels")
    assert posts[0] == {"query": "", "format": "coco", "dataset": "proj"}      # "*" is normalised to "everything"
    assert posts[1] == {"query": "dataset:proj", "format": "coco"}


def make_jpg(seed):
    import io
    from PIL import Image
    b = io.BytesIO(); Image.new("RGB", (8, 8), (hash(seed) % 255, 9, 9)).save(b, "JPEG"); return b.getvalue()


def test_roboflow_original_also_downloads_unassigned_images(monkeypatch):
    posts, gets = [], []

    def post(url, **kw):
        posts.append((url, kw["json"]))
        if url.endswith("/search/export"):
            return Api(202, {"link": "E1"})
        everything = [{"id": f"id{i:04d}xyz", "filename": f"p{i}.jpg", "url": f"https://signed.example/{i}.jpg"} for i in range(4)]
        res = [r for r in everything if r["id"] in ("id0000xyz", "id0001xyz")] if kw["json"].get("in_dataset") else everything
        return Api(200, {"total": len(res), "results": res})

    def get(url, **kw):
        gets.append((url, kw))
        if "search/export/" in url:
            return Api(200, {"ready": True, "link": "https://dl.example/e.zip"})
        if url.startswith("https://signed.example"):
            return type("R", (), {"content": make_jpg(url), "raise_for_status": lambda self: None})()
        return FakeZip(rf_zip())

    monkeypatch.setattr(sources.requests, "post", post); monkeypatch.setattr(sources.requests, "get", get)
    monkeypatch.setattr(sources, "_sleep", lambda s: None)
    cfg = {"name": "m", "type": "roboflow", "mode": "original", "workspace": "ws", "project": "proj",
           "api_key": "K", "include_unassigned": True}
    images, rows = sources.fetch_roboflow(cfg, tempfile.mkdtemp(), "images_and_labels")
    signed = [g for g in gets if g[0].startswith("https://signed.example")]
    assert len(signed) == 2 and all("params" not in k and "headers" not in k for _, k in signed)   # key never sent there
    assert sum(1 for i in images if "unassigned" in i.local_path) == 2
