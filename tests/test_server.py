import io, json
from PIL import Image
from fastapi.testclient import TestClient
from backup.server import build_app


class FakeRepo:
    """In-memory stand-in for GitHubRepo."""
    def __init__(self): self.files = {}
    def read_file(self, p): return self.files.get(p)
    def upload(self, files, message, batch=200):
        n = 0
        for p, src in files.items():
            data = src if isinstance(src, bytes) else open(src, "rb").read()
            if self.files.get(p) != data:
                self.files[p] = data; n += 1
        return n


def png(color):
    b = io.BytesIO(); Image.new("RGB", (100, 50), color).save(b, "PNG"); return b.getvalue()


def test_ingest():
    repo = FakeRepo()
    c = TestClient(build_app({"backup_repo": {"repo": "x/y", "token": "t"}, "classes": {"cat": ["Cat"]}}, "k", repo))
    labels = json.dumps([{"image": "a.png", "class": "Cat", "bbox": [10, 5, 50, 25]}])
    files = [("images", ("a.png", png("red"), "image/png"))]
    data = {"source": "phone-app", "labels": labels}

    assert c.post("/ingest", files=files, data=data).status_code == 401
    assert c.post("/ingest", files=files, data=data, headers={"X-API-Key": "bad"}).status_code == 401

    r = c.post("/ingest", files=files, data=data, headers={"X-API-Key": "k"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["new_images"] == 1 and j["total_boxes"] == 1
    assert j["folder"] == "images/phone-app/" and "images/phone-app/a.png" in repo.files
    assert b"cat" in repo.files["annotations.csv"] and "annotations.xlsx" in repo.files

    # same upload again: nothing new, still one box
    j2 = c.post("/ingest", files=files, data=data, headers={"X-API-Key": "k"}).json()
    assert j2["new_images"] == 0 and j2["total_boxes"] == 1

    # validation
    bad = c.post("/ingest", files=[("images", ("x.txt", b"hi", "text/plain"))], data=data, headers={"X-API-Key": "k"})
    assert bad.status_code == 422
    bad = c.post("/ingest", files=files, data={**data, "labels": json.dumps([{"image": "zzz.png", "class": "cat", "bbox": [1, 2, 3, 4]}])},
                 headers={"X-API-Key": "k"})
    assert bad.status_code == 422


def test_refuses_without_key():
    import pytest
    with pytest.raises(RuntimeError):
        build_app({"backup_repo": {"repo": "x/y", "token": "t"}}, "", FakeRepo())


def test_sync_rejects_bad_grab():
    c = TestClient(build_app({"backup_repo": {"repo": "x/y", "token": "t"}}, "k", FakeRepo()))
    r = c.post("/sync?grab=nonsense", headers={"X-API-Key": "k"})
    assert r.status_code == 422
