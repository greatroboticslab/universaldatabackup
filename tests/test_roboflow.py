import io, os, tempfile, zipfile
import pytest
import requests
from PIL import Image

from backup import sources


def yolo_zip() -> bytes:
    z = io.BytesIO()
    img = io.BytesIO(); Image.new("RGB", (100, 50), "red").save(img, "JPEG")
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("data.yaml", "names: ['cat']\n")
        zf.writestr("train/images/a.jpg", img.getvalue())
        zf.writestr("train/labels/a.txt", "0 0.5 0.5 0.2 0.4\n")
    return z.getvalue()


class R:
    def __init__(self, status=200, json=None, content=b""):
        self.status_code, self._json, self.content = status, json or {}, content
    def json(self): return self._json
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error for url: https://api.roboflow.com/w/p/1/yolov8?api_key=SECRETKEY")


CFG = {"name": "rf", "type": "roboflow", "workspace": "w", "project": "p", "version": 1, "api_key": "SECRETKEY"}


def test_waits_for_a_export_that_is_not_ready_yet(monkeypatch, capsys):
    replies = iter([R(202, {"progress": 0.25}), R(202, {}), R(200, {"export": {"link": "https://zip.example/x.zip"}})])
    calls, sleeps = [], []
    def fake_get(url, **kw):
        calls.append(url)
        return next(replies) if "api.roboflow.com" in url else R(200, content=yolo_zip())
    monkeypatch.setattr(sources.requests, "get", fake_get)
    monkeypatch.setattr(sources, "_sleep", lambda s: sleeps.append(s))
    images, rows = sources.fetch_roboflow(CFG, tempfile.mkdtemp())
    assert len(images) == 1 and len(rows) == 1 and rows[0]["class_name"] == "cat"
    assert len(sleeps) == 2 and calls[-1] == "https://zip.example/x.zip"
    assert "preparing the export (25%)" in capsys.readouterr().out


def test_gives_up_after_a_while(monkeypatch):
    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: R(202, {"progress": 0.1}))
    monkeypatch.setattr(sources, "_sleep", lambda s: None)
    monkeypatch.setattr(sources, "EXPORT_MAX_WAITS", 3)
    with pytest.raises(RuntimeError, match="did not finish preparing"):
        sources.fetch_roboflow(CFG, tempfile.mkdtemp())


@pytest.mark.parametrize("code,words", [(401, "key was rejected"), (403, "no access"), (404, "not found")])
def test_errors_say_what_to_fix_and_never_show_the_key(monkeypatch, code, words):
    monkeypatch.setattr(sources.requests, "get", lambda url, **kw: R(code))
    with pytest.raises(RuntimeError) as e:
        sources.fetch_roboflow(CFG, tempfile.mkdtemp())
    assert words in str(e.value) and "SECRETKEY" not in str(e.value)
