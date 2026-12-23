"""HTTP API so other apps can push images + labels into the backup automatically.

Start:  BACKUP_API_KEY=secret python -m backup.server --config config.yaml --port 8000
Docs:   http://localhost:8000/docs   (interactive)

POST /ingest   multipart: image files + JSON labels  -> merged and committed to the backup repo
POST /sync     re-pull every source in config.yaml and merge (?grab=images for raw images only)
GET  /health
All but /health need the header  X-API-Key: <BACKUP_API_KEY>.
"""
from __future__ import annotations

if __package__ in (None, ""):  # started as a plain script, e.g. VS Code "Run Python File" or double-click
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    __package__ = "backup"
import hmac, json, os
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

from .cli import run
from .config import load_config
from .ingest import LOCK, IngestError, ingest
from .publish import GitHubRepo



def build_app(cfg: dict, api_key: str, repo=None) -> FastAPI:
    if not api_key:
        raise RuntimeError("BACKUP_API_KEY must be set; refusing to start an open upload endpoint")
    target = cfg["backup_repo"]
    repo = repo or GitHubRepo(target["repo"], target["token"], target.get("branch", "main"))
    app = FastAPI(title="Image data backup API")

    def auth(x_api_key: str = Header(default="")):
        if not hmac.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(401, "bad or missing X-API-Key")

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.post("/ingest", dependencies=[Depends(auth)])
    async def ingest_endpoint(
        images: list[UploadFile] = File(..., description="one or more image files"),
        labels: str = Form("[]", description='JSON list: [{"image":"a.jpg","class":"cat","bbox":[x1,y1,x2,y2]}]'),
        source: str = Form(..., description="name of the sending app/project"),
        bbox_format: str = Form("xyxy_px", description="xyxy_px | xywh_px | yolo_norm"),
        split: str = Form(""),
        folder: str = Form("", description="images/<folder>/ in the backup; defaults to the source name"),
    ):
        try:
            label_list = json.loads(labels)
            assert isinstance(label_list, list)
        except Exception:
            raise HTTPException(422, "labels must be a JSON list")
        files = [(up.filename or "", await up.read()) for up in images]
        try:
            return ingest(repo, cfg, files, label_list, source, bbox_format, split, folder or None)
        except IngestError as e:
            raise HTTPException(e.status, str(e))

    @app.post("/sync", dependencies=[Depends(auth)])
    def sync(grab: str | None = None):
        if grab not in (None, "images", "images_and_labels"):
            raise HTTPException(422, "grab must be 'images' or 'images_and_labels'")
        with LOCK:
            run(cfg, grab=grab)
        return {"status": "sync complete"}

    return app


def main():
    import argparse, uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to accept other machines")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run(build_app(load_config(a.config), os.environ.get("BACKUP_API_KEY", "")),
                host=a.host, port=a.port)


if __name__ == "__main__":
    main()
