"""Upload files to the backup repo through the GitHub REST (git data) API.

Many files go into ONE commit via blobs -> tree -> commit -> ref update. Files whose
git blob SHA already matches the repo are skipped, so re-runs are cheap.
"""
from __future__ import annotations
import base64, hashlib, io
import requests

MAX_FILE = 95 * 1024 * 1024  # GitHub rejects >100MB files


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class GitHubRepo:
    def __init__(self, repo: str, token: str, branch: str = "main"):
        self.repo, self.branch = repo, branch
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}",
                               "Accept": "application/vnd.github+json"})
        self.api = f"https://api.github.com/repos/{repo}"

    def _req(self, method, path, **kw):
        r = self.s.request(method, self.api + path, timeout=120, **kw)
        r.raise_for_status()
        return r.json() if r.content else {}

    def head(self):
        """Return (commit_sha, tree_sha) of the branch, or (None, None) for an empty repo."""
        r = self.s.get(f"{self.api}/git/ref/heads/{self.branch}", timeout=60)
        if r.status_code in (404, 409):
            return None, None
        r.raise_for_status()
        sha = r.json()["object"]["sha"]
        return sha, self._req("GET", f"/git/commits/{sha}")["tree"]["sha"]

    def tree_index(self, tree_sha):
        if not tree_sha:
            return {}
        t = self._req("GET", f"/git/trees/{tree_sha}", params={"recursive": 1})
        return {e["path"]: e["sha"] for e in t["tree"] if e["type"] == "blob"}

    def read_file(self, path):
        r = self.s.get(f"{self.api}/contents/{path}", params={"ref": self.branch},
                       headers={"Accept": "application/vnd.github.raw+json"}, timeout=60)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content

    def upload(self, files: dict[str, bytes | str], message: str, batch: int = 200):
        """files: repo_path -> bytes or local file path (str). Returns number of files changed."""
        commit, tree = self.head()
        index = self.tree_index(tree)
        pending = []
        for path, src in files.items():
            data = src if isinstance(src, bytes) else open(src, "rb").read()
            if len(data) > MAX_FILE:
                print(f"  skipping {path}: {len(data)/1e6:.0f}MB exceeds GitHub's file limit")
                continue
            if index.get(path) == git_blob_sha(data):
                continue
            pending.append((path, data))
        for i in range(0, len(pending), batch):
            chunk = pending[i:i + batch]
            entries = []
            for path, data in chunk:
                b = self._req("POST", "/git/blobs", json={"content": base64.b64encode(data).decode(),
                                                           "encoding": "base64"})
                entries.append({"path": path, "mode": "100644", "type": "blob", "sha": b["sha"]})
            body = {"tree": entries}
            if tree:
                body["base_tree"] = tree
            tree = self._req("POST", "/git/trees", json=body)["sha"]
            msg = message + (f" (part {i // batch + 1})" if len(pending) > batch else "")
            c = self._req("POST", "/git/commits",
                          json={"message": msg, "tree": tree, "parents": [commit] if commit else []})
            commit = c["sha"]
            if i == 0 and not self.head()[0]:
                self._req("POST", "/git/refs", json={"ref": f"refs/heads/{self.branch}", "sha": commit})
            else:
                self._req("PATCH", f"/git/refs/heads/{self.branch}", json={"sha": commit})
        return len(pending)
