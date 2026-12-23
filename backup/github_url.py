"""Understand the GitHub links people paste: a repository, a folder (…/tree/…) or a single file (…/blob/…, raw)."""
from __future__ import annotations
import re
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

_OWNER = re.compile(r"^[A-Za-z0-9-]+$")
_REPO = re.compile(r"^[A-Za-z0-9_.-]+$")


@dataclass(frozen=True)
class GitHubTarget:
    repo: str   # "owner/name"
    ref: str    # branch / tag / commit; "" = the repo's default branch
    path: str   # "" = whole repo; otherwise a folder or file path inside it (no leading/trailing slash)
    kind: str   # "repo" | "tree" (folder) | "blob" (file)


def parse_github_url(text: str) -> GitHubTarget:
    """Accepts https://github.com/o/r, .../o/r/tree/<ref>/<folder>, .../o/r/blob/<ref>/<file>,
    raw.githubusercontent.com/o/r/<ref>/<file>, git@github.com:o/r.git and bare 'o/r'.
    Query strings and #fragments are ignored. A branch name containing '/' cannot be told apart from
    the folder in a URL; put such a branch in the source's Branch field instead."""
    s = (text or "").strip()
    if not s:
        raise ValueError("empty GitHub URL")
    m = re.match(r"^git@github\.com:(.+)$", s)
    if m:
        s = "https://github.com/" + m.group(1)
    if not re.match(r"^[a-z][a-z0-9+.-]*://", s, re.I):
        # a bare owner/repo (owners never contain dots, so 'example.com/x' is not mistaken for one)
        s = ("https://github.com/" + s) if re.match(r"^[A-Za-z0-9-]+/[\w.-]+(/.*)?$", s) else "https://" + s
    u = urlsplit(s)
    host = (u.hostname or "").lower()
    parts = [unquote(p) for p in u.path.split("/") if p]
    if host in ("github.com", "www.github.com"):
        if len(parts) < 2:
            raise ValueError(f"not a repository link (need github.com/owner/repo): {text!r}")
        owner, name, rest = parts[0], parts[1], parts[2:]
        if not rest:
            kind, ref, path = "repo", "", []
        elif rest[0] in ("tree", "blob") and len(rest) >= 2:
            kind, ref, path = rest[0], rest[1], rest[2:]
            if kind == "blob" and not path:
                raise ValueError(f"file link has no file name: {text!r}")
        else:
            raise ValueError(f"unsupported GitHub link; paste the repository, a folder (…/tree/…) or an image "
                             f"(…/blob/…) link: {text!r}")
    elif host == "raw.githubusercontent.com":
        if len(parts) < 4:
            raise ValueError(f"raw link needs owner/repo/branch/file: {text!r}")
        owner, name, ref, path, kind = parts[0], parts[1], parts[2], parts[3:], "blob"
    else:
        raise ValueError(f"not a github.com link: {text!r}")
    name = name[:-4] if name.endswith(".git") else name
    if not (_OWNER.match(owner) and _REPO.match(name)):
        raise ValueError(f"invalid owner/repository in {text!r}")
    if any(seg in (".", "..") for seg in path):
        raise ValueError(f"invalid path in {text!r}")
    return GitHubTarget(f"{owner}/{name}", ref, "/".join(path), kind)
