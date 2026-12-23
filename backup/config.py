from __future__ import annotations
import os, re
import yaml

from .github_url import parse_github_url

SECRETS_DIR = ".secrets"          # hidden folder next to config.yaml; never uploaded (see _hide_and_ignore)
SECRETS_FILE = "api_keys.env"
LEGACY_FILES = ("secrets.env", "secrets.dates.json")   # where older versions kept them, next to config.yaml


def secrets_dir(config_path: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(config_path)), SECRETS_DIR)


def secrets_path(config_path: str) -> str:
    """API keys live in <config folder>/.secrets/api_keys.env (never in config.yaml, never committed)."""
    return os.path.join(secrets_dir(config_path), SECRETS_FILE)


def read_env_file(path: str) -> dict:
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


def _hide_and_ignore(folder: str):
    """Make the secrets folder hidden and tell git to ignore everything in it (even without a root .gitignore)."""
    os.makedirs(folder, exist_ok=True)
    gi = os.path.join(folder, ".gitignore")
    if not os.path.exists(gi):
        with open(gi, "w", encoding="utf-8") as f:
            f.write("# Local API keys. Never commit anything in this folder.\n*\n")
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetFileAttributesW(folder, 0x02)   # FILE_ATTRIBUTE_HIDDEN
        except Exception:
            pass
    else:
        try:
            os.chmod(folder, 0o700)
        except OSError:
            pass


def write_env_file(path: str, values: dict):
    _hide_and_ignore(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Local API keys used by config.yaml placeholders. Do not share or commit this file.\n")
        for k, v in values.items():
            f.write(f"{k}={v}\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass  # e.g. Windows


def migrate_legacy_files(config_path: str):
    """Older versions kept secrets.env / secrets.dates.json beside config.yaml: move them into the hidden folder."""
    base = os.path.dirname(os.path.abspath(config_path))
    old_env, old_dates = (os.path.join(base, n) for n in LEGACY_FILES)
    new = secrets_path(config_path)
    if os.path.exists(old_env):
        merged = {**read_env_file(old_env), **read_env_file(new)}
        write_env_file(new, merged)
        os.remove(old_env)
    if os.path.exists(old_dates):
        _hide_and_ignore(secrets_dir(config_path))
        dest = os.path.join(secrets_dir(config_path), "dates.json")
        if not os.path.exists(dest):
            os.replace(old_dates, dest)
        else:
            os.remove(old_dates)


def read_secrets(config_path: str) -> dict:
    return read_env_file(secrets_path(config_path))


def _expand(value):
    """Replace ${ENV_VAR} with environment values so secrets stay out of the file."""
    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def load_config(path: str) -> dict:
    # Real environment variables win; the hidden api_keys.env only fills in what is missing.
    migrate_legacy_files(path)
    for k, v in read_secrets(path).items():
        os.environ.setdefault(k, v)
    with open(path) as f:
        return _expand(yaml.safe_load(f))


def only_chosen(cfg: dict, only: list[str] | None) -> dict:
    """cfg restricted to the chosen sources, so a problem in a source you did not pick doesn't block the run."""
    if not only:
        return cfg
    chosen = [s for s in cfg.get("sources") or [] if s.get("name") in only]
    return {**cfg, "sources": chosen} if chosen else cfg    # no match: leave it to the "unknown source" error


def has_backup_repo(cfg: dict) -> bool:
    """True when a backup repo and its token are both set (otherwise backups are saved to ./backup instead)."""
    br = cfg.get("backup_repo") or {}
    return bool(br.get("repo") and br.get("token"))


def problems(cfg: dict, need_backup_repo: bool = True) -> list[str]:
    """Human-readable list of what is missing/wrong in an (expanded) config."""
    out = []
    if need_backup_repo:
        br = cfg.get("backup_repo") or {}
        if not br.get("repo"):
            out.append("backup_repo.repo is not set (e.g. your-user/your-data-backup)")
        if not br.get("token"):
            out.append("backup repo token is empty (set it in the GUI, or export BACKUP_GH_TOKEN)")
    sources = cfg.get("sources") or []
    if not sources:
        out.append("no sources configured")
    seen = set()
    for i, s in enumerate(sources, 1):
        n = s.get("name") or f"#{i}"
        if not s.get("name"):
            out.append(f"source #{i}: name is required")
        elif s["name"] in seen:
            out.append(f"source {n}: duplicate name")
        seen.add(s.get("name"))
        if s.get("type") == "roboflow":
            need = ("workspace", "project", "api_key") if s.get("mode") == "original" else ("workspace", "project", "version", "api_key")
            for k in need:
                if s.get(k) in (None, ""):
                    out.append(f"source {n}: roboflow {k} is empty")
            if s.get("mode") not in (None, "", "version", "original"):
                out.append(f"source {n}: mode must be 'version' or 'original'")
        elif s.get("type") == "github":
            urls = s.get("urls") or ([s["url"]] if s.get("url") else [])
            urls = [urls] if isinstance(urls, str) else urls
            for u in urls:
                try:
                    parse_github_url(u)
                except ValueError as e:
                    out.append(f"source {n}: {e}")
            pointers = bool(s.get("datasets") or s.get("spreadsheets") or "images_dir" in s)
            if not urls and not pointers:
                out.append(f"source {n}: paste a GitHub URL (repo, folder or image link), or add a spreadsheet pointer")
            if pointers and not (s.get("repo") or urls):
                out.append(f"source {n}: repo is empty (or give a GitHub URL)")
            for j, d in enumerate(s.get("datasets") or [], 1):
                if not d.get("images"):
                    out.append(f"source {n}: pointer {j} has no images folder")
        elif s.get("type") == "local":
            paths = s.get("paths") or ([s["path"]] if s.get("path") else [])
            paths = [paths] if isinstance(paths, str) else paths
            pointers = bool(s.get("datasets") or s.get("spreadsheets") or "images_dir" in s)
            if not paths and not pointers:
                out.append(f"source {n}: add a folder or image path, or a spreadsheet pointer")
            for p in paths:
                if not os.path.exists(os.path.expanduser(str(p))):
                    out.append(f"source {n}: path not found on this computer: {p}")
            for j, d in enumerate(s.get("datasets") or [], 1):
                if not d.get("images"):
                    out.append(f"source {n}: pointer {j} has no images folder")
        else:
            out.append(f"source {n}: type must be 'roboflow', 'github' or 'local'")
        if s.get("grab") not in (None, "", "images", "images_and_labels"):
            out.append(f"source {n}: grab must be images or images_and_labels")
    return out


def redact(text, cfg: dict | None = None) -> str:
    """Mask API keys / tokens in text that is about to be shown or logged."""
    text = re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", str(text))
    found: set[str] = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("api_key", "token") and isinstance(v, str) and len(v) >= 4:
                    found.add(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(cfg or {})
    for s in sorted(found, key=len, reverse=True):
        text = text.replace(s, "***")
    return text
