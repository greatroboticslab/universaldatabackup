"""Read/write config.yaml (placeholders only) + the hidden .secrets/api_keys.env, for the GUI and anything else."""
from __future__ import annotations
import copy, datetime as dt, json, os, re, secrets as _secrets
import yaml
from .config import migrate_legacy_files, read_secrets, secrets_dir, secrets_path, write_env_file

DEFAULT = {
    "backup_repo": {"repo": "", "branch": "main", "token": "${BACKUP_GH_TOKEN}"},
    "grab": "images_and_labels",
    "classes": {},
    "sources": [],
}
_REF = re.compile(r"^\$\{(\w+)\}$")


def env_name(prefix: str, name: str) -> str:
    return f"{prefix}_" + re.sub(r"\W+", "_", name.strip()).strip("_").upper() if name.strip() else prefix


def load_raw(path: str) -> dict:
    """Config exactly as written (${PLACEHOLDERS} intact), with defaults filled in."""
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    cfg = copy.deepcopy(DEFAULT)
    for k, v in data.items():
        cfg[k] = v
    cfg["backup_repo"] = {**DEFAULT["backup_repo"], **(cfg.get("backup_repo") or {})}
    cfg["sources"] = cfg.get("sources") or []
    cfg["classes"] = cfg.get("classes") or {}
    return cfg


def save_raw(path: str, cfg: dict):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def reveal(ref: str, secrets: dict) -> str:
    """What to show in a field: the stored secret for a ${VAR} reference, else the text as is."""
    m = _REF.match(ref or "")
    return secrets.get(m.group(1), ref) if m else (ref or "")


def conceal(value: str, existing_ref: str, default_var: str, secrets: dict) -> str:
    """Turn a field value back into a config string, parking real secrets in `secrets`.

    - empty            -> ""
    - already ${VAR}   -> unchanged (the variable is provided some other way)
    - anything else    -> stored in secrets under the existing ${VAR} name (or default_var)
    """
    value = (value or "").strip()
    if not value or _REF.match(value):
        return value
    m = _REF.match(existing_ref or "")
    var = m.group(1) if m else default_var
    secrets[var] = value
    return "${" + var + "}"


def load_secrets(config_path: str) -> dict:
    migrate_legacy_files(config_path)
    return read_secrets(config_path)


def save_secrets(config_path: str, secrets: dict) -> str:
    """Write the API keys to the hidden, git-ignored .secrets/api_keys.env. Returns that file's location."""
    old = read_secrets(config_path)
    write_env_file(secrets_path(config_path), secrets)
    stamp_changes(config_path, old, secrets)
    return os.path.join(".secrets", "api_keys.env")


# ---- key age / rotation reminders ------------------------------------------------------
ROTATE_AFTER_DAYS = 90


def _dates_path(config_path: str) -> str:
    return os.path.join(secrets_dir(config_path), "dates.json")


def _read_dates(config_path: str) -> dict:
    try:
        with open(_dates_path(config_path), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def stamp_changes(config_path: str, old: dict, new: dict, today: dt.date | None = None):
    """Remember the date each secret was first set / last changed (dates only, never values)."""
    today = (today or dt.date.today()).isoformat()
    dates = _read_dates(config_path)
    for k, v in new.items():
        if k not in dates or old.get(k) != v:
            dates[k] = today
    dates = {k: d for k, d in dates.items() if k in new}
    os.makedirs(secrets_dir(config_path), exist_ok=True)
    with open(_dates_path(config_path), "w", encoding="utf-8") as f:
        json.dump(dates, f, indent=1)


def stale_secrets(config_path: str, secrets: dict, days: int = ROTATE_AFTER_DAYS,
                  today: dt.date | None = None) -> list[tuple[str, int]]:
    """[(variable name, age in days)] for secrets older than `days`. Secrets seen for the first
    time start their clock now, so an existing setup is not nagged on day one."""
    today = today or dt.date.today()
    dates = _read_dates(config_path)
    if any(k not in dates for k in secrets):
        stamp_changes(config_path, secrets, secrets, today)
        dates = _read_dates(config_path)
    out = []
    for k in secrets:
        try:
            age = (today - dt.date.fromisoformat(dates[k])).days
        except (KeyError, ValueError):
            continue
        if age >= days:
            out.append((k, age))
    return sorted(out, key=lambda x: -x[1])


def new_server_key() -> str:
    """A fresh random API key for server.py (256 bits, URL-safe)."""
    return _secrets.token_urlsafe(32)
