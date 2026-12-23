import os
from backup import settings
from backup.config import load_config, migrate_legacy_files, read_env_file, secrets_dir, secrets_path, write_env_file


def make(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("backup_repo:\n  repo: o/r\n  token: ${BACKUP_GH_TOKEN}\nsources: []\n")
    return str(p)


def test_keys_in_hidden_ignored_folder_not_in_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("BACKUP_GH_TOKEN", raising=False)
    cfg = make(tmp_path)
    settings.save_secrets(cfg, {"BACKUP_GH_TOKEN": "ghp_real"})
    d = secrets_dir(cfg)
    assert os.path.basename(d).startswith(".") and read_env_file(secrets_path(cfg)) == {"BACKUP_GH_TOKEN": "ghp_real"}
    assert open(os.path.join(d, ".gitignore")).read().strip().endswith("*")      # git ignores the whole folder
    assert "ghp_real" not in open(cfg).read()
    assert not any("ghp_real" in open(os.path.join(d, f)).read() for f in os.listdir(d) if f in ("dates.json",))
    assert load_config(cfg)["backup_repo"]["token"] == "ghp_real"
    monkeypatch.delenv("BACKUP_GH_TOKEN", raising=False)


def test_legacy_files_move_into_hidden_folder(tmp_path):
    cfg = make(tmp_path)
    (tmp_path / "secrets.env").write_text("A=1111\n")
    (tmp_path / "secrets.dates.json").write_text('{"A": "2026-01-01"}')
    migrate_legacy_files(cfg)
    assert not (tmp_path / "secrets.env").exists() and not (tmp_path / "secrets.dates.json").exists()
    assert read_env_file(secrets_path(cfg)) == {"A": "1111"}
    assert settings._read_dates(cfg) == {"A": "2026-01-01"}
