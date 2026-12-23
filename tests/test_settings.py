import os, tempfile
import pandas as pd
from backup.config import load_config, problems, write_env_file, secrets_path
from backup import settings
from backup.browse import summarize
from backup.merge import merge, write_tables


def test_gui_style_save_then_cli_load(monkeypatch):
    d = tempfile.mkdtemp()
    path = os.path.join(d, "config.yaml")
    for v in ("BACKUP_GH_TOKEN", "ROBOFLOW_API_KEY_MAIN"):
        monkeypatch.delenv(v, raising=False)
    cfg = settings.load_raw(path)                                   # file does not exist yet -> defaults
    secrets = settings.load_secrets(path)
    cfg["backup_repo"]["repo"] = "me/backup"
    cfg["backup_repo"]["token"] = settings.conceal("ghp_secret", cfg["backup_repo"]["token"], "BACKUP_GH_TOKEN", secrets)
    cfg["sources"].append({"name": "main", "type": "roboflow", "workspace": "w", "project": "p", "version": 3,
                           "api_key": settings.conceal("rf_key", "", "ROBOFLOW_API_KEY_MAIN", secrets)})
    settings.save_raw(path, cfg); settings.save_secrets(path, secrets)

    assert "ghp_secret" not in open(path).read() and "rf_key" not in open(path).read()   # secrets never in config.yaml
    assert oct(os.stat(secrets_path(path)).st_mode)[-3:] == "600"
    # the plain CLI path (no GUI) picks everything up:
    loaded = load_config(path)
    assert loaded["backup_repo"]["token"] == "ghp_secret" and loaded["sources"][0]["api_key"] == "rf_key"
    assert problems(loaded) == []
    # round trip back into the GUI shows the secret again, and editing keeps the same variable name
    raw = settings.load_raw(path)
    assert settings.reveal(raw["backup_repo"]["token"], settings.load_secrets(path)) == "ghp_secret"
    again = {}
    assert settings.conceal("new", raw["backup_repo"]["token"], "X", again) == "${BACKUP_GH_TOKEN}" and again == {"BACKUP_GH_TOKEN": "new"}
    # a literal ${VAR} typed by the user is kept, not stored
    assert settings.conceal("${MY_ENV}", "", "X", again) == "${MY_ENV}" and "MY_ENV" not in again


def test_problems_lists_what_is_missing():
    p = problems({"backup_repo": {}, "sources": [{"type": "github", "name": "a"}, {"type": "x", "name": "a"}]})
    text = "\n".join(p)
    assert "backup_repo.repo" in text and "token" in text
    assert "paste a GitHub URL" in text and "duplicate name" in text and "type must be" in text
    assert problems({"sources": []}, need_backup_repo=False) == ["no sources configured"]


def test_summarize_per_folder():
    from backup.schema import ImageRecord
    d = tempfile.mkdtemp()
    from PIL import Image
    for n in ("a", "b", "c"):
        Image.new("RGB", (10, 10), n and "red").save(f"{d}/{n}.png")
    # distinct content so hashes differ
    Image.new("RGB", (10, 10), "blue").save(f"{d}/b.png"); Image.new("RGB", (10, 10), "green").save(f"{d}/c.png")
    from backup.schema import sha256_file
    mk = lambda n, f: ImageRecord(sha256_file(f"{d}/{n}.png"), "", f"{d}/{n}.png", f, "", 10, 10, f)
    ra, rb, rc = mk("a", "proj1"), mk("b", "proj1"), mk("c", "proj2")
    rows = [dict(sha256=ra.sha256, source="proj1", split="", class_name="cat", x_center=.5, y_center=.5, width=.2, height=.2, img_w=10, img_h=10)]
    ann, imgs, _ = merge(None, None, [([ra, rb], rows), ([rc], [])])
    pf, pc, un = summarize(ann, imgs)
    r1 = pf[pf.folder == "proj1"].iloc[0]; r2 = pf[pf.folder == "proj2"].iloc[0]
    assert (r1.images, r1.labeled, r1.unlabeled, r1.boxes) == (2, 1, 1, 1)
    assert (r2.images, r2.labeled, r2.unlabeled, r2.boxes) == (1, 0, 1, 0)
    assert list(pc.class_name) == ["cat"] and len(un) == 2


def test_redact_masks_keys_in_errors():
    from backup.config import redact
    cfg = {"backup_repo": {"token": "ghp_BACKUPTOKEN"}, "sources": [{"api_key": "rfSECRET99"}, {"token": "ghp_SRC"}]}
    msg = "404 for url: https://api.roboflow.com/w/p/3/yolov8?api_key=rfSECRET99&x=1 and Bearer ghp_BACKUPTOKEN, ghp_SRC"
    out = redact(msg, cfg)
    assert "rfSECRET99" not in out and "ghp_BACKUPTOKEN" not in out and "ghp_SRC" not in out
    assert "api_key=***&x=1" in out
    assert redact("plain text") == "plain text"
    assert redact("api_key=abc123", None) == "api_key=***"


def test_key_age_reminders(tmp_path):
    import datetime as dt, json
    cfg = str(tmp_path / "config.yaml")
    d0 = dt.date(2026, 1, 1)
    settings.save_secrets(cfg, {"A_TOKEN": "aaaa1111", "B_KEY": "bbbb2222"})          # stamps today (real date)
    settings.stamp_changes(cfg, {}, {"A_TOKEN": "aaaa1111", "B_KEY": "bbbb2222"}, d0)  # pretend both were set 2026-01-01
    assert "aaaa1111" not in open(settings._dates_path(cfg)).read()                    # only names + dates are stored
    sec = {"A_TOKEN": "aaaa1111", "B_KEY": "bbbb2222"}
    assert settings.stale_secrets(cfg, sec, today=dt.date(2026, 3, 1)) == []           # 59 days: fine
    old = settings.stale_secrets(cfg, sec, today=dt.date(2026, 4, 11))                 # 100 days
    assert sorted(v for v, _ in old) == ["A_TOKEN", "B_KEY"] and all(a == 100 for _, a in old)
    # changing one value restarts only its clock
    settings.stamp_changes(cfg, sec, {**sec, "A_TOKEN": "new-value-xyz"}, dt.date(2026, 4, 1))
    sec["A_TOKEN"] = "new-value-xyz"
    assert [v for v, _ in settings.stale_secrets(cfg, sec, today=dt.date(2026, 4, 11))] == ["B_KEY"]
    # a secret seen for the first time is not reported as ancient
    assert settings.stale_secrets(cfg, {**sec, "NEW": "zzzzzzzz"}, today=dt.date(2026, 4, 11)) == [("B_KEY", 100)]
    # removed secrets are forgotten
    settings.stamp_changes(cfg, sec, {"B_KEY": "bbbb2222"})
    assert "A_TOKEN" not in json.load(open(settings._dates_path(cfg)))


def test_generated_server_key_is_strong_and_unique():
    a, b = settings.new_server_key(), settings.new_server_key()
    assert a != b and len(a) >= 40 and all(c.isalnum() or c in "-_" for c in a)


def test_github_source_validation_url_mode():
    ok = lambda s: problems({"sources": [s]}, need_backup_repo=False)
    assert ok({"name": "a", "type": "github", "url": "https://github.com/o/r/tree/main/imgs"}) == []
    assert ok({"name": "a", "type": "github", "urls": ["o/r", "https://github.com/o/r2/blob/main/x.png"]}) == []
    assert ok({"name": "a", "type": "github", "repo": "o/r", "datasets": [{"spreadsheet": "a.xlsx", "images": "i"}]}) == []
    # labels added later on top of a URL: repo can come from the URL
    assert ok({"name": "a", "type": "github", "url": "o/r", "datasets": [{"spreadsheet": "a.xlsx", "images": "i"}]}) == []
    assert "not a github.com link" in ok({"name": "a", "type": "github", "url": "https://gitlab.com/o/r"})[0]
    assert "paste a GitHub URL" in ok({"name": "a", "type": "github", "repo": "o/r"})[0]   # repo alone says nothing about what to grab
    assert "repo is empty" in ok({"name": "a", "type": "github", "datasets": [{"spreadsheet": "a.xlsx", "images": "i"}]})[0]
