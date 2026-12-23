import os, tempfile
import pandas as pd
from PIL import Image
from backup.sources import parse_yolo_dir, parse_spreadsheets
from backup.merge import merge, write_tables
from backup.publish import git_blob_sha


def mk_img(path, color, size=(100, 50)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, color).save(path)


def test_end_to_end():
    d = tempfile.mkdtemp()
    # --- fake Roboflow YOLO export
    rf = os.path.join(d, "rf")
    mk_img(f"{rf}/train/images/a.jpg", "red")
    mk_img(f"{rf}/train/images/shared.jpg", "blue")
    os.makedirs(f"{rf}/train/labels")
    open(f"{rf}/train/labels/a.txt", "w").write("0 0.5 0.5 0.2 0.4\n")
    open(f"{rf}/train/labels/shared.txt", "w").write("1 0.5 0.5 0.5 0.5\n")
    open(f"{rf}/data.yaml", "w").write("names: ['Cat', 'dog']\n")
    # --- fake GitHub repo with a spreadsheet (pixel xyxy), one image identical to Roboflow's
    gh = os.path.join(d, "gh")
    mk_img(f"{gh}/imgs/b.png", "green")
    mk_img(f"{gh}/imgs/shared_copy.jpg", "blue")
    pd.DataFrame([
        {"image": "b.png", "class": "CAT ", "xmin": 10, "ymin": 5, "xmax": 50, "ymax": 25},
        {"image": "shared_copy.jpg", "class": "dog", "xmin": 25, "ymin": 12.5, "xmax": 75, "ymax": 37.5},
    ]).to_excel(f"{gh}/labels.xlsx", index=False)

    rfd = parse_yolo_dir(rf, "roboflow")
    ghd = parse_spreadsheets(gh, {"datasets": [{"spreadsheet": "labels.xlsx", "images": "imgs"}]}, "gh")
    ann, imgs, new = merge(None, None, [rfd, ghd], {"cat": ["Cat"]})

    assert len(imgs) == 4, imgs              # same picture from two sources is kept in each source's folder
    assert len(new) == 4
    assert sorted(p.split("/")[1] for p in new) == ["gh", "gh", "roboflow", "roboflow"]
    assert all(p.startswith("images/") for p in new)
    assert set(ann.class_name) == {"cat", "dog"}, set(ann.class_name)  # aliases/whitespace normalised
    assert len(ann) == 4, ann
    b = ann[ann.image.str.endswith("b.png")].iloc[0]
    assert abs(b.x_center - 0.3) < 1e-6 and abs(b.width - 0.4) < 1e-6  # xyxy px -> yolo

    # incremental re-run adds nothing
    out = os.path.join(d, "out")
    write_tables(out, ann, imgs)
    ann2, imgs2, new2 = merge(pd.read_csv(f"{out}/annotations.csv"), pd.read_csv(f"{out}/images.csv"),
                              [rfd, ghd], {"cat": ["Cat"]})
    assert len(ann2) == 4 and len(imgs2) == 4 and not new2
    assert os.path.exists(f"{out}/annotations.xlsx")


def test_blob_sha_matches_git():
    # `printf 'hello\n' | git hash-object --stdin`
    assert git_blob_sha(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_bad_pointers():
    import pytest
    d = tempfile.mkdtemp()
    os.makedirs(f"{d}/imgs")
    with pytest.raises(FileNotFoundError):
        parse_spreadsheets(d, {"datasets": [{"spreadsheet": "nope.xlsx", "images": "imgs"}]}, "x")
    with pytest.raises(FileNotFoundError):
        parse_spreadsheets(d, {"datasets": [{"spreadsheet": "a.xlsx", "images": "missing"}]}, "x")
    with pytest.raises(ValueError):
        parse_spreadsheets(d, {"datasets": [{"spreadsheet": "../x.xlsx", "images": "imgs"}]}, "x")


def test_grab_modes():
    d = tempfile.mkdtemp()
    rf = os.path.join(d, "rf")
    mk_img(f"{rf}/train/images/a.jpg", "red")
    os.makedirs(f"{rf}/train/labels")
    open(f"{rf}/train/labels/a.txt", "w").write("0 0.5 0.5 0.2 0.4\n")
    open(f"{rf}/data.yaml", "w").write("names: ['cat']\n")
    gh = os.path.join(d, "gh")
    mk_img(f"{gh}/imgs/sub/b.png", "green")      # in a subfolder and NOT listed in the sheet
    mk_img(f"{gh}/imgs/c.png", "yellow")
    pd.DataFrame([{"image": "c.png", "class": "dog", "xmin": 1, "ymin": 1, "xmax": 9, "ymax": 9}]
                 ).to_excel(f"{gh}/l.xlsx", index=False)
    cfg = {"datasets": [{"spreadsheet": "l.xlsx", "images": "imgs"}]}

    # images only: no rows, all images (incl. the unlisted/subfolder one)
    ri, rr = parse_yolo_dir(rf, "rf", "images")
    gi, gr = parse_spreadsheets(gh, cfg, "gh", "images")
    assert len(ri) == 1 and rr == [] and len(gi) == 2 and gr == []
    ann, imgs, new = merge(None, None, [(ri, rr), (gi, gr)])
    assert len(ann) == 0 and len(imgs) == 3 and len(new) == 3
    out = os.path.join(d, "o1"); write_tables(out, ann, imgs)
    assert not pd.read_csv(f"{out}/images.csv").has_labels.any()

    # later switch to images+labels: labels attach, no image is re-uploaded
    ri2, rr2 = parse_yolo_dir(rf, "rf", "images_and_labels")
    gi2, gr2 = parse_spreadsheets(gh, cfg, "gh", "images_and_labels")
    ann2, imgs2, new2 = merge(pd.read_csv(f"{out}/annotations.csv"), pd.read_csv(f"{out}/images.csv"),
                              [(ri2, rr2), (gi2, gr2)])
    assert not new2 and len(imgs2) == 3 and len(ann2) == 2
    write_tables(out, ann2, imgs2)
    assert pd.read_csv(f"{out}/images.csv").has_labels.sum() == 2


def test_resolve_grab():
    import pytest
    from backup.cli import resolve_grab
    assert resolve_grab({}, {}, None) == "images_and_labels"
    assert resolve_grab({}, {"grab": "images"}, None) == "images"
    assert resolve_grab({"grab": "images_and_labels"}, {"grab": "images"}, None) == "images_and_labels"
    assert resolve_grab({"grab": "images_and_labels"}, {"grab": "images"}, "images") == "images"
    with pytest.raises(ValueError):
        resolve_grab({"grab": "labels"}, {}, None)


def test_folder_dedupe_and_collisions():
    from backup.schema import ImageRecord, safe_folder
    d = tempfile.mkdtemp()
    mk_img(f"{d}/x/a.jpg", "red"); mk_img(f"{d}/x/copy_of_a.jpg", "red")   # identical bytes
    mk_img(f"{d}/y/a.jpg", "blue")                                          # same name, other content
    from backup.schema import sha256_file
    mk = lambda p, f: ImageRecord(sha256_file(p), "", p, "proj", "", 100, 50, f)
    recs = [mk(f"{d}/x/a.jpg", "My Project"), mk(f"{d}/x/copy_of_a.jpg", "My Project"), mk(f"{d}/y/a.jpg", "My Project")]
    _, imgs, new = merge(None, None, [(recs, [])])
    assert len(new) == 2                                    # byte-identical copy stored once
    paths = sorted(new)
    assert paths[0].startswith("images/My_Project/") and paths[1].startswith("images/My_Project/")
    assert any(p == "images/My_Project/a.jpg" for p in paths)
    assert any("_a.jpg" in p for p in paths)                # colliding name gets a hash prefix
    assert safe_folder("../../etc") == "etc" and safe_folder("a/b c") == "a_b_c" and safe_folder("") == "source"
