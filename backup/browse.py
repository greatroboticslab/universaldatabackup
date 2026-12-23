"""Summaries of a merged backup, for the GUI's Browse tab (and anyone else)."""
from __future__ import annotations
import os
import pandas as pd


def load_tables(directory: str):
    a, i = os.path.join(directory, "annotations.csv"), os.path.join(directory, "images.csv")
    if not (os.path.exists(a) and os.path.exists(i)):
        raise FileNotFoundError("annotations.csv / images.csv not found in that folder")
    return pd.read_csv(a), pd.read_csv(i)


def summarize(ann: pd.DataFrame, imgs: pd.DataFrame):
    """Returns (per_folder, per_class, unlabeled) DataFrames."""
    labeled = set(ann["image"]) if len(ann) else set()
    imgs = imgs.assign(has_labels=imgs["image"].isin(labeled))
    folder_of = dict(zip(imgs["image"], imgs["folder"])) if "folder" in imgs.columns else {}
    per_folder = imgs.groupby("folder").agg(
        images=("image", "count"), labeled=("has_labels", "sum")).reset_index()
    per_folder["unlabeled"] = per_folder["images"] - per_folder["labeled"]
    boxes = ann.assign(folder=ann["image"].map(folder_of)).groupby("folder").size().rename("boxes")
    per_folder = per_folder.merge(boxes, on="folder", how="left").fillna({"boxes": 0})
    per_folder[["labeled", "unlabeled", "boxes"]] = per_folder[["labeled", "unlabeled", "boxes"]].astype(int)
    if len(ann):
        per_class = (ann.assign(folder=ann["image"].map(folder_of))
                     .groupby(["class_name", "folder"]).size().unstack(fill_value=0))
        per_class["total"] = per_class.sum(axis=1)
        per_class = per_class.reset_index().sort_values("total", ascending=False)
    else:
        per_class = pd.DataFrame(columns=["class_name", "total"])
    unlabeled = imgs.loc[~imgs["has_labels"], ["image", "folder", "source"]].reset_index(drop=True)
    return per_folder, per_class, unlabeled
