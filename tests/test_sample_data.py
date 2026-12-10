"""Tests for the pandas tables in my_library/sample_data.py and report.rel.
Run with:  uv run pytest tests/test_sample_data.py -q
"""
import os

import pandas as pd
import pytest

import my_library.report as report
import my_library.sample_data as sd


# ---------------------------------------------------------------------------
# report.rel: no absolute path, and so no home directory, in printed output
# ---------------------------------------------------------------------------

def test_rel_never_returns_an_absolute_path_outside_the_repo(tmp_path, monkeypatch):
    monkeypatch.chdir(report.REPO_ROOT)
    outside = tmp_path / "private" / "notes.txt"            # tmp_path is outside the repository
    assert report.rel(outside) == "notes.txt"


def test_rel_does_not_resolve_symlinks(tmp_path, monkeypatch):
    """output/ may be a symlink to a cloud drive: the printed path must stay output/..."""
    target = tmp_path / "drive"
    target.mkdir()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "work").mkdir()
    os.symlink(target, tmp_path / "work" / "output")
    monkeypatch.chdir(tmp_path / "work")
    assert report.rel("output/a.png") == os.path.join("output", "a.png")
    assert report.rel(tmp_path / "work" / "output" / "a.png") == os.path.join("output", "a.png")


# ---------------------------------------------------------------------------
# Scene table and capture inventory, on empty stand-in files with fake metadata
# ---------------------------------------------------------------------------

FAKE_META = {"A_1": (64, 0.01), "A_2": (2000, 1 / 15), "A_3": (400, 0.002)}


@pytest.fixture
def scene_folder(tmp_path, monkeypatch):
    folder = tmp_path / "Detector_Scenes"
    folder.mkdir()
    for stem in FAKE_META:
        (folder / f"{stem}.dng").write_bytes(b"")
    (folder / "A_1.JPG").write_bytes(b"")
    (folder / "A_2.jpg").write_bytes(b"")                   # A_3 has no JPEG
    monkeypatch.setattr(sd.meta, "raw_metadata", lambda p: pd.Series(dict(
        iso=FAKE_META[p.stem][0], exposure_s=FAKE_META[p.stem][1], camera="Apple | lens X")))
    return folder


def test_scene_table_pairs_raw_and_jpeg_by_stem(scene_folder):
    df = sd.make_scene_table(scene_folder)
    assert list(df["stem"]) == ["A_1", "A_2", "A_3"]
    assert list(df["jpeg_file"]) == ["A_1.JPG", "A_2.jpg", ""]
    assert list(df["iso"]) == [64, 2000, 400]
    assert set(sd.SCENE_HAND_COLUMNS) <= set(df.columns)
    assert (df[sd.SCENE_HAND_COLUMNS] == "").all().all()


def test_scene_table_keeps_hand_edits_through_a_csv_round_trip(scene_folder, tmp_path):
    """Fill two rows by hand, save, re-read as make_sample_data.py does, rebuild: edits survive,
    and a scene that appears later gets an empty row."""
    csv = tmp_path / "scenes.csv"
    df = sd.make_scene_table(scene_folder)
    df.loc[df.stem == "A_2", ["use", "lighting", "objects", "hard"]] = ["y", "led", "cup;laptop", "high ISO"]
    df.loc[df.stem == "A_3", "notes"] = "blurry"
    df.to_csv(csv, index=False)
    (scene_folder / "A_4.dng").write_bytes(b"")
    FAKE_META["A_4"] = (100, 0.01)
    try:
        again = sd.make_scene_table(scene_folder, pd.read_csv(csv, dtype=str, keep_default_na=False))
    finally:
        del FAKE_META["A_4"]
    row = again.set_index("stem")
    assert row.loc["A_2", "lighting"] == "led" and row.loc["A_2", "objects"] == "cup;laptop"
    assert row.loc["A_3", "notes"] == "blurry"
    assert (row.loc["A_4", sd.SCENE_HAND_COLUMNS] == "").all()


def test_capture_inventory_counts_and_markdown(scene_folder):
    inv = sd.capture_inventory(scene_folder.parent)
    r = inv.set_index("folder").loc[scene_folder.name]
    assert (r["raw"], r["jpeg"], r["iso"]) == (3, 2, [64, 400, 2000])
    assert r["shutter_min_s"] == 0.002 and r["shutter_max_s"] == pytest.approx(1 / 15)
    md = sd.inventory_markdown(inv)
    assert md.count("\n") == 2 and f"`{scene_folder.name}` | 3 | 2 | 64, 400, 2000 |" in md


def test_find_jpeg_reports_the_real_name_on_a_case_insensitive_disk(scene_folder, monkeypatch):
    """Regression (found on macOS): probing with_suffix(".JPG").exists() is true for A_2.jpg on a
    case-insensitive file system. Simulate that file system and check the real name comes back."""
    real_exists = sd.Path.exists
    monkeypatch.setattr(sd.Path, "exists", lambda self: real_exists(self) or any(
        p.name.lower() == self.name.lower() for p in self.parent.iterdir()))
    assert (scene_folder / "A_2.JPG").exists()                      # the trap is set
    assert sd.find_jpeg(scene_folder / "A_2.dng").name == "A_2.jpg"
    assert sd.find_jpeg(scene_folder / "A_3.dng") is None


# ---------------------------------------------------------------------------
# COCO class list and hand labels
# ---------------------------------------------------------------------------


def test_rel_keeps_relative_paths_and_strips_the_repo_root():
    assert report.rel("output/project3/x.csv") == os.path.join("output", "project3", "x.csv")
    assert report.rel(report.REPO_ROOT / "README.md") == "README.md"
