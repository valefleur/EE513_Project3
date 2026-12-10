"""Tests for my_library/hdr.py, my_library/hdr_figures.py and project3.run_bracket.
Written with help from Claude Opus 5.5 (Anthropic).

The known-good reference is the course's sensor model, psu_imaging.expose_and_digitize (Prof.
James McNames, lecture 5): Poisson shot noise, Gaussian read noise, a black pedestal and a hard
clip at the white level. On a synthetic bracket built with it, the clipped fraction and the
median signal of each frame are known in closed form, so the summary is checked against those.
"""

import numpy as np
import pandas as pd
import pytest

import my_library.hdr as hdr
import my_library.hdr_figures as hfig
import project3
import psu_imaging as psu

GAIN = (psu.WHITE_LEVEL - psu.BLACK_LEVEL) / psu.FULL_WELL     # DN per electron in the psu model
BLACK4 = np.full(4, float(psu.BLACK_LEVEL))
TIMES = [2.0 ** -k for k in range(6, -1, -1)]                    # 1/64 s .. 1 s, shortest first


def light_map(h=64, w=96, seed=0):
    """Light in full wells per second, log-uniform over 4 decades; the same in all four planes."""
    rng = np.random.default_rng(seed)
    L = 10 ** rng.uniform(-3, 1, size=(h, w))
    return np.stack([L] * 4)


def synthetic_bracket(L, times=TIMES, seed=1, ceiling=None):
    """Bracket from psu.expose_and_digitize; `ceiling` lowers the clip below the white level."""
    rng = np.random.default_rng(seed)
    frames = []
    for t in times:
        dn = psu.expose_and_digitize(L, rng, exposure=t)
        frames.append(np.minimum(dn, ceiling) if ceiling else dn)
    return np.stack(frames).astype(np.uint16)


def frames_table(times=TIMES, iso=200):
    return pd.DataFrame(dict(file=[f"F{i:02d}.dng" for i in range(len(times))], exposure_s=times,
                             iso=iso, white_level=psu.WHITE_LEVEL))


# ---------------------------------------------------------------- clip level

def test_clip_level_finds_the_white_level_of_the_sensor_model():
    planes = synthetic_bracket(light_map())
    assert hdr.clip_level(planes[-1, 1]) == psu.WHITE_LEVEL


def test_clip_level_finds_a_ceiling_below_the_declared_white_level():
    """A ceiling below the declared white level is found (4077 DN, Part 0's clipped-patch mean)."""
    planes = synthetic_bracket(light_map(), ceiling=4077)
    assert hdr.clip_level(planes[-1, 0]) == 4077


def test_clip_level_is_nan_when_nothing_clips():
    planes = synthetic_bracket(light_map())
    assert np.isnan(hdr.clip_level(planes[0, 1]))          # 1/64 s: brightest pixel at 16% of full well


def test_bracket_clip_levels_use_the_frames_that_clip_and_fall_back_to_white():
    planes = synthetic_bracket(light_map(), ceiling=4077)
    per_frame, levels = hdr.bracket_clip_levels(planes, psu.WHITE_LEVEL)
    assert np.isnan(per_frame[0]).all() and (per_frame[-1] == 4077).all()
    assert (levels == 4077).all()
    _, fallback = hdr.bracket_clip_levels(planes[:1], psu.WHITE_LEVEL)
    assert (fallback == psu.WHITE_LEVEL).all()


# ---------------------------------------------------------------- masks and electrons

def test_one_clipped_plane_marks_the_block_and_the_margin_counts():
    f = np.full((4, 2, 3), 1000, np.uint16)
    f[3, 0, 0] = 4090                       # B only, within 8 DN of 4095
    f[1, 1, 2] = 4080                       # G1, 15 DN below: not clipped
    m = hdr.clipped_mask(f, np.full(4, 4095.0))
    assert m.tolist() == [[True, False, False], [False, False, False]]


def test_electrons_and_dim_mask_from_known_dn():
    K = 0.5
    f = np.stack([np.array([[BLACK4[0] + 2 * K * 3, BLACK4[0] + 40 * K]])] * 4).astype(np.uint16)
    e = hdr.electrons_per_pixel(f, BLACK4, K)
    assert e[0, 0] == pytest.approx(6.0) and e[0, 1] == pytest.approx(40.0)
    clipped = np.array([[True, False]])
    assert hdr.dim_mask(f, BLACK4, K, clipped).tolist() == [[False, False]]   # dim but clipped: not dim
    assert hdr.dim_mask(f, BLACK4, K, ~clipped).tolist() == [[True, False]]


def test_summary_matches_the_sensor_model_in_closed_form():
    """Clipped share = P(L t >= 1 - margin / (gain full well)) and median signal = median(min(L t, 1)) full well."""
    L = light_map(h=200, w=300, seed=3)
    planes = synthetic_bracket(L, seed=4)
    s = hdr.bracket_summary(planes, frames_table(), np.full(4, float(psu.WHITE_LEVEL)), BLACK4, GAIN)
    threshold = 1 - hdr.CLIP_MARGIN_DN / (GAIN * psu.FULL_WELL)
    for t, row in zip(TIMES, s.itertuples()):
        expect_clip = 100 * np.mean(L[0] * t >= threshold)
        expect_median = np.median(np.minimum(L[0] * t, 1.0)) * psu.FULL_WELL
        assert row.clipped_pct == pytest.approx(expect_clip, abs=0.5)
        assert row.median_e == pytest.approx(expect_median, rel=0.03, abs=1.0)
        assert row.stops == pytest.approx(np.log2(t / TIMES[-1]))


# ---------------------------------------------------------------- loading and calibration

def fake_files(monkeypatch, times, isos, shape=(4, 8, 8)):
    """Make hdr.load_bracket read fake files: name -> (exposure, iso), planes = exposure-coded."""
    table = {f"F{i:02d}.dng": (t, iso) for i, (t, iso) in enumerate(zip(times, isos))}
    monkeypatch.setattr(hdr.meta, "raw_metadata", lambda p: pd.Series(
        dict(exposure_s=table[str(p)][0], iso=table[str(p)][1], white_level=4095)))
    monkeypatch.setattr(hdr.bu, "load_rggb_planes_dn", lambda p: (
        np.full(shape, int(1000 * table[str(p)][0]), np.uint16), "BGGR"))
    return list(table)


def test_load_bracket_sorts_by_exposure_not_by_file_name(monkeypatch):
    names = fake_files(monkeypatch, [0.5, 0.125, 1.0, 0.25], [200] * 4)
    planes, frames = hdr.load_bracket(names)
    assert frames["exposure_s"].tolist() == [0.125, 0.25, 0.5, 1.0]
    assert frames["file"].tolist() == ["F01.dng", "F03.dng", "F00.dng", "F02.dng"]
    assert planes[:, 0, 0, 0].tolist() == [125, 250, 500, 1000]


def test_load_bracket_refuses_mixed_iso(monkeypatch):
    names = fake_files(monkeypatch, [0.5, 0.25], [200, 400])
    with pytest.raises(ValueError, match="mixes ISOs"):
        hdr.load_bracket(names)


def test_conversion_gain_prefers_measured_ptc_then_vendor_profile(monkeypatch):
    cal = {"noise": pd.DataFrame(dict(iso=[200], K_dn_per_e=[0.79], K_sd=[0.003]))}
    assert hdr.conversion_gain(cal, 200, "x.dng", 528, 4095)[:2] == (0.79, 0.003)
    monkeypatch.setattr(hdr.meta, "noise_profile", lambda p: [(2.0e-4, 1e-6)])
    K, K_sd, src = hdr.conversion_gain(cal, 1000, "x.dng", 528, 4095)
    assert K == pytest.approx(2.0e-4 * (4095 - 528)) and np.isnan(K_sd) and "NoiseProfile" in src
    monkeypatch.setattr(hdr.meta, "noise_profile", lambda p: None)
    with pytest.raises(ValueError):
        hdr.conversion_gain(cal, 1000, "x.dng", 528, 4095)


# ---------------------------------------------------------------- figures and the step

def test_block_reduce_any_keeps_a_single_marked_pixel():
    m = np.zeros((8, 8), bool)
    m[5, 2] = True
    assert hfig.block_reduce(m, 4, "any").tolist() == [[False, False], [True, False]]
    assert hfig.block_reduce(np.arange(16.0).reshape(4, 4), 2)[0, 0] == pytest.approx(2.5)


def test_shutter_label():
    assert hfig.shutter_label(1 / 8000) == "1/8000 s" and hfig.shutter_label(2.0) == "2 s"


def test_focus_window_avoids_clipped_areas():
    """Right half clipped (a bright window), left half textured and unclipped: the window lands left."""
    rng = np.random.default_rng(5)
    L = np.full((96, 96), 5.0)                                    # 5 full wells at 1 s: clips
    L[:, :48] = 0.2 + 0.1 * (rng.random((96, 48)) > 0.5)          # texture, well below full well
    f = synthetic_bracket(np.stack([L] * 4), times=[1.0], seed=6)[0]
    levels = np.full(4, float(psu.WHITE_LEVEL))
    r, c = hfig.focus_check_window(f, BLACK4, levels, size=16, margin=4)
    assert c + 16 <= 48
    assert not hdr.clipped_mask(f[:, r:r + 16, c:c + 16], levels).any()


def test_focus_window_stays_on_the_frame_when_every_window_clips():
    f = np.full((4, 64, 64), psu.WHITE_LEVEL, np.uint16)
    f[:, 20:40, 20:40] = 1000                               # detail, but every 32-px window touches a clip
    r, c = hfig.focus_check_window(f, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), size=32, margin=4)
    assert 4 <= r <= 64 - 4 - 32 and 4 <= c <= 64 - 4 - 32


def test_focus_reference_is_the_farthest_frame_that_shows_the_window_well():
    """Uniform light L = 0.05 full wells/s: at Δt = 2^-k the window holds 450 / 2^k e- per pixel.
    For the last frame (1 s) the farthest frame with at least 100 e- is 1/4 s (112 e-)."""
    L = np.full((4, 48, 48), 0.05)
    planes = synthetic_bracket(L, seed=9)
    levels = np.full(4, float(psu.WHITE_LEVEL))
    ref = hfig.focus_reference_frame(planes, len(planes) - 1, 0, 0, 48, BLACK4, levels, GAIN)
    assert TIMES[ref] == 0.25
    bright = synthetic_bracket(np.full((4, 48, 48), 3.0), seed=10)   # clips from 1/2 s up
    ref = hfig.focus_reference_frame(bright, 0, 0, 0, 48, BLACK4, levels, GAIN)
    assert TIMES[ref] == 0.25                                          # longest frame that does not clip


def test_run_bracket_end_to_end_writes_outputs_within_95_columns(monkeypatch, tmp_path, capsys):
    L = light_map(h=96, w=128, seed=7)
    planes = synthetic_bracket(L, seed=8, ceiling=4077)
    frames = frames_table()
    shuffled = [3, 0, 6, 1, 5, 2, 4]
    names = [frames["file"][i] for i in shuffled]
    by_name = {frames["file"][i]: (planes[i], TIMES[i]) for i in range(len(TIMES))}
    monkeypatch.setattr(project3.meta, "get_image_paths", lambda d: names)
    monkeypatch.setattr(project3, "check_lens", lambda paths, lens: "synthetic lens")
    monkeypatch.setattr(hdr.meta, "raw_metadata", lambda p: pd.Series(
        dict(exposure_s=by_name[p][1], iso=200, white_level=psu.WHITE_LEVEL)))
    monkeypatch.setattr(hdr.bu, "load_rggb_planes_dn", lambda p: (by_name[p][0], "RGGB"))
    dark = pd.DataFrame(dict(iso=200, channel=["R", "G1", "G2", "B"], black_dn=float(psu.BLACK_LEVEL)))
    noise = pd.DataFrame(dict(iso=[200], K_dn_per_e=[GAIN], K_sd=[0.001]))
    monkeypatch.setattr(project3.cal, "load_calibration", lambda: {"dark": dark, "noise": noise})

    args = project3.build_parser().parse_args(["--bracket", "--output", str(tmp_path), "--bracket-dir", "x"])
    got = project3.run_bracket(args)

    assert got["frames"]["exposure_s"].tolist() == TIMES
    assert (got["levels"] == 4077).all() and got["K"] == pytest.approx(GAIN)
    out = tmp_path / "bracket"
    for name in ("bracket_frames.csv", "bracket_frames.txt", "bracket.png", "focus_first.png", "focus_last.png"):
        assert (out / name).stat().st_size > 0
    csv = pd.read_csv(out / "bracket_frames.csv")
    assert list(csv["file"]) == list(frames["file"]) and "clip_G1_dn" in csv
    assert "\\label{tab:bracket}" in (out / "bracket_frames.txt").read_text()
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95
