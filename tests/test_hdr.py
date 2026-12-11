"""Tests for my_library/hdr.py, my_library/hdr_figures.py and project3.run_bracket.
Written with help from Claude Opus 5.5 (Anthropic).

The known-good reference is the course's sensor model, psu_imaging.expose_and_digitize (Prof.
James McNames, lecture 5): Poisson shot noise, Gaussian read noise, a black pedestal and a hard
clip at the white level. On a synthetic bracket built with it, the clipped fraction and the
median signal of each frame are known in closed form, so the summary is checked against those.
"""

import json
from pathlib import Path
import warnings

import cv2
import numpy as np
import pandas as pd
import pytest

import my_library.hdr as hdr
import my_library.hdr_figures as hfig
import my_library.sample_data as sd
import project3
import psu_imaging as psu

GAIN = (psu.WHITE_LEVEL - psu.BLACK_LEVEL) / psu.FULL_WELL     # DN per electron in the psu model
BLACK4 = np.full(4, float(psu.BLACK_LEVEL))
TIMES = [2.0 ** -k for k in range(6, -1, -1)]                    # 1/64 s .. 1 s, shortest first



class StepOut:
    """A step's output folder in a test: StepOut(tmp, "noise") / "noise.png" -> tmp/07_noise/07_noise.png."""

    def __init__(self, root, step):
        self.n = project3.STEPS[step]
        self.dir = root / f"{self.n}_{step}"

    def __truediv__(self, name):
        return self.dir / f"{self.n}_{name}"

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


def test_a_plane_that_never_clips_falls_back_to_white_without_a_warning():
    """On the real ISO 200 bracket green never forms a plateau; np.nanmedian used to warn there."""
    L = light_map()
    L[1:3] *= 0.05                          # greens at most half a full well at 1 s: they never clip
    planes = synthetic_bracket(L, ceiling=4077)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        per_frame, levels = hdr.bracket_clip_levels(planes, psu.WHITE_LEVEL)
    assert np.isnan(per_frame[:, 1:3]).all()
    assert levels.tolist() == [4077, psu.WHITE_LEVEL, psu.WHITE_LEVEL, 4077]


def test_bracket_clip_levels_use_the_frames_that_clip_and_fall_back_to_white():
    planes = synthetic_bracket(light_map(), ceiling=4077)
    per_frame, levels = hdr.bracket_clip_levels(planes, psu.WHITE_LEVEL)
    assert np.isnan(per_frame[0]).all() and (per_frame[-1] == 4077).all()
    assert (levels == 4077).all()
    _, fallback = hdr.bracket_clip_levels(planes[:1], psu.WHITE_LEVEL)
    assert (fallback == psu.WHITE_LEVEL).all()


# ---------------------------------------------------------------- masks and electrons

def test_one_clipped_plane_marks_the_block_and_the_threshold_is_a_fraction_of_the_span():
    black, white = np.full(4, 527.5), np.full(4, 4095.0)
    th = hdr.clip_threshold(white, black)
    assert th == pytest.approx(527.5 + hdr.CLIP_FRACTION * (4095 - 527.5))      # about 4059 DN
    f = np.full((4, 2, 3), 1000, np.uint16)
    f[3, 0, 0] = 4090                       # B only, near the ceiling
    f[1, 1, 2] = 4077                       # G1 at Part 0's clipped-patch mean: clipped (8 DN margin missed it)
    f[2, 0, 2] = int(th[2]) - 1             # G2 just below the threshold: not clipped
    m = hdr.clipped_mask(f, white, black)
    assert m.tolist() == [[True, False, False], [False, False, True]]


PULL = 77            # the real bulb: 4095 at 1/2000 s, 4018 DN at 1 s (DECISIONS.md, Part 1)


def pulled_down(planes, times=TIMES, from_t=1 / 8):
    """Saturated pixels read PULL DN under the white level in frames of `from_t` and longer."""
    out = planes.copy()
    for k, t in enumerate(times):
        if t >= from_t:
            out[k][out[k] >= psu.WHITE_LEVEL] = psu.WHITE_LEVEL - PULL
    return out


def ladder(planes, times=TIMES, **kw):
    return hdr.ladder_clipped_masks(planes, frames_table(times), np.full(4, float(psu.WHITE_LEVEL)), BLACK4,
                                    GAIN, psu.READ_NOISE, **kw)


def test_ladder_catches_saturated_blocks_that_read_below_the_threshold():
    """Truth from the light map: a block is saturated in frame k if L t >= 1. With the pull-down
    the single-frame mask misses nearly all of them in the long frames; the ladder catches every
    block at least 10% past saturation, and flags almost nothing that is 10% under it."""
    L = light_map(h=128, w=128, seed=5)
    planes = pulled_down(synthetic_bracket(L, seed=6))
    masks = ladder(planes, grow=0)
    for k, t in enumerate(TIMES):
        direct = hdr.clipped_mask(planes[k], np.full(4, float(psu.WHITE_LEVEL)), BLACK4)
        over, under = L[0] * t >= 1.1, L[0] * t < 0.9
        assert masks[k][over].all()
        assert masks[k][under].mean() < 1e-3
        if t >= 1 / 8:
            assert direct[over].mean() < 0.05          # what clipped_mask alone would keep as valid


def test_ladder_only_adds_and_never_unclips():
    L = light_map(h=96, w=96, seed=7)
    planes = pulled_down(synthetic_bracket(L, seed=8))
    masks = ladder(planes, grow=0)
    for k in range(len(TIMES)):
        assert (masks[k] >= hdr.clipped_mask(planes[k], np.full(4, float(psu.WHITE_LEVEL)), BLACK4)).all()
        if k:
            assert (masks[k] >= masks[k - 1]).all()     # clipped once, clipped in every longer frame


def test_ladder_ignores_warm_pixels_that_dim_extrapolation_would_clip():
    """A fixed +30 DN offset on 2% of pixels, in a bracket that never clips. Predicting from dim
    pixels (min_level 0) would multiply the offset by up to 64x and mark them clipped."""
    rng = np.random.default_rng(9)
    planes = synthetic_bracket(0.08 * light_map(seed=10), seed=11).astype(np.int32)  # L t <= 0.8
    warm = rng.random(planes.shape[1:]) < 0.02
    planes = np.clip(planes + 30 * warm, 0, psu.WHITE_LEVEL).astype(np.uint16)
    assert not ladder(planes).any()
    assert ladder(planes, min_level=0.0, grow=0).any()


def test_ladder_grows_carried_clipping_for_shifted_frames_but_not_hot_pixels():
    """A bright disc, and frames from 1/8 s on shifted 1 plane px: the shorter frames' clipping
    lands next to the disc, so without growth some saturated blocks are missed; with 2 px none
    are. A hot pixel at the ceiling in every frame stays one block."""
    yy, xx = np.mgrid[0:80, 0:80]
    L = np.where((yy - 40) ** 2 + (xx - 40) ** 2 < 15 ** 2, 20.0, 0.05)
    rng = np.random.default_rng(12)
    frames = []
    for t in TIMES:
        Lk = np.roll(L, 1, axis=1) if t >= 1 / 8 else L
        frames.append(psu.expose_and_digitize(np.stack([Lk] * 4), rng, exposure=t))
    planes = pulled_down(np.stack(frames).astype(np.uint16))
    truth = [(np.roll(L, 1, axis=1) if t >= 1 / 8 else L) * t >= 1.1 for t in TIMES]
    assert not all(m[tr].all() for m, tr in zip(ladder(planes, grow=0), truth))
    assert all(m[tr].all() for m, tr in zip(ladder(planes, grow=2), truth))
    hot = synthetic_bracket(0.08 * light_map(seed=13), seed=14)
    hot[:, 1, 10, 10] = psu.WHITE_LEVEL
    assert all(m.sum() == 1 and m[10, 10] for m in ladder(hot, grow=2))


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
    threshold = hdr.CLIP_FRACTION           # (DN - black) / span >= fraction  <=>  L t >= fraction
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


# ---------------------------------------------------------------- crops, ceiling, linearity input

def test_sensor_to_plane_halves_every_number():
    rows, cols = hdr.sensor_to_plane((2094, 2298, 118, 216))
    assert (rows.start, rows.stop, cols.start, cols.stop) == (1047, 1106, 1149, 1257)


def test_ceiling_table_counts_pixels_near_white_and_probes_a_bulb():
    f = np.full((1, 4, 20, 20), 1000, np.uint16)
    f[0, 1, 5, 5] = 4095                       # one clipped G1 pixel at plane (5, 5) = sensor (10, 10)
    f[0, 3, 0, :3] = 4090                      # three B pixels above the clip threshold
    f[0, 0, 0, :2] = 4000                      # two R pixels below it (about 4059 DN)
    t = hdr.ceiling_table(f, frames_table(times=[1.0]), 4095, np.full(4, 527.5), probes=[("bulb", 12, 12)])
    r = t.iloc[0]
    assert (r.max_G1, r.near_G1, r.near_B, r.near_R, r.bulb) == (4095, 1, 3, 0, 4095)


def test_linearity_chain_on_the_sensor_model():
    """linearity_test.py's fits on hdr.bracket_patch_levels: the psu model is linear by construction,
    and the same bracket through a 1/2.2 gamma must come out curved."""
    import linearity_test as lt
    L = np.full((4, 64, 64), 0.6)                             # 0.6 full wells per second, flat
    times = [2.0 ** -k for k in range(10, -1, -1)]
    planes = synthetic_bracket(L, times=times, seed=11)
    patches = [("a", (0, 0, 64, 64)), ("b", (64, 64, 64, 64))]
    levels = np.full(4, float(psu.WHITE_LEVEL))
    df = hdr.bracket_patch_levels(planes, frames_table(times), patches, BLACK4, levels)
    assert set(df["patch_name"]) == {"a", "b"} and len(df) == len(times) * 2 * 2
    res = lt.analyze_curves(lt.build_curves(df), n_boot=200)
    assert (res["verdict"] == "LINEAR").all()
    assert np.allclose(res["exponent"], 1, atol=0.02)
    span = psu.WHITE_LEVEL - psu.BLACK_LEVEL
    curved = (BLACK4[0] + span * ((planes.astype(float) - BLACK4[0]).clip(0) / span) ** (1 / 2.2)).astype(np.uint16)
    res = lt.analyze_curves(lt.build_curves(hdr.bracket_patch_levels(curved, frames_table(times), patches,
                                                                     BLACK4, levels)), n_boot=200)
    assert res["verdict"].str.startswith("NOT LINEAR").all()


def test_read_noise_prefers_measured_then_vendor_profile(monkeypatch):
    cal = {"noise": pd.DataFrame(dict(iso=[200], read_e=[2.87]))}
    assert hdr.read_noise_e(cal, 200, "x.dng", 0.79, 528, 4095) == 2.87
    monkeypatch.setattr(hdr.meta, "noise_profile", lambda p: [(2e-4, 1e-6)])
    assert hdr.read_noise_e(cal, 1000, "x.dng", 0.8, 528, 4095) == pytest.approx(1e-3 * 3567 / 0.8)


# ---------------------------------------------------------------- focus check

def test_gradient_energy_of_pure_noise_is_explained_by_the_noise_term():
    """A flat level of 100 with noise sigma 2: every pair's relative noise is 8 / 100^2."""
    rng = np.random.default_rng(12)
    var = np.full((300, 300), 4.0)
    flat = np.full((300, 300), 100.0)
    G, N, n = hdr.gradient_energy(100 + rng.normal(0, 2, (300, 300)), var, flat, flat, np.ones((300, 300), bool))
    assert G == pytest.approx(N, rel=0.03) and N == pytest.approx(8e-4, rel=0.01) and n == 2 * 300 * 299


def test_contrast_energy_does_not_depend_on_brightness():
    """Same texture at 10x and 1000x: the contrast energy is the same."""
    rng = np.random.default_rng(14)
    texture = 1 + 0.2 * rng.random((100, 100))
    ones = np.ones((100, 100), bool)
    dim = hdr.gradient_energy(10 * texture, 10 * texture, 10 * texture, 10 * texture, ones)[0]
    bright = hdr.gradient_energy(1000 * texture, 1000 * texture, 1000 * texture, 1000 * texture, ones)[0]
    assert dim == pytest.approx(bright, rel=1e-3)


def textured_light(h=160, w=160):
    """Square-wave texture (edges) on a ramp over about 2.5 decades: full wells per second."""
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.02 * (1 + np.exp(np.linspace(-3, 3, w)))[None, :]
    return cv2.GaussianBlur(base * (1 + 0.6 * np.sign(np.sin(xx / 5) * np.sin(yy / 7))), (0, 0), 0.7)


def focus_bracket(blur_at=None, seed=13):
    L = textured_light()
    times = [2.0 ** -k for k in range(8, -1, -1)]
    rng = np.random.default_rng(seed)
    frames = []
    for i, t in enumerate(times):
        Li = cv2.GaussianBlur(L, (0, 0), 2.0) if i == blur_at else L
        frames.append(psu.expose_and_digitize(np.stack([Li] * 4), rng, exposure=t).astype(np.uint16))
    return np.stack(frames), frames_table(times)


def focus(planes, frames):
    return hdr.focus_ratios(planes, frames, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), GAIN, psu.READ_NOISE,
                            (0, 0, 320, 320))


def test_focus_ratios_are_one_when_every_frame_is_equally_sharp():
    r = focus(*focus_bracket())
    trusted = r[r["flag"] != "low SNR"]
    assert len(trusted) >= 5 and (trusted["flag"] == "ok").all()
    strong = r[np.minimum(r["snr_a"], r["snr_b"]) >= 1.5]      # both frames well above their noise
    assert len(strong) >= 4 and np.allclose(strong["ratio"], 1, atol=0.05)


def test_focus_ratios_flag_a_blurred_frame_from_both_sides():
    """The signature of one frame out of focus: ratio >> 1 into it, << 1 out of it."""
    r = focus(*focus_bracket(blur_at=4))
    assert r.loc[3, "flag"] == "check" and r.loc[3, "ratio"] > 2
    assert r.loc[4, "flag"] == "check" and r.loc[4, "ratio"] < 0.5
    assert (r.drop(index=[3, 4])["flag"] != "check").all()


def test_focus_ratios_flag_a_frame_whose_edges_sink_into_its_noise():
    """A frame with no edges at all (flat light): its edge energy is about 0, at times below its noise
    term. That is the worst focus failure, so both pairs must read 'check', not 'low SNR' (gating on
    the weaker frame did that). Seed 2 gives an edge energy below the noise term (the 0 ratio)."""
    L = textured_light()
    times = [2.0 ** -k for k in range(8, -1, -1)]
    seen_below_noise = False
    for seed in range(3):
        rng = np.random.default_rng(seed)
        planes = np.stack([psu.expose_and_digitize(np.stack([np.full_like(L, L.mean()) if i == 4 else L] * 4), rng,
                                                   exposure=t).astype(np.uint16) for i, t in enumerate(times)])
        r = focus(planes, frames_table(times))
        assert (r.loc[[3, 4], "flag"] == "check").all()
        assert r.loc[3, "ratio"] > 10 and r.loc[4, "ratio"] < 0.1
        seen_below_noise |= bool(r.loc[4, "snr_a"] <= 0)
    assert seen_below_noise


def test_focus_noise_term_follows_the_green_to_green_correlation():
    """Flat light, G2 a copy of G1 (rho_g = 1): with rho_g = 1 the noise term explains all the
    neighbor contrast (edge/noise about 0); assuming independent greens (rho_g = 0) halves the
    noise term and reports noise as edges (edge/noise about 1)."""
    times = [2.0 ** -k for k in range(3, -1, -1)]
    rng = np.random.default_rng(21)
    L = np.full((4, 160, 160), 0.3)
    planes = np.stack([psu.expose_and_digitize(L, rng, exposure=t).astype(np.uint16) for t in times])
    planes[:, 2] = planes[:, 1]
    rect = (0, 0, 320, 320)
    args = (planes, frames_table(times), BLACK4, np.full(4, float(psu.WHITE_LEVEL)), GAIN, psu.READ_NOISE, rect)
    right, wrong = hdr.focus_ratios(*args, rho_g=1.0), hdr.focus_ratios(*args)
    assert np.allclose(right["snr_a"], 0, atol=0.1) and np.allclose(wrong["snr_a"], 1, atol=0.15)


# ---------------------------------------------------------------- the steps, end to end

# ---------------------------------------------------------------- alignment

def shifted_bracket(seed, rotate_frame=None, angle=0.3, n=14):
    """psu bracket, 1/8000 s up in 1-stop steps, every frame shifted by a known sub-pixel amount.

    A dark textured room, four bulbs that clip, and a detailed bright object; the true shifts are a
    random walk of 0.35 px steps, zero at frame 7. Optionally one frame is also rotated.
    """
    rng = np.random.default_rng(seed)
    h, w = 400, 520
    yy, xx = np.mgrid[0:h, 0:w]
    L = cv2.GaussianBlur(0.004 * (1 + xx / w) * (1 + 0.5 * np.sign(np.sin(xx / 6) * np.sin(yy / 9))), (0, 0), 0.8)
    for cy, cx in [(120, 120), (160, 300), (300, 230), (80, 420)]:
        L += 40 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 30)
    L += 0.3 * np.exp(-((yy - 200) ** 2 + (xx - 200) ** 2) / 3000) * (1 + np.sin(xx / 2.5) * np.cos(yy / 3.5))
    times = [1 / 8000 * 2 ** k for k in range(n)]
    true = np.cumsum(rng.normal(0, 0.35, (n, 2)), axis=0)
    true -= true[7]
    out = []
    for i, t in enumerate(times):
        M = np.float32([[1, 0, true[i, 0]], [0, 1, true[i, 1]]])
        if i == rotate_frame:
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            M[:, 2] += true[i]
        Li = cv2.warpAffine(L, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        out.append(psu.expose_and_digitize(np.stack([Li] * 4), rng, exposure=t).astype(np.uint16))
    return np.stack(out), frames_table(times), true


def test_common_range_pair_makes_out_of_range_areas_identical():
    f = np.full((4, 8, 8), psu.BLACK_LEVEL + 2000, np.uint16)
    f[:, :2] = psu.WHITE_LEVEL                         # clipped in the long frame
    g = np.full((4, 8, 8), psu.BLACK_LEVEL + 1000, np.uint16)
    g[:, :2] = psu.BLACK_LEVEL + 3000                  # the same area, unclipped, in the short frame
    a, b, (lo, hi) = hdr.common_range_pair(g, f, 0.5, 1.0, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), GAIN)
    assert np.allclose(a[2:], b[2:])                   # same light in range: same value
    assert np.allclose(a[:2], np.log(hi)) and np.allclose(b[:2], np.log(hi))   # both flat at hi
    assert lo == pytest.approx(hdr.DIM_ELECTRONS * GAIN / 0.5)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bracket_shifts_recover_known_shifts_and_beat_phase_correlation(seed):
    """Known sub-pixel shifts on the course sensor model: every frame within 0.2 px, RMS under 0.07 px.
    The phase-correlation cross-check, on the same images, errs more (why it is not the main estimate)."""
    planes, frames, true = shifted_bracket(seed)
    pairs, shifts = hdr.bracket_shifts(planes, frames, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), GAIN, 7)
    err = shifts - true
    assert np.abs(err).max() < 0.2 and np.sqrt((err ** 2).mean()) < 0.07
    step_true = np.diff(true, axis=0)
    cc = pairs[["dx", "dy"]].to_numpy() - step_true
    pc = cc + pairs[["pc_ddx", "pc_ddy"]].to_numpy()
    assert np.sqrt((cc ** 2).mean()) < np.sqrt((pc ** 2).mean())
    assert (pairs["rms_after"] <= pairs["rms_before"] + 1e-4).mean() >= 0.8


def test_rotation_shows_in_the_pairs_into_and_out_of_the_rotated_frame():
    planes, frames, _ = shifted_bracket(0, rotate_frame=10, angle=0.3)
    pairs, _ = hdr.bracket_shifts(planes, frames, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), GAIN, 7)
    rot = pairs["rot_deg"].to_numpy()
    assert rot[9] < -0.15 and rot[10] > 0.15                     # into frame 10, then out of it
    assert np.abs(np.delete(rot, [9, 10])).max() < 0.1


def test_alignment_reference_is_the_longest_unclipped_frame_on_the_most_blocks():
    """Masks are monotone up the ladder (clipped once, clipped after). Frame 2 unclipped on 70% of
    blocks: it carries the merge there and is the reference. If it clips on 60%, frame 1 is the
    longest unclipped on more blocks (the 60%, against 40%) and becomes the reference."""
    c = np.zeros((3, 10, 10), bool)
    c[2, :3] = True
    assert hdr.alignment_reference(c) == 2
    c[2, :6] = True
    assert hdr.alignment_reference(c) == 1
    c[:, 0, 0] = True                                  # a block clipped everywhere counts for none
    assert hdr.alignment_reference(c) == 1


def _dim_colored_bracket(seed=51, n=10):
    """Flat light with R at 0.25x and B at 0.5x green, dim enough that read noise matters, and each
    frame off by its own factor (1 + e_j), e_j within +/- 5% (an exposure-time error), no noise."""
    times = np.array([2.0 ** -k for k in range(n - 1, -1, -1)])
    E = np.array([5.0, 20.0, 20.0, 10.0])                       # DN/s above black: R, G1, G2, B
    err = 1 + np.random.default_rng(seed).uniform(-0.05, 0.05, n)
    planes = np.stack([BLACK4[0] + (E * t * e)[:, None, None] * np.ones((4, 6, 6)) for t, e in zip(times, err)])
    return planes, times, E


def test_merge_weights_are_shared_by_the_four_planes_so_exposure_errors_keep_the_color():
    """One weight per frame: whatever each frame's error, R:G and B:G of the merge are exact. Weights
    computed per plane (written out here: the pre-patch-034 behavior) tint the result, if only a
    little: 0.09% here, at most 0.6% for +/- 5% errors across 0.5-5000 DN/s."""
    planes, times, E = _dim_colored_bracket()
    none = np.zeros((len(times), 6, 6), bool)
    m = hdr.merge_radiance(planes, frames_table(times), BLACK4, np.full(4, float(psu.WHITE_LEVEL)), none,
                           GAIN, psu.READ_NOISE)
    G = (m["E"][1] + m["E"][2]) / 2
    assert np.allclose(m["E"][0] / G, 0.25, rtol=1e-5) and np.allclose(m["E"][3] / G, 0.5, rtol=1e-5)
    c = (GAIN * psu.READ_NOISE) ** 2 + 1 / 12
    z = planes - BLACK4[0]
    per_plane = []
    for p_ in range(4):                                         # weights from each plane's own E0
        E0 = z[:, p_].sum(axis=0) / times.sum()
        w = times[:, None, None] / (GAIN * E0 * times[:, None, None] + c)
        per_plane.append((w * z[:, p_]).sum(axis=0) / (w * times[:, None, None]).sum(axis=0))
    tint = per_plane[0] / ((per_plane[1] + per_plane[2]) / 2)
    assert np.abs(tint / 0.25 - 1).max() > 3e-4                 # small (0.09% here) but not exact


def test_merge_variance_per_plane_uses_shared_weights_and_costs_red_little():
    """var(Ê_c) = sum w_j^2 var_jc / (sum w_j dt_j)^2 with green's weights and plane c's own
    variance; for red (a quarter of green) within 4% of the per-plane minimum."""
    planes, times, E = _dim_colored_bracket()
    planes = np.stack([BLACK4[0] + E[:, None, None] * t * np.ones((4, 6, 6)) for t in times])   # no errors
    none = np.zeros((len(times), 6, 6), bool)
    m = hdr.merge_radiance(planes, frames_table(times), BLACK4, np.full(4, float(psu.WHITE_LEVEL)), none,
                           GAIN, psu.READ_NOISE)
    c = (GAIN * psu.READ_NOISE) ** 2 + 1 / 12
    w = times / (GAIN * E[1] * times + c)
    for p_ in range(4):
        v = GAIN * E[p_] * times + c
        want = np.sum(w ** 2 * v) / np.sum(w * times) ** 2
        assert np.allclose(m["var"][p_], want, rtol=1e-4)
    opt_red = 1 / np.sum(times ** 2 / (GAIN * E[0] * times + c))
    assert 1.0 <= m["var"][0].mean() / opt_red < 1.04


EXPOSURE_ERR = np.array([1.04, 1.03, 1.02, 1.0, 1.0, 0.99, 1.0])   # per frame of TIMES; short frames high


def _bracket_with_exposure_errors(seed=1, err=EXPOSURE_ERR):
    """Smooth scene over 4 decades; frame j integrates t_j err_j while EXIF says t_j."""
    f = _random_scene(5, 256)
    f = (f - f.min()) / (f.max() - f.min())
    L = np.stack([10 ** (-3 + 4 * f)] * 4)
    rng = np.random.default_rng(seed)
    planes = np.stack([psu.expose_and_digitize(L, rng, exposure=t * e).astype(np.uint16) for t, e in zip(TIMES, err)])
    frames = frames_table(TIMES)
    lv = np.full(4, float(psu.WHITE_LEVEL))
    clipped = hdr.ladder_clipped_masks(planes, frames, lv, BLACK4, GAIN, psu.READ_NOISE)
    return planes, frames, lv, clipped


def test_exposure_ratios_recover_known_exposure_errors_with_honest_intervals():
    """Frames 4%, 3%, 2% long and one 1% short: the chained effective times, anchored at the 1 s
    frame, are within 0.5% of the truth, and every frame's 95% interval covers it."""
    planes, frames, lv, clipped = _bracket_with_exposure_errors()
    pairs = hdr.exposure_ratios(planes, frames, BLACK4, lv, clipped)
    assert pairs["measured"].all()
    eff = hdr.effective_exposures(pairs, frames, len(TIMES) - 1)
    truth = np.array(TIMES) * EXPOSURE_ERR
    assert np.allclose(eff["effective_s"], truth, rtol=5e-3)
    assert ((eff["lo_s"] <= truth * (1 + 1e-12)) & (truth <= eff["hi_s"] * (1 + 1e-12))).all()
    assert abs(pairs["dev_pct"].iloc[0] - 100 * (1.03 / 1.04 - 1)) < 0.3


def test_merging_with_measured_times_removes_the_short_frames_bias():
    """With EXIF times the frames that ran long read above the merge and the one that ran short
    below it (mean chi about +0.25 and -0.22: most of their blocks are dim, where a few percent is
    small against the noise); with the measured times every frame's mean chi is within 0.08 of 0."""
    planes, frames, lv, clipped = _bracket_with_exposure_errors(seed=2)
    pairs = hdr.exposure_ratios(planes, frames, BLACK4, lv, clipped)
    fm = frames.assign(exposure_s=hdr.effective_exposures(pairs, frames, len(TIMES) - 1)["effective_s"].to_numpy())
    chi = {}
    for name, fr in (("exif", frames), ("measured", fm)):
        m = hdr.merge_radiance(planes, fr, BLACK4, lv, clipped, GAIN, psu.READ_NOISE)
        chi[name] = hdr.frame_consistency(planes, fr, BLACK4, lv, m, clipped, GAIN, psu.READ_NOISE)["mean_chi"]
    assert (chi["exif"].iloc[:3] > 0.15).all() and chi["exif"].iloc[5] < -0.15
    assert (chi["measured"].abs() < 0.08).all()


def test_a_pair_with_too_few_usable_blocks_keeps_its_exif_ratio():
    planes = synthetic_bracket(1e-3 * light_map(seed=3))             # far too dark to measure anything
    frames = frames_table(TIMES)
    lv = np.full(4, float(psu.WHITE_LEVEL))
    clipped = np.zeros((len(TIMES),) + planes.shape[2:], bool)
    pairs = hdr.exposure_ratios(planes, frames, BLACK4, lv, clipped)
    assert not pairs["measured"].any() and pairs["ratio"].isna().all()
    eff = hdr.effective_exposures(pairs, frames, 3)
    assert np.allclose(eff["effective_s"], TIMES) and np.allclose(eff["dev_pct"], 0)


def test_merged_noise_as_recorded_is_merging_alone():
    """Flat light, every frame unclipped: the inverse-variance merge's predicted variance is exactly
    1 / sum dt^2 / (K E dt + c), the best frame's (K E dt_max + c) / dt_max^2; with the resampling
    factor applied the merge reads lower by that factor, which is interpolation, not merging."""
    times = [2.0 ** -k for k in range(4, -1, -1)]
    E = 2000.0                                          # DN/s above black: 2000 DN in the 1 s frame
    planes = np.stack([np.full((4, 8, 8), BLACK4[0] + E * t) for t in times]).round().astype(np.uint16)
    fr = frames_table(times)
    none = np.zeros((len(times), 8, 8), bool)
    args = (planes, fr, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), none, GAIN, psu.READ_NOISE)
    c = (GAIN * psu.READ_NOISE) ** 2 + 1 / 12
    t = np.array(times)
    rec = hdr.merge_radiance(*args)
    want = 1 / np.sum(t ** 2 / (GAIN * E * t + c))
    assert np.allclose(rec["var"][1], want, rtol=2e-3)
    assert want < (GAIN * E + c) / 1.0 ** 2                      # lower than the best (1 s) frame alone
    scale = hdr.resample_variance_factor(np.array([[0.5, 0.5]] * 4 + [[0.0, 0.0]]))   # all but 1 s shifted
    rs = hdr.merge_radiance(*args, var_scale=scale)
    assert (rs["var"][1] < rec["var"][1]).all()


# ---------------------------------------------------------------- merge

MERGE_TIMES = [1 / 8000 * 2 ** k for k in range(14)]
MERGE_L = np.array([0.0005, 0.005, 0.05, 0.5, 5, 50])          # full wells per second


def merge_strip(rng):
    """One psu bracket of an 8 x 48 strip: six light levels over five decades, 8 columns each."""
    L = np.repeat(MERGE_L, 8)[None, :].repeat(8, 0)
    return np.stack([psu.expose_and_digitize(np.stack([L] * 4), rng, exposure=t).astype(np.uint16)
                     for t in MERGE_TIMES]), L


def test_merge_is_unbiased_and_its_predicted_noise_matches_monte_carlo():
    """Known light on the course sensor model, 120 brackets: the merge recovers it, the predicted
    sd matches the measured spread, and inverse-variance weights are quieter in the dark."""
    rng = np.random.default_rng(20)
    frames = frames_table(MERGE_TIMES)
    levels = np.full(4, float(psu.WHITE_LEVEL))
    E = {m: [] for m in ("notebook", "inverse_variance")}
    V = {m: [] for m in E}
    for _ in range(120):
        planes, L = merge_strip(rng)
        clipped = np.stack([hdr.clipped_mask(f, levels, BLACK4) for f in planes])
        for m in E:
            out = hdr.merge_radiance(planes, frames, BLACK4, levels, clipped, GAIN, psu.READ_NOISE, method=m)
            E[m].append(out["E"][1])
            V[m].append(out["var"][1])
    truth = MERGE_L * psu.FULL_WELL * GAIN
    sd = {}
    for m in E:
        e, v = np.array(E[m]), np.array(V[m])
        for k, tr in enumerate(truth):
            col = np.s_[:, :, 8 * k:8 * k + 8]
            measured, predicted = e[col].std(), np.sqrt(v[col].mean())
            assert predicted == pytest.approx(measured, rel=0.1), (m, k)
            if k >= 1:
                assert abs(e[col].mean() / tr - 1) < 3 * measured / tr / np.sqrt(e[col].size) + 0.002, (m, k)
        sd[m] = [e[:, :, 8 * k:8 * k + 8].std() for k in range(len(truth))]
    assert sd["inverse_variance"][0] < 0.7 * sd["notebook"][0]           # darkest: much quieter
    assert np.allclose(sd["inverse_variance"][3:], sd["notebook"][3:], rtol=0.02)   # bright: the same


def test_resample_variance_factor_matches_bilinear_noise_on_white_noise():
    """Whole pixels: 1; half a pixel on both axes: 0.25; checked against bilinear-shifted white noise."""
    f = hdr.resample_variance_factor(np.array([[0.0, 0.0], [2.0, -3.0], [0.5, 0.5], [0.5, 0.0], [0.3, -1.25]]))
    assert np.allclose(f[:4], [1, 1, 0.25, 0.5])
    noise = np.random.default_rng(25).normal(0, 10, (400, 400)).astype(np.float32)
    shifted = cv2.warpAffine(noise, np.float32([[1, 0, -0.3], [0, 1, 1.25]]), (400, 400), flags=cv2.INTER_LINEAR)
    assert shifted[10:-10, 10:-10].var() / noise.var() == pytest.approx(f[4], rel=0.03)


def test_merge_taper_is_one_below_0_9_zero_at_the_threshold_and_zero_where_clipped():
    span = psu.WHITE_LEVEL - psu.BLACK_LEVEL
    x = np.array([0.5, 0.9, 0.945, 0.99, 1.0])
    f = np.stack([np.round(psu.BLACK_LEVEL + x * span)[None, :]] * 4).astype(np.uint16)
    clipped = np.array([[False, False, False, False, False]])
    w = hdr.merge_taper(f, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), clipped)[0]
    assert w[0] == 1 and w[1] == pytest.approx(1, abs=1e-3) and w[2] == pytest.approx(0.5, abs=0.01)
    assert w[3] == pytest.approx(0, abs=1e-3) and w[4] == 0
    assert hdr.merge_taper(f, BLACK4, np.full(4, float(psu.WHITE_LEVEL)), ~clipped).max() == 0


def test_resample_variance_factor_with_correlated_noise():
    """Noise sharpened so neighbors correlate (rho about -0.1, like these files): bilinear shifting
    lowers its variance by the factor with rho, which white noise's formula overstates."""
    rng = np.random.default_rng(26)
    k = np.array([-0.06, 1.12, -0.06], np.float32)
    noise = cv2.sepFilter2D(rng.normal(0, 10, (600, 600)).astype(np.float32), -1, k, k)
    rho = float(np.mean([np.corrcoef(noise[:, :-1].ravel(), noise[:, 1:].ravel())[0, 1],
                         np.corrcoef(noise[:-1].ravel(), noise[1:].ravel())[0, 1]]))
    shift = np.array([[0.45, -0.3]])
    shifted = cv2.warpAffine(noise, np.float32([[1, 0, -0.45], [0, 1, 0.3]]), (600, 600), flags=cv2.INTER_LINEAR)
    measured = shifted[10:-10, 10:-10].var() / noise[10:-10, 10:-10].var()
    assert measured == pytest.approx(hdr.resample_variance_factor(shift, rho)[0], rel=0.02)
    assert hdr.resample_variance_factor(shift)[0] > 1.05 * measured            # rho = 0 overstates it


def test_smoothed_taper_removes_the_bias_of_weighting_by_a_blocks_own_value():
    """Flat light at 0.945 of the span in the long frame (taper 0.5) and half that in the short one:
    a weight set by each block's own value pulls the merge low (about -0.02%, small but 6 standard
    errors); set by the smoothed frame, the merge's mean is within 3 standard errors of the truth."""
    times = [0.5, 1.0]
    span = psu.WHITE_LEVEL - psu.BLACK_LEVEL
    E = 0.945 * span                                             # DN/s above black
    rng = np.random.default_rng(27)
    planes = np.stack([BLACK4[0] + E * t + rng.normal(0, 1, (4, 300, 300)) * np.sqrt(GAIN * E * t)
                       for t in times]).astype(np.float32)
    frames = frames_table(times)
    levels = np.full(4, float(psu.WHITE_LEVEL))
    clipped = np.zeros((2, 300, 300), bool)
    m = hdr.merge_radiance(planes, frames, BLACK4, levels, clipped, GAIN, psu.READ_NOISE)
    se = float(m["E"][1].std() / np.sqrt(m["E"][1].size))
    assert abs(m["E"][1].mean() - E) < 3 * se
    orig = hdr.MERGE_TAPER_SMOOTH
    try:
        hdr.MERGE_TAPER_SMOOTH = 0.0                             # the block's own value
        own = hdr.merge_radiance(planes, frames, BLACK4, levels, clipped, GAIN, psu.READ_NOISE)
    finally:
        hdr.MERGE_TAPER_SMOOTH = orig
    assert own["E"][1].mean() < E - 4 * se          # real but small: about -0.02% here (6 se)


def test_align_planes_undoes_a_known_shift_on_every_plane():
    yy, xx = np.mgrid[0:64, 0:64]
    img = (1000 + 800 * np.sin(xx / 5) * np.cos(yy / 7)).astype(np.float32)
    moved = cv2.warpAffine(img, np.float32([[1, 0, 1.5], [0, 1, -0.75]]), (64, 64), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_REFLECT)
    planes = np.stack([np.stack([img] * 4), np.stack([moved] * 4)]).round().astype(np.uint16)
    out = hdr.align_planes(planes, np.array([[0.0, 0.0], [1.5, -0.75]]))
    assert out.dtype == np.uint16 and (out[0] == planes[0]).all()
    inner = np.s_[:, 6:-6, 6:-6]
    assert np.abs(out[1][inner].astype(float) - planes[0][inner]).max() < 25          # bilinear vs cubic
    assert np.abs(out[1][inner].astype(float) - planes[0][inner]).mean() < 4


def test_aligned_masks_grow_only_on_resampled_frames():
    planes = synthetic_bracket(light_map(h=40, w=40, seed=21), seed=22)
    shifts = np.zeros((len(planes), 2))
    shifts[1:] = 0.3
    base = hdr.ladder_clipped_masks(planes, frames_table(), np.full(4, float(psu.WHITE_LEVEL)), BLACK4,
                                    GAIN, psu.READ_NOISE, grow=1)
    grown = hdr.aligned_clipped_masks(planes, frames_table(), np.full(4, float(psu.WHITE_LEVEL)), BLACK4,
                                      GAIN, psu.READ_NOISE, shifts)
    assert (grown[0] == base[0]).all()
    assert (grown[1:] >= base[1:]).all() and grown[-1].sum() > base[-1].sum()


def test_frame_consistency_is_about_one_and_catches_a_frame_that_reads_high():
    rng = np.random.default_rng(23)
    planes, _ = merge_strip(rng)
    frames = frames_table(MERGE_TIMES)
    levels = np.full(4, float(psu.WHITE_LEVEL))
    clipped = np.stack([hdr.clipped_mask(f, levels, BLACK4) for f in planes])
    merged = hdr.merge_radiance(planes, frames, BLACK4, levels, clipped, GAIN, psu.READ_NOISE)
    c = hdr.frame_consistency(planes, frames, BLACK4, levels, merged, clipped, GAIN, psu.READ_NOISE)
    used = c[c["n_blocks"] >= 50]
    # The frame's own share of the merge is taken out of its noise, so agreeing frames read about 1
    # whatever their share (dividing by the frame's noise alone read 0.6-1.2 here).
    assert len(used) >= 8 and used["rms_chi"].between(0.85, 1.15).all() and used["mean_chi"].abs().max() < 0.4
    high = planes.copy()
    high[9] = np.clip(BLACK4[0] + (high[9].astype(float) - BLACK4[0]) * 1.05, 0, psu.WHITE_LEVEL).astype(np.uint16)
    merged = hdr.merge_radiance(high, frames, BLACK4, levels, clipped, GAIN, psu.READ_NOISE)
    c = hdr.frame_consistency(high, frames, BLACK4, levels, merged, clipped, GAIN, psu.READ_NOISE)
    others = c.drop(index=9)
    assert c.loc[9, "mean_chi"] > 0.6 and c.loc[9, "mean_chi"] > 2.5 * others["mean_chi"].abs().max()
    assert c.loc[9, "rms_chi"] > 1.4 and others["rms_chi"].max() < 1.3       # a neighbor feels frame 9's bias


def test_radiance_rgb_keeps_neutral_gray_neutral_and_never_negative():
    gains = np.array([2.0, 1.0, 1.5])
    planes = np.stack([np.full((6, 6), 100 / 2.0), np.full((6, 6), 100.0), np.full((6, 6), 100.0),
                       np.full((6, 6), 100 / 1.5)]).astype(np.float32)
    rgb = hdr.radiance_rgb(planes, gains, np.eye(3))
    assert rgb.shape == (12, 12, 3) and np.allclose(rgb[3:-3, 3:-3], 100, rtol=1e-4)
    A = np.array([[1.6, -0.5, -0.1], [-0.2, 1.4, -0.2], [0.0, -0.6, 1.6]])
    planes[0, 2:4, 2:4] = 1e5                                          # a saturated red bulb, HDR
    assert hdr.radiance_rgb(planes, gains, A).min() >= 0


def test_radiance_hdr_file_round_trips_within_rgbe_precision(tmp_path):
    rgb = np.exp(np.random.default_rng(24).uniform(-5, 12, (8, 8, 3))).astype(np.float32)   # 17 decades of e
    path = tmp_path / "r.hdr"
    assert cv2.imwrite(str(path), rgb[..., ::-1])
    back = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)[..., ::-1]
    peak = rgb.max(axis=-1, keepdims=True)
    assert np.abs(back - rgb).max(axis=-1).max() <= 0.01 * peak.max() and np.allclose(back, rgb, rtol=0.01,
                                                                                         atol=0.01 * peak)


# ---------------------------------------------------------------- committed sample

def test_export_bracket_crops_cuts_only_the_crop_plus_margin_clamped_at_the_edge():
    planes = synthetic_bracket(light_map(h=40, w=60, seed=26), seed=27)
    crops = {"inner": (20, 30, 20, 40), "corner": (0, 0, 10, 10)}
    out = hdr.export_bracket_crops(planes, frames_table(), crops, margin=3)
    stack, info = out["inner"]
    assert stack.dtype == np.uint16 and stack.shape == (len(TIMES), 4, 10 + 6, 20 + 6)
    assert (stack == planes[:, :, 7:23, 12:38]).all()
    assert info["plane_origin_row_col"] == [7, 12] and info["exposure_s"] == TIMES
    corner, cinfo = out["corner"]
    assert corner.shape[2:] == (5 + 3, 5 + 3) and cinfo["plane_origin_row_col"] == [0, 0]   # clamped
    json.dumps(info)                                                   # the sidecar must serialize


def test_sample_round_trip_gives_back_the_planes_and_frames(tmp_path):
    planes = synthetic_bracket(light_map(h=20, w=20, seed=28), seed=29)
    stack, info = hdr.export_bracket_crops(planes, frames_table(), {"a": (4, 4, 20, 20)})["a"]
    sd.save_burst_sample(stack, info, tmp_path / "x.npy")
    back, frames, info2 = hdr.load_bracket_sample(tmp_path / "x.npy")
    assert (back == stack).all() and info2 == info
    assert frames["exposure_s"].tolist() == TIMES and (frames["iso"] == 200).all()


# ---------------------------------------------------------------- noise and dynamic range

T15 = np.array([1 / 10000, 1 / 8000, 1 / 4000, 1 / 2000, 1 / 1000, 1 / 500, 1 / 250, 1 / 125, 1 / 60, 1 / 30,
                1 / 15, 1 / 8, 1 / 4, 1 / 2, 1])


def test_merged_dynamic_range_reduces_to_one_frame_and_to_the_read_noise_limit():
    import my_library.noise_measurement as nm
    K, c, span = 0.79, (0.79 * 2.87) ** 2, 3532.0
    for snr in (1, 10):
        one = hdr.merged_dynamic_range([0.25], K, c, span, snr)["stops"]
        assert one == pytest.approx(nm.dynamic_range_at_snr(span, K, c, snr), abs=0.01)     # Project 1's
    m = hdr.merged_dynamic_range(T15, 1e-9, 25.0, 3500.0, 1.0)
    assert m["stops"] == pytest.approx(np.log2((3500 / T15.min()) / np.sqrt(25 / np.sum(T15 ** 2))), abs=0.01)


def test_merged_snr_matches_a_monte_carlo_merge():
    """merged_snr's closed form vs. the SNR of merge_radiance on 120 simulated brackets (MERGE_L levels)."""
    rng = np.random.default_rng(30)
    frames, levels = frames_table(MERGE_TIMES), np.full(4, float(psu.WHITE_LEVEL))
    est = []
    for _ in range(120):
        planes, _ = merge_strip(rng)
        clipped = np.stack([hdr.clipped_mask(f, levels, BLACK4) for f in planes])
        est.append(hdr.merge_radiance(planes, frames, BLACK4, levels, clipped, GAIN, psu.READ_NOISE)["E"][1])
    est = np.array(est)
    E = MERGE_L * psu.FULL_WELL * GAIN
    span = 0.99 * (psu.WHITE_LEVEL - psu.BLACK_LEVEL)
    pred = hdr.merged_snr(E, MERGE_TIMES, GAIN, (GAIN * psu.READ_NOISE) ** 2 + 1 / 12, span)
    meas = np.array([E[k] / est[:, :, 8 * k:8 * k + 8].std() for k in range(len(E))])
    assert np.allclose(meas[1:], pred[1:], rtol=0.12)          # darkest level is at SNR ~1.5: skip


def test_dynamic_range_interval_contains_the_estimate_and_is_narrow():
    d = hdr.dynamic_range_with_ci(T15, 0.7897, 0.0032, 2.866, 0.019, 3532.0, 1, n_draws=200)
    assert d["single_ci"][0] <= d["single"] <= d["single_ci"][1] and d["single_ci"][1] - d["single_ci"][0] < 0.1
    assert d["merged_ci"][0] <= d["merged"] <= d["merged_ci"][1]
    assert d["gain"] > np.log2(T15.max() / T15.min())           # at least the exposure ratio


def test_compare_to_reference_recovers_a_known_bias_and_a_ratio_of_one():
    rng = np.random.default_rng(31)
    T = 200 + 1800 * rng.random((256, 256))
    var_pred, var_R = 0.0004 * T ** 2, 0.0001 * T ** 2               # 2% and 1% noise
    R = T + rng.normal(0, np.sqrt(var_R))
    bands = np.digitize(T, [700, 1200, 1700])
    pred = 1.03 * T + rng.normal(0, np.sqrt(var_pred))
    c = hdr.compare_to_reference(pred, R, var_pred, var_R, bands, n_boot=200)
    assert np.allclose(c["bias_pct"], 3, atol=0.15)
    assert ((c["ratio_lo"] <= 1) & (c["ratio_hi"] >= 1)).all() and np.allclose(c["ratio"], 1, atol=0.06)
    noisy = 1.03 * T + rng.normal(0, 2 * np.sqrt(var_pred))
    assert (hdr.compare_to_reference(noisy, R, var_pred, var_R, bands, n_boot=50)["ratio"] > 1.8).all()


def test_burst_outlier_scores_flag_the_frame_with_a_passing_light(monkeypatch):
    rng = np.random.default_rng(32)
    frames = {f"F{k:02d}.dng": rng.poisson(400, (4, 64, 64)).astype(np.uint16) + 256 for k in range(8)}
    frames["F05.dng"][:, 40:60, 5:25] += 300                          # headlights in one frame
    monkeypatch.setattr(hdr.bu, "load_rggb_planes_dn", lambda p: (frames[str(p)], "RGGB"))
    monkeypatch.setattr(hdr.meta, "raw_metadata", lambda p: pd.Series(dict(exposure_s=0.125, iso=200)))
    s = hdr.burst_outlier_scores(list(frames), BLACK4)
    assert s.loc[s["file"] == "F05.dng", "score"].item() > 3 and (s.loc[s["file"] != "F05.dng", "score"] < 1.6).all()


def fake_bracket(monkeypatch, planes, times):
    frames = frames_table(times)
    names = [frames["file"][i] for i in np.random.default_rng(0).permutation(len(times))]
    by_name = {frames["file"][i]: (planes[i], times[i]) for i in range(len(times))}
    monkeypatch.setattr(project3.meta, "get_image_paths", lambda d: [] if Path(d) == project3.REFERENCE_DIR else names)
    monkeypatch.setattr(project3, "check_lens", lambda paths, lens: "synthetic lens")
    monkeypatch.setattr(hdr.meta, "raw_metadata", lambda p: pd.Series(
        dict(exposure_s=by_name[p][1], iso=200, white_level=psu.WHITE_LEVEL)))
    monkeypatch.setattr(hdr.bu, "load_rggb_planes_dn", lambda p: (by_name[p][0], "RGGB"))
    dark = pd.DataFrame(dict(iso=200, channel=["R", "G1", "G2", "B"], black_dn=float(psu.BLACK_LEVEL)))
    noise = pd.DataFrame(dict(iso=[200], K_dn_per_e=[GAIN], K_sd=[0.001], read_e=[psu.READ_NOISE]))
    monkeypatch.setattr(project3.cal, "load_calibration", lambda: {"dark": dark, "noise": noise})
    monkeypatch.setattr(project3, "ORNAMENT_CROP", (0, 0, 320, 320))
    monkeypatch.setattr(project3, "ORNAMENT_ZOOM", (40, 40, 64, 64))
    monkeypatch.setattr(project3, "BULB_PROBES", [("bulb", 40, 40)])
    monkeypatch.setattr(project3, "LINEARITY_PATCHES", [("left", (0, 0, 60, 60)), ("right", (100, 100, 60, 60))])
    monkeypatch.setattr(project3, "LINEARITY_BOOT", 200)
    return frames


def test_named_crops_lists_every_crop_with_a_box_around_each_probe():
    crops = project3.named_crops()
    assert crops["ornament"] == project3.ORNAMENT_CROP and crops["ornament zoom"] == project3.ORNAMENT_ZOOM
    name, r, c = project3.BULB_PROBES[0]
    assert crops[f"probe {name}"] == (r - 16, c - 16, 34, 34)
    assert all(n in crops for n, _ in project3.LINEARITY_PATCHES)


def test_all_steps_end_to_end_share_one_load_and_stay_within_95_columns(monkeypatch, tmp_path, capsys):
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    loads = []
    real_load = hdr.load_bracket
    monkeypatch.setattr(hdr, "load_bracket", lambda paths: loads.append(1) or real_load(paths))

    assert project3.main(["--output", str(tmp_path), "--bracket-dir", "x", "--sample-dir", str(tmp_path / "sample")]) == 0

    assert len(loads) == 1
    for name in ("bracket_frames.csv", "bracket_frames.txt", "ceiling.csv", "focus_ratios.csv", "bracket.png",
                 "focus_frames.png", "focus_zoom.png"):
        assert (StepOut(tmp_path, "bracket") / name).stat().st_size > 0, name
    for name in ("linearity_loglog.png", "linearity_error.png", "linearity_fits.csv", "linearity_fits.txt",
                 "linearity_levels.csv", "linearity_responsivity.csv"):
        assert (StepOut(tmp_path, "linearity") / name).stat().st_size > 0, name
    for name in ("crop_overview.png", "crop_ornament.png", "crop_ornament_zoom.png", "crop_left.png",
                 "crop_right.png", "crop_probe_bulb.png"):
        assert (StepOut(tmp_path, "crops") / name).stat().st_size > 0, name
    for name in ("alignment.png", "alignment.txt", "alignment_pairs.csv", "alignment_shifts.csv"):
        assert (StepOut(tmp_path, "align") / name).stat().st_size > 0, name
    for name in ("radiance.hdr", "radiance_planes.npy", "radiance.png", "merge_frames.csv", "merge_noise.csv",
                 "merge_noise.txt"):
        assert (StepOut(tmp_path, "merge") / name).stat().st_size > 0, name
    E = np.load(StepOut(tmp_path, "merge") / "radiance_planes.npy")
    assert E.shape == (4,) + planes.shape[2:] and np.isfinite(E).all()
    assert not (tmp_path / "sample").exists()                          # never written unless asked
    assert list(pd.read_csv(StepOut(tmp_path, "bracket") / "bracket_frames.csv")["file"]) == list(frames["file"])
    assert "\\label{tab:linearity}" in (StepOut(tmp_path, "linearity") / "linearity_fits.txt").read_text()
    assert np.abs(pd.read_csv(StepOut(tmp_path, "align") / "alignment_shifts.csv")[["dx", "dy"]].to_numpy()).max() < 0.2
    shifts = pd.read_csv(StepOut(tmp_path, "align") / "alignment_shifts.csv")
    share = pd.read_csv(StepOut(tmp_path, "merge") / "merge_frames.csv")["weight_share"]
    assert (shifts.loc[int(share.idxmax()), ["dx", "dy"]] == 0).all()   # the frame carrying the merge is not resampled
    times = pd.read_csv(StepOut(tmp_path, "merge") / "exposure_times.csv")   # no exposure error simulated
    assert (times["dev_pct"].abs() < 0.5).all() and (StepOut(tmp_path, "merge") / "exposure_times.txt").exists()
    noise = pd.read_csv(StepOut(tmp_path, "merge") / "merge_noise.csv")
    assert (noise["resampled_pct"] <= noise["merged_pct"] + 1e-9).all() and (noise["merged_pct"] < noise["single_pct"]).all()
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def test_sample_crops_are_the_ornament_zoom_and_sill_right_and_stay_under_10_mb():
    """The committed sample (tracker Q25): 15 frames x 4 planes x uint16, crops plus an 8 px margin."""
    assert project3.SAMPLE_CROPS == {"ornament_zoom": project3.ORNAMENT_ZOOM,
                                     "sill_right": dict(project3.LINEARITY_PATCHES)["sill right"]}
    planes = np.zeros((15, 4, 1511, 2015), np.uint16)
    frames = frames_table([1.0] * 15)
    crops = hdr.export_bracket_crops(planes, frames, project3.SAMPLE_CROPS, margin=project3.SAMPLE_MARGIN)
    assert sum(stack.nbytes for stack, _ in crops.values()) / 1e6 < project3.SAMPLE_WARN_MB


def test_sample_step_writes_only_the_crops_and_a_preview_outside_the_sample(monkeypatch, tmp_path, capsys):
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    monkeypatch.setattr(project3, "SAMPLE_CROPS", {"ornament_zoom": (20, 20, 100, 120),
                                                   "sill_right": (200, 200, 40, 60)})
    sample = tmp_path / "sample"
    assert project3.main(["--sample", "--output", str(tmp_path / "out"), "--bracket-dir", "Bracket_X",
                          "--sample-dir", str(sample)]) == 0
    assert sorted(p.name for p in sample.iterdir()) == ["Bracket_X_ornament_zoom.json", "Bracket_X_ornament_zoom.npy",
                                                        "Bracket_X_sill_right.json", "Bracket_X_sill_right.npy"]
    orn, fr, info = hdr.load_bracket_sample(sample / "Bracket_X_ornament_zoom.npy")
    assert orn.shape == (len(frames), 4, 50 + 16, 60 + 16) and info["source_set"] == "Bracket_X"
    assert orn.shape[2] * orn.shape[3] < 0.25 * planes.shape[2] * planes.shape[3]   # far from a full frame
    assert (StepOut(tmp_path / "out", "sample") / "sample_preview.png").stat().st_size > 0
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def test_noise_step_with_a_reference_burst_end_to_end(monkeypatch, tmp_path, capsys):
    """Bracket and an 8-frame reference at 1/8 s from the same simulated scene, the tripod moved
    (6.4, -3.2) px between them; two reference frames carry a passing light: one is dropped by
    name, the other must be found and dropped as changed. The shift tests the registration's sign:
    applied the wrong way it would leave the reference 2x off and the bias large."""
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    rng = np.random.default_rng(33)
    L = np.stack([hdr.bu.fourier_shift_image(textured_light(), 6.4, -3.2)] * 4)
    ref = {f"APC_{1140 + k}.dng": psu.expose_and_digitize(L, rng, exposure=0.125).astype(np.uint16) for k in range(8)}
    for name in ("APC_1143.dng", "APC_1146.dng"):
        ref[name][:, 100:140, 10:50] = np.minimum(ref[name][:, 100:140, 10:50] + 600, psu.WHITE_LEVEL)
    names = [frames["file"][i] for i in range(len(frames))]
    by_name = {n: (planes[i], frames["exposure_s"][i]) for i, n in enumerate(names)}
    by_name.update({n: (p, 0.125) for n, p in ref.items()})
    monkeypatch.setattr(project3.meta, "get_image_paths", lambda d: list(ref) if Path(d) == project3.REFERENCE_DIR else names)
    monkeypatch.setattr(hdr.meta, "raw_metadata", lambda p: pd.Series(
        dict(exposure_s=by_name[p][1], iso=200, white_level=psu.WHITE_LEVEL)))
    monkeypatch.setattr(hdr.bu, "load_rggb_planes_dn", lambda p: (by_name[p][0], "RGGB"))
    monkeypatch.setattr(project3, "REFERENCE_EXCLUDE", {"APC_1143"})
    monkeypatch.setattr(project3, "DR_DRAWS", 50)
    assert project3.main(["--noise", "--output", str(tmp_path), "--bracket-dir", "x"]) == 0
    out = StepOut(tmp_path, "noise")
    for name in ("dynamic_range.csv", "dynamic_range.txt", "usable.csv", "reference_frames.csv",
                 "reference_check.csv", "reference_check.txt", "reference_registration.png", "noise.png"):
        assert (out / name).stat().st_size > 0, name
    flags = pd.read_csv(out / "reference_frames.csv").set_index("file")["flag"].fillna("")
    assert flags["APC_1143.dng"] == "dropped (car)" and flags["APC_1146.dng"] == "dropped (changed)"
    assert (flags.drop(["APC_1143.dng", "APC_1146.dng"]) == "").all()
    dr = pd.read_csv(out / "dynamic_range.csv")
    assert (dr["merged"] > dr["single"] + 7).all()                  # 2^-8 .. 1 s: at least the 8-stop ratio
    reg = pd.read_csv(out / "reference_registration.csv").iloc[0]
    assert reg["ok"] and abs(reg["dx"] - 6.4) < 0.3 and abs(reg["dy"] + 3.2) < 0.3
    chk = pd.read_csv(out / "reference_check.csv")
    assert len(chk) >= 3 and (chk["bias_pct"].abs() < 2).all()
    flat = pd.read_csv(out / "reference_check_flat.csv")
    assert len(flat) >= 1 and (flat["kept_pct"] > 0).all() and (flat["ratio"] < 2).all()
    tiles = pd.read_csv(out / "reference_residual_tiles.csv")
    assert tiles["reliable"].all() and (tiles["residual_px"] < 0.25).all()     # a pure translation
    ctl = pd.read_csv(out / "reference_control.csv")                # one frame, same scene: model holds
    assert len(ctl) >= 3 and ((ctl["ratio"] > 0.8) & (ctl["ratio"] < 1.2)).all()
    assert (out / "reference_control.txt").stat().st_size > 0
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def _random_scene(seed, n=256):
    """Smooth random log-light image, no repeating pattern (so a correlation has one true peak)."""
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), 3) * 20


def _rotate(img, deg):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_register_reference_recovers_a_shift_and_rejects_a_rotated_or_different_scene():
    a = _random_scene(1)
    b = hdr.bu.fourier_shift_image(a, 20.3, -7.6)       # content moved right 20.3, up 7.6
    r = hdr.register_reference(a, b)
    assert r["ok"] and abs(r["dx"] - 20.3) < 0.2 and abs(r["dy"] + 7.6) < 0.2
    assert r["rms_after"] < 0.3 * r["rms_before"]
    rot = hdr.register_reference(a, _rotate(b, 4.0))
    assert not rot["ok"] and not rot["rigid"]
    other = hdr.register_reference(a, _random_scene(2))
    assert not other["ok"]


def test_noise_step_skips_the_comparison_when_the_reference_does_not_line_up(monkeypatch, tmp_path, capsys):
    """Reference burst of the same scene rotated 4 degrees (a reframed tripod): 7d must be skipped,
    with the failed check reported, instead of printing biases of hundreds of percent."""
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    rng = np.random.default_rng(34)
    L = np.stack([_rotate(textured_light().astype(np.float32), 4.0)] * 4)
    ref = {f"APC_{1140 + k}.dng": psu.expose_and_digitize(L, rng, exposure=0.125).astype(np.uint16) for k in range(4)}
    names = [frames["file"][i] for i in range(len(frames))]
    by_name = {n: (planes[i], frames["exposure_s"][i]) for i, n in enumerate(names)}
    by_name.update({n: (p, 0.125) for n, p in ref.items()})
    monkeypatch.setattr(project3.meta, "get_image_paths", lambda d: list(ref) if Path(d) == project3.REFERENCE_DIR else names)
    monkeypatch.setattr(hdr.meta, "raw_metadata", lambda p: pd.Series(
        dict(exposure_s=by_name[p][1], iso=200, white_level=psu.WHITE_LEVEL)))
    monkeypatch.setattr(hdr.bu, "load_rggb_planes_dn", lambda p: (by_name[p][0], "RGGB"))
    monkeypatch.setattr(project3, "REFERENCE_EXCLUDE", set())
    monkeypatch.setattr(project3, "DR_DRAWS", 50)
    assert project3.main(["--noise", "--output", str(tmp_path), "--bracket-dir", "x"]) == 0
    out = StepOut(tmp_path, "noise")
    assert not pd.read_csv(out / "reference_registration.csv")["ok"].iloc[0]
    assert not (out / "reference_check.csv").exists()
    for name in ("dynamic_range.txt", "reference_registration.png", "noise.png"):
        assert (out / name).stat().st_size > 0, name
    printed = capsys.readouterr().out
    assert "7d skipped" in printed
    assert max(len(line) for line in printed.splitlines()) <= 95


def test_reinhard_global_on_gray_matches_the_notebook_formula():
    """Notebook A part 4 (Prof. McNames): s = 0.18 / exp(mean log E), d = sE / (1 + sE), on gray."""
    rng = np.random.default_rng(5)
    E = np.exp(rng.uniform(np.log(10), np.log(1e5), (60, 80))).astype(np.float32)
    s = 0.18 / np.exp(np.mean(np.log(E.astype(np.float64))))
    expected = s * E / (1 + s * E)
    tm = hdr.reinhard_global(np.repeat(E[..., None], 3, axis=-1))
    assert np.isclose(tm["s"], s, rtol=1e-6)
    assert np.allclose(tm["rgb"][..., 1], expected, rtol=1e-5, atol=1e-7)
    assert np.allclose(tm["rgb"][..., 0], tm["rgb"][..., 2])


def test_reinhard_global_puts_the_log_average_at_the_key_keeps_hue_and_honours_white():
    rng = np.random.default_rng(6)
    Y = np.exp(rng.uniform(0, 10, 5000)).astype(np.float32)
    chroma = rng.uniform(0.3, 1.0, (5000, 3)).astype(np.float32)
    rgb = chroma / (chroma @ hdr.REC709)[:, None] * Y[:, None]           # luminance exactly Y
    tm = hdr.reinhard_global(rgb)
    g = hdr.log_average(Y)
    at_avg = hdr.reinhard_global(np.array([[g, g, g]], np.float32), s=tm["s"])["Ld"][0]
    assert np.isclose(at_avg, 0.18 / 1.18, rtol=1e-4)
    order = np.argsort(Y)
    assert (np.diff(tm["Ld"][order]) >= -1e-7).all()                      # monotone
    ok = tm["rgb"].max(axis=1) < 1
    ratios_in = rgb[ok] / rgb[ok].sum(axis=1, keepdims=True)
    ratios_out = tm["rgb"][ok] / tm["rgb"][ok].sum(axis=1, keepdims=True)
    assert np.allclose(ratios_in, ratios_out, atol=1e-5)                  # chromaticity kept
    w = float(np.percentile(Y, 90))
    tw = hdr.reinhard_global(np.array([[w, w, w]], np.float32), white=w, s=tm["s"])
    assert np.isclose(tw["Ld"][0], 1.0, rtol=1e-5)


def test_tone_slope_matches_a_numerical_derivative():
    L = np.logspace(-3, 3, 50)
    h = 1e-5
    for white_L in (None, 5.0):
        f = (lambda x: x / (1 + x)) if white_L is None else (lambda x: x * (1 + x / white_L ** 2) / (1 + x))
        num = (np.log(f(L * np.exp(h))) - np.log(f(L * np.exp(-h)))) / (2 * h)
        assert np.allclose(hdr.tone_slope(L, white_L), num, rtol=1e-5, atol=1e-8)
    assert np.isclose(hdr.tone_slope(1.0), 0.5)


def test_tonemap_step_end_to_end(monkeypatch, tmp_path, capsys):
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    monkeypatch.setattr(project3, "TONEMAP_CROPS", {"corner": (20, 40, 100, 120)})
    assert project3.main(["--tonemap", "--output", str(tmp_path), "--bracket-dir", "x"]) == 0
    out = StepOut(tmp_path, "tonemap")
    full = cv2.imread(str(out / "reinhard.png"))
    crop = cv2.imread(str(out / "reinhard_corner.png"))
    assert crop.shape == (100, 120, 3) and np.array_equal(crop, full[20:120, 40:160])   # same curve
    for name in ("reinhard.png", "tonemap.png", "tonemap.csv", "tonemap.txt", "tonemap_corner.png"):
        assert (out / name).stat().st_size > 0, name
    img = cv2.imread(str(out / "reinhard.png"))
    assert img.dtype == np.uint8 and img.shape[2] == 3 and 0 < img.mean() < 255
    res = pd.read_csv(out / "tonemap.csv").set_index("curve")
    rh = res.loc["Reinhard sY / (1 + sY)"]
    assert rh["white_pct"] == 0 and 0 < rh["slope_p999"] < rh["slope_median"] <= 1   # sY/(1+sY) < 1
    assert res.loc["linear, set for the room", "white_pct"] > 1
    assert res.loc["linear, set for the lights", "slope_p999"] == 1
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def _color_bracket(n=4, h=120, w=160, seed=0):
    """Smooth random colored scene over about 8 stops, as display images 2 stops apart (gamma 1/2.2)."""
    rng = np.random.default_rng(seed)
    base = np.exp(cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 4) * 6)
    col = np.stack([base, 0.8 * base, 0.6 * base], -1) * np.array([0.3, 0.75, 1.2], np.float32)
    return [np.clip(col * 0.05 * 4 ** k, 0, 1).astype(np.float32) ** (1 / 2.2) for k in range(n)]


def test_laplacian_pyramid_rebuilds_the_image_exactly():
    img = _color_bracket()[1]
    lap = hdr.laplacian_pyramid(img, 5)
    assert len(lap) == 5 and lap[-1].shape[:2] == (8, 10)
    assert np.abs(hdr.collapse(lap) - img).max() < 1e-5          # float32 rounding (notebook A part 1)


def test_exposure_fusion_matches_opencv_merge_mertens():
    """With OpenCV's settings (no blur, no floor, its pyramid depth) the fusion is cv2.createMergeMertens,
    to float rounding, when OpenCV gets RGB order (its contrast term uses RGB2GRAY)."""
    imgs = _color_bracket()
    cv_out = cv2.createMergeMertens(1.0, 1.0, 1.0).process([np.ascontiguousarray(i * 255) for i in imgs])
    ours = hdr.exposure_fusion(lambda j: imgs[j], len(imgs), blur=0, floor=0)["fused"]
    d = np.abs(np.clip(cv_out, 0, 1) - ours)
    assert d.mean() < 1e-4 and d.max() < 1e-3


def test_opencv_merge_mertens_wants_rgb_order():
    """The trap check 9b fell into: fed BGR (OpenCV's usual order), MergeMertens computes its contrast
    term on a luma with red and blue swapped. On a strongly colored bracket that alone differs by
    about 0.009 (the real bracket's 9b read 0.0091); fed RGB it matches."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.random((200, 240, 3)).astype(np.float32), (0, 0), 3)
    base = (base - base.min()) / (base.max() - base.min())
    col = np.float32([1.0, 0.5, 0.15])                         # red far above blue
    imgs = [np.clip(base * col * g + 0.03 * rng.standard_normal(base.shape).astype(np.float32), 0, 1)
            for g in (0.3, 0.8, 2.0, 5.0)]
    ours = hdr.exposure_fusion(lambda j: imgs[j], len(imgs), blur=0, floor=0)["fused"]
    merge = cv2.createMergeMertens(1.0, 1.0, 1.0)
    rgb = np.clip(merge.process([np.ascontiguousarray(i * 255) for i in imgs]), 0, 1)
    bgr = np.clip(merge.process([np.ascontiguousarray(i[..., ::-1] * 255) for i in imgs])[..., ::-1], 0, 1)
    assert np.abs(rgb - ours).mean() < 1e-4 and np.abs(bgr - ours).mean() > 0.005


def test_mertens_weight_terms_and_one_image_fusion():
    gray = np.full((20, 20, 3), 0.5, np.float32)
    assert np.allclose(hdr.mertens_weight(gray, wc=0, ws=0), 1.0)                 # X = 1 at mid-gray
    dark = np.full((20, 20, 3), 0.1, np.float32)
    assert np.allclose(hdr.mertens_weight(dark, wc=0, ws=0), np.exp(-0.16 / 0.08) ** 3, rtol=1e-5)
    assert np.allclose(hdr.mertens_weight(gray, wc=0, we=0), 1e-12)               # no saturation in gray
    img = _color_bracket()[2]
    res = hdr.exposure_fusion(lambda j: img, 1)
    assert np.abs(res["fused"] - img).max() < 1e-5 and np.allclose(res["share"], 1)


def test_exposure_fusion_weights_favor_the_well_exposed_frame_and_shares_sum_to_one():
    imgs = _color_bracket()
    res = hdr.exposure_fusion(lambda j: imgs[j], len(imgs))
    assert np.isclose(res["share"].sum(), 1)
    mid = [np.mean(np.abs(i - 0.5)) for i in imgs]
    assert np.argmax(res["share"]) == int(np.argmin(mid))
    assert res["fused"].shape == imgs[0].shape and 0 <= res["fused"].min() and res["fused"].max() <= 1


def test_fusion_step_end_to_end(monkeypatch, tmp_path, capsys):
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    monkeypatch.setattr(project3, "TONEMAP_CROPS", {"corner": (20, 40, 100, 120), "zoom": (60, 60, 50, 50),
                                                    "too big": (0, 0, 5000, 5000)})
    assert project3.main(["--fusion", "--output", str(tmp_path), "--bracket-dir", "x"]) == 0
    out = StepOut(tmp_path, "fusion")
    for name in ("fused.png", "fusion.png", "fusion_crops.png", "fusion_corner.png", "compare_corner.png",
                 "fusion_zoom.png", "fusion_weights.csv",
                 "fusion.txt", "fusion_opencv.csv"):
        assert (out / name).stat().st_size > 0, name
    wt = pd.read_csv(out / "fusion_weights.csv")
    assert np.isclose(wt["weight_share"].sum(), 1) and np.isclose(wt["largest_share"].sum(), 1)
    cvc = pd.read_csv(out / "fusion_opencv.csv").set_index("weights")
    assert cvc.loc["OpenCV's settings", "mean_abs"] < 0.005
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def test_flat_mask_drops_edges_and_keeps_flat_areas():
    R = np.full((80, 80), 100.0, np.float32)
    R[:, 40:] = 1000.0                                       # one vertical step edge
    flat = hdr.flat_mask(R, np.full_like(R, 25.0), shift_px=0.2, share=0.5)
    assert not flat[:, 38:42].any()                          # 0.2 px x ~450 DN/px >> 0.5 x 5 DN
    assert flat[:, :30].all() and flat[:, 50:].all()


def test_flat_blocks_remove_the_excess_noise_from_a_residual_shift():
    """A merge shifted 0.25 px against its reference reads far noisier than the model on edges;
    on flat blocks the ratio returns to about 1 (tracker Q27)."""
    rng = np.random.default_rng(8)
    yy, xx = np.mgrid[0:256, 0:256]
    R0 = (200 + 150 * np.sign(np.sin(xx / 9) * np.sin(yy / 13))).astype(np.float32)
    R0 = cv2.GaussianBlur(R0, (0, 0), 1.0)
    var_pred = np.full(R0.shape, 16.0)
    var_R = np.full(R0.shape, 1.0)
    pred = hdr.bu.fourier_shift_image(R0, 0.25, 0.0) + rng.normal(0, 4.0, R0.shape)
    R = R0 + rng.normal(0, 1.0, R0.shape)
    bands = np.zeros(R.shape, int)
    allpix = hdr.compare_to_reference(pred, R, var_pred, var_R, bands, n_boot=50)
    flat = hdr.flat_mask(R, var_pred + var_R, 0.25, 0.5)
    flatonly = hdr.compare_to_reference(pred, R, var_pred, var_R, np.where(flat, bands, -1), n_boot=50)
    assert allpix["ratio"].iloc[0] > 1.5
    assert 0.85 < flatonly["ratio"].iloc[0] < 1.15
    assert 0.2 < flat.mean() < 0.95


def test_residual_shift_field_recovers_a_rotation_and_reads_near_zero_on_a_translation():
    """A 0.4 degree rotation about the centre leaves a residual of theta r at distance r: each
    tile reads it within 0.1 px, and the corners (beyond every tile centre) within 0.1 px through
    the affine fit. A pure translation, once the global shift is given, leaves under 0.15 px."""
    n, th = 512, 0.4
    a = _random_scene(1, n)
    f = hdr.residual_shift_field(a, _rotate(a, th), 0.0, 0.0)
    tl = f["tiles"]
    r = np.hypot(tl["col0"] + tl["width"] / 2 - n / 2, tl["row0"] + tl["height"] / 2 - n / 2)
    assert tl["reliable"].all() and np.allclose(tl["residual_px"], np.radians(th) * r, atol=0.1)
    corner = np.radians(th) * np.hypot(n / 2 - 0.5, n / 2 - 0.5)
    for rc in ((0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)):
        assert abs(f["magnitude"][rc] - corner) < 0.1
    moved = hdr.bu.fourier_shift_image(a, 3.3, -1.7)
    g = hdr.residual_shift_field(a, moved, *hdr.cross_correlation_shift(a, moved))
    assert g["tiles"]["reliable"].all() and (g["tiles"]["residual_px"] < 0.15).all()
    assert np.allclose(g["magnitude"], 0.2)                      # the floor everywhere


def test_flat_blocks_need_the_measured_residual_not_a_fixed_guess():
    """Reference and merge 0.5 degrees apart (up to about 1.1 px at the tiles), smooth texture: a
    fixed 0.2 px guard keeps blocks the residual still changes, and the ratio reads 1.4; the
    measured field keeps fewer blocks and the ratio is back under the 1.12 bound (tracker Q27)."""
    rng = np.random.default_rng(8)
    R0 = (600 + 15 * _random_scene(2, 256)).astype(np.float32)
    var_pred, var_R = np.full(R0.shape, 16.0), np.full(R0.shape, 1.0)
    pred = _rotate(R0, 0.5) + rng.normal(0, 4.0, R0.shape)
    R = R0 + rng.normal(0, 1.0, R0.shape)
    bands = np.full(R.shape, -1)
    bands[16:-16, 16:-16] = 0
    field = hdr.residual_shift_field(pred, R, 0.0, 0.0)["magnitude"]
    ratio = {}
    for name, shift in (("fixed", 0.2), ("field", field)):
        flat = hdr.flat_mask(R, var_pred + var_R, shift, 0.5)
        ratio[name] = hdr.compare_to_reference(pred, R, var_pred, var_R, np.where(flat, bands, -1),
                                               n_boot=50)["ratio"].iloc[0]
    assert ratio["fixed"] > 1.3 and 0.9 < ratio["field"] < 1.12


def _two_room_scene(h=192, w=256, seed=3):
    """Linear gray radiance: a dark room and a window 10 stops brighter, both with fine texture."""
    rng = np.random.default_rng(seed)
    tex = np.exp(0.4 * cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.5))
    E = np.where(np.arange(w)[None, :] < w // 2, 1.0, 1024.0).astype(np.float32) * tex
    return np.repeat(E[..., None], 3, axis=-1)


def test_detail_kept_is_the_exponent_of_a_power_curve_and_zero_when_clipped():
    Y = _two_room_scene()[..., 0]
    bands = np.zeros(Y.shape, int)
    assert np.isclose(hdr.detail_kept(Y, 0.001 * Y, bands)[0], 1.0, rtol=1e-4)
    assert np.isclose(hdr.detail_kept(Y, (Y / Y.max()) ** 0.4, bands)[0], 0.4, rtol=1e-3)
    assert hdr.detail_kept(Y, np.ones_like(Y), bands)[0] < 1e-6


def test_detail_kept_by_reinhard_follows_its_slope():
    """Within one brightness level, Reinhard keeps about its log-log slope 1 / (1 + sY) (tone_slope)."""
    rng = np.random.default_rng(4)
    for level in (0.3, 3.0, 30.0):
        Y = level * np.exp(0.05 * cv2.GaussianBlur(rng.normal(0, 1, (128, 128)).astype(np.float32), (0, 0), 1.0))
        Ld = Y / (1 + Y)                                       # s = 1
        kept = hdr.detail_kept(Y, Ld, np.zeros(Y.shape, int))[0]
        assert np.isclose(kept, hdr.tone_slope(level), rtol=0.05), level


def test_virtual_exposure_stops_cover_the_scene_at_mid_gray():
    Y = _two_room_scene()[..., 0]
    s, ks = hdr.virtual_exposure_stops(Y, step=2.0)
    lo, hi = np.percentile(Y, [1, 99.9])
    mid = psu.srgb_to_linear(0.5)                     # sRGB mid-gray, where well-exposedness peaks
    assert np.isclose(s * 2 ** ks[0] * hi, mid) and np.isclose(s * 2 ** ks[-1] * lo, mid)
    assert np.isclose(psu.linear_to_srgb(s * 2 ** ks[0] * hi), 0.5, atol=1e-6)
    assert (np.diff(ks) <= 2.0 + 1e-9).all() and len(ks) >= 5          # 10+ stops, 2 apart
    v = hdr.virtual_exposure(_two_room_scene(), s, ks[0])
    assert v.dtype == np.float32 and 0 <= v.min() and v.max() <= 1


def test_local_tonemap_keeps_more_detail_in_the_bright_area_than_reinhard_and_keeps_the_order():
    rgb = _two_room_scene()
    Y = rgb[..., 0]
    col = np.arange(Y.shape[1])[None, :] * np.ones(Y.shape, int)
    bands = np.where(col >= Y.shape[1] // 2, 1, 0)
    bands[np.abs(col - Y.shape[1] // 2) < 16] = -1            # the room/window edge itself left out
    local = psu.srgb_to_linear(hdr.local_tonemap_fusion(rgb)["fused"])[..., 1]
    glob = hdr.reinhard_global(rgb)["rgb"][..., 1]
    k_local, k_glob = hdr.detail_kept(Y, local, bands), hdr.detail_kept(Y, glob, bands)
    assert k_local[1] > 2 * k_glob[1]                          # the window keeps its texture
    assert np.median(local[bands == 1]) > np.median(local[bands == 0])   # still brighter than the room


def test_localtone_step_end_to_end(monkeypatch, tmp_path, capsys):
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    monkeypatch.setattr(project3, "TONEMAP_CROPS", {"corner": (20, 40, 100, 120)})
    assert project3.main(["--localtone", "--output", str(tmp_path), "--bracket-dir", "x"]) == 0
    out = StepOut(tmp_path, "localtone")
    for name in ("local.png", "localtone.png", "localtone_crops.png", "virtual_exposures.png", "local_corner.png",
                 "virtual_exposures_corner.png",
                 "virtual_exposures.csv", "detail_kept.csv", "detail_kept.txt"):
        assert (out / name).stat().st_size > 0, name
    vx = pd.read_csv(out / "virtual_exposures.csv")
    assert len(vx) >= 2 and np.isclose(vx["weight_share"].sum(), 1)
    dk = pd.read_csv(out / "detail_kept.csv").set_index("method")
    assert len(dk) == 2                                         # no fusion step ran: global and local
    assert (dk["range_kept"] > 0).all()
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def test_time_pipeline_discards_the_first_run_and_sums_stages():
    ticks = iter(range(10_000))
    clock = lambda: float(next(ticks))                     # every call advances 1 s
    calls = []
    stages = [("a", lambda ctx: (calls.append("a"), ctx.update(x=1))), ("b", lambda ctx: calls.append(ctx["x"]))]
    summary, raw = hdr.time_pipeline(stages, repeats=3, clock=clock)
    assert calls == ["a", 1] * 4                            # warm-up + 3 counted runs, ctx shared within a run
    assert raw["counted"].sum() == 6 and not raw.loc[raw["run"] == 0, "counted"].any()
    s = summary.set_index("stage")
    assert np.allclose(s.loc[["a", "b"], "mean_s"], 1.0) and np.allclose(s.loc["total", "mean_s"], 2.0)
    assert np.isclose(s.loc["a", "share"], 0.5) and s.loc["a", "sd_s"] == 0
    m = hdr.machine_description()
    assert m["logical_cores"] >= 1 and m["cpu"] and m["opencv"] == cv2.__version__


def test_image_crops_shift_by_the_sample_origin_and_drop_what_does_not_fit():
    state = {"planes": np.zeros((3, 4, 60, 80), np.uint16), "origin": (100, 40)}    # image 120 x 160
    crops = {"inside": (110, 60, 50, 50), "outside": (0, 0, 50, 50), "too far": (200, 60, 50, 50)}
    assert project3.image_crops(state, crops) == {"inside": (10, 20, 50, 50)}
    full = {"planes": np.zeros((3, 4, 60, 80), np.uint16)}
    assert project3.image_crops(full, crops) == {"outside": (0, 0, 50, 50)}


def test_data_sample_runs_the_pipeline_and_speed_on_the_committed_crop(monkeypatch, tmp_path, capsys):
    """One-command reproduction: --sample writes the crop, --data sample runs every step that can run
    on it (align, merge, noise, tone maps, fusion), and --speed times the pipeline on it."""
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    monkeypatch.setattr(project3, "SAMPLE_CROPS", {"ornament_zoom": (20, 20, 100, 120)})
    monkeypatch.setattr(project3, "TONEMAP_CROPS", {"ornament_zoom": (40, 40, 60, 60), "elsewhere": (200, 0, 40, 40)})
    sample = tmp_path / "sample"
    assert project3.main(["--sample", "--output", str(tmp_path / "full"), "--bracket-dir", "Bracket_X",
                          "--sample-dir", str(sample)]) == 0
    out = tmp_path / "out"
    assert project3.main(["--data", "sample", "--output", str(out), "--bracket-dir", "Bracket_X",
                          "--sample-dir", str(sample)]) == 0
    for step, name in (("merge", "radiance.hdr"), ("noise", "dynamic_range.csv"), ("tonemap", "reinhard.png"),
                       ("tonemap", "reinhard_ornament_zoom.png"), ("fusion", "fused.png"),
                       ("localtone", "local.png"), ("localtone", "virtual_exposures_ornament_zoom.png")):
        assert (StepOut(out, step) / name).stat().st_size > 0, (step, name)
    assert not (StepOut(out, "tonemap") / "reinhard_elsewhere.png").exists()      # outside the sample
    assert not (StepOut(out, "noise") / "reference_check.csv").exists()          # no reference burst
    assert project3.main(["--data", "sample", "--speed", "--repeats", "1", "--output", str(out),
                          "--bracket-dir", "Bracket_X", "--sample-dir", str(sample)]) == 0
    sp = pd.read_csv(StepOut(out, "speed") / "speed.csv").set_index("stage")
    assert {"load", "align", "local tone map", "Mertens fusion (baseline)"} <= set(sp.index)
    ship = sp.loc["shipped, end to end", "mean_s"]
    assert np.isclose(ship, sp.loc[["load", "clip masks", "align", "merge + color", "local tone map"], "mean_s"].sum())
    with pytest.raises(SystemExit):
        project3.main(["--data", "sample", "--linearity", "--output", str(out), "--sample-dir", str(sample)])
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)


def test_detail_kept_ci_holds_the_estimate_and_matches_detail_kept():
    Y = _two_room_scene()[..., 0]
    bands = (np.arange(Y.shape[1])[None, :] >= Y.shape[1] // 2).astype(int) * np.ones(Y.shape, int)
    Yd = Y / (1 + Y / np.median(Y))
    ci = hdr.detail_kept_ci(Y, Yd, bands, tile=32, n_boot=200).set_index("band")
    plain = hdr.detail_kept(Y, Yd, bands)
    assert np.allclose(ci["kept"], plain)
    assert ((ci["lo"] <= ci["kept"]) & (ci["kept"] <= ci["hi"])).all() and (ci["hi"] - ci["lo"] < 0.2).all()


def test_pick_window_finds_the_hot_spot_and_respects_exclusions_and_validity():
    score = np.zeros((300, 400), np.float32)
    score[200:260, 300:360] = 1.0                      # the hot spot
    score[20:80, 20:80] = 0.5                          # a weaker one
    w = hdr.pick_window(score, (64, 64))
    assert score[w[0]:w[0] + 64, w[1]:w[1] + 64].mean() > 0.7          # mostly on the hot spot (grid of 16 px)
    w2 = hdr.pick_window(score, (64, 64), exclude=[w])
    assert w2[0] < 100 and w2[1] < 100
    valid = np.ones_like(score, bool)
    valid[150:, :] = False
    w3 = hdr.pick_window(score, (64, 64), valid=valid)
    assert w3[0] + 64 <= 160


def test_frame_consistency_map_marks_a_moved_object():
    """A block that changes in one frame only (something moved) shows as large |chi| in the map."""
    planes, frames = focus_bracket()
    planes = planes.copy()
    planes[6, :, 30:40, 30:40] = np.minimum(planes[6, :, 30:40, 30:40].astype(np.int32) + 400, 4095)
    black, levels, K, read_e = BLACK4, np.full(4, float(psu.WHITE_LEVEL)), GAIN, psu.READ_NOISE
    clipped = hdr.ladder_clipped_masks(planes, frames, levels, black, K, read_e)
    merged = hdr.merge_radiance(planes, frames, black, levels, clipped, K, read_e)
    _, chi = hdr.frame_consistency(planes, frames, black, levels, merged, clipped, K, read_e, return_map=True)
    assert np.median(chi[30:40, 30:40]) > 5 and np.median(chi[60:, 60:]) < 4


def test_compare_step_end_to_end(monkeypatch, tmp_path, capsys):
    planes, frames = focus_bracket()
    fake_bracket(monkeypatch, planes, list(frames["exposure_s"]))
    monkeypatch.setattr(project3, "TONEMAP_CROPS", {})
    assert project3.main(["--compare", "--output", str(tmp_path), "--bracket-dir", "x"]) == 0
    out = StepOut(tmp_path, "compare")
    for name in ("results.csv", "results.txt", "compare.png", "compare_crops.png", "failures.png", "failures.csv",
                 "chi_map.png", "chi_map_crop.png"):
        assert (out / name).stat().st_size > 0, name
    res = pd.read_csv(out / "results.csv")
    assert len(res) == 4 and res["dr_stops"].isna().sum() == 1            # fusion has no DR
    merged = res[res["method"].str.startswith("merged")]
    assert (merged["dr_stops"] > res.loc[0, "dr_stops"]).all()
    assert (res["dark_lo"] <= res["dark_kept"]).all() and (res["top_kept"] <= res["top_hi"]).all()
    assert len(pd.read_csv(out / "failures.csv")) == 3
    printed = capsys.readouterr().out.splitlines()
    assert max(len(line) for line in printed) <= 95, max(printed, key=len)
