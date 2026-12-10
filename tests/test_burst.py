"""Tests for my_library/burst.py and green_plane_from_raw.  Run: uv run pytest tests -q"""
import contextlib
import io
import types

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, shift as nd_shift  # independent shifter
from scipy.stats import median_abs_deviation, norm
from skimage.metrics import peak_signal_noise_ratio
from skimage.registration import phase_cross_correlation

import my_library.burst as bu
import my_library.burst_figures as bf
import my_library.demosaic as dm
import my_library.linear_light as ll
import my_library.noise_measurement as nm
import my_library.report as report

LAYOUTS = {  # color_desc, raw_pattern, indices of the two greens' (row, col) in raster order
    "BGGR": (b"RGBG", [[2, 1], [3, 0]], [(0, 1), (1, 0)]),
    "RGGB": (b"RGBG", [[0, 1], [3, 2]], [(0, 1), (1, 0)]),
    "GRBG": (b"RGBG", [[1, 0], [2, 3]], [(0, 0), (1, 1)]),
}


def fake_raw(layout, shape=(8, 10), black=528, white=4095, seed=0):
    desc, pat, _ = LAYOUTS[layout]
    img = np.random.default_rng(seed).integers(0, 4095, shape).astype(np.uint16)
    return types.SimpleNamespace(color_desc=desc, raw_pattern=np.array(pat), raw_image_visible=img,
                                 black_level_per_channel=[black] * 4, white_level=white)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("which", [0, 1])
def test_green_plane_is_the_hand_sliced_green_site(layout, which):
    raw = fake_raw(layout)
    r, c = LAYOUTS[layout][2][which]
    got = ll.green_plane_from_raw(raw, which, black_level=0, saturation=1, clip=False, verbose=False)
    assert got.shape == (4, 5)
    assert np.array_equal(got, raw.raw_image_visible[r::2, c::2])


def test_defaults_unchanged_declared_black_white_tag_and_clip():
    raw = fake_raw("BGGR", black=528, white=4095)
    got = ll.green_plane_from_raw(raw, verbose=False)
    ref = np.clip((raw.raw_image_visible[0::2, 1::2].astype(float) - 528) / (4095 - 528), 0, 1)
    assert np.allclose(got, ref) and got.min() >= 0 and got.max() <= 1


def test_overrides_use_measured_levels_and_keep_negative_noise():
    raw = fake_raw("BGGR")
    raw.raw_image_visible[:] = 520
    got = ll.green_plane_from_raw(raw, black_level=527.45, saturation=4095, clip=False, verbose=False)
    assert np.allclose(got, (520 - 527.45) / (4095 - 527.45)) and got.max() < 0


def test_load_burst_green_stacks_frames_and_checks_consistency(monkeypatch):
    raws = {f"f{i}.dng": fake_raw("BGGR", seed=i) for i in range(3)}

    class Ctx:
        def __init__(self, raw): self.raw = raw
        def __enter__(self): return self.raw
        def __exit__(self, *a): return False

    monkeypatch.setattr(bu.rawpy, "imread", lambda p: Ctx(raws[p]))
    monkeypatch.setattr(bu.dm, "cfa_pattern", lambda raw: "BGGR")
    stack, info = bu.load_burst_green(list(raws), 4095, black_level=527.45)
    assert stack.shape == (3, 4, 5) and info["n_frames"] == 3 and info["pattern"] == "BGGR"
    raws["f1.dng"].black_level_per_channel = [600] * 4
    with pytest.raises(ValueError):
        bu.load_burst_green(list(raws), 4095, black_level=527.45)


# ---- alignment -------------------------------------------------------------------------


def _scene(seed=0, shape=(240, 320)):
    return gaussian_filter(np.random.default_rng(seed).random(shape), 3).astype(np.float32)


@pytest.mark.parametrize("dx,dy", [(3.3, -2.1), (-0.4, 0.7), (0.0, 0.0), (5.0, 4.0)])
def test_estimate_shift_recovers_known_subpixel_shift(dx, dy):
    ref = _scene()
    img = nd_shift(ref, (dy, dx), order=3, mode="reflect").astype(np.float32)  # content moves +dx,+dy
    ex, ey, resp = bu.estimate_shift(ref, img)
    assert abs(ex - dx) < 0.15 and abs(ey - dy) < 0.15 and resp > 0


def test_estimate_shift_agrees_with_skimage_phase_cross_correlation():
    """Known-good widely used implementation. skimage reports the shift needed to register
    img onto ref (the opposite sign) and needs the same Hann taper to avoid wrap-around."""
    ref = _scene(1)
    img = nd_shift(ref, (1.6, -2.4), order=3, mode="reflect").astype(np.float32)   # (dy, dx)
    w = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1])).astype(np.float32)
    sk, _, _ = phase_cross_correlation(ref * w, img * w, upsample_factor=100)      # (row, col)
    ex, ey, _ = bu.estimate_shift(ref, img)
    assert abs(ex - (-sk[1])) < 0.2 and abs(ey - (-sk[0])) < 0.2


def test_align_to_first_undoes_shifts_and_leaves_frame0_alone():
    ref = _scene(2)
    true = [(0, 0), (1.5, -0.8), (-2.2, 1.3)]
    stack = np.stack([nd_shift(ref, (dy, dx), order=3, mode="reflect") for dx, dy in true]).astype(np.float32)
    aligned, shifts, resp = bu.align_to_first(stack)
    assert np.array_equal(aligned[0], stack[0]) and np.all(shifts[0] == 0)
    assert np.allclose(shifts[1:], np.array(true[1:]), atol=0.15)
    m = slice(8, -8), slice(8, -8)                                  # ignore reflected borders
    for i in (1, 2):
        before = np.sqrt(np.mean((stack[i][m] - stack[0][m]) ** 2))
        after = np.sqrt(np.mean((aligned[i][m] - stack[0][m]) ** 2))
        assert after < 0.2 * before   # residual = bilinear resampling error


def test_undo_shift_integer_shift_is_exact():
    img = _scene(3)
    moved = np.roll(img, (2, -3), axis=(0, 1))      # content moves down 2, left 3
    out = bu.undo_shift(moved, -3, 2)               # same (dx, dy) estimate_shift would report
    assert np.allclose(out[10:-10, 10:-10], img[10:-10, 10:-10])


def test_estimate_then_undo_needs_no_sign_juggling():
    ref = _scene(4)
    img = nd_shift(ref, (-1.2, 2.5), order=3, mode="reflect").astype(np.float32)
    dx, dy, _ = bu.estimate_shift(ref, img)
    out = bu.undo_shift(img, dx, dy)
    m = slice(8, -8), slice(8, -8)
    assert np.sqrt(np.mean((out[m] - ref[m]) ** 2)) < 0.2 * np.sqrt(np.mean((img[m] - ref[m]) ** 2))


@pytest.mark.parametrize("f", [0.0, 0.25, 0.5])
def test_fractional_shift_attenuates_white_noise_as_predicted(f):
    """Analytic: bilinear weights (1-f, f) per axis scale white-noise std by
    sqrt((1-f)^2 + f^2) per axis."""
    noise = np.random.default_rng(0).standard_normal((600, 600)).astype(np.float32)
    out = bu.undo_shift(noise, -f, -f)              # content moves +f in x and y
    expected = (1 - f) ** 2 + f ** 2                # per-axis variance factor; 2 axes -> std = factor
    assert abs(out[10:-10, 10:-10].std() - expected) < 0.02


def test_default_border_is_constant_zero_but_ours_is_not():
    """Documents the OpenCV default we deliberately override."""
    a = np.ones((6, 8), np.float32)
    M = np.float32([[1, 0, 2], [0, 1, 0]])
    assert cv2.warpAffine(a, M, (8, 6))[0, 0] == 0                       # OpenCV default
    assert bu.undo_shift(a, -2, 0)[0, 0] == 1                            # reflect keeps values


# ---- averaging, crop choice, real-data checks ----------------------------------------------
def _noisy_stack(n, sigma=0.05, shape=(120, 160), seed=0):
    rng = np.random.default_rng(seed)
    return (_scene(seed, shape)[None] + sigma * rng.standard_normal((n,) + shape)).astype(np.float32)


@pytest.mark.parametrize("n", [4, 16, 64])
def test_average_noise_falls_as_one_over_sqrt_n(n):
    """Analytic: std of the mean of N independent frames is sigma / sqrt(N)."""
    st = _noisy_stack(n, 0.05)
    resid = bu.average_burst(st) - _scene(0, (120, 160))
    assert abs(resid.std() - 0.05 / np.sqrt(n)) < 0.15 * 0.05 / np.sqrt(n)


def test_average_matches_numpy_mean_in_float64():
    st = _noisy_stack(5)
    assert np.allclose(bu.average_burst(st), st.astype(np.float64).mean(0)) and bu.average_burst(st).dtype == np.float64


def test_find_detail_crop_picks_textured_window_and_avoids_clipping():
    img = np.full((200, 300), 0.3, np.float32)
    img[50:114, 180:244] += 0.2 * np.random.default_rng(0).standard_normal((64, 64)).astype(np.float32)
    r, c = bu.find_detail_crop(np.clip(img, 0, 0.9), 64)
    assert 36 <= r <= 64 and 166 <= c <= 194
    img[50:114, 180:244] = 1.0                                         # clipped now
    img[150:180, 20:60] = np.tile([0.2, 0.6], (30, 20))                # fine stripes elsewhere
    r, c = bu.find_detail_crop(img, 32)
    assert r + 32 > 150 and c < 60 and not np.any(img[r:r + 32, c:c + 32] > 0.98)


def test_half_split_ratio_is_one_for_iid_noise_and_flags_drift():
    st = _noisy_stack(32, 0.05)
    r = bu.half_split_noise_check(st)
    assert 0.9 < r["even_odd"] < 1.1 and 0.9 < r["first_second"] < 1.1
    drift = st + (0.05 * np.linspace(0, 1, 32))[:, None, None].astype(np.float32)   # slow brightening
    r = bu.half_split_noise_check(drift)
    assert r["first_second"] > 1.5 and 0.9 < r["even_odd"] < 1.3


def test_crosscheck_shifts_skimage_small_on_clean_known_shifts():
    ref = _scene(5)
    true = [(0, 0), (1.5, -0.8), (-2.2, 1.3)]
    st = np.stack([nd_shift(ref, (dy, dx), order=3, mode="reflect") for dx, dy in true]).astype(np.float32)
    _, shifts, _ = bu.align_to_first(st)
    assert np.abs(bu.crosscheck_shifts_skimage(st, shifts)).max() < 0.25


def test_valid_margin_covers_largest_shift():
    assert bu.valid_margin(np.array([[0, 0], [2.3, -4.6]])) == 6


# ---- third estimator, outcome score, drift -------------------------------------------------
@pytest.mark.parametrize("dx,dy", [(3.3, -2.1), (-0.4, 0.7), (0.5, 0.5)])
def test_ecc_recovers_known_shift_with_same_sign_as_phase_correlation(dx, dy):
    ref = _scene(7)
    ref = (ref - ref.min()) / np.ptp(ref)
    img = nd_shift(ref, (dy, dx), order=3, mode="reflect").astype(np.float32)
    ex, ey = bu.estimate_shift_ecc(ref, img)
    px, py, _ = bu.estimate_shift(ref, img)
    assert abs(ex - dx) < 0.1 and abs(ey - dy) < 0.1
    assert abs(ex - px) < 0.3 and abs(ey - py) < 0.3          # two methods, one sign convention


def test_alignment_residual_drops_with_correct_shifts_and_not_with_wrong_ones():
    ref = _scene(8)
    true = [(0, 0), (1.5, -0.8), (-2.2, 1.3)]
    st = np.stack([nd_shift(ref, (dy, dx), order=3, mode="reflect") for dx, dy in true]).astype(np.float32)
    none = bu.alignment_residuals(st, np.zeros((3, 2)))[1:]
    good = bu.alignment_residuals(st, np.array(true, float))[1:]
    bad = bu.alignment_residuals(st, np.array([(0, 0), (-1.5, 0.8), (2.2, -1.3)], float))[1:]   # wrong sign
    assert np.all(good < 0.3 * none) and np.all(bad > none)


def test_cubic_beats_linear_on_a_fractional_shift():
    """Analytic motivation: bilinear attenuates detail at fractional shifts (cos(pi*nu) at
    half pixel), cubic much less. Both must beat doing nothing."""
    ref = _scene(9, (200, 200))
    img = nd_shift(ref, (0.5, 0.5), order=3, mode="reflect").astype(np.float32)
    err = lambda out: np.sqrt(np.mean((out[8:-8, 8:-8] - ref[8:-8, 8:-8]) ** 2)) # MSE
    lin = err(bu.undo_shift(img, 0.5, 0.5, cv2.INTER_LINEAR))
    cub = err(bu.undo_shift(img, 0.5, 0.5, cv2.INTER_CUBIC))
    assert cub < lin < err(img)


def test_frame_gains_report_scaling_and_trend():
    st = np.stack([np.full((20, 30), 0.5, np.float32) * g for g in (1.0, 1.01, 1.02)])
    assert np.allclose(bu.frame_gains(st), [1.0, 1.01, 1.02])


# ---- cv2.phaseCorrelate quirks (found on real data) -----------------------------------------
def _pc_raw(a, b):
    """cv2.phaseCorrelate exactly as the assignment describes, with no workaround."""
    a, b = a.astype(np.float32).copy(), b.astype(np.float32).copy()     # copies: cv2.phaseCorrelate can modify inputs
    h, w = a.shape
    return cv2.phaseCorrelate(a, b, cv2.createHanningWindow((w, h), cv2.CV_32F))[0]


def test_dft_safe_size_is_even_and_its_own_optimal_size():
    assert bu.dft_safe_size(2016) == 2000 and bu.dft_safe_size(1512) == 1500
    for n in (100, 361, 368, 1000, 1512, 2016):
        m = bu.dft_safe_size(n)
        assert m <= n and m % 2 == 0 and cv2.getOptimalDFTSize(m) == m


@pytest.mark.parametrize("shape", [(256, 368), (368, 256), (368, 368)])
def test_estimate_shift_is_unbiased_where_raw_cv2_is_off_by_half_a_pixel(shape):
    """Sizes 361-375 pad to 375 (odd). Raw cv2 is then off by ~+0.5 px on that axis."""
    ref = _scene(11, shape)
    true = (0.05, -0.05)                                                # (dx, dy)
    img = nd_shift(ref, (true[1], true[0]), order=3, mode="reflect").astype(np.float32)
    rdx, rdy = _pc_raw(ref, img)
    if max(abs(rdx - true[0]), abs(rdy - true[1])) < 0.3:
        pytest.skip("this OpenCV build no longer shows the odd-padded-size bias")
    dx, dy, _ = bu.estimate_shift(ref, img)
    assert abs(dx - true[0]) < 0.1 and abs(dy - true[1]) < 0.1
    assert max(abs(rdx - true[0]), abs(rdy - true[1])) > 0.4            # documents the library quirk


def test_estimate_shift_does_not_modify_its_inputs():
    """OpenCV 5.0's phaseCorrelate multiplies its inputs by the window in place when no
    padding is needed; estimate_shift must protect the caller's frames."""
    ref, img = _scene(12), _scene(13)
    r0, i0 = ref.copy(), img.copy()
    bu.estimate_shift(ref, img)
    bu.estimate_shift(ref, img, crop_to_safe_size=False)
    assert np.array_equal(ref, r0) and np.array_equal(img, i0)


# ---- streaming average, spread, multi-panel figure, report formatting ------------------------
def test_average_aligned_matches_apply_shifts_then_mean():
    st = _noisy_stack(4, 0.02, (120, 160))
    sh = np.array([(0, 0), (0.3, -0.2), (-0.6, 0.4), (0.1, 0.9)], float)
    expect = bu.average_burst(bu.apply_shifts(st, sh))
    assert np.allclose(bu.average_aligned(st, sh), expect, atol=1e-6)


def test_half_iqr_is_0p6745_sigma_for_gaussian_and_ignores_nan():
    x = np.random.default_rng(0).standard_normal(200_000) * 3.0
    assert abs(bu.half_iqr(x) - 0.6745 * 3.0) < 0.03          # analytic: Q3 - Q1 = 1.349 sigma
    assert bu.half_iqr(np.append(x, np.nan)) == pytest.approx(bu.half_iqr(x), rel=1e-3)


def test_plot_crop_panels_writes_png_and_reports_window(tmp_path):
    base = _scene(14, (200, 300))
    imgs = [base + 0.01, base, np.roll(base, 1, axis=1)]
    path = str(tmp_path / "p.png")
    lo, hi, dmax = bf.plot_crop_panels(imgs, ["a", "b", "c"], 20, 30, 64, path, "t", window_from=1, diff_pairs=[(1, 2)])
    assert (tmp_path / "p.png").stat().st_size > 1000
    assert lo < hi and dmax > 0
    lo2, hi2 = bf.plot_frame_vs_average(imgs[0], imgs[1], 20, 30, 64, str(tmp_path / "q.png"), "t")
    assert (lo2, hi2) == pytest.approx(np.percentile(imgs[1][20:84, 30:94], [0.5, 99.5]))


def test_report_table_aligns_columns_and_flags_width_without_failing(capsys):
    """Too wide is a cosmetic problem: the table still prints, and a note goes to stderr (not into
    a log redirected from stdout). It used to raise, which once killed a finished training run."""
    report.table(["name", "value [px]"], [["a", "1.5"], ["longer name", "22.25"]], indent=2)
    out = capsys.readouterr()
    lines = out.out.splitlines()
    assert len(lines) == 4 and all(len(l) <= report.WIDTH for l in lines) and out.err == ""
    assert len(lines[2].rstrip()) == len(lines[3].rstrip())            # right-aligned numbers share an edge
    report.table(["x" * 60, "y" * 60], [["1", "2"]])
    out = capsys.readouterr()
    assert len(out.out.splitlines()) == 3 and "characters wide" in out.err


def test_report_say_wraps_at_100_and_pm_formats():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report.say("word " * 80, indent=2, hang=2)
    lines = buf.getvalue().splitlines()
    assert len(lines) > 2 and all(len(l) <= report.WIDTH for l in lines) and lines[1].startswith("    ")
    assert report.pm(0.0584, 0.0121) == "0.058 \u00b1 0.012" and report.pm(-0.02, None, signed=True) == "-0.020"
    assert report.pm(0.5, 0.1, 2, signed=True) == "+0.50 \u00b1 0.10"


# ---- noise from the difference of two aligned frames (problem 4) ------------------------------


def test_std_and_mad_agree_for_gaussian_and_match_scipy():
    d = np.random.default_rng(0).standard_normal(500_000) * 0.02
    s, m = bu.std_and_mad_sigma(d)
    assert s == pytest.approx(0.02, rel=0.01) and m == pytest.approx(0.02, rel=0.01)
    assert m == pytest.approx(median_abs_deviation(d, scale="normal"), rel=1e-3)   # scipy's 1/0.67449


def test_pair_difference_over_sqrt2_recovers_single_frame_sigma():
    """Analytic: Var(n_a - n_b) = 2 sigma^2 and the scene cancels."""
    rng = np.random.default_rng(1)
    scene = _scene(15, (300, 400)).astype(np.float64)
    a = scene + 0.03 * rng.standard_normal(scene.shape)
    b = scene + 0.03 * rng.standard_normal(scene.shape)
    s, m = bu.std_and_mad_sigma(bu.pair_difference(a, b))
    assert s == pytest.approx(0.03, rel=0.02) and m == pytest.approx(0.03, rel=0.02)


def test_heavy_tail_inflates_std_but_not_mad():
    d = np.random.default_rng(2).standard_normal(200_000)
    d[:2000] = 30.0 * np.random.default_rng(3).standard_normal(2000)          # 1% wild values
    s, m = bu.std_and_mad_sigma(d)
    assert s > 2.0 and abs(m - 1.0) < 0.05


def test_misregistration_raises_std_over_mad_and_alignment_lowers_it():
    """Edges that do not line up give large differences only at the edges: ratio rises; undoing the
    shift brings it back toward 1."""
    rng = np.random.default_rng(4)
    scene = np.zeros((300, 400), np.float32)
    scene[:, 200:] = 0.5
    scene[100:200, :] += 0.2                                       # strong edges...
    scene = gaussian_filter(scene, 0.8)                            # ...with a realistic (non-razor) profile
    a = scene + 0.005 * rng.standard_normal(scene.shape).astype(np.float32)
    shifted = nd_shift(scene, (0.4, -0.5), order=3, mode="nearest").astype(np.float32)
    b = shifted + 0.005 * rng.standard_normal(scene.shape).astype(np.float32)
    ratio = lambda x, y: np.divide(*bu.std_and_mad_sigma(bu.pair_difference(x, y)[10:-10, 10:-10]))
    bad = ratio(a, b)
    good = ratio(a, bu.undo_shift(b, -0.5, 0.4))
    assert bad > 1.3 and good < 1.15 and good < bad


@pytest.mark.parametrize("dx,dy", [(0.0, 0.0), (0.3, 0.1), (-0.5, 0.5), (0.05, -0.08)])
def test_bilinear_noise_gain_matches_measured_attenuation_of_white_noise(dx, dy):
    noise = np.random.default_rng(6).standard_normal((800, 800)).astype(np.float32)
    out = bu.undo_shift(noise, dx, dy)[10:-10, 10:-10]
    assert out.std() == pytest.approx(bu.bilinear_noise_gain(np.array([[dx, dy]]))[0], rel=0.01)


def test_noise_regions_are_consistent():
    img = _scene(16, (200, 300))
    reg = bu.noise_regions(img, margin=10)
    assert not reg["all"][:10].any() and not reg["all"][:, -10:].any()
    assert not (reg["flat"] & reg["edges"]).any()
    assert (reg["flat_mid"] & ~reg["flat"]).sum() == 0
    assert reg["edges"].sum() / reg["all"].sum() == pytest.approx(0.10, abs=0.01)
    assert reg["flat"].sum() / reg["all"].sum() == pytest.approx(0.50, abs=0.01)


def test_tail_statistics_gaussian_fraction_and_edge_concentration():
    rng = np.random.default_rng(5)
    d = rng.standard_normal((400, 500))
    valid = np.ones(d.shape, bool)
    edges = np.zeros(d.shape, bool)
    edges[:, :50] = True                                           # 10% of the area
    frac, share, area = bu.tail_statistics(d, valid, edges)
    assert frac == pytest.approx(2 * norm.sf(4), abs=1.5e-4) and area == pytest.approx(0.10)
    d2 = d.copy()
    d2[:, :50] += 8.0 * rng.standard_normal((400, 50))             # big differences only on 'edges'
    frac2, share2, _ = bu.tail_statistics(d2, valid, edges)
    assert share2 > 0.9 and frac2 > frac


# ---- shift summary and Gaussian noisy copies (problems 2 and 5) --------------------------------



def test_shift_summary_picks_median_largest_and_their_own_uncertainty():
    s = bu.shift_summary(np.array([0.05, 0.14, 0.03, 0.06]), np.array([0.01, 0.02, 0.005, 0.015]))
    assert s == {"median": pytest.approx(0.055), "median_unc": pytest.approx(0.0125),
                 "largest": 0.14, "largest_unc": 0.02, "worst_frame": 2}


def test_gaussian_noisy_copies_have_the_requested_sigma_zero_mean_and_are_independent():
    clean = np.full((600, 800), 0.4)
    a, b = bu.gaussian_noisy_copies(clean, 0.05, 2, np.random.default_rng(0))
    n_a, n_b = (a - clean).ravel(), (b - clean).ravel()
    n = clean.size
    assert n_a.std() == pytest.approx(0.05, rel=0.01) and abs(n_a.mean()) < 5 * 0.05 / np.sqrt(n)
    assert abs(np.corrcoef(n_a, n_b)[0, 1]) < 5 / np.sqrt(n)                  # independent draws
    assert not np.array_equal(a, b) and a.min() < 0.4 - 3 * 0.05              # unclipped tails exist


def test_noisy_copies_are_reproducible_with_a_seed_and_differ_with_another():
    clean = np.zeros((50, 60))
    a1, _ = bu.gaussian_noisy_copies(clean, 1.0, 2, np.random.default_rng(7))
    a2, _ = bu.gaussian_noisy_copies(clean, 1.0, 2, np.random.default_rng(7))
    a3, _ = bu.gaussian_noisy_copies(clean, 1.0, 2, np.random.default_rng(8))
    assert np.array_equal(a1, a2) and not np.array_equal(a1, a3)


@pytest.mark.parametrize("sigma", [0.02, 0.08])
def test_psnr_of_a_noisy_copy_matches_the_analytic_value_and_scikit_image(sigma):
    """Analytic: PSNR = 20 log10(peak / sigma) for zero-mean Gaussian noise. Known-good: scikit-image."""
    clean = _scene(21, (500, 700)).astype(np.float64)
    a, _ = bu.gaussian_noisy_copies(clean, sigma, 2, np.random.default_rng(1))
    got = dm.psnr(a, clean, peak=1.0)
    assert got == pytest.approx(20 * np.log10(1.0 / sigma), abs=0.02)
    assert got == pytest.approx(peak_signal_noise_ratio(clean, a, data_range=1.0), abs=1e-6)
    # PSNR moves by 20 log10(peak ratio) with the peak, because the error does not depend on it
    assert dm.psnr(a, clean, peak=0.5) == pytest.approx(got + 20 * np.log10(0.5), abs=1e-9)


def test_problem4_method_applied_to_the_synthetic_pair_recovers_the_added_sigma():
    clean = np.full((500, 700), 0.3)
    a, b = bu.gaussian_noisy_copies(clean, 0.04, 2, np.random.default_rng(2))
    s, m = bu.std_and_mad_sigma(bu.pair_difference(a, b))
    assert s == pytest.approx(0.04, rel=0.01) and m == pytest.approx(0.04, rel=0.01)


def test_plot_crop_panels_gives_all_difference_panels_one_shared_scale(tmp_path):
    base = _scene(31, (200, 300))
    noisy = base + 0.05 * np.random.default_rng(0).standard_normal(base.shape)
    better = base + 0.01 * np.random.default_rng(1).standard_normal(base.shape)
    lo, hi, dmax = bf.plot_crop_panels([noisy, better, base], ["noisy", "better", "clean"], 20, 30, 64,
                                       str(tmp_path / "d.png"), "t", window_from=2,
                                       diff_pairs=[(0, 2), (1, 2)], diff_labels=["noisy - clean", "better - clean"],
                                       origin=(0, 100))
    sl = (slice(20, 84), slice(30, 94))
    both = np.concatenate([(noisy - base)[sl].ravel(), (better - base)[sl].ravel()])
    assert dmax == pytest.approx(np.percentile(np.abs(both), 99.5))           # one scale for both panels
    assert (tmp_path / "d.png").stat().st_size > 1_000 and lo < hi


def test_progress_dots_prints_one_dot_per_step_and_status_lines_within_width(capsys):
    p = report.progress_dots(120, every=50)
    for step in range(1, 121):
        p(step, 1.0 / step)
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert sum(len(l) - len(l.lstrip(".")) for l in lines) == 120               # leading dots: one per step
    assert len(lines) == 3 and all(len(l) <= report.WIDTH for l in lines)
    assert lines[0].startswith("." * 50) and "50/120" in lines[0] and "120/120" in lines[2]


def test_random_crop_corners_stay_inside_the_margin_never_overlap_and_are_reproducible():
    corners = bu.random_crop_corners((600, 400), 8, 64, np.random.default_rng(0), margin=16)
    assert len(corners) == 8
    for r, c in corners:
        assert 16 <= r <= 600 - 16 - 64 and 16 <= c <= 400 - 16 - 64
    for i, (r0, c0) in enumerate(corners):
        for r1, c1 in corners[i + 1:]:
            assert abs(r0 - r1) >= 64 or abs(c0 - c1) >= 64                    # no two crops share a pixel
    assert corners == bu.random_crop_corners((600, 400), 8, 64, np.random.default_rng(0), margin=16)
    assert corners != bu.random_crop_corners((600, 400), 8, 64, np.random.default_rng(1), margin=16)


def test_random_crop_corners_raise_when_the_crops_cannot_fit():
    with pytest.raises(ValueError):
        bu.random_crop_corners((100, 100), 5, 64, np.random.default_rng(0))      # 5 crops of 64 cannot tile 100 x 100
    with pytest.raises(ValueError):
        bu.random_crop_corners((50, 50), 1, 64, np.random.default_rng(0))


def test_correlated_noise_has_the_requested_std_and_the_analytic_neighbor_correlation():
    """Analytic: Gaussian-smoothed white noise has autocorrelation = (kernel autocorrelation); known-good: the repo's
    noise_measurement.neighbor_correlation on the field."""
    field = bu.correlated_noise((700, 800), 0.03, 1.0, np.random.default_rng(0))
    assert field.std() == pytest.approx(0.03, rel=1e-9) and abs(field.mean()) < 5e-4
    k = cv2.getGaussianKernel(7, 1.0).ravel()                              # the 7-tap kernel cv2 uses for sigma = 1
    discrete = float(np.sum(k[:-1] * k[1:]) / np.sum(k * k))               # lag-1 autocorrelation of that kernel
    rho_x, rho_y = nm.neighbor_correlation(field)
    assert rho_x == pytest.approx(discrete, abs=0.01) and rho_y == pytest.approx(discrete, abs=0.01)
    assert discrete == pytest.approx(np.exp(-0.25), abs=0.02)              # the Gaussian formula exp(-d^2 / 4 s^2)
    white = np.random.default_rng(1).standard_normal((700, 800))
    assert abs(nm.neighbor_correlation(white)[0]) < 0.01                   # white noise: uncorrelated
    assert np.array_equal(field, bu.correlated_noise((700, 800), 0.03, 1.0, np.random.default_rng(0)))


def test_variance_by_brightness_recovers_shot_noise_that_grows_with_brightness():
    rng = np.random.default_rng(2)
    bright = np.tile(np.linspace(0.05, 0.9, 400), (300, 1))
    resid = rng.standard_normal(bright.shape) * np.sqrt(0.002 * bright)       # variance = 0.002 x brightness
    mean_b, var = bu.variance_by_brightness(resid, bright, 4)
    assert np.all(np.diff(var) > 0)                                           # darkest to brightest: rising
    assert np.allclose(var, 0.002 * mean_b, rtol=0.05)
    assert bu.variance_by_brightness(rng.standard_normal((100, 100)), bright[:100, :100], 4)[1].std() < 0.05  # flat white


def test_leave_one_out_mean_equals_the_mean_of_the_other_frames_and_shifts_psnr_as_predicted():
    rng = np.random.default_rng(0)
    n, sigma = 20, 0.02
    scene = _scene(40, (200, 250)).astype(np.float64)
    frames = scene + sigma * rng.standard_normal((n,) + scene.shape)
    avg = frames.mean(axis=0)
    loo = bu.leave_one_out_mean(avg, frames[3], n)
    assert np.allclose(loo, np.delete(frames, 3, axis=0).mean(axis=0), atol=1e-12)          # the exact identity
    # Analytic residual stds of the frame's noise: vs the full average s sqrt(1 - 1/N), vs leave-one-out s sqrt(N / (N - 1)).
    res_avg, res_loo = frames[3] - avg, frames[3] - loo
    assert res_avg.std() == pytest.approx(sigma * np.sqrt(1 - 1 / n), rel=0.01)
    assert res_loo.std() == pytest.approx(sigma * np.sqrt(n / (n - 1)), rel=0.01)
    shift = dm.psnr(frames[3], loo, 1.0) - dm.psnr(frames[3], avg, 1.0)
    assert shift == pytest.approx(-20 * np.log10(n / (n - 1)), abs=0.03)                    # about -0.446 dB
