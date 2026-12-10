"""Tests for my_library/isp.py (Part A pipeline). Each checks a stage against a known answer,
an analytic result, or an independent implementation.  Run with:  uv run pytest tests/test_isp.py -q
"""
import cv2
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

import my_library.burst as bu
import my_library.isp as isp
import psu_imaging as psu

BLACK, SAT = 527.45, 4095.0
SPAN = SAT - BLACK


def texture(shape, rng, sigma=2.0, lo=0.1, hi=0.7):
    t = gaussian_filter(rng.random(shape), sigma)
    return lo + (hi - lo) * (t - t.min()) / (t.max() - t.min())


def ideal_cal(**kw):
    cal = {"black": np.full(4, BLACK), "saturation": SAT, "defects": None, "shading": None,
           "wb_gains": np.ones(3), "A": np.eye(3), "noise": (1e-4, 1e-6), "exposure": 1.0,
           "sharpen": (isp.SHARPEN_SIGMA, isp.SHARPEN_AMOUNT)}
    cal.update(kw)
    return cal


# ---------------------------------------------------------------------------
# Raw stages
# ---------------------------------------------------------------------------

def test_subtract_black_values_cap_and_negatives():
    dn = np.array([BLACK, BLACK + SPAN / 2, SAT, SAT + 10, BLACK - 20], np.float32)
    planes = np.broadcast_to(dn, (4, 1, 5))
    x = isp.subtract_black(planes, BLACK, SAT)[0, 0]
    np.testing.assert_allclose(x[:3], [0, 0.5, 1], atol=1e-6)
    assert x[3] == 1.0                                   # capped at saturation
    assert x[4] == pytest.approx(-20 / SPAN, rel=1e-5)   # kept negative, not clipped


def test_correct_defects_restores_smooth_values_and_is_idempotent():
    """Planted hot and dead pixels (one pair adjacent) come back to within the local variation;
    nothing else changes; a second pass changes nothing (idempotent, as the assignment suggests
    testing)."""
    rng = np.random.default_rng(0)
    truth = np.stack([texture((40, 50), rng, 4.0) for _ in range(4)]).astype(np.float32)
    bad = truth.copy()
    defects = pd.DataFrame({"plane": [0, 1, 1, 3], "row": [5, 20, 20, 39], "col": [5, 30, 31, 0]})
    bad[0, 5, 5], bad[1, 20, 30], bad[1, 20, 31], bad[3, 39, 0] = 1.0, 0.0, 1.0, 1.0
    fixed = isp.correct_defects(bad, defects)
    for c, i, j in defects.itertuples(index=False):
        assert abs(fixed[c, i, j] - truth[c, i, j]) < 0.02
    mask = np.ones(bad.shape, bool)
    mask[defects.plane, defects.row, defects.col] = False
    np.testing.assert_array_equal(fixed[mask], bad[mask])
    np.testing.assert_array_equal(isp.correct_defects(fixed, defects), fixed)


def test_white_balance_planes_gains_and_position_dependent_cap():
    planes = np.full((4, 2, 2), 0.5, np.float32)
    out = isp.white_balance_planes(planes, [2.0, 1.0, 1.5])
    np.testing.assert_allclose(out[:, 0, 0], [1.0, 0.5, 0.5, 0.75])
    # a saturated pixel after shading gain 1.6 everywhere and wb (2, 1, 1.5): cap = 1.6 * 1 = 1.6
    gain = np.full((4, 1, 1), 1.6, np.float32) * np.array([2, 1, 1, 1.5], np.float32).reshape(4, 1, 1)
    cap = isp.saturation_cap(gain)
    sat = isp.white_balance_planes(np.full((4, 1, 1), 1.6, np.float32), [2.0, 1.0, 1.5], cap)
    np.testing.assert_allclose(sat.ravel(), [1.6] * 4)        # clipped highlight stays neutral


def test_unsharp_commutes_with_a_constant_offset():
    """The reason 'sharpen before black level' equals 'sharpen right after it' (without clipping):
    the unsharp mask passes constants unchanged."""
    rng = np.random.default_rng(1)
    x = np.stack([texture((30, 30), rng) for _ in range(4)]).astype(np.float32)
    a = isp.unsharp(x + BLACK, 1.0, 0.6, clip=None) - BLACK
    np.testing.assert_allclose(a, isp.unsharp(x, 1.0, 0.6, clip=None), atol=2e-3)


# ---------------------------------------------------------------------------
# Variance-stabilized non-local means
# ---------------------------------------------------------------------------

def poisson_gaussian(x, a, b, rng):
    """Samples with var = a x + b: Poisson counts x / a scaled by a, plus N(0, b)."""
    return (rng.poisson(np.maximum(x, 0) / a) * a + rng.normal(0, np.sqrt(b), x.shape)).astype(np.float32)


def test_vst_round_trip_and_unit_variance():
    """Analytic: after the generalized Anscombe transform the noise sd is ~1 at every level."""
    a, b = 2e-3, 4e-5
    x = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(isp.vst_inverse(isp.vst_forward(x, a, b), a, b), x, atol=1e-12)
    rng = np.random.default_rng(2)
    for level in (0.02, 0.1, 0.5, 0.9):
        f = isp.vst_forward(poisson_gaussian(np.full(200_000, level), a, b, rng), a, b)
        assert f.std() == pytest.approx(1.0, abs=0.03)


@pytest.mark.parametrize("gain", [1.0, "map"])
def test_nlm_on_planes_removes_most_of_the_noise(gain):
    """Synthetic texture with Poisson-Gaussian noise (ISO-2000-like a, b): NLM at the default
    strength cuts the RMSE about in half, with and without a per-pixel gain applied before
    it (the gain changes the noise model, which nlm_denoise_planes must follow)."""
    rng = np.random.default_rng(3)
    a, b = 2.2e-3, 3e-5
    truth = np.stack([texture((96, 128), rng, 3.0, 0.05, 0.6) for _ in range(4)]).astype(np.float32)
    noisy = poisson_gaussian(truth, a, b, rng)
    g = 1.0 if gain == 1.0 else (1 + 0.8 * np.linspace(0, 1, 128))[None, None, :].astype(np.float32) * np.array(
        [2.0, 1.0, 1.0, 1.5], np.float32).reshape(4, 1, 1)
    den = isp.nlm_denoise_planes(noisy * g, a, b, g) / g
    rmse = lambda e: float(np.sqrt(np.mean((e - truth) ** 2)))
    assert rmse(den) < 0.55 * rmse(noisy)          # measured: 0.50


def test_nlm_default_strength_beats_weaker_and_stronger():
    """The decision h = 2 sd, measured on synthetic data: better than 1 sd (barely filters with
    four channels in the patch distance) and 3.5 sd (over-smooths)."""
    rng = np.random.default_rng(4)
    a, b = 2.2e-3, 3e-5
    truth = np.stack([texture((96, 128), rng, 3.0, 0.05, 0.6) for _ in range(4)]).astype(np.float32)
    noisy = poisson_gaussian(truth, a, b, rng)
    err = {h: float(np.mean((isp.nlm_denoise_planes(noisy, a, b, h=h) - truth) ** 2)) for h in (1.0, isp.NLM_H, 3.5)}
    assert err[isp.NLM_H] < err[1.0] and err[isp.NLM_H] < err[3.5]


def test_opencv_nlm_does_not_depend_on_the_count_scale():
    """nlm_denoise_planes rescales the stabilized data to fill uint16; the result must not depend
    on that scale (checked here directly on OpenCV with noise sd = 1 encoded at S counts)."""
    rng = np.random.default_rng(8)
    t = gaussian_filter(rng.random((4, 64, 80)), (0, 3, 3))
    t = 5 + 40 * (t - t.min()) / (t.max() - t.min())
    noisy = t + rng.normal(0, 1, t.shape)
    outs = []
    for S in (100.0, 1000.0):
        u = np.ascontiguousarray(np.moveaxis(np.round(noisy * S).astype(np.uint16), 0, -1))
        d = cv2.fastNlMeansDenoising(u, [2 * S], templateWindowSize=7, searchWindowSize=21, normType=cv2.NORM_L1)
        outs.append(np.moveaxis(d, -1, 0) / S)
    assert np.sqrt(np.mean((outs[0] - outs[1]) ** 2)) < 0.02


# ---------------------------------------------------------------------------
# RGB stages
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["mhc", "bilinear"])
def test_demosaic_planes_reproduces_a_constant_image_exactly(method):
    planes = np.stack([np.full((10, 12), v, np.float32) for v in (0.3, 0.5, 0.5, 0.2)])
    rgb = isp.demosaic_planes(planes, method)
    np.testing.assert_allclose(rgb[4:-4, 4:-4], np.broadcast_to([0.3, 0.5, 0.2], (12, 16, 3)), atol=1e-6)


def test_planes_to_mosaic_inverts_rggb_planes():
    m = np.random.default_rng(5).random((8, 10))
    np.testing.assert_array_equal(bu.planes_to_mosaic(bu.rggb_planes(m)), m)


def test_tone_curve_is_psu_srgb_after_exposure_and_exposure_hits_target():
    rgb = np.random.default_rng(6).random((20, 20, 3)).astype(np.float32) * 0.5
    np.testing.assert_allclose(isp.tone_curve(rgb, 1.7), psu.linear_to_srgb(np.clip(rgb * 1.7, 0, 1)), atol=1e-6)
    e = isp.exposure_for(rgb)
    y = (rgb * e) @ np.array([0.2126, 0.7152, 0.0722])
    assert np.percentile(y, isp.EXPOSURE_PERCENTILE) == pytest.approx(isp.EXPOSURE_TARGET, rel=1e-4)


# ---------------------------------------------------------------------------
# The chain, and the claims the ablations rest on
# ---------------------------------------------------------------------------

def gray_planes_dn(level, shape=(16, 16)):
    return np.full((4,) + shape, BLACK + level * SPAN, np.float32)


def test_pipeline_on_a_uniform_gray_gives_the_analytic_display_value():
    out, info = isp.run_pipeline(gray_planes_dn(0.18), ideal_cal(), isp.without(isp.BASELINE, "denoise"))
    np.testing.assert_allclose(out[4:-4, 4:-4], psu.linear_to_srgb(np.float32(0.18)), atol=1e-5)
    assert set(info["times"]) == set(isp.without(isp.BASELINE, "denoise"))


def test_black_after_shading_leaves_the_analytic_pedestal():
    """Shading on raw DN scales the pedestal: a black scene (DN = black) reads
    black (1/S - 1) / span after the late subtraction, exactly."""
    S = np.full((4, 16, 16), 0.5, np.float32)
    cal = ideal_cal(shading=S)
    order = ("shading", "black")
    x = gray_planes_dn(0.0)
    for stage in order:
        x = isp.subtract_black(x, BLACK, SAT) if stage == "black" else isp.correct_shading(x, S)
    np.testing.assert_allclose(x, BLACK * (1 / 0.5 - 1) / SPAN, rtol=1e-5)
    out, _ = isp.run_pipeline(gray_planes_dn(0.0), cal, ("shading", "black", "demosaic", "color", "tone"))
    assert out.min() > 0.3                                     # visibly gray, not black


def neutral_edge_dn(shape=(32, 32)):
    """A neutral vertical edge (0.1 -> 0.5 in every channel), as the camera would record it
    before white balance: channel c scaled by 1 / gain_c."""
    x = np.full(shape, 0.1, np.float32)
    x[:, shape[1] // 2:] = 0.5
    g = np.array([2.7, 1.0, 1.0, 1.48], np.float32).reshape(4, 1, 1)
    return BLACK + (np.stack([x] * 4) / g) * SPAN


def test_wb_order_does_not_matter_for_bilinear_but_does_for_mhc():
    """The claim in white_balance_planes, checked: bilinear is linear per channel, so gains
    commute with it exactly; MHC's cross-channel correction does not, and balancing first gives
    a much smaller error at a neutral edge. (No demosaicer keeps a sharp edge perfectly neutral:
    each pixel measured one color and interpolated two.)"""
    cal = ideal_cal(wb_gains=np.array([2.7, 1.0, 1.48]))
    first = ("black", "wb", "demosaic")
    swapped = ("black", "demosaic", "wb")
    raw = neutral_edge_dn()
    lin = lambda order, method: isp.run_pipeline(raw, cal, order + ("color", "tone"), method)[0]
    np.testing.assert_allclose(lin(first, "bilinear"), lin(swapped, "bilinear"), atol=1e-5)
    edge_lin = (neutral_edge_dn()[1] - BLACK) / SPAN                   # green = the neutral truth
    truth = isp.tone_curve(np.repeat(edge_lin.repeat(2, 0).repeat(2, 1)[..., None], 3, -1), 1.0)
    err = lambda img: float(np.sqrt(np.mean((img[4:-4, 4:-4] - truth[4:-4, 4:-4]) ** 2)))
    assert err(lin(first, "mhc")) < 0.8 * err(lin(swapped, "mhc"))   # measured: 0.63


def test_every_ablation_runs_and_differs_from_the_baseline():
    rng = np.random.default_rng(7)
    lin = poisson_gaussian(np.stack([texture((32, 40), rng) for _ in range(4)]), 2.2e-3, 3e-5, rng)
    raw = BLACK + lin * SPAN
    cal = ideal_cal(shading=np.full((4, 32, 40), 0.8, np.float32), wb_gains=np.array([2.0, 1.0, 1.5]),
                    noise=(2.2e-3, 3e-5),
                    defects=pd.DataFrame({"plane": [0], "row": [3], "col": [3]}), exposure=None)
    base, info = isp.run_pipeline(raw, cal)
    cal["exposure"] = info["exposure"]
    for name, change, order, method in isp.ABLATIONS:
        out, _ = isp.run_pipeline(raw, cal, order, method)
        assert out.shape == base.shape
        assert np.abs(out - base).max() > 1e-4, (name, change)


# ---------------------------------------------------------------------------
# End to end: project2.py --part-a on a synthetic committed-style sample
# ---------------------------------------------------------------------------
