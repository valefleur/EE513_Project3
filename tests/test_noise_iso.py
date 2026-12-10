"""Tests for my_library/noise_iso.py (review R1): neighbor correlation and K from block means,
against analytic results for white and for spatially filtered Poisson-Gaussian bursts, plus the
DNG tag reader and the sample run of `project2.py --noise-iso`.
Run with:  uv run pytest tests/test_noise_iso.py -q
"""
import types
import numpy as np
import pytest
import tifffile
from scipy.ndimage import correlate

import my_library.burst as bu
import my_library.noise_iso as nx
SPAN = 3567.55
K_TRUE, READ_DN = 2.0, 3.0                   # DN/e-, DN
A_TRUE, B_TRUE = K_TRUE / SPAN, (READ_DN / SPAN) ** 2
BINOMIAL = np.outer([1, 2, 1], [1, 2, 1]) / 16.0      # in-camera smoothing stand-in, sum 1


def poisson_gaussian_burst(n=8, size=1024, kernel=None, seed=0):
    """n frames of a smooth ramp (0.05..0.8 of full scale) with Poisson-Gaussian noise in
    linear units, optionally filtered by `kernel` on the mosaic (the same for every frame).
    Returns (frame 0 planes, leave-one-out mean planes)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.05, 0.8, size)[None, :] * np.ones((size, 1))
    frames = []
    for _ in range(n):
        f = rng.poisson(x * SPAN / K_TRUE) * K_TRUE / SPAN + rng.normal(0, READ_DN / SPAN, x.shape)
        if kernel is not None:
            f = correlate(f, kernel, mode="reflect")
        frames.append(bu.rggb_planes(f))
    first = frames[0]
    return first, np.mean(frames[1:], axis=0)


def filtered_block_factor(kernel, k):
    """Analytic k^2 var(block mean) / sigma_w^2 for noise h * w: sum_D c(D) (1-|Dr|/k)(1-|Dc|/k),
    c the autocorrelation of h (module docstring of noise_iso)."""
    c = correlate(np.pad(kernel, kernel.shape[0]), kernel, mode="constant")
    r = np.arange(c.shape[0]) - c.shape[0] // 2
    w = np.clip(1 - np.abs(r) / k, 0, None)
    return float(np.sum(c * np.outer(w, w)))


def test_white_noise_gives_the_true_k_at_every_block_size_and_no_correlation():
    first, loo = poisson_gaussian_burst()
    w = nx.noise_whiteness(first, loo, 8, SPAN)
    for r in w["blocks"].itertuples():
        assert r.K == pytest.approx(K_TRUE, rel=0.06), f"k = {r.k}"
    for lag, (rho, se, _) in w["rho"].items():
        assert abs(rho) < 4 * se, lag
    assert w["k_ratio"] == pytest.approx(1.0, abs=0.08)


def test_filtered_noise_lowers_k_per_pixel_by_sum_h2_and_block_means_recover_it():
    first, loo = poisson_gaussian_burst(kernel=BINOMIAL)
    w = nx.noise_whiteness(first, loo, 8, SPAN)
    t = w["blocks"].set_index("k")
    sum_h2 = float(np.sum(BINOMIAL ** 2))                         # 0.1406
    assert t.loc[1, "K"] == pytest.approx(K_TRUE * sum_h2, rel=0.08)
    for k in (2, 4, 8, 16):
        assert t.loc[k, "K"] == pytest.approx(K_TRUE * filtered_block_factor(BINOMIAL, k), rel=0.08), f"k = {k}"
    assert t.loc[16, "K"] > 0.85 * K_TRUE                      # analytic factor 0.91 at k = 16
    # Lag-1 correlation of binomial-filtered noise: (4/6) along a row or column, (4/6)^2 diagonal.
    assert w["rho"][(0, 1)][0] == pytest.approx(2 / 3, abs=0.03)
    assert w["rho"][(1, 0)][0] == pytest.approx(2 / 3, abs=0.03)
    assert w["rho"][(1, 1)][0] == pytest.approx(4 / 9, abs=0.03)


def test_a_brighter_frame_0_is_matched_before_differencing():
    first, loo = poisson_gaussian_burst()
    bright = first * 1.015                                      # outdoor light drifted 1.5% for frame 0
    assert nx.frame_gains(bright, loo) == pytest.approx(np.full(4, 1.015), abs=1e-3)
    w = nx.noise_whiteness(bright, loo, 8, SPAN)
    # Matched, frame 0's noise is scaled by 1/1.015 and the loo noise not, so K sits within
    # 1.5% of the truth at every block size.
    for r in w["blocks"].itertuples():
        assert r.K == pytest.approx(K_TRUE, rel=0.07), f"k = {r.k}"


def test_lag_correlation_ignores_a_few_huge_outliers():
    rng = np.random.default_rng(1)
    d = rng.normal(0, 1, (400, 400))
    d[::37, ::41] = 1e4                                         # stand-ins for edges alignment left behind
    rho, se, _ = nx.lag_correlation(d, (0, 1))
    assert abs(rho) < 4 * se


def test_block_means_match_a_direct_loop():
    a = np.arange(7 * 9, dtype=float).reshape(7, 9)
    m = nx.block_means(a, 2)
    assert m.shape == (3, 4)
    assert m[1, 2] == pytest.approx(a[2:4, 4:6].mean())


def test_vendor_noise_reads_noise_profile_and_baseline_exposure(tmp_path):
    path = tmp_path / "fake.dng"
    tifffile.imwrite(path, np.zeros((4, 4), np.uint16),
                     extratags=[(51041, 12, 2, (8.858e-5, 9.874e-7), True), (50730, 10, 1, (-1, 2), True)])
    v = nx.vendor_noise(path, SPAN)
    assert v["K_vendor"] == pytest.approx(8.858e-5 * SPAN)
    assert v["read_vendor_e"] == pytest.approx(np.sqrt(9.874e-7) / 8.858e-5)
    assert v["baseline_ev"] == pytest.approx(-0.5)
    empty = tmp_path / "none.dng"
    tifffile.imwrite(empty, np.zeros((4, 4), np.uint16))
    assert nx.vendor_noise(empty, SPAN) == {"K_vendor": None, "read_vendor_e": None, "baseline_ev": None}


def test_shift_to_frame_inverts_undo_shift():
    rng = np.random.default_rng(2)
    img = gaussian_filter_2d(rng.uniform(0, 1, (3, 64, 64)))
    back = bu.shift_to_frame(np.stack([bu.undo_shift(p, 0.4, -0.3) for p in img]), 0.4, -0.3)
    np.testing.assert_allclose(back[:, 4:-4, 4:-4], img[:, 4:-4, 4:-4], atol=5e-3)


def gaussian_filter_2d(x, sigma=3.0):
    from scipy.ndimage import gaussian_filter
    return np.stack([gaussian_filter(p, sigma) for p in x]).astype(np.float32)


def test_analog_iso_is_iso_over_two_to_the_baseline_exposure():
    assert nx.analog_iso(2000, 2.21) == pytest.approx(432.2, abs=0.2)
    assert nx.analog_iso(200, None) == 200


def test_flat_pair_whiteness_white_and_filtered(tmp_path, monkeypatch):
    """Flat pairs at several exposures: white noise gives the true K at every block size and no
    correlation; binomial-filtered noise gives K_1 = sum(h^2) K, recovered by large blocks."""
    rng = np.random.default_rng(8)
    files = {}
    for kernel, tag in ((None, "w"), (BINOMIAL, "f")):
        for j, level in enumerate((0.1, 0.25, 0.45, 0.7)):
            for half in (0, 1):
                x = np.full((512, 512), level) * (1 + 0.2 * np.linspace(-1, 1, 512))[None, :]
                fr = rng.poisson(x * SPAN / K_TRUE) * K_TRUE / SPAN + rng.normal(0, READ_DN / SPAN, x.shape)
                if kernel is not None:
                    fr = correlate(fr, kernel, mode="reflect")
                files[f"{tag}{j}{half}.dng"] = (bu.rggb_planes(fr * SPAN + 527.45)).astype(np.float32)
    monkeypatch.setattr(nx.bu, "load_rggb_planes_dn", lambda p: (files[str(p)], "RGGB"))
    monkeypatch.setattr(nx.meta, "raw_metadata", lambda p: types.SimpleNamespace(iso=200))
    sat = 527.45 + SPAN
    white = nx.flat_pair_whiteness(sorted(k for k in files if k[0] == "w"), np.full(4, 527.45), sat, crop=256)
    assert white["n_pairs"] == 4 and white["iso"] == 200
    for r in white["blocks"].itertuples():
        assert r.K == pytest.approx(K_TRUE, rel=0.08), f"k = {r.k}"
    for lag, (rho, se, _) in white["rho"].items():
        assert abs(rho) < 4 * se, lag
    filt = nx.flat_pair_whiteness(sorted(k for k in files if k[0] == "f"), np.full(4, 527.45), sat, crop=256)
    t = filt["blocks"].set_index("k")
    assert t.loc[1, "K"] == pytest.approx(K_TRUE * np.sum(BINOMIAL ** 2), rel=0.1)
    assert t.loc[16, "K"] == pytest.approx(K_TRUE * filtered_block_factor(BINOMIAL, 16), rel=0.1)


def test_resampled_noise_factor_matches_white_noise_through_two_warps():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, (400, 400)).astype(np.float32)
    for a, b in (((0.3, 0.0), (0.0, 0.0)), ((0.3, -0.2), (0.45, 0.1)), ((1.0, 2.0), (0.0, 0.0))):
        y = bu.shift_to_frame(np.stack([bu.undo_shift(x, *a)]), *b)[0][8:-8, 8:-8]
        assert y.var() == pytest.approx(bu.resampled_noise_factor(a, b), rel=0.03), (a, b)


def test_fourier_shift_is_exact_for_band_limited_content_and_keeps_white_noise():
    """Review R17. A band-limited pattern moved by 0.3 px matches the analytic pattern (bilinear
    leaves an error the size of its blur); white noise keeps its variance; undo_shift and
    shift_to_frame with FOURIER are inverses; the noise factor is 1."""
    h = w = 128
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    f = lambda y, x: np.sin(2 * np.pi * 21 * x / w + 0.4) * np.cos(2 * np.pi * 17 * y / h) + 0.3 * np.cos(2 * np.pi * 40 * x / w)
    img = f(yy, xx).astype(np.float32)
    want = f(yy - 0.25, xx - 0.3)                       # content moved by (+0.3, +0.25)
    inner = (slice(16, -16), slice(16, -16))
    four = bu.fourier_shift_image(img, 0.3, 0.25)
    bil = bu.undo_shift(img, -0.3, -0.25)
    assert np.abs(four - want)[inner].max() < 0.02
    assert np.abs(bil - want)[inner].max() > 0.15                 # bilinear blurs this pattern
    np.testing.assert_allclose(bu.undo_shift(img, -0.3, -0.25, bu.FOURIER)[inner], four[inner], atol=1e-6)
    back = bu.shift_to_frame(np.stack([bu.undo_shift(img, 0.3, 0.25, bu.FOURIER)]), 0.3, 0.25, bu.FOURIER)[0]
    deep = (slice(28, -28), slice(28, -28))              # two shifts: edge ringing (1/distance) reaches further
    np.testing.assert_allclose(back[deep], img[deep], atol=0.02)
    noise = np.random.default_rng(3).normal(0, 1, (300, 300)).astype(np.float32)
    assert bu.undo_shift(noise, 0.5, 0.5, bu.FOURIER)[16:-16, 16:-16].var() == pytest.approx(1.0, rel=0.02)
    assert bu.resampled_noise_factor((0.5, 0.5), (0.3, 0.1), bu.FOURIER) == 1.0
