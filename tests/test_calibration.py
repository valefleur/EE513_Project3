"""Tests for my_library/calibration.py and burst.noise_model_from_burst, on synthetic frames
with known black level, read noise, defects, shading and noise model.
Run with:  uv run pytest tests/test_calibration.py -q
"""

import colour
import numpy as np
import pandas as pd
import pytest

import my_library.burst as bu
import my_library.calibration as cal
import my_library.isp_figures as ifig
import my_library.white_balance as wb
SHAPE = (60, 80)                 # plane pixels


def fake_dark_series(monkeypatch, n=12, black=(527.0, 528.0, 528.2, 527.6), read=3.0, hot=(), seed=0):
    """Replace the raw reader with n synthetic dark frames; returns the file names to pass."""
    rng = np.random.default_rng(seed)
    fpn = rng.normal(0, 0.8, (4,) + SHAPE)
    frames = []
    for _ in range(n):
        f = np.array(black).reshape(4, 1, 1) + fpn + rng.normal(0, read, (4,) + SHAPE)
        for c, i, j, extra in hot:
            f[c, i, j] += extra
        frames.append(np.round(f).astype(np.uint16))
    names = [f"D{k:02d}.dng" for k in range(n)]
    lookup = dict(zip(names, frames))
    monkeypatch.setattr(cal.bu, "load_rggb_planes_dn", lambda p: (lookup[str(p)], "RGGB"))
    monkeypatch.setattr(cal.meta, "raw_metadata", lambda p: pd.Series(dict(iso=2000, exposure_s=0.1)))
    return names


def test_dark_frames_give_black_level_read_noise_and_exactly_the_hot_pixels(monkeypatch):
    hot = [(0, 10, 10, 60.0), (2, 40, 70, 25.0), (3, 0, 0, 300.0)]
    names = fake_dark_series(monkeypatch, hot=hot)
    stats = cal.dark_frame_statistics(names)
    found = cal.hot_pixels(stats)
    assert sorted(zip(found.plane, found.row, found.col)) == sorted((c, i, j) for c, i, j, _ in hot)
    table = cal.black_and_read_noise(stats, found).set_index("channel")
    np.testing.assert_allclose(table["black_dn"], [527.0, 528.0, 528.2, 527.6], atol=0.15)
    np.testing.assert_allclose(table["read_dn"], 3.0, rtol=0.03)       # quantization adds 1/12 DN^2
    np.testing.assert_allclose(table["fpn_dn"], 0.8, rtol=0.15)


def test_black_level_is_off_the_1_over_n_grid_and_its_se_comes_from_the_frames(monkeypatch):
    # Integer DN, true black 527.37, a frame-wide offset of sd 0.2 DN per frame (the effect a
    # per-pixel formula misses): mean, not median, and SE = sd(frame means) / sqrt(N).
    rng = np.random.default_rng(3)
    n, offset_sd = 12, 0.2
    frames = [np.round(527.37 + rng.normal(0, offset_sd) + rng.normal(0, 2.0, (4,) + SHAPE)).astype(np.uint16)
              for _ in range(n)]
    names = [f"Q{k:02d}.dng" for k in range(n)]
    lookup = dict(zip(names, frames))
    monkeypatch.setattr(cal.bu, "load_rggb_planes_dn", lambda p: (lookup[str(p)], "RGGB"))
    monkeypatch.setattr(cal.meta, "raw_metadata", lambda p: pd.Series(dict(iso=64, exposure_s=0.1)))
    stats = cal.dark_frame_statistics(names)
    table = cal.black_and_read_noise(stats).set_index("channel")
    expected_se = np.sqrt(offset_sd ** 2 + 2.0 ** 2 / np.prod(SHAPE)) / np.sqrt(n)
    true_mean = np.mean([f.astype(float).mean() for f in frames])      # what the frames hold
    for c in table.index:
        assert table.loc[c, "black_se_dn"] == pytest.approx(expected_se, rel=0.6)
        assert abs(table.loc[c, "black_dn"] - 527.37) < 4 * table.loc[c, "black_se_dn"]
    assert table["black_dn"].mean() == pytest.approx(true_mean, abs=1e-6)
    assert not np.allclose(table["black_dn"] * n, np.round(table["black_dn"] * n))   # off the 1/N grid


def test_shading_map_recovers_a_known_vignette_and_expands_back():
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    r2 = ((yy - SHAPE[0] / 2) / SHAPE[0]) ** 2 + ((xx - SHAPE[1] / 2) / SHAPE[1]) ** 2
    vignette = np.stack([1 - k * r2 for k in (0.8, 1.0, 1.0, 1.3)]).astype(np.float32)
    flat = vignette * (1 + np.random.default_rng(1).normal(0, 0.01, vignette.shape)).astype(np.float32)
    maps = cal.shading_maps(flat, factor=4, smooth_sigma=1.0)
    full = cal.expand_shading(maps, SHAPE)
    inner = (slice(None), slice(6, -6), slice(6, -6))
    np.testing.assert_allclose(full[inner], (vignette / vignette[:, 30:31, 40:41])[inner], atol=0.02)
    region = cal.expand_shading(maps, SHAPE, origin=(10, 20), shape=(5, 7))
    np.testing.assert_array_equal(region, full[:, 10:15, 20:27])


def test_flat_defects_finds_a_dead_and_a_bright_pixel():
    flat = np.ones((4,) + SHAPE, np.float32)
    flat[1, 30, 30], flat[3, 5, 6] = 0.1, 1.9
    d = cal.flat_defects(flat)
    assert sorted(zip(d.plane, d.row, d.col, d.kind)) == [(1, 30, 30, "dead"), (3, 5, 6, "bright")]


def test_white_balance_and_color_matrix_tables():
    g, sd, n = cal.white_balance_gains("cloudy")
    t = pd.read_csv(cal.WB_TABLE)
    assert n == 7 and g[1] == 1.0
    assert g[0] == pytest.approx(t[t["round"].str.startswith("cloudy")]["gR"].mean())
    M, Msd, m = cal.color_matrix("cloudy")
    assert m == 7 and M.shape == (3, 3) and Msd.max() < 0.2
    for lighting in cal.LIGHTING_ROUNDS:
        cal.white_balance_gains(lighting), cal.color_matrix(lighting)


def test_camera_to_srgb_matches_colour_science_applied_step_by_step():
    """Known-good: the folded matrix equals colour-science on M @ rgb, Bradford D50 -> D65."""
    M, _, _ = cal.color_matrix("led")
    A = cal.camera_to_srgb(M)
    rgb = np.random.default_rng(2).random((50, 3))
    _, _, illuminant = wb.load_reference()
    expected = colour.XYZ_to_sRGB(rgb @ M.T, illuminant=illuminant, chromatic_adaptation_transform="Bradford",
                                  apply_cctf_encoding=False)
    np.testing.assert_allclose(rgb @ A.T, expected, atol=1e-10)


def test_local_defects_shifts_to_region_coordinates():
    c = {"defects": pd.DataFrame({"plane": [0, 1, 2], "row": [5, 50, 12], "col": [5, 50, 30], "kind": "hot"})}
    d = cal.local_defects(c, origin=(10, 20), shape=(10, 20))
    assert list(zip(d.plane, d.row, d.col)) == [(2, 2, 10)]


def test_black_levels_pick_the_nearest_iso_or_the_default():
    dark = pd.DataFrame({"iso": [64] * 4 + [2000] * 4, "channel": list(bu.RGGB_PLANES) * 2,
                         "black_dn": [1, 2, 3, 4, 5, 6, 7, 8]})
    b, src = cal.black_levels({"dark": dark}, 1600, 527.45)
    assert list(b) == [5, 6, 7, 8] and "2000" in src
    b, src = cal.black_levels({}, 1600, 527.45)
    assert list(b) == [527.45] * 4


def test_noise_model_from_burst_recovers_a_and_b():
    """Poisson-Gaussian frames with known a, b: the leave-one-out fit gets both within a few %."""
    rng = np.random.default_rng(3)
    a, b, n = 2.2e-3, 3e-5, 16
    scene = rng.uniform(0.02, 0.85, (4, 120, 160))
    frames = rng.poisson(scene / a, size=(n,) + scene.shape) * a + rng.normal(0, np.sqrt(b), (n,) + scene.shape)
    loo = (frames.sum(0) - frames[0]) / (n - 1)
    fit = bu.noise_model_from_burst(frames[0], loo, n)
    assert fit["a"] == pytest.approx(a, rel=0.03)
    assert fit["b"] == pytest.approx(b, rel=0.15)


def test_read_noise_se_comes_from_frame_to_frame_spread(monkeypatch):
    """Read noise that alternates 3.0 / 3.3 DN between frames: read^2 is the mean of the two
    variances and SE(read) = sd_k(sigma_k^2) / sqrt(N) / (2 read) (analytic, 0.045 DN); steady
    noise gives a far smaller SE."""
    rng = np.random.default_rng(9)
    n = 12
    sig = np.array([3.0, 3.3] * (n // 2))
    frames = [np.round(527.5 + rng.normal(0, s, (4,) + SHAPE)).astype(np.uint16) for s in sig]
    names = [f"V{k:02d}.dng" for k in range(n)]
    lookup = dict(zip(names, frames))
    monkeypatch.setattr(cal.bu, "load_rggb_planes_dn", lambda p: (lookup[str(p)], "RGGB"))
    monkeypatch.setattr(cal.meta, "raw_metadata", lambda p: pd.Series(dict(iso=200, exposure_s=0.1)))
    table = cal.black_and_read_noise(cal.dark_frame_statistics(names))
    read = np.sqrt(np.mean(sig ** 2) + 1 / 12)                       # + rounding to integer DN
    expected_se = np.std(sig ** 2, ddof=1) / np.sqrt(n) / (2 * read)
    np.testing.assert_allclose(table.read_dn, read, rtol=0.02)
    np.testing.assert_allclose(table.read_se_dn, expected_se, rtol=0.3)
    steady = cal.black_and_read_noise(cal.dark_frame_statistics(fake_dark_series(monkeypatch)))
    assert (steady.read_se_dn < 0.2 * expected_se).all()


def test_read_noise_floor_uses_only_the_same_iso():
    dark = pd.DataFrame({"iso": [200] * 4 + [2000] * 4, "channel": list(bu.RGGB_PLANES) * 2,
                         "read_dn": [2.0, 2.2, 2.2, 2.4, 3.6, 3.5, 3.5, 3.9], "read_se_dn": [0.01] * 8,
                         "n_frames": 12})
    span = 3567.55
    f = cal.read_noise_floor({"dark": dark}, 200, span)
    rms = np.sqrt(np.mean(np.array([2.0, 2.2, 2.2, 2.4]) ** 2))
    assert f["read_dn"] == pytest.approx(rms) and f["b"] == pytest.approx(rms ** 2 / span ** 2)
    assert f["b_sd"] == pytest.approx(2 * rms * (np.sqrt(np.sum((np.array([2.0, 2.2, 2.2, 2.4]) * 0.01) ** 2)) / (4 * rms)) / span ** 2)
    assert cal.read_noise_floor({"dark": dark}, 1000, span) is None      # no nearest-ISO substitute
    assert cal.read_noise_floor({}, 200, span) is None


def test_fixing_b_from_dark_frames_recovers_a_where_a_free_fit_cannot_resolve_b():
    """A lit scene (signal 0.2-0.85) and a small read noise: the free intercept is unresolved
    (its error exceeds it), while fixing b at the true value recovers a within 2%, and a b_sd
    widens a's error by (sum w^2 x / sum w^2 x^2) b_sd, as the formula says."""
    rng = np.random.default_rng(4)
    a, b, n = 2.0e-4, 3e-7, 20
    scene = rng.uniform(0.2, 0.85, (4, 150, 150))
    frames = rng.poisson(scene / a, size=(n,) + scene.shape) * a + rng.normal(0, np.sqrt(b), (n,) + scene.shape)
    loo = (frames.sum(0) - frames[0]) / (n - 1)
    free = bu.noise_model_from_burst(frames[0], loo, n)
    assert free["b_sd"] > b and not free["b_fixed"]
    fixed = bu.noise_model_from_burst(frames[0], loo, n, b_fixed=b)
    assert fixed["a"] == pytest.approx(a, rel=0.02) and fixed["b"] == b and fixed["b_fixed"]
    wide = bu.noise_model_from_burst(frames[0], loo, n, b_fixed=b, b_sd=1e-6)
    tb = wide["table"]
    w2 = tb["count"] / tb["variance"] ** 2
    lever = np.sum(w2 * tb["signal"]) / np.sum(w2 * tb["signal"] ** 2)
    assert wide["a_sd"] ** 2 == pytest.approx(fixed["a_sd"] ** 2 + (lever * 1e-6) ** 2, rel=1e-6)
    assert wide["cov_ab"] == pytest.approx(-lever * 1e-12)


# ---------------------------------------------------------------------------
# Regression: per-channel black level in the flat-field step (crashed on real data)
# ---------------------------------------------------------------------------

def test_center_mean_takes_one_channel_or_a_stack():
    x = np.arange(4 * 20 * 30, dtype=float).reshape(4, 20, 30)
    per = cal.center_mean(x)
    assert per.shape == (4,)
    assert per[2] == pytest.approx(cal.center_mean(x[2]))
    assert isinstance(cal.center_mean(x[0]), float)
    with pytest.raises(ValueError):
        cal.center_mean(np.zeros(5))


def test_flat_field_mean_with_a_per_channel_black_level(monkeypatch):
    """The real-data failure: a (4, 1, 1) black level from the dark frames. Each channel must lose
    its own black level; frames too dark or clipped must be skipped; the result is the vignette."""
    black = np.array([520.0, 528.0, 529.0, 535.0]).reshape(4, 1, 1)
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    vignette = 1 - 0.6 * (((yy - SHAPE[0] / 2) / SHAPE[0]) ** 2 + ((xx - SHAPE[1] / 2) / SHAPE[1]) ** 2)
    span = 4095.0 - black
    frames = {}
    for name, level in (("dark.dng", 0.05), ("good1.dng", 0.4), ("good2.dng", 0.6), ("clipped.dng", 1.4)):
        x = np.minimum(level * vignette[None] * np.array([0.7, 1.0, 1.0, 0.8]).reshape(4, 1, 1), 1.0)
        frames[name] = np.round(black + x * span).astype(np.uint16)
    monkeypatch.setattr(cal.bu, "load_rggb_planes_dn", lambda p: (frames[str(p)], "RGGB"))
    flat, used = cal.flat_field_mean(list(frames), black, 4095.0)
    assert used == ["good1.dng", "good2.dng"]
    assert flat.shape == (4,) + SHAPE
    np.testing.assert_allclose(flat, np.broadcast_to(vignette / cal.center_mean(vignette), flat.shape), atol=0.005)


def test_mosaic_to_rggb_planes_refuses_a_per_channel_black_level():
    """The root cause: one black level per channel applied to an un-split mosaic broadcasts it."""
    m = np.full((8, 8), 600, np.uint16)
    with pytest.raises(ValueError, match="ONE black level"):
        bu.mosaic_to_rggb_planes(m, "RGGB", np.array([527.0, 528.0, 528.0, 527.0]).reshape(4, 1, 1), 4095)
    assert bu.mosaic_to_rggb_planes(m, "RGGB", 527.45, 4095).shape == (4, 4, 4)


def test_shading_maps_refuses_planes_smaller_than_a_block():
    with pytest.raises(ValueError, match="shading block"):
        cal.shading_maps(np.ones((4, 1, 1), np.float32))


# ---------------------------------------------------------------------------
# Hot vs. warm, and the defects of the right ISO
# ---------------------------------------------------------------------------

def test_hot_needs_to_be_visible_in_one_frame_otherwise_warm(monkeypatch):
    """Read noise 3 DN, FPN 0.8 DN, 12 frames: a 12-frame mean has a spread of ~1.2 DN, so the
    statistical test alone flags anything above ~7 DN. A pixel 9 DN up passes it but would be 3 sd
    in one frame (below 5 x 3 = 15 DN): warm. A pixel 60 DN up is hot. This is the real-data
    situation (median excess 10 DN at ISO 2000, read noise 3.5-3.9 DN)."""
    names = fake_dark_series(monkeypatch, hot=[(0, 10, 10, 60.0), (1, 20, 20, 9.0)])
    found = cal.hot_pixels(cal.dark_frame_statistics(names)).set_index(["plane", "row", "col"])
    assert found.loc[(0, 10, 10), "kind"] == "hot"
    assert found.loc[(1, 20, 20), "kind"] == "warm"
    assert found.loc[(0, 10, 10), "z_frame"] > cal.HOT_VISIBLE > found.loc[(1, 20, 20), "z_frame"]


def test_local_defects_uses_the_nearest_iso_and_never_warm_pixels():
    d = pd.DataFrame({"plane": [0, 0, 1, 2, 3], "row": [1, 2, 3, 4, 5], "col": [1, 2, 3, 4, 5],
                      "kind": ["hot", "hot", "warm", "dead", "hot"], "iso": [64, 2000, 2000, np.nan, 2000]})
    near_2000 = cal.local_defects({"defects": d}, (0, 0), (10, 10), iso=1600)
    assert sorted(zip(near_2000.plane, near_2000.row)) == [(0, 2), (2, 4), (3, 5)]     # 2000 + flat, no warm
    near_64 = cal.local_defects({"defects": d}, (0, 0), (10, 10), iso=80)
    assert sorted(zip(near_64.plane, near_64.row)) == [(0, 1), (2, 4)]                   # 64 + flat
    everything = cal.local_defects({"defects": d}, (0, 0), (10, 10))
    assert len(everything) == 4                                                          # all corrected kinds


def test_read_noise_uncertainty_matches_monte_carlo_with_covariance():
    """Known-good: draw (a, b) from the fit's covariance, compute r = sqrt(b) / a for each draw;
    the propagated sd (P1's formula, covariance included) must match the draws' sd, and dropping
    the covariance (the earlier Part B line) must not, for strongly anti-correlated a and b."""
    fit = {"a": 1.2e-3, "b": 4.0e-5, "a_sd": 2e-5, "b_sd": 2e-6}
    fit["cov_ab"] = -0.8 * fit["a_sd"] * fit["b_sd"]
    K, K_sd, r, r_sd = bu.electrons_from_model(fit, 3567.55)
    assert K == pytest.approx(1.2e-3 * 3567.55) and r == pytest.approx(np.sqrt(4e-5) / 1.2e-3)
    cov = [[fit["a_sd"] ** 2, fit["cov_ab"]], [fit["cov_ab"], fit["b_sd"] ** 2]]
    a, b = np.random.default_rng(10).multivariate_normal([fit["a"], fit["b"]], cov, 400_000).T
    mc = np.std(np.sqrt(b) / a)
    assert r_sd == pytest.approx(mc, rel=0.03)
    no_cov = r * np.hypot(fit["b_sd"] / (2 * fit["b"]), fit["a_sd"] / fit["a"])
    assert abs(no_cov - mc) / mc > 0.15
    assert np.isnan(bu.electrons_from_model(dict(fit, b=-1e-7), 3567.55)[2])


def test_shading_figure_draws_every_map_the_same_size(tmp_path, monkeypatch):
    """Regression: color bars attached to the B and B/G axes shrank those two maps. With their own
    axes, all six maps are the same size and each bar is as tall as its maps."""
    kept = []
    monkeypatch.setattr(ifig.plt, "close", lambda fig: kept.append(fig))
    yy, xx = np.mgrid[0:30, 0:40]
    maps = np.stack([1 - 0.7 * (((yy - 15) / 30) ** 2 + ((xx - 20) / 40) ** 2) * 4 for _ in range(4)]).astype(np.float32)
    ifig.shading_figure(maps, tmp_path / "s.png", "test")
    assert (tmp_path / "s.png").exists()
    images = [ax for ax in kept[0].axes if ax.images]
    bars = [ax for ax in kept[0].axes if not ax.images]
    sizes = {(round(ax.get_position().width, 4), round(ax.get_position().height, 4)) for ax in images}
    assert len(images) == 6 and len(sizes) == 1
    for bar in bars:
        assert bar.get_position().height == pytest.approx(images[0].get_position().height, abs=1e-6)
