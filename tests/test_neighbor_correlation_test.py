"""Tests for neighbor_correlation_test.py.  Run: uv run pytest tests -q

The numerics use synthetic noise with a known correlation. The file path is exercised by
swapping in fake files (no DNGs needed), with one 'clean' set and one 'sharpened' set.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import convolve1d

import neighbor_correlation_test as nct
import my_library.noise_measurement as nm

SHAPE = (300, 300)


def noise(seed, kind="white", sigma=5.0, shape=SHAPE):
    n = np.random.default_rng(seed).normal(0, sigma, shape)
    if kind == "sharp":                        # high-pass boost: negative neighbor correlation
        k = np.array([-0.5, 2.0, -0.5])
    elif kind == "smooth":                     # blur: positive neighbor correlation
        k = np.array([0.25, 0.5, 0.25])
    else:
        return n
    return convolve1d(convolve1d(n, k, axis=0), k, axis=1)


def planes(seed, kind="white", signal=1000.0):
    return [signal + noise(seed * 10 + g, kind) for g in (0, 1)]


def reading(pa, pb, grid=3, size=64):
    df = nct.pair_correlations(pa, pb, size=size, grid=grid)
    return df, nct.summarize(df, n_boot=500)


def test_white_noise_gives_zero_correlation_inside_the_pure_noise_band():
    df, s = reading(planes(1), planes(2))
    for ax in "xy":
        assert abs(s[ax]["mean"]) < 3 * s[ax]["band"]
        assert s[ax]["lo"] <= 0 <= s[ax]["hi"]
        assert s[ax]["reading"].startswith("indistinguishable")


def test_sharpened_noise_is_negative_and_smoothed_noise_is_positive():
    _, sharp = reading(planes(1, "sharp"), planes(2, "sharp"))
    _, smooth = reading(planes(1, "smooth"), planes(2, "smooth"))
    for ax in "xy":
        assert sharp[ax]["hi"] < 0 and sharp[ax]["reading"].startswith("NEGATIVE")
        assert smooth[ax]["lo"] > 0 and smooth[ax]["reading"].startswith("POSITIVE")


def test_smooth_light_change_between_frames_does_not_look_like_smoothing():
    yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    pa = planes(1)
    pb = [p + 0.02 * (xx + yy) + 7.0 for p in planes(2)]       # a gradient plus an offset
    _, s = reading(pa, pb)
    for ax in "xy":
        assert abs(s[ax]["mean"]) < 3 * s[ax]["band"]


def test_center_autocorrelation_is_one_at_zero_lag_and_small_elsewhere_for_white_noise():
    ac = nct.center_autocorrelation(planes(1), planes(2), size=64, max_lag=2)
    assert ac.shape == (5, 5) and ac[2, 2] == pytest.approx(1.0)
    off = np.delete(ac.ravel(), 12)
    assert np.abs(off).max() < 0.12


def test_ci_is_nan_with_too_few_estimates():
    mean, (lo, hi) = nct.bootstrap_mean_ci([0.1, 0.2])
    assert mean == pytest.approx(0.15) and np.isnan(lo) and np.isnan(hi)
    assert nct.label_correlation(lo, hi) == "too few patches for a CI"


# ---- choosing the pair -----------------------------------------------------

def groups():
    rows = [(0.008, 2, 0.025), (0.025, 4, 0.077), (1 / 30, 4, 0.104), (0.05, 6, 0.156),
            (0.0777, 2, 0.50),                     # mid-signal but 9.3 cycles: not a whole multiple
            (1 / 6, 2, 0.53), (0.25, 6, 0.785), (0.0125, 1, 0.04)]
    t = pd.DataFrame(rows, columns=["exposure_s", "n", "signal_frac"])
    t["iso"] = 200
    t["cycles"] = t["exposure_s"] * 120
    t["phase"] = (t["cycles"] - t["cycles"].round()).abs()
    return t


def test_choose_group_wants_a_whole_multiple_of_1_120_s_near_mid_signal():
    row = nct.choose_group(groups())
    assert row["exposure_s"] == pytest.approx(1 / 6)       # not 0.0777 s (ripple), not 0.008 s (<2 cycles)


def test_choose_group_without_ripple_filter_takes_the_closest_signal():
    # require_ripple_free=False means NO ripple filter: 0.0777 s (9.3 cycles, not a whole
    # multiple) is allowed and wins because its signal (0.50) is closest to the target.
    # This is how --compare-folder runs by default, since daylight sets have no mains ripple.
    row = nct.choose_group(groups(), target_signal=0.5, require_ripple_free=False)
    assert row["exposure_s"] == pytest.approx(0.0777)
    # Same table with the filter ON rejects that row and picks the whole-multiple group.
    row = nct.choose_group(groups(), target_signal=0.5, require_ripple_free=True)
    assert row["exposure_s"] == pytest.approx(1 / 6)


def test_choose_group_can_match_a_target_signal():
    row = nct.choose_group(groups(), target_signal=0.15, require_ripple_free=True)
    assert row["exposure_s"] == pytest.approx(0.05)


def test_choose_group_forced_exposure_and_helpful_errors():
    assert nct.choose_group(groups(), exposure=0.25)["n"] == 6
    with pytest.raises(SystemExit):
        nct.choose_group(groups(), exposure=0.0125)         # only 1 frame
    with pytest.raises(SystemExit):
        nct.choose_group(groups(), min_signal=0.9)


def test_pick_pair_takes_the_two_frames_closest_in_time():
    f = pd.DataFrame(dict(file=list("abcd"), capture_s=[0.0, 100.0, 103.0, 500.0]))
    a, b, gap = nct.pick_pair(f)
    assert (a["file"], b["file"], gap) == ("b", "c", 3.0)


def test_pick_pair_falls_back_to_file_names_without_exif_times():
    f = pd.DataFrame(dict(file=["b", "a", "c"], capture_s=[np.nan] * 3))
    a, b, gap = nct.pick_pair(f)
    assert (a["file"], b["file"], gap) == ("a", "b", None)


# ---- whole script on fake folders -----------------------------------------

def fake_folder(monkeypatch, tmp_path, name, spec):
    """spec: list of (file, exposure_s, signal_frac, kind, capture_s)."""
    folder = tmp_path / name
    folder.mkdir()
    info = {f: s for f, *s in [(x[0], *x[1:]) for x in spec]}
    for f in info:
        (folder / f).touch()
    return folder, info


def test_main_reports_clean_new_set_and_sharpened_old_set(monkeypatch, tmp_path):
    new_spec = [("n0.dng", 1 / 6, 0.53, "white", 10.0), ("n1.dng", 1 / 6, 0.53, "white", 12.0),
                ("n2.dng", 0.05, 0.16, "white", 20.0), ("n3.dng", 0.05, 0.16, "white", 22.0)]
    old_spec = [("o0.dng", 0.125, 0.56, "sharp", 1.0), ("o1.dng", 0.125, 0.56, "sharp", 3.0),
                ("o2.dng", 0.1, 0.45, "sharp", 5.0), ("o3.dng", 0.1, 0.45, "sharp", 7.0)]
    new, new_info = fake_folder(monkeypatch, tmp_path, "new", new_spec)
    old, old_info = fake_folder(monkeypatch, tmp_path, "old", old_spec)
    info = {**new_info, **old_info}

    monkeypatch.setattr(nct, "get_image_paths", lambda folder: sorted(Path(folder).glob("*.dng")))
    monkeypatch.setattr(nct, "assert_one_camera", lambda paths: None)
    monkeypatch.setattr(nct, "raw_metadata", lambda p: pd.Series(dict(
        exposure_s=info[Path(p).name][0], iso=200 if Path(p).name[0] == "n" else 64,
        black_levels=[528] * 4, white_level=4095)))
    monkeypatch.setattr(nct, "green_patch", lambda p, size, which: (
        np.full((size, size), 528 + info[Path(p).name][1] * 3567.0), 528.0))
    monkeypatch.setattr(nct, "capture_time", lambda p: info[Path(p).name][3])
    monkeypatch.setattr(nct, "read_green_planes", lambda p: planes(
        int(Path(p).stem[1:]) + (0 if Path(p).name[0] == "n" else 50),
        info[Path(p).name][2], signal=1000.0))

    out = tmp_path / "out"
    res = nct.main([str(new), "--compare-folder", str(old), "--size", "64", "--grid", "3",
                    "--n-boot", "300", "--out", str(out), "--dark-folder", str(new)])
    main_r, cmp_r = res
    assert main_r["chosen"]["exposure_s"] == pytest.approx(1 / 6)
    assert cmp_r["chosen"]["exposure_s"] == pytest.approx(0.125)       # matched on signal
    assert main_r["summary"]["x"]["reading"].startswith("indistinguishable")
    assert cmp_r["summary"]["x"]["reading"].startswith("NEGATIVE")
    assert (out / "neighbor_correlation.png").exists()
    assert set(pd.read_csv(out / "neighbor_correlation_patches.csv")["folder"]) == {"main", "compare"}
    # White noise keeps all its variance under averaging (S = 1); the sharpened set keeps
    # 1 / (sum k^2)^2 of it for the 1-D kernel k = [-0.5, 2, -0.5] (sum h^2 = 4.5^2 in 2-D).
    assert main_r["sums_summary"]["S"][0] == pytest.approx(1.0, abs=0.06)
    assert cmp_r["sums_summary"]["S"][0] == pytest.approx(1 / 4.5 ** 2, abs=0.03)
    gain = pd.read_csv(out / "gain_corrected.csv").iloc[0]         # calibration/ has an ISO 200 row
    assert gain["K_true"] == pytest.approx(gain["K_ptc"] * gain["S"])
    assert set(pd.read_csv(out / "noise_sums_patches.csv")["folder"]) == {"main", "compare", "dark"}


# ---------------------------------------------------------------- variance that survives averaging

def sharpen(n, a):
    """Separable 3-tap sharpening that keeps the mean: k = [-a, 1 + 2a, -a], sum k = 1."""
    k = np.array([-a, 1 + 2 * a, -a])
    return convolve1d(convolve1d(n, k, axis=0, mode="wrap"), k, axis=1, mode="wrap")


def known_S(a):
    """S = 1 / sum h^2 for the 2-D kernel k x k."""
    return 1 / ((1 + 2 * a) ** 2 + 2 * a * a) ** 2


@pytest.mark.parametrize("a", [0.0, 0.04, 0.15])
def test_correlation_sum_and_binned_ratio_recover_one_over_sum_h_squared(a):
    d = sharpen(np.random.default_rng(31).normal(0, 3, (600, 600)), a)
    assert nm.correlation_sum(d, 2) == pytest.approx(known_S(a), abs=0.02)
    sizes = (4, 8, 16)
    r2 = [nm.binned_variance_ratio(d, n) for n in sizes]
    for n, v in zip(sizes, r2):                      # matches its closed form at every block size
        assert v == pytest.approx(nm.predicted_block_ratio(d, n) ** 2, abs=0.04)
    assert nm.extrapolate_block_ratio(sizes, r2) == pytest.approx(known_S(a), abs=0.04)


def test_per_pixel_ptc_overstates_gain_by_one_over_S_and_the_correction_recovers_it():
    """Poisson electrons, gain K, then sharpening (as delivered): var/mean of the pair difference
    gives K / S; times S gives K back (within 2%). Read noise filtered alike: read / sqrt(S)."""
    K, a, mean_e, read_e = 0.55, 0.08, 2000.0, 3.0
    rng = np.random.default_rng(32)
    frames = [sharpen(K * (rng.poisson(mean_e, (500, 500)) + rng.normal(0, read_e, (500, 500))), a)
              for _ in range(2)]
    d = frames[0] - frames[1]
    K_ptc = (np.var(d) / 2 - (K * read_e) ** 2 / known_S(a)) / (K * mean_e)
    assert K_ptc == pytest.approx(K / known_S(a), rel=0.02)
    S = nm.correlation_sum(d, 2)
    K_true, read_true = nm.corrected_gain_and_read(K_ptc, read_e * np.sqrt(known_S(a)), S)
    assert K_true == pytest.approx(K, rel=0.02)
    assert read_true == pytest.approx(read_e, rel=0.02)


def test_binned_ratio_is_unbiased_after_remove_plane_on_a_small_patch():
    """White noise in 64 x 64 patches, plane removed: 16 blocks at n = 16, where the plain
    variance reads about 19% low. With dof = 3 the mean over 200 patches is 1 at every n."""
    rng = np.random.default_rng(34)
    patches = [nct.remove_plane(rng.normal(0, 4, (64, 64))) for _ in range(200)]
    for n in (4, 8, 16):
        fixed = np.mean([nm.binned_variance_ratio(d, n, dof=3) for d in patches])
        plain = np.mean([nm.binned_variance_ratio(d, n) for d in patches])
        assert fixed == pytest.approx(1.0, abs=0.06)
    assert plain < 0.9                          # n = 16 without the correction


def test_cross_correlation_of_partly_shared_noise():
    rng = np.random.default_rng(33)
    x, y = rng.normal(size=(2, 400, 400))
    assert nm.cross_correlation(x, 0.3 * x + np.sqrt(1 - 0.09) * y) == pytest.approx(0.3, abs=0.01)
    assert nm.cross_correlation(x, y) == pytest.approx(0.0, abs=0.01)
