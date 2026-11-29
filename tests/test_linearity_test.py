"""Tests for linearity_test.py.  Run: uv run pytest tests -q

The numerics are checked on synthetic data with a known answer. The file-reading path
is checked by swapping in fake raw frames (same trick as test_burst.py), so no DNGs
are needed.
"""
import types
import warnings

import numpy as np
import pandas as pd
import pytest

import linearity_test as lt

SPAN = 4095 - 528
EXPOSURES = 2.0 ** np.arange(-12, -2)          # 1/4096 s ... 1/8 s, doubling
RATE = 0.9 / EXPOSURES.max()                   # top exposure lands at 0.9 of saturation


def curve(s, t=EXPOSURES, black=528.0):
    return dict(green=0, patch=0, t=np.asarray(t), s=np.asarray(s), excluded=np.array([]),
                spread=np.full(len(t), np.nan), black_dn=black, saturation_dn=4095.0)


def test_perfect_line_has_unit_exponent_and_zero_intercept():
    f = lt.fit_linearity(EXPOSURES, RATE * EXPOSURES)
    assert f["exponent"] == pytest.approx(1.0, abs=1e-9)
    assert f["intercept"] == pytest.approx(0.0, abs=1e-9)
    assert f["max_resid"] < 1e-9


def test_wrong_black_level_shows_up_as_intercept_in_dn():
    # File declares black B = 528 but the true black is 20 DN higher: signal is too low by 20/span.
    s = RATE * EXPOSURES - 20 / SPAN
    row = lt.analyze_curves([curve(s)], n_boot=200).iloc[0]
    assert row["intercept_dn"] == pytest.approx(-20.0, abs=0.01)
    assert row["black_est_dn"] == pytest.approx(528 - 20, abs=0.01)
    assert row["verdict"].startswith("LINEAR WITH OFFSET")      # not blamed on a tone curve


def test_gamma_tone_curve_is_flagged_not_linear():
    s = (RATE * EXPOSURES) ** (1 / 2.2)
    f = lt.fit_linearity(EXPOSURES, s)
    assert f["exponent"] == pytest.approx(1 / 2.2, abs=1e-6)
    row = lt.analyze_curves([curve(s)], n_boot=200).iloc[0]
    assert row["verdict"].startswith("NOT LINEAR (curved)")


def test_linear_with_noise_passes_and_ci_contains_truth():
    rng = np.random.default_rng(1)
    s = RATE * EXPOSURES + rng.normal(0, 0.001, EXPOSURES.size)
    row = lt.analyze_curves([curve(s)], n_boot=500).iloc[0]
    assert row["verdict"] == "LINEAR"
    assert row["exponent_lo"] <= 1.0 <= row["exponent_hi"]


def test_too_few_points_is_reported_not_fitted():
    row = lt.analyze_curves([curve(RATE * EXPOSURES[:3], t=EXPOSURES[:3])]).iloc[0]
    assert row["verdict"].startswith("TOO FEW POINTS")


def test_clipped_exposures_are_excluded():
    rows = [dict(file=f"f{i}", exposure_s=t, iso=100, green=0, patch=0,
                 level=min(RATE * t * 1.5, 1.0), clip_frac=float(RATE * t * 1.5 >= 1),
                 black_dn=528.0, saturation_dn=4095.0) for i, t in enumerate(EXPOSURES)]
    c = lt.build_curves(pd.DataFrame(rows), max_level=0.9)[0]
    assert c["s"].max() <= 0.9
    assert len(c["excluded"]) >= 1


def test_patch_slices_stay_inside_and_center_patch_is_centered():
    sl = lt.patch_slices((200, 300), 64, 1)[0]
    assert (sl[0].start, sl[1].start) == (68, 118)
    for ys, xs in lt.patch_slices((200, 300), 64, 3):
        assert 0 <= ys.start and ys.stop <= 200 and 0 <= xs.start and xs.stop <= 300
    with pytest.raises(ValueError):
        lt.patch_slices((50, 50), 64, 1)


class FakeRaw:
    """Stands in for rawpy.imread(): a flat RGGB frame with a given mean signal."""
    def __init__(self, signal, shape=(300, 300), black=528, white=4095, seed=0):
        dn = black + signal * (4095 - black) + np.random.default_rng(seed).normal(0, 3, shape)
        self.color_desc = b"RGBG"
        self.raw_pattern = np.array([[0, 1], [3, 2]])
        self.raw_image_visible = np.clip(np.round(dn), 0, 4095).astype(np.uint16)
        self.black_level_per_channel = [black] * 4
        self.white_level = white

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_collect_levels_recovers_signal_from_fake_files(monkeypatch):
    signals = {f"f{i}.dng": 0.05 * 2 ** i for i in range(5)}      # 0.05 ... 0.8
    exposures = {n: 2.0 ** (i - 10) for i, n in enumerate(signals)}
    monkeypatch.setattr(lt.rawpy, "imread", lambda p: FakeRaw(signals[str(p).split("/")[-1]]))
    monkeypatch.setattr(lt, "raw_metadata", lambda p: pd.Series(dict(
        exposure_s=exposures[str(p).split("/")[-1]], iso=100, black_levels=[528] * 4)))
    lv = lt.collect_levels([f"/x/{n}" for n in signals], 4095, size=64, grid=2)
    assert len(lv) == 5 * 2 * 4                                     # files x greens x patches
    got = lv[(lv.green == 0) & (lv.patch == 0)].sort_values("exposure_s")["level"].to_numpy()
    assert got == pytest.approx(list(signals.values()), abs=0.005)
    curves = lt.build_curves(lv)
    res = lt.analyze_curves(curves, n_boot=200)
    assert (res["verdict"] == "LINEAR").all()


def test_small_offset_with_noise_is_not_called_a_tone_curve():
    rng = np.random.default_rng(2)
    s = RATE * EXPOSURES - 8 / SPAN + rng.normal(0, 0.0005, EXPOSURES.size)
    row = lt.analyze_curves([curve(s)], n_boot=300).iloc[0]
    assert not row["verdict"].startswith("NOT LINEAR")


def _levels(exposures, signal_fn, order):
    return pd.DataFrame([dict(file=f"f{i}", capture_s=float(o), exposure_s=t, iso=100, green=0,
                              patch=0, level=signal_fn(t, o), clip_frac=0.0, black_dn=528.0,
                              saturation_dn=4095.0, order=o, order_source="test")
                         for i, (t, o) in enumerate(zip(exposures, order))])


def test_capture_time_is_none_for_a_missing_file():
    assert lt.capture_time("/no/such/file.dng") is None


def test_relative_error_at_dim_points_is_reported_even_when_full_scale_residual_is_small():
    s = RATE * EXPOSURES
    s[2] *= 1.25                                    # 25% high at a dim point
    row = lt.analyze_curves([curve(s)], n_boot=100, min_dn=3.0).iloc[0]
    assert row["rel_resid_max"] > 0.15
    assert row["rel_resid_t"] == pytest.approx(EXPOSURES[2])
    assert row["max_resid"] < 0.05                  # small as a fraction of full scale


def test_drift_is_visible_in_responsivity_vs_capture_order(capsys):
    order = np.random.default_rng(3).permutation(EXPOSURES.size)       # shuffled sweep
    lv = _levels(EXPOSURES, lambda t, o: RATE * t * (1 + 0.04 * o / 10), order)
    curves = lt.build_curves(lv)
    res = lt.analyze_curves(curves, n_boot=100, min_dn=3.0)
    fr = lt.frame_ratios(lv, curves, res, min_dn=3.0)
    lt.drift_report(fr, min_points=5)
    out = capsys.readouterr().out
    import re
    rho = float(re.search(r"vs capture order : Spearman rho ([+-][0-9.]+)", out).group(1))
    assert rho > 0.9                                # drift injected along capture order
    assert "cannot be told apart" not in out        # shuffled, so drift is separable


def test_sorted_sweep_is_flagged_as_unable_to_separate_drift_from_exposure(capsys):
    lv = _levels(EXPOSURES, lambda t, o: RATE * t, np.arange(EXPOSURES.size))
    curves = lt.build_curves(lv)
    res = lt.analyze_curves(curves, n_boot=100, min_dn=3.0)
    lt.drift_report(lt.frame_ratios(lv, curves, res, min_dn=3.0), min_points=5)
    assert "cannot be told apart" in capsys.readouterr().out


@pytest.mark.parametrize("jitter", [0.0, 1e-15], ids=["exactly_constant", "float_roundoff_only"])
@pytest.mark.parametrize("shuffled", [False, True], ids=["sorted_sweep", "shuffled_sweep"])
def test_constant_responsivity_skips_the_ratio_correlations_without_a_warning(
        capsys, shuffled, jitter):
    # A perfectly linear, steady sweep gives responsivity 1.0 in every frame. A correlation
    # with a constant is undefined, so the ratio correlations must be skipped (not printed
    # as nan, and not raised as a SciPy ConstantInputWarning). The order-vs-exposure check
    # does not involve the ratio, so it must still run.
    order = (np.random.default_rng(3).permutation(EXPOSURES.size) if shuffled
             else np.arange(EXPOSURES.size))
    lv = _levels(EXPOSURES, lambda t, o: RATE * t * (1 + jitter * o), order)
    curves = lt.build_curves(lv)
    res = lt.analyze_curves(curves, n_boot=100, min_dn=3.0)
    fr = lt.frame_ratios(lv, curves, res, min_dn=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # any warning fails the test
        lt.drift_report(fr, min_points=5)
    out = capsys.readouterr().out
    assert "is identical in all" in out
    assert "vs capture order" not in out and "vs exposure time" not in out
    assert "nan" not in out.lower()
    assert ("cannot be told apart" in out) is (not shuffled)
