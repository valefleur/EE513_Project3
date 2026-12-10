"""Linearity test for a series of flat white raw frames shot at different shutter times.

Project 3, Track A. Run this first, before building a scene (see the proposal's
"first session" check).

Idea: with ISO, aperture and the light fixed, a linear raw file gives
    signal = k * exposure_time          (signal = (DN - black) / (saturation - black))
a straight line THROUGH THE ORIGIN until the sheet starts to clip. This script
checks that three ways and reports each with a bootstrap 95% confidence interval:

  1. intercept   fit signal = a*t + b. b is not zero if the black level is wrong.
                 b * span is a black-level correction in DN (estimated black = B + b*span).
  2. residuals   deviation of each point from the best line through the origin, as a
                 percent of the signal at the top of the fitted range.
  3. exponent    slope n of log(signal) vs log(t). n = 1 is linear. A tone curve or
                 gamma shows up as n != 1 (a 1/2.2 gamma would give n = 0.45).

Usage (from the repo root, next to my_library/):

    uv run python linearity_test.py images/linearity_test/
    uv run python linearity_test.py images/linearity_test/ --grid 3 --size 128

It also checks the light and the exposure times, because a bent line can come from the
lamp or the metadata rather than the file:
  4. repeat spread   disagreement between frames at the same shutter time, in DN, and
                     in % where the signal is large enough for a % to mean something.
                     It also shows whether the spread is lowest at whole multiples of
                     1/120 s, which points to mains ripple in the lamp.
  5. responsivity    each frame's signal / (k * exposure time) vs capture order and vs
                     exposure time. Light drift shows as a trend with capture order;
                     an exposure-time or processing error shows as a trend with exposure.
  6. dark-end check  the relative error (not % of full scale) at the dim points, which
                     the residual in item 2 hides.

analyze_curves(noise=...) (used by project3.py on the bracket) weights each exposure by its
expected noise (photon transfer model, point_sd) plus a fitted frame-to-frame scatter
(fit_scatter), and gives CIs by a parametric bootstrap (parametric_fit_ci). Without it the
fits are unweighted with CIs from resampling exposure levels, as Part 0 was run.

The folder should hold DNGs of a flat, evenly lit white sheet at doubling shutter
times, ISO locked. Repeat frames at the same shutter time are allowed and are used
to check for light flicker.

Builds on code from Project 2's my_library:
  image_metadata.get_image_paths, raw_metadata, assert_one_camera
  linear_light.green_plane_from_raw (black subtraction and normalization, from
      Prof. James McNames' EE 513 course material)
  camera_specs.IPHONE_16_PRO_MAX (measured saturation, declared black level)
and on psu_imaging.py, written by Professor James McNames, for the plot colors.
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import exifread
import pandas as pd
import rawpy
from scipy.optimize import brentq
from scipy.stats import chi2 as chi2_dist, spearmanr

import psu_imaging as psu   # Written by Professor James McNames
from my_library.camera_specs import IPHONE_16_PRO_MAX
from my_library.image_metadata import assert_one_camera, get_image_paths, raw_metadata, compare_noise_profile
from my_library.linear_light import green_plane_from_raw

STAT_KEYS = ("slope", "intercept", "exponent", "rms_resid", "max_resid", "line_resid")
STUDENTIZED = ("slope", "intercept", "exponent")   # parametric_fit_ci: bootstrap-t for these


# ---------------------------------------------------------------------------
# Reading the raw files
# ---------------------------------------------------------------------------

def patch_slices(shape, size, grid):
    """Slices of `grid` x `grid` size x size patches, centered on an even grid.

    grid=1 is the center patch (the same place green_patch() reads in
    photon_transfer_curve.py). Patches are clamped to stay inside the plane.
    """
    h, w = shape
    if size > min(h, w):
        raise ValueError(f"patch size {size} does not fit in a {h} x {w} plane")
    out = []
    for i in range(grid):
        for j in range(grid):
            cy, cx = int((i + 0.5) / grid * h), int((j + 0.5) / grid * w)
            top = int(np.clip(cy - size // 2, 0, h - size))
            left = int(np.clip(cx - size // 2, 0, w - size))
            out.append((slice(top, top + size), slice(left, left + size)))
    return out


def capture_time(path):
    """Capture time in seconds (EXIF DateTimeOriginal + SubSecTimeOriginal), or None."""
    try:
        with open(path, "rb") as f:
            tags = exifread.process_file(f, details=False)
        t = datetime.strptime(str(tags["EXIF DateTimeOriginal"]), "%Y:%m:%d %H:%M:%S").timestamp()
    except (OSError, KeyError, ValueError):
        return None
    sub = tags.get("EXIF SubSecTimeOriginal")
    if sub is not None:
        try:
            t += float("0." + str(sub).strip())
        except ValueError:
            pass
    return t


def collect_levels(paths, saturation, black_level=None, size=128, grid=1, clip_level=0.99):
    """One row per (file, green plane, patch): mean signal in [0, 1] (not clipped).

    The signal is (DN - black) / (saturation - black) from green_plane_from_raw with
    clip=False, so noise below black is kept and dark means are not biased upward.
    `clip_frac` is the fraction of the patch at or above `clip_level` (0.99, not 1.0:
    real files can top out a little below the declared saturation).
    """
    rows = []
    for p in paths:
        m = raw_metadata(p)
        if m["exposure_s"] is None or m["iso"] is None:
            raise SystemExit(f"{Path(p).name}: no ExposureTime or ISO in the metadata")
        if len(set(m["black_levels"])) != 1:
            raise SystemExit(f"{Path(p).name}: per-channel black levels differ: "
                             f"{m['black_levels']}")
        when = capture_time(p)
        with rawpy.imread(str(p)) as raw:
            for which in (0, 1):
                plane = green_plane_from_raw(raw, which, black_level=black_level,
                                             saturation=saturation, clip=False,
                                             verbose=False)
                black = (float(black_level) if black_level is not None else
                         float(m["black_levels"][0]))
                for k, (ys, xs) in enumerate(patch_slices(plane.shape, size, grid)):
                    patch = plane[ys, xs]
                    rows.append(dict(file=Path(p).name, capture_s=when, exposure_s=m["exposure_s"],
                                     iso=m["iso"], green=which, patch=k,
                                     level=float(patch.mean()),
                                     clip_frac=float((patch >= clip_level).mean()),
                                     black_dn=black, saturation_dn=float(saturation)))
    df = pd.DataFrame(rows)
    # Capture order: EXIF time if every file has one (and they differ), else file name.
    files = df.drop_duplicates("file")[["file", "capture_s"]]
    if files["capture_s"].notna().all() and files["capture_s"].nunique() > 1:
        key, source = ["capture_s", "file"], "EXIF capture time"
    else:
        key, source = ["file"], "file name (no usable EXIF capture time)"
    rank = {f: i for i, f in enumerate(files.sort_values(key)["file"])}
    df["order"] = df["file"].map(rank)
    df["order_source"] = source
    return df


# ---------------------------------------------------------------------------
# Numerics (no file access, so they can be tested with synthetic data)
# ---------------------------------------------------------------------------

def wls_line(x, y, w):
    """Weighted least-squares line y = slope x + intercept, weights w = 1 / sd^2.

    The math. Minimizing sum w (y - a x - b)^2 gives, with weighted means
    x_bar = sum w x / sum w and y_bar likewise and Sxx = sum w (x - x_bar)^2,
        a = sum w (x - x_bar)(y - y_bar) / Sxx,   b = y_bar - a x_bar,
    and, when sd is the true standard deviation of each y, var(a) = 1 / Sxx and
    var(b) = 1 / sum w + x_bar^2 / Sxx. With w = 1 this is ordinary least squares
    (np.polyfit).

    Returns
    -------
    (slope, intercept, var_slope, var_intercept) : floats.
    """
    x, y, w = (np.asarray(v, float) for v in (x, y, w))
    W = w.sum()
    xm, ym = (w * x).sum() / W, (w * y).sum() / W
    sxx = (w * (x - xm) ** 2).sum()
    a = (w * (x - xm) * (y - ym)).sum() / sxx
    return float(a), float(ym - a * xm), float(1 / sxx), float(1 / W + xm ** 2 / sxx)


def point_sd(s, span, n_pix, K, read_e, corr_sum=1.0, n_frames=1):
    """Standard deviation of a patch-mean signal (fraction of the span) from the noise model.

    The math. Per pixel, var(DN) = K DN + (K read_e)^2 + 1/12 (shot, read, quantization;
    K in DN per electron from the photon transfer curve). The mean of n_pix pixels whose
    noise is spatially correlated has variance var(DN) S / n_pix, S = corr_sum the share of
    variance that survives averaging (noise_measurement.correlation_sum; 1 if independent),
    and the mean of n_frames repeat frames divides it by n_frames. Divided by the span to
    match s. Temporal noise only: fixed-pattern noise is the same in every frame and scales
    with the signal, so it cannot bend the line.

    Returns
    -------
    array like s.
    """
    dn = np.clip(np.asarray(s, float) * span, 0, None)
    var = (K * dn + (K * read_e) ** 2 + 1 / 12) * corr_sum / (n_pix * np.asarray(n_frames, float))
    return np.sqrt(var) / span


def fit_linearity(t, s, loglog_min=0.01, sd=None):
    """Linearity statistics for signal s (0 at black, 1 at saturation) vs exposure t.

    slope, intercept   least squares s = slope * t + intercept (wls_line)
    slope0             least squares slope of the line THROUGH THE ORIGIN,
                       sum w t s / sum w t^2
    exponent           slope of log s vs log t, over points with s > loglog_min
                       (log of a tiny, noisy signal is biased, so those are skipped)
    rms_resid, max_resid
                       deviation from the best line THROUGH THE ORIGIN, as a fraction
                       of that line's value at the largest t used
    line_resid         the same for the best line WITH a free intercept. Small here but
                       large above means a straight line that misses the origin (wrong
                       black level); large in both means a curve (a tone curve).
    chi2_line          sum ((s - line) / sd)^2 for the free-intercept line (NaN without sd)
    slope_se, intercept_se, exponent_se
                       standard errors from wls_line, valid when sd is each point's true sd
                       (NaN without sd)

    Weights. Without `sd` every point counts equally (ordinary least squares). Exposures
    doubling in time make that a fit to the two or three longest exposures, with the
    intercept set by extrapolation. With `sd` (per-point standard deviation, e.g. point_sd
    plus fit_scatter) each point gets weight 1 / sd^2, and the log-log fit weight
    (s / sd)^2, since sd(log s) = sd / s to first order.
    """
    t, s = np.asarray(t, float), np.asarray(s, float)
    w = np.ones_like(s) if sd is None else 1.0 / np.asarray(sd, float) ** 2
    slope, intercept, var_a, var_b = wls_line(t, s, w)
    slope0 = float((w * t * s).sum() / (w * t * t).sum())
    pred = slope0 * t
    resid = (s - pred) / pred.max()
    line = slope * t + intercept
    line_resid = float(np.max(np.abs(s - line)) / line.max())
    keep = s > loglog_min
    w_log = np.ones_like(s) if sd is None else w * s ** 2          # sd(log s) = sd / s
    exponent, var_n = ((wls_line(np.log(t[keep]), np.log(s[keep]), w_log[keep])[::2])
                       if keep.sum() >= 3 and np.unique(t[keep]).size >= 2 else (np.nan, np.nan))
    chi2 = float(((s - line) ** 2 * w).sum()) if sd is not None else np.nan
    se = (lambda v: float(np.sqrt(v)) if sd is not None else np.nan)
    return dict(slope=float(slope), intercept=float(intercept), slope0=slope0, exponent=float(exponent),
                rms_resid=float(np.sqrt(np.mean(resid ** 2))),
                max_resid=float(np.max(np.abs(resid))), line_resid=line_resid, chi2_line=chi2,
                slope_se=se(var_a), intercept_se=se(var_b), exponent_se=se(var_n))


def fit_scatter(t, s, sd_noise, f_max=1.0):
    """Frame-to-frame scatter beyond the noise model, as a fraction f of the signal.

    The math. Light drift, flicker and exposure-time error change a whole frame by a factor,
    so they add a term proportional to the signal: sd_i^2 = sd_noise_i^2 + (f s_i)^2. f is
    chosen so the free-intercept line fits with chi^2 equal to its degrees of freedom
    (n - 2), the usual "intrinsic scatter" estimate; f = 0 if the noise model alone already
    explains the residuals. chi^2(f) falls as f grows, so the root is found by bisection
    (brentq). A curved response also raises f; the verdict, not f, says which it is.

    Parameters
    ----------
    t, s : exposures and signals.  sd_noise : point_sd for each point.
    f_max : float, upper end of the search (returned if even it is not enough).

    Returns
    -------
    float, f.
    """
    t, s, sd_noise = (np.asarray(v, float) for v in (t, s, sd_noise))
    dof = len(t) - 2
    if dof < 1:
        return 0.0

    def excess(f):
        sd = np.sqrt(sd_noise ** 2 + (f * s) ** 2)
        a, b, _, _ = wls_line(t, s, 1 / sd ** 2)
        return float((((s - a * t - b) / sd) ** 2).sum()) - dof

    if excess(0.0) <= 0:
        return 0.0
    if excess(f_max) > 0:
        return float(f_max)
    return float(brentq(excess, 0.0, f_max, xtol=1e-7))


def bootstrap_fit_ci(t, s, n_boot=2000, level=95, loglog_min=0.01, seed=0):
    """Percentile CI of every fit_linearity statistic, resampling the exposure levels.

    Each exposure level (the mean of its repeat frames) is one independent
    measurement, so the levels are what gets resampled, not pixels: pixels in one
    patch share the same shutter time and are not independent.
    Returns {stat: (lo, hi)}, or NaNs if there are too few distinct exposures.
    """
    t, s = np.asarray(t, float), np.asarray(s, float)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in STAT_KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, len(t), len(t))
        if np.unique(t[idx]).size < 3:
            continue
        f = fit_linearity(t[idx], s[idx], loglog_min)
        for k in STAT_KEYS:
            draws[k].append(f[k])
    a = (100 - level) / 2
    return {k: ((float(np.nanpercentile(v, a)), float(np.nanpercentile(v, 100 - a)))
                if len(v) >= 20 else (np.nan, np.nan)) for k, v in draws.items()}


def parametric_fit_ci(t, s, sd_noise, n_boot=2000, level=95, loglog_min=0.01, seed=0):
    """Percentile CI of every fit_linearity statistic by a parametric bootstrap.

    The math. Fit the weighted line (fit_scatter, then fit_linearity with
    sd = sqrt(sd_noise^2 + (f s)^2)). Each replicate draws new signals from that line,
    s* = a t + b + N(0, sd_noise^2 + (f m)^2) with m = a t + b, re-estimates f* and refits.
    The spread of each statistic over the replicates is its sampling distribution under the
    model. Slope, intercept and exponent use the bootstrap-t (studentized) interval:
    T* = (theta* - theta) / se*, with se* from each replicate's own f*, and the CI is
    (theta - T*_hi se, theta - T*_lo se). With 5-15 points f is uncertain by about
    1 / sqrt(2 (n - 2)) (25% at n = 10), and a plain percentile interval built on one f
    under-covers (87% for a nominal 95% in a test); the studentized one does not. The residual
    statistics have no standard error and use the percentile interval. Preferred over
    resampling exposure levels when there are only 5-15 of them with very unequal leverage
    (bootstrap_fit_ci), where a resample that drops the longest exposure changes the fit
    more than any noise would.

    Parameters
    ----------
    t, s : exposures and signals.  sd_noise : point_sd for each point.
    n_boot, level, loglog_min, seed : as bootstrap_fit_ci.

    Returns
    -------
    {stat: (lo, hi)} for STAT_KEYS.
    """
    t, s, sd_noise = (np.asarray(v, float) for v in (t, s, sd_noise))
    f0 = fit_scatter(t, s, sd_noise)
    fit = fit_linearity(t, s, loglog_min, np.sqrt(sd_noise ** 2 + (f0 * s) ** 2))
    m = fit["slope"] * t + fit["intercept"]
    sd_sim = np.sqrt(sd_noise ** 2 + (f0 * m) ** 2)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in STAT_KEYS}
    draws_se = {k: [] for k in STUDENTIZED}
    for _ in range(n_boot):
        s_b = m + rng.normal(0.0, sd_sim)
        f_b = fit_scatter(t, s_b, sd_noise)
        fb = fit_linearity(t, s_b, loglog_min, np.sqrt(sd_noise ** 2 + (f_b * s_b) ** 2))
        for k in STAT_KEYS:
            draws[k].append(fb[k])
        for k in STUDENTIZED:
            draws_se[k].append(fb[f"{k}_se"])
    a = (100 - level) / 2
    out = {}
    for k, v in draws.items():
        v = np.asarray(v, float)
        if k in STUDENTIZED:
            v = (v - fit[k]) / np.asarray(draws_se[k], float)
        if np.isfinite(v).sum() < 20:          # undefined in nearly every replicate (no exponent when dim)
            out[k] = (np.nan, np.nan)
        elif k in STUDENTIZED:
            lo, hi = np.nanpercentile(v, a), np.nanpercentile(v, 100 - a)
            out[k] = (float(fit[k] - hi * fit[f"{k}_se"]), float(fit[k] - lo * fit[f"{k}_se"]))
        else:
            out[k] = (float(np.nanpercentile(v, a)), float(np.nanpercentile(v, 100 - a)))
    return out


def bootstrap_patch_ci(values, n_boot=2000, level=95, seed=0):
    """Median of per-patch values with a percentile CI from resampling the patches."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 3:
        return float(np.median(v)) if v.size else np.nan, (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, v.size, (n_boot, v.size))], axis=1)
    a = (100 - level) / 2
    return float(np.median(v)), (float(np.percentile(meds, a)),
                                 float(np.percentile(meds, 100 - a)))


def build_curves(levels, max_level=0.9, max_clip_frac=1e-3):
    """Merge repeat frames and drop clipped exposures. One curve per (green, patch).

    An exposure level is unusable if its mean signal exceeds `max_level` or any of its
    frames has more than `max_clip_frac` of the patch at saturation. Returns a list of
    dicts holding the usable (t, s), the excluded exposures, and the repeat spread.
    """
    curves = []
    for (green, patch), g in levels.groupby(["green", "patch"]):
        by_t = g.groupby("exposure_s")
        tab = pd.DataFrame(dict(
            s=by_t["level"].mean(), n=by_t["level"].size(),
            spread=by_t["level"].std(ddof=1) / by_t["level"].mean(),
            clip=by_t["clip_frac"].max())).reset_index().sort_values("exposure_s")
        ok = (tab["s"] <= max_level) & (tab["clip"] <= max_clip_frac)
        curves.append(dict(green=int(green), patch=int(patch),
                           t=tab.loc[ok, "exposure_s"].to_numpy(),
                           s=tab.loc[ok, "s"].to_numpy(),
                           excluded=tab.loc[~ok, "exposure_s"].to_numpy(),
                           n_frames=tab.loc[ok, "n"].to_numpy(),
                           spread=tab.loc[ok, "spread"].to_numpy(),
                           black_dn=float(g["black_dn"].iloc[0]),
                           saturation_dn=float(g["saturation_dn"].iloc[0])))
    return curves


def analyze_curves(curves, n_boot=2000, loglog_min=0.01, tol_exp=0.02, tol_resid=0.01,
                   min_points=5, seed=0, min_dn=20.0, noise=None):
    """Fit every curve, attach CIs and a verdict. Returns a DataFrame, one row per curve.

    `intercept_dn` and `black_est_dn` convert the intercept to digital numbers:
    signal = (D - B)/span, so a wrong black level B shifts the line by (B' - B)/span.
    The verdict thresholds (tol_exp, tol_resid) are defaults to adjust, not standards.

    `noise`: None (unweighted fits, CIs by resampling exposure levels; Part 0 as run), or a
    dict with K (DN/e-), read_e (e-), corr_sum (S, default 1) and n_pix (pixels per patch,
    indexed by patch). Then each point has sd = point_sd, the fits are weighted with the
    frame-to-frame scatter from fit_scatter added, CIs come from parametric_fit_ci, and the
    row adds scatter_pct (100 f), chi2_noise / chi2_dof / chi2_p (the free line against the
    noise model alone: a small p means scatter beyond noise, e.g. drift).
    """
    rows = []
    for c in curves:
        row = dict(green=c["green"], patch=c["patch"], n_points=len(c["t"]),
                   n_excluded=len(c["excluded"]))
        if len(c["t"]) < min_points:
            row.update(verdict=f"TOO FEW POINTS ({len(c['t'])} < {min_points} usable)")
            rows.append(row)
            continue
        span = c["saturation_dn"] - c["black_dn"]
        if noise is None:
            f = fit_linearity(c["t"], c["s"], loglog_min)
            ci = bootstrap_fit_ci(c["t"], c["s"], n_boot, loglog_min=loglog_min, seed=seed)
        else:
            sd_n = point_sd(c["s"], span, noise["n_pix"][c["patch"]], noise["K"], noise["read_e"],
                            noise.get("corr_sum", 1.0), c.get("n_frames", 1))
            scatter = fit_scatter(c["t"], c["s"], sd_n)
            f = fit_linearity(c["t"], c["s"], loglog_min, np.sqrt(sd_n ** 2 + (scatter * c["s"]) ** 2))
            ci = parametric_fit_ci(c["t"], c["s"], sd_n, n_boot, loglog_min=loglog_min, seed=seed)
            chi2_noise = fit_linearity(c["t"], c["s"], loglog_min, sd_n)["chi2_line"]
            dof = len(c["t"]) - 2
            row.update(scatter_pct=100 * scatter, chi2_noise=chi2_noise, chi2_dof=dof,
                       chi2_p=float(chi2_dist.sf(chi2_noise, dof)))
        row.update(f)
        for k in STAT_KEYS:
            row[f"{k}_lo"], row[f"{k}_hi"] = ci[k]
        row["intercept_dn"] = f["intercept"] * span
        row["intercept_dn_lo"], row["intercept_dn_hi"] = (v * span for v in ci["intercept"])
        row["black_est_dn"] = c["black_dn"] + row["intercept_dn"]
        row["max_level_used"] = float(c["s"].max())
        # Relative error of each point from the through-origin line, dim points included
        # down to min_dn above black. The residual above is a % of full scale and hides these.
        k0 = f["slope0"]
        dim = c["s"] * span >= min_dn
        if dim.any():
            rel = (c["s"][dim] - k0 * c["t"][dim]) / (k0 * c["t"][dim])
            j = int(np.argmax(np.abs(rel)))
            row.update(rel_resid_max=float(rel[j]), rel_resid_t=float(c["t"][dim][j]),
                       rel_resid_dn=float(c["s"][dim][j] * span), rel_resid_n=int(dim.sum()))
        row["repeat_spread_max"] = (float(np.nanmax(c["spread"]))
                                    if np.isfinite(c["spread"]).any() else np.nan)
        off_origin = []
        if not np.isfinite(f["exponent"]) or abs(f["exponent"] - 1) > tol_exp:
            off_origin.append(f"exponent {f['exponent']:.3f} is not within {tol_exp} of 1")
        if f["max_resid"] > tol_resid:
            off_origin.append(f"max residual {100 * f['max_resid']:.2f}% from the "
                              f"through-origin line > {100 * tol_resid:g}%")
        if f["line_resid"] > tol_resid:
            row["verdict"] = (f"NOT LINEAR (curved): best straight line still misses by "
                              f"{100 * f['line_resid']:.2f}% > {100 * tol_resid:g}%")
        elif off_origin:
            row["verdict"] = (f"LINEAR WITH OFFSET: straight line that misses the origin by "
                              f"{row['intercept_dn']:+.1f} DN (black level); "
                              + "; ".join(off_origin))
        else:
            row["verdict"] = "LINEAR"
        row["intercept_nonzero"] = bool(ci["intercept"][0] > 0 or ci["intercept"][1] < 0)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def check_series(levels, min_dn=20.0):
    """Stop if ISO varies. Print the exposure table and what the repeat frames say.

    Spread is reported in DN, and in % of the signal above black only where that signal
    is at least `min_dn`: at a signal of a few DN, a percent is dominated by the black
    offset and quantization and says nothing about the light. `t_x120` is the exposure
    in units of 1/120 s (mains ripple period for 60 Hz mains).
    """
    if levels["iso"].nunique() != 1:
        raise SystemExit(f"ISO is not locked: {sorted(levels['iso'].unique())}")
    first = levels[(levels["green"] == 0) & (levels["patch"] == 0)]
    span = float(first["saturation_dn"].iloc[0] - first["black_dn"].iloc[0])
    g = first.groupby("exposure_s")["level"]
    tab = pd.DataFrame(dict(n_frames=g.size(), mean_signal=g.mean(),
                            spread_dn=g.std(ddof=1) * span)).reset_index()
    tab["signal_dn"] = tab["mean_signal"] * span
    tab["spread_pct"] = np.where(tab["signal_dn"] >= min_dn,
                                 100 * tab["spread_dn"] / tab["signal_dn"], np.nan)
    tab["t_x120"] = tab["exposure_s"] * 120
    tab["ripple_phase"] = (tab["t_x120"] - tab["t_x120"].round()).abs()
    tab["ratio_to_prev"] = tab["exposure_s"] / tab["exposure_s"].shift()
    print(f"\nISO {int(levels['iso'].iloc[0])}, {first['file'].nunique()} files, "
          f"{len(tab)} distinct shutter times (center patch, first green). "
          f"Capture order from {levels['order_source'].iloc[0]}.")
    cols = ["exposure_s", "n_frames", "signal_dn", "spread_dn", "spread_pct", "t_x120",
            "ratio_to_prev"]
    print(tab[cols].to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    print(f"(spread_pct is blank where the signal is under {min_dn:g} DN above black)")
    rep = tab[(tab["n_frames"] >= 2) & tab["spread_pct"].notna()]
    if rep.empty:
        print("\nNo repeated shutter times with enough signal, so flicker cannot be checked.")
        return tab
    w = rep.loc[rep["spread_pct"].idxmax()]
    print(f"\nRepeat-frame spread (signal >= {min_dn:g} DN): max {w['spread_pct']:.2f}% "
          f"({w['spread_dn']:.2f} DN) at {w['exposure_s']:.6g} s. "
          + ("Over 0.5%: the light or the capture is not steady."
             if w["spread_pct"] > 0.5 else "Small: no sign of flicker at these settings."))
    near, far = rep[rep["ripple_phase"] < 0.05], rep[rep["ripple_phase"] >= 0.15]
    if len(near) >= 2 and len(far) >= 2 and \
            far["spread_pct"].median() > 3 * near["spread_pct"].median():
        print(f"Median spread is {near['spread_pct'].median():.2f}% at whole multiples of "
              f"1/120 s but {far['spread_pct'].median():.2f}% elsewhere. That pattern "
              f"suggests mains ripple in the lamp (a heuristic, not a proof).")
    big = rep[rep["n_frames"] >= 4]
    if len(big) and (big["exposure_s"] * 120 > 10).any():
        b = big[big["exposure_s"] * 120 > 10]
        b = b.loc[b["spread_pct"].idxmax()]
        if b["spread_pct"] > 0.5:
            print(f"At {b['exposure_s']:.6g} s ({b['t_x120']:.0f} ripple cycles) ripple averages "
                  f"out, yet {int(b['n_frames'])} frames spread {b['spread_pct']:.2f}%. That "
                  f"is drift or movement, not flicker; see the responsivity-vs-order panel.")
    return tab


def frame_ratios(levels, curves, res, min_dn=20.0):
    """Responsivity of every usable frame: signal / (k * t), k = through-origin slope.

    1.0 everywhere means linear and steady. Only frames at least `min_dn` above black are
    kept, because the ratio of a tiny signal is mostly noise. First plane, patch 0 only.
    """
    rows = []
    for c, (_, r) in zip(curves, res.iterrows()):
        if c["patch"] != 0 or not np.isfinite(r.get("slope", np.nan)):
            continue
        k = float(r["slope0"]) if np.isfinite(r.get("slope0", np.nan)) else float(c["s"] @ c["t"] / (c["t"] @ c["t"]))
        span = c["saturation_dn"] - c["black_dn"]
        g = levels[(levels["green"] == c["green"]) & (levels["patch"] == 0)
                   & levels["exposure_s"].isin(c["t"]) & (levels["level"] * span >= min_dn)]
        rows.append(pd.DataFrame(dict(
            green=c["green"], file=g["file"], order=g["order"], exposure_s=g["exposure_s"],
            signal_dn=g["level"] * span, ratio=g["level"] / (k * g["exposure_s"]))))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def drift_report(fr, min_points=8):
    """Does responsivity trend with capture order (drift) or with exposure (metadata/processing)?"""
    d = fr[fr["green"] == 0] if len(fr) else fr
    if len(d) < min_points:
        print(f"\nFewer than {min_points} frames above the signal floor: drift check skipped.")
        return
    rho_ot = spearmanr(d["order"], d["exposure_s"]).statistic
    print("\n" + "-" * 78)
    ratio = d["ratio"].to_numpy()
    if np.ptp(ratio) <= 1e-9 * abs(ratio.mean()):
        # A correlation with a constant is undefined (SciPy returns NaN and warns), and
        # there is no trend to find, so say so instead of printing nan.
        print(f"Responsivity (signal / (k * exposure)) is identical in all {len(d)} frames "
              f"(spread under 1e-9 of the mean), so there is no trend with capture order "
              f"or exposure; those correlations are not computed.")
    else:
        ro = spearmanr(d["order"], ratio)
        rt = spearmanr(np.log(d["exposure_s"]), ratio)
        slope = np.polyfit(d["order"], ratio, 1)[0]
        change = 100 * slope * (d["order"].max() - d["order"].min()) / ratio.mean()
        print(f"Responsivity (signal / (k * exposure)) over {len(d)} frames: "
              f"scatter {100 * ratio.std(ddof=1) / ratio.mean():.2f}% (std)")
        print(f"  vs capture order : Spearman rho {ro.statistic:+.2f} (p = {ro.pvalue:.3g}), "
              f"fitted change over the session {change:+.2f}%")
        print(f"  vs exposure time : Spearman rho {rt.statistic:+.2f} (p = {rt.pvalue:.3g})")
    if abs(rho_ot) > 0.8:
        print(f"  Capture order and exposure time are strongly related here (rho "
              f"{rho_ot:+.2f}), so drift and an exposure-dependent error cannot be told "
              f"apart. Shoot the next sweep in shuffled order.")
    else:
        print(f"  Order and exposure are only weakly related (rho {rho_ot:+.2f}), so a trend "
              f"in one and not the other is informative.")


def print_report(res, black_dn, tol_exp, tol_resid):
    names = {0: "G1", 1: "G2"}
    print("\n" + "=" * 78)
    print("Linearity results (95% bootstrap CI over exposure levels)")
    print("=" * 78)
    for _, r in res.iterrows():
        tag = f"{names[r['green']]} patch {r['patch']}"
        if "slope" not in r or pd.isna(r.get("slope")):
            print(f"{tag}: {r['verdict']}")
            continue
        print(f"{tag}: {r['verdict']}")
        print(f"   points used {int(r['n_points'])} (excluded {int(r['n_excluded'])}), "
              f"top signal {r['max_level_used']:.3f}")
        print(f"   exponent   {r['exponent']:.4f}  [{r['exponent_lo']:.4f}, {r['exponent_hi']:.4f}]"
              f"   (1 = linear)")
        print(f"   intercept  {r['intercept_dn']:+.2f} DN  "
              f"[{r['intercept_dn_lo']:+.2f}, {r['intercept_dn_hi']:+.2f}]   "
              f"-> black level estimate {r['black_est_dn']:.1f} DN (used {black_dn:.1f})")
        print(f"   residual   through origin: rms {100 * r['rms_resid']:.2f}%, "
              f"max {100 * r['max_resid']:.2f}%;  free-intercept line: max "
              f"{100 * r['line_resid']:.2f}%  (of top-of-range signal)")
        if pd.notna(r.get("rel_resid_max")):
            print(f"   dim points : worst relative error {100 * r['rel_resid_max']:+.1f}% "
                  f"at {r['rel_resid_t']:.6g} s ({r['rel_resid_dn']:.0f} DN above black), "
                  f"over {int(r['rel_resid_n'])} points >= the signal floor")
    ok = res[res["verdict"] == "LINEAR"]
    off = res[res["verdict"].str.startswith("LINEAR WITH OFFSET")]
    fit = res[res["slope"].notna()] if "slope" in res else res.iloc[0:0]
    print("-" * 78)
    print(f"{len(ok)} of {len(res)} curves LINEAR, {len(off)} linear with a black-level "
          f"offset (exponent within {tol_exp} of 1, residuals <= {100 * tol_resid:g}%).")
    if len(fit) >= 3:
        for green, grp in fit.groupby("green"):
            med, (lo, hi) = bootstrap_patch_ci(grp["intercept_dn"])
            print(f"{names[green]} across {len(grp)} patches: median intercept "
                  f"{med:+.2f} DN [{lo:+.2f}, {hi:+.2f}] (CI over patches)")
    nz = fit[fit.get("intercept_nonzero", False) == True] if len(fit) else fit  # noqa: E712
    if len(nz):
        print(f"{len(nz)} curve(s) have an intercept CI that excludes 0: the black level "
              f"is probably off. Compare black_est_dn with your dark-frame mean, or pass "
              f"--black-level.")
    print("Nonlinearity at the dark end can also mean the sheet was not evenly lit or the "
          "light changed between frames; check the capture log before blaming the DNG.")


def plot_results(curves, res, out_path, show=False, fr=None, tab=None):
    import matplotlib.pyplot as plt
    colors = {0: psu.PSU_BLUE, 1: psu.PSU_WARM}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    ref_drawn = False
    for c, (_, r) in zip(curves, res.iterrows()):
        if len(c["t"]) == 0:
            continue
        col = colors[c["green"]]
        main = c["patch"] == 0
        alpha = 1.0 if main else 0.35
        lab = f"G{c['green'] + 1} patch {c['patch']}" if main else None
        axes[0, 0].plot(c["t"] * 1e3, c["s"], "o", color=col, alpha=alpha, ms=5, label=lab)
        if not np.isfinite(r.get("slope", np.nan)):
            continue
        tt = np.linspace(0, c["t"].max(), 50)
        if main:
            axes[0, 0].plot(tt * 1e3, r["slope"] * tt + r["intercept"], "-", color=col, lw=1.2)
            if not ref_drawn:
                axes[0, 0].plot(tt * 1e3, r["slope"] * tt, "--", color="k", lw=0.9,
                                label="through origin (same slope)")
        pred0 = c["s"] @ c["t"] / (c["t"] @ c["t"]) * c["t"]
        axes[0, 1].plot(c["s"], 100 * (c["s"] - pred0) / pred0.max(), "o-", color=col,
                        alpha=alpha, ms=4, lw=0.8)
        axes[0, 2].loglog(c["t"], c["s"], "o", color=col, alpha=alpha, ms=5)
        if main and not ref_drawn:
            axes[0, 2].loglog(c["t"], np.exp(np.log(c["s"][-1]) + (np.log(c["t"]) - np.log(c["t"][-1]))),
                              "k--", lw=0.9, label="slope 1 (linear)")
            ref_drawn = True
    axes[0, 0].set(xlabel="exposure time (ms)", ylabel="signal, 0 = black, 1 = saturation",
                   title="Signal vs. exposure (lines extended to t = 0)")
    axes[0, 0].set_xlim(left=0)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].axhline(0, color="k", lw=0.8)
    axes[0, 1].set(xlabel="signal", ylabel="residual (% of top-of-range signal)",
                   title="Residual from the best line through the origin")
    axes[0, 2].set(xlabel="exposure time (s)", ylabel="signal",
                   title="Log-log (slope 1 = linear)")
    axes[0, 2].legend(fontsize=8)

    ax_o, ax_t, ax_s = axes[1]
    if fr is not None and len(fr):
        d = fr[fr["green"] == 0]
        sc = ax_o.scatter(d["order"], d["ratio"], c=np.log10(d["exposure_s"]), cmap="viridis", s=22)
        fig.colorbar(sc, ax=ax_o, label="log10 exposure (s)")
        ax_t.semilogx(d["exposure_s"], d["ratio"], "o", color=psu.PSU_BLUE, ms=4)
    for ax in (ax_o, ax_t):
        ax.axhline(1, color="k", lw=0.8)
    ax_o.set(xlabel="capture order", ylabel="signal / (k * exposure)",
             title="Responsivity vs. capture order (trend = light drift)")
    ax_t.set(xlabel="exposure time (s)", ylabel="signal / (k * exposure)",
             title="Responsivity vs. exposure (trend = exposure/processing)")
    if tab is not None:
        rep = tab[tab["spread_pct"].notna() & (tab["n_frames"] >= 2)]
        near = rep["ripple_phase"] < 0.05
        ax_s.semilogx(rep.loc[near, "exposure_s"], rep.loc[near, "spread_pct"], "o",
                      color=psu.PSU_GREEN, label="whole multiple of 1/120 s")
        ax_s.semilogx(rep.loc[~near, "exposure_s"], rep.loc[~near, "spread_pct"], "o",
                      color=psu.PSU_WARM, label="other")
        ax_s.legend(fontsize=8)
    ax_s.set(xlabel="exposure time (s)", ylabel="repeat spread (% of signal)",
             title="Repeat-frame spread (mains ripple check)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="folder of raw files of a flat white sheet")
    ap.add_argument("--out", default="output/Project3/linearity", help="output folder")
    ap.add_argument("--size", type=int, default=128, help="patch size in green-plane pixels")
    ap.add_argument("--grid", type=int, default=1,
                    help="grid x grid patches per green plane (1 = center only)")
    ap.add_argument("--saturation", type=float, default=IPHONE_16_PRO_MAX.saturation_dn,
                    help="DN that maps to signal 1.0 (default: measured value in camera_specs)")
    ap.add_argument("--black-level", type=float, default=None,
                    help="DN to subtract (default: the level declared in each file)")
    ap.add_argument("--max-level", type=float, default=0.9,
                    help="drop exposures whose mean signal exceeds this")
    ap.add_argument("--max-clip-frac", type=float, default=1e-3,
                    help="drop exposures with more than this fraction of the patch clipped")
    ap.add_argument("--loglog-min", type=float, default=0.01,
                    help="ignore points below this signal in the log-log exponent fit")
    ap.add_argument("--min-dn", type=float, default=20.0,
                    help="signal floor (DN above black) for the % spread, dim-point, and "
                         "responsivity checks")
    ap.add_argument("--tol-exp", type=float, default=0.02)
    ap.add_argument("--tol-resid", type=float, default=0.01)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    paths = get_image_paths(args.folder)
    if len(paths) < 5:
        raise SystemExit(f"need at least 5 raw files, found {len(paths)} in {args.folder}")
    assert_one_camera(paths)


    # Compare noise profiles
    noise_profile = compare_noise_profile(paths[0])

    levels = collect_levels(paths, args.saturation, args.black_level, args.size, args.grid)
    tab = check_series(levels, args.min_dn)
    curves = build_curves(levels, args.max_level, args.max_clip_frac)
    res = analyze_curves(curves, args.n_boot, args.loglog_min, args.tol_exp, args.tol_resid,
                         seed=args.seed, min_dn=args.min_dn)
    print_report(res, float(levels["black_dn"].iloc[0]), args.tol_exp, args.tol_resid)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fr = frame_ratios(levels, curves, res, args.min_dn)
    drift_report(fr)
    levels.to_csv(out / "linearity_levels.csv", index=False)
    fr.to_csv(out / "linearity_responsivity.csv", index=False)
    res.to_csv(out / "linearity_fits.csv", index=False)
    plot_results(curves, res, out / "linearity.png", args.show, fr, tab)
    print(f"\nWrote {out / 'linearity.png'}, linearity_fits.csv, linearity_levels.csv and linearity_responsivity.csv")
    return res


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
