"""Neighbor-correlation test: has the DNG been sharpened or smoothed?

Project 3, Track A, "part 0" next to linearity_test.py. The linearity test is nearly
blind to spatial processing, because sharpening and denoising barely change the mean
of a flat patch. They do change the noise: independent pixel noise has zero correlation
between neighboring pixels, sharpening (a high-pass boost) makes it NEGATIVE, and
smoothing or denoising makes it POSITIVE.

Method (my_library.noise_measurement does the math):
  1. Take two frames of the same flat white sheet at the SAME shutter time. In their
     difference the scene and the fixed pattern cancel and only noise is left.
  2. Fit and subtract a plane from the difference (remove_plane). A smooth change in the
     light between the two frames is itself positively correlated and would mimic
     smoothing, so it has to come out first.
  3. neighbor_correlation gives the lag-1 correlation along rows (rho_x) and down
     columns (rho_y). Do this on several patches and both green planes, then report the
     mean with a bootstrap 95% CI over the patches, next to the +/- band that pure
     noise would give (1.96 / sqrt(number of pixel pairs)).
  4. How much of the per-pixel variance survives averaging: S = sum of the autocorrelation
     over all lags (correlation_sum), checked by binned block sums extrapolated in 1/n
     (binned_variance_ratio). A per-pixel PTC measures K_PTC = K sum h^2 = K / S, so
     K_true = K_PTC * S (calibration/noise_model.csv row at this ISO). --dark-folder gives
     S for the read noise. Also the G1-G2 noise correlation of the same Bayer blocks.

Which pair: for the primary folder, a group of frames at one shutter time that is
(a) a whole multiple of 1/120 s (within 0.05) and at least --min-cycles long, so mains
ripple from the lamp averages out, and (b) near mid-signal (--target-signal of the span
above black, default 0.5), where shot noise dominates. If a second folder is given
(for example the old, visibly sharpened Set A), the group whose mean signal is closest
to the primary pair's is used there, so both sets are compared at the same signal level.
That second folder is not filtered by ripple unless you ask (--compare-ripple-filter),
since it may not have been shot under a mains lamp.

Usage (from the repo root):

    uv run neighbor_correlation_test.py images/iPhone16/Lightroom/Project3/linearity/
    uv run neighbor_correlation_test.py <new folder> --compare-folder <old folder>
    uv run neighbor_correlation_test.py <new folder> --exposure 0.16667

Builds on Project 2's my_library: noise_measurement.neighbor_correlation,
remove_plane and autocorrelation (Prof. James McNames' EE 513 course material),
image_metadata, linear_light.green_plane_from_raw, and on linearity_test.patch_slices
and capture_time.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rawpy

import psu_imaging as psu   # Written by Professor James McNames
from linearity_test import capture_time, patch_slices
from my_library.image_metadata import (assert_one_camera, get_image_paths, green_patch,
                                       raw_metadata)
from my_library.linear_light import green_plane_from_raw
from my_library.calibration import load_calibration
from my_library.noise_measurement import (autocorrelation, binned_variance_ratio, correlation_sum,
                                          corrected_gain_and_read, cross_correlation,
                                          extrapolate_block_ratio, neighbor_correlation,
                                          remove_plane)

RIPPLE_PHASE_TOL = 0.05     # "a whole multiple of 1/120 s" means within this many cycles
SUM_MAX_LAG = 2             # correlation_sum: lags summed (the maps show ~0 beyond lag 1-2)
BLOCK_SIZES = (4, 8, 16)    # binned_variance_ratio block sides, for the 1/n extrapolation


# ---------------------------------------------------------------------------
# Choosing the pair (no raw decoding beyond a center-patch mean per file)
# ---------------------------------------------------------------------------

def file_table(folder, size=128):
    """One row per raw file: exposure, ISO, capture time, center-patch signal fraction.

    signal_frac is (mean DN - black) / (white - black) of the center patch of the first
    green plane. Exposure is rounded to 1 ns so equal EXIF times group exactly.
    """
    paths = get_image_paths(folder)
    assert_one_camera(paths)
    rows = []
    for p in paths:
        m = raw_metadata(p)
        if m["exposure_s"] is None or m["iso"] is None:
            raise SystemExit(f"{Path(p).name}: no ExposureTime or ISO in the metadata")
        black = float(m["black_levels"][0])
        span = float(m["white_level"]) - black
        patch, _ = green_patch(p, size, 0)
        rows.append(dict(path=Path(p), file=Path(p).name,
                         exposure_s=round(float(m["exposure_s"]), 9), iso=int(m["iso"]),
                         capture_s=capture_time(p),
                         signal_frac=float((patch.mean() - black) / span)))
    return pd.DataFrame(rows)


def group_table(files):
    """One row per shutter time: frame count, mean signal fraction, ripple phase."""
    g = files.groupby("exposure_s")
    tab = pd.DataFrame(dict(n=g.size(), signal_frac=g["signal_frac"].mean(),
                            iso=g["iso"].first())).reset_index()
    tab["cycles"] = tab["exposure_s"] * 120.0          # length in 1/120 s mains cycles
    tab["phase"] = (tab["cycles"] - tab["cycles"].round()).abs()
    return tab


def choose_group(groups, target_signal=0.5, require_ripple_free=True, min_cycles=2.0,
                 min_signal=0.1, max_signal=0.8, exposure=None):
    """Pick the shutter-time group to test. Returns one row of `groups`.

    Needs at least 2 frames. With `exposure` given, that group is used as is. Otherwise
    the candidates are groups with signal in [min_signal, max_signal]. If
    `require_ripple_free` is True, a candidate must also be within RIPPLE_PHASE_TOL of a
    whole multiple of 1/120 s and at least min_cycles long, so mains ripple averages out.
    If it is False there is no ripple filter at all (used for a folder that was not shot
    under a mains lamp). The candidate closest to target_signal wins.
    """
    pairs = groups[groups["n"] >= 2]
    if exposure is not None:
        hit = pairs[np.isclose(pairs["exposure_s"], exposure, rtol=0, atol=1e-6)]
        if hit.empty:
            raise SystemExit(f"no group of 2 or more frames at {exposure} s; groups with "
                             f"2+ frames: {sorted(pairs['exposure_s'])}")
        return hit.iloc[0]
    ok = (pairs["signal_frac"] >= min_signal) & (pairs["signal_frac"] <= max_signal)
    if require_ripple_free:
        ok &= (pairs["phase"] <= RIPPLE_PHASE_TOL) & (pairs["cycles"] >= min_cycles)
    cand = pairs[ok]
    if cand.empty:
        raise SystemExit("no shutter time with 2+ frames meets the criteria (signal "
                         f"{min_signal}-{max_signal} of span, "
                         + (f"whole multiple of 1/120 s, >= {min_cycles:g} cycles). "
                            if require_ripple_free else "no ripple filter). ")
                         + "Loosen --min-signal/--max-signal/--min-cycles, or pass --exposure.")
    return cand.iloc[(cand["signal_frac"] - target_signal).abs().argmin()]


def pick_pair(frames):
    """Two frames of one group, adjacent in capture time if EXIF times exist.

    Returns (row_a, row_b, gap_seconds or None). Taking the closest-in-time pair keeps
    light drift between the two frames as small as possible.
    """
    f = frames.sort_values(["capture_s", "file"] if frames["capture_s"].notna().all()
                           else ["file"]).reset_index(drop=True)
    if frames["capture_s"].notna().all():
        gaps = f["capture_s"].diff().iloc[1:]
        i = int(gaps.to_numpy().argmin())
        return f.iloc[i], f.iloc[i + 1], float(gaps.iloc[i])
    return f.iloc[0], f.iloc[1], None


# ---------------------------------------------------------------------------
# Numerics (planes in, numbers out; no file access)
# ---------------------------------------------------------------------------

def pair_correlations(planes_a, planes_b, size=128, grid=3):
    """Lag-1 noise correlation of the plane-removed difference, per green plane and patch.

    planes_a, planes_b : lists of 2-D arrays, one per green plane (same shapes).
    Returns a DataFrame with green, patch, rho_x, rho_y, n_pairs_x, n_pairs_y.
    """
    rows = []
    for g, (pa, pb) in enumerate(zip(planes_a, planes_b)):
        for k, (ys, xs) in enumerate(patch_slices(pa.shape, size, grid)):
            d = remove_plane(np.asarray(pa[ys, xs], float) - np.asarray(pb[ys, xs], float))
            rx, ry = neighbor_correlation(d)
            h, w = d.shape
            rows.append(dict(green=g, patch=k, rho_x=rx, rho_y=ry,
                             n_pairs_x=h * (w - 1), n_pairs_y=(h - 1) * w))
    return pd.DataFrame(rows)


def pair_noise_sums(planes_a, planes_b, size=128, grid=3, max_lag=SUM_MAX_LAG, sizes=BLOCK_SIZES):
    """How much of the per-pixel noise variance survives averaging, per green plane and patch.

    For each plane-removed difference patch: S = correlation_sum (lags up to max_lag), the
    measured binned ratios R^2(n) and their 1/n extrapolation S_binned (no assumption about
    the lag range). The two estimates of S should agree. Separately, per patch, the G1-G2
    correlation of the same Bayer blocks (planes_a/b hold G1 then G2, same shapes).

    Returns
    -------
    (sums, g12) : DataFrames. sums: green, patch, S, R2_<n> per block side, S_binned.
    g12: patch, rho_g1g2.
    """
    rows, diffs = [], []
    for g, (pa, pb) in enumerate(zip(planes_a, planes_b)):
        diffs.append([])
        for k, (ys, xs) in enumerate(patch_slices(pa.shape, size, grid)):
            d = remove_plane(np.asarray(pa[ys, xs], float) - np.asarray(pb[ys, xs], float))
            diffs[g].append(d)
            r2 = [binned_variance_ratio(d, n, dof=3) for n in sizes]     # 3: remove_plane
            rows.append(dict(green=g, patch=k, S=correlation_sum(d, max_lag),
                             **{f"R2_{n}": v for n, v in zip(sizes, r2)},
                             S_binned=extrapolate_block_ratio(sizes, r2)))
    g12 = [dict(patch=k, rho_g1g2=cross_correlation(d1, d2)) for k, (d1, d2) in enumerate(zip(*diffs[:2]))]
    return pd.DataFrame(rows), pd.DataFrame(g12)


def summarize_sums(sums, g12, n_boot=2000, seed=0):
    """Mean and bootstrap CI (over patches and greens) of S, S_binned and rho_g1g2."""
    out = {k: bootstrap_mean_ci(sums[k], n_boot, seed=seed) for k in ("S", "S_binned")}
    out["rho_g1g2"] = bootstrap_mean_ci(g12["rho_g1g2"], n_boot, seed=seed)
    return out


def print_sums(label, sums_summary):
    """One line per quantity, under 95 columns."""
    def ci(m, lo, hi):
        return f"{m:.3f}" + ("" if np.isnan(lo) else f" [{lo:.3f}, {hi:.3f}]")
    for key, text in (("S", f"sum of autocorrelation, lags <= {SUM_MAX_LAG}"),
                      ("S_binned", f"binned {'/'.join(map(str, BLOCK_SIZES))}, 1/n extrapolated"),
                      ("rho_g1g2", "G1-G2 correlation (same blocks)")):
        m, (lo, hi) = sums_summary[key]
        print(f"  {label} {key:<8} {ci(m, lo, hi):<24} {text}")


def center_autocorrelation(planes_a, planes_b, size=128, max_lag=2):
    """Autocorrelation (lags up to max_lag) of the plane-removed center-patch difference,
    averaged over the green planes. Shows whether correlation reaches beyond lag 1."""
    acs = []
    for pa, pb in zip(planes_a, planes_b):
        ys, xs = patch_slices(pa.shape, size, 1)[0]
        d = remove_plane(np.asarray(pa[ys, xs], float) - np.asarray(pb[ys, xs], float))
        acs.append(autocorrelation(d, max_lag))
    return np.mean(acs, axis=0)


def bootstrap_mean_ci(values, n_boot=2000, level=95, seed=0):
    """Mean and percentile CI, resampling the estimates (patches and greens)."""
    v = np.asarray(values, float)
    if v.size < 4:
        return float(v.mean()), (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(axis=1)
    a = (100 - level) / 2
    return float(v.mean()), (float(np.percentile(means, a)), float(np.percentile(means, 100 - a)))


def label_correlation(lo, hi):
    """Plain-language reading of a CI for rho. About 0 means no lag-1 spatial filtering."""
    if np.isnan(lo):
        return "too few patches for a CI"
    if lo > 0:
        return "POSITIVE: smoothing or denoising"
    if hi < 0:
        return "NEGATIVE: sharpening-like"
    return "indistinguishable from 0 at lag 1"


def summarize(df, n_boot=2000, seed=0):
    """Mean rho_x and rho_y with CI, the pure-noise band, and a reading of each."""
    out = {}
    for ax in ("x", "y"):
        mean, (lo, hi) = bootstrap_mean_ci(df[f"rho_{ax}"], n_boot, seed=seed)
        band = float(1.96 / np.sqrt(df[f"n_pairs_{ax}"].mean()))
        out[ax] = dict(mean=mean, lo=lo, hi=hi, band=band, reading=label_correlation(lo, hi))
    return out


# ---------------------------------------------------------------------------
# Reading the pair and running one folder
# ---------------------------------------------------------------------------

def read_green_planes(path):
    """Both green planes of a raw file, black-subtracted, not clipped (scale is
    irrelevant to a correlation coefficient)."""
    m = raw_metadata(path)
    with rawpy.imread(str(path)) as raw:
        return [green_plane_from_raw(raw, w, black_level=None,
                                     saturation=float(m["white_level"]), clip=False,
                                     verbose=False) for w in (0, 1)]


def run_folder(label, folder, args, target_signal, require_ripple_free, exposure):
    files = file_table(folder, args.size)
    if files["iso"].nunique() != 1:
        raise SystemExit(f"{label}: ISO is not locked: {sorted(files['iso'].unique())}")
    groups = group_table(files)
    chosen = choose_group(groups, target_signal, require_ripple_free, args.min_cycles,
                          args.min_signal, args.max_signal, exposure)
    frames = files[files["exposure_s"] == chosen["exposure_s"]]
    a, b, gap = pick_pair(frames)
    eps = a["signal_frac"] / b["signal_frac"] - 1.0
    pa, pb = read_green_planes(a["path"]), read_green_planes(b["path"])
    df = pair_correlations(pa, pb, args.size, args.grid)
    df.insert(0, "folder", label)
    summary = summarize(df, args.n_boot, args.seed)
    print(f"\n{'=' * 78}\n{label}: {folder}\n{'=' * 78}")
    print(f"ISO {int(chosen['iso'])}. Groups with 2+ frames (chosen marked *):")
    show = groups[groups["n"] >= 2].copy()
    show[" "] = np.where(show["exposure_s"] == chosen["exposure_s"], "*", "")
    print(show[["exposure_s", "n", "signal_frac", "cycles", "phase", " "]].to_string(
        index=False, float_format=lambda v: f"{v:.5g}"))
    print(f"\nPair: {a['file']} and {b['file']} at {chosen['exposure_s']:.6g} s "
          f"({chosen['cycles']:.1f} cycles of 1/120 s), signal {chosen['signal_frac']:.2f} "
          f"of span.\n  Captured "
          + (f"{gap:.1f} s apart" if gap is not None else "(no EXIF times; first two by name)")
          + f"; center-patch means differ by {100 * eps:+.2f}%.")
    print(f"  {len(df)} estimates ({df['patch'].nunique()} patches x {df['green'].nunique()} "
          f"green planes, {args.size} x {args.size} each), plane removed from the difference.")
    for ax, name in (("x", "along rows"), ("y", "down columns")):
        s = summary[ax]
        ci = "" if np.isnan(s["lo"]) else f" [{s['lo']:+.4f}, {s['hi']:+.4f}]"
        print(f"  rho_{ax} ({name}): {s['mean']:+.4f}{ci}   pure-noise band +/-{s['band']:.4f}"
              f"  ->  {s['reading']}")
    ac = center_autocorrelation(pa, pb, args.size)
    sums, g12 = pair_noise_sums(pa, pb, args.size, args.grid)
    sums.insert(0, "folder", label)
    sums_summary = summarize_sums(sums, g12, args.n_boot, args.seed)
    print("  Variance that survives averaging (S = 1: independent; S < 1: sharpened):")
    print_sums(label, sums_summary)
    return dict(label=label, folder=str(folder), chosen=chosen, files=(a["file"], b["file"]),
                gap=gap, eps=eps, df=df, summary=summary, ac=ac, sums=sums, g12=g12,
                sums_summary=sums_summary)


def run_dark(folder, args):
    """S of a dark pair (largest same-shutter group, two frames closest in time): how the read
    noise is filtered. Its own S, since read noise may not pass the filter shot noise does."""
    files = file_table(folder, args.size)
    groups = group_table(files)
    groups = groups[groups["n"] >= 2]
    if groups.empty:
        raise SystemExit(f"dark: no shutter time with 2+ frames in {folder}")
    t = groups.loc[groups["n"].idxmax(), "exposure_s"]
    a, b, _ = pick_pair(files[files["exposure_s"] == t])
    sums, g12 = pair_noise_sums(read_green_planes(a["path"]), read_green_planes(b["path"]),
                                args.size, args.grid)
    sums.insert(0, "folder", "dark")
    summary = summarize_sums(sums, g12, args.n_boot, args.seed)
    print(f"\n{'=' * 78}\ndark: {folder}\n{'=' * 78}")
    print(f"Pair: {a['file']} and {b['file']} at {t:.6g} s, ISO {int(files['iso'].iloc[0])}.")
    print_sums("dark", summary)
    return dict(label="dark", sums=sums, g12=g12, sums_summary=summary, iso=int(files["iso"].iloc[0]))


def report_gain(first, dark, cal):
    """K and read noise of the unfiltered signal from the calibration PTC row at the main ISO.

    corrected_gain_and_read with S from the flat pair (and the dark pair if given). The CI
    is the CI of S times K_PTC; K_PTC's own uncertainty (about 0.4% at ISO 200) is not added.
    Returns a dict, or None if calibration/ has no PTC row at this ISO.
    """
    iso = int(first["chosen"]["iso"])
    noise = cal.get("noise")
    if noise is None or not (noise["iso"] == iso).any():
        print(f"\nNo photon transfer row at ISO {iso} in calibration/: K_true not computed.")
        return None
    r = noise[noise["iso"] == iso].iloc[0]
    K, read = float(r["K_dn_per_e"]), float(r["read_e"])
    s, (s_lo, s_hi) = first["sums_summary"]["S"]
    s_dark = dark["sums_summary"]["S"][0] if dark is not None and dark["iso"] == iso else None
    K_true, read_true = corrected_gain_and_read(K, read, s, s_dark)
    print(f"\nISO {iso}, per-pixel PTC (as delivered): K = {K:.4f} DN/e-, read {read:.2f} e-.")
    print(f"Unfiltered (x S = {s:.3f}): K_true = {K_true:.4f} [{K * s_lo:.4f}, {K * s_hi:.4f}] "
          f"DN/e-, read {read_true:.2f} e-"
          + (" (dark pair S)" if s_dark is not None else " (S_dark = S assumed)") + ".")
    print("Use K_true only for physical counts (full well, photons). Per-pixel SNR, merge "
          "weights\nand thresholds stay on K_PTC ('noise-equivalent electrons').")
    return dict(iso=iso, K_ptc=K, read_ptc=read, S=s, S_lo=s_lo, S_hi=s_hi, S_dark=s_dark,
                K_true=K_true, K_true_lo=K * s_lo, K_true_hi=K * s_hi, read_true=read_true)


def plot_results(results, out_path, show=False):
    import matplotlib.pyplot as plt
    k = len(results)
    fig, axes = plt.subplots(1, 1 + k, figsize=(5 + 3.6 * k, 4.2),
                             gridspec_kw=dict(width_ratios=[1.5] + [1] * k))
    ax = axes[0]
    cols = [psu.PSU_BLUE, psu.PSU_WARM, psu.PSU_GREEN]
    for i, r in enumerate(results):
        for j, axis in enumerate(("x", "y")):
            s = r["summary"][axis]
            x = j + (i - (k - 1) / 2) * 0.25
            err = None if np.isnan(s["lo"]) else [[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]]
            ax.errorbar([x], [s["mean"]], yerr=err, fmt="o", color=cols[i % 3], capsize=4,
                        label=f"{r['label']} ({r['chosen']['exposure_s']:.4g} s, "
                              f"ISO {int(r['chosen']['iso'])})" if j == 0 else None)
    band = results[0]["summary"]["x"]["band"]
    ax.axhspan(-band, band, color="0.85", label="pure-noise band (one patch)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks([0, 1], ["rho_x (rows)", "rho_y (columns)"])
    ax.set(ylabel="lag-1 noise correlation",
           title="Neighbor correlation\n(negative = sharpening, positive = smoothing)")
    ax.legend(fontsize=7)
    for ax2, r in zip(axes[1:], results):
        lag = (r["ac"].shape[0] - 1) // 2
        im = ax2.imshow(r["ac"], cmap="RdBu_r", vmin=-0.3, vmax=0.3,
                        extent=(-lag - 0.5, lag + 0.5, lag + 0.5, -lag - 0.5))
        ax2.set(title=f"{r['label']}: autocorrelation\n(center patch, lag 0 = 1)",
                xlabel="shift along rows (samples)", ylabel="shift down columns (samples)")
        fig.colorbar(im, ax=ax2, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="folder of flat white raw files (several frames per shutter time)")
    ap.add_argument("--compare-folder", help="second folder (e.g. the old Set A), matched on signal level")
    ap.add_argument("--dark-folder", help="dark frames at the main folder's ISO (S of the read noise)")
    ap.add_argument("--cal-dir", help="calibration folder with noise_model.csv (default calibration/)")
    ap.add_argument("--exposure", type=float, help="force this shutter time (s) for the main folder")
    ap.add_argument("--compare-exposure", type=float, help="force this shutter time for --compare-folder")
    ap.add_argument("--target-signal", type=float, default=0.5,
                    help="preferred mean signal as a fraction of the span above black")
    ap.add_argument("--min-signal", type=float, default=0.1)
    ap.add_argument("--max-signal", type=float, default=0.8)
    ap.add_argument("--min-cycles", type=float, default=2.0,
                    help="shortest allowed exposure in 1/120 s cycles for the main folder")
    ap.add_argument("--no-ripple-filter", action="store_true",
                    help="do not require a whole multiple of 1/120 s for the main folder")
    ap.add_argument("--compare-ripple-filter", action="store_true",
                    help="also require a whole multiple of 1/120 s for --compare-folder")
    ap.add_argument("--size", type=int, default=128, help="patch size in green-plane pixels")
    ap.add_argument("--grid", type=int, default=3, help="grid x grid patches per green plane")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output/Project3/neighbor_correlation")
    ap.add_argument("--show", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.show:
        import matplotlib
        matplotlib.use("Agg")
    first = run_folder("main", args.folder, args, args.target_signal,
                       not args.no_ripple_filter, args.exposure)
    results = [first]
    if args.compare_folder:
        results.append(run_folder("compare", args.compare_folder, args,
                                  float(first["chosen"]["signal_frac"]),
                                  args.compare_ripple_filter, args.compare_exposure))
    dark = run_dark(args.dark_folder, args) if args.dark_folder else None
    gain = report_gain(first, dark, load_calibration(args.cal_dir))
    print("\n" + "-" * 78)
    print("Reading the result: about 0 means no lag-1 spatial filtering of the noise at "
          "this signal level; it does not rule out processing that acts on other scales "
          "or only at other signal levels. Different ISO and different light between "
          "the two folders also differ, so a difference is evidence, not proof, of "
          "different processing.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([r["df"] for r in results]).to_csv(out / "neighbor_correlation_patches.csv",
                                                index=False)
    pd.concat([r["sums"] for r in results + ([dark] if dark else [])]).to_csv(
        out / "noise_sums_patches.csv", index=False)
    if gain is not None:
        pd.DataFrame([gain]).to_csv(out / "gain_corrected.csv", index=False)
    plot_results(results, out / "neighbor_correlation.png", args.show)
    print(f"\nWrote to {out}:\n  neighbor_correlation.png, neighbor_correlation_patches.csv, "
          "noise_sums_patches.csv" + (", gain_corrected.csv" if gain is not None else ""))
    return results


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
