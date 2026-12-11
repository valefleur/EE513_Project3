"""EE 513 Project 3: a bracketed-exposure HDR pipeline (Track A, computational photography).

    uv run python project3.py                # every implemented step (the one command)
    uv run python project3.py --bracket      # only: load the bracket, clip levels, focus check
    uv run python project3.py --linearity    # only: linearity on the sill and flat white
    uv run python project3.py --crops        # only: where each crop is, to adjust them
    uv run python project3.py --align        # only: align the bracket (shifts, rotation)
    uv run python project3.py --merge        # align, then merge into the radiance map
    uv run python project3.py --noise        # dynamic range, and the merge vs. the reference burst
    uv run python project3.py --sample       # write the committed sample crops (sample/)
    uv run python project3.py --help         # all options

Layout follows EE513_Project1/project1.py and EE513_Project2/project2.py: defaults are named
constants at the top, and each step is a run_* function. PROJECT3_TRACKER.md tracks status and
DECISIONS.md the decisions and verification.

Steps:
    bracket    Load one bracket (--bracket-dir), sort it by EXIF exposure time, report the
               clip level and the largest values per frame and Bayer plane, summarize clipped
               and dim pixels per frame, plot the bracket (Prof. McNames' notebook A, part 2), and
               check focus
               on every frame over one fixed window (the ornament).
    linearity  Signal vs. exposure time on patches that never clip (the window sill on both
               sides of the branch, and the flat white), with linearity_test.py's fits.
    crops      Every crop outlined on the frame, and each crop at full resolution, to check and
               adjust the crop constants below.
    align      Shift of every frame relative to a reference frame, by chaining one-stop neighbors
               (critical path 5), with a phase-correlation cross-check and a rotation check.
    merge      Undo the shifts, rebuild the clip masks on the aligned frames, and merge into a
               color radiance map with its predicted noise (critical path 6).
    noise      Dynamic range of one frame and of the merge (SNR >= 1 and >= 10, 95% intervals),
               the share of the scene each can use, and the merge's measured noise against a
               many-frame tripod reference (critical path 7).
    sample     Write the crops in SAMPLE_CROPS (ornament zoom, sill right), every frame, as .npy
               files to commit (sample/), and a preview of exactly what they hold to output/
               (not committed). Only run when asked (--sample): a normal run never rewrites
               committed files.

[Assignment] = Professor James McNames, "Project 3: An Applied Imaging System," EE 513,
Portland State University, Fall 2026 (Canvas). HDR methods follow his Lecture 14 notebooks
(14_computational_photography_a.ipynb and _b.ipynb), credited function by function in
my_library/hdr.py and my_library/hdr_figures.py; the literature behind them (Debevec and Malik
1997, Reinhard et al. 2002, Burt and Adelson 1983, Mertens et al. 2007, Janesick 2007) is cited
there and in the README.
Written with help from Claude Opus 5.5 (Anthropic).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import linearity_test as lt   # Part 0
import my_library.burst as bu
import my_library.calibration as cal
import my_library.hdr as hdr
import my_library.hdr_figures as hfig
import my_library.image_metadata as meta
import my_library.latex_formatter as lf
import my_library.noise_measurement as nm
import my_library.report as report
import my_library.sample_data as sd
import psu_imaging as psu   # Prof. James McNames: sRGB transfer curve

DEFAULT_IMAGES = Path("images/iPhone16/Lightroom")
PROJECT3_IMAGES = DEFAULT_IMAGES / "Project3"
BRACKET_SET_NAMES = ["Bracket_at_Dusk_ISO10000", "Bracket_Dark_ISO200", "Bracket_Dark_ISO400",
                     "Bracket_Dark_ISO400_Handheld", "Bracket_Dark_ISO1000", "Bracket_Dark_ISO2000"]
DEFAULT_BRACKET = PROJECT3_IMAGES / "Reshoot_ISO200/Bracket1"   # Q3: ISO 200 has a PTC and dark frames
DEFAULT_OUTPUT = Path("output/project3")
SAMPLE_OUTPUT = Path("output/project3_sample")     # --data sample writes here unless --output is given
# Every input must come from the Project 1 camera (LensModel in the DNG).
EXPECTED_LENS = "iPhone 16 Pro Max back camera 6.765mm f/1.78"
# Fallback black level if calibration/ has no dark frames: Project 1's measured value (Q13).
BLACK_LEVEL_DN = 527.45
# Crops in full-frame sensor pixels (row, col, height, width), measured on the landscape image.
# The ornament crop from the To Do (738, 525, 1020 x 1020) extended up and left to take in the
# green bulb near where the ornament hangs (now probed at row 610, col 800; tracker Q17).
ORNAMENT_CROP = (560, 450, 1460, 1100)
ORNAMENT_ZOOM = (1150, 650, 500, 500)    # centre of the To Do's ornament crop, shown at full size
BULB_PROBES = [("bulb_340_506", 840, 825)]   # green bulb that should clip (tracker Q17)
# Linearity patches that never clip: two sill patches either side of the plant branch, and the
# flat white (moved from the To Do's 668, 3684, which read curved; tracker Q21).
LINEARITY_PATCHES = [("sill left", (2450, 2000, 118, 200)), ("sill right", (2500, 2250, 100, 150)),
                     ("flat white", (1170, 3160, 150, 115))]
def named_crops():
    """Every crop used by the steps, by name, in sensor pixels (row, col, height, width)."""
    crops = {"ornament": ORNAMENT_CROP, "ornament zoom": ORNAMENT_ZOOM}
    crops.update({name: rect for name, rect in LINEARITY_PATCHES})
    crops.update({f"probe {name}": (r - 16, c - 16, 34, 34) for name, r, c in BULB_PROBES})
    return crops


NEIGHBOR_RHO = -0.08     # Part 0: lag-1 noise correlation of these files (neighbor_correlation_test)
# Part 0, neighbor_correlation_test.py (fill in from its output; the defaults change nothing):
NOISE_CORR_SUM = 0.590     # S: share of per-pixel noise variance that survives averaging (about 0.7?)
G1G2_RHO = 0.212           # noise correlation of G1 and G2 in one Bayer block
LINEARITY_BOOT = 2000    # bootstrap resamples for the linearity CIs

TODO = """
    To Do:
    - Load one bracket of images from a single set
        - Start with "Bracket_Dark_ISO200" (Q3: Project 2 has its PTC and dark frames)
    - Find crop of ornament in Christmas tree
        - Patch starts at approx. row 738, col. 525 and is 1020x1020 pixels across the full sized landscape image
    - Find crop of flat white (does not exist in ISO1000 or ISO400 handheld sets)
        - Patch starts at approx. row 668 and col. 3684 and is 254 rows by 240 columns across the full sized landscape image
        - This varies a little depending on the set; might need to be hand tuned for each set
    - Find crop of white window sill to use in place of flat white
        - Patch starts at approx. r 2094, c 2298 and is 119 rows by 435 columns across the full sized landscape image with one plant branch cutting through it (use a patch on either side of the branch)
    - Measure linearity of the residual of signal vs. exposure time on a patch that never clips (e.g., white window sill)
        - Call out the exposure time where the residual is no longer linear
        - Is this set usable for this project? If not, what is the exposure time where it is no longer usable and what needs to change?
    - Align with project 2 alignment, Gaussian/Laplacian pyramids, and/or robust merge from 14_computational_photography_b.ipynb
        - Start with the pyramid "aligning, coarse to fine" approach
        - Ambition: Implement robust merge for handheld set
    - Plot some of the bracket like part 2 of 14_computational_photography_a.ipynb
    - Best single frame baseline, get dynamic range (SNR >= 1 and SNR >= 10) and noise
    - Mertens exposure fusion baseline, get noise and local contrast for comparison
        - Is this the best spot for a plot like part 5 of 14_computational_photography_a.ipynb?
    - Create sample data to commit to repo for others to test against
    - Radiance map
        - Make plot like part 3 of 14_computational_photography_a.ipynb
    - Global tone map
        - Make plot like part 4 of 14_computational_photography_a.ipynb
        - Start with Reinhard d = sE / (1 + sE), s * exp(mean(ln E)) = 0.18
        - Ambition: Implement Durand
    - Local tone map using
        - Start with Laplacian pyramids (band by band)
        - Pixel by pixel
        - Ambition: Weights
        - Make plot like part 6 of 14_computational_photography_a.ipynb
    - Measure outputs for comparison with baseline(s) and each other
        - Dynamic range (SNR >= 1 and SNR >= 10) in dB and stops
        - Noise of the outputs for comparison
        - Make plot like part 7 of 14_computational_photography_a.ipynb but just compare merged and fused; not window and room
    - Pull out crops of failures and/or fabrications
"""


def check_lens(paths, expected_lens):
    """Stop unless every file in `paths` is one camera and that camera is `expected_lens`.

    From Project 2 (project2.check_lens): meta.assert_one_camera (Prof. McNames' lens_id
    assertion) checks the series agrees with itself; the comparison with EXPECTED_LENS checks it
    is the camera Project 1 calibrated. expected_lens "any" skips the second check.
    """
    meta.assert_one_camera(paths)
    lens = meta.camera_identity(paths[0])["lens_model"]
    if expected_lens.lower() != "any" and lens != expected_lens:
        raise SystemExit(f"{report.rel(paths[0])} is {lens!r}, not the Project 1 camera {expected_lens!r}. "
                         "Use --expected-lens to override on purpose.")
    return lens


def fmt(x, digits=1):
    """A table cell: '-' for NaN, else the number to `digits` decimals ('inf' for infinity)."""
    return "-" if np.isnan(x) else f"{x:.{digits}f}"


SAMPLE_STEPS = ["align", "merge", "noise", "tonemap", "fusion", "localtone", "compare"]   # what runs on a sample crop


def sample_path(args):
    """The committed crop for --data sample: <sample-dir>/<bracket folder name>_<sample-crop>.npy, or
    the only *_<sample-crop>.npy there."""
    path = args.sample_dir / f"{args.bracket_dir.name}_{args.sample_crop}.npy"
    if path.exists():
        return path
    found = sorted(args.sample_dir.glob(f"*_{args.sample_crop}.npy"))
    if len(found) != 1:
        raise SystemExit(f"--data sample: no single *_{args.sample_crop}.npy in {report.rel(args.sample_dir)} "
                         f"({len(found)} found); write one with --sample")
    return found[0]


def image_crops(state, crops=None):
    """Crops (sensor (row, col, h, w), default TONEMAP_CROPS) in the loaded image's pixels, those that fit.

    The full bracket's image is the sensor, so nothing moves; a committed sample starts at
    state["origin"] (sensor pixels), so each crop is shifted by it and kept only if it lies inside
    the sample. Image = demosaiced planes: 2 x the plane size.
    """
    r_off, c_off = state.get("origin", (0, 0))
    H, W = 2 * state["planes"].shape[2], 2 * state["planes"].shape[3]
    out = {}
    for name, (r, c, h, w) in (TONEMAP_CROPS if crops is None else crops).items():
        r, c = r - r_off, c - c_off
        if r >= 0 and c >= 0 and r + h <= H and c + w <= W:
            out[name] = (r, c, h, w)
    return out


def load_state(args, state, verbose=True):
    """Load the bracket and its calibration once; later steps reuse them from `state`.

    Clip level: 4095 DN (the declared white level) for every plane, per tracker Q17. Red and
    blue measured exactly that; green never formed a plateau, and checking it is deferred.
    """
    if "planes" in state:
        return state
    if args.data == "sample":
        path = sample_path(args)
        planes, frames, info = hdr.load_bracket_sample(path)
        paths, lens, source = [None], info.get("lens_model", "lens not recorded"), path
        origin = tuple(2 * v for v in info["plane_origin_row_col"])        # sensor pixels
    else:
        paths = meta.get_image_paths(args.bracket_dir)
        if not paths:
            raise SystemExit(f"no raw files in {report.rel(args.bracket_dir)}")
        lens = check_lens(paths, args.expected_lens)
        planes, frames = hdr.load_bracket(paths)
        source, origin = args.bracket_dir, (0, 0)
    iso, white = int(frames["iso"].iloc[0]), float(frames["white_level"].iloc[0])
    calib = cal.load_calibration()
    black, black_src = cal.black_levels(calib, iso, BLACK_LEVEL_DN)
    K, K_sd, K_src = hdr.conversion_gain(calib, iso, paths[0], float(np.mean(black)), white)
    read_e = hdr.read_noise_e(calib, iso, paths[0], K, float(np.mean(black)), white)
    levels = np.full(4, white)
    # Clipping from the whole bracket (Q17, Q22): what the merge must not use.
    clipped = hdr.ladder_clipped_masks(planes, frames, levels, black, K, read_e)
    state.update(planes=planes, frames=frames, black=black, levels=levels, K=K,
                 read_e=read_e, iso=iso, white=white, clipped=clipped, origin=origin, paths=paths)
    t = frames["exposure_s"].to_numpy()
    if verbose:
        steps = np.log2(t[1:] / t[:-1])
        report.say(f"Bracket: {report.rel(source)}, {len(frames)} frames, ISO {iso}, {lens}",
                   indent=2, hang=4)
        report.say(f"Shutter {hfig.shutter_label(t[0])} to {hfig.shutter_label(t[-1])}: "
                   f"{np.log2(t[-1] / t[0]):.1f} stops; spacing {steps.min():.2f} to {steps.max():.2f} stops",
                   indent=2, hang=4)
        report.say(f"Planes {planes.shape[2]} x {planes.shape[3]} per Bayer channel; black "
                   f"{', '.join(f'{b:.2f}' for b in black)} DN ({black_src})", indent=2, hang=4)
        report.say(f"K = {K:.4f}" + (f" +/- {K_sd:.4f}" if np.isfinite(K_sd) else "")
                   + f" DN/e- ({K_src}); read noise {read_e:.2f} e-", indent=2, hang=4)
        report.say("Electrons below are noise-equivalent (per-pixel SNR); physical counts use "
                   + (f"K x S = {K * NOISE_CORR_SUM:.4f} DN/e- (S = {NOISE_CORR_SUM:g})."
                      if NOISE_CORR_SUM != 1 else "K x S, S not measured yet (NOISE_CORR_SUM)."),
                   indent=2, hang=4)
    return state


def run_bracket(args, state):
    """Critical-path item 3: clip levels and ceiling, per-frame summary, bracket and focus figures.

    Clip level, clipped / dim marking and the bracket figure adapted from Prof. James McNames'
    notebook A (clip_level, part 2's marked); the focus check follows his advice in the
    assignment to zoom into frames from both ends of the bracket.

    Writes to <output>/03_bracket/, each name prefixed 03_: bracket_frames.csv, bracket_frames.txt (LaTeX), ceiling.csv,
    focus_ratios.csv, bracket.png, focus_frames.png (every frame, ornament crop) and
    focus_zoom.png (every frame, centre of the ornament, full resolution).
    """
    out = step_dir(args, "bracket")
    n = STEPS["bracket"]
    st = load_state(args, state)
    planes, frames, black, levels, K, white = (st[k] for k in ("planes", "frames", "black", "levels", "K", "white"))
    per_frame, found = hdr.bracket_clip_levels(planes, white)
    summary = hdr.bracket_summary(planes, frames, levels, black, K, clipped=st["clipped"])
    t = frames["exposure_s"].to_numpy()

    report.banner("CHECK", "3a", "clip plateau per frame and Bayer plane (DN; '-' = no plateau)")
    rows = [[hfig.shutter_label(ti), *(fmt(v, 0) for v in pf)] for ti, pf in zip(t, per_frame)]
    rows += [None, ["bracket", *(fmt(v, 0) for v in found)]]
    report.table(["shutter", "R", "G1", "G2", "B"], rows)
    clip_dn = hdr.clip_threshold(np.full(4, white), black)
    report.say(f"Using {white:.0f} DN (the declared white level) as every plane's clip level (tracker "
               f"Q17); pixels at or above {hdr.CLIP_FRACTION:g} of the span from black "
               f"({clip_dn.min():.0f} DN) count as clipped. A plateau needs "
               f"{100 * hdr.CLIP_MIN_FRACTION:g}% of a plane, so a small light can clip without one: "
               "see the next table.", indent=2, hang=4)

    ceiling = hdr.ceiling_table(planes, frames, white, black, probes=BULB_PROBES)
    ceiling.to_csv(out / f"{n}_ceiling.csv", index=False)
    report.banner("CHECK", "3a+", f"largest value per plane, pixels at or above {clip_dn.min():.0f} DN, "
                  "and the green bulb")
    probe = BULB_PROBES[0][0]
    report.table(["shutter", "max R", "max G1", "max G2", "max B", "near G1", "near G2", "near R+B",
                  "bulb G"],
                 [[hfig.shutter_label(r.exposure_s), r.max_R, r.max_G1, r.max_G2, r.max_B, r.near_G1,
                   r.near_G2, r.near_R + r.near_B, getattr(r, probe)] for r in ceiling.itertuples()])
    report.say(f"bulb G = largest green value within 8 plane pixels of sensor row {BULB_PROBES[0][1]}, "
               f"col {BULB_PROBES[0][2]}.", indent=2, hang=4)

    report.banner("CHECK", "3d", "clipping from the whole bracket (carried up the exposure ladder and "
                  "predicted)")
    win = hdr.probe_slices(*BULB_PROBES[0][1:])
    direct = [hdr.clipped_mask(f, levels, black) for f in planes]
    report.table(["shutter", "direct %", "ladder %", "added blocks", "bulb R", "bulb G", "bulb B",
                  "bulb clipped %"],
                 [[hfig.shutter_label(ti), f"{100 * d.mean():.2f}", f"{100 * m.mean():.2f}", int((m & ~d).sum()),
                   getattr(r, f"{probe}_R"), getattr(r, probe), getattr(r, f"{probe}_B"),
                   f"{100 * d[win].mean():.0f} -> {100 * m[win].mean():.0f}"]
                  for ti, d, m, r in zip(t, direct, st["clipped"], ceiling.itertuples())])
    report.say("direct: this frame alone (any plane at or above the threshold). ladder: plus blocks "
               "clipped in a shorter frame, and blocks a shorter frame at >= "
               f"{100 * hdr.CLIP_PREDICT_MIN:g}% of the span predicts will clip (its value minus "
               f"{hdr.CLIP_PREDICT_SIGMA:g} sd, times the exposure ratio); those are grown by "
               f"{hdr.CLIP_LADDER_GROW} px for frame shifts. bulb clipped %: share of the probe window, "
               "direct -> ladder. The ladder masks are what the merge and check 3b use.",
               indent=2, hang=4)

    report.banner("CHECK", "3b", "per frame: clipped, dim (under "
                  f"{hdr.DIM_ELECTRONS:g} e- per pixel), median signal")
    report.table(["file", "shutter", "stops", "clipped %", "dim %", "median e-"],
                 [[r.file, hfig.shutter_label(r.exposure_s), f"{r.stops:.2f}", fmt(r.clipped_pct),
                   fmt(r.dim_pct), fmt(r.median_e)] for r in summary.itertuples()])
    table = summary.join(pd.DataFrame(per_frame, columns=[f"clip_{c}_dn" for c in bu.RGGB_PLANES]))
    table.to_csv(out / f"{n}_bracket_frames.csv", index=False)
    lf.generate_table(
        [summary["file"].tolist(), [hfig.shutter_label(x) for x in summary["exposure_s"]],
         [f"{x:.2f}" for x in summary["stops"]], [fmt(x) for x in summary["clipped_pct"]],
         [fmt(x) for x in summary["dim_pct"]], [fmt(x) for x in summary["median_e"]]],
        ["File", "Shutter", "Stops", "Clipped (\\%)", "Dim (\\%)", "Median (e$^-$)"],
        caption=f"The ISO {st['iso']} bracket, shortest to longest exposure. Clipped: any Bayer plane at or above "
                f"{hdr.CLIP_FRACTION:g} of the span from black to {white:.0f} DN in that frame, or clipped in a "
                "shorter frame, or predicted to clip from a shorter frame at a quarter of the span or more. Dim: under {hdr.DIM_ELECTRONS:g} "
                f"noise-equivalent electrons per pixel, with K = {K:.3f} DN/e$^-$ (per-pixel photon "
                "transfer on these files).",
        output_path=out / f"{n}_bracket_frames.txt", VERBOSE=False, align="lrrrrr", label="tab:bracket")
    hfig.plot_bracket(planes, frames, levels, black, K, out / f"{n}_bracket.png", show=args.show, clipped=st["clipped"])

    ratios = hdr.focus_ratios(planes, frames, black, levels, K, st["read_e"], ORNAMENT_CROP, rho=NEIGHBOR_RHO,
                              rho_g=G1G2_RHO)
    ratios.to_csv(out / f"{n}_focus_ratios.csv", index=False)
    report.banner("CHECK", "3c", "focus: sharpness of each frame vs. the next longer one (ornament crop)")
    report.table(["frame", "shutter", "next", "pairs", "edge/noise", "ratio", "flag"],
                 [[r.file_a, hfig.shutter_label(r.t_a), hfig.shutter_label(r.t_b), r.n_pairs,
                   f"{fmt(r.snr_a)} / {fmt(r.snr_b)}", fmt(r.ratio, 2), r.flag] for r in ratios.itertuples()])
    report.say(f"ratio = noise-corrected edge contrast of a frame over the next frame's, on pixels "
               f"2 px clear of clipping and above {hdr.DIM_ELECTRONS:g} e- in both (1 = equally sharp; "
               "pairs with edge/noise under about 2 read up to 20% low on simulated data). A frame that "
               f"lost focus alone reads >> 1 before it and << 1 after it. 'check' = outside "
               f"1/{hdr.FOCUS_RATIO_TOL:g} to {hdr.FOCUS_RATIO_TOL:g}; 'low SNR' = edges under "
               f"{hdr.FOCUS_MIN_SNR:g}x the noise energy in both frames (ratio not trusted).", indent=2, hang=4)
    flagged = ratios[ratios["flag"] == "check"]
    report.say("Focus: " + ("no pair outside the tolerance." if flagged.empty else
                            f"{len(flagged)} pair(s) flagged: "
                            + ", ".join(f"{a} vs. {b}" for a, b in zip(flagged["file_a"], flagged["file_b"]))
                            + ". Look at focus_zoom.png."), indent=2, hang=4)
    hfig.plot_focus_frames(planes, frames, black, levels, K, ORNAMENT_CROP, out / f"{n}_focus_frames.png",
                           factor=2, ratios=ratios, show=args.show)
    hfig.plot_focus_frames(planes, frames, black, levels, K, ORNAMENT_ZOOM, out / f"{n}_focus_zoom.png",
                           factor=1, ratios=ratios, show=args.show,
                           title="Focus check at full resolution (one plane pixel per 2 x 2 block), "
                                 f"sensor rows {ORNAMENT_ZOOM[0]}:{ORNAMENT_ZOOM[0] + ORNAMENT_ZOOM[2]}, "
                                 f"cols {ORNAMENT_ZOOM[1]}:{ORNAMENT_ZOOM[1] + ORNAMENT_ZOOM[3]}")
    wrote(out, n, ["bracket_frames.csv", "bracket_frames.txt", "ceiling.csv", "focus_ratios.csv", "bracket.png",
                   "focus_frames.png", "focus_zoom.png"])
    return dict(ratios=ratios)


def short_verdict(verdict):
    """linearity_test's verdict as one word for the table; the full text goes to the CSV."""
    for key, word in (("LINEAR WITH OFFSET", "offset"), ("NOT LINEAR", "curved"),
                      ("TOO FEW", "too few"), ("LINEAR", "linear")):
        if str(verdict).startswith(key):
            return word
    return str(verdict)


def run_linearity(args, state):
    """Critical-path item 4: is signal proportional to exposure time on patches that never clip?

    The check Prof. James McNames recommends in the assignment: signal against exposure time on
    a patch that never clips should be a straight line through the origin.

    Reuses linearity_test.py (Part 0): build_curves drops exposures above 0.9 of the span or with
    clipped pixels, analyze_curves fits each (green plane, patch) curve, weighted by the photon
    transfer noise model (K, read noise, NOISE_CORR_SUM, patch size) plus a fitted frame-to-frame
    scatter, with parametric-bootstrap 95% CIs and a verdict, frame_ratios gives each frame's
    responsivity signal / (k t). Only the input table (hdr.bracket_patch_levels) and the figures
    (hfig.plot_linearity) are new.

    Writes to <output>/04_linearity/, each name prefixed 04_: linearity_levels.csv, linearity_fits.csv, linearity_fits.txt
    (LaTeX), linearity_responsivity.csv, linearity_loglog.png (signal vs. exposure per patch) and
    linearity_error.png (relative error per frame, with expected noise). linearity_test's own
    six-panel plot_results is not used: its capture-order and repeat-spread panels do not apply
    to a bracket with no repeats shot in reverse exposure order.
    """
    out = step_dir(args, "linearity")
    n = STEPS["linearity"]
    st = load_state(args, state, verbose="planes" not in state)
    levels_df = hdr.bracket_patch_levels(st["planes"], st["frames"], LINEARITY_PATCHES, st["black"], st["levels"])
    curves = lt.build_curves(levels_df)
    n_pixels = [int(np.prod([sl.stop - sl.start for sl in hdr.sensor_to_plane(rect)])) for _, rect in LINEARITY_PATCHES]
    noise = dict(K=st["K"], read_e=st["read_e"], corr_sum=NOISE_CORR_SUM, n_pix=n_pixels)
    res = lt.analyze_curves(curves, n_boot=LINEARITY_BOOT, noise=noise)
    fr = lt.frame_ratios(levels_df, curves, res)
    names = [n for n, _ in LINEARITY_PATCHES]

    report.banner("CHECK", "4a", "linearity per patch and green plane (weighted fits, 95% CIs)")
    rows = []
    for r in res.itertuples():
        if np.isfinite(getattr(r, "slope", np.nan)) and not np.isfinite(r.exponent):
            rows.append([names[r.patch], f"G{r.green + 1}", r.n_points, "- (dim)",
                         f"{r.intercept_dn:+.3f} [{r.intercept_dn_lo:+.3f}, {r.intercept_dn_hi:+.3f}]",
                         f"{100 * r.max_resid:.3f}", "no exp."])
            continue
        if not np.isfinite(getattr(r, "slope", np.nan)):
            rows.append([names[r.patch], f"G{r.green + 1}", r.n_points, "-", "-", "-", short_verdict(r.verdict)])
            continue
        rows.append([names[r.patch], f"G{r.green + 1}", r.n_points,
                     f"{r.exponent:.3f} [{r.exponent_lo:.3f}, {r.exponent_hi:.3f}]",
                     f"{r.intercept_dn:+.3f} [{r.intercept_dn_lo:+.3f}, {r.intercept_dn_hi:+.3f}]",
                     f"{100 * r.max_resid:.3f}", short_verdict(r.verdict)])
    report.table(["patch", "plane", "n", "exponent", "intercept (DN)", "max res %", "verdict"], rows)
    report.say("n = exposures used (signal under 0.9 of the span, no clipped pixels). Exponent: slope of "
               "log signal vs. log time over points above 1% of the span (1 = linear). Intercept: "
               "black-level error in DN. max res %: largest miss of the best line through the origin, "
               "as % of the top of the range. '- (dim)' / 'no exp.': under 3 points above 1% of the "
               "span, so no exponent and no verdict. Fits weighted by each exposure's expected noise "
               "plus the scatter in 4c; CIs by parametric bootstrap.", indent=2, hang=4)

    report.banner("CHECK", "4c", "scatter beyond the noise model (straight line, free intercept)")
    report.table(["patch", "plane", "n", "chi2 / dof", "p", "scatter %"],
                 [[names[r.patch], f"G{r.green + 1}", r.n_points, f"{r.chi2_noise:.1f} / {r.chi2_dof}",
                   f"{r.chi2_p:.2g}", f"{r.scatter_pct:.2f}"]
                  for r in res.itertuples() if np.isfinite(getattr(r, "chi2_noise", np.nan))])
    report.say("chi2 / dof: the line against temporal noise alone (K, read noise, S = "
               f"{NOISE_CORR_SUM:g}, patch size). Small p: the frames scatter more than noise allows "
               "(drift, flicker, exposure-time error, or curvature). scatter %: the extra relative "
               "scatter per frame that makes chi2 = dof; it is added to each point's weight.",
               indent=2, hang=4)

    report.banner("CHECK", "4b", "dim end: worst relative error from the through-origin line")
    report.table(["patch", "plane", "worst %", "at", "DN above black", "points"],
                 [[names[r.patch], f"G{r.green + 1}", fmt(100 * r.rel_resid_max), hfig.shutter_label(r.rel_resid_t),
                   fmt(r.rel_resid_dn, 0), int(r.rel_resid_n)]
                  for r in res.itertuples() if np.isfinite(getattr(r, "rel_resid_max", np.nan))])
    if len(fr):
        d = fr[fr["green"] == 0]
        ratio = d["ratio"].to_numpy()
        rho_t = spearmanr(np.log(d["exposure_s"]), ratio).statistic if np.ptp(ratio) > 0 else np.nan
        rho_ot = spearmanr(d["order"], d["exposure_s"]).statistic
        report.say(f"Responsivity, {names[0]}, G1, {len(d)} frames at least 20 DN above black: "
                   f"scatter {100 * ratio.std(ddof=1) / ratio.mean():.2f}% (std), Spearman rho vs. "
                   f"exposure {rho_t:+.2f}. Capture order vs. exposure: rho {rho_ot:+.2f}, so drift "
                   "and an exposure-dependent error " + ("cannot be told apart here."
                                                         if abs(rho_ot) > 0.8 else "can be told apart."),
                   indent=2, hang=4)

    levels_df.to_csv(out / f"{n}_linearity_levels.csv", index=False)
    res.assign(patch_name=[names[p] for p in res["patch"]]).to_csv(out / f"{n}_linearity_fits.csv", index=False)
    fr.to_csv(out / f"{n}_linearity_responsivity.csv", index=False)
    fit = res[res["slope"].notna()] if "slope" in res else res.iloc[0:0]
    lf.generate_table(
        [[names[p] for p in fit["patch"]], [f"G{g + 1}" for g in fit["green"]], [str(n) for n in fit["n_points"]],
         [f"{e:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(e) else "--"
          for e, lo, hi in zip(fit["exponent"], fit["exponent_lo"], fit["exponent_hi"])],
         [f"{e:+.3f} [{lo:+.3f}, {hi:+.3f}]" for e, lo, hi in zip(fit["intercept_dn"], fit["intercept_dn_lo"],
                                                                  fit["intercept_dn_hi"])],
         [f"{100 * m:.2f}" for m in fit["max_resid"]],
         [short_verdict(v) if np.isfinite(e) else "no exponent" for v, e in zip(fit["verdict"], fit["exponent"])]],
        ["Patch", "Plane", "$n$", "Exponent [95\\% CI]", "Intercept, DN [95\\% CI]", "Max residual (\\%)",
         "Verdict"],
        caption=f"Linearity of the ISO {st['iso']} bracket on patches that never clip. Fits weighted by "
                "each exposure's expected noise (photon transfer model) plus a fitted frame-to-frame "
                f"scatter; CIs: parametric bootstrap ({LINEARITY_BOOT} replicates). Residual: largest miss "
                "of the best line through the origin, as a percentage of the top of the fitted range.",
        output_path=out / f"{n}_linearity_fits.txt", VERBOSE=False, align="llrcccl", label="tab:linearity")
    hfig.plot_linearity(levels_df, res, names, n_pixels, st["K"], st["read_e"], out, corr_sum=NOISE_CORR_SUM,
                        prefix=f"{n}_", show=args.show)
    wrote(out, n, ["linearity_loglog.png", "linearity_error.png", "linearity_fits.csv", "linearity_fits.txt",
                   "linearity_levels.csv", "linearity_responsivity.csv"])
    return dict(linearity=res)


def run_crops(args, state):
    """Where each crop is, and what is in it, so the crop constants can be adjusted by eye.

    Overview: the longest frame with at most 0.5% clipped blocks. Each crop: the longest frame in
    which at most 1% of the crop is clipped (a bulb inside a crop clips early; demanding none would
    show the rest of the crop nearly black), else the frame where it has the fewest. Writes <output>/03b_crops/03b_crop_overview.png and
    03b_crop_<name>.png per crop.
    """
    out = step_dir(args, "crops")
    n = STEPS["crops"]
    st = load_state(args, state, verbose="planes" not in state)
    planes, frames, black, levels = (st[k] for k in ("planes", "frames", "black", "levels"))
    crops = named_crops()
    clipped = [hdr.clipped_mask(f, levels, black) for f in planes]
    share = np.array([c.mean() for c in clipped])
    overview = int(np.flatnonzero(share <= 0.005).max()) if (share <= 0.005).any() else int(share.argmin())
    pick, rows = {}, []
    for name, rect in crops.items():
        sl = hdr.sensor_to_plane(rect)
        cs = np.array([c[sl].mean() for c in clipped])
        pick[name] = int(np.flatnonzero(cs <= 0.01).max()) if (cs <= 0.01).any() else int(cs.argmin())
        e = np.median(hdr.electrons_per_pixel(planes[pick[name]][(slice(None),) + sl], black, st["K"]))
        rows.append([name, f"{rect[0]}, {rect[1]}", f"{rect[2]} x {rect[3]}",
                     hfig.shutter_label(frames["exposure_s"].iloc[pick[name]]), fmt(100 * cs[pick[name]]), fmt(e, 0)])
    report.banner("CHECK", "crops", "crop locations (sensor px) and the frame shown for each")
    report.table(["crop", "row, col", "height x width", "shown at", "clipped %", "median e-"], rows)
    hfig.plot_crop_locations(planes, frames, black, st["white"], crops, out, overview, pick, prefix=f"{n}_",
                             show=args.show)
    report.say(f"Wrote {report.rel(out)}/: {n}_crop_overview.png and {n}_crop_<name>.png for each crop (overview: "
               f"{hfig.shutter_label(frames['exposure_s'].iloc[overview])}). Adjust ORNAMENT_CROP, "
               "ORNAMENT_ZOOM, LINEARITY_PATCHES and BULB_PROBES at the top of project3.py.", indent=2, hang=4)
    return {}


ALIGN_STEP_SD = 0.05     # px per neighbor pair: cross_correlation_shift's error on simulated brackets


def run_align(args, state):
    """Critical-path item 5: the shift of every frame relative to a reference frame.

    Reference: the frame that carries the merge, the longest unclipped exposure on the most blocks
    (hdr.alignment_reference), so it is not resampled. Each frame
    is measured against its one-stop neighbor (hdr.bracket_shifts) and the steps are chained out
    from the reference. Checks: Project 2's phase correlation on the same pair, rotation from the
    four quadrants, and the residual before and after. Chaining neighbors toward a reference
    follows Prof. James McNames' load_bracket (notebook A). The shifts are kept in `state` for the
    merge, which undoes them with burst.undo_shift on all four planes.

    Writes to <output>/05_align/, each name prefixed 05_: alignment_pairs.csv, alignment_shifts.csv, alignment.txt (LaTeX),
    alignment.png.
    """
    out = step_dir(args, "align")
    n = STEPS["align"]
    st = load_state(args, state, verbose="planes" not in state)
    planes, frames, black, levels, K = (st[k] for k in ("planes", "frames", "black", "levels", "K"))
    ref = hdr.alignment_reference(st["clipped"])
    pairs, shifts = hdr.bracket_shifts(planes, frames, black, levels, K, ref)
    t = frames["exposure_s"].to_numpy()
    steps = np.abs(np.arange(len(t)) - ref)

    report.banner("CHECK", "5a", "shift of each neighbor pair (plane px; b relative to a)")
    report.table(["pair", "dx", "dy", "phase corr. diff", "rotation (deg)", "RMS before", "after"],
                 [[f"{hfig.shutter_label(r.t_a)} -> {hfig.shutter_label(r.t_b)}", f"{r.dx:+.3f}", f"{r.dy:+.3f}",
                   f"{max(abs(r.pc_ddx), abs(r.pc_ddy)):.3f}", f"{r.rot_deg:+.3f}", f"{r.rms_before:.4f}",
                   f"{r.rms_after:.4f}"] for r in pairs.itertuples()])
    report.say("dx right +, dy down +, in Bayer-plane pixels (1 = 2 sensor px). Main estimate: plain "
               "cross-correlation on both frames clamped to their common valid light range. Phase corr. "
               "diff: largest |difference| from Project 2's phase correlation on the same images "
               f"(simulated: {ALIGN_STEP_SD:g} px RMS error for the main estimate, about twice that for phase "
               "correlation). Rotation: clockwise +, from the four quadrants. RMS: smoothed difference of "
               "the pair before and after undoing the shift.", indent=2, hang=4)

    report.banner("CHECK", "5b", f"shift of each frame vs. the reference, {hfig.shutter_label(t[ref])} "
                  f"({frames['file'].iloc[ref]})")
    report.table(["file", "shutter", "dx", "dy", "|shift|", "+/- (expected)"],
                 [[f, hfig.shutter_label(ti), f"{dx:+.3f}", f"{dy:+.3f}", f"{np.hypot(dx, dy):.3f}",
                   f"{ALIGN_STEP_SD * np.sqrt(n):.3f}"]
                  for f, ti, (dx, dy), n in zip(frames["file"], t, shifts, steps)])
    mag = np.hypot(shifts[:, 0], shifts[:, 1])
    worst = int(np.argmax(np.abs(pairs["rot_deg"])))
    report.say(f"Largest shift {mag.max():.2f} plane px ({2 * mag.max():.2f} sensor px) at "
               f"{hfig.shutter_label(t[int(np.argmax(mag))])}; largest pair rotation "
               f"{pairs['rot_deg'].iloc[worst]:+.3f} deg "
               f"({hfig.shutter_label(pairs['t_a'].iloc[worst])} -> {hfig.shutter_label(pairs['t_b'].iloc[worst])}). "
               f"+/- (expected) = {ALIGN_STEP_SD:g} px x sqrt(steps from the reference), the chain's "
               "simulated error.", indent=2, hang=4)

    pairs.to_csv(out / f"{n}_alignment_pairs.csv", index=False)
    pd.DataFrame(dict(file=frames["file"], exposure_s=t, dx=shifts[:, 0], dy=shifts[:, 1],
                      expected_sd=ALIGN_STEP_SD * np.sqrt(steps))).to_csv(out / f"{n}_alignment_shifts.csv", index=False)
    lf.generate_table(
        [frames["file"].tolist(), [hfig.shutter_label(x) for x in t],
         [f"{dx:+.3f}" for dx in shifts[:, 0]], [f"{dy:+.3f}" for dy in shifts[:, 1]],
         [f"{ALIGN_STEP_SD * np.sqrt(n):.3f}" for n in steps]],
        ["File", "Shutter", "$dx$ (px)", "$dy$ (px)", "Expected error (px)"],
        caption=f"Shift of each frame of the ISO {st['iso']} bracket relative to {frames['file'].iloc[ref]} "
                f"({hfig.shutter_label(t[ref])}), in Bayer-plane pixels (2 sensor pixels), from neighbor pairs "
                "chained outward. Expected error: the simulated per-pair error times the square root of "
                "the number of pairs from the reference.",
        output_path=out / f"{n}_alignment.txt", VERBOSE=False, align="lrrrr", label="tab:alignment")
    hfig.plot_alignment(pairs, shifts, frames, ref, out / f"{n}_alignment.png", step_sd=ALIGN_STEP_SD, show=args.show)
    wrote(out, n, ["alignment.png", "alignment.txt", "alignment_pairs.csv", "alignment_shifts.csv"])
    return dict(shifts=shifts, align_ref=ref, align_pairs=pairs)


# White balance and color matrix: Project 1's per-lighting calibration (calibration.white_balance_gains,
# color_matrix). The bracket is lit by tree lights and an outdoor porch light (tracker Q24).
HDR_LIGHTING = "led"
MERGE_METHOD = "inverse_variance"
EXPOSURE_TIMES = "measured"  # merge with exposure times measured from the frames (6c), or "exif"


def run_merge(args, state):
    """Critical-path item 6: undo the shifts, rebuild the clip masks, merge into a color radiance map.

    Runs --align first if it has not run. Undo each frame's shift on all four planes
    (hdr.align_planes; each frame's noise variance scaled by hdr.resample_variance_factor), rebuild the ladder clip masks on the aligned frames (grown 1 px:
    hdr.aligned_clipped_masks), measure each neighbor pair's exposure ratio from the frames and
    chain them from the alignment reference (hdr.exposure_ratios, hdr.effective_exposures; check
    6c), merge per Bayer plane with one set of weights and those exposure times
    (hdr.merge_radiance, EXPOSURE_TIMES; the notebook weighting is run too, for comparison), check
    each frame against the merge (hdr.frame_consistency), and render linear sRGB (hdr.radiance_rgb).

    Writes to <output>/06_merge/, each name prefixed 06_: radiance.hdr (linear sRGB, Radiance RGBE), radiance_planes.npy
    (float32 (4, h, w), DN per second above black), radiance.png, merge_frames.csv,
    merge_noise.csv, merge_noise.txt (LaTeX), exposure_pairs.csv, exposure_times.csv,
    exposure_times.txt (LaTeX).
    """
    if "shifts" not in state:
        state.update(run_align(args, state))
    out = step_dir(args, "merge")
    n = STEPS["merge"]
    st = state
    planes, frames, black, levels, K, read_e = (st[k] for k in ("planes", "frames", "black", "levels", "K", "read_e"))
    aligned = hdr.align_planes(planes, st["shifts"])
    clipped = hdr.aligned_clipped_masks(aligned, frames, levels, black, K, read_e, st["shifts"])
    vscale = hdr.resample_variance_factor(st["shifts"], NEIGHBOR_RHO)
    # Exposure times from the frames themselves (review point 3): EXIF's can be off, most at the
    # shortest shutter times. The merge uses them; EXIF's are kept for labels and 7a.
    pairs = hdr.exposure_ratios(aligned, frames, black, levels, clipped)
    times = hdr.effective_exposures(pairs, frames, st["align_ref"])
    frames_m = frames.assign(exposure_s=times["effective_s"].to_numpy()) if EXPOSURE_TIMES == "measured" else frames
    merged = hdr.merge_radiance(aligned, frames_m, black, levels, clipped, K, read_e, method=MERGE_METHOD,
                                var_scale=vscale)
    # The same merges with each frame's noise as recorded (no resampling credit): for comparing
    # with a single frame, which the model also takes as recorded. Resampling a frame averages
    # neighbors, lowering its noise and its resolution together, so that drop is not a merging gain.
    recorded = hdr.merge_radiance(aligned, frames_m, black, levels, clipped, K, read_e, method=MERGE_METHOD)
    plain = hdr.merge_radiance(aligned, frames_m, black, levels, clipped, K, read_e, method="notebook")
    consistency = hdr.frame_consistency(aligned, frames_m, black, levels, merged, clipped, K, read_e,
                                        var_scale=vscale)
    # The same check with EXIF times, to show what measuring them changed.
    merged_exif = hdr.merge_radiance(aligned, frames, black, levels, clipped, K, read_e, method=MERGE_METHOD,
                                     var_scale=vscale)
    consistency_exif = hdr.frame_consistency(aligned, frames, black, levels, merged_exif, clipped, K, read_e,
                                             var_scale=vscale)
    del merged_exif

    g = (merged["E"][1] + merged["E"][2]) / 2
    ok = merged["ok"] & (g > 0)
    lo, hi = np.percentile(g[ok], [0.1, 99.9])
    report.banner("CHECK", "6a", "radiance map: range, and where it comes from")
    report.say(f"Ê (mean green) spans {np.log2(hi / lo):.1f} stops between its 0.1 and 99.9 percentiles: "
               f"{lo / K:,.0f} to {hi / K:,.0f} electrons per second per pixel (K = {K:.4f} DN/e-). "
               f"Clipped in every frame: {100 * (~merged['ok']).mean():.3f}% of blocks (shortest frame used, "
               f"a lower bound). Weights: {MERGE_METHOD.replace('_', ' ')}; clip masks rebuilt on the aligned "
               "frames and grown 1 px.", indent=2, hang=4)
    report.table(["frame", "shutter", "share of light", "longest used at", "mean chi", "RMS chi", "99% |chi|"],
                 [[r.file, hfig.shutter_label(r.exposure_s), f"{100 * s:.1f}%",
                   f"{100 * (merged['longest'] == j).mean():.1f}%", fmt(r.mean_chi, 2), fmt(r.rms_chi, 2),
                   fmt(r.p99_abs_chi, 1)]
                  for j, (r, s) in enumerate(zip(consistency.itertuples(), merged["weight_share"]))])
    report.say("share of light: the frame's share of sum w dt on green. longest used at: blocks where it is "
               "the longest unclipped exposure. chi: (frame - merge) / the frame's predicted noise on the "
               "blocks it fully counts in; a frame that agrees has mean about 0 and RMS about 1. A mean "
               "away from 0 = the frame reads high or low; a large 99% |chi| = edges that do not line up "
               "(misalignment) or something that moved.", indent=2, hang=4)

    # noise by brightness band: merged (both weightings) vs. the best single frame
    rel = np.sqrt(recorded["var"][1]) / np.where(recorded["E"][1] > 0, recorded["E"][1], np.nan)
    rel_rs = np.sqrt(merged["var"][1]) / np.where(merged["E"][1] > 0, merged["E"][1], np.nan)
    rel_nb = np.sqrt(plain["var"][1]) / np.where(plain["E"][1] > 0, plain["E"][1], np.nan)
    j = np.clip(merged["longest"], 0, None)
    z_best = np.take_along_axis(aligned[:, 1], j[None], 0)[0].astype(np.float32) - black[1]
    rel_single = np.sqrt(K * np.clip(z_best, 0, None) + (K * read_e) ** 2 + 1 / 12) / np.clip(z_best, 1e-6, None)
    edges = np.percentile(np.log2(g[ok]), [0, 25, 50, 75, 99, 100])
    names = ["darkest 25%", "25-50%", "50-75%", "75-99%", "brightest 1%"]
    band = np.digitize(np.log2(np.where(ok, g, lo)), edges[1:-1])
    rows, noise_rows = [], []
    for b, name in enumerate(names):
        m = ok & (band == b) & (merged["longest"] >= 0) & np.isfinite(rel) & np.isfinite(rel_nb) & np.isfinite(rel_rs)
        r = dict(band=name, e_per_s=float(np.median(g[m]) / K), n_used=float(np.median(merged["n_used"][m])),
                 merged_pct=100 * float(np.median(rel[m])), notebook_pct=100 * float(np.median(rel_nb[m])),
                 single_pct=100 * float(np.median(rel_single[m])), resampled_pct=100 * float(np.median(rel_rs[m])))
        noise_rows.append(r)
        rows.append([name, f"{r['e_per_s']:,.0f}", f"{r['n_used']:.0f}", f"{r['merged_pct']:.2f}",
                     f"{r['notebook_pct']:.2f}", f"{r['single_pct']:.2f}", f"{r['resampled_pct']:.2f}"])
    report.banner("CHECK", "6b", "predicted noise (sd / Ê, median %) by brightness band, green")
    report.table(["band", "e- per s", "frames", "merged", "notebook", "best frame", "after resampling"], rows)
    report.say("merged: inverse-variance weights; notebook: sum z / sum dt (notebook A); best frame: the "
               "longest unclipped exposure alone. All three with each frame's noise as recorded, so the "
               "gain is merging alone. after resampling: the merged map's per-pixel noise as written; "
               "aligning averages neighbors in every frame but the reference "
               f"({frames['file'].iloc[st['align_ref']]}), lowering noise and resolution together, so that "
               "column is lower but not a fairer comparison. Predicted from the photon transfer model (K, "
               "read noise) per plane pixel; measured against a reference in critical path 7.",
               indent=2, hang=4)

    gains = cal.white_balance_gains(HDR_LIGHTING)[0]
    A = cal.camera_to_srgb(cal.color_matrix(HDR_LIGHTING)[0])
    rgb = hdr.radiance_rgb(merged["E"], gains, A)
    np.save(out / f"{n}_radiance_planes.npy", merged["E"])
    cv2.imwrite(str(out / f"{n}_radiance.hdr"), np.ascontiguousarray(rgb[..., ::-1]))
    consistency.assign(weight_share=merged["weight_share"]).to_csv(out / f"{n}_merge_frames.csv", index=False)
    noise = pd.DataFrame(noise_rows)
    noise.to_csv(out / f"{n}_merge_noise.csv", index=False)
    lf.generate_table(
        [noise["band"].tolist(), [f"{x:,.0f}" for x in noise["e_per_s"]], [f"{x:.0f}" for x in noise["n_used"]],
         [f"{x:.2f}" for x in noise["merged_pct"]], [f"{x:.2f}" for x in noise["notebook_pct"]],
         [f"{x:.2f}" for x in noise["single_pct"]], [f"{x:.2f}" for x in noise["resampled_pct"]]],
        ["Brightness band", "e$^-$/s per pixel", "Frames", "Merged (\\%)", "Notebook (\\%)", "Best frame (\\%)",
         "After resampling (\\%)"],
        caption=f"Predicted noise (sd / $\\hat E$, median per band, green) of the ISO {st['iso']} radiance map: "
                "inverse-variance merge, notebook A's $\\sum z / \\sum \\Delta t$, and the longest unclipped "
                "exposure alone, each frame's noise as recorded; and the merge's per-pixel noise after the "
                "alignment's resampling, which lowers noise and resolution together. From the photon transfer "
                "model; measured in Section 7.",
        output_path=out / f"{n}_merge_noise.txt", VERBOSE=False, align="lrrrrrr", label="tab:merge_noise")
    hfig.plot_radiance(merged, rgb, frames, out / f"{n}_radiance.png", show=args.show)

    report.banner("CHECK", "6c", "exposure times measured from the frames vs. EXIF")
    report.table(["pair", "EXIF ratio", "measured [95% CI]", "dev %", "blocks"],
                 [[f"{hfig.shutter_label(r.t_a)} -> {hfig.shutter_label(r.t_b)}", f"{r.exif_ratio:.3f}",
                   f"{r.ratio:.4f} [{r.ratio_lo:.4f},{r.ratio_hi:.4f}]" if r.measured else "EXIF used",
                   fmt(r.dev_pct, 2), r.n_blocks] for r in pairs.itertuples()])
    ref_name = frames["file"].iloc[st["align_ref"]]
    report.table(["frame", "shutter", "effective vs. EXIF % [95% CI]", "mean chi, EXIF", "mean chi, measured"],
                 [[r.file, hfig.shutter_label(r.exif_s),
                   f"{r.dev_pct:+.2f} [{100 * (r.lo_s / r.exif_s - 1):+.2f},{100 * (r.hi_s / r.exif_s - 1):+.2f}]",
                   fmt(ce.mean_chi, 2), fmt(cm.mean_chi, 2)]
                  for r, ce, cm in zip(times.itertuples(), consistency_exif.itertuples(), consistency.itertuples())])
    report.say(f"Pair ratio: sum of green over sum of green on blocks both frames record linearly (shorter at >= "
               f"{100 * hdr.RATIO_MIN_FRACTION:g}% of the span, neither clipped nor in its taper; outliers past 4 "
               f"robust sd dropped), with a tile-bootstrap CI; under {hdr.RATIO_MIN_BLOCKS} blocks the pair keeps "
               f"EXIF's ratio. Effective times: the ratios chained from {ref_name}, whose EXIF time sets the "
               "scale. mean chi: how far each frame sits from the merge in its own noise sd, with EXIF and with "
               f"the measured times. The merge uses {EXPOSURE_TIMES} times (EXPOSURE_TIMES).", indent=2, hang=4)
    pairs.to_csv(out / f"{n}_exposure_pairs.csv", index=False)
    times.assign(mean_chi_exif=consistency_exif["mean_chi"].to_numpy(),
                 mean_chi_measured=consistency["mean_chi"].to_numpy()).to_csv(out / f"{n}_exposure_times.csv", index=False)
    lf.generate_table(
        [times["file"].tolist(), [hfig.shutter_label(x) for x in times["exif_s"]],
         [f"{a:+.2f} [{100 * (lo / e - 1):+.2f}, {100 * (hi / e - 1):+.2f}]"
          for a, lo, hi, e in zip(times.dev_pct, times.lo_s, times.hi_s, times.exif_s)],
         [fmt(x, 2) for x in consistency_exif["mean_chi"]], [fmt(x, 2) for x in consistency["mean_chi"]]],
        ["File", "Shutter (EXIF)", "Effective vs.\\ EXIF (\\%)", "Mean $\\chi$, EXIF", "Mean $\\chi$, measured"],
        caption=f"Exposure times of the ISO {st['iso']} bracket measured from the frames (neighbor ratios on blocks "
                f"both record linearly, chained from {ref_name}), 95\\% intervals, and each frame's mean deviation "
                "from the merge in its own noise sd with EXIF and with the measured times.",
        output_path=out / f"{n}_exposure_times.txt", VERBOSE=False, align="llccc", label="tab:exposure_times")
    wrote(out, n, [f"radiance.hdr (linear sRGB, {rgb.shape[1]} x {rgb.shape[0]}, lighting '{HDR_LIGHTING}')",
                   "radiance_planes.npy", "radiance.png", "merge_frames.csv", "merge_noise.csv", "merge_noise.txt",
                   "exposure_pairs.csv", "exposure_times.csv", "exposure_times.txt"])
    return dict(aligned=aligned, clipped_aligned=clipped, merged=merged, merged_recorded=recorded, rgb=rgb,
                consistency=consistency, frames_merge=frames_m, exposure_times=times)


# The committed sample: these crops only, every frame, raw DN. No full frame and no figure of the
# scene is committed; the preview goes to output/, which git ignores. The ornament zoom, not the
# full ornament crop, keeps it near 9 MB instead of about 51 MB (tracker Q25).
SAMPLE_CROPS = {"ornament_zoom": ORNAMENT_ZOOM, "sill_right": dict(LINEARITY_PATCHES)["sill right"]}
SAMPLE_DIR = Path("sample")
SAMPLE_MARGIN = 8            # plane px kept around each crop, so alignment shifts stay in real data
SAMPLE_WARN_MB = 10.0        # the assignment: a sample "is usually a few megabytes"


def run_sample(args, state):
    """Write the committed sample: each crop in SAMPLE_CROPS from every frame, one .npy + .json each.

    hdr.export_bracket_crops cuts each window (plus SAMPLE_MARGIN) out of the raw, unaligned
    planes; sample_data.save_burst_sample (Project 2) writes <sample-dir>/<set>_<crop>.npy and its
    JSON sidecar (files, exposure times, ISO, white level, crop position). Nothing else of the
    frame is written. A preview of exactly what the files hold (each crop in the 1/4 s frame,
    rough color) goes to <output>/11_sample/11_sample_preview.png, which is not committed, so the
    content can be checked before committing.
    """
    st = load_state(args, state, verbose="planes" not in state)
    planes, frames, black = st["planes"], st["frames"], st["black"]
    crops = hdr.export_bracket_crops(planes, frames, SAMPLE_CROPS, margin=SAMPLE_MARGIN)
    args.sample_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = step_dir(args, "sample")
    tag = args.bracket_dir.name
    rows, written = [], []
    for name, (stack, info) in crops.items():
        info["source_set"] = tag
        path = args.sample_dir / f"{tag}_{name}.npy"
        sd.save_burst_sample(stack, info, path)
        written.append(path)
        mb = path.stat().st_size / 1e6
        rows.append([path.name, " x ".join(str(v) for v in stack.shape), f"{mb:.1f}",
                     ", ".join(str(v) for v in info["requested_sensor_rect"])])
    total = sum(p.stat().st_size for p in written) / 1e6
    report.banner("CHECK", "sample", f"committed sample files in {report.rel(args.sample_dir)}/")
    report.table(["file", "frames x planes x rows x cols", "MB", "sensor row, col, h, w"], rows)
    report.say(f"Total {total:.1f} MB, raw DN, unaligned, crops only (plus {SAMPLE_MARGIN} plane px of margin). "
               "Each .npy has a .json sidecar with file names, exposure times, ISO and the crop position; "
               "no other EXIF and no other part of the frame.", indent=2, hang=4)
    if total > SAMPLE_WARN_MB:
        report.say(f"WARNING: {total:.0f} MB is over {SAMPLE_WARN_MB:g} MB. The assignment asks for a few MB "
                   "and git keeps every committed version. Consider a smaller crop (e.g. ORNAMENT_ZOOM) or "
                   "fewer frames in SAMPLE_CROPS before committing.", indent=2, hang=4)
    ref = int(np.argmin(np.abs(np.log(frames["exposure_s"].to_numpy() / 0.25))))
    hfig.plot_sample_preview({n: c[0][ref] for n, c in crops.items()}, black, st["white"],
                             hfig.shutter_label(frames["exposure_s"].iloc[ref]),
                             preview_dir / f"{STEPS['sample']}_sample_preview.png")
    report.say(f"Preview of what the files hold: {report.rel(preview_dir)}/{STEPS['sample']}_sample_preview.png (not committed). "
               "Look at it before committing the sample.", indent=2, hang=4)
    return {}


# REFERENCE_DIR = PROJECT3_IMAGES / "Bursts" / "Tripod" / "ISO200_125thsec"   # Q16: 16 frames at 1/8 s
REFERENCE_DIR = PROJECT3_IMAGES / "Reshoot_ISO200" / "Burst_125ths"   # Q16: 30 frames at 1/8 s
# A car's lights are visible from APC_1149 and the car itself in APC_1150-1154 (Q19 follow-up).
REFERENCE_EXCLUDE = {f"APC_{n}" for n in range(1149, 1155)}
REFERENCE_OUTLIER = 3.0      # a frame scoring 3x the burst's median deviation is dropped as changed
DR_DRAWS = 2000              # Monte Carlo draws of K and read noise for the dynamic-range intervals
BAND_NAMES = ["darkest 25%", "25-50%", "50-75%", "75-99%", "brightest 1%"]
FLAT_SHIFT_PX = 0.2          # 7e: least residual misregistration assumed anywhere (estimator error, 5b: 0.05-0.17 px)
RESIDUAL_TILES = (4, 4)      # 7c: tiles for the local residual shift after the global registration
CONTROL_CLIP_GUARD = 4       # 7f: px around clipped blocks left out (the Fourier shift rings there)
FLAT_ERROR_SHARE = 0.5       # 7e: keep blocks where that shift's error is at most half the noise sd


def run_noise(args, state):
    """Critical-path item 7: dynamic range, usable share of the scene, and noise vs. a reference.

    7a  Dynamic range at SNR >= 1 and >= 10 for one frame (noise_measurement.dynamic_range_at_snr,
        Project 1's method) and for the merged bracket (hdr.merged_dynamic_range), with 95%
        intervals from the photon transfer fit's errors (hdr.dynamic_range_with_ci). This is
        what the bracket can record, set by its exposure times and the noise model.
    7b  On this scene: the share of blocks usable (not clipped, SNR >= 10) in the best single
        frame and in the merge.
    7c  The reference: the tripod burst at 1/8 s (--reference-dir), car frames dropped
        (REFERENCE_EXCLUDE), every frame scored against the burst median (hdr.burst_outlier_scores) and
        any other frame scoring over REFERENCE_OUTLIER dropped too,
        aligned and averaged (Project 2's average_burst_planes), its residual noise from the
        even/odd half means, then registered to the merge (hdr.cross_correlation_shift).
    7d  Ê Δt_ref against the reference per brightness band: bias, measured noise, predicted noise,
        measured / predicted, with tile-bootstrap 95% CIs (hdr.compare_to_reference).
    7e  7d on flat blocks only, where the local residual shift (hdr.residual_shift_field, at least
        FLAT_SHIFT_PX) changes a block by at most FLAT_ERROR_SHARE of the noise sd.
    7f  Control: the bracket frame nearest the reference exposure, alone, against the same
        reference on the same blocks, moved by an all-pass Fourier shift (no blur). No merge.
        Its ratio near the merge's: the excess comes from the comparison (registration, scene
        change, fixed pattern), not the merge. Near 1 while the merge's is not: it is the merge.

    Writes to <output>/07_noise/, each name prefixed 07_: dynamic_range.csv, dynamic_range.txt, usable.csv, reference_frames.csv,
    reference_check.csv, reference_check.txt, noise.png.
    """
    if "merged" not in state:
        state.update(run_merge(args, state))
    st = state
    out = step_dir(args, "noise")
    n = STEPS["noise"]
    frames, black, levels, K, read_e, merged = (st[k] for k in ("frames", "black", "levels", "K", "read_e", "merged"))
    t = frames["exposure_s"].to_numpy()
    calib = cal.load_calibration()
    noise_row = calib["noise"][calib["noise"]["iso"] == st["iso"]]
    K_sd = float(noise_row["K_sd"].iloc[0]) if len(noise_row) else 0.0
    read_sd = float(noise_row["read_sd_e"].iloc[0]) if len(noise_row) and "read_sd_e" in noise_row else 0.0
    thr = hdr.clip_threshold(levels, black)
    span = float(np.mean(thr[1:3] - black[1:3]))
    c = (K * read_e) ** 2 + 1 / 12

    report.banner("CHECK", "7a", "dynamic range: one frame vs. the merged bracket (95% interval)")
    dr_rows, rows = [], []
    for snr in (1, 10):
        d = hdr.dynamic_range_with_ci(t, K, K_sd, read_e, read_sd, span, snr, n_draws=DR_DRAWS)
        dr_rows.append(dict(snr=snr, **{k: v for k, v in d.items() if not isinstance(v, tuple)},
                            single_lo=d["single_ci"][0], single_hi=d["single_ci"][1], merged_lo=d["merged_ci"][0],
                            merged_hi=d["merged_ci"][1], gain_lo=d["gain_ci"][0], gain_hi=d["gain_ci"][1]))
        rows.append([f"SNR >= {snr}", f"{d['single']:.2f} [{d['single_ci'][0]:.2f}, {d['single_ci'][1]:.2f}]",
                     f"{d['merged']:.2f} [{d['merged_ci'][0]:.2f}, {d['merged_ci'][1]:.2f}]",
                     f"{d['gain']:.2f} [{d['gain_ci'][0]:.2f}, {d['gain_ci'][1]:.2f}]",
                     f"{d['e_floor'] / K:,.3g}"])
    report.table(["floor", "one frame (stops)", "merged (stops)", "gain (stops)", "floor e-/s"], rows)
    report.say(f"One frame: span {span:.0f} DN (clip threshold minus black) over the signal at that SNR, "
               f"K = {K:.4f} DN/e-, read noise {read_e:.2f} e-. Merged: brightest radiance the "
               f"{hfig.shutter_label(t.min())} frame records over the radiance where the inverse-variance "
               f"merge of all {len(t)} frames reaches that SNR. Intervals: {DR_DRAWS} draws of K and read "
               "noise within their fit errors. In dB (x 6.02): one frame "
               f"{nm.stops_to_db(dr_rows[0]['single']):.1f} dB, merged {nm.stops_to_db(dr_rows[0]['merged']):.1f} dB "
               "at SNR >= 1. This is what the bracket can record; the scene uses less (7b).", indent=2, hang=4)
    dr = pd.DataFrame(dr_rows)
    dr.to_csv(out / f"{n}_dynamic_range.csv", index=False)
    lf.generate_table([[f"SNR $\\geq$ {r['snr']}" for r in dr_rows],
                       [f"{r['single']:.2f} [{r['single_lo']:.2f}, {r['single_hi']:.2f}]" for r in dr_rows],
                       [f"{r['merged']:.2f} [{r['merged_lo']:.2f}, {r['merged_hi']:.2f}]" for r in dr_rows],
                       [f"{r['gain']:.2f} [{r['gain_lo']:.2f}, {r['gain_hi']:.2f}]" for r in dr_rows]],
                      ["Floor", "One frame (stops)", "Merged (stops)", "Gain (stops)"],
                      caption=f"Dynamic range at ISO {st['iso']}: one frame (Project 1's photon-transfer method) and "
                              f"the inverse-variance merge of the {len(t)}-frame bracket. 95\\% intervals from the "
                              "fit errors of $K$ and the read noise.",
                      output_path=out / f"{n}_dynamic_range.txt", VERBOSE=False, align="lccc", label="tab:dynamic_range")

    # 7b: usable share of the scene. The merge's noise as recorded (no credit for the smoothing that
    # resampling adds), like the single frames'; the share after resampling is reported beside it.
    def usable_share(m):
        var_g, g_ = m["var"][1], m["E"][1]
        snr = np.where(m["ok"] & (g_ > 0), g_ / np.sqrt(np.where(var_g > 0, var_g, np.inf)), 0)
        return float((snr >= 10).mean())
    rec = st.get("merged_recorded", merged)
    usable = {"merged": usable_share(rec)}
    usable_resampled = usable_share(merged)
    g = merged["E"][1]
    best = (None, -1.0)
    for j, f in enumerate(st["aligned"]):
        z = f[1].astype(np.float32) - black[1]
        ok = ~st["clipped_aligned"][j] & (z / np.sqrt(K * np.clip(z, 0, None) + c) >= 10)
        share = float(ok.mean())
        usable[frames["file"].iloc[j]] = share
        if share > best[1]:
            best = (j, share)
    report.banner("CHECK", "7b", "share of the scene usable: not clipped and SNR >= 10 (green, per pixel)")
    usable["merged_after_resampling"] = usable_resampled
    report.say(f"Best single frame: {frames['file'].iloc[best[0]]} ({hfig.shutter_label(t[best[0]])}), "
               f"{100 * best[1]:.1f}% of blocks. Merged: {100 * usable['merged']:.1f}% (noise as recorded; "
               f"{100 * usable_resampled:.1f}% after resampling). Ê spans "
               f"{np.log2(np.percentile(g[merged['ok'] & (g > 0)], 99.9) / np.percentile(g[merged['ok'] & (g > 0)], 0.1)):.1f}"
               f" stops (0.1-99.9 percentile) against one frame's {dr_rows[0]['single']:.2f} at SNR >= 1.",
               indent=2, hang=4)
    pd.DataFrame(dict(source=list(usable), share=list(usable.values()))).to_csv(out / f"{n}_usable.csv", index=False)

    # 7c: the reference burst
    paths = [] if args.data == "sample" else meta.get_image_paths(args.reference_dir)
    if not paths:
        report.say(f"No reference burst in {report.rel(args.reference_dir)}: 7c and 7d skipped.", indent=2, hang=4)
        return dict(dynamic_range=dr, usable=usable, best_frame=best[0])
    check_lens(paths, args.expected_lens)
    scores = hdr.burst_outlier_scores(paths, black)
    scores["excluded"] = [Path(f).stem in REFERENCE_EXCLUDE for f in scores["file"]]
    changed = ~scores["excluded"] & (scores["score"] > REFERENCE_OUTLIER)
    scores["flag"] = np.where(scores["excluded"], "dropped (car)", np.where(changed, "dropped (changed)", ""))
    scores["excluded"] |= changed
    report.banner("CHECK", "7c", f"reference burst: {report.rel(args.reference_dir)}")
    report.table(["file", "shutter", "ISO", "score vs. median", "note"],
                 [[r.file, hfig.shutter_label(r.exposure_s), r.iso, f"{r.score:.2f}", r.flag]
                  for r in scores.itertuples()])
    dropped = set(scores.loc[scores["excluded"], "file"])
    keep = [p for p in paths if Path(p).name not in dropped]
    ref = hdr.reference_from_burst(keep)
    t_ref = float(scores.loc[~scores["excluded"], "exposure_s"].median())
    sigma_std, sigma_mad = bu.half_split_sigma(ref["mean_even"][1:3].mean(axis=0), ref["mean_odd"][1:3].mean(axis=0),
                                               ref["n_even"], ref["n_odd"])
    j_ref = int(np.argmin(np.abs(np.log(t / t_ref))))
    a, b, _ = hdr.common_range_pair(st["aligned"][j_ref], ref["mean"].astype(np.float32), t[j_ref], t_ref,
                                    black, levels, K)
    reg = hdr.register_reference(a, b)
    dx, dy = reg["dx"], reg["dy"]
    hfig.plot_reference_registration(a, b, reg, out / f"{n}_reference_registration.png")
    report.say(f"{ref['n']} frames averaged ({int(scores['flag'].eq('dropped (car)').sum())} dropped for the car, "
               f"{int(changed.sum())} more because they differ from the burst); burst shifts up to "
               f"{np.abs(ref['shifts']).max():.2f} px. Residual noise of the reference (even/odd halves, green): "
               f"{sigma_std:.2f} DN (std), {sigma_mad:.2f} DN (MAD). Registered to the merge's frame by "
               f"({dx:+.2f}, {dy:+.2f}) px against the {hfig.shutter_label(t[j_ref])} frame. Score: the "
               "frame's mean |difference| from the burst median over the median of those; above "
               f"{REFERENCE_OUTLIER:g} the frame is dropped as changed (a light, something moving).",
               indent=2, hang=4)
    report.table(["registration check", "value", "limit", "pass"],
                 [["phase corr. - cross-corr. (px)",
                   f"{reg['pc_dx'] - dx:+.2f}, {reg['pc_dy'] - dy:+.2f}", "0.5", "yes" if reg["agree"] else "NO"],
                  ["quadrant spread (px)", f"{reg['quad_spread_px']:.2f}", "1.0", "yes" if reg["rigid"] else "NO"],
                  ["smoothed RMS before / after", f"{reg['rms_before']:.4f} / {reg['rms_after']:.4f}",
                   "after <= before", "yes" if reg["improves"] else "NO"]])
    pd.DataFrame([reg]).to_csv(out / f"{n}_reference_registration.csv", index=False)
    if not reg["ok"]:
        report.say("The reference does not line up with the merge, so 7d would compare different parts of the "
                   "scene (biases of hundreds of percent, noise far above the model). 7d skipped. See "
                   f"{report.rel(out / f'{n}_reference_registration.png')}: a reframed tripod, a rotation or a "
                   "changed scene each fail a different check above.", indent=2, hang=4)
        scores.to_csv(out / f"{n}_reference_frames.csv", index=False)
        hfig.plot_noise_dr(t, K, c, span, dr, None, out / f"{n}_noise.png", show=args.show)
        wrote(out, n, ["dynamic_range.csv/.txt", "usable.csv", "reference_frames.csv",
                       "reference_registration.csv/.png", "noise.png (panel b empty)"])
        return dict(dynamic_range=dr, usable=usable, best_frame=best[0], registration=reg)
    # The local residual after the one global shift: rotation, zoom or parallax between the two
    # tripod set-ups leave parts of the image off even when the global shift is right.
    field = hdr.residual_shift_field(a, b, dx, dy, RESIDUAL_TILES, FLAT_SHIFT_PX)
    tiles_df = field["tiles"]
    rel_t = tiles_df[tiles_df["reliable"]]
    report.say(f"Local residual after the global shift ({RESIDUAL_TILES[0]} x {RESIDUAL_TILES[1]} tiles, px; "
               "* = estimators disagree, the largest reliable value used):", indent=2, hang=4)
    for i in range(RESIDUAL_TILES[0]):
        cells = tiles_df.iloc[i * RESIDUAL_TILES[1]:(i + 1) * RESIDUAL_TILES[1]]
        report.say("  ".join(f"{r.residual_px:5.2f}{' ' if r.reliable else '*'}" for r in cells.itertuples()),
                   indent=6, hang=6)
    report.say(f"Median {rel_t['residual_px'].median():.2f} px, largest {rel_t['residual_px'].max():.2f} px over "
               f"{len(rel_t)} reliable tiles. 7e guards against this map (at least {FLAT_SHIFT_PX:g} px), not "
               "one number.", indent=2, hang=4)
    tiles_df.to_csv(out / f"{n}_reference_residual_tiles.csv", index=False)
    # Fourier (all-pass) shift: a bilinear one blurs the reference, which lifts the dark side of
    # every edge (simulated: -2.9% bias in the darkest band) and lowers its noise below the truth.
    R4 = np.stack([bu.undo_shift(pl.astype(np.float32), dx, dy, bu.FOURIER) for pl in ref["mean"]]) \
        - black.reshape(4, 1, 1)
    D4 = np.stack([bu.undo_shift((ev - od).astype(np.float32), dx, dy, bu.FOURIER)
                   for ev, od in zip(ref["mean_even"], ref["mean_odd"])])
    # Green = mean of G1 and G2, whose noise is correlated (G1G2_RHO): the half-split difference is
    # taken on the mean itself, which includes the correlation; the prediction is scaled by 1 + rho.
    var_R = ((D4[1] + D4[2]) / 2) ** 2 / (ref["n"] * (1 / ref["n_even"] + 1 / ref["n_odd"]))
    R = (R4[1] + R4[2]) / 2
    # The merge is in light per effective second; the burst shares the bracket frame's shutter setting,
    # so its effective exposure is that frame's, scaled by any EXIF difference.
    t_ref_eff = t_ref * float(st["frames_merge"]["exposure_s"].iloc[j_ref]) / t[j_ref] if "frames_merge" in st else t_ref
    pred = (merged["E"][1] + merged["E"][2]) / 2 * t_ref_eff
    var_pred = (merged["var"][1] + merged["var"][2]) / 4 * (1 + G1G2_RHO) * t_ref_eff ** 2
    m = 8 + int(np.ceil(max(abs(dx), abs(dy), np.abs(st["shifts"]).max())))
    edge = np.zeros_like(R, bool)
    edge[m:-m, m:-m] = True
    ref_thr = float(np.mean(thr[1:3] - black[1:3])) * hdr.MERGE_TAPER_FROM
    valid = edge & merged["ok"] & (R >= hdr.DIM_ELECTRONS * K) & (R4.max(axis=0) <= ref_thr) & np.isfinite(var_pred)
    edges = np.percentile(np.log2(R[valid]), [25, 50, 75, 99])
    bands = np.where(valid, np.digitize(np.log2(np.where(valid, R, 1)), edges), -1)
    cmp_ = hdr.compare_to_reference(pred, R, var_pred, var_R, bands)
    cmp_["band"] = [BAND_NAMES[b] for b in cmp_["band"]]
    report.banner("CHECK", "7d", f"merge x {hfig.shutter_label(t_ref)} vs. the reference, green, per band (95% CI)")
    report.table(["band", "ref DN", "bias %", "noise % [95% CI]", "model %", "ratio [95% CI]", "ref %"],
                 [[r.band, f"{r.mean_dn:,.0f}", f"{r.bias_pct:+.2f}",
                   f"{r.measured_pct:.2f} [{r.measured_lo:.2f},{r.measured_hi:.2f}]", f"{r.predicted_pct:.2f}",
                   f"{r.ratio:.2f} [{r.ratio_lo:.2f},{r.ratio_hi:.2f}]", f"{r.reference_pct:.2f}"]
                  for r in cmp_.itertuples()])
    report.say("bias: the merge's brightness against the reference (an exposure-time or linearity error; its "
               "CI is in reference_check.csv). noise: the sd of (merge - reference) after removing the bias "
               "and the reference's own noise, per pixel, relative to the signal. model: the noise model's sd "
               "(merge_radiance). ref: the reference's own residual noise. ratio = noise / model: near 1 = "
               "the noise model holds; above 1 = errors it does not hold "
               "(alignment, motion, processing). Bands: quartiles of the reference brightness; blocks "
               f"near clipping, under {hdr.DIM_ELECTRONS:g} e- or within {m} px of the edge left out. CIs: "
               "bootstrap over 32 x 32 tiles.", indent=2, hang=4)
    scores.to_csv(out / f"{n}_reference_frames.csv", index=False)
    cmp_.to_csv(out / f"{n}_reference_check.csv", index=False)
    lf.generate_table([cmp_["band"].tolist(), [f"{x:,.0f}" for x in cmp_["mean_dn"]],
                       [f"{a:+.2f} [{b:+.2f}, {c:+.2f}]" for a, b, c in zip(cmp_.bias_pct, cmp_.bias_lo, cmp_.bias_hi)],
                       [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(cmp_.measured_pct, cmp_.measured_lo, cmp_.measured_hi)],
                       [f"{x:.2f}" for x in cmp_["predicted_pct"]],
                       [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(cmp_.ratio, cmp_.ratio_lo, cmp_.ratio_hi)],
                       [f"{x:.2f}" for x in cmp_["reference_pct"]]],
                      ["Band", "Ref.\\ DN", "Bias (\\%)", "Merge noise (\\%)", "Predicted (\\%)", "Meas./pred.",
                       "Ref.\\ noise (\\%)"],
                      caption=f"The radiance map against a {ref['n']}-frame tripod average at "
                              f"{hfig.shutter_label(t_ref)}, green, per band of reference brightness, 95\\% "
                              "tile-bootstrap intervals.",
                      output_path=out / f"{n}_reference_check.txt", VERBOSE=False, align="lrccccc", label="tab:reference")

    # 7e: the same comparison on flat blocks only (Q27): where a residual shift cannot add much error.
    # Choosing blocks by the reference's own gradient would favor blocks where its noise happens to be
    # smooth, and subtracting its average noise would then under-read the merge's (simulated: ratios
    # 0.1-0.9). So the blocks are chosen on the even-frame half and compared with the odd-frame half,
    # whose noise is independent of the choice; var(odd mean) = var(even - odd) (1/n_odd) / (1/n_even
    # + 1/n_odd), from the same half-split difference.
    half = lambda planes: (np.stack([bu.undo_shift(planes[k].astype(np.float32), dx, dy, bu.FOURIER)
                                     for k in (1, 2)]) - black[1:3].reshape(2, 1, 1)).mean(axis=0)
    R_even, R_odd = half(ref["mean_even"]), half(ref["mean_odd"])
    var_odd = ((D4[1] + D4[2]) / 2) ** 2 * (1 / ref["n_odd"]) / (1 / ref["n_even"] + 1 / ref["n_odd"])
    # The threshold uses the reference's variance smoothed over ~8 px: the per-pixel half-split
    # estimate is itself noisy, and choosing blocks where it happens to be large would over-subtract.
    var_odd_smooth = cv2.GaussianBlur(var_odd.astype(np.float32), (0, 0), 8)
    flat = hdr.flat_mask(R_even, var_pred + var_odd_smooth, field["magnitude"], FLAT_ERROR_SHARE)
    cmp_flat = hdr.compare_to_reference(pred, R_odd, var_pred, var_odd, np.where(flat, bands, -1))
    kept = {b: float(flat[bands == b].mean()) for b in range(len(BAND_NAMES)) if (bands == b).any()}
    cmp_flat["kept_pct"] = [100 * kept[b] for b in cmp_flat["band"]]
    cmp_flat["band"] = [BAND_NAMES[b] for b in cmp_flat["band"]]
    report.banner("CHECK", "7e", "7d on flat blocks only: is the excess noise misregistration at edges?")
    report.table(["band", "kept %", "bias %", "noise % [95% CI]", "model %", "ratio [95% CI]", "7d ratio"],
                 [[r.band, f"{r.kept_pct:.1f}", f"{r.bias_pct:+.2f}",
                   f"{r.measured_pct:.2f} [{r.measured_lo:.2f},{r.measured_hi:.2f}]", f"{r.predicted_pct:.2f}",
                   f"{r.ratio:.2f} [{r.ratio_lo:.2f},{r.ratio_hi:.2f}]",
                   f"{cmp_.set_index('band').ratio.get(r.band, np.nan):.2f}"] for r in cmp_flat.itertuples()])
    report.say(f"Flat: the local residual shift (7c map, at least {FLAT_SHIFT_PX:g} px) changes the block by at "
               f"most {FLAT_ERROR_SHARE:g} of the comparison's noise sd (hdr.flat_mask: shift x |gradient of the "
               "smoothed reference|), so "
               f"misregistration alone can raise the ratio to at most {np.sqrt(1 + FLAT_ERROR_SHARE ** 2):.2f}. "
               "Flat blocks are chosen on the even frames' mean and measured against the odd frames' "
               "mean, so the choice does not favor blocks with smooth noise. kept: share of the band's "
               "blocks that are flat. A ratio near 1 here and far above 1 in 7d: "
               "the noise model holds and 7d's excess is edges (registration, resampling). Still far above "
               "1: noise the model does not hold. Bands with under 100 flat blocks are left out.",
               indent=2, hang=4)
    cmp_flat.to_csv(out / f"{n}_reference_check_flat.csv", index=False)
    lf.generate_table([cmp_flat["band"].tolist(), [f"{x:.1f}" for x in cmp_flat["kept_pct"]],
                       [f"{x:+.2f}" for x in cmp_flat["bias_pct"]],
                       [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in
                        zip(cmp_flat.measured_pct, cmp_flat.measured_lo, cmp_flat.measured_hi)],
                       [f"{x:.2f}" for x in cmp_flat["predicted_pct"]],
                       [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in
                        zip(cmp_flat.ratio, cmp_flat.ratio_lo, cmp_flat.ratio_hi)]],
                      ["Band", "Kept (\\%)", "Bias (\\%)", "Merge noise (\\%)", "Predicted (\\%)", "Meas./pred."],
                      caption=f"As Table~\\ref{{tab:reference}}, on flat blocks only: those where the local residual "
                              f"misregistration (measured on a {RESIDUAL_TILES[0]} $\\times$ {RESIDUAL_TILES[1]} grid, at least "
                              f"{FLAT_SHIFT_PX:g} px) changes the value by at most {FLAT_ERROR_SHARE:g} of the noise sd.",
                      output_path=out / f"{n}_reference_check_flat.txt", VERBOSE=False, align="lrrcrc",
                      label="tab:reference_flat")
    # 7f: control. The bracket frame nearest the reference exposure, alone, on the same blocks: what the
    # comparison itself adds (registration, scene change between shoots, fixed pattern), with no merge.
    # The raw frame is moved onto the merge's grid by the all-pass Fourier shift, not the bilinear one
    # of the merge: no blur and its noise as recorded (variance factor 1). Fourier shifting rings next
    # to clipped pixels, so blocks within CONTROL_CLIP_GUARD px of clipping are left out.
    sx, sy = st["shifts"][j_ref]
    raw = st["planes"][j_ref]
    gpl = [bu.undo_shift(raw[c_].astype(np.float32), sx, sy, bu.FOURIER) if (sx or sy) else raw[c_].astype(np.float32)
           for c_ in (1, 2)]
    scale_j = 1.0
    k_t = t_ref / t[j_ref]
    pred_1 = ((gpl[0] - black[1]) + (gpl[1] - black[2])) / 2 * k_t
    var_1 = scale_j * sum(K * np.clip(merged["E"][c_] * t[j_ref], 0, None) + c for c_ in (1, 2)) / 4 \
        * (1 + G1G2_RHO) * k_t ** 2
    guard = np.ones((2 * CONTROL_CLIP_GUARD + 1,) * 2, np.uint8)
    use_1 = ~cv2.dilate(st["clipped_aligned"][j_ref].astype(np.uint8), guard).astype(bool)
    ctl = hdr.compare_to_reference(pred_1, R, var_1, var_R, np.where(use_1, bands, -1))
    ctl_flat = hdr.compare_to_reference(pred_1, R_odd, var_1, var_odd, np.where(use_1 & flat, bands, -1))
    ctl["band"] = [BAND_NAMES[b] for b in ctl["band"]]
    ctl_flat["band"] = [BAND_NAMES[b] for b in ctl_flat["band"]]
    by = lambda df: df.set_index("band")
    rows7f = []
    for bname in ctl["band"]:
        a_, f_ = by(ctl).loc[bname], by(cmp_flat).ratio.get(bname, np.nan)
        cf = by(ctl_flat).loc[bname] if bname in set(ctl_flat["band"]) else None
        rows7f.append(dict(band=bname, ratio=a_.ratio, ratio_lo=a_.ratio_lo, ratio_hi=a_.ratio_hi,
                           flat_ratio=np.nan if cf is None else cf.ratio, flat_lo=np.nan if cf is None else cf.ratio_lo,
                           flat_hi=np.nan if cf is None else cf.ratio_hi, bias_pct=a_.bias_pct,
                           merge_ratio=by(cmp_).ratio.get(bname, np.nan), merge_flat_ratio=f_))
    c7f = pd.DataFrame(rows7f)
    report.banner("CHECK", "7f", f"control: {frames['file'].iloc[j_ref]} ({hfig.shutter_label(t[j_ref])}) alone "
                  "vs. the reference (ratio, 95% CI)")
    report.table(["band", "bias %", "all blocks", "flat blocks", "merge, all", "merge, flat"],
                 [[r.band, f"{r.bias_pct:+.2f}", f"{r.ratio:.2f} [{r.ratio_lo:.2f},{r.ratio_hi:.2f}]",
                   "-" if not np.isfinite(r.flat_ratio) else f"{r.flat_ratio:.2f} [{r.flat_lo:.2f},{r.flat_hi:.2f}]",
                   f"{r.merge_ratio:.2f}", fmt(r.merge_flat_ratio, 2)] for r in c7f.itertuples()])
    shift_j = st["shifts"][j_ref]
    report.say(f"The same bands, blocks and reference as 7d/7e, with one frame in place of the merge (moved "
               f"({-shift_j[0]:+.2f}, {-shift_j[1]:+.2f}) px by an all-pass Fourier shift: no blur, noise as recorded; "
               f"blocks within {CONTROL_CLIP_GUARD} px of clipping left out; x {k_t:.3g} to the reference "
               "exposure). Its own noise model: shot + read, per pixel. Ratios near the merge's: the excess is in "
               "the comparison (registration, scene change between the shoots, fixed pattern: the frame and the "
               "reference see each point with different pixels), not the merge. Near 1 while the merge's are not: "
               "the merge adds it.", indent=2, hang=4)
    c7f.to_csv(out / f"{n}_reference_control.csv", index=False)
    lf.generate_table([c7f["band"].tolist(), [f"{x:+.2f}" for x in c7f["bias_pct"]],
                       [f"{a:.2f} [{b:.2f}, {c_:.2f}]" for a, b, c_ in zip(c7f.ratio, c7f.ratio_lo, c7f.ratio_hi)],
                       ["--" if not np.isfinite(a) else f"{a:.2f} [{b:.2f}, {c_:.2f}]"
                        for a, b, c_ in zip(c7f.flat_ratio, c7f.flat_lo, c7f.flat_hi)],
                       [f"{x:.2f}" for x in c7f["merge_ratio"]],
                       ["--" if not np.isfinite(x) else f"{x:.2f}" for x in c7f["merge_flat_ratio"]]],
                      ["Band", "Bias (\\%)", "Meas./pred., all", "Meas./pred., flat", "Merge, all", "Merge, flat"],
                      caption=f"Control for Tables~\\ref{{tab:reference}} and \\ref{{tab:reference_flat}}: the "
                              f"{hfig.shutter_label(t[j_ref])} bracket frame alone against the same reference, blocks "
                              "and bands. Ratios near the merge's place the excess in the comparison, not the merge.",
                      output_path=out / f"{n}_reference_control.txt", VERBOSE=False, align="lrcccc",
                      label="tab:reference_control")
    hfig.plot_noise_dr(t, K, c, span, dr, cmp_, out / f"{n}_noise.png", cmp_flat=cmp_flat, show=args.show)
    wrote(out, n, ["dynamic_range.csv/.txt", "usable.csv", "reference_frames.csv", "reference_check.csv/.txt",
                   "reference_check_flat.csv/.txt", "reference_control.csv/.txt", "reference_residual_tiles.csv",
                   "reference_registration.csv/.png", "noise.png"])
    return dict(dynamic_range=dr, usable=usable, best_frame=best[0], reference_check=cmp_, reference_check_flat=cmp_flat,
                reference_control=c7f, registration=reg)


# --------------------------------------------------------------------------------------------
# Critical path 8: global tone map
# --------------------------------------------------------------------------------------------

TONEMAP_KEY = 0.18           # Reinhard's key: the log-average luminance goes to middle gray
TONEMAP_WHITE = None         # radiance that burns out to 1; None = the plain curve, nothing reaches 1
TONEMAP_LIGHTS_PCT = 99.9    # "linear, set for the lights": this luminance percentile reaches 1
TONEMAP_CROPS = {"ornament": ORNAMENT_CROP, "ornament_zoom": ORNAMENT_ZOOM}   # sensor (row, col, h, w)


def run_tonemap(args, state):
    """Critical path 8: Reinhard's global tone map of the radiance map, beside two linear scalings.

    Reinhard et al.'s d = sY / (1 + sY) on luminance (hdr.reinhard_global), s putting the log-average
    at TONEMAP_KEY, as in Prof. James McNames' notebook A (part 4), here in color. Beside it, as in
    the notebook, two linear scalings: one that brings the lights' TONEMAP_LIGHTS_PCT percentile to
    white, one that brings the median to middle gray (the room). Check 8a measures, per curve, the
    pixels crushed to black or burned to white (sRGB code 0 or 255) and the local contrast kept
    (log-log slope of the curve, hdr.tone_slope) at the median and the 99.9th percentile.

    Writes to <output>/08_tonemap/, each name prefixed 08_: reinhard.png (8-bit sRGB, full size), tonemap.png (figure),
    tonemap.csv, tonemap.txt (LaTeX); for each crop in TONEMAP_CROPS, tonemap_<crop>.png (the
    same curves, cut to the crop, at full resolution) and reinhard_<crop>.png (8-bit). The crops
    use the whole image's curves (same s), so they match reinhard.png.
    """
    if "rgb" not in state:
        state.update(run_merge(args, state))
    rgb = state["rgb"]
    out = step_dir(args, "tonemap")
    n = STEPS["tonemap"]
    tm = hdr.reinhard_global(rgb, TONEMAP_KEY, TONEMAP_WHITE)
    Y = tm["Y"]
    pos = Y[Y > 0]
    y_med, y_hi, y_lights = np.percentile(pos, [50, 99.9, TONEMAP_LIGHTS_PCT])
    y_room = y_med / TONEMAP_KEY
    white_L = None if TONEMAP_WHITE is None else tm["s"] * TONEMAP_WHITE
    curves = {
        "linear, set for the lights": dict(img=hdr.linear_display(rgb, y_lights), f=lambda v: v / y_lights,
                                           slope=lambda v: np.where(v <= y_lights, 1.0, 0.0)),
        "linear, set for the room": dict(img=hdr.linear_display(rgb, y_room), f=lambda v: v / y_room,
                                         slope=lambda v: np.where(v <= y_room, 1.0, 0.0)),
        "Reinhard sY / (1 + sY)": dict(img=tm["rgb"],
                                       f=lambda v: hdr.reinhard_global(np.repeat(np.asarray(v, np.float32)[:, None],
                                                                                 3, axis=1), TONEMAP_KEY,
                                                                       TONEMAP_WHITE, s=tm["s"])["Ld"],
                                       slope=lambda v: hdr.tone_slope(tm["s"] * v, white_L)),
    }
    rows = []
    for name, c in curves.items():
        code = psu.linear_to_srgb(np.clip(c["img"] @ hdr.REC709, 0, 1))
        rows.append(dict(curve=name, black_pct=100 * float((code < 0.5 / 255).mean()),
                         white_pct=100 * float((code >= 254.5 / 255).mean()),
                         channel_pct=100 * float((c["img"].max(axis=-1) >= 254.5 / 255).mean()),
                         slope_median=float(c["slope"](y_med)), slope_p999=float(c["slope"](y_hi))))
    res = pd.DataFrame(rows)
    report.banner("CHECK", "8a", "global tone curves: what is lost to black and white, contrast kept")
    report.table(["curve", "black %", "white %", "a channel %", "slope, median", "slope, 99.9%"],
                 [[r.curve, f"{r.black_pct:.2f}", f"{r.white_pct:.2f}", f"{r.channel_pct:.2f}",
                   f"{r.slope_median:.2f}", f"{r.slope_p999:.3f}"] for r in res.itertuples()])
    report.say(f"s = {tm['s']:.3g} per DN/s: the log-average luminance {tm['log_average']:,.1f} DN/s goes to "
               f"{TONEMAP_KEY}. The two linear scales are {np.log2(y_lights / y_room):.1f} stops apart. black / "
               "white: luminance at sRGB code 0 / 255. a channel: pixels with R, G or B at 255, where a "
               "bright saturated color (a colored bulb) loses its hue even if its luminance fits. slope: the curve's log-log slope, the "
               "share of local contrast kept (1 = all; 0.1 = a 10% radiance step shows as 1%), at the median "
               f"({y_med:,.0f} DN/s) and 99.9th percentile ({y_hi:,.0f} DN/s) luminance.", indent=2, hang=4)
    res.to_csv(out / f"{n}_tonemap.csv", index=False)
    lf.generate_table([res["curve"].tolist(), [f"{x:.2f}" for x in res.black_pct],
                       [f"{x:.2f}" for x in res.white_pct], [f"{x:.2f}" for x in res.channel_pct],
                       [f"{x:.2f}" for x in res.slope_median], [f"{x:.3f}" for x in res.slope_p999]],
                      ["Curve", "Black (\\%)", "White (\\%)", "A channel (\\%)", "Slope, median",
                       "Slope, 99.9\\%"],
                      caption="Global tone curves on the radiance map: pixels whose luminance is lost to black "
                              "(sRGB code 0) or white (255), pixels with a color channel at 255, and the share of local contrast kept (log-log slope) at "
                              "the median and 99.9th-percentile luminance.",
                      output_path=out / f"{n}_tonemap.txt", VERBOSE=False, align="lccccc", label="tab:tonemap")
    code8 = np.round(255 * np.clip(psu.linear_to_srgb(tm["rgb"]), 0, 1)).astype(np.uint8)
    cv2.imwrite(str(out / f"{n}_reinhard.png"), cv2.cvtColor(code8, cv2.COLOR_RGB2BGR))
    hfig.plot_tonemap({f"({'abc'[k]}) {n}": c["img"] for k, n, c in zip(range(3), curves, curves.values())},
                      {n: c["f"] for n, c in curves.items()}, Y, out / f"{n}_tonemap.png", show=args.show)
    for name, (r0, c0, hh, ww) in image_crops(state).items():
        if r0 + hh > Y.shape[0] or c0 + ww > Y.shape[1]:
            report.say(f"Crop {name} ({r0}, {c0}, {hh}, {ww}) is outside the {Y.shape[0]} x {Y.shape[1]} image; "
                       "skipped.", indent=2, hang=4)
            continue
        win = np.s_[r0:r0 + hh, c0:c0 + ww]
        Yc = Y[win]
        pc = Yc[Yc > 0]
        report.say(f"Crop {name} (sensor rows {r0}:{r0 + hh}, cols {c0}:{c0 + ww}): luminance spans "
                   f"{np.log2(np.percentile(pc, 99.9) / np.percentile(pc, 0.1)):.1f} stops (0.1-99.9 "
                   f"percentile); Reinhard keeps a slope of {float(hdr.tone_slope(tm['s'] * np.median(pc), white_L)):.2f}"
                   f" at its median, {float(hdr.tone_slope(tm['s'] * np.percentile(pc, 99.9), white_L)):.3f} at "
                   "its 99.9th percentile.", indent=2, hang=4)
        cv2.imwrite(str(out / f"{n}_reinhard_{name}.png"), cv2.cvtColor(code8[win], cv2.COLOR_RGB2BGR))
        hfig.plot_tonemap({f"({'abc'[k]}) {n}": c["img"][win] for k, n, c in zip(range(3), curves, curves.values())},
                          {n: c["f"] for n, c in curves.items()}, Yc, out / f"{n}_tonemap_{name}.png", width=ww,
                          caption=f"The {name.replace('_', ' ')} crop of the radiance map under the same three curves "
                                  "as the whole image (same scales; reinhard_<crop>.png is full size). Linear "
                                  "set for the lights keeps the bulbs' color and detail but leaves the rest dark; set for the room it "
                                  "shows the room and burns the bulbs out; Reinhard's curve shows both, with little "
                                  "contrast left in the brightest areas.", show=args.show)
    crops = [f"{kind}_{c}.png" for c in image_crops(state) for kind in ("tonemap", "reinhard")
             if (out / f"{n}_reinhard_{c}.png").exists()]
    wrote(out, n, ["reinhard.png", "tonemap.png", "tonemap.csv", "tonemap.txt", *crops])
    return dict(tonemap=tm["rgb"], tonemap_check=res)


# --------------------------------------------------------------------------------------------
# Critical path 9: Mertens exposure fusion baseline
# --------------------------------------------------------------------------------------------

FUSION_CHECK_SCALE = 4       # 9b compares with OpenCV on the bracket shrunk this many times per side
FUSION_ZOOM = ORNAMENT_ZOOM  # zoom row of fusion.png (sensor = image pixels)


def run_fusion(args, state):
    """Critical path 9: exposure fusion of the aligned bracket, the baseline that skips the radiance map.

    Each aligned frame is developed at its own exposure into a display image (hdr.frame_display:
    the clip threshold at 1, white balance capped at 1, bilinear demosaic, color matrix, sRGB
    curve) and fused band by band with Mertens et al.'s weights (contrast, saturation,
    well-exposedness; hdr.mertens_weight, hdr.exposure_fusion), after Prof. James McNames'
    notebook A parts 5 and 6, here in color. Check 9a: each frame's share of the weight. Check 9b:
    the same fusion with OpenCV's settings (no blur, no floor) against cv2.createMergeMertens on
    the bracket shrunk FUSION_CHECK_SCALE times per side (the known-good comparison).

    Writes to <output>/09_fusion/, each name prefixed 09_: fused.png (8-bit, full size), fusion.png (figure), fusion_crops.png
    (the same panels for the TONEMAP_CROPS only, no whole image: for the README), fusion_<crop>.png
    and compare_<crop>.png (Reinhard vs. fused) for each crop in TONEMAP_CROPS, fusion_weights.csv,
    fusion.txt (LaTeX), fusion_opencv.csv.
    """
    if "aligned" not in state:
        state.update(run_merge(args, state))
    st = state
    frames, black, levels, aligned = st["frames"], st["black"], st["levels"], st["aligned"]
    t = frames["exposure_s"].to_numpy()
    out = step_dir(args, "fusion")
    n = STEPS["fusion"]
    gains = cal.white_balance_gains(HDR_LIGHTING)[0]
    A = cal.camera_to_srgb(cal.color_matrix(HDR_LIGHTING)[0])
    span = (hdr.clip_threshold(levels, black) - black).reshape(4, 1, 1)
    develop = lambda j: hdr.frame_display(aligned[j], black, span, gains, A)
    t0 = time.perf_counter()
    res = hdr.exposure_fusion(develop, len(aligned))
    seconds = time.perf_counter() - t0
    largest = np.bincount(res["winner"].ravel(), minlength=len(aligned)) / res["winner"].size
    wt = pd.DataFrame(dict(file=frames["file"], exposure_s=t, weight_share=res["share"], largest_share=largest))
    report.banner("CHECK", "9a", "exposure fusion: each frame's share of the weight")
    report.table(["file", "shutter", "share of weight %", "largest weight at %"],
                 [[r.file, hfig.shutter_label(r.exposure_s), f"{100 * r.weight_share:.1f}",
                   f"{100 * r.largest_share:.1f}"] for r in wt.itertuples()])
    report.say(f"{len(aligned)} aligned frames, {res['fused'].shape[1]} x {res['fused'].shape[0]}, fused in "
               f"{seconds:.0f} s ({hdr.pyramid_levels(res['fused'].shape)} pyramid levels). share: mean of the "
               "normalized weight W_j; largest: pixels where frame j has the largest weight. Weights: contrast x "
               f"saturation x well-exposedness, white balance '{HDR_LIGHTING}'.", indent=2, hang=4)
    wt.to_csv(out / f"{n}_fusion_weights.csv", index=False)
    lf.generate_table([[hfig.shutter_label(x) for x in t], [f"{100 * x:.1f}" for x in wt.weight_share],
                       [f"{100 * x:.1f}" for x in wt.largest_share]],
                      ["Shutter", "Share of weight (\\%)", "Largest weight at (\\%)"],
                      caption="Exposure fusion: each frame's share of the normalized weight, and of the pixels "
                              "where it has the largest weight.",
                      output_path=out / f"{n}_fusion.txt", VERBOSE=False, align="lcc", label="tab:fusion")

    # 9b: OpenCV's MergeMertens on a shrunk copy
    small = [cv2.resize(develop(j), None, fx=1 / FUSION_CHECK_SCALE, fy=1 / FUSION_CHECK_SCALE,
                        interpolation=cv2.INTER_AREA) for j in range(len(aligned))]
    # RGB order, not OpenCV's usual BGR: MergeMertens' contrast term converts with RGB2GRAY, so BGR
    # input swaps red and blue in its luma (mean |diff| 0.009 on this colored bracket, from that alone).
    cv_out = cv2.createMergeMertens(1.0, 1.0, 1.0).process([np.ascontiguousarray(im * 255) for im in small])
    cv_out = np.clip(cv_out, 0, 1)
    rows = []
    for name, kw in (("OpenCV's settings", dict(blur=0, floor=0)), ("notebook's (used)", {})):
        mine = hdr.exposure_fusion(lambda j: small[j], len(small), **kw)["fused"]
        d = np.abs(mine - cv_out)
        rows.append(dict(weights=name, mean_abs=float(d.mean()), p99_abs=float(np.percentile(d, 99)),
                         max_abs=float(d.max()), psnr_db=float(10 * np.log10(1 / np.mean(d ** 2)))))
    cv = pd.DataFrame(rows)
    report.banner("CHECK", "9b", f"fusion vs. OpenCV's createMergeMertens, bracket at 1/{FUSION_CHECK_SCALE} size")
    report.table(["our weights", "mean |diff|", "99% |diff|", "max |diff|", "PSNR dB"],
                 [[r.weights, f"{r.mean_abs:.4f}", f"{r.p99_abs:.4f}", f"{r.max_abs:.4f}", f"{r.psnr_db:.1f}"]
                  for r in cv.itertuples()])
    report.say("Display values 0..1. OpenCV's settings: no blur before the Laplacian, no 0.01 floor; the same "
               "pyramid depth as OpenCV. The notebook's 1 px blur and floor keep noise from counting as detail, "
               "so the used fusion differs from OpenCV by design, mostly in flat dark areas.", indent=2, hang=4)
    cv.to_csv(out / f"{n}_fusion_opencv.csv", index=False)

    code8 = np.round(255 * res["fused"]).astype(np.uint8)
    cv2.imwrite(str(out / f"{n}_fused.png"), cv2.cvtColor(code8, cv2.COLOR_RGB2BGR))
    labels = [hfig.shutter_label(x) for x in t]
    h, w = res["fused"].shape[:2]
    zoom = image_crops(st, {"zoom": FUSION_ZOOM}).get("zoom", (0, 0, min(h, 256), min(w, 256)))
    hfig.plot_fusion(res, labels, zoom, out / f"{n}_fusion.png", show=args.show)
    crops_fig = hfig.plot_fusion_crops(res, labels, {n.replace("_", " "): c for n, c in image_crops(st).items()},
                                       out / f"{n}_fusion_crops.png", show=args.show)
    reinhard = st.get("tonemap")
    if reinhard is None:
        reinhard = hdr.reinhard_global(st["rgb"], TONEMAP_KEY, TONEMAP_WHITE)["rgb"]
    reinhard = psu.linear_to_srgb(reinhard)
    written = []
    for name, (r0, c0, hh, ww) in image_crops(st).items():
        if r0 + hh > h or c0 + ww > w:
            continue
        win = np.s_[r0:r0 + hh, c0:c0 + ww]
        cv2.imwrite(str(out / f"{n}_fusion_{name}.png"), cv2.cvtColor(code8[win], cv2.COLOR_RGB2BGR))
        hfig.plot_side_by_side({"(a) merged, then Reinhard sY / (1 + sY)": reinhard[win],
                                "(b) fused, band by band (Mertens)": res["fused"][win]},
                               out / f"{n}_compare_{name}.png",
                               f"The {name.replace('_', ' ')} crop, both routes from the same aligned bracket. (a) "
                               "Radiance map, then one global curve: brightness follows the scene, but the brightest "
                               "areas keep little contrast. (b) Exposure fusion: each area from the exposures that "
                               "show it best, blended band by band; more local contrast in the lights, but the "
                               "brightness order of distant areas is not kept.", show=args.show)
        written += [f"fusion_{name}.png", f"compare_{name}.png"]
    wrote(out, n, ["fused.png", "fusion.png", *(["fusion_crops.png"] if crops_fig else []), *written,
                   "fusion_weights.csv", "fusion.txt", "fusion_opencv.csv"])
    return dict(fused=res["fused"], fusion_weights=wt, fusion_opencv=cv)


# --------------------------------------------------------------------------------------------
# Critical path 10: local tone map
# --------------------------------------------------------------------------------------------

LOCAL_STEP = 2.0             # stops between virtual exposures of the radiance map
DETAIL_SIGMA = 4.0           # px: "detail" is log luminance minus its Gaussian blur at this scale


def run_localtone(args, state):
    """Critical path 10: local tone map by exposure fusion of virtual exposures of the radiance map.

    The radiance map is exposed LOCAL_STEP stops apart (hdr.virtual_exposure_stops: from the
    exposure that puts the 99.9th-percentile luminance at mid-gray to the one that puts the 1st
    there) and the virtual exposures are fused band by band (hdr.local_tonemap_fusion), reusing
    the Mertens fusion of critical path 9 (Prof. James McNames' notebook A, parts 5 and 6). Check
    10a: the virtual exposures and their share of the weight. Check 10b: per brightness band, the
    share of fine-scale contrast kept (hdr.detail_kept) by the global Reinhard curve, this local
    map and, if critical path 9 ran, the Mertens fusion of the real bracket; and the share of the
    scene's overall range (darkest quarter to brightest 1%) each keeps.

    Writes to <output>/10_localtone/, each name prefixed 10_: local.png (8-bit, full size),
    localtone.png (the methods side by side), localtone_crops.png (the same on TONEMAP_CROPS only:
    for the README), virtual_exposures.png, local_<crop>.png and virtual_exposures_<crop>.png (the
    virtual exposures of that crop and the fused result, for the README), virtual_exposures.csv,
    detail_kept.csv, detail_kept.txt (LaTeX).
    """
    if "rgb" not in state:
        state.update(run_merge(args, state))
    st = state
    out = step_dir(args, "localtone")
    n = STEPS["localtone"]
    rgb = st["rgb"]
    t0 = time.perf_counter()
    res = hdr.local_tonemap_fusion(rgb, TONEMAP_KEY, LOCAL_STEP)
    seconds = time.perf_counter() - t0
    largest = np.bincount(res["winner"].ravel(), minlength=len(res["ks"])) / res["winner"].size
    vx = pd.DataFrame(dict(stops=res["ks"], weight_share=res["share"], largest_share=largest))
    report.banner("CHECK", "10a", "local tone map: virtual exposures of the radiance map, fused")
    report.table(["exposure", "stops vs. Reinhard's s", "share of weight %", "largest weight at %"],
                 [[str(i + 1), f"{r.stops:+.1f}", f"{100 * r.weight_share:.1f}", f"{100 * r.largest_share:.1f}"]
                  for i, r in enumerate(vx.itertuples())])
    report.say(f"{len(res['ks'])} virtual exposures {LOCAL_STEP:g} stops apart, s = {res['s']:.3g} per DN/s "
               f"(log-average at {TONEMAP_KEY}); fused in {seconds:.0f} s with the weights of check 9a. A "
               "virtual exposure is the radiance map scaled, clipped at 1 and gamma-encoded: the merge's "
               "low noise, no misalignment between exposures.", indent=2, hang=4)
    vx.to_csv(out / f"{n}_virtual_exposures.csv", index=False)

    # 10b: detail and range kept, per brightness band of the scene
    Y = rgb @ hdr.REC709
    pos = Y > 0
    edges = np.percentile(Y[pos], [25, 50, 75, 99])
    bands = np.where(pos, np.digitize(Y, edges), -1)
    reinhard = st.get("tonemap")
    if reinhard is None:
        reinhard = hdr.reinhard_global(rgb, TONEMAP_KEY, TONEMAP_WHITE)["rgb"]
    shown = {"global: Reinhard sY / (1 + sY)": reinhard,
             "local: virtual exposures, fused": psu.srgb_to_linear(res["fused"])}
    if st.get("fused") is not None:
        shown["Mertens fusion of the bracket"] = psu.srgb_to_linear(st["fused"])
    rows = []
    for name, lin in shown.items():
        Yd = np.asarray(lin, np.float32) @ hdr.REC709
        kept = hdr.detail_kept(Y, Yd, bands, DETAIL_SIGMA)
        kept = [kept[b] if b < len(kept) else np.nan for b in range(len(BAND_NAMES))]
        top = bands.max()                                   # the brightest 1%, or the brightest band there is
        lo_s, hi_s = np.median(Y[bands == 0]), np.median(Y[bands == top])
        lo_d, hi_d = np.median(Yd[bands == 0]), np.median(Yd[bands == top])
        rng_kept = float(np.log2(max(hi_d, 1e-6) / max(lo_d, 1e-6)) / np.log2(hi_s / lo_s))
        rows.append(dict(method=name, **{f"kept_{b}": float(k) for b, k in enumerate(kept)}, range_kept=rng_kept))
    dk = pd.DataFrame(rows)
    short = {"global: Reinhard sY / (1 + sY)": "global (Reinhard)", "local: virtual exposures, fused": "local (ours)",
             "Mertens fusion of the bracket": "Mertens (bracket)"}
    report.banner("CHECK", "10b", "fine-scale contrast kept, per brightness band of the scene, and range kept")
    report.table(["method", "dark 25%", "25-50%", "50-75%", "75-99%", "top 1%", "range kept"],
                 [[short[r.method], *[f"{getattr(r, f'kept_{b}'):.2f}" for b in range(5)], f"{r.range_kept:.2f}"]
                  for r in dk.itertuples()])
    report.say(f"kept: rms of (ln Y - its {DETAIL_SIGMA:g} px Gaussian blur) on the display over the same on "
               "the radiance map, per band of scene luminance (1 = all the local contrast; a clipped area 0). "
               "range kept: log2 of brightest 1% / darkest 25% medians, display over scene (1 = the scene's "
               "full range, which no display shows). A global curve trades one for the other; a local one "
               "keeps detail while compressing range. Noise counts as detail in the darkest band.",
               indent=2, hang=4)
    dk.to_csv(out / f"{n}_detail_kept.csv", index=False)
    lf.generate_table([[short[m] for m in dk["method"]], *[[f"{x:.2f}" for x in dk[f"kept_{b}"]] for b in range(5)],
                       [f"{x:.2f}" for x in dk["range_kept"]]],
                      ["Method", "Darkest 25\\%", "25--50\\%", "50--75\\%", "75--99\\%", "Brightest 1\\%",
                       "Range kept"],
                      caption=f"Share of fine-scale contrast (log luminance minus its {DETAIL_SIGMA:g} px blur) each "
                              "tone map keeps, per band of scene luminance, and the share of the scene's range "
                              "(darkest quarter to brightest 1\\%) kept on the display.",
                      output_path=out / f"{n}_detail_kept.txt", VERBOSE=False, align="lcccccc", label="tab:detail")

    code8 = np.round(255 * res["fused"]).astype(np.uint8)
    cv2.imwrite(str(out / f"{n}_local.png"), cv2.cvtColor(code8, cv2.COLOR_RGB2BGR))
    enc = {k: (psu.linear_to_srgb(np.clip(v, 0, 1)) if k != "local: virtual exposures, fused" else res["fused"])
           for k, v in shown.items()}
    H, W = res["fused"].shape[:2]
    hfig.plot_methods_grid(enc, {"whole image": (0, 0, H, W)}, out / f"{n}_localtone.png",
                           "The same radiance map shown three ways (with the Mertens fusion of the real bracket "
                           "when critical path 9 ran). Global: one curve for every pixel, so the brightest areas "
                           "lose their local contrast. Local: the radiance map exposed several times in software and "
                           "fused band by band, so each area keeps the contrast of the exposure that shows it best "
                           "while large areas are pulled toward mid-gray.", show=args.show)
    crops_fig = hfig.plot_methods_grid(enc, {c.replace("_", " "): v for c, v in image_crops(st).items()},
                                       out / f"{n}_localtone_crops.png",
                                       "Crops of the same radiance map under a global tone curve (Reinhard), a local "
                                       "tone map (virtual exposures of the radiance map, fused band by band), and "
                                       "exposure fusion of the real bracket (Mertens), at the same scale.",
                                       show=args.show)
    vx_imgs = {f"{k:+.1f} stops": hdr.virtual_exposure(rgb, res["s"], k) for k in res["ks"]}
    hfig.plot_methods_grid(vx_imgs, {"": (0, 0, H, W)}, out / f"{n}_virtual_exposures.png",
                           f"The virtual exposures fused into the local tone map: the radiance map scaled "
                           f"{LOCAL_STEP:g} stops apart, clipped at 1 and gamma-encoded, from the one that shows the "
                           "lights to the one that shows the shadows.", max_px=500, show=args.show)
    written = []
    for name, (r0, c0, hh, ww) in image_crops(st).items():
        if r0 + hh <= H and c0 + ww <= W:
            cv2.imwrite(str(out / f"{n}_local_{name}.png"), cv2.cvtColor(code8[r0:r0 + hh, c0:c0 + ww],
                                                                           cv2.COLOR_RGB2BGR))
            # The same virtual exposures on the crop alone (same s and k as the whole image), then the
            # fused result: what the local tone map starts from and what it makes of it.
            crop_rgb = rgb[r0:r0 + hh, c0:c0 + ww]
            panels = {f"{k:+.1f} stops": hdr.virtual_exposure(crop_rgb, res["s"], k) for k in res["ks"]}
            panels["fused: local tone map"] = res["fused"][r0:r0 + hh, c0:c0 + ww]
            hfig.plot_methods_grid(panels, {name.replace("_", " "): (0, 0, hh, ww)},
                                   out / f"{n}_virtual_exposures_{name}.png",
                                   f"The {name.replace('_', ' ')} crop of the radiance map exposed in software "
                                   f"{LOCAL_STEP:g} stops apart (scaled, clipped at 1, gamma-encoded), from the "
                                   "exposure that shows the brightest lights to the one that shows the shadows, and "
                                   "on the right the local tone map: those exposures fused band by band, each area "
                                   "taken mostly from the exposures that show it near mid-gray with the most "
                                   "contrast.", max_px=500, show=args.show)
            written += [f"local_{name}.png", f"virtual_exposures_{name}.png"]
    wrote(out, n, ["local.png", "localtone.png", *(["localtone_crops.png"] if crops_fig else []),
                   "virtual_exposures.png", *written, "virtual_exposures.csv", "detail_kept.csv/.txt"])
    return dict(local=res["fused"], detail_kept=dk, virtual_exposures=vx)


# --------------------------------------------------------------------------------------------
# Critical path 11: compare the outputs, failure crops
# --------------------------------------------------------------------------------------------

COMPARE_CHI = 5.0            # a block where some frame is this many noise sd from the merge counts as disagreeing


def run_compare(args, state):
    """Critical path 11: the four outputs side by side, the results table, and failure crops.

    Outputs: the best single frame developed at its own exposure (hdr.frame_display; the floor),
    the Mertens fusion of the bracket (the baseline, critical path 9), and the radiance map tone
    mapped globally (Reinhard, 8) and locally (virtual exposures fused, 10). Check 11b, the results
    table: dynamic range at SNR >= 1 (7a), share of the scene usable (7b), and per band of scene
    luminance the share of fine-scale contrast kept (hdr.detail_kept_ci, 95% tile-bootstrap
    intervals) and of the overall range. Check 11c: failure windows found automatically (hdr.pick_window):
    where frames disagree with the merge (largest share of blocks with max |chi| > COMPARE_CHI:
    motion, misalignment), the brightest light (halos, clipped color), and the noisiest shadows (what
    a tone map that lifts shadows makes of noise). compare.png is notebook A's part 7 with all four
    outputs: whole image, the most detailed dark window and the most detailed bright window.

    Writes to <output>/11c_compare/, each name prefixed 11c_: results.csv, results.txt (LaTeX),
    compare.png, compare_crops.png (its two windows without the whole frame), failures.png,
    failures.csv, chi_map.png, chi_map_crop.png (the "frames disagree" window only).
    """
    if "rgb" not in state:
        state.update(run_merge(args, state))
    if "dynamic_range" not in state:
        state.update(run_noise(args, state))
    if "fused" not in state:
        state.update(run_fusion(args, state))
    if "local" not in state:
        state.update(run_localtone(args, state))
    st = state
    out = step_dir(args, "compare")
    n = STEPS["compare"]
    frames, black, levels, K, read_e = (st[k] for k in ("frames", "black", "levels", "K", "read_e"))
    rgb, merged = st["rgb"], st["merged"]
    t = frames["exposure_s"].to_numpy()
    gains = cal.white_balance_gains(HDR_LIGHTING)[0]
    A = cal.camera_to_srgb(cal.color_matrix(HDR_LIGHTING)[0])
    span = (hdr.clip_threshold(levels, black) - black).reshape(4, 1, 1)
    best = st["best_frame"]
    reinhard = st.get("tonemap")
    if reinhard is None:
        reinhard = hdr.reinhard_global(rgb, TONEMAP_KEY, TONEMAP_WHITE)["rgb"]
    enc = {f"best single frame ({hfig.shutter_label(t[best])})": hdr.frame_display(st["aligned"][best], black, span,
                                                                                    gains, A),
           "Mertens fusion (baseline)": st["fused"],
           "merged + global (Reinhard)": psu.linear_to_srgb(np.clip(reinhard, 0, 1)).astype(np.float32),
           "merged + local (ours)": st["local"]}
    names = list(enc)

    # 11b: results table
    Y = rgb @ hdr.REC709
    pos = Y > 0
    edges = np.percentile(Y[pos], [25, 50, 75, 99])
    bands = np.where(pos, np.digitize(Y, edges), -1)
    top = int(bands.max())
    dr = st["dynamic_range"].set_index("snr")
    rows = []
    for name, img in enc.items():
        Yd = psu.srgb_to_linear(img) @ hdr.REC709
        ci = hdr.detail_kept_ci(Y, Yd, bands, DETAIL_SIGMA).set_index("band")
        lo_s, hi_s = np.median(Y[bands == 0]), np.median(Y[bands == top])
        lo_d, hi_d = np.median(Yd[bands == 0]), np.median(Yd[bands == top])
        single = name.startswith("best single")
        merged_route = name.startswith("merged")
        rows.append(dict(method=name,
                         dr_stops=dr.loc[1, "single"] if single else (dr.loc[1, "merged"] if merged_route else np.nan),
                         dr_lo=dr.loc[1, "single_lo"] if single else (dr.loc[1, "merged_lo"] if merged_route else np.nan),
                         dr_hi=dr.loc[1, "single_hi"] if single else (dr.loc[1, "merged_hi"] if merged_route else np.nan),
                         usable_pct=100 * (st["usable"][frames["file"].iloc[best]] if single
                                           else st["usable"]["merged"] if merged_route else np.nan),
                         dark_kept=ci.loc[0, "kept"], dark_lo=ci.loc[0, "lo"], dark_hi=ci.loc[0, "hi"],
                         top_kept=ci.loc[top, "kept"], top_lo=ci.loc[top, "lo"], top_hi=ci.loc[top, "hi"],
                         range_kept=float(np.log2(max(hi_d, 1e-6) / max(lo_d, 1e-6)) / np.log2(hi_s / lo_s))))
    res = pd.DataFrame(rows)
    short = dict(zip(names, ["best single frame", "Mertens (baseline)", "merged + global", "merged + local"]))
    fmt = lambda x, nd=2: "n/a" if not np.isfinite(x) else f"{x:.{nd}f}"
    report.banner("CHECK", "11b", "results: the four outputs against the radiance map (95% CI)")
    report.table(["output", "DR stops", "usable %", "detail, dark 25%", "detail, top 1%", "range"],
                 [[short[r.method], fmt(r.dr_stops), fmt(r.usable_pct, 1),
                   f"{r.dark_kept:.2f} [{r.dark_lo:.2f},{r.dark_hi:.2f}]",
                   f"{r.top_kept:.2f} [{r.top_lo:.2f},{r.top_hi:.2f}]", f"{r.range_kept:.2f}"]
                  for r in res.itertuples()])
    report.say(f"DR: stops at SNR >= 1 that the capture records (7a; intervals in 11c_results.csv); the merged "
               "rows share the radiance map's. usable: blocks not clipped and SNR >= 10 (7b). Fusion has neither: "
               f"it makes a display image, not a measurement. detail: share of fine-scale contrast kept "
               f"(rms of ln Y minus its {DETAIL_SIGMA:g} px blur, display over radiance map) in the scene's darkest "
               "quarter and brightest 1%; a clipped area keeps 0, noise counts as detail. range: log2 of brightest "
               "1% / darkest 25% medians, display over scene. The best single frame is the one with the most "
               "usable blocks.", indent=2, hang=4)
    res.to_csv(out / f"{n}_results.csv", index=False)
    lf.generate_table([[short[m] for m in res["method"]],
                       [fmt(a) if not np.isfinite(a) else f"{a:.2f} [{b:.2f}, {c:.2f}]"
                        for a, b, c in zip(res.dr_stops, res.dr_lo, res.dr_hi)],
                       [fmt(x, 1) for x in res["usable_pct"]],
                       [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(res.dark_kept, res.dark_lo, res.dark_hi)],
                       [f"{a:.2f} [{b:.2f}, {c:.2f}]" for a, b, c in zip(res.top_kept, res.top_lo, res.top_hi)],
                       [f"{x:.2f}" for x in res["range_kept"]]],
                      ["Output", "DR, SNR $\\geq$ 1 (stops)", "Usable (\\%)", "Detail, darkest 25\\%",
                       "Detail, brightest 1\\%", "Range kept"],
                      caption="The four outputs of one bracket. DR and usable share against the photon transfer "
                              "model; detail and range against the radiance map, 95\\% tile-bootstrap intervals.",
                      output_path=out / f"{n}_results.txt", VERBOSE=False, align="lccccc", label="tab:results")

    # windows: part 7 (most detailed dark and bright areas) and failures
    H, W = Y.shape
    side = int(min(256, H // 3, W // 3))
    size = (side, side)
    logY = np.log(np.maximum(Y, 1e-6)).astype(np.float32)
    m1, r0s, c0s = hdr.window_scores(logY, size)
    m2, _, _ = hdr.window_scores(logY ** 2, size)
    sd = np.sqrt(np.maximum(m2 - m1 ** 2, 0))
    pick = lambda keep: np.unravel_index(int(np.argmax(np.where(keep, sd, -np.inf))), sd.shape)
    i, j = pick(m1 <= np.quantile(m1, 0.2))
    dark_win = (int(r0s[i]), int(c0s[j]), side, side)
    i, j = pick(m1 >= np.quantile(m1, 0.95))
    bright_win = (int(r0s[i]), int(c0s[j]), side, side)
    hfig.plot_methods_grid(enc, {"whole image": (0, 0, H, W), "dark detail": dark_win, "bright detail": bright_win},
                           out / f"{n}_compare.png",
                           "The four outputs of one bracket (notebook A, part 7): the best single frame, exposure "
                           "fusion of the bracket (Mertens, the baseline), and the radiance map under a global "
                           "(Reinhard) and a local tone map (virtual exposures, fused). Rows 2 and 3: the dark and "
                           "the bright window with the most variation in log luminance, at full resolution.",
                           max_px=700, show=args.show)
    hfig.plot_methods_grid(enc, {"dark detail": dark_win, "bright detail": bright_win},
                           out / f"{n}_compare_crops.png",
                           "The four outputs of one bracket in the dark and the bright window with the most variation in "
                           "log luminance, at full resolution: the best single frame, exposure fusion of the bracket "
                           "(Mertens, the baseline), and the radiance map under a global (Reinhard) and a local tone map "
                           "(virtual exposures, fused).", show=args.show)

    _, chi_plane = hdr.frame_consistency(st["aligned"], st.get("frames_merge", frames), black, levels, merged,
                                         st["clipped_aligned"], K, read_e,
                                         var_scale=hdr.resample_variance_factor(st["shifts"], NEIGHBOR_RHO), return_map=True)
    chi = np.repeat(np.repeat(chi_plane, 2, axis=0), 2, axis=1)[:H, :W]
    g = (merged["E"][1] + merged["E"][2]) / 2
    rel = np.sqrt(np.maximum((merged["var"][1] + merged["var"][2]) / 4, 0)) / np.maximum(g, 1e-6)
    rel = np.repeat(np.repeat(np.where(merged["ok"], np.minimum(rel, 1.0), 0), 2, axis=0), 2, axis=1)[:H, :W]
    wins = {}
    wins["frames disagree"] = hdr.pick_window((chi > COMPARE_CHI).astype(np.float32), size)
    wins["brightest light"] = hdr.pick_window(logY, size, exclude=[w for w in wins.values() if w])
    wins["noisiest shadows"] = hdr.pick_window(rel, size, exclude=[w for w in wins.values() if w], valid=Y > 0)
    wins = {k: v for k, v in wins.items() if v is not None}
    loc_lin = psu.srgb_to_linear(st["local"]) @ hdr.REC709
    glob_lin = np.clip(reinhard, 0, 1) @ hdr.REC709
    frows = []
    for name, (r, c, hh, ww) in wins.items():
        win = np.s_[r:r + hh, c:c + ww]
        frows.append(dict(window=name, row=r, col=c, size=hh, max_abs_chi_median=float(np.median(chi[win])),
                          disagree_pct=100 * float((chi[win] > COMPARE_CHI).mean()),
                          merge_noise_pct=100 * float(np.median(rel[win])),
                          local_over_global=float(np.median(loc_lin[win]) / max(np.median(glob_lin[win]), 1e-6))))
    fr = pd.DataFrame(frows)
    report.banner("CHECK", "11c", f"failure windows ({side} x {side} px), found automatically")
    report.table(["window", "row, col", f"|chi| > {COMPARE_CHI:g} %", "median max|chi|", "merge noise %",
                  "local / global"],
                 [[r.window, f"{r.row}, {r.col}", f"{r.disagree_pct:.1f}", f"{r.max_abs_chi_median:.1f}",
                   f"{r.merge_noise_pct:.1f}", f"{r.local_over_global:.2f}"] for r in fr.itertuples()])
    report.say(f"|chi| > {COMPARE_CHI:g}: blocks where some frame is more than {COMPARE_CHI:g} of its noise sd from "
               "the merge (motion, misalignment, a frame reading wrong; hdr.frame_consistency). merge noise: "
               "median predicted sd / Ê. local / global: median display luminance of the local tone map over "
               "Reinhard's (above 1: the local map lifts the area, and its noise with it). If no block "
               f"passes |chi| > {COMPARE_CHI:g}, the first window is arbitrary: nothing disagrees. Look at "
               f"{n}_failures.png at full resolution before calling any of these a failure.", indent=2, hang=4)
    fr.to_csv(out / f"{n}_failures.csv", index=False)
    chi_rgb = hfig.colormap_rgb(np.clip(chi / (2 * COMPARE_CHI), 0, 1))
    panels = dict(enc)
    panels[f"max |chi| over frames (0 to {2 * COMPARE_CHI:g})"] = chi_rgb
    hfig.plot_methods_grid(panels, wins, out / f"{n}_failures.png",
                           "Failure windows, full resolution, found automatically: where frames disagree with the merge "
                           f"(right: largest |chi| over frames, yellow = {2 * COMPARE_CHI:g} noise sd or more), the "
                           "brightest light, and the shadows where the merge is noisiest. Look for: color that was never "
                           "there (channels averaging different moments), doubled edges (misalignment), halos and "
                           "flattened lights (tone maps), and noise lifted into view (local tone map).", show=args.show)
    hfig.plot_methods_grid({f"max |chi| over frames (0 to {2 * COMPARE_CHI:g})": chi_rgb}, {"": (0, 0, H, W)},
                           out / f"{n}_chi_map.png",
                           "Largest |chi| over the frames at every block: how far the frame that disagrees most is from "
                           "the merge, in its own noise sd. Edges light up when alignment is off by a fraction of a "
                           "pixel; whole objects light up when they moved.", max_px=1200, show=args.show)
    if "frames disagree" in wins:
        hfig.plot_methods_grid({"merged + local (ours)": enc["merged + local (ours)"],
                                "best single frame": next(v for k, v in enc.items() if k.startswith("best single")),
                                f"max |chi| over frames (0 to {2 * COMPARE_CHI:g})": chi_rgb},
                               {"frames disagree": wins["frames disagree"]}, out / f"{n}_chi_map_crop.png",
                               "The window where frames disagree most with the merge, at full resolution: the local tone "
                               "map, the best single frame, and the largest |chi| over the frames (yellow: a frame "
                               f"{2 * COMPARE_CHI:g} or more of its noise sd from the merge). Whole objects that light up "
                               "moved between exposures; thin lines along edges are sub-pixel misalignment.",
                               show=args.show)
    wrote(out, n, ["results.csv", "results.txt", "compare.png", "compare_crops.png", "failures.png", "failures.csv",
                   "chi_map.png", *(["chi_map_crop.png"] if "frames disagree" in wins else [])])
    return dict(results=res, failures=fr)


# --------------------------------------------------------------------------------------------
# Critical path 11: speed
# --------------------------------------------------------------------------------------------

SPEED_REPEATS = 5            # counted runs after one discarded warm-up (--repeats)


def run_speed(args, state):
    """Critical path 11: wall time of every stage and of the shipped pipeline end to end.

    The pipeline from raw files to a displayable image, stage by stage, as the steps above run it
    but without their checks and figures: load the bracket (raw files, or the committed sample),
    ladder clip masks, alignment (neighbor shifts chained, frames shifted), the inverse-variance
    merge and its color rendering, then the global (Reinhard) and local (virtual exposures,
    fused) tone maps. The Mertens fusion of the bracket, the baseline, is timed as a separate stage.
    hdr.time_pipeline runs it args.repeats + 1 times and discards the first run; check 11a gives
    mean +/- sd per stage, the slowest stage, the image size and the machine (hdr.machine_description).
    The end-to-end time is load to local tone map (what I would ship); the baseline's time is
    load, clip masks, alignment and its own fusion.

    Writes to <output>/11_speed/, each name prefixed 11_: speed.csv, speed_runs.csv, speed.txt
    (LaTeX), machine.csv.
    """
    st = load_state(args, state, verbose="planes" not in state)
    out = step_dir(args, "speed")
    n = STEPS["speed"]
    frames, black, levels, K, read_e = (st[k] for k in ("frames", "black", "levels", "K", "read_e"))
    gains = cal.white_balance_gains(HDR_LIGHTING)[0]
    A = cal.camera_to_srgb(cal.color_matrix(HDR_LIGHTING)[0])
    span = (hdr.clip_threshold(levels, black) - black).reshape(4, 1, 1)

    def load(ctx):
        if args.data == "sample":
            ctx["planes"], ctx["frames"], _ = hdr.load_bracket_sample(sample_path(args))
        else:
            ctx["planes"], ctx["frames"] = hdr.load_bracket(st["paths"])

    def clip_masks(ctx):
        ctx["clipped"] = hdr.ladder_clipped_masks(ctx["planes"], ctx["frames"], levels, black, K, read_e)

    def align(ctx):
        ref = ctx["ref"] = hdr.alignment_reference(ctx["clipped"])
        _, ctx["shifts"] = hdr.bracket_shifts(ctx["planes"], ctx["frames"], black, levels, K, ref)
        ctx["aligned"] = hdr.align_planes(ctx["planes"], ctx["shifts"])

    def merge(ctx):
        clipped = hdr.aligned_clipped_masks(ctx["aligned"], ctx["frames"], levels, black, K, read_e, ctx["shifts"])
        fr = ctx["frames"]
        if EXPOSURE_TIMES == "measured":
            pairs = hdr.exposure_ratios(ctx["aligned"], fr, black, levels, clipped)
            fr = fr.assign(exposure_s=hdr.effective_exposures(pairs, fr, ctx["ref"])["effective_s"].to_numpy())
        merged = hdr.merge_radiance(ctx["aligned"], fr, black, levels, clipped, K, read_e,
                                    method=MERGE_METHOD, var_scale=hdr.resample_variance_factor(ctx["shifts"], NEIGHBOR_RHO))
        ctx["rgb"] = hdr.radiance_rgb(merged["E"], gains, A)

    def global_tm(ctx):
        hdr.reinhard_global(ctx["rgb"], TONEMAP_KEY, TONEMAP_WHITE)

    def local_tm(ctx):
        hdr.local_tonemap_fusion(ctx["rgb"], TONEMAP_KEY, LOCAL_STEP)

    def mertens(ctx):
        hdr.exposure_fusion(lambda j: hdr.frame_display(ctx["aligned"][j], black, span, gains, A),
                            len(ctx["aligned"]))

    stages = [("load", load), ("clip masks", clip_masks), ("align", align), ("merge + color", merge),
              ("global tone map", global_tm), ("local tone map", local_tm), ("Mertens fusion (baseline)", mertens)]
    summary, raw = hdr.time_pipeline(stages, args.repeats)
    ship = ["load", "clip masks", "align", "merge + color", "local tone map"]
    base = ["load", "clip masks", "align", "Mertens fusion (baseline)"]
    kept = raw[raw["counted"]]
    for label, names in (("shipped, end to end", ship), ("baseline, end to end", base)):
        per_run = kept[kept["stage"].isin(names)].groupby("run")["seconds"].sum()
        summary = pd.concat([summary, pd.DataFrame([dict(stage=label, mean_s=per_run.mean(),
                                                         sd_s=per_run.std(ddof=1) if len(per_run) > 1 else 0.0,
                                                         min_s=per_run.min(), max_s=per_run.max(), share=np.nan)])],
                            ignore_index=True)
    summary = summary[summary["stage"] != "total"].reset_index(drop=True)
    stage_rows = summary.iloc[:len(stages)]
    shipped = stage_rows[stage_rows["stage"].isin(ship)]
    slowest = shipped.loc[shipped["mean_s"].idxmax()]
    ship_total = float(summary.loc[summary["stage"] == "shipped, end to end", "mean_s"].iloc[0])
    summary = summary.drop(columns="share")
    summary["share_of_shipped"] = np.where(summary["stage"].isin(ship), summary["mean_s"] / ship_total, np.nan)
    machine = hdr.machine_description()
    h, w = 2 * st["planes"].shape[2], 2 * st["planes"].shape[3]
    report.banner("CHECK", "11a", f"speed: {args.repeats} runs after one discarded, {len(frames)} frames, "
                                  f"{w} x {h} px")
    report.table(["stage", "mean s", "sd s", "min s", "max s", "% of shipped"],
                 [[r.stage, f"{r.mean_s:.2f}", f"{r.sd_s:.2f}", f"{r.min_s:.2f}", f"{r.max_s:.2f}",
                   f"{100 * r.mean_s / ship_total:.0f}" if r.stage in ship else ""] for r in summary.itertuples()])
    report.say(f"Slowest stage of the shipped pipeline: {slowest.stage}, {slowest.mean_s:.2f} s of "
               f"{ship_total:.2f} s ({100 * slowest.mean_s / ship_total:.0f}%). Image {w} x {h} px (demosaiced), "
               f"{len(frames)} frames of {st['planes'].shape[2]} x {st['planes'].shape[3]} px per Bayer plane. "
               f"Machine: {machine['cpu']}, {machine['logical_cores']} logical cores, {machine['os']}, Python "
               f"{machine['python']}, NumPy {machine['numpy']}, OpenCV {machine['opencv']}. Wall time "
               "(time.perf_counter), one process, CPU only; sd over the counted runs. shipped: load to local tone "
               "map; baseline: load, clip masks, align, Mertens fusion.", indent=2, hang=4)
    summary.to_csv(out / f"{n}_speed.csv", index=False)
    raw.to_csv(out / f"{n}_speed_runs.csv", index=False)
    pd.DataFrame([machine]).to_csv(out / f"{n}_machine.csv", index=False)
    lf.generate_table([summary["stage"].tolist(), [f"{m:.2f} $\\pm$ {d:.2f}" for m, d in zip(summary.mean_s, summary.sd_s)],
                       [f"{100 * m / ship_total:.0f}" if s_ in ship else "" for s_, m in zip(summary.stage, summary.mean_s)]],
                      ["Stage", "Time (s)", "Share of shipped (\\%)"],
                      caption=f"Wall time per stage, mean $\\pm$ sd over {args.repeats} runs after a discarded "
                              f"warm-up, {len(frames)} frames, {w} $\\times$ {h} px, on {machine['cpu']} "
                              f"({machine['logical_cores']} logical cores), CPU only.",
                      output_path=out / f"{n}_speed.txt", VERBOSE=False, align="lrr", label="tab:speed")
    wrote(out, n, ["speed.csv", "speed_runs.csv", "speed.txt", "machine.csv"])
    return dict(speed=summary)


# Every step's output folder and files carry its number, the critical-path item it belongs to
# (as in the check numbers: 3a, 5b, 7d, ...), so they sort in order: <output>/07_noise/07_noise.png.
STEPS = {"bracket": "03", "crops": "03b", "linearity": "04", "align": "05", "merge": "06", "noise": "07",
         "tonemap": "08", "fusion": "09", "localtone": "10", "speed": "11",
         "sample": "11b", "compare": "11c"}


def wrote(out, n, names):
    """One 'Wrote <folder>/: <n>_a, <n>_b, ...' line for a step's output files."""
    report.say(f"Wrote {report.rel(out)}/: " + ", ".join(f"{n}_{x}" for x in names), indent=2, hang=4)


def step_dir(args, name):
    """<output>/<number>_<name>/, created: one step's output folder (STEPS)."""
    out = args.output / f"{STEPS[name]}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    return out


PARTS = {"bracket": run_bracket, "crops": run_crops, "linearity": run_linearity, "align": run_align,
         "merge": run_merge, "noise": run_noise, "tonemap": run_tonemap, "fusion": run_fusion,
         "localtone": run_localtone, "compare": run_compare, "speed": run_speed, "sample": run_sample}
ON_REQUEST = {"sample", "speed"}   # steps left out of a run with no step flags (speed repeats the pipeline)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_argument_group("steps (none given = all)")
    steps.add_argument("--bracket", action="store_true",
                       help="load the bracket, clip levels, per-frame summary, bracket and focus figures")
    steps.add_argument("--linearity", action="store_true",
                       help="signal vs. exposure time on the sill and flat white patches")
    steps.add_argument("--align", action="store_true",
                       help="shift of every frame vs. a reference frame (critical path 5)")
    steps.add_argument("--merge", action="store_true",
                       help="align, then merge into a color radiance map (critical path 6)")
    steps.add_argument("--noise", action="store_true",
                       help="dynamic range, and the merge vs. the reference burst (critical path 7)")
    steps.add_argument("--tonemap", action="store_true",
                       help="global (Reinhard) tone map of the radiance map (critical path 8)")
    steps.add_argument("--fusion", action="store_true",
                       help="Mertens exposure fusion baseline, checked against OpenCV (critical path 9)")
    steps.add_argument("--localtone", action="store_true",
                       help="local tone map: virtual exposures of the radiance map, fused (critical path 10)")
    steps.add_argument("--compare", action="store_true",
                       help="results table, the four outputs side by side, failure crops (critical path 11)")
    steps.add_argument("--speed", action="store_true",
                       help="time every stage, end to end, over repeated runs (critical path 11)")
    steps.add_argument("--sample", action="store_true",
                       help="write the committed sample crops (only when asked)")
    p.add_argument("--sample-dir", type=Path, default=SAMPLE_DIR, help=f"default {SAMPLE_DIR}")
    p.add_argument("--data", choices=["full", "sample"], default="full",
                   help="full: the raw bracket in --bracket-dir; sample: the committed crop in --sample-dir "
                        f"(runs {', '.join(SAMPLE_STEPS)}; output to {SAMPLE_OUTPUT})")
    p.add_argument("--sample-crop", default="ornament_zoom", help="which committed crop --data sample loads")
    p.add_argument("--repeats", type=int, default=SPEED_REPEATS,
                   help=f"--speed: counted runs after one discarded warm-up (default {SPEED_REPEATS})")
    p.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR,
                   help=f"tripod burst for the noise reference (default {REFERENCE_DIR})")
    steps.add_argument("--crops", action="store_true",
                       help="draw where each crop is, and each crop, to adjust the crop constants")
    p.add_argument("--bracket-dir", type=Path, default=DEFAULT_BRACKET,
                   help=f"folder of one bracket's raw files (default {DEFAULT_BRACKET})")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"default {DEFAULT_OUTPUT}")
    p.add_argument("--expected-lens", default=EXPECTED_LENS,
                   help="LensModel every input must have; 'any' disables the check")
    p.add_argument("--show", action="store_true", help="also show each figure on screen")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.data == "sample" and args.output == DEFAULT_OUTPUT:
        args.output = SAMPLE_OUTPUT
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = [name for name in PARTS if getattr(args, name)]
    if args.data == "sample":
        bad = [c for c in chosen if c not in SAMPLE_STEPS + ["speed"]]
        if bad:
            raise SystemExit(f"--data sample runs {', '.join(SAMPLE_STEPS)} and speed; not {', '.join(bad)} "
                             "(they use crop positions in the full frame)")
        chosen = chosen or SAMPLE_STEPS
    chosen = chosen or [n for n in PARTS if n not in ON_REQUEST]
    state = {}
    for name in chosen:
        print(f"\n=================== {STEPS[name]} {name} ===================")
        state.update(PARTS[name](args, state) or {})
    return 0


if __name__ == "__main__":
    sys.exit(main())
