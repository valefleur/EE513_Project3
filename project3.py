"""EE 513 Project 3: a bracketed-exposure HDR pipeline (Track A, computational photography).

    uv run python project3.py                # every implemented step (the one command)
    uv run python project3.py --bracket      # only: load the bracket, clip levels, focus check
    uv run python project3.py --help         # all options

Layout follows EE513_Project1/project1.py and EE513_Project2/project2.py: defaults are named
constants at the top, and each step is a run_* function. PROJECT3_TRACKER.md tracks status and
DECISIONS.md the decisions and verification.

Steps:
    bracket  Load one bracket (--bracket-dir), sort it by EXIF exposure time, find the clip
             level per frame and Bayer plane, summarize clipped and dim pixels per frame, plot
             the bracket (notebook A, part 2), and zoom both ends against the middle frame for
             focus.

[Assignment] = Professor James McNames, "Project 3: An Applied Imaging System," EE 513,
Portland State University, Fall 2026 (Canvas). HDR methods follow his Lecture 14 notebooks
(14_computational_photography_a.ipynb and _b.ipynb), credited in my_library/hdr.py.
Written with help from Claude Opus 5.5 (Anthropic).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import my_library.calibration as cal
import my_library.hdr as hdr
import my_library.hdr_figures as hfig
import my_library.image_metadata as meta
import my_library.latex_formatter as lf
import my_library.report as report

DEFAULT_IMAGES = Path("images/iPhone16/Lightroom")
PROJECT3_IMAGES = DEFAULT_IMAGES / "Project3"
BRACKET_SET_NAMES = ["Bracket_at_Dusk_ISO10000", "Bracket_Dark_ISO200", "Bracket_Dark_ISO400",
                     "Bracket_Dark_ISO400_Handheld", "Bracket_Dark_ISO1000", "Bracket_Dark_ISO2000"]
DEFAULT_BRACKET = PROJECT3_IMAGES / "Bracket_Dark_ISO200"   # Q3: ISO 200 has a PTC and dark frames
DEFAULT_OUTPUT = Path("output/project3")
# Every input must come from the Project 1 camera (LensModel in the DNG).
EXPECTED_LENS = "iPhone 16 Pro Max back camera 6.765mm f/1.78"
# Fallback black level if calibration/ has no dark frames: Project 1's measured value (Q13).
BLACK_LEVEL_DN = 527.45
FOCUS_CROP = 128         # plane px per side of the focus-check window (256 x 256 sensor px)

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
    """A table cell: '-' for NaN, else the number to `digits` decimals."""
    return "-" if not np.isfinite(x) else f"{x:.{digits}f}"


def run_bracket(args):
    """Critical-path item 3: load the bracket, clip levels, per-frame summary, bracket and focus figures.

    Writes to <output>/bracket/: bracket_frames.csv, bracket_frames.txt (LaTeX), bracket.png,
    focus_first.png, focus_last.png.

    Returns
    -------
    dict with planes (N, 4, h, w) DN, frames, levels, black, K for the next steps.
    """
    out = args.output / "bracket"
    out.mkdir(parents=True, exist_ok=True)
    paths = meta.get_image_paths(args.bracket_dir)
    if not paths:
        raise SystemExit(f"no raw files in {report.rel(args.bracket_dir)}")
    lens = check_lens(paths, args.expected_lens)
    planes, frames = hdr.load_bracket(paths)
    iso, white = int(frames["iso"].iloc[0]), float(frames["white_level"].iloc[0])
    calib = cal.load_calibration()
    black, black_src = cal.black_levels(calib, iso, BLACK_LEVEL_DN)
    K, K_sd, K_src = hdr.conversion_gain(calib, iso, paths[0], float(np.mean(black)), white)
    per_frame, levels = hdr.bracket_clip_levels(planes, white)
    summary = hdr.bracket_summary(planes, frames, levels, black, K)

    t = frames["exposure_s"].to_numpy()
    steps = np.log2(t[1:] / t[:-1])
    report.say(f"Bracket: {report.rel(args.bracket_dir)}, {len(frames)} frames, ISO {iso}, {lens}", indent=2, hang=4)
    report.say(f"Shutter {hfig.shutter_label(t[0])} to {hfig.shutter_label(t[-1])}: "
               f"{np.log2(t[-1] / t[0]):.1f} stops; spacing {steps.min():.2f} to {steps.max():.2f} stops",
               indent=2, hang=4)
    report.say(f"Planes {planes.shape[2]} x {planes.shape[3]} per Bayer channel; black "
               f"{', '.join(f'{b:.2f}' for b in black)} DN ({black_src})", indent=2, hang=4)
    report.say(f"K = {K:.4f}" + (f" +/- {K_sd:.4f}" if np.isfinite(K_sd) else "") + f" DN/e- ({K_src})",
               indent=2, hang=4)

    report.banner("CHECK", "3a", "clip level per frame and Bayer plane (DN; '-' = did not clip)")
    rows = [[hfig.shutter_label(ti), *(fmt(v, 0) for v in pf)] for ti, pf in zip(t, per_frame)]
    rows += [None, ["bracket", *(fmt(v, 0) for v in levels)]]
    report.table(["shutter", "R", "G1", "G2", "B"], rows)
    report.say(f"Declared white level {white:.0f} DN. The bracket's clip levels sit "
               f"{white - levels.max():.0f} to {white - levels.min():.0f} DN below it; pixels within "
               f"{hdr.CLIP_MARGIN_DN} DN of a plane's level count as clipped.", indent=2, hang=4)

    report.banner("CHECK", "3b", "per frame: clipped, dim (under "
                  f"{hdr.DIM_ELECTRONS:g} e- per pixel), median signal")
    report.table(["file", "shutter", "stops", "clipped %", "dim %", "median e-"],
                 [[r.file, hfig.shutter_label(r.exposure_s), f"{r.stops:.2f}", fmt(r.clipped_pct),
                   fmt(r.dim_pct), fmt(r.median_e)] for r in summary.itertuples()])

    table = summary.join(pd.DataFrame(per_frame, columns=[f"clip_{c}_dn" for c in ("R", "G1", "G2", "B")]))
    table.to_csv(out / "bracket_frames.csv", index=False)
    lf.generate_table(
        [summary["file"].tolist(), [hfig.shutter_label(x) for x in summary["exposure_s"]],
         [f"{x:.2f}" for x in summary["stops"]], [fmt(x) for x in summary["clipped_pct"]],
         [fmt(x) for x in summary["dim_pct"]], [fmt(x) for x in summary["median_e"]]],
        ["File", "Shutter", "Stops", "Clipped (\\%)", "Dim (\\%)", "Median (e$^-$)"],
        caption=f"The ISO {iso} bracket, shortest to longest exposure. Clipped: any Bayer plane within "
                f"{hdr.CLIP_MARGIN_DN} DN of its measured clip level. Dim: under {hdr.DIM_ELECTRONS:g} "
                f"electrons per pixel, with K = {K:.3f} DN/e$^-$.",
        output_path=out / "bracket_frames.txt", VERBOSE=False, align="lrrrrr", label="tab:bracket")

    hfig.plot_bracket(planes, frames, levels, black, K, out / "bracket.png", show=args.show)
    windows = {end: hfig.plot_focus_check(planes, frames, black, levels, K, end, out / f"focus_{end}.png",
                                          size=FOCUS_CROP, show=args.show) for end in ("first", "last")}
    report.say("Focus check (look at these before trusting the bracket): "
               + "; ".join(f"{end} frame vs. {frames['file'].iloc[ref]} "
                           f"({hfig.shutter_label(frames['exposure_s'].iloc[ref])}), window at sensor row "
                           f"{2 * r}, col {2 * c}" for end, (r, c, ref) in windows.items()), indent=2, hang=4)
    report.say(f"Wrote {report.rel(out)}/: bracket_frames.csv, bracket_frames.txt, bracket.png, "
               "focus_first.png, focus_last.png", indent=2, hang=4)
    return dict(planes=planes, frames=frames, levels=levels, black=black, K=K)


PARTS = {"bracket": run_bracket}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_argument_group("steps (none given = all)")
    steps.add_argument("--bracket", action="store_true",
                       help="load the bracket, clip levels, per-frame summary, bracket and focus figures")
    p.add_argument("--bracket-dir", type=Path, default=DEFAULT_BRACKET,
                   help=f"folder of one bracket's raw files (default {DEFAULT_BRACKET})")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help=f"default {DEFAULT_OUTPUT}")
    p.add_argument("--expected-lens", default=EXPECTED_LENS,
                   help="LensModel every input must have; 'any' disables the check")
    p.add_argument("--show", action="store_true", help="also show each figure on screen")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    chosen = [name for name in PARTS if getattr(args, name)] or list(PARTS)
    for name in chosen:
        print(f"\n=================== {name} ===================")
        PARTS[name](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
