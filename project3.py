# project3.py

import argparse
import sys
from pathlib import Path

DEFAULT_IMAGES = Path("images/iPhone16/Lightroom")
PROJECT3_IMAGES = DEFAULT_IMAGES / "Project3"
BRACKET_SET_NAMES = ["Bracket_at_Dusk_ISO10000", "Bracket_Dark_ISO200", "Bracket_Dark_ISO400", "Bracket_Dark_ISO400_Handheld", "Bracket_Dark_ISO1000", "Bracket_Dark_ISO2000"]
DEFAULT_OUTPUT = Path("output/project3")


def main(argv=None):
    """
    To Do:
    - Load one bracket of images from a single set
        - Start with "Bracket_Dark_ISO400"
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
    # args = build_parser().parse_args(argv)
    # resolve_paths(args)
    # if args.demo:
    #     return run_demo(args)

    # if args.no_results:
    #     print(f"\n--no-results: {report.rel(args.results)} not written")
    #     results, _ = res.load(args.results)
    #     results.update(entries)
    # else:
    #     results = res.update(entries, path=args.results)
    #     print(f"\nWrote {len(entries)} entries to {report.rel(args.results)}")
    # res.print_todo(results, label=report.rel(args.results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
