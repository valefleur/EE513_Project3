# Project 3 tracker: a bracketed-exposure [[High dynamic range imaging|HDR]] pipeline

Working document, committed with the code. Update the status column as work lands. Decisions,
verifications and "still unsure" items live in [`DECISIONS.md`](DECISIONS.md); this file holds the
plan, the photo shoots and the open questions.

Requirements below paraphrase Prof. James McNames, _Project 3: An Applied Imaging System_, EE 513,
Portland State University, Fall 2026 (Canvas), referred to as [[Project 3 assignment|the
assignment]], and my own [[Project 3 proposal|proposal]] (Track A).

**Due Thu Dec 10, 2026, 5:00 pm** (see Q1). 30 points. Camera: iPhone 16 Pro Max, 1× main camera,
Adobe Lightroom DNG, same as Projects 1 and 2.

Status: ✅ done · 🟡 started · ⬜ not started · ⏸ deferred · ❓ waiting on an answer.
Labels: **required** (the assignment or the proposal asks for it) · **optional** (improves the
grade or the write-up) · **ambitious** (the 3 ambition points; one solid item is enough).

---

## Critical path (about one day left)

Ordered by dependency. Do the **required** items in this order; skip **optional** items until the
report draft exists. The [[Scope risk|assignment's own warning]] applies: a narrow project that is
finished and honestly evaluated beats an ambitious one at 60%.

1. ✅ **Synced the Project 2 library** (Dec 9; no new code). The 12 shared modules now match
   Project 2, and `calibration`, `isp`, `isp_figures`, `metrics`, `noise_iso` and
   `sample_data` were added, along with `calibration/` and `misc/color_matrices.json` (for color).
   `noise_measurement.py` was checked line by line: the only difference was 4 redundant
   `import matplotlib.pyplot as plt` lines inside functions (already imported at the top). Every
   other Project 3–only line was also a function-local import that Project 2 had moved to the top.
   The one behaviour change is that `report.table` now warns on stderr instead of raising when a
   table is wider than 95 characters. Tests: 8 files from Project 2, minus the 11 tests that need
   `project2.py`, the COCO list or `make_figures_07.py`; 219 pass.
2. ✅ **First set: `Bracket_Dark_ISO200`** (Q3, Q11). Project 2 has its [[Photon transfer curve|PTC]]
   (K = 0.790 DN/e⁻, read noise 2.87 e⁻) and [[Dark frames|dark frames]] at ISO 200.
3. 🟡 **Bracket loaded and checked** (code and tests done Dec 9; **your turn:** run it on the real
   bracket). `uv run python project3.py --bracket` loads `--bracket-dir` (default
   `Bracket_Dark_ISO200`), sorts by EXIF `ExposureTime`, finds the [[Clipping|clip level]] per frame
   and Bayer plane, and prints the clipped and dim share per frame. It writes the bracket figure
   (notebook A, part 2) and a [[Focus check|focus check]] for each end of the bracket to
   `output/project3/bracket/`. **Look at `focus_first.png` and `focus_last.png`:** edges in the
   difference panel mean the focus moved. Paste the output into
   `misc/project3_bracket_output.txt`.
4. ⬜ [[Linearity test]] on a never-clipping patch (window sill), reusing `linearity_test.py`.
5. ⬜ [[Burst alignment|Align]] with Project 2's `burst.align_to_first` on exposure-normalized green
   (z / Δt, clipped pixels masked). Tripod sets should need about 0 px; report it.
6. ⬜ **[[Radiance map]]**: notebook A `merge` (Prof. McNames), black level from the dark frames,
   with the short-exposure [[Mains ripple|trust rule]] from Part 0. Plot (notebook A, part 3).
7. ⬜ **[[Noise propagation]] and [[Dynamic range]]**: single frame from
   `noise_measurement.dynamic_range_table`; merged by propagating the PTC model through the merge.
   SNR ≥ 1 and SNR ≥ 10, with uncertainty.
8. ⬜ **[[Global tone mapping]]**: [[Reinhard tone mapping|Reinhard]] d = sE / (1 + sE). Plot (part 4).
9. ⬜ **[[Mertens exposure fusion]] baseline**: notebook A `contrast`, `well_exposed`, `fuse`; check
   against OpenCV's `createMergeMertens`. Plots (parts 5 and 6).
10. ⬜ **[[Local tone mapping]]**: see "Order and gaps" below. Cheapest: the same `fuse` applied to
    virtual exposures made from the radiance map.
11. ⬜ Compare outputs (part 7 plot, merged vs. fused), [[Speed measurement|speed]], the CLI,
    the sample data, three failure crops, the [[Fabrication|fabrication]] paragraph.
12. ⬜ README, report (3–4 pp), statement (1 p), resume line, one PDF with the repo URL first.

---

## Order and gaps in the `project3.py` To Do list

The list is mostly in the right order. Where it is missing a required part or a dependency is out
of order:

| #   | Where in the To Do                                                                   | Problem                                                                                                                                                                                                                                                          | Fix                                                                                                                                                                                                                                                    |
| :-- | :----------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1  | Before "Best single frame baseline, get dynamic range"                               | **Missing dependency:** no step measures the noise model ([[Photon transfer curve\|PTC]] K and read noise) or the [[Black level\|black level]] at the bracket's ISO. Dynamic range at SNR ≥ 1 and the merged noise both need them.                               | Add "load calibration for the bracket ISO" right after loading the set. Reuse Project 2 `calibration/noise_model.csv` (ISO 200) and `dark_frames.csv`; for 1000 and 2000 use Project 2's `noise_iso` results.                                          |
| G2  | "Load one burst"                                                                     | **Missing:** read and sort by EXIF exposure time, check focus on the first and last frames, find the clip level per frame. The assignment calls out the focus check explicitly.                                                                                  | Add as sub-steps of loading.                                                                                                                                                                                                                           |
| G3  | "Local tone map using Laplacian pyramids, pixel by pixel, weights, plot like part 6" | **Mislabeled.** Notebook A parts 5 and 6 are [[Mertens exposure fusion\|exposure fusion]] of the bracket, which is the **baseline**, not a local tone map of the radiance map. As written, the "local tone map" and the Mertens baseline are the same algorithm. | Move pixel-by-pixel / smoothed / band-by-band into the Mertens baseline (one `fuse` function, one plot). For the local tone map, run the same `fuse` on virtual exposures of the radiance map (Ê · 2^k), or [[Durand bilateral tone mapping\|Durand]]. |
| G4  | "Global tone map … Ambition: Implement Durand"                                       | Durand's bilateral method is a **local** operator, not global.                                                                                                                                                                                                   | Move under local tone mapping.                                                                                                                                                                                                                         |
| G5  | "Ambition: robust merge for handheld set"                                            | Notebook B's [[Robust merge\|robust merge]] compares frames of the **same** exposure. The assignment says it does not handle a bracket.                                                                                                                          | Only on a same-exposure burst (Q2), or adapt it to exposure-normalized frames and say so.                                                                                                                                                              |
| G6  | "Align with … pyramids"                                                              | The proposal says alignment reuses Project 2. Project 2's phase correlation is written and tested; notebook B's pyramid search is new code to review. Both are translation-only, and the assignment reports up to 2° rotation from touching the screen.          | Start with Project 2 `align_to_first`; check rotation with `alignment_residuals`. Notebook A's `homography` only if residuals say so.                                                                                                                  |
| G7  | Missing                                                                              | **Required:** a many-frame tripod [[Reference image\|reference]] and its residual noise.                                                                                                                                                                         | Average the repeats at one exposure; `burst.half_split_noise_check` gives the residual (Q6).                                                                                                                                                           |
| G8  | Missing                                                                              | **Required:** an uncertainty on every number.                                                                                                                                                                                                                    | [[Bootstrap confidence interval\|Bootstrap]] (Part 0 functions) or [[Scene-sampling uncertainty\|tiles]] (Project 2 `metrics.py`).                                                                                                                     |
| G9  | Missing                                                                              | **Required:** say what moves and show it. In a bracket, channels clip at different exposures, so a moving or blinking object turns a color that was never there.                                                                                                 | Check the tree lights and plant (Q7); a blinking light is a ready-made failure crop.                                                                                                                                                                   |
| G10 | Missing                                                                              | **Required:** speed (mean ± spread over repeats, first run discarded, image size, CPU, slowest stage), the CLI artifact, the one-command reproduction, README items, report, statement, resume line, fabrication paragraph.                                      | See TODO and Deliverables below.                                                                                                                                                                                                                       |
| G11 | "Create sample data"                                                                 | Placed correctly, but the crop must hold both a bright and a dark region to show HDR, and the linearity patch, so it depends on choosing the crops first.                                                                                                        | Choose crops, then export with Project 2 `sample_data.export_burst_crop` (Q9).                                                                                                                                                                         |
| G12 | Missing                                                                              | Color or gray? Notebook A merges a gray 2 × 2 sum. The proposal does not say.                                                                                                                                                                                    | Q5.                                                                                                                                                                                                                                                    |

---

## Photo shoots

| #   | Capture                                           | Requirement                                                                               | Status  | Notes                                                                                                                       |
| :-- | :------------------------------------------------ | :---------------------------------------------------------------------------------------- | :------ | :-------------------------------------------------------------------------------------------------------------------------- |
| 1   | [[Linearity test]], white sheet                   | Many shutter times, steady light, tripod                                                  | ✅      | Set B, ISO 200, Nov 28, `Project3/linearity/`; `misc/shutter_speed_log_linearity_set.txt` (file-name order = capture order) |
| 1b  | Dim-end retest                                    | 1/1000 s to 1/125 s under DC or battery light, shuffled order                             | ⏸       | **optional.** Separates [[Mains ripple\|ripple]] from EXIF time error (DECISIONS.md, Part 0 open questions)                 |
| 2   | Tripod bracket(s)                                 | Fixed ISO, focus, WB; shutter varies, about 1-stop spacing, with repeats                  | 🟡 ❓   | `Burst_Dark_ISO200`, `ISO400`, `ISO1000`, `ISO2000` exist. Spacing, repeats and frame counts unknown (Q2)                   |
| 3   | Handheld bracket                                  | For alignment                                                                             | 🟡 ❓   | `Burst_Dark_ISO400_Handheld`                                                                                                |
| 4   | Dusk bracket                                      | Not in the proposal                                                                       | 🟡 ❓   | `Burst_at_Dusk_ISO10000`; purpose and ISO unknown (Q4)                                                                      |
| 5   | Many-frame tripod [[Reference image\|reference]]  | **required.** Same scene, average of many frames, residual noise reported                 | ❓      | Repeats inside a bracket set may serve (Q6)                                                                                 |
| 6   | Flat-field pairs ([[Photon transfer curve\|PTC]]) | At the bracket ISO                                                                        | ✅ / ⬜ | ISO 200: Project 2 `calibration/noise_model.csv`. ISO 1000 and 2000: Project 2 `noise_iso` (from bursts). ISO 400: none     |
| 7   | [[Dark frames]]                                   | At the bracket ISO, current Lightroom profile                                             | ✅ / ⬜ | Project 2 `Dark_Frames/ISO64, 80, 200, 1000, 2000`. ISO 400: none                                                           |
| 8   | Capture log per shoot                             | **required.** Device, app, settings, scene and light, what moved, frame count, file names | ⬜      | `misc/` next to the linearity log. One per set; the README summarizes them                                                  |
| amb | Ultra-wide bracket                                | **ambitious.** Same pipeline on the 0.5× camera with its own calibration                  | ⏸       | Project 1 has the ultra-wide geometry run                                                                                   |

---

## TODO

### Infrastructure

| Status | Label    | Task                                                                                                          | Reuse                                                                                                                       |
| :----- | :------- | :------------------------------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------- |
| ✅     | required | Sync Project 2 `my_library` and tests (critical path 1)                                                       | Project 2 repo, `my_library/` and `tests/`                                                                                  |
| 🟡     | required | `project3.py`: `build_parser`, `resolve_paths`, `--data sample/full`, constants at top, one command           | Project 1 `project1.py`, Project 2 `project2.py :: build_parser, resolve_paths, announce`                                   |
| 🟡     | required | New `my_library/hdr.py`: pyramids, merge, clip level, Reinhard, Mertens weights, `fuse`; credit Prof. McNames | Notebook A (`gaussian_pyramid`, `laplacian_pyramid`, `collapse`, `merge`, `contrast`, `well_exposed`, `fuse`, `clip_level`) |
| 🟡     | required | Tests for `hdr.py` against known-good references (see Verification plan)                                      | Project 2 test layout                                                                                                       |
| ⬜     | required | Committed sample: `.npy` crop of one bracket, under 100 MB total; one command runs on it                      | Project 2 `sample_data.export_burst_crop`, `load_burst_sample`                                                              |
| 🟡     | required | LaTeX tables to `.txt` under `output/project3/`                                                               | `latex_formatter.generate_table`                                                                                            |
| 🟡     | optional | Tables as CSV via pandas; stdout wrapped at 95 characters (`report.WIDTH` set to 95)                                                     | `report.say`, `report.table`                                                                                                |

### Data and calibration

| Status | Label    | Task                                                                                                                                     | Reuse                                                                                |
| :----- | :------- | :--------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------- |
| ✅     | required | Choose the set and the ISO (Q2, Q3)                                                                                                      |                                                                                      |
| 🟡     | required | Load the bracket as RGGB planes or green in DN; sort by EXIF `ExposureTime`                                                              | `burst.load_rggb_planes_dn`, `image_metadata.raw_metadata`                           |
| 🟡     | required | Focus check: first and last frame, full zoom                                                                                             | `burst_figures.plot_crop_panels`                                                     |
| 🟡     | required | Black level and noise model at the bracket ISO                                                                                           | Project 2 `calibration.load_calibration`, `black_levels`, `read_noise_floor`         |
| 🟡     | required | Clip level per frame (ceiling near 4077 DN, not 4095)                                                                                    | Notebook A `clip_level`; Part 0 `collect_levels(clip_level=0.99)`                    |
| ⬜     | required | Crops: ornament (r 738, c 525, 1020²), flat white (r 668, c 3684, 254 × 240), sill (r 2094, c 2298, 119 × 435, both sides of the branch) | `linearity_test.patch_slices`                                                        |
| ⬜     | required | Linearity on the sill patch; the exposure where it stops being linear; is the set usable                                                 | `linearity_test.fit_linearity`, `bootstrap_fit_ci`, `analyze_curves`, `plot_results` |
| ⬜     | required | Capture log per set                                                                                                                      | `misc/shutter_speed_log_linearity_set.txt` format                                    |
| 🟡     | required | Plot the bracket with clipped and dark pixels marked (notebook A, part 2)                                                                | Notebook A `marked`                                                                  |

### Alignment

| Status | Label     | Task                                                                                          | Reuse                                                                 |
| :----- | :-------- | :-------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------- |
| ⬜     | required  | Align on exposure-normalized green (z / Δt), clipped and dark pixels masked; report shifts    | `burst.align_to_first`, `estimate_shift`, `crosscheck_shifts_skimage` |
| ⬜     | required  | Check for rotation (residual after translation)                                               | `burst.alignment_residuals`                                           |
| ⬜     | optional  | [[Gaussian pyramid\|Pyramid]] coarse-to-fine alignment (notebook B, part 2), as a cross-check | Notebook B `gaussian_pyramid`, `align`                                |
| ⬜     | optional  | [[Homography]] alignment for the handheld set if rotation shows up                            | Notebook A `homography`                                               |
| ⏸      | ambitious | [[Robust merge]] (notebook B, part 4) on a same-exposure handheld burst (G5)                  | Notebook B `robust_merge`                                             |

### Merge, noise and dynamic range

| Status | Label    | Task                                                                                                                  | Reuse                                                                            |
| :----- | :------- | :-------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------- |
| ⬜     | required | [[Radiance map]] Ê = Σ z / Σ Δt over unclipped exposures; plot (part 3)                                               | Notebook A `merge`                                                               |
| ⬜     | required | Apply the trust rule: down-weight or drop exposures under about 8 ms under a mains lamp                               | DECISIONS.md Part 0                                                              |
| ⬜     | required | Single-frame [[Dynamic range]] at SNR ≥ 1 and ≥ 10, best frame, with uncertainty                                      | `noise_measurement.dynamic_range_table`, `dynamic_range_at_snr`, `signal_at_snr` |
| ⬜     | required | Merged noise by [[Noise propagation\|propagating]] shot + read noise through the merge; merged DR at SNR ≥ 1 and ≥ 10 | Notebook A "How much less noise?" cell; `dynamic_range_at_snr`                   |
| ⬜     | required | Merged noise vs. the many-frame tripod reference, with the reference's residual noise                                 | `burst.half_split_noise_check`, `metrics.psnr_with_uncertainty`                  |
| ⬜     | optional | [[Inverse-variance weighting\|Inverse-variance weights]] instead of Σz / Σt (they are the same for pure shot noise)   |                                                                                  |

### Tone mapping and baselines

| Status | Label     | Task                                                                                                                             | Reuse                                                                 |
| :----- | :-------- | :------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------- |
| ⬜     | required  | Best single frame, tuned single-exposure development (the floor)                                                                 | Project 2 `isp.run_pipeline`, `exposure_for`, `tone_curve`            |
| ⬜     | required  | [[Global tone mapping\|Global]]: [[Reinhard tone mapping\|Reinhard]], s · exp(mean ln Ê) = 0.18; plot (part 4)                   | Notebook A, part 4                                                    |
| ⬜     | required  | [[Mertens exposure fusion]] baseline: weights (part 5), pixel by pixel / smoothed / [[Laplacian pyramid\|band by band]] (part 6) | Notebook A `contrast`, `well_exposed`, `fuse`                         |
| ⬜     | required  | [[Local tone mapping\|Local]]: `fuse` on virtual exposures of Ê (G3)                                                             | the same `fuse`                                                       |
| ⬜     | required  | Say which tone map I would ship, and why                                                                                         |                                                                       |
| ⏸      | ambitious | [[Durand bilateral tone mapping\|Durand]]: bilateral base / detail split of log Ê                                                | `cv2.bilateralFilter`                                                 |
| ⬜     | optional  | Color: merge each Bayer plane with the same weights, then demosaic, WB, CCM (Q5)                                                 | Project 2 `isp.demosaic_planes`, `white_balance_rgb`, `color_correct` |

### Evaluation, speed, failures

| Status | Label    | Task                                                                                                                         | Reuse                                              |
| :----- | :------- | :--------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------- |
| ⬜     | required | Results table: single frame, Mertens, merged + global, merged + local; DR in stops and dB, flat-region noise, local contrast | `noise_measurement.stops_to_db`, `latex_formatter` |
| ⬜     | required | Part 7 plot: merged vs. fused (no window/room split)                                                                         | Notebook A, part 7                                 |
| ⬜     | required | [[Speed measurement\|Speed]]: per stage and end to end, mean ± spread, first run discarded, image size, CPU, slowest stage   | Project 2 `runtime_summary`                        |
| ⬜     | required | Three or more failure crops at full resolution (moving or blinking objects, clipping seams, halos, ghosting)                 | `burst_figures.plot_crop_panels`, `crop_figures`   |
| ⬜     | required | [[Fabrication]] paragraph: where the merge or the tone map invents or erases detail, and how I checked                       |                                                    |

### Ambition (pick one; Q12)

| Status | Label     | Task                                                                                  |
| :----- | :-------- | :------------------------------------------------------------------------------------ |
| ⏸      | ambitious | [[Robust merge]] on a handheld same-exposure burst, with the ghost shown and removed  |
| ⏸      | ambitious | Durand local tone map, compared with the fusion-based one                             |
| ⏸      | ambitious | Run the pipeline on a second ISO (e.g. 200 and 2000) and show how the DR gain changes |
| ⏸      | ambitious | Ultra-wide camera with its own calibration (named in the assignment)                  |

---

## Verification plan (tests vs. a known-good answer)

Each new core function gets a test against something independent. Record results in DECISIONS.md.

| Function                       | Compared against                                                                                                                  |
| :----------------------------- | :-------------------------------------------------------------------------------------------------------------------------------- |
| `laplacian_pyramid`/`collapse` | Exact rebuild to float rounding (notebook A, part 1)                                                                              |
| `merge`                        | Synthetic bracket with known E (notebook A `simulated_bracket` or `psu.simulate_capture`): E recovered within the predicted noise |
| merged noise propagation       | Monte Carlo over many simulated brackets: predicted vs. measured standard deviation                                               |
| merged DR                      | Analytic: with no clipping, DR gain = log2(Δt_max / Δt_min) when read noise dominates the dark end                                |
| Reinhard                       | Closed form: log-average maps to 0.18 / 1.18 before gamma; monotonic                                                              |
| Mertens `fuse`                 | OpenCV `cv2.createMergeMertens` on the same images (expect close, not equal: different constants)                                 |
| alignment                      | Known synthetic shifts (Project 2 test already does this); add an exposure-scaled copy                                            |
| clip level                     | Synthetic frame with a known plateau                                                                                              |

---

## Deliverables

| Status | Label    | Item                                                                                                                                                                                              |
| :----- | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ⬜     | required | Public repo README: problem, method, results table, one-command reproduction, pipeline diagram (mermaid exists), before/after image, capture description                                          |
| ⬜     | required | Report, 3–4 pages: baseline comparison, operating point, speed, failure analysis, three or more crops; every number with what it was measured against and an uncertainty                          |
| ⬜     | required | Runnable artifact: CLI that processes a folder of DNGs (or the committed `.npy` sample) and writes the radiance map and both tone maps                                                            |
| ⬜     | required | One-page decisions-and-verification statement (from DECISIONS.md)                                                                                                                                 |
| ⬜     | required | Resume line, **written by me**. Assignment's pattern: "Implemented a burst HDR pipeline with alignment, merging, and local tone mapping, evaluated against a tripod reference on my own captures" |
| ⬜     | required | One PDF: report + statement + resume line, repo URL on page 1                                                                                                                                     |
| ⬜     | required | Commit history across the weeks; repository under 100 MB                                                                                                                                          |

---

## Open questions (answer inline)

Answer under each question; I will move answered ones into DECISIONS.md.

**Q1. Deadline.** The assignment says Thu Dec 10, 5:00 pm, about 26 hours from now. Is that still
the deadline, or is there an extension? It decides how much of the **optional** list is cut.

> A: I need to shoot for that deadline, but there is a few hours margin. It should be turned in
> before I go to bed that night.

**Q2. What is in each `Burst_*` set?** The To Do measures linearity against exposure time on them,
so they look like brackets (fixed ISO, varying shutter), but the names say "Burst". For each: frame
count, shutter range and spacing, repeats per shutter, tripod or not, and is there a capture log?

> A: Hmm, I slightly misunderstood the required captures. Everything labled `Burst_*` is actually
> an exposure bracket taken from 1 s to 1/8000 s in steps of 1/2^n plus 1/10000 s for good measure.
> Unfortunately, I did not take a burst of several at a single exposure; I will have to do that tonight.
> I have renamed the directories for accuracy & clarity.

> The scene is of a single shiny/reflective Christmas tree ornament in a lit up tree (steady colored
> lights; no blinking) in the foreground looking out a window to a lit porch and a street light (both
> lights indirect) with plants in the mid-ground and porch structure in the background.

**Q3. Which set first?** The To Do says `Burst_Dark_ISO400`. I recommend `Burst_Dark_ISO200`:
Project 2 already has its PTC and dark frames, so nothing new needs shooting or fitting. ISO 400
needs both. OK to switch?

> A: Yeah, let's switch to `Burst_Dark_ISO200`

**Q4. ISO names.** `Burst_at_Dusk_ISO10000` and the To Do's "ISO21000": typos? What is the dusk set
for?

> A: "ISO21000" was a typo; fixed. `Burst_at_Dusk_ISO10000` is a set I took early to practice and as
> an experiment since the sky was getting darker as the bracket was taken by hand (so maybe 4 to 15 sec
> between shots). It's probably more of an ambition item that I won't get to in the limited time frame.

**Q5. Gray or color?** Gray (green plane or 2 × 2 sum, like notebook A) is fastest. Color merges each
Bayer plane with the same weights and reuses Project 2's ISP for display. Which?

> A: As tempting as gray-scale is for speed, I probably should do color. The direct lighting in the
> scene (the tree lights) are colored and would aesthetically benefit (plus I secretly think that's
> what the professor is hoping for from this open-ended project).

**Q6. The many-frame tripod reference.** Which frames: repeats at one shutter time inside a bracket
set, or a separate burst? How many?

> A: None of the shutter times repeat (except across ISOs, which isn't what we want here). I will
> take those tonight. I've already re-setup the tripod for the new shoot and will re-setup the flat
> white at shoot time (approximately 6:20 PM); the rest of the scene stayed static (except maybe a
> neighbor's car or two in the distance).

> Except the set labed handheld, all images were taken with a tripod. There is a little shifting so
> alignment is needed, but it is minor. This will also apply to tonight's shoot (unless I say
> otherwise).

**Q7. What moves?** Do any tree lights blink or twinkle? Did the plant move? Anything else?

> A: I don't think anything moved. There might be a neighbor's garagedoor that opens half way
> through one ISO set, but it is couple hundred meters away and well out of focus.

**Q8. Lighting.** Were the brackets lit by a mains lamp? If so, the short-exposure trust rule from
Part 0 applies to the bright end of the bracket.

> A: No, the overhead lighting powered by the mains was off. The lights in the tree came attached
> the to tree. They are technically powered off wall power and may very well be LED, but I visually
> looked at some zoomed in shots taken at 1/10000 and 1/8000 sec and I don't see signs of flickering,
> rolling shutter, etc.

**Q9. Sample crop.** One crop that holds a bright region, a dark region and the sill patch? Or the
1020 × 1020 ornament crop alone?

> A: The ornament crop has bright and dark regions.

**Q10. Alignment.** OK to start with Project 2's tested phase correlation and add notebook B's
pyramid only as a cross-check (G6)?

> A: Yes, let's start with Project 2's alignment.

**Q11. Bracket ISO decision in DECISIONS.md (64 vs. 200).** The sets were shot at 200 to 2000.
Close it as "decided by the captures"?

> A: Let's use ISO 200. I took `Project3/linearity` flat field images at ISO 200, got dark
> frames at ISO 200 for Project 2, and took an exposure bracket at ISO 200.

> The Lightroom "raw" file processing settings were the same for Projects 2 and 3.

**Q12. Ambition item.** Which one (see Ambition table)?

> A: I would like to do the robust merge if possible. I will try to get a burst at the same ISO 200
> either by hand or with movement in the corner of the frame this evening.

> Barring that, I should go for running it on another bracket at a different ISO for time.

**Q13. Black level.** Project 2's measured dark-frame black (≈ 527.5 DN at ISO 200 and 1000) or the
declared 528? Measured is what Projects 1 and 2 used.

> A: Use what was measured in Project 2.

---

## Reuse map (where each piece already exists)

| Need                              | Existing code                                                                                            |
| :-------------------------------- | :------------------------------------------------------------------------------------------------------- |
| Raw loading, metadata, lens check | `image_metadata.raw_metadata`, `get_image_paths`, `assert_one_camera`; Project 2 `check_lens`            |
| Bayer planes in DN                | Project 2 `burst.load_rggb_planes_dn`, `rggb_planes`, `planes_to_rgb`                                    |
| Alignment                         | `burst.estimate_shift`, `align_to_first`, `apply_shifts`, `alignment_residuals`                          |
| Burst average, residual noise     | Project 2 `burst.average_burst_planes`, `half_split_sigma`, `half_split_noise_check`                     |
| Noise model, DR                   | `noise_measurement.measure_ptc`, `dynamic_range_table`, `dynamic_range_at_snr`, `stops_to_db`            |
| Calibration files                 | Project 2 `calibration/` and `calibration.load_calibration`                                              |
| Linearity, bootstrap              | `linearity_test.fit_linearity`, `bootstrap_fit_ci`, `bootstrap_patch_ci`                                 |
| ISP for display                   | Project 2 `isp.run_pipeline`, `demosaic_planes`, `white_balance_rgb`, `color_correct`, `tone_curve`      |
| Metrics with uncertainty          | Project 2 `metrics.psnr_with_uncertainty`, `ssim_with_uncertainty`, `psnr_difference`                    |
| Crop figures                      | `burst_figures.plot_crop_panels`, `crop_figures.plot_crop_comparison`                                    |
| Sample data                       | Project 2 `sample_data.export_burst_crop`, `load_burst_sample`                                           |
| Printing and LaTeX                | `report.say`, `report.table`, `latex_formatter.generate_table`, `latex_pm`                               |
| CLI layout                        | Project 1 `project1.py`, Project 2 `project2.py :: build_parser, resolve_paths, main`                    |
| HDR algorithms                    | Notebook A (merge, pyramids, Reinhard, Mertens), notebook B (pyramid align, robust merge), Prof. McNames |

---

## Talking points (fill in as numbers arrive)

- **The DNG is linear where it counts**: exponent 0.990 [0.966, 1.008], fitted black 527.2 DN vs.
  dark frames 527.4 DN, residual ≤ 0.51% of full scale (Part 0, Set B, ISO 200).
- **But not at the dim end under a mains lamp**: up to +13.3% error at 2 ms; cause open
  ([[Mains ripple|ripple]] vs. EXIF time). The merge divides by Δt, so this lands in the brightest
  regions of the radiance map.
- **The files are not unprocessed raw**: lag-1 [[Neighbor correlation|neighbor correlation]] of the
  noise ≈ −0.08 in both sets, unchanged by the Lightroom setting.
- Single-frame vs. merged DR: _TODO_.
- Which tone map I would ship: _TODO_.

---

## Done log

- 2026-12-09: Tracker created from the `project3.py` To Do, the assignment and the proposal.
- 2026-12-09: Project 2 library, calibration files and library tests synced; 219 tests pass.
- 2026-12-09: Critical path 3 written: `project3.py --bracket`, `my_library/hdr.py`,
  `my_library/hdr_figures.py`, `tests/test_hdr.py` (16 tests); 235 tests pass. Waiting on the
  real-data run.
- 2026-12-09: Decided: no `results.json` for Project 3 (not asked for by the assignment); `results.py` removed. Numbers go to CSV and LaTeX `.txt` instead.
