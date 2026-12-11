# Project 3 tracker: a bracketed-exposure [[High dynamic range imaging|HDR]] pipeline

Working document, committed with the code. Update the status column as work lands. Decisions,
verifications and "still unsure" items live in [`DECISIONS.md`](DECISIONS.md); this file holds the
plan, the photo shoots and the open questions.

Requirements below paraphrase Prof. James McNames, _Project 3: An Applied Imaging System_, EE 513,
Portland State University, Fall 2026 (Canvas), referred to as [[Project 3 assignment|the
assignment]], and my own [[Project 3 proposal|proposal]] (Track A).

**Due Thu Dec 10, 2026, 5:00 pm**, with a few hours of margin: submit before bed (Q1). 30 points. Camera: iPhone 16 Pro Max, 1× main camera,
Adobe Lightroom DNG, same as Projects 1 and 2.

Status: ✅ done · 🟡 started · ⬜ not started · ⏸ deferred · ❓ waiting on an answer.
Labels: **required** (the assignment or the proposal asks for it) · **optional** (improves the
grade or the write-up) · **ambitious** (the 3 ambition points; one solid item is enough).

---

## Where things stand (Thu Dec 10, 11:45 am)

**Done: critical path 1–11**, run on the reshoot after patches 031–036 (`Reshoot_ISO200/Bracket1`,
15 frames, 1/10000 s to 1 s; reference `Reshoot_ISO200/Burst_125ths`, 30 frames at 1/8 s).
Failures looked at, capture log written, sample committed, bracket rerun. **Left: the write-up
(critical path 12): README, report (≤ 4 pages), statement, resume line, one PDF.** 319 tests
pass; the one-command reproduction runs on a clean checkout in about 40 s.

**Results on the reshoot** (details in DECISIONS.md, Parts 1–8)

| Check | Result |
| :-- | :-- |
| 4a linearity | All six curves linear: exponents 1.000–1.003, intercepts +0.02 to +0.04 DN, largest residual 0.10–0.17%. Dim end within ±1.1% (4b). |
| 5b alignment | Reference: the 1 s frame (carries the merge, patch 032). The tripod moved up to 7.96 plane px (15.9 sensor px) at 1/10000 s; rotation ≤ 0.059°; undone before the merge. |
| 6a radiance map | Ê spans 9.9 stops (0.1–99.9 percentile), 73 to 68,209 e⁻/s; 0.004% of blocks clipped in every frame. Short frames disagree with the merge beyond noise: RMS chi 4.3–5.4 at 1/10000–1/4000 s, 2.4 at 1/2000 s, 1.1–1.7 elsewhere. |
| 6b predicted noise | Darkest quarter, as recorded: 4.13% merged (inverse variance), 4.34% notebook Σz / ΣΔt, 5.70% best single frame. |
| 6c exposure times | Measured neighbor ratios within −1.8 to +0.5% of EXIF where measurable; the four shortest frames (1/10000–1/2000 s) +1.5% [−2.2, +5.4] (the three shortest pairs keep EXIF: too few blocks). |
| 7a dynamic range (model) | SNR ≥ 1: one frame 10.35 [10.33, 10.37] stops, merged 23.91 [23.89, 23.93] (gain 13.56); SNR ≥ 10: 5.38 → 19.40. 62.3 → 144.0 dB. Predictions of the noise model. |
| 7b usable | Not clipped and SNR ≥ 10: best single frame (1 s) 93.2% of blocks, merged 99.8%. |
| 7c reference | 30 frames, none dropped; registration passes all three checks. |
| 7d merge vs. reference | Bias +0.26 to +0.84% (darker four bands), +2.93% in the brightest 1%; noise 3.9–25x the model, growing with brightness (edges). |
| 7e flat blocks only | Bias −0.23 to +0.14% (darker three bands); noise 1.68 and 1.87x the model in the darker half, 3.6–25x brighter (few flat blocks). |
| 7f control | The 1/8 s frame alone: 1.03–1.20x its model on flat blocks in every band. The comparison is sound; the merge adds noise its model misses (Q27). |
| 8a global tone map | Reinhard keeps slope 0.85 at the median, 0.051 at the 99.9th percentile; nothing burns to white; 19.6% of pixels have a channel at 255 (Q24). |
| 9b fusion vs. OpenCV | Mean \|diff\| 0.0000 with OpenCV's settings (PSNR 140.6 dB, float rounding), 0.0092 with the notebook's weights used (39.6 dB). Rerun after patch 043 fed OpenCV RGB; the earlier 0.0091 / 0.0025 were against OpenCV fed BGR. |
| 10b local vs. global | Detail kept, brightest 1%: 0.36 local vs. 0.25 Reinhard; darkest quarter 1.90 vs. 0.91 (noise lifted); range kept 0.74 vs. 0.60. |
| 11a speed (optional) | Shipped (load → local tone map) 32.70 ± 1.97 s, 5 runs, 15 frames of 4030 × 3022 px, Apple M1, CPU; slowest the local tone map, 17.03 s (52%). Mertens baseline end to end 82.85 ± 4.38 s. Rerun after patch 035 (`36aa724`). |
| 11b results table | Best single frame / Mertens / merged + global / merged + local. Detail, brightest 1%: 0.23 / 0.37 / 0.25 / 0.36; darkest quarter 1.13 / 1.59 / 0.91 / 1.90; range kept 0.59 / 0.74 / 0.60 / 0.74; usable 93.2 / n/a / 99.8 / 99.8%. |
| 11c failure windows | Frames disagree at (960, 3328), the wind chime: 17.9% of blocks with \|chi\| > 5 (cleared for the README). Brightest light at (1216, 896); noisiest shadows at (2752, 3456). Looked at: DECISIONS Part 8. |

**Next**

- **You:** Q24 if there is time. Tone map decided: local (DECISIONS Part 4).
- **Me (on request):** README draft (problem, method, results table, one-command reproduction,
  before and after, capture description; no diagram), then report (≤ 4 pages) and statement
  outlines from DECISIONS.md; condense the fabrication notes to one paragraph.

## Scope change (professor, announced after the handout)

The handout stands except for these waivers. What each means here:

| Waiver | Effect on this project | Status |
| :-- | :-- | :-- |
| No pipeline diagram | README needs no diagram (the mermaid draft is optional) | waived |
| One test on the core function is enough | 309 tests already, every core function against a known answer | above spec |
| Runnable artifact: a command-line script, no demo app | `project3.py` (folder of DNGs, or `--data sample`); runs from a clean checkout in about 40 s | ✅ |
| Report at most 4 pages (instead of 3–4) | Cut to fit; 4 pages is a ceiling, not a target | ⬜ |
| One failure crop instead of three | The "frames disagree" window (`11c_chi_map_crop.png`, the wind chime, cleared for the README); all three windows looked at (DECISIONS Part 8) | ✅ |
| No speed measurement | `--speed` (11a) already done: keep it as a short line or an ambition point, not a required section | above spec |
| Track A: one tone map, global or local; comparing them is optional | Both are done and compared (10b, 11b): the comparison counts toward ambition. "Which I would ship" becomes optional, but it is one sentence | above spec |
| Minimize binaries in the repos | Binaries: the two committed sample crops (`sample/Bracket1_ornament_zoom.npy` 8.5 MB, `Bracket1_sill_right.npy` 0.7 MB) and `calibration/shading_rggb.npy` (740 KB, not read by Project 3; could go) | ✅ (Q28) |
| A separate repo for Project 3 | Already `valefleur/EE513_Project3` | ✅ |

Still required from the handout: a real baseline (Mertens fusion, 9), a number at a stated
operating point with an uncertainty against something named (DR at SNR ≥ 1 and ≥ 10, 7a; merge
vs. the 30-frame tripod reference, 7d–7f), the README (problem, method, results table,
one-command reproduction, before/after image, capture description), the statement, the
fabrication paragraph, the resume line, one PDF.

## Critical path (due Thu Dec 10, 5:00 pm)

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
   (K = 0.790 DN/e⁻, read noise 2.87 e⁻) and [[Dark frames|dark frames]] at ISO 200, and the
   Lightroom raw settings match.
3. ✅ **Bracket loaded and checked** (patches 004, 006, 008b; run Dec 10). `uv run python project3.py
--bracket` sorts by EXIF `ExposureTime`, reports the [[Clipping|clip level]] (code uses 4095 DN,
   Q17) and the per-frame largest values, and writes:
   - the per-frame table and the bracket figure (notebook A, part 2);
   - the [[Focus check|focus check]]: `focus_frames.png` (every frame over the ornament crop),
     `focus_zoom.png` (full resolution) and the per-pair sharpness ratio (check 3c).

   Results are under "Where things stand". Crops settled (Q18). **Open:** green near saturation
   (Q17, Q22; required before the merge) and the ratios' lean above 1 (Q20).

4. ✅ **[[Linearity test]]** (patches 006, 007, 010, 011). `uv run python project3.py --linearity` fits
   signal vs. exposure time on the sill halves and the flat white, reusing `linearity_test.py`'s
   fits on the bracket in memory. It writes checks 4a and 4b, `linearity_fits.txt` (LaTeX), and
   two figures with captions:
   - `linearity_loglog.png`: signal vs. time per patch, which should be slope 1;
   - `linearity_error.png`: each frame's % error, with the noise-model error bars.

   Fits are weighted by the noise model (K, read noise, S = 0.590, patch size) plus a fitted
   frame-to-frame scatter (check 4c), with parametric bootstrap-t CIs.

   **Result: all six curves linear** (exponents 1.001–1.002, intercepts +0.02 to +0.08 DN); the
   moved flat white settles Q21. **Open:** sill left G1 vs. G2 scatter (Q23).
   4b. ✅ **Crop check** (patch 007; crops adjusted, Q18). `uv run python project3.py --crops` outlines every crop on the
   frame and shows each crop at full resolution, in rough color (`output/project3/crops/`), so the
   constants at the top of `project3.py` can be adjusted (Q18).

5. ✅ **[[Burst alignment|Alignment]]** (patch 014, run Dec 10: tripod moved up to 3.7 sensor px
   in steps; rotation under the detection floor).
   `uv run python project3.py --align` measures each frame's shift relative to a reference frame (the one with the most
   blocks neither clipped nor dim).
   - **Chained neighbours:** each frame is aligned to its one-stop neighbour, and the steps are
     summed outward. Frames many stops apart share almost no validly exposed pixels.
   - **Common light range:** both frames of a pair are clamped to the range both show validly
     (above 10 e⁻ in the shorter, below clipping in the longer), so clipped and dark areas look
     alike and move with the scene ([[Common range alignment]]).
   - **Estimator:** plain [[Cross-correlation|cross-correlation]] (scikit-image, unwhitened).
     On simulated brackets with known shifts it erred 0.044–0.057 px RMS per pair, against
     0.072–0.115 px for Project 2's [[Phase correlation|phase correlation]], which stays as the
     cross-check (Q10, revised).
   - **Checks per pair:** phase-correlation difference, [[Rotation check|rotation]] from the four
     quadrants (catches a 0.3° turn), and RMS residual before and after (Project 2's
     `alignment_residuals`).
   - **Output:** checks 5a and 5b, `alignment.png` with a caption, `alignment.txt` (LaTeX) and
     CSVs. The shifts stay in memory for the merge.
6. ✅ **Color [[Radiance map|radiance map]]** (patch 015; run on the reshoot: 9.9 stops, 6a/6b in
   "Where things stand").
   `uv run python project3.py --merge` (runs `--align` first):
   - **Align:** undoes the shifts on all four planes (bilinear, uint16), and rebuilds the ladder
     clip masks on the aligned frames, grown 1 px on every resampled frame.
   - **Merge:** per Bayer plane with one set of weights (Q5). Notebook A's Σz / ΣΔt (Prof.
     McNames) becomes an [[Inverse-variance weighting|inverse-variance]] merge, two-pass, with
     each frame's variance from the noise model. Weights taper to 0 from 0.9 of the span to the
     clip threshold (the green pull-down, Q22).
   - **Noise model:** each frame's variance is scaled by its resampling factor (bilinear makes
     aligned frames quieter per pixel).
   - **Checks:** 6a, each frame's chi against the merge (misalignment, motion, a frame reading
     high or low); 6b, predicted noise merged vs. notebook vs. the best single frame.
   - **Output:** `radiance.hdr` (linear sRGB, Radiance RGBE), `radiance_planes.npy`, and
     `radiance.png` (notebook A part 3: Ê on a log scale and the longest exposure used, plus a
     quick color look and the noise map).
   - **Colour:** white balance and color matrix from Project 1's `led` calibration (Q24),
     bilinear demosaic (MHC overshoots at 10⁴:1 edges).
7. ✅ **[[Noise propagation]] and [[Dynamic range]]** (patches 017, 018, 024; run on the reshoot) (`--noise`): single frame and
   merged DR at SNR ≥ 1 and ≥ 10 from the PTC model, with CIs from 2,000 draws of K and read noise
   (7a); share of the scene above each floor (7b). Reference: the 16-frame tripod burst at 1/8 s
   less APC_1149–1154 (car), any other frame scoring over 3x the burst's median deviation dropped
   too, registered to the bracket (7c). Merge vs. reference per brightness band: bias, measured
   noise vs. the model, tile-bootstrap CIs (7d); `noise.png`. Computed on the bracket: single
   frame 10.35 [10.33, 10.37] stops, merged 23.91 [23.89, 23.93] at SNR ≥ 1; 5.38 → 19.40 at
   SNR ≥ 10. Simulated: bias ≤ 1.6%, measured / model 0.84–1.08. **Reshoot:** reference is the
   30-frame `Burst_125ths`; registration passes (7c); bias +0.8 to +3.0% (7d); noise 2.2–3.2x
   the model on flat blocks (7e, Q27).
8. ✅ **[[Global tone mapping]]** (patch 019, `--tonemap`): [[Reinhard tone mapping|Reinhard]]
   d = sY / (1 + sY) on luminance, colors scaled with it, s from the log-average (0.18); beside
   linear set for the lights (99.9th percentile → 1) and for the room (median → 0.18), as in
   notebook A part 4. Check 8a: % lost to black / white, % with a channel at 255, contrast kept
   (log-log slope 1 / (1 + sY)) at the median and 99.9th percentile. `reinhard.png` full size,
   `tonemap.png`. **Run:** slope 0.85 at the median, 0.050 at the 99.9th percentile.
9. ✅ **[[Mertens exposure fusion]] baseline** (patch 021, `--fusion`): each aligned frame
   developed at its own exposure (`hdr.frame_display`), weights contrast × saturation ×
   well-exposedness (notebook A part 5, in color), blended band by band (part 6), streamed two
   passes so one 12 MP frame is in memory at a time. 9a: each frame's share of the weight; 9b:
   against `cv2.createMergeMertens` at 1/4 size. `fusion.png` (largest weight, pixel by pixel,
   smoothed, band by band; ornament zoom row), `fused.png`, `fusion_<crop>.png`,
   `compare_<crop>.png` (Reinhard vs. fused) and `fusion_crops.png` (patch 022), for the README.
   **Run:** with OpenCV's settings, matches OpenCV to float rounding (PSNR 140.6 dB); the
   notebook's weights used differ by a mean \|diff\| of 0.0092 (39.6 dB) (9b, rerun after patch
   043). Fused in 71 s.
10. ✅ **[[Local tone mapping]]** (patch 025, `--localtone`): the radiance map exposed 2 stops
    apart in software (from the lights at mid-gray to the shadows at mid-gray) and fused band by
    band with critical path 9's code, contrast × well-exposedness (no saturation term). 10a: the
    virtual exposures and their weight. 10b: share of fine-scale contrast kept per brightness band
    (`hdr.detail_kept`) and of the overall range, for global Reinhard, this local map and the
    Mertens fusion of the bracket. `10_localtone.png`, `10_localtone_crops.png` (README),
    `10_virtual_exposures.png`, `10_virtual_exposures_<crop>.png` (patch 026), `10_local.png`.
    Durand (G4) stays an ambition. **Run:** 6 virtual exposures; detail kept in the brightest 1%
    0.38 vs. Reinhard's 0.26.
11. ✅ Compare outputs (part 7 plot, results table: patch 028, `--compare`),
    [[Speed measurement|speed]] (patch 027, `--speed`), the CLI and the sample data (patch 027,
    `--data sample`), failure crops (patch 028; **one** is enough after the scope change), the
    [[Fabrication|fabrication]] paragraph (drafted in DECISIONS.md Part 8; check it against the
    real crops). **Run:** results table, speed and failure windows in "Where things stand".
    Failures looked at and the fabrication notes written (DECISIONS Part 8); sample committed.
12. ⬜ README, report (3–4 pp), statement (1 p), resume line, one PDF with the repo URL first.

---

## Order and gaps in the `project3.py` To Do list

The list is mostly in the right order. Where it is missing a required part or a dependency is out
of order:

| #   | Status | Where in the To Do                                                                   | Problem                                                                                                                                                                                                                                                          | Fix                                                                                                                                                                                                                                                              |
| :-- | :----- | :----------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1  | ✅     | Before "Best single frame baseline, get dynamic range"                               | **Missing dependency:** no step measures the noise model ([[Photon transfer curve\|PTC]] K and read noise) or the [[Black level\|black level]] at the bracket's ISO. Dynamic range at SNR ≥ 1 and the merged noise both need them.                               | Add "load calibration for the bracket ISO" right after loading the set. Reuse Project 2 `calibration/noise_model.csv` (ISO 200) and `dark_frames.csv`; for 1000 and 2000 use Project 2's `noise_iso` results. **Done:** `run_bracket` loads ISO 200 black and K. |
| G2  | 🟡     | "Load one burst"                                                                     | **Missing:** read and sort by EXIF exposure time, check focus on the first and last frames, find the clip level per frame. The assignment calls out the focus check explicitly.                                                                                  | Add as sub-steps of loading. **Done**, but see Q14 for the focus check.                                                                                                                                                                                          |
| G3  | ⬜     | "Local tone map using Laplacian pyramids, pixel by pixel, weights, plot like part 6" | **Mislabeled.** Notebook A parts 5 and 6 are [[Mertens exposure fusion\|exposure fusion]] of the bracket, which is the **baseline**, not a local tone map of the radiance map. As written, the "local tone map" and the Mertens baseline are the same algorithm. | Move pixel-by-pixel / smoothed / band-by-band into the Mertens baseline (one `fuse` function, one plot). For the local tone map, run the same `fuse` on virtual exposures of the radiance map (Ê · 2^k), or [[Durand bilateral tone mapping\|Durand]].           |
| G4  | ⬜     | "Global tone map … Ambition: Implement Durand"                                       | Durand's bilateral method is a **local** operator, not global.                                                                                                                                                                                                   | Move under local tone mapping.                                                                                                                                                                                                                                   |
| G5  | ✅     | "Ambition: robust merge for handheld set"                                            | Notebook B's [[Robust merge\|robust merge]] compares frames of the **same** exposure. The assignment says it does not handle a bracket.                                                                                                                          | Only on a same-exposure burst (Q2), or adapt it to exposure-normalized frames and say so. **Resolved (Q12):** shoot a same-exposure burst tonight; fallback ambition is a second ISO.                                                                            |
| G6  | ✅     | "Align with … pyramids"                                                              | The proposal says alignment reuses Project 2. Project 2's phase correlation is written and tested; notebook B's pyramid search is new code to review. Both are translation-only, and the assignment reports up to 2° rotation from touching the screen.          | Start with Project 2 `align_to_first`; check rotation with `alignment_residuals`. Notebook A's `homography` only if residuals say so. **Decided (Q10).**                                                                                                         |
| G7  | 🟡     | Missing                                                                              | **Required:** a many-frame tripod [[Reference image\|reference]] and its residual noise.                                                                                                                                                                         | Average the repeats at one exposure; `burst.half_split_noise_check` gives the residual (Q6). **Shooting tonight (Q6, Q16).**                                                                                                                                     |
| G8  | ⬜     | Missing                                                                              | **Required:** an uncertainty on every number.                                                                                                                                                                                                                    | [[Bootstrap confidence interval\|Bootstrap]] (Part 0 functions) or [[Scene-sampling uncertainty\|tiles]] (Project 2 `metrics.py`).                                                                                                                               |
| G9  | ✅     | Missing                                                                              | **Required:** say what moves and show it. In a bracket, channels clip at different exposures, so a moving or blinking object turns a color that was never there.                                                                                                 | Check the tree lights and plant (Q7); a blinking light is a ready-made failure crop. **Answered (Q7):** nothing moves except possibly a distant, out-of-focus garage door; say so in the report.                                                                 |
| G10 | ⬜     | Missing                                                                              | **Required:** speed (mean ± spread over repeats, first run discarded, image size, CPU, slowest stage), the CLI artifact, the one-command reproduction, README items, report, statement, resume line, fabrication paragraph.                                      | See TODO and Deliverables below.                                                                                                                                                                                                                                 |
| G11 | ✅     | "Create sample data"                                                                 | Placed correctly, but the crop must hold both a bright and a dark region to show HDR, and the linearity patch, so it depends on choosing the crops first.                                                                                                        | Choose crops, then export with Project 2 `sample_data.export_burst_crop` (Q9). **Answered (Q9):** the ornament crop has both.                                                                                                                                    |
| G12 | ✅     | Missing                                                                              | Color or gray? Notebook A merges a gray 2 × 2 sum. The proposal does not say.                                                                                                                                                                                    | Q5. **Answered (Q5): color.**                                                                                                                                                                                                                                    |

---

## Photo shoots

All under `images/iPhone16/Lightroom/Project3/`. Tripod unless marked handheld (Q6). Scene (Q2): a
shiny ornament in a lit Christmas tree (steady colored lights) in front of a window, with a lit
porch and a street light outside (indirect), plants in the mid-ground and the porch structure
behind. Overhead mains lights off (Q8).

| #   | Capture                                           | Requirement                                                                               | Status | Notes                                                                                                                                 |
| :-- | :------------------------------------------------ | :---------------------------------------------------------------------------------------- | :----- | :------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | [[Linearity test]], white sheet                   | Many shutter times, steady light, tripod                                                  | ✅     | Set B, ISO 200, Nov 28, `Project3/linearity/`; `misc/shutter_speed_log_linearity_set.txt`                                             |
| 1b  | Dim-end retest                                    | 1/1000 s to 1/125 s under DC or battery light, shuffled order                             | ⏸      | **optional.** Separates [[Mains ripple\|ripple]] from EXIF time error. Not needed for the brackets (Q8)                               |
| 2   | Tripod bracket, ISO 200                           | Fixed ISO, focus, WB; shutter varies                                                      | ✅     | `Bracket_Dark_ISO200`: 15 frames, 1 s to 1/8000 s in 1-stop steps plus 1/10000 s; loaded and checked (critical path 3)                |
| 2b  | Tripod brackets, other ISOs                       | Same                                                                                      | ✅     | `Bracket_Dark_ISO400`, `ISO1000`, `ISO2000`. For the second-ISO ambition fallback (Q12). ISO 1000 and 2000 have Project 2 calibration |
| 3   | Handheld bracket                                  | For alignment                                                                             | ✅     | `Bracket_Dark_ISO400_Handheld`. No ISO 400 PTC or dark frames                                                                         |
| 4   | Dusk bracket, handheld                            | Not in the proposal                                                                       | ⏸      | `Bracket_at_Dusk_ISO10000`: practice set, sky darkening 4–15 s between shots (Q4). Ambition only                                      |
| 5   | Many-frame tripod [[Reference image\|reference]]  | **required.** One exposure, many frames, ISO 200; residual noise reported                 | ✅     | `Bursts/Tripod/ISO200_125thsec` (1/8 s) and `ISO200_25thsec` (1/4 s), shot Dec 9 (Q16). A car passed in at least one tripod set (Q19) |
| 5b  | Flat white re-setup                               | For the linearity patch and flat-region noise                                             | ❓     | Not mentioned in the Q16 answer (Q19). The bracket's own flat white (r 668, c 3684) serves the linearity check                        |
| 6   | Same-exposure burst with movement                 | **ambitious.** [[Robust merge]] (Q12): handheld, or movement in a corner of the frame     | ✅     | `Bursts/Handheld/ISO200_125thsec` and `ISO200_25thsec` (Q16); a passing car in a tripod set is a natural moving object                |
| 7   | Flat-field pairs ([[Photon transfer curve\|PTC]]) | At the bracket ISO                                                                        | ✅     | ISO 200: Project 2 `calibration/noise_model.csv`. ISO 1000 and 2000: Project 2 `noise_iso`. ISO 400: none                             |
| 8   | [[Dark frames]]                                   | At the bracket ISO, current Lightroom profile                                             | ✅     | Project 2 `Dark_Frames/ISO64, 80, 200, 1000, 2000`; same Lightroom settings (Q11). ISO 400: none                                      |
| 9   | Capture log per shoot                             | **required.** Device, app, settings, scene and light, what moved, frame count, file names | ⬜     | `misc/`, one per set. Note the deleted retakes (cars passing; Q15) and the car in a tripod burst (Q16)                                |
| amb | Ultra-wide bracket                                | **ambitious.** Same pipeline on the 0.5× camera with its own calibration                  | ⏸      | Not planned                                                                                                                           |

---

## TODO

### Infrastructure

| Status | Label    | Task                                                                                                                                                                                                                                                                                       | Reuse                                                                                                         |
| :----- | :------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------ |
| ✅     | required | Sync Project 2 `my_library` and tests (critical path 1)                                                                                                                                                                                                                                    | Project 2 repo, `my_library/` and `tests/`                                                                    |
| ✅     | required | `project3.py`: every step (`--bracket` … `--compare`, `--speed`, `--sample`), numbered outputs, one loaded bracket shared by the steps (`load_state`), `--data full/sample` (patch 027)                                                                                                                | Project 1 `project1.py`, Project 2 `project2.py :: build_parser, resolve_paths, announce`                     |
| ✅     | required | `my_library/hdr.py`: loading, clipping, alignment, merge, noise and DR, Reinhard, pyramids and fusion, local tone map, detail kept, failure windows, timing; Prof. McNames credited                                                                               | Notebook A (`gaussian_pyramid`, `laplacian_pyramid`, `collapse`, `merge`, `contrast`, `well_exposed`, `fuse`) |
| ✅     | required | Tests against known-good references (OpenCV, notebook formulas, Monte Carlo, simulated brackets): 309 in the suite, warnings as errors; see DECISIONS.md index                                                                                                                                        | Project 2 test layout                                                                                         |
| ✅     | required | Committed sample (patch 016): `--sample` writes the ornament-zoom and sill-right crops, every frame, raw DN, to `sample/` (+ JSON sidecars), about 9.3 MB, and a preview to `output/`; no full frame or scene figure committed (Q25). `--data sample` runs the pipeline on it (patch 027). committed (`8e22b08`), 9.2 MB | `hdr.export_bracket_crops`, `load_bracket_sample`; Project 2 `sample_data.save_burst_sample`                  |
| ✅     | required | LaTeX tables to `.txt` under `output/project3/`                                                                                                                                                                                                                                            | `latex_formatter.generate_table`                                                                              |
| ✅     | optional | Tables as CSV via pandas; stdout wrapped at 95 characters (`report.WIDTH` set to 95)                                                                                                                                                                                                       | `report.say`, `report.table`                                                                                  |

### Data and calibration

| Status | Label    | Task                                                                                                                                                                                                                                                                    | Reuse                                                                                                        |
| :----- | :------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------- |
| ✅     | required | Choose the set and the ISO (Q2, Q3)                                                                                                                                                                                                                                     |                                                                                                              |
| ✅     | required | Load the bracket as RGGB planes in DN; sort by EXIF `ExposureTime`                                                                                                                                                                                                      | `burst.load_rggb_planes_dn`, `image_metadata.raw_metadata`                                                   |
| ✅     | required | Focus check (Q14): run; no frame shows the focus-slip pattern. Dec 10 (new crop, ρ(G1, G2) = 0.212): 0.92–1.48, one pair flagged (1/1000→1/500 s), 12 of 14 above 1 (Q20). Gate on the sharper frame (patch 008b)                                                       | `hdr.focus_ratios`, `hfig.plot_focus_frames`                                                                 |
| ✅     | required | Black level and noise model at the bracket ISO (527.5 DN, K = 0.7897 DN/e⁻ per pixel). Noise correlation: S = 0.590, ρ(G1, G2) = 0.212, K_true = 0.466 DN/e⁻ for physical counts (patch 009)                                                                            | Project 2 `calibration.load_calibration`, `black_levels`, `read_noise_floor`; `neighbor_correlation_test.py` |
| ✅     | required | Clip level: 4095 DN for every plane (Q17); clipped = at or above 0.99 of the span, 4059 DN (patch 008b); plateaus and per-frame largest values reported (checks 3a, 3a+)                                                                                                | Notebook A `clip_level`; `hdr.ceiling_table`, `hdr.clip_threshold`                                           |
| ✅     | required | Crops (sensor px, `project3.py` constants): ornament (560, 450, 1460 × 1100), zoom (1150, 675, 500 × 500), sill left (2475, 2298, 118 × 200), sill right (2550, 2530, 100 × 180), flat white (1060, 3690, 254 × 230), bulb probe (610, 800); adjusted by eye (Q18, Q21) | `hdr.sensor_to_plane`, `hfig.plot_crop_locations`                                                            |
| ✅     | required | Linearity: all six curves linear. Reshoot: exponents 1.000–1.003, intercepts +0.02 to +0.04 DN, residual ≤ 0.17% (first set: 1.001–1.002, ≤ 0.94%); flat white moved (Q21). Weighted fits, scatter beyond noise 0.36–1.30% (patches 010, 011). Open: sill left G1 vs. G2 scatter (Q23)                             | `linearity_test.build_curves`, `analyze_curves`, `frame_ratios`; `hfig.plot_linearity`                       |
| ✅     | required | Capture log per set (`misc/capture_log.txt`, reshoot)                                                                                                                                                                                                                                                     | `misc/shutter_speed_log_linearity_set.txt` format                                                            |
| ✅     | required | Plot the bracket with clipped and dark pixels marked (notebook A, part 2)                                                                                                                                                                                               | Notebook A `marked`                                                                                          |

### Alignment

| Status | Label     | Task                                                                                                                                       | Reuse                                                                        |
| :----- | :-------- | :----------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------- |
| ✅     | required  | Align: chained one-stop neighbours on common-range images, plain cross-correlation; shifts vs. the reference (patch 014, waiting on a run) | `hdr.bracket_shifts`, `hdr.common_range_pair`, `hdr.cross_correlation_shift` |
| ✅     | required  | Check for rotation: quadrant shifts per pair, and residual before and after                                                                | `hdr.rotation_from_quadrants`, `burst.alignment_residuals`                   |
| ⬜     | optional  | [[Gaussian pyramid\|Pyramid]] coarse-to-fine alignment (notebook B, part 2), as a cross-check                                              | Notebook B `gaussian_pyramid`, `align`                                       |
| ⬜     | optional  | [[Homography]] alignment for the handheld set if rotation shows up                                                                         | Notebook A `homography`                                                      |
| ⏸      | ambitious | [[Robust merge]] (notebook B, part 4) on a same-exposure handheld burst (G5)                                                               | Notebook B `robust_merge`                                                    |

### Merge, noise and dynamic range

| Status | Label    | Task                                                                                                                                                                                                                                                 | Reuse                                                                            |
| :----- | :------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------- |
| ✅     | required | **Clip rule for green near saturation** (Q17, Q22): patch 013, `hdr.ladder_clipped_masks`: clipping carried up the exposure ladder and predicted from shorter frames, grown 2 px; check 3d. Tested on a simulated pull-down; waiting on the real run | `hdr.ladder_clipped_masks`, `clipped_mask`                                       |
| ✅     | required | [[Radiance map]]: inverse-variance merge of the aligned bracket, per Bayer plane, with predicted noise; plot (part 3) (patch 015)                                                                                                                    | Notebook A `merge`; `hdr.merge_radiance`                                         |
| ✅     | required | Trust rule for short exposures under a mains lamp: **not needed** for these brackets (Q8)                                                                                                                                                            | DECISIONS.md Part 0                                                              |
| ✅     | required | Single-frame [[Dynamic range]] at SNR ≥ 1 and ≥ 10, best frame, with uncertainty (patch 017, 7a)                                                                                                                                                     | `noise_measurement.dynamic_range_table`, `dynamic_range_at_snr`, `signal_at_snr` |
| ✅     | required | Merged noise by [[Noise propagation\|propagating]] shot + read noise through the merge; merged DR at SNR ≥ 1 and ≥ 10 (017)                                                                                                                          | Notebook A "How much less noise?" cell; `dynamic_range_at_snr`                   |
| ✅     | required | Merged noise vs. the many-frame tripod reference, with the reference's residual noise (017)                                                                                                                                                          | `burst.half_split_noise_check`, `metrics.psnr_with_uncertainty`                  |
| ✅     | optional | [[Inverse-variance weighting\|Inverse-variance weights]]: done (patch 015). In the dark they beat Σz / ΣΔt, which is noisier there than the best single frame (simulated)                                                                            | `hdr.merge_radiance(method="inverse_variance")`                                  |

### Tone mapping and baselines

| Status | Label     | Task                                                                                                                                | Reuse                                                                   |
| :----- | :-------- | :---------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------- |
| ✅     | required  | Best single frame, tuned single-exposure development (the floor)                                                                    | Project 2 `isp.run_pipeline`, `exposure_for`, `tone_curve`              |
| ✅     | required  | [[Global tone mapping\|Global]]: [[Reinhard tone mapping\|Reinhard]], s · exp(mean ln Ê) = 0.18; plot (part 4) (patch 019)          | Notebook A, part 4                                                      |
| ✅     | required  | [[Mertens exposure fusion]] baseline: weights (part 5), pixel by pixel / smoothed / [[Laplacian pyramid\|band by band]] (part 6)    | Notebook A `contrast`, `well_exposed`, `fuse`                           |
| ✅     | required  | [[Local tone mapping\|Local]]: `fuse` on virtual exposures of Ê (G3) (patch 025)                                                    | the same `fuse`                                                         |
| ✅     | optional  | Say which tone map I would ship, and why (local; DECISIONS Part 4, my words)                                                      |                                                                         |
| ⏸      | ambitious | [[Durand bilateral tone mapping\|Durand]]: bilateral base / detail split of log Ê                                                   | `cv2.bilateralFilter`                                                   |
| ✅     | required  | Color (Q5): merge each Bayer plane with the same weights, then WB, bilinear demosaic, CCM; `radiance.hdr` (patch 015; lighting Q24) | `hdr.radiance_rgb`; `isp.wb_gains4`, `demosaic_planes`, `color_correct` |

### Evaluation, speed, failures

| Status | Label    | Task                                                                                                                         | Reuse                                              |
| :----- | :------- | :--------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------- |
| ✅     | required | Results table: single frame, Mertens, merged + global, merged + local; DR in stops and dB, flat-region noise, local contrast (028) | `noise_measurement.stops_to_db`, `latex_formatter` |
| ✅     | required | Part 7 plot: merged vs. fused (no window/room split) (028, `11c_compare.png`)                                                | Notebook A, part 7                                 |
| ✅     | optional | [[Speed measurement\|Speed]]: per stage and end to end, mean ± spread, first run discarded, image size, CPU, slowest stage (027) | Project 2 `runtime_summary`                        |
| ✅     | required | One failure crop at full resolution (scope change; was three): the "frames disagree" window, `11c_chi_map_crop.png` (028, 030)           | `burst_figures.plot_crop_panels`, `crop_figures`   |
| 🟡     | required | [[Fabrication]] paragraph: where the merge or the tone map invents or erases detail, and how I checked (notes written from the real crops, DECISIONS Part 8; condense to one paragraph)    |                                                    |

### Ambition (Q12: robust merge; fallback, a second ISO)

| Status | Label     | Task                                                                                                                 |
| :----- | :-------- | :------------------------------------------------------------------------------------------------------------------- |
| ⏸     | ambitious | **Chosen, not started** (deadline). [[Robust merge]] on a same-exposure burst with movement (shot tonight), with the ghost shown and removed. Done and beyond the specification, more so after the scope change: speed per stage (11a), both tone maps and their comparison (10b, 11b), three failure windows with a chi map (11c), 309 tests; inverse-variance merge with a resampling-aware noise model, the exposure-ladder clip rule, measured noise against a 30-frame reference on flat blocks (7e), the local tone map from virtual exposures with a measured detail-kept score |
| ⏸      | ambitious | Durand local tone map, compared with the fusion-based one                                                            |
| ⏸      | ambitious | **Fallback.** Run the pipeline on a second ISO (1000 or 2000 have calibration) and show how the DR gain changes      |
| ⏸      | ambitious | Ultra-wide camera with its own calibration (named in the assignment)                                                 |

---

## After the deadline (winter break)

| Status | Label    | Task                                                                                                                                                                                                                                                                                                  |
| :----- | :------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ➡️     | optional | Green's clip level (Q17): moved to required (Merge section, Q22) after the Dec 10 run showed the bulb's green falling below the clip threshold. Still for winter break: why green spreads over the top few DN, and whether its 7–12 near-ceiling pixels at 1/10000 s match Project 2's hot-pixel list |
| ⬜     | optional | Sill left G1 vs. G2 frame-to-frame scatter (Q23): G1's error from k t is more negative at the long end. Look for a warm or defective pixel, or a soft knee under the 0.9 cutoff                                                                                                                       |
| ⬜     | optional | A second focus window on the porch (Q14 answer), if the ornament crop alone is not convincing                                                                                                                                                                                                         |

---

## Verification plan (tests vs. a known-good answer)

Each new core function gets a test against something independent. Record results in DECISIONS.md.

| Function                        | Compared against                                                                                                                                                                                                                         |
| :------------------------------ | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `laplacian_pyramid`/`collapse`  | Exact rebuild to float rounding (notebook A, part 1)                                                                                                                                                                                     |
| `merge`                         | Synthetic bracket with known E (notebook A `simulated_bracket` or `psu.simulate_capture`): E recovered within the predicted noise                                                                                                        |
| merged noise propagation        | Monte Carlo over many simulated brackets: predicted vs. measured standard deviation                                                                                                                                                      |
| merged DR                       | Analytic: with no clipping, DR gain = log2(Δt_max / Δt_min) when read noise dominates the dark end                                                                                                                                       |
| Reinhard                        | Closed form: log-average maps to 0.18 / 1.18 before gamma; monotonic                                                                                                                                                                     |
| Mertens `fuse`                  | OpenCV `cv2.createMergeMertens` on the same images (expect close, not equal: different constants)                                                                                                                                        |
| alignment                       | Known sub-pixel shifts on `psu` brackets (3 scenes): every frame within 0.2 px, RMS under 0.07 px; cross-correlation beats phase correlation; a 0.3° rotation shows in the pairs into and out of the rotated frame (`tests/test_hdr.py`) |
| focus ratio                     | Course sensor model: equally sharp frames read 0.96–1.00 once edge/noise ≥ 2; a frame blurred by σ = 2 px reads about 3 before and 0.25 after (`test_focus_ratios_*`)                                                                    |
| linearity input                 | `linearity_test.py`'s own fits on a `psu` bracket: LINEAR, exponent 1 ± 0.02; the same bracket through a 1/2.2 gamma: NOT LINEAR                                                                                                         |
| clip level                      | Synthetic frame with a known plateau                                                                                                                                                                                                     |
| clip threshold                  | Hand-built frames: a green pixel at 4077 DN counts as clipped (done, patch 008b)                                                                                                                                                         |
| noise correlation sum S, K_true | Sharpened synthetic noise with known Σh²; Poisson electrons through a known K: S, K, read noise within 2% (done, patch 009)                                                                                                              |
| clipping from the whole bracket | `psu` bracket with a 77 DN pull-down of saturated pixels; truth L t >= 1: every block >= 5% past saturation caught (done, patch 013)                                                                                                     |
| weighted linearity fit          | `scipy.optimize.curve_fit` (absolute sigma); simulated patch means; known scatter; CI coverage over 300 simulated brackets (done, patch 010)                                                                                             |

---

## Deliverables

| Status | Label    | Item                                                                                                                                                                                              |
| :----- | :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| ⬜     | required | Public repo README: problem, method, results table, one-command reproduction, before/after image (pipeline diagram waived), capture description                                          |
| ⬜     | required | Report, at most 4 pages: baseline comparison, operating point, failure analysis with one crop (speed optional); every number with what it was measured against and an uncertainty                          |
| ✅     | required | Runnable artifact: CLI that processes a folder of DNGs (or the committed `.npy` sample) and writes the radiance map and both tone maps (a command-line script is enough; verified from a clean checkout)                                                            |
| ⬜     | required | One-page decisions-and-verification statement (from DECISIONS.md)                                                                                                                                 |
| ⬜     | required | Resume line, **written by me**. Assignment's pattern: "Implemented a burst HDR pipeline with alignment, merging, and local tone mapping, evaluated against a tripod reference on my own captures" |
| ⬜     | required | One PDF: report + statement + resume line, repo URL on page 1                                                                                                                                     |
| ✅     | required | Commit history across the weeks; repository under 100 MB (`.git` 13 MB with the sample)                                                                                                                                          |

---

## Open questions (answer inline)

Answer under each question. Decisions from answered questions are recorded in DECISIONS.md.

**Q18. Crops by eye.** I can't see your images, so three crops in `project3.py` are educated guesses.

- `ORNAMENT_CROP` is your 1020² crop extended up and left to (300, 450, 1460 × 1100), to take in
  the green bulb at row 340, col 506.
- `ORNAMENT_ZOOM` is the centre of your original crop, 320 × 320 at (1088, 876).
- The sill halves split your 435-column patch at its middle (col 2516), which may land on the
  branch.

Patch 007 adds `uv run python project3.py --crops`, which outlines every crop on the frame and
shows each one (`output/project3/crops/`). Do the crops land where you want? The bulb probe at
(340, 506) peaks at 1064 DN, so it misses the bulb. Give me corrected numbers, or edit the
constants at the top of `project3.py`.

> A: I updated the crop locations using the new crop visuals. Very helpful.

**Q19. Tonight's shoot, for the capture logs.** How many frames per burst folder? Which tripod burst
had the car, and in which frames? Did you re-shoot the flat white?

> A: It is most obvious in the tripod shoot at 1/8 s, but there was probably a car in both of them.
> Really only some residual light from the car is visible in the 1/4 s set. I didn't see evidence
> of cars in either handheld set.

**Q20. Focus ratios lean above 1.** Every pair reads 1.00–1.42: the shorter frame of each pair
shows slightly more edge contrast than the longer one. On simulated data, equally sharp frames read
0.96–1.00. Three pairs pass 1.25: 1/4000→1/2000 s (1.34), 1/1000→1/500 s (1.42) and 1/2→1 s (1.25).
None is followed by a ratio well below 1, so no single frame looks out of focus. Possible causes:

- the processing compresses highlights slightly in longer frames;
- warm pixels, whose fixed dark offset turns into false contrast at short exposures (Project 2
  found 1,174 and 1,225 per green plane at ISO 200);
- sharpening that varies with signal.

Does `focus_zoom.png` look equally sharp across those pairs? If yes, I'll report "no focus change
seen; ratios lean 1.0–1.4 above the simulator, cause open" and mask the warm pixels as a test.

> A: It's hard to see since spots near the read noise are blue (the orange clipped spots aren't
> really a bother). From what I can see things seem to remain steady, but I can only see about
> a third of the bracket.

**Q20 update (Dec 10):** with the new ornament crop, the 4059 DN clip threshold and ρ(G1, G2) =
0.212, the ratios read 0.92–1.48; one pair is flagged (1/1000→1/500 s, 1.48), followed by 1.15,
so no focus-slip pattern. 12 of 14 still read above 1. Correcting ρ(G1, G2) should lower ratios
(a too-small noise term favours the noisier, shorter frame), but three things changed at once, so
the run cannot say how much each did. Still open.

**Q21. The flat white patch is curved** (exponent 0.763, +93 DN intercept, 26% residual), while
the sill next to it is linear. That points at the patch, not the sensor: it may hold part of a
light, an edge, or a partly clipped area. Does `crop_flat_white.png` show a uniform white area?
Your To Do noted the flat white is missing in the ISO 1000 and ISO 400 handheld sets. Is it in the
ISO 200 bracket at (668, 3684)?

> A:

_Update (Dec 10): the patch was moved to (1060, 3690, 254 × 230) and is linear (exponent 1.002,
residual ≤ 0.94%). Settled unless you want to say what the old patch held._

**Q22. The bulb's green goes down as the exposure goes up.** At the probe (610, 800) the largest
green value is 4095 DN at 1/2000 s, 4068–4090 DN from 1/1000 s to 1/30 s, then 4046, 4029, 4018,
4017, 4018 DN from 1/15 s to 1 s. A saturated pixel given more light should stay at the ceiling.
From 1/4 s on it sits under the 4059 DN clip threshold, so the bulb counts as unclipped unless red
or blue clip in the same block. Before the merge I'd like to (a) print the bulb's blocks per plane
for the long frames, and (b) if green alone slips through, mark a block clipped in every frame
longer than the first one where it clipped (the exposure ladder), which needs no threshold. Does
the bulb look like a clipped white or green disc in `crop_probe_bulb_340_506.png` at 1 s, or does
it show a darker centre?

> A: I looked at APC_1107.dng since `crop_probe_bulb_340_506.png` is at 1/8000 s. It shows clipped
> white for the green bulb.

_Done (patch 013): (b), the exposure ladder plus prediction from shorter frames, in
`hdr.ladder_clipped_masks`; (a) is check 3d (the bulb's R, G, B maxima and clipped share per
frame). A lower fixed green threshold was rejected: nothing says the pull-down stops at 4018 DN._

**Q23. Sill left: G1 scatters 2x more than G2** (1.30% vs. 0.57% per frame; the flat white's χ²
is 279 vs. 472, the other way round). Drift, flicker and exposure-time error scale the whole frame,
so they hit both greens alike. Both greens have the same dim-end error (−0.9% at 1/8 s), so the
G1 excess is probably at the bright end: a warm or defective pixel, or a soft knee under the 0.9
cutoff. Does `linearity_error.png` show one G1 point off at the long end of sill left? Worth
chasing now, or a write-up footnote?

> A: Yes, the error from k t for G1 in sill left is more negative than the same G2 error. I want to
> push this investigation to winter break.

_Moved to "After the deadline"._

**Q24. White balance and color matrix for the radiance map.** `--merge` uses Project 1's `led`
calibration (gains and matrix measured on the ColorChecker under LED light). The scene mixes tree
lights and an outdoor porch light and street light. The choices:

- `led`;
- `incandesent`;
- `florescent`;
- gray world on the merged image, which is not calibrated.

Which looks right in the 1 s frame? It only changes `HDR_LIGHTING` at the top of `project3.py`
and the colors of `radiance.hdr`; the radiance planes are not affected.

New evidence (8a, patch 019 run): under Reinhard, 12.2% of pixels have a channel at 255 while no
pixel's luminance reaches white. A channel can only clip there if the pixel is far more one color
than gray (blue: B / Y above about 6 at the median's display level). Bulbs alone are far less than
12% of the frame, so a color cast from the white balance is the likely cause. Compare `led` with
the others on `reinhard.png`.

> A:

**Q25. Sample size.** Your ornament crop (1460 × 1100 sensor px) is 730 × 550 per plane. All 15
frames × 4 planes of uint16, with an 8 px margin, is about **51 MB**; the sill-right crop is about
0.8 MB. The assignment asks for a sample of "a few megabytes" and the whole repo under 100 MB, and
git keeps every committed version even after it is replaced. `--sample` prints the real sizes and
warns above 10 MB. Smaller options:

- `ORNAMENT_ZOOM` (500 × 500 sensor px): about 8 MB for all 15 frames.
- The ornament crop with fewer frames.
- A 512 × 512 crop: about 8 MB.

Which? Either way, look at `output/project3/sample/sample_preview.png` before committing. It
shows exactly what the files hold. The ornament crop renders back into a picture of that part
of the scene; nothing outside the crops is written.

> A: Use the ornament zoom.

_Done (patch 016): `SAMPLE_CROPS` = ornament zoom + sill right, about 8.5 + 0.8 = 9.3 MB._

**Q26. Reshoot for the noise reference?** The burst was framed differently from the bracket (the
tripod and phone moved, and the flat white was not in the scene): 7c's registration fails all
but one check (estimators 190 px apart, quadrants 82 px apart). No translation lines them up,
and a homography cannot either (a moved camera sees near and far objects shift by different
amounts). Claude Opus 5.5's recommendation: reshoot the ISO 200 bracket and the 1/8 s burst
back to back, tonight, without touching the tripod between them, flat white in place; at least
16 burst frames (cars are dropped by score now). Then rerun every step. If not: 7d stays
skipped and the measured evidence is the merge's consistency check (6a) only.

> A: I reshot the bracket (this time in the correct order) and bursts at 1/4 s and 1/8 s. It will
> take me a little bit to organize them so we should push forward with the code while I organize.

> Ok, here is the layout of the reshoot:
> tree -L 1 images/iPhone16/Lightroom/Project3/Reshoot_ISO200/
> images/iPhone16/Lightroom/Project3/Reshoot_ISO200/
> ├── Bracket
> ├── Burst_125ths
> └── Burst_25ths

> Each burst has 30 shots. The bracket uses the same exposure times, but done in the correct order
> so now we can tell if the light in the sky is shifting. I sequentially took two shots at each
> exposure time except for 1/4000 s which got three shots accidentally.

**Q27. Why is the merge's measured noise 4 to 24 times the model in 7d (reshoot)?** The bias
is small (+0.8 to +3.0%), so the brightness is right, and registration passes (0.1 px between the
estimators). The ratio grows with brightness: 4.7 in the darkest quarter, 24 in the brightest 1%.
That pattern fits edges, not noise: a residual misregistration of 0.1 px across a steep edge (a
bulb, the ornament's rim) gives a difference proportional to the gradient, and bright areas are
mostly edges here. A quick test: rerun 7d on flat blocks only (low gradient in the reference).
If the ratio falls to near 1, the noise model holds and the excess is registration and
resampling at edges. Shall I add that?

> A: Yes, on top of 023.

_Update (patch 031, review): 7e's fixed 0.2 px guard was too small here: 7c's quadrant spread is
0.76 px, so parts of the image stay 0.4–0.8 px off after the global shift, and that alone can give
flat-block ratios of 1.4–2.1. 7e now guards against the measured local residual (7c prints a 4 x 4
grid), and 7f compares the 1/8 s frame alone against the same reference. Rerun `--noise`: if 7f's
ratios are near the merge's, the excess is in the comparison, not the merge; the conclusion below
waits for that._

_Done (patch 024): check 7e. **Run:** flat blocks lower the ratio from 3.8–5.9 to 2.2–3.2 in the
darkest three quarters, so edges explain part of the excess, not all; the noise model
underestimates by about 2–3x even where alignment cannot matter. Candidate causes, not yet
tested: the camera's spatial noise processing (S = 0.590, Part 0) acting differently on the
burst average and the merge, and frame-to-frame scatter beyond noise (4c, 0.4–1.3%). Say so in
the report; the bias (+0.4 to +0.9% on flat blocks) is the measurement that holds._

_Update (patches 031–036, rerun): 7f answers most of it. One frame alone against the same
reference reads 1.03–1.20x its model on flat blocks, so the comparison is sound there; the merge
reads 1.68 and 1.87x in the darker half. So the merge adds noise its model misses (1.7–1.9x on
flat blocks), and most of 7d's larger excess is edges, in the control too. What the merge adds is
open (DECISIONS Part 6: short frames' chi 4.3–5.4, their exposures +1.5% from EXIF, bilinear
resampling, the camera's noise processing). For the report: bias is right (under 1% on flat
blocks); measured noise 1.7–1.9x the prediction in the darker half; 7a's DR is a model prediction._

**Q28. Which sample to commit, now that binaries should be minimal?** The one-command
reproduction needs one binary: a crop of the bracket as `.npy`. `--sample` writes the ornament
zoom (500 × 500 sensor px, 15 frames × 4 planes, uint16, about 8.5 MB) and the sill right
(about 0.8 MB). Options: (a) commit the ornament zoom only (shows the most, 8.5 MB); (b) commit
the sill right only (0.8 MB, runs every sample step, less to look at); (c) shrink the zoom
(e.g. 256 × 256, about 2.2 MB) by changing `SAMPLE_CROPS`. Also: `calibration/shading_rggb.npy`
(740 KB) came with the Project 2 library and Project 3 never reads it; delete it?

> A: (from the repo) Both crops committed (`8e22b08`): ornament zoom 8.5 MB and sill right 0.7 MB.
`calibration/shading_rggb.npy` still in the repo.

---

## Answered questions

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

**Q14. Focus check redesign.** The current check picks a different window for each end of the
bracket, because each end frame only shows part of the scene. It then compares each with one
reference frame. On the real bracket, the first-frame check compared 1/10000 s with 1/8000 s only
(0.32 stops apart), and the last-frame check 1 s with 1/8 s. So 11 of the 15 frames were never
compared, and the assignment's failure (focus moved after the first frame of 26) could slip through.
Proposed: show **every frame** in **one fixed window**, the ornament crop, which has both bright and
dark areas (Q9). Each frame is scaled to light per second, and each frame's usable pixels are
compared with its neighbor's, with a printed sharpness ratio per pair (≈ 1 if focus held). It is a
small change to `hdr_figures.py`. Go ahead?

> A: Yeah, the ornament crop would be a good one. There is also a spot on the porch if need be, but
> it would be a fourth distinct crop so let's use the ornament one first and see if there is enough
> to be visually interesting/poignant.

**Q15. Numbering gaps.** The ISO 200 bracket uses APC_1107–1111, 1114–1115, 1120–1125 and
1128–1129; 1112–1113, 1116–1119 and 1126–1127 are missing. Retakes you deleted? Worth one line in the
capture log.

> A: Yes, those were retakes I deleted. Usually a car passed by in the background.

**Q16. Tonight's shoot.** Done? Folder names, frame counts and the shutter time of the reference
burst? I suggest 16 or more frames at one exposure where the ornament is well exposed and only the
light cores clip (about 1/8 s, where 0.2% clips and only 1.3% is dim), at ISO 200.

> A: I took four sets at two exposture times: 1/8s and 1/4s. For one set, the phone was on a tripod
> and for the other set it was handheld. A car drove by in at least one tripod set; that would be a

<!-- prettier-ignore -->
> tree -L 2 images/iPhone16/Lightroom/Project3/Bursts/
> images/iPhone16/Lightroom/Project3/Bursts/
> ├── Handheld
> │   ├── ISO200_125thsec
> │   └── ISO200_25thsec
> └── Tripod
>     ├── ISO200_125thsec
>     └── ISO200_25thsec

**Q17. Green's clip level.** Red and blue plateau at 4095 DN; green never clipped on 0.1% of the
pixels, so the code falls back to 4095 for green. If green actually saturates lower (Part 0's
clipped-patch mean was about 4077 DN), green-clipped pixels near the lights would pass as
unclipped and bias the merge. Quick check: I can print the largest green value per frame, and the
share of green within 20 DN of that maximum, in the 3a table. Add it?

> A: Yes, add a 3a table, but let's actually go with 4095 in the code and add a TODO to visit this
> over winter break. I want to mention it in the writeup, but not spend time on it now outside of
> adding the table.

> I'm kind of surprised green never clipped given there are green lights
> in the tree. Maybe it's the wrong wavelength of green, or the green light is actually a combo
> of other colors?

> I used a tool called Digital Color Meter to show pixel values in sRGB and the native display
> (whatever the display on an M1 Macbook Air is) and only at the largest aperture available did
> green (single channel of green) not clip. At smaller apertures, it did. Are we just not looking
> at a fine enough detail on the full resolution image?
> There is a green light around row 340, col 506 in the full frame image that should be clipping at
> that coordinate. Maybe we just make the crop for the ornament a bit larger since that light (and
> another green one) are near where the ornament hangs on a tree branch.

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
- **The scene spans about 7 stops of exposure need**: light cores clip down to 1/60 s and are clean at
  1/125 s; shadows are dim (under 10 e⁻) for most of the frame below 1/125 s and clean only at
  1/4 s and longer (ISO 200 bracket).
- **The raw ceiling is the declared 4095 DN** per pixel in red and blue; Part 0's 4077 DN was a
  clipped-patch mean, not a ceiling.
- **The bracket was shot longest exposure first** (1 s down to 1/10000 s), so file order is the
  reverse of exposure order. Any slow change in the light during the bracket then looks exactly
  like an exposure-dependent error, and the two cannot be separated. Part 0 found up to 2% drift
  over a session. Next time: shoot the bracket in shuffled order, or repeat one exposure at the
  start and the end.
- **The HDR scene itself is linear**: six curves (two sill patches and a white, both greens),
  exponents 1.001–1.002, intercepts under 0.1 DN, residual ≤ 0.94%. Fitted with each exposure
  weighted by its expected noise, because doubling exposures otherwise hand the fit to the two
  longest frames; the CIs were checked for coverage on 300 simulated brackets (94%).
- **The frames scatter 0.4–1.3% more than noise allows** (χ²/dof 8–36): drift, flicker or
  exposure-time error, which the bracket's reverse order cannot separate.
- **The DNG's noise is filtered, and that changes the electron count, not the SNR**: 41% of the
  per-pixel noise variance averages away (S = 0.590, measured two ways, flat and dark agree). The
  per-pixel PTC overstates the gain 1.69x: 0.790 vs. 0.466 DN/e⁻. SNR, merge weights and the
  delivered images' DR use the per-pixel gain; full well (7,660 vs. 4,520 e⁻) needs the true one.
- **A saturated green bulb reads lower with more light** (4095 → 4018 DN from 1/2000 s to 1 s), so
  a fixed clip threshold misses it; a clip rule on the exposure ladder does not (Q22).
- **A tripod bracket still moved 3.7 px**, in three steps where the shutter time was changed on
  the phone. Measured to about ±0.17 px by chaining one-stop neighbours on images clamped to their
  common light range, and undone before the merge.
- **The textbook merge is noisier than one frame in the dark.** Σz / ΣΔt adds every short frame's
  read noise for almost no light. Weighting each frame by the inverse of its predicted noise fixes
  it. On a simulated bracket at full size the darkest quarter goes from 24.8% (Σz / ΣΔt) and
  27.7% (best single frame) to 20.1%.
- **Focus is checked on every frame, not just the ends**, with a sharpness ratio that subtracts
  the expected noise. The first version compared 4 of 15 frames; four simpler metrics failed on
  simulated data before this one worked (DECISIONS.md, Part 1).
- **Merging the bracket adds about 13.6 stops of usable range**: one frame records 10.35 stops
  at SNR ≥ 1, the merge 23.91 [23.89, 23.93] (ISO 200 noise model; 5.38 → 19.40 at SNR ≥ 10).
  The floor matches the analytic read-noise limit of the longest frame exactly.
- **The merge's brightness is right, its noise is not as low as predicted.** Against a 30-frame
  tripod average, the merge reads +0.4 to +0.9% bright on flat blocks, but its noise is 2.2–3.2x
  the model's even where misalignment cannot matter (7e), and up to 24x at edges (7d).
- **The local tone map keeps more detail in the lights, and the whole pipeline runs in 39% of the
  baseline's time.** In the
  brightest 1%, 0.36 of the fine-scale contrast against 0.25 for Reinhard (11b); the shipped
  pipeline takes 32.70 ± 1.97 s for 15 frames of 12 MP on an M1, half of it the local tone map
  (11a), against 82.85 ± 4.38 s for the Mertens baseline.
- **Exposure fusion's saturation term fails on white**: it zeroes every weight on a gray or white
  area, so the blend becomes a plain average and clipped exposures win (found building the local
  tone map; simulated window 0.45 of its texture kept vs. 0.66 without the term, after patch 036).
- Which tone map I would ship: **the local one** (better color and information in the dark areas,
  some detail in the brightest, a richer balance of colors on the ornament), at the price of
  17.03 ± 2.00 s of the 32.70 ± 1.97 s pipeline against 0.32 s for Reinhard; global may be right
  where speed matters (DECISIONS Part 4).
- 2026-12-09: Tracker created from the `project3.py` To Do, the assignment and the proposal.
- 2026-12-09: Project 2 library, calibration files and library tests synced; 219 tests pass.
- 2026-12-09: Critical path 3 written: `project3.py --bracket`, `my_library/hdr.py`,
  `my_library/hdr_figures.py`, `tests/test_hdr.py` (16 tests); 235 tests pass. Waiting on the
  real-data run.
- 2026-12-09: Decided: no `results.json` for Project 3 (not asked for by the assignment);
  `results.py` removed. Numbers go to CSV and LaTeX `.txt` instead.
- 2026-12-09: Q1–Q13 answered; sets renamed `Burst_*` → `Bracket_*`.
- 2026-12-09: Critical path 3 run on `Bracket_Dark_ISO200` (`misc/proj3_bracket_output.txt`).
  Clip level 4095 DN in R and B; the focus check is too narrow (Q14).
- 2026-12-09: Tracker resynced with everything so far (patch 005).
- 2026-12-09: Q14–Q17 answered; reference and movement bursts shot at 1/8 s and 1/4 s (Q16).
- 2026-12-09: Patch 006: focus check redesigned (Q14), Q17 ceiling table, 4095 DN used for every
  plane, linearity step (critical path 4). 240 tests pass.
- 2026-12-09: Patch 006 run (`misc/proj3_bracket_linearity_output.txt`): sill linear, flat white
  curved (Q21), no focus-slip pattern but ratios lean above 1 (Q20), green reaches 4095, bulb
  probe misses (Q18).
- 2026-12-09: Patch 007: `--crops` step; linearity figure split into two captioned figures;
  capture-order talking point. 241 tests pass.
- 2026-12-09: Patch 008: silenced the `All-NaN slice` warning from `hdr.bracket_clip_levels`
  (green never clips on the ISO 200 bracket). Harmless: the result was already correct.
  242 tests pass, with warnings treated as errors.
- 2026-12-09: Review of `project3.py`, `hdr.py`, `isp.py` for mathematical accuracy. Valid
  algorithms, correctly implemented, with one logic bug (focus gate), two assumptions (green clip
  margin, electrons on a filtered-noise K) and three statistical points (unweighted fits, crude
  bootstrap, dark frames only at 0.1 s). `isp.py`: no errors.
- 2026-12-09: Patch 008b: clip threshold 0.99 of the span; focus gate on the sharper frame.
  243 tests pass.
- 2026-12-09: Patch 009: noise correlation sum S and K_true; G1–G2 term in the focus check;
  linearity noise band. Run: S = 0.590, ρ(G1, G2) = 0.212, K_true = 0.466 DN/e⁻. 250 tests pass.
- 2026-12-10: Patch 010: weighted linearity fits, fitted scatter, parametric bootstrap-t CIs.
  256 tests pass.
- 2026-12-10: Patch 011: intercepts to 0.001 DN; crop comments. Run: all six linearity curves
  linear; bulb probe on the bulb, and its green falls below the clip threshold (Q22); focus
  0.92–1.48 (Q20). Tracker and DECISIONS.md updated.
- 2026-12-10: Q22 answered (the bulb is clipped white at 1 s while its green reads 4018 DN); Q23
  moved to winter break. Patch 013: clipping from the whole bracket (`hdr.ladder_clipped_masks`),
  check 3d, used by check 3b and `bracket.png`. 260 tests pass.
- 2026-12-10: Patch 014: bracket alignment (critical path 5), `--align`. Plain cross-correlation
  on common-range neighbour pairs, chained from a reference; phase correlation kept as the
  cross-check after it erred about twice as much on simulated brackets. 266 tests pass, warnings
  as errors. Waiting on the real-data run.
- 2026-12-10: Patch 014 run (`misc/proj3_align_output.txt`): tripod moved up to 1.84 plane px
  in three steps; phase correlation within 0.19 px; rotation ≤ 0.030°.
- 2026-12-10: Patch 016: `--sample` writes the ornament-zoom and sill-right crops (every frame,
  raw DN, JSON sidecars; about 9.3 MB) to `sample/` for committing, and a preview of what they
  hold to `output/`. It is left out of the default run so committed files are only rewritten on
  request. The full ornament crop (about 51 MB) was rejected for size (Q25). 278 tests pass.
- 2026-12-10: Patch 015: color radiance map (critical path 6), `--merge`. Inverse-variance merge
  of the aligned bracket with resampling-aware noise, clip masks rebuilt on aligned frames,
  per-frame consistency check, `radiance.hdr`. 274 tests pass, warnings as errors. Waiting on
  the real-data run.

- 2026-12-10: Patch 017: noise and dynamic range (critical path 7), `--noise`,
  `--reference-dir`. Car frames 1149–1154 dropped by name (Q16); other changed frames dropped by
  score. 284 tests pass, warnings as errors. Waiting on the real-data run.
- 2026-12-10: Patch 017 run (`misc/proj3_noise_output.txt`): DR as computed. 7d nonsense (bias
  +430 to +1010%, noise 4,500–6,700%, ratio about 100): the reference was registered at
  (−122.87, +11.78) px with no check that it lined up. Patch 018: three registration checks
  (two estimators agree, quadrants move together, the match improves) gate 7d, plus
  `reference_registration.png` to judge by eye; the reference is shifted with the all-pass Fourier
  shift (bilinear gave −2.9% bias in the darkest simulated band). 286 tests pass.
- 2026-12-10: Patch 019: global tone map (critical path 8), `--tonemap`. Reinhard on luminance
  with colors kept, checked against notebook A's gray formula exactly. 290 tests pass.
- 2026-12-10: Patch 018/019 run: 7d skipped, the burst is reframed (Q26). 8a: Reinhard keeps
  slope 0.86 at the median, 0.019 at the 99.9th percentile (144,960 DN/s); the linear scales are
  5.9 stops apart; 12.2% of pixels have a channel at 255 (Q24).
- 2026-12-10: Patch 020: `tonemap_<crop>.png` and `reinhard_<crop>.png` for the ornament and
  ornament zoom, with the whole image's curves. Fixed `RuntimeWarning: invalid value in divide`
  in `merge_radiance`: den² underflowed to 0 where den was tiny; now (var / den) / den.
- 2026-12-10: Patch 021: Mertens exposure fusion (critical path 9), `--fusion`. With OpenCV's
  settings it matches `cv2.createMergeMertens` (simulated: mean |diff| < 0.002, max < 0.02);
  the used weights keep the notebook's 1 px blur and 0.01 floor. 295 tests pass. Bracket and
  burst reshot for 7d (Q26), not yet organized.
- 2026-12-10: Patch 022: `fusion_crops.png`, the four fusion panels (largest weight, pixel by
  pixel, smoothed, band by band) for the ornament and ornament zoom only, no whole image, for the
  README.
- 2026-12-10: Reshoot (`Reshoot_ISO200/Bracket1`, `Burst_125ths`, 30 frames): the reference now
  registers (all three checks pass) and 7d reports: bias +0.8 to +3.0%, but measured noise 3.8 to
  24 times the model, growing with brightness. Not yet explained (see Q27).
- 2026-12-10: Patch 023: every step has a number (its critical-path item, as in the check
  numbers), and so do its output folder and files: `03_bracket`, `03b_crops`, `04_linearity`,
  `05_align`, `06_merge`, `07_noise`, `08_tonemap`, `09_fusion`, `11_sample`; e.g.
  `07_noise/07_reference_check.csv`. The step banners print the number too. The crops step now
  runs right after the bracket step. File names elsewhere in this tracker and in DECISIONS.md
  are the older, unnumbered ones. Tests find the reference burst by its path (`REFERENCE_DIR`),
  not by "Bursts" in the name, which the reshoot folder does not have.
- 2026-12-10: Patch 024: check 7e, 7d on flat blocks only (`hdr.flat_mask`: where a 0.2 px
  shift changes a block by at most half its noise sd, so misregistration alone can raise the
  ratio to 1.12 at most). Two traps found on simulated data and fixed: choosing blocks by the
  reference's own gradient and its own per-pixel variance favored blocks where its noise was
  smooth or its variance estimate large, and the ratios read 0.1-0.9. Blocks are now chosen on
  the even frames' mean with a smoothed variance and measured against the odd frames' mean.
  Simulated (6-frame reference): ratios 0.80-1.00 except the darkest band, which is dominated by
  the reference's own noise (wide CI). 297 tests pass.
- 2026-12-10: Patch 025: local tone map (critical path 10), `--localtone`. Found: Mertens'
  saturation term zeroes every weight on a gray or white area, so the blend there becomes a plain
  average and clipped exposures win (simulated window fused to 0.95 of white, 0.19 of its texture
  kept). Off for the local map, where all virtual exposures share their chromaticity; the window
  then keeps 0.77 of its texture against Reinhard's 0.15. Still on in the bracket fusion (9), as
  in Mertens and OpenCV. 302 tests pass.
- 2026-12-10: Patch 026: `10_virtual_exposures_<crop>.png` for the ornament and ornament zoom:
  the crop's virtual exposures (same scale and stops as the whole image) and, on the right, the
  fused local tone map, for the README.
- 2026-12-10: Patch 027 (critical path 11, part 1):
  - `--data sample` runs align, merge, noise (7a, 7b), both tone maps, fusion and the local tone
    map on the committed crop (`sample/<set>_ornament_zoom.npy`), writing to
    `output/project3_sample/`. Crops are shifted by the sample's origin and kept if they fit.
    The one-command reproduction is `uv run python project3.py --data sample`, once the sample
    `.npy` is committed (Q25).
  - `--speed` (11_speed): every stage of the shipped pipeline (load, clip masks, align, merge +
    color, global and local tone maps) and the Mertens baseline, `--repeats` runs (default 3)
    after a discarded warm-up; mean ± sd, slowest stage, image size, CPU (`hdr.time_pipeline`,
    `hdr.machine_description` from Project 2). Not in the default run. The sample step's number
    is now `11b`. 305 tests pass.
- 2026-12-10: Patch 028 (critical path 11, part 2): `--compare` (`11c_compare/`), in the default
  run after the local tone map and in `--data sample`.
  - 11b, results table: best single frame (most usable blocks, developed at its own exposure),
    Mertens fusion, merged + global, merged + local. DR at SNR ≥ 1 and usable share (from 7a,
    7b), detail kept in the darkest 25% and brightest 1% with tile-bootstrap CIs
    (`hdr.detail_kept_ci`), range kept.
  - `11c_compare.png`: notebook A part 7 with all four outputs, whole image plus the most
    detailed dark and bright windows at full resolution.
  - 11c, failure windows picked automatically (`hdr.pick_window`): where frames disagree with
    the merge (max |chi| > 5, from `frame_consistency(..., return_map=True)`), the brightest
    light, the noisiest shadows; `11c_failures.png` (four outputs plus the chi map),
    `11c_chi_map.png`. 309 tests pass.
  - Fabrication paragraph drafted in DECISIONS.md Part 8.
- 2026-12-10: Reshoot runs committed (`misc/proj3_*_output.txt`, `proj3_full_data_compare_output.txt`,
  `proj3_full_data_speed_output.txt`): every step through 11 run on `Reshoot_ISO200/Bracket1`;
  results in "Where things stand". Tracker updated to match.
- 2026-12-10: Patch 030: `11c_compare_crops.png` (the dark and bright detail windows, four
  outputs, no whole frame) and `11c_chi_map_crop.png` (the "frames disagree" window: local tone
  map, best single frame, max |chi|), for the README and report. That window, above and to the
  right of the flat white, is cleared for the README (it has the most movement).
- 2026-12-10: Review of the reshoot code (alignment through compare) for mathematical accuracy.
  Patch 031 (point 1 of 4): 7e used a fixed 0.2 px guard while the reference's local residual is
  up to about 0.8 px; it now uses the measured residual, and 7f adds a single-frame control.
  311 tests pass. Open from the review: resampling the dominant 1 s frame flatters 6b and 7b;
  short frames read high (exposure times); per-plane merge weights (Q5).
- 2026-12-10: Patch 032 (review point 2): the alignment reference is the frame that carries the
  merge (longest unclipped on the most blocks), so it is not resampled; 6b and 7b compare noise
  as recorded, with the after-resampling noise beside it; 7f's frame moved by a Fourier shift.
  312 tests pass. Rerun `--align` through `--compare`: every step after alignment changes a little.
- 2026-12-10: Professor's scope change recorded (section "Scope change"): no pipeline diagram,
  one test is enough, a command-line script is enough, report at most 4 pages, one failure
  crop, no speed measurement, one tone map (comparison optional), minimize binaries, separate
  repo. Speed, both tone maps and their comparison, extra failure windows and the test suite are
  now above spec. Capture log done (`misc/capture_log.txt`). New Q28 (which sample to commit).
- 2026-12-10: Patch 034 (review point 4): the inverse-variance weights are now one set per frame,
  from the block's green, shared by R, G and B, as the docstring and Q5 intended; each plane's
  predicted noise still uses its own variance. Effect small (old tint at most 0.1-0.6% of R:G for
  1-5% exposure errors). 314 tests pass. Open from the review: point 3 (short frames read high).
- 2026-12-10: Patch 035 (review point 3): each neighbor pair's exposure ratio measured from the
  frames (`hdr.exposure_ratios`, ratio of sums on blocks both record linearly, tile-bootstrap CI),
  chained from the alignment reference (`hdr.effective_exposures`), and used by the merge; check
  6c prints them with each frame's mean chi under EXIF and measured times; 7d scales to the
  reference's effective exposure. 317 tests pass. Rerun `--merge` onward; 6c on the reshoot shows
  how far the short frames' EXIF times are off.
- 2026-12-10: Patch 036 (review minor points): chi in the frame-consistency check now takes the
  frame's own share of the merge out of its noise (agreeing frames read RMS about 1 whatever
  their share); the merge's taper is judged on the frame smoothed 1.5 px (own-value bias -0.02%,
  smaller than the review guessed); the resampling factor includes the lag-1 noise correlation;
  virtual exposures aim at sRGB mid-gray (0.214 linear). The DR intervals' K/read correlation is
  documented, not fixed (no covariance kept). 319 tests pass. Rerun `--merge` onward.
- 2026-12-10 (11:45): Your items done: failures looked at (DECISIONS Part 8, fabrication notes),
  sample committed (`8e22b08`), capture log, bracket rerun (15 frames), every step rerun after
  patches 031–036. Results table above updated. 7f: the merge adds noise its model misses, about
  1.7x on flat blocks; the comparison itself is sound (one frame reads 1.03–1.20). Checked by
  Claude Opus 5.5: `uv run python project3.py --data sample` on a clean checkout of `bf63d6a`
  runs every sample step in about 40 s, no warnings. Critical path 11 done; 12 (write-up) left.
- 2026-12-10: Which tone map I would ship: the local one, in my words in DECISIONS Part 4 (patch
  038); talking points' 11a/11b numbers brought up to the rerun.
- 2026-12-10: Patch 040: README numbers brought up to the latest full run
  (`misc/proj3_output.txt`). Patch 041: the same outside the README: tracker results table (6a,
  6c, 7d, 7e) and Q27's update, a talking point, DECISIONS Parts 4, 6 and 8, the
  `local_tonemap_fusion` docstring. 7e now reads 1.68 and 1.87x the model (was 1.62 and 1.80);
  the simulated window keeps 0.45 / 0.66 of its texture with / without Mertens' saturation term
  since patch 036 (was 0.19 / 0.77). Earlier dated entries above are left as they were.
- 2026-12-10: Patch 042: five README statements corrected (focus check, exposure steps, fusion vs.
  OpenCV, tripod drift, a caption's Fourier-shift guess). Patch 043: check 9b fed OpenCV BGR, but
  `MergeMertens` takes RGB (its contrast uses RGB2GRAY), so its 0.0091 / 0.0025 were against a
  red-blue-swapped OpenCV; fixed, test tightened to float rounding, a test for the trap; the
  capture log's "2 stops per exposure" corrected to 1; speed numbers from the rerun after patch
  035 (32.70 ± 1.97 s shipped, 82.85 ± 4.38 s baseline) in README, tracker and DECISIONS.
- 2026-12-10: Patch 044: 9b rerun after 043. OpenCV's settings now match OpenCV to float
  rounding on the real bracket (0.0000, 140.6 dB); the notebook's weights differ by 0.0092
  (39.6 dB). README, tracker and DECISIONS updated; the fusion output's 6a/6b tables match the
  merge output already cited, so nothing else changed.
- 2026-12-10: Patch 045: the flat-block brightness bias (7e) now carries its 95% intervals
  (`07_reference_check_flat.csv`): +0.14 [+0.07, +0.21], −0.23 [−0.32, −0.15], −0.18 [−0.30,
  −0.06]%. The point estimates stay within 0.25%, the intervals within 0.32%, none includes zero.
- 2026-12-10: Patch 046: attribution audit against notebook A, cell by cell. Credit added where it
  was missing (load_bracket, electrons_per_pixel, bracket_summary, bracket_shifts' chaining,
  log_average, merged_snr, window_scores, pick_window, virtual exposures, and the figures for
  parts 2, 4, 6 and 7) or vague ("notebook A" without his name); the papers in the README cited
  in the functions that implement them (Debevec and Malik, Reinhard et al., Burt and Adelson,
  Mertens et al., Janesick). Module attributions list every adapted function. Docstrings only.

## Patch log

Patches are numbered in sequence from here on (`005-...patch`, `006-...`), so they can be named
from the command line. Earlier patches all came out as `0001-...`.

| #    | Subject                                                                                                                               | Commit on `main`           |
| :--- | :------------------------------------------------------------------------------------------------------------------------------------ | :------------------------- |
| 001  | Add Project 3 tracker; index verifications in DECISIONS.md                                                                            | `2d59a44`                  |
| 002  | Sync my_library, calibration and library tests from Project 2                                                                         | `2cd22d5`                  |
| 003  | Remove leftover results.json references                                                                                               | folded into `2cd22d5`      |
| 004  | Load and check the ISO 200 bracket (critical path 3)                                                                                  | `fd611b3`                  |
| 005  | Resync tracker; credit Opus 5.5; correct the 4077 DN claim                                                                            | `262282f`                  |
| 006  | Focus check on every frame (Q14), ceiling table (Q17), linearity step                                                                 | `d7bd219`                  |
| 007  | Crop-location figures; linearity figures split and explained                                                                          | `1d34440` (was `424a7f3`)  |
| 008  | Fix the All-NaN warning in `bracket_clip_levels`                                                                                      | folded into `1d34440`      |
| 008b | Clip threshold 0.99 of span; focus gate on the sharper frame (file `patch_008_clip_fraction_focus_gate`; renamed here, 008 was taken) | `614b7b2`                  |
| 009  | Noise correlation sum S, K_true, linearity band, G1/G2 focus term                                                                     | `0a4a126`                  |
| 010  | Weighted linearity fits; parametric bootstrap-t CIs                                                                                   | `19aafd3`                  |
| 011  | Intercepts to 2 decimals (3 in the run); weighted results recorded                                                                    | `6f6be24` (was `e8ca440`)  |
| 012  | Tracker and DECISIONS.md: Dec 10 runs, patches 008b–011                                                                               | folded into `6f6be24`      |
| 013  | Clipping from the whole bracket (Q17, Q22); check 3d                                                                                  | `d5c8c24`                  |
| 014  | Bracket alignment (critical path 5): chained cross-correlation, rotation check                                                        | `7d01a93`                  |
| 015  | Color radiance map (critical path 6): inverse-variance merge, consistency check, `radiance.hdr`                                       | `f869c5e`                  |
| 016  | Committed sample crops (`--sample`), preview kept out of git                                                                          | `a3a2ec6`                  |
| 017  | Noise and dynamic range (critical path 7): merged SNR, DR with CIs, reference burst comparison                                        | `fa8ba23`                  |
| 018  | Registration checks gate 7d; Fourier shift for the reference; registration figure                                                     | `70113ba`                  |
| 019  | Global tone map (critical path 8): Reinhard on luminance, linear comparisons, check 8a                                                | `a9d4a1c` (018: `70113ba`) |
| 020  | Ornament crop tone maps; fix the 0 / 0 warning in the merge variance                                                                  | `4e324ca`                  |
| 021  | Mertens exposure fusion baseline (critical path 9), checked against OpenCV                                                            | `8254ddd`                  |
| 022  | `fusion_crops.png`: fusion.png's panels for the ornament crops only (README)                                                          | `5829605`                  |
| 023  | Number every step, its output folder and its files (`07_noise/07_noise.png`)                                                          | `a0b03d3`                  |
| 024  | Check 7e: 7d on flat blocks only (Q27); flat points in `07_noise.png`                                                                 | `ea0fb60`                  |
| 025  | Local tone map (critical path 10): virtual exposures of the radiance map, fused; detail kept (10b)                                   | `8d8f0d4` (with 026)      |
| 026  | `10_virtual_exposures_<crop>.png`: the ornament crops' virtual exposures and the fused result (README)                             | folded into `8d8f0d4`     |
| 027  | One-command run on the committed sample (`--data sample`); `--speed` (critical path 11)                                              | `237d2f1`                 |
| 028  | `--compare` (11c): results table, the four outputs side by side (part 7), failure windows, chi map                                  | `2b142ad`                 |
| 029  | Tracker: status and results after the reshoot runs                                                                                    | pending                    |
| 030  | `11c_compare_crops.png`, `11c_chi_map_crop.png`: the compare and chi map figures without the whole frame                              | `a668ac0`                  |
| 031  | 7e guards against the measured local residual (`hdr.residual_shift_field`, 7c grid); 7f control: one frame vs. the reference | `1ce167d`                  |
| 032  | Alignment reference = the frame carrying the merge; 6b/7b noise as recorded; 7f frame Fourier-shifted | `3ce3daf`                  |
| 033  | Tracker: professor's scope change | `3ce3daf` |
| 034  | Merge weights shared by the four planes, from green (review point 4, Q5) | `5c4dd8a` |
| 035  | Exposure times measured from the frames (check 6c), used by the merge (review point 3) | `5ea3d58` |
| 036  | Review minor points: chi without the frame's own share, smoothed taper, resampling factor with rho, sRGB mid-gray for virtual exposures | `739455e`                  |
| 037  | Tracker and DECISIONS: rerun results, 7f, failures looked at, Q27, Q28 | pending |
| 038  | Which tone map I would ship (local), in DECISIONS Part 4 | this patch (on 037) |
| 039  | Part 8 fabrication numbers (7d, 7e); README tripod-reference file range (`APC_1285`–`APC_1314`) | `22e6419` |
| 040  | README numbers brought up to the latest full run (7e table, 6c, 8a, simulated window, captions) | `86ad5db` |
| 041  | Stale numbers outside the README: tracker table and Q27, DECISIONS Parts 4, 6, 8, `local_tonemap_fusion` docstring | `86ad5db` |
| 042  | README: five inaccurate statements corrected | `36aa724` |
| 043  | 9b feeds OpenCV RGB; capture log's stop size; speed rerun numbers in README, tracker, DECISIONS | `fd16318` |
| 044  | 9b rerun numbers (fusion output after 043) in README, tracker, DECISIONS | `fd16318` |
| 045  | Flat-block bias intervals (7e) in README and DECISIONS | `886686f` |
| 046  | Attribution audit: Prof. McNames' notebook A and the cited papers credited in every function that uses them | this patch |
