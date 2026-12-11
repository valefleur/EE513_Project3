# Project 3 Decisions and Verification Log

Track A, bracketed-exposure HDR pipeline. Working document: update it as work happens, and use it as the source for the decisions-and-verification statement and the report.

Last updated: 2026-12-09 (Part 1)

Plan, photo shoots and open questions (Q1–Q13) are in [`PROJECT3_TRACKER.md`](PROJECT3_TRACKER.md). This file
holds what was decided, what was verified and what I am still unsure about.

**How to use this file**

- One section per part of the project. Each has the same headings: _Decided_, _Rejected_, _Verification_, _Open questions_, _Code_.
- Code is referenced as `module.py :: function_name`, with no line numbers, because those move.
- Mark each claim as **measured** (I ran it on real data), **tested** (a unit test or synthetic case covers it), or **assumed** (not checked yet). Keep the distinction when writing the report.
- Failure modes I actually hit go under _Verification_, in the order I found them.

**AI tools used (running list, for the statement)**

- Claude (Anthropic chat interface): drafted the proposal; explained exposure bracketing, Mertens fusion, and bootstrap confidence intervals; wrote `linearity_test.py` and `tests/test_linearity_test.py`, building on my Project 2 `my_library`. I ran the script on my own captures and decided what to change next.
- Claude Opus 5.5 (Anthropic, Claude Code): built `PROJECT3_TRACKER.md` from the `project3.py` To Do, the assignment and the proposal, including the gap and dependency review (G1–G12).
- Claude Opus 5.5 (Anthropic, Claude Code): wrote critical-path item 3 (`hdr.py`, `hdr_figures.py`, `run_bracket`, `tests/test_hdr.py`) as a patch; its own tests caught the false clip level (Part 1, failure mode 1).
- Claude Opus 5.5 (Anthropic, Claude Code): synced the Project 2 library (patches 002–003); after the real run, found that the focus check covered only 4 of 15 frames (Part 1, failure mode 3) and that the 4077 DN ceiling did not hold per pixel; resynced the tracker (patch 005).
- Claude Opus 5.5 (Anthropic, Claude Code): redesigned the focus check, tested five sharpness metrics on simulated brackets (four failed; Part 1, failure modes 4–7), added the ceiling table and the bracket linearity step (patch 006).
- Claude Opus 5.5 (Anthropic, Claude Code): read the patch 006 run (green clipping spread, focus-ratio lean, flat-white curvature), added crop-location figures and split the linearity figure (patch 007).
- Claude Opus 5.5 (Anthropic, Claude Code): wrote the bracket alignment (patch 014), and switched the main estimator to plain cross-correlation after comparing it with phase correlation on simulated brackets.
- Claude Opus 5.5 (Anthropic, Claude Code): wrote the color radiance map (patch 015), including the inverse-variance merge and the resampling-aware noise model, both checked by Monte Carlo on the course sensor model.
- _(add tools and what they did for later parts)_

**Credit.** Course material and code adapted from Professor James McNames' EE 513 notebooks and `psu_imaging.py` are credited in the source files where used.

---

## Part 0: Is the iPhone DNG linear? (linearity test)

**Goal.** The merge in Part 3 assumes raw signal is proportional to exposure time. Before building on that, check it on flat white frames at many shutter times, and find out what the DNG has been through.

**Code**

- Entry point: `linearity_test.py :: main`
- Reading files: `collect_levels`, `patch_slices`, `capture_time`
- Statistics: `fit_linearity`, `bootstrap_fit_ci`, `bootstrap_patch_ci`, `build_curves`, `analyze_curves`
- Light and drift checks: `check_series`, `frame_ratios`, `drift_report`
- Output: `print_report`, `plot_results`
- Vendor noise model check: `linearity_test.py :: main` calls `my_library.image_metadata.compare_noise_profile` on the first file
- Spatial-processing check: `neighbor_correlation_test.py :: main`, with `file_table`, `group_table`, `choose_group`, `pick_pair`, `pair_correlations`, `center_autocorrelation`, `summarize`; built on `my_library.noise_measurement` (`neighbor_correlation`, `remove_plane`, `autocorrelation`)
- Reused from Project 2: `my_library.image_metadata` (`get_image_paths`, `raw_metadata`, `assert_one_camera`), `my_library.linear_light.green_plane_from_raw`, `my_library.camera_specs.IPHONE_16_PRO_MAX`
- Tests: `tests/test_linearity_test.py`, `tests/test_neighbor_correlation_test.py`

**Run**

```
uv run linearity_test.py <folder of flat white DNGs>
uv run linearity_test.py <folder> --grid 3        # also bootstrap over patches
uv run neighbor_correlation_test.py <folder>      # sharpening / smoothing check on a pair
uv run neighbor_correlation_test.py <new folder> --compare-folder <old folder>
```

Outputs (written under the `--out` folder; the default is `output/Project3/linearity`): `linearity.png`, `linearity_fits.csv`, `linearity_levels.csv`, `linearity_responsivity.csv`. The neighbor-correlation script writes `neighbor_correlation.png` and `neighbor_correlation_patches.csv` under `output/Project3/neighbor_correlation`.

### Captures

|                       | Set A (old)                                                                                                                 | Set B (new)                                                                                                                                      |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| Folder                | `images/iPhone16/Lightroom/ISO64_Sunset/`                                                                                   | `images/iPhone16/Lightroom/Project3/linearity/`                                                                                                  |
| Purpose               | HW3 noise and linear light flat fields. These are also the flat fields Project 1's 10.93-stop dynamic range was measured on | Project 3 linearity test                                                                                                                         |
| ISO                   | 64                                                                                                                          | 200                                                                                                                                              |
| Files / shutter times | 54 / 27                                                                                                                     | 53 / 22                                                                                                                                          |
| Light                 | Sunset daylight (changing)                                                                                                  | One non-LED, non-dimming bulb                                                                                                                    |
| Camera handling       | not recorded here                                                                                                           | Tripod, remote trigger; I touched the phone to change shutter speed, but not during exposure                                                     |
| Lightroom state       | Older version, visible sharpening seen on other images from this period                                                     | Updated to reduce processing on DNG (version and setting: **TODO record**). **Neighbor correlation did not change** (see Noise-processing check) |
| Capture order         | unknown (files sorted by name)                                                                                              | File-name order = capture order, per `misc/shutter_speed_log_linearity_set.txt`; the script also orders by EXIF capture time                     |

### Decided

- **Test the mean of a flat patch against exposure time, on the two green planes only.** Greens are the best-sampled channel and `green_plane_from_raw` already handles them. Red and blue are not tested. _(assumed OK for a linearity check; revisit if white balance in the merge turns out to matter)_
- **Three tests of linearity, each with a 95% bootstrap CI.** Intercept (a black-level error shows up here, converted to DN by `analyze_curves`), residual from the best line through the origin, and the log-log exponent (a tone curve or gamma shows as an exponent far from 1; a 1/2.2 gamma gives 0.45).
- **Bootstrap over exposure levels, not pixels** (`bootstrap_fit_ci`). Pixels in one patch share a shutter time and are not independent measurements. With `--grid` greater than 1, `bootstrap_patch_ci` resamples patches too.
- **Separate "straight line missing the origin" from "curved"** (`fit_linearity` returns `line_resid`; `analyze_curves` uses it for the verdict). An offset is a black-level problem. A curve is a tone-curve problem. They need different fixes.
- **Verdict thresholds are my defaults, not standards:** exponent within 0.02 of 1 (`--tol-exp`) and residual of at most 1% of top-of-range signal (`--tol-resid`). Say so in the report.
- **Clip detection uses 0.99 of the span, not 1.0** (`collect_levels(clip_level=0.99)`). See failure mode 1 below.
- **Drop exposures above 0.9 mean signal** (`build_curves(max_level=0.9)`) so shoulder compression near saturation does not bend the fit. _(assumed; not tested whether 0.9 is the right cutoff)_
- **Order frames by EXIF capture time, falling back to file name** (`collect_levels`, `capture_time`). The printed output states which was used.
- **Report repeat spread in DN, and in percent only where the signal is at least 20 DN above black** (`check_series(min_dn=20)`). See failure mode 3.
- **Go: proceed to the scene bracket with the current Lightroom setup (decided after the Set B rerun).** The DNG is linear to within about 0.5% of full scale and the fitted black level matches the dark frames. Nothing about linearity requires changing Lightroom. Conditions: run the noise-tag check on one Set B file (still open, see Open questions), and treat short exposures as lower-trust (next item).
- **Provisional trust rule: radiance from exposures shorter than about 8 ms under a mains lamp is lower-trust until the dim-end retest.** Weight it down or exclude it in the merge, and say so in the report. This is a working rule from the Set B dim-point result, not a measured cutoff.
- **Judge sharpening and smoothing from the noise, not from the flat-field mean.** The linearity test is nearly blind to spatial processing (a flat-field mean barely changes under sharpening or denoising). Independent pixel noise has zero neighbor correlation, so `neighbor_correlation_test.py` measures the lag-1 correlation of the difference of two same-shutter frames: negative means sharpening-like, positive means smoothing-like.
- **Neighbor correlation is computed on the plane-removed difference** (`noise_measurement.remove_plane`, then `neighbor_correlation`). A smooth light change between the two frames is positively correlated on its own and would be mistaken for smoothing. Tested with a synthetic gradient.
- **Pair choice (`choose_group`, `pick_pair`):** two frames at a shutter time that is a whole multiple of 1/120 s (within 0.05) and at least 2 cycles long, so mains ripple averages out, with the mean signal near 0.5 of the span above black, where shot noise dominates. The two frames adjacent in EXIF capture time are used, to keep light drift small. For a second folder (the old Set A), the group closest in signal level to the main pair is used instead, and the ripple filter is off unless requested, since that set was not shot under a mains lamp.
- **Report the mean with a bootstrap 95% CI over patches and green planes (3 x 3 patches x 2 planes by default), next to the pure-noise band** of 1.96 / sqrt(number of pixel pairs). The reading is by CI only (excludes 0 on the negative or positive side, or indistinguishable from 0). I did not set a magnitude threshold.
- **One ISO for the bracket, the PTC pairs, and the dark frames.** Set B is ISO 200 and the Project 1 PTC and darks were ISO 64. _Which ISO to use is still open._ ISO 64 gives more single-frame range and matches Project 1, but needs more light and, if the old files were processed, the darks must be reshot anyway.

### Rejected

- **Judging linearity by eye on a tone-mapped image.** A tone-mapped and a linear image can look equally fine on screen.
- **Bootstrapping over pixels.** Gives an uselessly tiny interval.
- **One "NOT LINEAR" verdict for both offsets and curves.** My first version did this and mislabeled a 12 DN black-level error as a curve (failure mode 2).
- **Trusting the sunset set (Set A) as a clean test.** The light was changing. It can't separate lighting from DNG processing.
- **Reading the absent `NoiseReductionApplied` tag as "no noise reduction was applied."** The tag is missing from the file, so the file declares nothing either way, and I do not know what the DNG spec implies when it is absent.
- **Treating the `NoiseProfile` tag as a measurement.** It is a noise model written into the file by the camera pipeline. It does not say whether the pixels were filtered.
- **Expecting the Lightroom setting change to remove the sharpening-like processing.** I changed the setting and tested it: the neighbor correlation is the same in the old and new sets (about -0.08 in both). The visible sharpening I saw earlier did not change either.
- **Reusing Project 1 ISO 64 dark pairs for Set B.** Noise floor and conversion gain depend on ISO. Set B is ISO 200.

### Verification

**Tested (unit and synthetic, `tests/test_linearity_test.py`, 13 tests passing):**

| Test                                                                                   | What it checks                                                     |
| -------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| `test_perfect_line_has_unit_exponent_and_zero_intercept`                               | Exact line gives exponent 1, intercept 0                           |
| `test_wrong_black_level_shows_up_as_intercept_in_dn`                                   | A 20 DN black error is recovered, and called an offset not a curve |
| `test_gamma_tone_curve_is_flagged_not_linear`                                          | 1/2.2 gamma gives exponent 0.4545 and `NOT LINEAR (curved)`        |
| `test_linear_with_noise_passes_and_ci_contains_truth`                                  | Noisy line passes, CI contains 1                                   |
| `test_small_offset_with_noise_is_not_called_a_tone_curve`                              | An 8 DN offset with noise stays an offset                          |
| `test_too_few_points_is_reported_not_fitted`                                           | Fewer than 5 usable exposures is reported, not fitted              |
| `test_clipped_exposures_are_excluded`                                                  | Clipped exposures are dropped                                      |
| `test_patch_slices_stay_inside_and_center_patch_is_centered`                           | Patch geometry                                                     |
| `test_collect_levels_recovers_signal_from_fake_files`                                  | File-reading path with fake raw frames (no real DNG used)          |
| `test_capture_time_is_none_for_a_missing_file`                                         | Falls back instead of crashing                                     |
| `test_relative_error_at_dim_points_is_reported_even_when_full_scale_residual_is_small` | The dim-point check catches what the full-scale residual hides     |
| `test_drift_is_visible_in_responsivity_vs_capture_order`                               | Drift injected along a shuffled capture order is found             |
| `test_sorted_sweep_is_flagged_as_unable_to_separate_drift_from_exposure`               | A steady-order sweep triggers the confound warning                 |

**Measured on real data (as run, my numbers):**

_Set A, ISO 64, sunset light:_

- Verdict `NOT LINEAR (curved)`: free-intercept line misses by 1.07% (threshold 1%), exponent 1.0293 [1.0271, 1.0310].
- Intercept -13.45 DN [-19.49, -6.79], black-level estimate 514.6 DN. Dark frames from HW3 gave about 527.4 DN, declared 528. The fit disagreeing with the dark frames means the intercept is curvature extrapolated to zero, not a real black-level error.
- Repeat spread within pairs maximum 0.40%, which only compares frames shot back to back and cannot see drift across the sweep.
- Conclusion: borderline. **Not** evidence of a tone curve. The changing light is a confound I can't remove from this set.

_Set B, ISO 200, steady bulb (latest run, with the updated script):_

- Verdict `LINEAR` for both green planes: exponent 0.9903 [0.9655, 1.0083], intercept -0.81 DN [-2.63, +0.42], black-level estimate 527.2 DN (declared 528, my HW3 dark frames about 527.4), residual rms 0.16% and max 0.51% of top-of-range signal (free-intercept line max 0.50%). 20 points used, 2 excluded. The two longest exposures (0.333 s and 0.5 s) plateau at about 3549 DN above black, which is the sensor ceiling, and are the 2 excluded points.
- The fitted black level agrees with the independent dark-frame value. That is the strongest single check so far.
- **Bright and mid range (about 88 DN to 2,800 DN above black, roughly 5 stops): responsivity within about ±2.5% of a straight line** (read from the responsivity-vs-exposure panel, not a computed bound).
- **Dim end, measured:** the script's dim-point check reports a worst relative error of **+13.3% at 0.002 s (25 DN above black)**, over 13 points at or above the 20 DN floor. In the responsivity panels the frames at 2 to 4 ms swing between about 0.88 and 1.14 (read from the plot). Both frames of each pair agree closely (0.14 DN apart at 0.002 s), so the error repeats at a given shutter value and is not random noise. The earlier hand arithmetic from the table agrees: signal rises 1.5% from 0.002 s to 0.0025 s for a 25% longer exposure.
- **Cause not yet identified.** Candidates: ripple from the lamp, EXIF `ExposureTime` not matching the real integration time, or a low-signal effect. Why it matters: the merge divides by exposure time, so a 10% error here becomes a 10% radiance error in the brightest regions of a scene.
- **Repeat spread:** worst case 2.53% (0.65 DN) at 0.0025 s. The 14.5% from the first run is gone (failure mode 3).
- **Drift (bookend groups):** the 6 frames at 0.25 s spread 1.01% (28 DN) and the 4 frames at 0.025 s spread 0.76%. At 0.25 s about 30 ripple cycles average out, so this is drift or movement, not flicker. In the responsivity-vs-capture-order panel the 0.25 s frames go from about 1.009 early to about 0.996 mid-session to about 0.987 late (read from the plot). That is roughly 2% over about 50 frames; if the drift were linear, it would be about 0.5% over a 12-frame bracket (my extrapolation, assumed).
- **Numbers I am not using:** the script's overall responsivity scatter (5.55%) and fitted change over the session (-1.78%, Spearman rho -0.43, p = 0.0153) are dominated by the dim-point cluster, which has its own problem. The bookend reading is the cleaner drift estimate. Order and exposure were only weakly related here (rho -0.25), so the order/exposure comparison is informative.

**Failure modes I actually hit, in order:**

1. **Clip detection blind to the real ceiling.** Set A's top exposures plateau at a mean signal of 0.9949, which I derive as about 4077 DN. _(Update, Part 1: on the ISO 200 bracket, red and blue clip per pixel at exactly 4095 DN, the declared white level. So 4077 is a clipped-patch mean, not a per-pixel ceiling. Green is still unmeasured; see Part 1.)_ It is not the 4095 in `camera_specs.py`. My first clip check looked for 1.0, so it missed these frames. The four excluded points were caught by the 0.9 cutoff. Fixed with `clip_level=0.99`. **TODO: recheck the saturation value in `camera_specs.py`.**
2. **Black-level error labeled as a tone curve.** A synthetic 12 DN offset biased the exponent to 1.037 and was called `NOT LINEAR`. Fixed by adding `line_resid` and the `LINEAR WITH OFFSET` verdict in `analyze_curves`, with a test.
3. **False flicker warning on Set B.** The 14.5% spread at 0.0001 s was 0.07 DN on a signal of about 0.5 DN above black, so a percentage meant nothing there. Fixed by reporting DN, and a percent only above `min_dn`, in `check_series`. **Verified on the rerun:** the spurious 14.5% no longer appears.
4. **Possible mains ripple in Set B (suggestive only, and weaker than it looks).** The ripple heuristic in `check_series` fired: median spread 0.04% at whole multiples of 1/120 s versus 0.54% elsewhere. But every whole-multiple exposure in this set is also a long exposure, so "low spread at whole multiples" is confounded with "ripple averages out in a longer exposure". The whole-multiple points also are not exactly zero (0.025 s: 0.76%, 0.25 s: 1.01%), and those two are the multi-frame groups, which point to drift. Not a flicker measurement. To separate it, test short exposures that are whole multiples of 1/120 s (for example 1/120 s itself) against nearby non-multiples.
5. **Bookend drift of about 2% over the session.** Found from the 0.25 s and 0.025 s repeat groups, not from the sweep itself (see above). The drift check's own summary statistics were misleading here because the dim-point cluster dominates them.

**Assumed, not checked:**

- That `ExposureTime` in the EXIF matches the actual integration time at short shutter values. This is one candidate for the dim-point anomaly above (I have no evidence yet that it is the main one), and it matters for HDR since a bright window lands at short exposures.
- That Lightroom's updated setting actually removed sharpening and noise reduction. The linearity test is nearly blind to both because a flat-field mean is barely changed by sharpening.
- Real-DNG behavior of the drift and responsivity code now has one real run (Set B) behind it. Its summary statistics were dominated by the dim-point cluster, so I rely on the bookend groups and the plots instead.

### Noise-processing check (vendor `NoiseProfile` and neighbor correlation)

**Vendor tag, measured on one Set B file (`APC_0907.dng`, ISO 200, white 4095, black 528, span 3567 DN):**

- No `NoiseReductionApplied` line was printed, so that tag is absent (see Rejected).
- `NoiseProfile` (tag 51041) found, 1 pair: S = 2.5800e-04, O = 6.5373e-07, giving K = 0.9203 DN/e-, read noise sigma_r = 3.13 e-, knee = 9.8 e-. This is the vendor's model, not my measurement.

**Derived from those numbers (my arithmetic, assumed correct, not a PTC fit):**

- Full well about 3,876 e- (span / K). The SNR >= 1 signal with read noise 3.13 e- and shot noise is about 3.7 e-, so single-frame dynamic range at ISO 200 is about **10.0 stops**. Project 1 measured 10.93 stops at ISO 64 with a different method (PTC fit). This is only a sanity check on direction and size.
- If gain scales in proportion to ISO (an assumption), K at ISO 64 should be about 0.29 DN/e-. **TODO: compare with my Project 1 PTC K and record both.**
- The Project 1 / HW3 flat fields (Set A) had visible processing, and the 10.93 stops was measured on them. Set A and Set B show the same neighbor correlation (see below), so the processing is of the same kind in both. The single-frame number in the headline must still be **remeasured on files from the current setup** (ISO, light), as the proposal already says.

**Neighbor correlation (`neighbor_correlation_test.py`), tested on synthetic data (`tests/test_neighbor_correlation_test.py`, 12 tests):**

| Test                                                                                                                | What it checks                                                                                                                             |
| ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `test_white_noise_gives_zero_correlation_inside_the_pure_noise_band`                                                | Independent noise reads as indistinguishable from 0                                                                                        |
| `test_sharpened_noise_is_negative_and_smoothed_noise_is_positive`                                                   | Sign is right for a high-pass and a blur                                                                                                   |
| `test_smooth_light_change_between_frames_does_not_look_like_smoothing`                                              | Gradient plus offset between frames is removed by plane subtraction                                                                        |
| `test_center_autocorrelation_is_one_at_zero_lag_and_small_elsewhere_for_white_noise`                                | Autocorrelation panel behaves for white noise                                                                                              |
| `test_ci_is_nan_with_too_few_estimates`                                                                             | Too few patches gives no CI instead of a wrong one                                                                                         |
| `test_choose_group_wants_a_whole_multiple_of_1_120_s_near_mid_signal` and 3 related `choose_group` tests            | Pair selection: ripple filter, minimum cycles, target signal, forced exposure, errors                                                      |
| `test_pick_pair_takes_the_two_frames_closest_in_time`, `test_pick_pair_falls_back_to_file_names_without_exif_times` | Frame pairing                                                                                                                              |
| `test_main_reports_clean_new_set_and_sharpened_old_set`                                                             | Whole script on fake folders: a clean main set and a sharpened compare set are told apart, signal-matched, and the CSV and PNG are written |

Limit of these tests: my synthetic sharpening kernel gave a correlation near -0.44, far stronger than I would expect from a phone. They show the test can detect the sign and the difference, not what size to expect on real files.

**Measured on real files** (`neighbor_correlation_test.py`, plane-removed difference of one same-shutter pair per set, 128 x 128 patches, 3 x 3 grid x 2 green planes = 18 estimates, 95% bootstrap CI over those estimates, pure-noise band ±0.0154 for one patch):

| Set              | Pair (shutter time, signal)                                            | rho_x [95% CI]             | rho_y [95% CI]             | Reading                   |
| ---------------- | ---------------------------------------------------------------------- | -------------------------- | -------------------------- | ------------------------- |
| B (new, ISO 200) | `APC_0912` / `APC_0913`, 0.1667 s (20 cycles of 1/120 s), 0.53 of span | -0.0816 [-0.0841, -0.0788] | -0.0843 [-0.0882, -0.0804] | NEGATIVE: sharpening-like |
| A (old, ISO 64)  | `APC_0081` / `APC_0082`, 0.125 s (15 cycles), 0.56 of span             | -0.0846 [-0.0877, -0.0815] | -0.0843 [-0.0880, -0.0806] | NEGATIVE: sharpening-like |

The frames of each pair were captured 1.2 s apart (B) and 0.7 s apart (A), and their center-patch means differ by +0.07% and +0.02%, so light drift between the two frames is small.

**What this shows:**

- **Both sets have negatively correlated noise between neighboring samples, in rows and in columns.** The correlation is about -0.08, roughly 5 times the pure-noise band, and the CIs are only about 0.003 to 0.004 wide, so this is not sampling noise. This is the signature of a high-pass step such as sharpening.
- **The sets are nearly identical.** The CIs overlap in both directions, so the Lightroom setting I changed did not reduce it. That agrees with my own observation that the sharpening looked the same.
- **Where it sits:** from the autocorrelation maps (read from the plot), the correlation is strongest at the four nearest neighbors, weaker at the diagonals, and close to zero beyond. Adjacent samples in one green plane are two full-resolution pixels apart.
- **Size:** about -0.08 is modest, much weaker than the -0.44 my synthetic sharpening gave.

**What this does not show:**

- **Cause.** The test cannot say whether the correlation comes from sharpening in the capture pipeline, from the DNG writer, or from a sensor or readout effect. I have no evidence on that, and the absent `NoiseReductionApplied` tag does not settle it.
- **Equal processing in the two sets.** They differ in ISO (64 vs 200), light (daylight vs a mains lamp), and signal level (0.56 vs 0.53). Their similarity suggests a stable property of this camera and capture mode, not of the light or gain, but it is not proof.
- **Other scales or other signal levels.** The test looks only at lag 1 and 2 near mid-signal (see below).

**Decided from this result:**

- **Do not call these files unprocessed raw in the report.** State the neighbor correlation of about -0.08 as a limitation, with the figure.
- **The noise model for the merge is the noise of the files as delivered**, since that is what the merge sees. Measure the PTC from pairs made the same way (same ISO, app, and DNG mode). Its K and read noise may be biased relative to the sensor, because filtering changes pixel variance, so label them "as delivered" and compare with the vendor tag.
- **This does not block the bracket.** Proceed.
- **Which K for what (added).** A per-pixel PTC on filtered noise measures K_PTC = K_true sum h^2 =
  K_true / S, with S = sum of the noise autocorrelation over all lags (the share of variance that
  survives averaging; about 0.7 expected from rho = -0.08 at the 4 nearest neighbors, not yet
  measured). K_PTC stays for everything per pixel (SNR, merge weights, the dim threshold), whose
  electrons are labelled noise-equivalent. Physical counts (full well, photons) use K_true =
  K_PTC S. Averages over N pixels have variance sigma^2 S / N (`plot_linearity` band), and the mean
  of G1 and G2 has sigma^2 (1 + rho_12) / 2 (`focus_ratios`). `neighbor_correlation_test.py` now
  measures S two ways (autocorrelation sum to lag 2; binned block sums extrapolated in 1/n), S of a
  dark pair (`--dark-folder`) and rho_12, and writes K_true; set `NOISE_CORR_SUM` and `G1G2_RHO`
  in project3.py from its output. Tests: synthetic sharpened Poisson noise with known sum h^2;
  K_true and read noise recovered within 2%.

**Measured: how much noise variance survives averaging** (`misc/neighbor_correlation_output.txt`,
ISO 200; 9 patches × 2 green planes of 128 × 128, 95% bootstrap CI over the 18 estimates)

| Pair                                                       | S, lags ≤ 2          | S, binned 4/8/16 (1/n extrapolated) | ρ(G1, G2)            |
| :--------------------------------------------------------- | :------------------- | :---------------------------------- | :------------------- |
| Flat, `APC_0912`/`APC_0913`, 1/6 s, 0.53 of span           | 0.590 [0.575, 0.603] | 0.546 [0.489, 0.601]                | 0.212 [0.207, 0.215] |
| Dark, `APC_1008`/`APC_1009`, 0.1 s (Project 2 dark frames) | 0.608 [0.591, 0.627] | 0.614 [0.558, 0.679]                | 0.205 [0.201, 0.209] |

- **The two estimates of S agree** (the binned CI contains the lag-2 sum), so the correlation does
  not reach much past lag 2.
- **Flat and dark agree** (S CIs overlap at 0.591–0.603; ρ(G1, G2) CIs overlap at 0.207–0.209):
  read noise and shot noise pass through the same filtering, so one S serves both terms.
- **About 41% of the per-pixel noise variance disappears under averaging.** The per-pixel PTC
  therefore overstates the gain by 1 / S = 1.69x.
- **G1 and G2 of one Bayer block are correlated at 0.21**, so the mean of the two greens has 21%
  more variance than var / 2. Set in `project3.py` as `NOISE_CORR_SUM = 0.590`, `G1G2_RHO = 0.212`.

| Quantity                       | Per pixel (K_PTC, as delivered) | Unfiltered (K_true = K_PTC × S) |
| :----------------------------- | :------------------------------ | :------------------------------ |
| Conversion gain                | 0.7897 ± 0.0032 DN/e⁻           | 0.4659 [0.4541, 0.4765] DN/e⁻   |
| Read noise                     | 2.87 e⁻                         | 3.79 e⁻ (dark-pair S)           |
| Full well (span 3567.5 DN / K) | 4,518 e⁻                        | 7,657 e⁻ (my arithmetic)        |
| Full well / read noise         | 10.62 stops                     | 10.98 stops (my arithmetic)     |

- **Use:** K_PTC for everything per pixel (SNR, merge weights, the dim threshold, single-frame DR
  of the delivered files); K_true only for physical counts.
- The two dynamic-range figures differ by log2(1 / √S) = 0.38 stops; that is a property of
  counting, not of the files. Report the per-pixel one for this project.
- **New puzzle:** the vendor `NoiseProfile` gives K = 0.920 DN/e⁻, now 2.0x the unfiltered K. The
  tag's model is not explained by the filtering (it points the other way). Open.
- **The Project 1 single-frame range (10.93 stops) was measured on the Set A flat fields**, which show the same neighbor correlation as Set B (about -0.08), so it is processed like the current files in that respect. It is still not a like-for-like baseline: Set A is ISO 64 under changing sunset light, and the bracket will use a different ISO (not yet chosen) and a steady lamp. Remeasure the single-frame range on current-setup files at the bracket ISO, as the proposal says, and report the Project 1 figure only as context.

Limit of the test, stated as in the write-up: a value near 0 would have said no spatial filtering of the noise at lag 1 in the green plane at that signal level. It would not have ruled out processing at other scales or only at other signal levels, and this nonzero result is a real effect with an unidentified cause.

### Open questions

- What causes the dim-end swing (+13.3% at 0.002 s, responsivity 0.88 to 1.14 at 2 to 4 ms)? Candidates: lamp ripple, EXIF `ExposureTime` not matching the real integration time, or a low-signal effect. Planned separation, in order of cost:
  1. **Retest only the 1/1000 s to 1/125 s range under better, steadier light** (about 10 minutes). If the swings vanish, it was ripple, and a steadier source fixes it. A DC or battery light is the safest choice for any bright source inside the bracket scene.
  2. **If the swings persist under steady light:** measure the effective exposure time for each shutter value from a flat-field series, and use those in the merge instead of the EXIF values. That would be a real finding for the report.
  3. Dark frames with the lens covered at the same shutter times. If black stays near 527.4 DN at every shutter value, an exposure-dependent offset is ruled out.
  4. In the retest, shuffle the shutter order and repeat one mid-range exposure at the start, middle, and end, so drift (follows capture order) separates from an exposure or processing error (follows exposure).
- **Noise processing (does not block shooting the bracket):** the `NoiseProfile` tag has been read and the neighbor correlation has been measured on both sets (see above). Still to do:
  1. Compare Set B's `measure_ptc` K and read noise to the tag values with `vendor_noise_profile`. Set B has repeats at every shutter time, but 53 files is odd and some groups have 3, 4, or 6 frames, so the pairs must be chosen, not taken as consecutive files.
  2. Check whether the correlation depends on signal level. Processing may be signal-dependent, and I only tested near mid-signal. Rerun with `--target-signal` at a low and a high value, or `--exposure`, and record the table.
  3. Optionally, try a different raw capture mode or app and rerun the test, if that is cheap. I do not know that any option avoids this processing; the Lightroom setting I changed did not.
- Decide the bracket ISO (64 or 200), then shoot the PTC pairs and dark frames at that ISO.
- The drift check has limited power. In a synthetic shuffled test, 3% ripple scatter hid a real 1.5% drift. Do not read a flat trend as proof the light was steady.
- The p-values printed by `drift_report` are not corrected for multiple tests.

### What goes in the write up

- Linearity plot (`linearity.png`) and the Set B numbers above, with the black-level cross-check against the dark frames.
- The Set A vs Set B contrast as a worked example: a 1% "curve" that went away when the light was steady.
- Failure modes 1 to 3 as examples of finding my own tool wrong, and failure mode 4 as an example of a heuristic that sounded stronger than it was.
- The linearity result stated with its limits: linear above about 88 DN (roughly 5 stops, about ±2.5%), with a dim-end error of up to 13% at 2 to 4 ms whose cause is not yet known, and about 2% session drift at the 0.25 s bookend.
- Honest statement of what remains unexplained (dim-end anomaly) and what would settle it.
- The noise-processing check: the vendor tag result with its limits, and the Set A vs Set B neighbor-correlation figure (`neighbor_correlation.png`). Both sets show a neighbor correlation of about -0.08 (5 times the pure-noise band), unchanged by the Lightroom setting. State it as a limitation, and do not describe the files as unprocessed raw.

---

## Part 1: Capture and loading the bracket

- **Capture log location:** _(TODO)_
- **Scene (Q2):** a shiny ornament in a lit Christmas tree (steady colored lights, no blinking) in
  front of a window; outside, a lit porch and a street light (indirect), plants and the porch
  structure. Overhead mains lights off (Q8). Nothing moves, except possibly a garage door a couple
  of hundred meters away and well out of focus during one ISO set (Q7).
- **Sets (Q2, Q4):** `Bracket_Dark_ISO200`, `ISO400`, `ISO1000`, `ISO2000` on a tripod (small shifts,
  so align; Q6), `Bracket_Dark_ISO400_Handheld`, and `Bracket_at_Dusk_ISO10000` (handheld practice
  set under a darkening sky; ambition only). Each bracket is 1 s to 1/8000 s in 1-stop steps plus
  1/10000 s. No shutter time repeats within a set, so the reference burst is shot separately (Q6).
- **Capture order:** frames are sorted by EXIF `ExposureTime` (`hdr.load_bracket`), not by file
  name. A test checks this with names deliberately out of order.

**Decided**

- **First bracket: `Bracket_Dark_ISO200`** (Q3, Q11). Project 2 measured its PTC (K = 0.790 DN/e⁻)
  and dark frames at ISO 200, and the Lightroom raw settings match (Q11 answer).
- **Black level:** Project 2's dark frames at ISO 200, per Bayer channel (Q13), through
  `calibration.black_levels`.
- **K:** the measured PTC at exactly the bracket's ISO; with none, the DNG `NoiseProfile`
  (K = S (white − black), as in Prof. McNames' `read_dng`), labelled as the vendor's model
  (`hdr.conversion_gain`). No nearest-ISO substitute, because K scales with analog gain.
- **Clip plateau:** measured per frame and per Bayer plane (`hdr.clip_level`,
  `hdr.bracket_clip_levels`) and reported. A block counts as clipped if any of its four planes is
  within 8 DN of the clip level (notebook A).
- **Dim:** under 10 e⁻ per pixel (notebook A); at ISO 200, SNR ≈ 2.4 there.
- **Focus check (Q14, patch 006):** every frame over one fixed window, the ornament crop (which
  has both bright and dark areas), plus a full-resolution zoom of its centre. Each pair of
  neighbouring frames gets a sharpness ratio (`hdr.focus_ratios`), computed in light per second
  on pixels at least 10 e⁻ in both frames and 2 px clear of clipping:
  - **Edge contrast** = brightness-weighted mean squared neighbour difference divided by each
    frame's own 5 × 5-smoothed level, minus what the photon-transfer noise model (plus
    quantization, with ρ = −0.08) predicts noise alone would give (`hdr.gradient_energy`).
  - **ratio** = edge contrast of the shorter frame over the longer. A frame that alone lost
    focus reads ≫ 1 in the pair before it and ≪ 1 in the pair after it.
  - **Flags:** "check" outside 0.8–1.25; "low SNR" when even the sharper frame's edges are under
    0.5× its noise.
- **Clip level (Q17):** 4095 DN for every plane in the code. Plateaus are still reported (3a), and
  check 3a+ adds the largest value and near-ceiling count per plane and frame, and the largest
  green near the bulb at sensor (340, 506). Green's real ceiling is a winter-break item.
- **Bracket figure in gray (green planes), not color.** It is a diagnostic of clipped and dim
  pixels; color starts at the merge (Q5).
- **Color pipeline (Q5):** merge each Bayer plane, then demosaic, white balance and CCM with Project
  2's ISP. The colored tree lights are the point of the scene.
- **No short-exposure trust rule (Q8):** no mains lamp was on, and the tree lights showed no
  flicker or banding at 1/10000 and 1/8000 s.
- **Alignment (Q10):** Project 2's phase correlation first; notebook B's pyramid only as a
  cross-check. _Revised in Part 2: plain cross-correlation is the main estimator, and phase
  correlation is the cross-check._
- **Ambition (Q12):** robust merge on a same-exposure burst with movement; fallback, a second ISO.
- **Deadline (Q1):** Thu Dec 10, 5:00 pm, with a few hours of margin.
- **stdout width:** `report.WIDTH` set to 95 (it was 100 in Projects 1 and 2), per the project
  instructions.

**Rejected**

- **Checking focus at the two ends of the bracket only** (patch 004). It compared 4 of 15 frames
  (failure mode 3).
- **Comparing each end frame with the middle frame for focus.** In the window where an end frame
  is best, the middle frame is clipped (bright areas) or pure noise (dark areas), so the
  comparison shows nothing. Found by rendering the figure on a synthetic bracket.
- **Assuming any fixed clip level**, 4095 or 4077. It is measured per plane instead. On this
  bracket the measurement agreed with the declared 4095 for red and blue.

**Verification:** see the index below (`tests/test_hdr.py`).

**Results on the real bracket** (`misc/proj3_bracket_output.txt`, ISO 200, Dec 9)

- 15 frames, 1/10000 s to 1 s, 13.3 stops. Steps are 1.00 stop, except 0.32 (1/10000 to 1/8000 s)
  and about 1.06 where EXIF reports 1/60, 1/30 and 1/15 s, the nominal values. 1511 × 2015 per
  Bayer plane.
- File numbers run in reverse exposure order (APC_1107 = 1 s, APC_1129 = 1/10000 s), with gaps
  (tracker Q15).
- Black 527.52, 527.51, 527.51, 527.46 DN (R, G1, G2, B; Project 2 dark frames);
  K = 0.7897 ± 0.0032 DN/e⁻ (Project 2 PTC).
- Clip plateau: **4095 DN** in R at 1 s and in B at 1/4, 1/2 and 1 s. Green never clipped on 0.1% of
  the pixels, so no green plateau was found and green falls back to 4095 (tracker Q17).
- Clipped blocks: 0.1% at 1/60 s, rising to 1.6% at 1 s; none at 1/125 s or shorter. Dim blocks
  (under 10 e⁻): ≥ 88% of the frame at 1/125 s and shorter, 1.3% at 1/8 s, 0 from 1/4 s.
  Median signal 391 e⁻ at 1 s.
- Focus check: the first frame (window at sensor row 1228, col 716) was compared with 1/8000 s,
  the last (row 1830, col 3492) with 1/8 s. See failure mode 3.

**Failure modes found**

1. **A false clip level on frames that never clipped.** Notebook A's rule takes the most common
   value among the brightest 10% if it holds 0.1% of the pixels. On a dim, unclipped synthetic
   frame (1/64 s, 96 × 128 per plane), dim integer values repeat often enough to pass, and it
   reported 503 DN for the blue plane. Fixed: the plateau must also lie in the frame's top 0.1%
   (at or above the 0.999 quantile). A real plateau always does. The quantile, not the maximum,
   is used so a few sharpened pixels above the plateau don't hide it. Found by
   `test_bracket_clip_levels_use_the_frames_that_clip_and_fall_back_to_white`.
2. **Focus window off the frame.** `burst.find_detail_crop` returns a corner off the frame when
   every window holds a clipped pixel. Fixed with a fallback to the most detailed window,
   clipping allowed (`hfig.focus_check_window`), with a test.
3. **The focus check covered 4 of the 15 frames.** Each end frame's window is where that frame
   shows the scene best: light cores for 1/10000 s, shadows for 1 s. So the two windows differ, by
   design. The reference must have no clipped block and a median of at least 100 e⁻ in the window.
   For the first frame's window, no frame longer than 1/8000 s met that (the search runs from the
   far end inward), so the reference was the adjacent frame, 0.32 stops away. Frames 1/4000 s to 1/15 s were never compared. The
   assignment's failure (focus moved after the first frame) could pass unseen. Found on the real
   run. Fixed in patch 006: every frame in one fixed window, with a sharpness ratio per pair.
4. **Four sharpness metrics failed on simulated brackets before the fifth worked.** Each was run
   on a `psu` bracket with no blur, and with one frame blurred by σ = 2 px, both on a texture and
   on a scene with bright lights.
   - Mean squared difference in absolute units: the bright, smooth lights dominated, and a
     blurred texture went unnoticed on one side (1.09 where < 0.8 was expected).
   - Unweighted contrast: noisy dim pixels pulled every ratio 10–20% low.
   - Contrast weighted by each frame's own noisy values: still up to 25% low.
   - One shared level for both frames: the ratio inverted next to the lights, because blur moves
     light from a bulb's core into its surroundings.
     What works is each frame's own smoothed level with one shared weight.
5. **A 100 e⁻ threshold removed the edges it was meant to measure.** Only the bright side of each
   edge passed, so a blurred frame went unnoticed. Lowered to the dim threshold, 10 e⁻; the noise
   term makes dim pixels safe.
6. **The confidence gate hid the failure it was guarding.** Blur lowers the blurred frame's own
   edge energy, so gating on the weaker frame of a pair filed a 4.1 ratio as "low SNR". Fixed:
   gate on the sharper frame, at 0.5× noise.
7. **Smoothing next to clipped pixels biased the ratio about 15% low.** The 5 × 5 level averaged
   in capped values. Fixed: stay 2 px clear of clipping.

Failure modes 4–7 were all found on simulated data, before any real run.

8. **`RuntimeWarning: All-NaN slice encountered`** from `hdr.bracket_clip_levels` on the real run.
   Green never forms a plateau, so its columns are all NaN, and `np.nanmedian` warns. The
   `np.errstate` around it silenced only floating-point errors, not Python warnings. The result
   was already correct (green falls back to 4095). Fixed by taking the median column by column.
   `test_a_plane_that_never_clips_falls_back_to_white_without_a_warning` fails on the old code
   with this warning; the full suite now passes with warnings as errors.

**Results of patch 006 on the real bracket** (`misc/proj3_bracket_linearity_output.txt`)

- **Ceiling (3a+):** green reaches 4095. 1–4 green pixels are within 8 DN of 4095 even at
  1/10000 s, where the median is 0.3 e⁻, so they are almost certainly hot pixels. At 1 s, 4,510
  (G1) and 4,470 (G2) pixels are within 8 DN of 4095. That is more than the plateau rule's 0.1%,
  yet no single value holds it, so green clips over a spread of the top few DN, not on one value.
  The bulb probe at sensor (340, 506) peaks at 1064 DN (1/2 s), so the coordinates miss the bulb.
- **Focus (3c):** ratios 1.00–1.42, all at or above 1. Flagged: 1/4000→1/2000 s (1.34),
  1/1000→1/500 s (1.42), 1/2→1 s (1.25). None is followed by a ratio well below 1, so the
  signature of a single defocused frame is absent. The lean above 1 is not reproduced on simulated
  data (0.96–1.00) and is not noise (edge-to-noise 4–134). Cause open (tracker Q20).

**Decided (patch 008b, `614b7b2`)**

- **Clip threshold is now 0.99 of the span** (`hdr.CLIP_FRACTION`, `hdr.clip_threshold`), about
  4059 DN at ISO 200, replacing notebook A's 8 DN margin everywhere (masks, ceiling table, linearity
  patches). Green spreads over the top few DN and Part 0's clipped green patch averaged 4077 DN, so an
  8 DN margin let saturated green through as valid. Same rule as linearity_test.py (Part 0).
- **Focus check gates on the sharper frame only** (`hdr.focus_ratios`). Before, both frames had to
  have edge energy above noise, so a frame blurred into its noise read "low SNR" instead of
  "check". Now its edge term is floored at 0 and the ratio is 0 or inf, flagged "check"
  (test_focus_ratios_flag_a_frame_whose_edges_sink_into_its_noise; fails on the old rule).
- **Focus noise term uses ρ(G1, G2)** (patch 009, `0a4a126`): the mean of the two greens has
  variance (1 + 0.212) / 2 of one plane's, not 1/2.

**Results after patches 008b–011** (`misc/proj3_bracket_linearity_output.txt`, Dec 10; new crops,
clip threshold 4059 DN, ρ(G1, G2) = 0.212)

- **Clipped share** at 1 s is 2.4% of blocks (1.6% with the old 8 DN margin); 0.1% from 1/60 s to
  1/15 s, none at 1/125 s and shorter. Dim shares and medians unchanged (391 e⁻ at 1 s).
- **Ceiling (3a+):** pixels at or above 4059 DN at 1 s: 13,026 (G1), 12,691 (G2), 71,474 (R + B).
  Even at 1/10000 s, 7 (G1) and 12 (G2) green pixels are there (hot pixels, as before).
- **The bulb probe now lands on the bulb** (sensor 610, 800; Q18 settled): its largest green value
  is 4062 DN at 1/10000 s and reaches 4095 at 1/2000 s.
- **But the bulb's green gets _lower_ as the exposure grows:** 4095 (1/2000 s), 4068–4090
  (1/1000 s to 1/30 s), then 4046, 4029, 4018, 4017, 4018 DN (1/15 s to 1 s). More light should
  never lower a saturated pixel. At 1/4 s and longer the largest green in the window is under the
  4059 DN clip threshold, so the bulb's green would pass as unclipped unless another plane clips
  in the same block. This is processing near saturation (cause open), and it matters for the
  merge (tracker Q17).
- **Focus (3c), ornament crop moved:** ratios 0.92–1.48. One pair flagged: 1/1000→1/500 s (1.48);
  the next pair reads 1.15, not well below 1, so it is not the signature of one defocused frame.
  12 of 14 pairs still read above 1 (Q20 open). The crop, the clip threshold and ρ(G1, G2) all
  changed in this run, so the change from the Dec 9 numbers cannot be pinned on any one of them.
  Expected direction of the ρ(G1, G2) fix: a too-small noise term inflates the noisier (shorter)
  frame's edge energy more, pushing ratios above 1, so correcting it lowers them.

**Decided (patch 013): clipping from the whole bracket, not one frame** (tracker Q17, Q22)

- **Why.** The bulb's green reads 4017-4018 DN at 1/4 s to 1 s, under the 4059 DN threshold, yet
  APC_1107 (1 s) shows the bulb as clipped white (Q22). So green can read below any fixed
  threshold while saturated, and the merge would take it as a valid, too-dark value.
- **Rule** (`hdr.ladder_clipped_masks`): in a static bracket a pixel's value above black grows as
  E Δt, so (1) a block clipped in a shorter frame is clipped in every longer one, and (2) a pixel
  at x of the span in a shorter frame predicts x Δt_k / Δt_j; it is marked clipped if the lower
  bound, x minus 3 sd of its noise, reaches 0.99. Then any plane marks the 2 × 2 block, as before.
- **Prediction only from pixels at 25% of the span or more.** Extrapolating from dim pixels
  multiplies fixed offsets (warm pixels: about 1,170 per green plane at ISO 200) by up to 10^4
  across this bracket. A test with +30 DN warm pixels marks them clipped at min_level 0 and not
  at 0.25.
- **Carried and predicted blocks are grown 2 px**, since the frames are matched pixel for pixel and
  the tripod frames shift slightly (Q6). Revisit after alignment measures the shifts. A hot pixel
  clipped in every frame is not grown.
- **Errors go the safe way:** the rule only adds clipping. On a simulated bracket with the same
  77 DN pull-down, the single-frame mask kept under 5% of the saturated blocks in the long frames.
  The ladder caught every block 5% or more past saturation, 91% of those 2-5% past, 65% of those
  0-2% past (a missed block reads about 2% low), and dropped 0.4% of blocks at 90-97% of
  saturation, which shorter frames cover.
- **Used by** check 3b's clipped %, `bracket.png`, and later the merge. Check 3d prints direct vs.
  ladder clipping per frame and the bulb's R, G, B maxima (Q22 a).
- **Rejected:** a lower fixed threshold for green (about 0.97 of the span would catch 4018 DN).
  It fits this one bulb, but nothing says the pull-down stops at 4018 DN; the ladder does not
  depend on how far it goes.

**Open questions**

- **Green near saturation (tracker Q17):** handled for the merge by patch 013; the cause (why a
  saturated green pixel reads lower with more light) is a winter-break item.
- _(Previous entry)_ **Green near saturation (tracker Q17), now required before the merge:** the bulb's largest green
  value falls from 4095 to about 4018 DN as exposure grows. A per-block rule using any plane
  (`clipped_mask`) may still catch it through red or blue; check the bulb's blocks per plane. If
  not, the merge needs a lower green threshold or a rule using the exposure ladder (a block that
  was clipped in a shorter frame is clipped in every longer one).
- Why the focus ratios lean above 1 (tracker Q20).

**Code:** `project3.py :: load_state, run_bracket, check_lens`; `my_library/hdr.py :: load_bracket,
clip_level, bracket_clip_levels, clip_threshold, clipped_mask, electrons_per_pixel, dim_mask, conversion_gain,
read_noise_e, bracket_summary, ceiling_table, sensor_to_plane, green_rate, gradient_energy,
focus_ratios`; `my_library/hdr_figures.py :: plot_bracket, plot_focus_frames`.

---

## Part 1b: Linearity on the bracket (critical path 4)

The proposal's linearity metric: the residual of signal vs. exposure time on a patch that never
clips, measured on the bracket itself (Part 0 measured it on a separate white-sheet series).

**Decided**

- **Reuse `linearity_test.py`**: `build_curves`, `analyze_curves` (fits, 95% CIs, verdicts; weighted
  since patch 010), `frame_ratios` (responsivity) and `plot_results`. Only the input
  table is new: `hdr.bracket_patch_levels` builds it from the bracket already in memory, so the
  15 DNGs are read once.
- **Patches**, sensor px: first the sill (2094, 2298, 119 × 435) split into halves at col 2516,
  because one plant branch crosses it, and the flat white (668, 3684, 254 × 240). Now two sill
  patches either side of the branch and a moved flat white (see Results). A branch in a patch does
  not break linearity, since every unclipped pixel of a static scene is proportional to Δt, but
  avoiding it keeps each patch more uniform.
- **Signal** = (DN − black) / (4095 − black) per green plane, with the Project 2 dark-frame black.
- **Printed** through `report.table`, not `linearity_test.print_report`, whose lines run to about
  110 characters (the limit is 95).
- **Capture order** = file-name order (Part 0). Here it is reverse exposure order, so drift and an
  exposure-dependent error cannot be told apart. The report says so.

**Verification:** `test_linearity_chain_on_the_sensor_model`. On a `psu` bracket (linear by
construction) every curve is LINEAR with exponent 1 ± 0.02. The same bracket through a 1/2.2 gamma
is NOT LINEAR.

**Results** (`misc/proj3_bracket_linearity_output.txt`, Dec 10, ISO 200, 15 frames; weighted fits
(patch 010), 2000 parametric-bootstrap replicates, bootstrap-t CIs, intercepts to 0.001 DN)

Patches, sensor px (row, col, height × width): sill left (2475, 2298, 118 × 200), sill right
(2550, 2530, 100 × 180), flat white (1060, 3690, 254 × 230).

| Patch      | Plane | Exponent [95% CI]    | Intercept, DN [95% CI]  | Max residual | Verdict |
| :--------- | :---- | :------------------- | :---------------------- | :----------- | :------ |
| sill left  | G1    | 1.001 [0.990, 1.014] | +0.024 [+0.003, +0.045] | 0.239%       | linear  |
| sill left  | G2    | 1.001 [0.997, 1.008] | +0.026 [+0.008, +0.046] | 0.103%       | linear  |
| sill right | G1    | 1.002 [1.001, 1.010] | +0.023 [+0.002, +0.043] | 0.245%       | linear  |
| sill right | G2    | 1.002 [1.001, 1.009] | +0.024 [+0.004, +0.045] | 0.244%       | linear  |
| flat white | G1    | 1.002 [0.996, 1.014] | +0.077 [+0.064, +0.090] | 0.936%       | linear  |
| flat white | G2    | 1.002 [0.999, 1.013] | +0.078 [+0.066, +0.091] | 0.548%       | linear  |

| Patch      | Plane | chi2 / dof (noise only) | p       | Scatter beyond noise |
| :--------- | :---- | :---------------------- | :------ | :------------------- |
| sill left  | G1    | 109.4 / 13              | 2.5e-17 | 1.30%                |
| sill left  | G2    | 103.4 / 13              | 3.6e-16 | 0.57%                |
| sill right | G1    | 103.2 / 13              | 4e-16   | 0.36%                |
| sill right | G2    | 101.1 / 13              | 1e-15   | 0.39%                |
| flat white | G1    | 279.3 / 13              | 5e-52   | 0.98%                |
| flat white | G2    | 471.5 / 13              | 1.7e-92 | 0.72%                |

- **Every patch is linear**, the flat white included. Its earlier "curved" verdict (26% residual)
  was the old patch at (668, 3684), not the sensor: moving it settles tracker Q21.
- **Intercepts** are +0.02 DN (sill) and +0.08 DN (flat white), 0.001–0.002% of the span. Every
  CI excludes 0, so the black level is detectably off, but by under 0.1 DN: negligible for the
  merge. The CIs count temporal noise and a scatter proportional to signal only, not a
  frame-to-frame black shift such as dark current growing with exposure, so they are optimistic.
  The flat white's larger intercept is consistent with dark current or a warm pixel, not tested.
- **Exponent CIs that exclude 1** (sill right, [1.001, 1.010]): statistically detectable, but 10x
  inside the ±0.02 tolerance, so the verdict stands. Statistically detectable is not the same as
  practically meaningful.
- **Scatter beyond noise** is 0.36-0.57% on most curves, matching the responsivity scatter (0.33%,
  sill left G1, 6 frames at least 20 DN above black). Every curve has chi2 far above its dof, so
  noise alone does not explain the frame-to-frame spread.
- **Dim end:** worst relative error -0.7% (sill right, 1/30 s, 28 DN) to -1.6% (flat white G1,
  1/15 s, 53 DN).
- Capture order is the reverse of exposure order (Spearman ρ = −1.00), so drift and an
  exposure-dependent error cannot be separated in this bracket.

**Open:** G1 and G2 of one patch should share drift, flicker and exposure-time error, which scale
the whole frame, yet sill left reads 1.30% (G1) vs. 0.57% (G2) and the flat white's chi2 is 279
vs. 472. Both sill-left greens have the same dim-end error (-0.9% at 1/8 s), so the G1 excess is
likely at the bright end: a defective or warm pixel in the patch, or a soft knee below the 0.9
cutoff. Check `linearity_error.png`, sill left G1, longest exposures.

**Decided (patch 010): weighted fits and parametric CIs.**

- **Weights.** Doubling exposures put almost all the leverage of an unweighted fit on the two or
  three longest frames, so the intercept was an extrapolation. Each exposure now has
  sd^2 = (K DN + (K read)^2 + 1/12) S / N_pix (`linearity_test.point_sd`; S = 0.590 from Part 0,
  patch size N_pix) plus a frame-to-frame term (f s)^2, with f set so chi2 = dof
  (`fit_scatter`; drift, flicker and exposure-time error all scale with the signal). Check 4c
  prints chi2 against noise alone, its p, and f.
- **CIs.** Parametric bootstrap from the fitted line and that noise model
  (`parametric_fit_ci`), bootstrap-t for slope, intercept and exponent. Resampling 5-15 exposure
  levels was dominated by whether the longest exposure was drawn. A percentile interval on one f
  covered the true slope 87% of the time for a nominal 95% on simulated brackets; bootstrap-t
  gave 94% (intercept 92-93%), over 300 brackets.
- **Unchanged:** the verdict thresholds (practical tolerances, not significance), and Part 0's own
  run (`analyze_curves` without `noise` is the old unweighted fit).
- **Not fixed (needs data):** dark frames exist only at 0.1 s, so dark current at the 1 s end of
  the bracket cannot be separated from a black-level error; the free intercept absorbs both.
  Fixing it needs dark frames at the bracket's longest exposures.
- **Tests** (`tests/test_linearity_test.py`): `wls_line` matches `scipy.optimize.curve_fit`
  (absolute sigma), `point_sd` matches a simulated Poisson-plus-read patch mean, `fit_scatter`
  recovers a known 0.5% scatter, weighting cuts the intercept RMS error by over 5x, CI coverage,
  and `analyze_curves` with a noise model.

**Decided (patch 007)**

- **Two figures with captions instead of `linearity_test.plot_results`.** Its six panels include
  responsivity vs. capture order (identical to responsivity vs. exposure here, since the order is
  reversed) and repeat-frame spread (empty, since a bracket has no repeats).
  - `linearity_loglog.png`: signal vs. time per patch; filled = fitted, hollow = under 1% of the
    span, crosses = excluded.
  - `linearity_error.png`: each frame's % error from the line through the origin, with 1-sigma
    error bars from the noise model, so "inside the noise" can be read off.
- **A crop-location step (`--crops`)** draws every crop on the frame, and each crop at full
  resolution, in rough gray-world color, so the constants can be checked by eye. Each crop is
  shown in the longest frame where at most 1% of it clips. Requiring none would show the
  ornament crop nearly black, because a bulb inside it clips early. Found on a synthetic scene.

**Code:** `project3.py :: run_linearity, short_verdict`; `my_library/hdr.py ::
bracket_patch_levels, sensor_to_plane`; `linearity_test.py` (Part 0).

## Part 2: Alignment (critical path 5, patch 014)

The tripod brackets shifted slightly between frames (Q6), so every frame is aligned before the
merge. A bracket is harder than Project 2's burst: neighbouring frames differ by a stop, the short
frames are mostly noise and the long ones mostly clipped.

**Decided**

- **Chain neighbours.** Each frame k+1 is measured against frame k (one stop apart), and the steps
  are summed outward from a reference frame. Frames many stops apart share almost no validly
  exposed pixels, so direct alignment to one frame fails at the ends. Cost: per-pair errors add up,
  growing like √(steps).
- **Reference frame:** the one with the most blocks neither clipped (ladder masks) nor dim
  (`hdr.alignment_reference`). _Replaced in patch 032, below._
- **Decided (patch 032): the reference is the frame that carries the merge**, the longest
  unclipped exposure on the most blocks (`hdr.alignment_reference(clipped)`). Every other frame
  is bilinearly resampled, which averages neighbours: per-pixel variance falls by
  ((1−fx)² + fx²)((1−fy)² + fy²) and resolution falls with it. With the 1/8 s reference, the 1 s
  frame (68% of the light, longest unclipped on 91.5% of blocks) sat at fractional shifts
  (0.44, 0.29), factor 0.30: the merge was blurred there and its noise looked 0.55x lower for a
  reason that is not merging. The inverse-variance weight grows with Δt (shot noise), so the
  longest unclipped frame carries at least half the weight on its blocks. Shifts are still
  measured between neighbours and chained; only the zero moves. Cost: the farthest frame is up
  to 14 steps away, chained error about 0.05 × √14 = 0.19 px (was √11, 0.17 px).
- **Common-range images** (`hdr.common_range_pair`): both frames of a pair in light per second
  (mean green above black / Δt), 3 × 3 median (hot pixels out), clamped to [10 e⁻ in the shorter
  frame, the clip threshold of the longer], then log. Inside that range both frames measure the
  same light; outside it both are flat at the same value, so clipped and dark areas look alike and
  move with the scene.
- **Estimator: plain cross-correlation** (`hdr.cross_correlation_shift`): Hann window, mean
  removed, scikit-image `phase_cross_correlation(normalization=None)`, 1/100 px refinement.
- **Cross-check: Project 2's phase correlation** (`burst.estimate_shift`, method per Prof.
  McNames' HW7) on the same images, reported per pair.
- **Rotation check** (`hdr.rotation_from_quadrants`): shifts of the four quadrants; a rotation by
  θ moves (x, y) by (−θy, θx). Translation only is undone. If a pair shows rotation, notebook A's
  `homography` is the fallback.
- **Undoing the shifts** happens in the merge (Part 3), with `burst.undo_shift` on all four planes.
  The ladder clip masks must then be rebuilt on the aligned frames, since they assume
  pixel-matched frames.

**Rejected**

- **Phase correlation as the main estimator** (Q10's plan). It divides the cross-power spectrum by
  its magnitude, which gives noise frequencies as much weight as the scene. On simulated brackets
  (five scenes, 13 one-stop pairs each, known sub-pixel shifts) it erred 0.072–0.115 px RMS per
  pair, against 0.044–0.057 px for plain cross-correlation. Smoothing before phase correlation
  (σ = 1 or 2 px) did not close the gap (0.082–0.098 px).
- **Masking clipped and dark pixels to zero** instead of clamping: the mask edges are the same in
  both images and do not move with the scene, so they pull the measured shift toward zero.
- **Aligning every frame directly to the reference:** no common valid range between frames many
  stops apart.

**Verification** (`tests/test_hdr.py`)

- Known sub-pixel shifts on `psu` brackets: 14 frames, 1/8000 s to 1 s, a random walk of 0.35 px
  steps, bulbs that clip and a dark textured room, three scenes. Every frame is recovered within
  0.2 px, RMS under 0.07 px (measured 0.044 px RMS, 0.084 px max on scene 0).
- On the same pairs, cross-correlation's error is below phase correlation's in every scene tested.
- A 0.3° rotation of one frame reads −0.22° and +0.29° in the pairs into and out of it (about 25%
  low); other pairs read under 0.07°.
- The common-range images are identical outside the range and equal inside it, on hand-built frames.
- Residual RMS after undoing the shift is no larger than before in at least 80% of pairs.

**Results** (`misc/proj3_align_output.txt`, ISO 200 bracket, reference 1/4 s)

- **The tripod moved**, up to 1.84 plane px (3.68 sensor px) at 1/10000 s, against an expected
  chain error of ±0.17 px there. It moved in three steps rather than a drift:
  - 1/1000 → 1/500 s: dx +0.56
  - 1/500 → 1/250 s: dx +0.66
  - 1/125 → 1/60 s: dy −0.97

  The steps fall where the shutter time was changed on screen; the assignment warns that touching
  the screen moves the phone.

- **Phase correlation agrees** within 0.02–0.19 px per pair. The worst is 1/1000 → 1/500 s, one of
  the steps.
- **Rotation** is at most 0.030° per pair, under the 0.07° the estimator reads on unrotated
  simulated pairs, so no rotation is measurable; translation alone is undone.
- **Residual** before → after: it drops on the pairs with real steps (1/125 → 1/60 s: 0.046 →
  0.022). The longest pairs stay high (1/15 → 1/8 s: 0.055 → 0.055; 1/2 → 1 s: 0.081 → 0.074).
  A shift does not reduce it, so it is a brightness mismatch, not misregistration; most likely
  the green pull-down near saturation (Q22).

**Open questions**

- The chain's error at the short end: the shortest frames show only the bulbs, so their pairs
  have the least to align on (simulated error largest there, up to about 0.25 px before the
  estimator change, 0.08 px after).
- Whether the handheld set needs rotation as well as translation.

**Code:** `project3.py :: run_align`; `my_library/hdr.py :: common_range_pair,
cross_correlation_shift, rotation_from_quadrants, bracket_shifts, alignment_reference`;
`my_library/hdr_figures.py :: plot_alignment`; Project 2 `burst.estimate_shift`,
`alignment_residuals`, `undo_shift`.

## Part 3: Weighted merge to a radiance map (critical path 6, patch 015)

**Decided**

- **Align, then rebuild the clip masks.** Each frame's shift (Part 2) is undone on all four Bayer
  planes, bilinear, kept as uint16 (`hdr.align_planes`). The ladder clip masks are rebuilt on the
  aligned frames, since they assume frames match pixel for pixel. Every resampled frame's mask is
  dilated 1 px, because bilinear blends a clipped value into its neighbors
  (`hdr.aligned_clipped_masks`).
- **Estimator:** Ê = Σ w_j z_j / Σ w_j Δt_j per Bayer plane (Prof. McNames, Lecture 14 and notebook
  A), with **inverse-variance weights**, w_j = taper_j Δt_j / var_j. This is the
  minimum-variance combination of the per-frame estimates z_j / Δt_j. Under pure shot noise it
  reduces to notebook A's Σz / ΣΔt; with read noise it discounts short frames in the dark.
  - **Two passes:** var_j = K Ê0 Δt_j + (K read)² + 1/12, with Ê0 from a first, notebook-weighted
    pass. Taking var_j from each frame's own noisy value would correlate weights with noise and
    bias Ê low.
- **The same weights for all four planes** of a block (Q5), so frames cannot shift the color.
- **Taper:** weight 1 up to 0.9 of the span, linear to 0 at the clip threshold (0.99), 0 where
  clipped. This limits the green pull-down near saturation (Q22) and the ladder's misses (about
  2% low), which notebook A's 0-or-1 weights would count in full.
- **Resampling-aware noise.** A frame shifted by fractional (fx, fy) has its per-pixel variance
  scaled by ((1−fx)² + fx²)((1−fy)² + fy²) (`hdr.resample_variance_factor`), in both the weights
  and the predicted noise.
- **Decided (patch 032): noise comparisons use each frame's noise as recorded.** The resampled
  variance is the right per-pixel noise of the map as written (the merge's weights, the frame
  consistency check, 7d), but resampling lowers noise and resolution together, so it is not a
  merging gain. Check 6b's merged, notebook and best-frame columns, and 7b's merged usable share,
  now use the merge with `var_scale` left out (the best frame never had it). The after-resampling
  noise is a fourth 6b column and is printed beside 7b. Reshoot before this patch, darkest
  quarter: 2.57% merged against 5.68% best frame; shot-limited merging alone gives about
  5.68 × √(1 / Σ Δt) ≈ 4.0% (Σ Δt ≈ 2 s), and the resampling factor 0.30 took it the rest of the
  way. Rerun for the new numbers.
- **Verification (tested, patch 032):** the reference is the longest unclipped frame on the most
  blocks, and changes when it clips; the as-recorded merged variance equals 1 / Σ Δt²/(K E Δt + c)
  on a flat field (within 0.2%) and is below the best frame's; end to end, the frame with the
  largest weight share has shift (0, 0), and after-resampling noise ≤ as recorded < best frame.
- **Decided (patch 034): one set of weights for all four planes, from green.** The docstring and
  Q5 said the weights were shared, but the inverse-variance weights used each plane's own Ê0, so
  R, G and B weighted the frames differently. With one weight per frame, a frame off by
  (1 + e_j) in every plane (an exposure-time error; the short frames read high, Part 6) scales
  R, G and B of the merge alike and R:G:B stay exact; per-plane weights mix the errors
  differently and tint the result. The weights' variance now comes from the block's green Ê0,
  (Ê0_G1 + Ê0_G2) / 2. Each plane's predicted variance still uses its own noise:
  var(Ê_c) = Σ w_j² var_jc / (Σ w_j Δt_j)².
- **Size, honestly:** small. Simulated, R at a quarter of green across 0.5–5000 DN/s, the old
  per-plane weights tinted R:G by at most 0.13% for ±1% exposure errors, 0.32% for ±3%, 0.58% for
  ±5%. The cost of sharing: R and B at a quarter of green have up to 3.6% more variance (1.8% sd)
  than their per-plane optimum, under 1% at half.
- **Verification (tested, patch 034):** with ±5% per-frame errors, R:G and B:G of the merge are
  exact to 1e-5 (per-plane weights, written out in the test: off by 0.09%); each plane's predicted
  variance matches Σ w² var_c / (Σ w Δt)² to 1e-4; red within 4% of its per-plane minimum.
- **Decided (patch 035): the merge uses exposure times measured from the frames.** Review point 3:
  on the reshoot, after patch 032, the 1/10000 s to 1/2000 s frames still read +0.49 to +1.31 noise
  sd above the merge on average (6a) and the brightest band, which they carry, read +2.8% against
  the reference (7d); Part 0 had seen responsivity swing 0.88-1.14 at 2-4 ms (its open question:
  EXIF ExposureTime against the real integration). `hdr.exposure_ratios`: for each neighbor pair,
  sum of green / sum of green over blocks both frames record linearly (the shorter at >= 5% of
  the span, neither clipped nor in its taper), outliers beyond 4 robust sd of the log ratio
  dropped, 95% CI by a tile bootstrap; under 200 blocks the pair keeps EXIF's ratio.
  `hdr.effective_exposures` chains the ratios from the alignment reference, whose EXIF time sets
  the radiance scale, with log-variances adding along the chain. Check 6c prints both, and each
  frame's mean chi under EXIF and measured times. `EXPOSURE_TIMES = "exif"` restores EXIF.
- **Why a ratio of sums:** the mean of per-block ratios is biased upward (the ratio of two noisy
  numbers); a ratio of sums is unbiased to first order.
- **Why blocks are chosen on smoothed levels:** choosing them by their own noisy values (the
  shorter frame above 5%, the longer below the taper) drops noise at the edges in one direction;
  simulated, that biased the shortest frame's time +0.06 to +0.25%, its CI missing the truth.
  Smoothing by 1.5 px before the cut removes it.
- **What it absorbs:** drift in the light between two frames as well as exposure-time error. Both
  scale a whole frame, and the merge needs each frame's light x time, whatever the cause; the
  report should not call every deviation a shutter error.
- **Verification (tested, patch 035):** frames 4%, 3%, 2% long and one 1% short, smooth scene: the
  effective times within 0.5% of the truth and every 95% interval covering it; merged with EXIF
  times those frames read mean chi +0.22 to +0.28 (-0.22 for the short one), with measured times
  within 0.05 of 0; a bracket too dark to measure keeps EXIF exactly; end to end with no error
  simulated, every frame within 0.5% of EXIF.
- **Where every frame clips:** the shortest frame's z / Δt, a lower bound, flagged (notebook A).
- **Predicted noise:** var(Ê) = Σ w_j² var_j / (Σ w_j Δt_j)², per plane pixel, kept for item 7.
- **Colour** (`hdr.radiance_rgb`): Project 2's ISP functions, in this order:
  - white balance gains on the planes, with no cap, since an HDR value is not clipped at 1;
  - bilinear demosaic;
  - the camera → linear sRGB matrix, with negatives set to 0.

  Project 1's `led` calibration is used (tracker Q24). The result is saved as `radiance.hdr`
  (Radiance RGBE, linear sRGB) and the planes as `radiance_planes.npy` (DN per second above
  black).

- **Black level:** Project 2's dark frames at ISO 200, per channel, as in every step.

**Rejected**

- **Notebook A's Σz / ΣΔt as the main merge.** It adds the read noise of every short frame for
  almost no light. On a simulated full-size bracket, the darkest quarter's median noise was:
  24.8% for Σz / ΣΔt, 27.7% for the best single frame, 20.1% for the inverse-variance merge.
  Kept as a comparison column in check 6b.
- **MHC demosaicing for the radiance image.** Its gradient correction overshoots at 10⁴:1 edges
  (bulbs) and can go negative; bilinear is a positive combination of neighbors.
- **Ignoring resampling in the noise model.** Without it, frames read RMS chi 0.53–0.87 instead
  of about 1 on a simulated bracket with sub-pixel shifts, which hides real inconsistencies.

**Verification** (`tests/test_hdr.py`)

- Monte Carlo on the course sensor model: 120 brackets of 14 frames, six light levels over five
  decades.
  - Predicted sd within 10% of measured at every level, for both weightings; the exploration run
    of 300 brackets gave 1–2%.
  - Unbiased within 3 standard errors plus 0.2%. The darkest level, at SNR about 1.5, reads +1.8%
    with inverse-variance weights.
  - In the darkest column the inverse-variance sd is under 0.7× the notebook's (66% vs. 122%
    relative); in bright columns the two are equal.
- Consistency check: frames that agree read RMS chi 0.85–1.09 and |mean| ≤ 0.30. A frame made to
  read 5% high reads mean chi 0.95 and RMS 1.61. _(Before patch 036; since then 0.93–1.11, below.)_
- The resampling factor matches the variance of bilinear-shifted white noise within 3%.
- **Decided (patch 036, review minor points):**
  - **chi takes the frame's own share of the merge out of its noise.** Ê contains frame j, so
    var(z_j − Δt_j Ê) = var_j − 2 Δt_j w_j var_j / D + Δt_j² var(Ê), D = Σ w Δt; with inverse-variance
    weights var_j (1 − s_j), s_j the frame's share. `merge_radiance` now returns what rebuilds the
    weights (method, green Ê0, D, var_scale), and `frame_consistency` uses that sd. Dividing by
    √var_j alone read 0.68 for the frame carrying most of the light: an agreeing frame looked too
    good, and a frame that disagreed could hide. Blocks where the frame is the merge (residual
    variance under 1% of var_j) are left out. Simulated, agreeing frames now read RMS 0.93–1.11
    (0.6–1.2 before); a frame made 5% high still reads 1.77.
  - **The taper is judged on the frame smoothed by 1.5 px** (`MERGE_TAPER_SMOOTH`). A weight that
    falls as the block's own value rises gives less weight where noise pushed it up. Simulated,
    flat field at 0.945 of the span: −0.02%, 6 standard errors but about 8× smaller than the
    review's estimate (0.1–0.3%), which ignored the other frame's dilution. Smoothed: within 3
    standard errors. Clipping is still judged per block.
  - **Resampling factor with the lag-1 noise correlation:** per axis (1−f)² + f² + 2ρ f(1−f),
    ρ = `NEIGHBOR_RHO` (−0.08). At half a pixel on both axes 0.21 instead of 0.25. Checked against
    bilinear-shifted sharpened noise (ρ about −0.1) within 2%; the white-noise formula overstated
    it by more than 5%.
  - **Not fixed, documented:** `dynamic_range_with_ci` draws K and read noise independently,
    though both come from one fit (slope and intercept) and are correlated; the calibration keeps
    no covariance. Any correlation changes the spread by at most √2, so the ±0.02-stop intervals
    are at most about 1.4× off.
- Known shift undone (bilinear vs. cubic truth, mean error < 4 DN); masks grow on resampled frames
  only; taper values; neutral gray stays neutral and no negatives at a 10⁵ bulb; `.hdr` round
  trip within 1%.
- Full-size dry run, simulated, 15 frames of 1512 × 2016 planes: about 30 s and 2.9 GB peak.
  Resampled frames read RMS chi 0.99–1.07.

**Results:** _(waiting on the real run)_

**Open questions**

- Which lighting calibration renders the scene right (tracker Q24).
- Whether the long frames read high or low against the merge on real data (check 6a): the
  alignment residual suggests the green pull-down.

**Code:** `project3.py :: run_merge`; `my_library/hdr.py :: align_planes, resample_variance_factor,
aligned_clipped_masks, merge_taper, merge_radiance, frame_consistency, radiance_rgb`;
`my_library/hdr_figures.py :: plot_radiance`; Project 2 `burst.undo_shift`, `isp.wb_gains4`,
`demosaic_planes`, `color_correct`; `calibration.white_balance_gains`, `color_matrix`,
`camera_to_srgb`.

## Part 4: Tone mapping (global and local)

### Global (critical path 8, patch 019, `--tonemap`)

- **Decided:** Reinhard et al.'s d = sY / (1 + sY), s = 0.18 / exp(mean ln Y), as in notebook A
  part 4 (Prof. McNames), applied to luminance Y (Rec. 709 weights on linear sRGB) and each
  pixel's RGB scaled by d / Y, so chromaticity is kept. Plain curve (no white point): nothing
  burns out to 1. `TONEMAP_WHITE` switches on the extended curve if the real image needs it.
- **Rejected:** the curve per channel. On a colored light it changes the R:G:B ratios (each
  channel is compressed by a different amount), so hues shift toward white.
- **Known cost:** a bright saturated color (a colored bulb) can still push one channel past 1
  even when its luminance fits; check 8a counts those pixels separately ("a channel %").
- **Measure of what a global curve loses:** its log-log slope, 1 / (1 + sY), is the share of
  local contrast kept. 8a reports it at the median and at the 99.9th percentile luminance.
- **Verification (tested):** gray input equals the notebook's formula (rtol 1e-5); the
  log-average maps to 0.18 / 1.18; monotone; chromaticity kept where unclipped; the white point
  maps to 1; the slope formula matches a numerical derivative for both curves; end to end on a
  simulated bracket (no luminance at 255, slope at 99.9% below the median's).
- **Decided:** crops (`TONEMAP_CROPS`: ornament, ornament zoom) use the whole image's s, so a
  crop is exactly the same pixels as `reinhard.png` (tested). For the README later; check the
  privacy rule (Sample data and privacy) before committing any of them.
- **Result (real run):** slope 0.86 at the median, 0.019 at the 99.9th percentile; 12.2% of
  pixels with a channel at 255, likely a white-balance cast (tracker Q24).
- **Decided: which tone map I would ship** (my words, Dec 10):

  > I would want to ship the local fused HDR pipeline. There is better color and information in
  > the dark areas and the very bright areas have some detail, but not enough to be distracting or
  > look off. The balance of colors reflecting off the ornament is more subtle, richer and more
  > aesthetically pleasing. That said, the local tone mapping is computationally expensive and
  > took 52% of the time in the "shipped, end to end" pipeline, 17.03 ± 2.00 sec out of 32.70
  > ± 1.97 sec. In contrast, global tone mapping took 0.32 ± 0.08 sec -- not even a
  > competition. Depending on the application, global tone mapping may be the right choice.

  Supporting numbers: detail kept in the brightest 1%, 0.36 local vs. 0.25 Reinhard; range kept
  0.74 vs. 0.60 (11b); speed 11a. The cost in the other direction (Part 8): the local map lifts
  shadow noise (detail 1.90 in the darkest quarter) and smooths some bead texture that Reinhard
  or the best single frame shows.

- **Rejected for shipping:** Reinhard global, except where speed matters more than the look (0.32
  s against 17.03 s).
- **Verification (planned):** full-resolution crops of the lights, not downsampled figures.

### Local (critical path 10, patch 025, `--localtone`)

- **Decided:** exposure fusion of virtual exposures of the radiance map (tracker G3): I_k =
  sRGB(clip(s 2^k Ê, 0, 1)), s Reinhard's scale, k every 2 stops from the exposure that puts the
  99.9th-percentile luminance at mid-gray to the one that puts the 1st percentile there; fused with
  critical path 9's `exposure_fusion`. It reuses tested code, keeps the merge's low noise and has
  no misalignment between its inputs.
- **Decided:** no saturation term (contrast × well-exposedness, as the gray notebook). The
  virtual exposures share chromaticity wherever unclipped, so saturation only marks clipping,
  which well-exposedness already does; and on gray or white areas S = 0 makes every weight 1e-12,
  so the blend turns into a plain average dominated by the clipped exposures.
- **Decided (patch 036): mid-gray is sRGB's, 0.214 linear (encoded 0.5).** It was linear 0.5, which
  encodes to 0.735, about 1.2 stops brighter than where `mertens_weight`'s well-exposedness peaks
  (it is computed on the encoded image). The end exposures move about 1.2 stops darker; rerun
  `--localtone` for the new numbers.
- **Rejected for now:** Durand's bilateral method (tracker G4). Ambition, after the deadline.
- **Measure, detail kept:** rms of (ln Y − its 4 px Gaussian blur), display over scene, per band of
  scene luminance. Exact for power curves (Y^g keeps g), about 1 / (1 + sY) for Reinhard (its
  slope), 0 where clipped. Range kept: log2 of brightest 1% over darkest 25% medians, display
  over scene. Sharp large edges (a lit bulb against a dark wall) count as fine-scale contrast too.
- **Verification (tested):** detail kept equals the exponent of a power curve and 0 when clipped;
  Reinhard's equals its slope within 5% at three levels; the virtual exposures put the 1st and
  99.9th percentiles at mid-gray (sRGB 0.5 since patch 036) and are at most 2 stops apart; on a simulated room with a window 10
  stops brighter, the local map keeps 0.66 of the window's texture against Reinhard's 0.15 (0.45
  with Mertens' saturation term; 0.77 and 0.19 before patch 036's mid-gray target) and keeps the
  window brighter than the room; end to end.

## Part 5: Baselines (Mertens exposure fusion, best single frame)

### Mertens exposure fusion (critical path 9, patch 021, `--fusion`)

- **Decided: inputs.** Each aligned frame (the merge's alignment) developed at its own exposure:
  (z − black) / span with the clip threshold at 1, white balance capped at 1 (clipped highlights
  stay neutral), bilinear demosaic, the same color matrix as the radiance map, sRGB curve. This is
  notebook A's I_j = display(z / FULL), in color.
- **Decided: weights** C^1 S^1 X^1 (Mertens et al. 2007): contrast from the 3 × 3 Laplacian on
  Rec. 601 luma after a 1 px blur, + 0.01 (notebook A); saturation = sd of R, G, B (the paper,
  absent in the gray notebook); well-exposedness = Π_c exp(−(I_c − 0.5)² / (2 · 0.2²)).
- **Decided: pyramid depth** floor(log2(min(h, w))) + 1, OpenCV's, so the coarsest level is about
  one pixel and the whole image's brightness is blended too.
- **Decided: memory.** Two passes (sum the weights, then blend), so one frame is in memory at a
  time; 15 full frames as float32 RGB would be 2.2 GB.
- **Rejected:** `cv2.createMergeMertens` as the used method. It is the check: it has no blur or
  floor in the contrast term, so sensor noise in dark areas counts as detail and pulls weight
  toward noisy frames.
- **Verification (tested):** pyramid rebuild exact to float32 rounding; with OpenCV's settings the
  fusion matches `createMergeMertens` (mean |diff| < 1e-4, max < 1e-3, display 0–1); weight terms
  at known values; one image fuses to itself; the best-exposed frame gets the most weight; end to
  end on a simulated bracket. **Real data:** 9b repeats the OpenCV comparison at 1/4 size: OpenCV's
  settings match to float rounding (PSNR 140.6 dB); the notebook's weights used differ by a mean
  |diff| of 0.0092 (39.6 dB), the difference by design.
- **Found (patch 043): 9b fed OpenCV BGR, which it does not want here.** `MergeMertens` computes
  its contrast term on `RGB2GRAY` luma, so BGR input swaps red and blue there. On the colored real
  bracket that alone read 0.0091 (OpenCV's settings) and made the notebook's weights look closer
  (0.0025), the opposite of "differs by design". Fed RGB, OpenCV's settings match to float
  rounding (test: mean 3e-6, max 2e-4; the old test passed only because its bracket is mildly
  colored and its tolerance 0.002 was loose). The test now feeds RGB at 1e-4, and a second test
  shows BGR breaking the match on a strongly colored bracket. Rerun (patch 044): 0.0000 / 140.6 dB
  with OpenCV's settings, 0.0092 / 39.6 dB with the notebook's weights, now in the expected order.
- **Known limitation:** the saturation term is 0 on gray and white areas, so all weights there
  are 1e-12 and the blend is a plain average (as in Mertens and OpenCV). Found while building
  the local tone map, which leaves it out.
- **Open:** how to compare with the merged route, since fusion gives no radiance and no
  stops-of-range number: crops side by side (`compare_<crop>.png`), local contrast in the lights,
  noise in flat dark areas (item 11).

## Part 6: Evaluation (dynamic range, noise, uncertainty)

Critical path 7, patch 017, `--noise`. Code: `hdr.merged_snr`, `merged_dynamic_range`,
`dynamic_range_with_ci`, `burst_outlier_scores`, `reference_from_burst`, `compare_to_reference`;
figure `hdr_figures.plot_noise_dr`.

- **Decided:** headline is usable dynamic range at SNR ≥ 1 (Project 1: 10.93 ± 0.01 stops at
  ISO 64), secondary at SNR ≥ 10. All Project 3 numbers are at **ISO 200** (Project 2's PTC:
  K = 0.7897 ± 0.0032 DN/e⁻ per pixel, read noise 2.866 ± 0.019 e⁻).
- **Decided: merged SNR is predicted, not measured, for the DR number.** For radiance E the merge
  combines every unclipped frame with weights 1/var; its variance is 1 / Σ(1/var_k), so
  SNR(E) = E / sqrt(1 / Σ_k Δt_k² / (K E Δt_k + c)), where c is read noise in DN² and frames
  above the clip threshold drop out. DR = log2(ceiling / floor), ceiling = the shortest frame's
  clip, floor = the lowest E with SNR ≥ target. CI: 2,000 draws of K and read noise from their
  PTC standard errors.
- **Result (computed):** single frame 10.35 [10.33, 10.37] stops, merged 23.91 [23.89, 23.93] at
  SNR ≥ 1 (gain 13.56); 5.38 → 19.40 at SNR ≥ 10 (gain 14.02). The CIs only cover the noise
  model's uncertainty, not whether the model holds; 7d tests that.
- **Decided: reference = the 16-frame tripod burst at 1/8 s** (`Bursts/Tripod/ISO200_125thsec`).
  APC_1149–1154 are dropped by name: a car's light shows from 1149, the car in 1150–1154 (Q16).
  Every other frame is scored (mean |frame − burst median| over the median of those scores) and
  dropped if it scores above 3. The average is registered to the bracket with the same
  cross-correlation as Part 2.
- **Decided: compare in brightness bands** (darkest 25%, 25–50%, 50–75%, 75–99%, brightest 1%).
  Per band: bias = mean(merge) / mean(reference) − 1; measured noise =
  sqrt(MSE − var_reference) / mean, with var_reference from the half-split residual noise;
  measured / model near 1 means the noise model holds. 95% CIs by a 32 px tile bootstrap (1,000
  draws), because neighbouring pixels are correlated (ρ(G1, G2) = 0.212).
- **Rejected:** PSNR against the reference as the headline. It mixes bias and noise into one
  number and hides which one fails.
- **Verification (tested):** merged DR reduces to one frame for a one-frame bracket and to the
  read-noise limit (22.9468 stops, exact) at the floor; merged SNR matches a Monte Carlo merge;
  the CI holds the estimate and is narrow; `compare_to_reference` recovers an injected 3% bias (±0.15%)
  and a noise ratio of 1; the outlier score flags a frame with a passing light; end to end on a
  simulated scene: bias ≤ 1.6%, measured / model 0.84–1.08 per band.
- **Found (patch 017 run):** 7d read biases of +430 to +1010% and noise 50–100x the model. The
  reference had been registered at (−122.87, +11.78) px with nothing checking that it lined up, so
  the bands compared different parts of the scene; the large model % (up to 75%) came from
  bright pixels near the lights landing in "dark" reference bands. The simulated test had used a
  zero shift, so neither a false peak nor a sign error could show.
- **Found (patch 018 run):** the burst is framed differently from the bracket: estimators
  190 px apart, quadrants 82 px apart. The tripod and phone were moved between shoots and the flat
  white was removed. A homography would not fix it (parallax). 7d skipped; reshoot (tracker Q26).
- **Decided (patch 018):** `hdr.register_reference` must pass three checks or 7d is skipped:
  phase correlation within 0.5 px of cross-correlation, quadrant shifts within 1 px (no rotation,
  zoom or reframing), and the smoothed RMS no worse after the shift. `reference_registration.png`
  shows the pair and the difference. The end-to-end test now moves the reference by (6.4, −3.2) px
  and a second test rotates it 4°. The reference is moved with the Fourier (all-pass) shift: a
  bilinear one blurred it and biased the darkest simulated band by −2.9%.
- **Found (reshoot run):** registration passes all three checks; 7d bias +0.8 to +3.0%, but
  measured noise 3.8 to 24 times the model, growing with brightness (tracker Q27).
- **Decided (patch 024): check 7e, flat blocks only.** A residual shift d changes a pixel by about
  d |grad R|. Blocks where 0.2 px of that is at most half the noise sd are kept
  (`hdr.flat_mask`), so misregistration can raise the ratio to 1.12 at most. If 7e reads near 1
  while 7d is far above, the noise model holds and 7d's excess is edges.
- **Rejected:** choosing flat blocks on the same reference they are measured against. Selection
  on its gradient and on its per-pixel variance estimate favors blocks with smooth noise or an
  overestimated variance; on simulated data the ratio then read 0.1-0.9 where the truth was 1.
  Blocks are chosen on the even frames' mean (threshold variance smoothed over 8 px) and
  measured against the odd frames' mean, var(odd) = var(even − odd) (1/n_odd) / (1/n_even +
  1/n_odd).
- **Verification (tested):** an edge is dropped and flat areas kept; a merge shifted 0.25 px
  reads ratio > 1.5 on all blocks and 0.85-1.15 on flat blocks; end to end, 7e's ratios < 2.
- **Found (review, Dec 10): 7e's 0.2 px guard was too small for the reshoot.** The 0.2 px came
  from the global shift's estimator error, but 7c's quadrant spread is 0.76 px: one translation
  leaves parts of the image off by about 0.4-0.8 px (a small rotation, zoom or parallax between the
  bracket's and the burst's set-ups). A block flat enough for 0.2 px (|grad| <= 2.5 sd per px) can
  still carry about 1-1.9 sd of registration error at 0.4-0.76 px, which alone gives ratios of
  about 1.4-2.1. So 7e's 2.2-3.2 did not yet show the noise model failing.
- **Decided (patch 031): 7e guards against the measured local residual.**
  `hdr.residual_shift_field`: after the global shift (applied first, Fourier), each of 4 x 4 tiles'
  remaining shift by cross-correlation, checked by phase correlation (disagreeing tiles get the
  largest reliable value); the per-pixel guard is the larger of the tile magnitudes interpolated
  and an affine fit to the tile vectors (rotation, zoom and shear are affine; it extrapolates to
  the corners), at least 0.2 px. 7c prints the tile grid. The reference is still moved by one
  global Fourier shift: warping it by the field would resample (blur) it, the -2.9% bias the
  Fourier shift was chosen to avoid.
- **Decided (patch 035): 7d scales the merge to the reference's effective exposure.** The merge
  is in light per effective second; the burst was shot at the same 1/8 s setting as the bracket's
  1/8 s frame, so its effective exposure is that frame's (6c). With EXIF's 1/8 s, a time error at
  that setting would show as bias.
- **Decided (patch 031): check 7f, a control.** The bracket frame nearest the reference exposure
  (1/8 s) alone against the same reference, blocks and bands, with its own per-pixel model. Since
  patch 032 that frame is no longer the alignment reference, so 7f moves the raw frame onto the
  merge's grid by the all-pass Fourier shift (no blur, noise as recorded) and leaves out blocks
  within 4 px of clipping, where a Fourier shift rings. Its ratio near the merge's: the excess is in the
  comparison (registration, scene change between the shoots, fixed pattern, since the frame and
  the reference see each point through pixels about 2 px apart). Near 1 while the merge's is not:
  the merge adds it.
- **Not covered by 7e:** a blur mismatch. The merge's frames are bilinearly resampled (the 1 s frame
  at fractional shifts 0.44, 0.29 px), the reference is not; a first-order gradient guard does not
  screen that. Simulated, a bilinear 0.5-0.6 degree rotation still read 1.08-1.34 on the field's
  flat blocks. 7f's frame is not blurred (Fourier shift), so 7f minus 7e also bounds this. Since
  patch 032 the merge's main frame (1 s) is not resampled either, which shrinks the mismatch.
- **Verification (tested, patch 031):** a 0.4 degree rotation: every tile reads theta r within
  0.1 px and the corners within 0.1 px; a pure translation leaves under 0.15 px. Smooth texture
  0.5 degrees off: the fixed 0.2 px guard reads ratio 1.43, the measured field 1.08. End to end
  (simulated, one scene): tiles under 0.25 px, the control 0.87-0.94 in every band.
- **Result (reshoot, after patches 031–036; full run `misc/proj3_output.txt`):**
  - Bias against the 30-frame reference: +0.26 to +0.84% in the darkest three quarters and
    75–99% (7d), −0.23 to +0.14% on flat blocks (7e). The merge's brightness is right.
  - Noise, measured / model, darkest two quarters: 5.16 and 3.88 on all blocks (7d), 1.68 and
    1.87 on flat blocks (7e). Brighter bands stay high (3.6–25) and keep few flat blocks.
  - **Control (7f):** the 1/8 s frame alone against the same reference reads 1.03–1.20 on flat
    blocks in every band, 1.18–3.78 on all blocks. So the comparison itself is sound on flat
    blocks (registration, scene change and fixed pattern add at most about 20%), and on flat
    blocks **the merge adds noise its model does not predict: 1.7–1.9x in the darker half.**
    On all blocks, most of 7d's excess is edges, in the control too.
  - Candidates for the merge's extra (not tested): the short frames disagree with the merge
    beyond their noise (6a: RMS chi 4.3–5.4 at 1/10000–1/4000 s) and their measured exposures
    are +1.5% [−2.2, +5.4] from EXIF (6c), within their interval; bilinear resampling of all
    frames but the 1 s one; the camera's spatial noise processing (Part 0).
- **Open questions:** what the merge adds on flat blocks (above). For the report: the bias is the
  measurement that holds; report the merge's measured noise beside the predicted one (darkest
  quarter, flat blocks: 3.89% [3.61, 4.22] measured, 2.32% predicted, at the reference's
  exposure), and call the dynamic range numbers (7a) what they are: predictions of the noise
  model, which underestimates the merge's noise by 1.7–1.9x on flat blocks in the darker half.

## Part 7: Speed (end-to-end time, per-stage)

- **Decided:** time the pipeline as shipped, raw files to a displayable image: load, clip masks,
  alignment, merge + color, global and local tone maps; the Mertens baseline as its own stage.
  `--repeats` counted runs (default 3) after one discarded warm-up; mean ± sample sd per stage and
  end to end; the slowest stage; image size; CPU, cores, OS, Python, NumPy, OpenCV
  (`hdr.time_pipeline`, `hdr.machine_description`, the CPU lookup from Project 2). Wall time, one
  process, CPU only.
- **Rejected:** timing the steps as they run (`--merge` etc.): they include checks, figures and
  file writes that a user of the pipeline would not run.
- **Verification (tested):** with a fake clock, the first run is discarded, the stage times and
  totals are exact and the context is shared within a run; on the sample, the shipped total is
  the sum of its stages.
- **Result (reshoot, 5 runs after one discarded; rerun after patch 035, `36aa724`):** shipped
  pipeline, load to local tone map, 32.70 ± 1.97 s for 15 frames of 4030 × 3022 px on an Apple M1
  (8 logical cores), CPU only. Slowest stage: the local tone map, 17.03 ± 2.00 s (52%); then load
  5.26 (16%), merge + color 4.76 (15%, now with the exposure-time measurement), align 4.63 (14%),
  clip masks 1.02 (3%). Global tone map 0.32 s. Mertens baseline end to end 82.85 ± 4.38 s (its
  fusion alone 71.93 s). Optional after the scope change.
- **Result (one-command reproduction):** `uv run python project3.py --data sample` on a clean
  checkout of `bf63d6a` runs every sample step on the committed ornament zoom in about 40 s, no
  warnings, stdout within 95 characters (checked by Claude Opus 5.5 on Dec 10).

## Part 8: Failure analysis and fabrication

- **Decided (patch 028):** failure windows are found by a score, not by browsing, so the choice
  is repeatable: the window with the largest share of blocks where some frame is more than 5
  noise sd from the merge (max |chi|, `frame_consistency(..., return_map=True)`), the window with
  the highest mean log luminance (the brightest light), and the window where the merge's
  predicted relative noise is highest (the noisiest shadows). Each is shown at full resolution in
  all four outputs with the chi map beside it (`11c_failures.png`). The report picks its crop
  (one after the scope change) from these and from a look at the full-resolution outputs.
- **Looked at (real crops, Dec 10):** all three windows at full resolution. Findings are point 4
  of the fabrication paragraph below: Mertens and the local tone map smooth bead texture that
  the best single frame or Reinhard shows; the tree light's plastic texture survives Reinhard,
  reads as noise in the local map and vanishes in Mertens; the wind chime moved but shows little
  ghosting; the red cast in the noisiest shadows is real light (street lamp through red maples),
  if strongly rendered. The "frames disagree" window (17.9% of blocks with |chi| > 5, the wind
  chime area above and right of the flat white) is cleared for the README.
- **Results table (11b):** detail kept with 95% tile-bootstrap intervals (`hdr.detail_kept_ci`);
  DR and usable share from 7a and 7b; fusion has neither (no radiance).
- **Verification (tested):** a block changed in one frame only (something moved) reads median
  max |chi| > 5 against < 4 elsewhere; the window picker finds a planted hot spot, skips excluded
  windows and invalid areas; the detail CI contains its estimate and matches `detail_kept`;
  end to end on the simulated bracket.

### Fabrication (draft paragraph for the report; check every claim against the real crops)

Where this pipeline could show something that was not in the scene, and how I checked:

1. **The merge.** Every frame contributes where it is unclipped, so anything that moved or
   changed brightness between frames (a car's light, a blinking bulb) is averaged into a
   value that was never there, and because the color channels clip at different exposures, it
   can take a color that was never there. Check: the chi map (`11c_chi_map.png`) marks every block
   where some frame is more than 5 noise sd from the merge; the merged brightness agrees with a
   30-frame tripod average to +0.26 to +0.84% per band on all blocks in the darkest 99% (7d), and
   to at most 0.25% on flat blocks in the darkest 75% (7e; 95% intervals within 0.32%, none
   including zero). The brightest 1% reads +2.9% (7d).
2. **Alignment.** A sub-pixel error doubles edges, and bilinear resampling softens them.
   Check: two estimators agree within 0.19 px on every pair (5a); the reference registration
   passes three checks (7c); edges light up in the chi map when alignment is off.
3. **The tone maps.** The local tone map (and Mertens fusion) take each area from the exposures
   that show it best and blend band by band. They can lift shadow noise into visible texture
   (detail kept above 1 in the darkest quarter, 11b), and can draw halos at strong edges where
   the weights change scale. Check: the "noisiest shadows" and "brightest light" windows at full
   resolution in every output, against the best single frame and the global curve, which invent
   nothing (one monotone curve for every pixel).
4. **What I did not find / could not check:** _fill in from the real crops._ In the brightest light crop, I noticed that the Mertens fusion and the local tone mapping smooth away some fine detail that exists in at least one of the others. There are some beads on the ornament that are textured and reflect light at odd angles. One of the beads on the top is clipped in the single best frame and its detail can hardly be seen in the Reinhard tone mapped crop. However this same bead appears smooth and reflective in the Mertens fusion and the local tone mapping approaches where I would have expected a little more of the detail to come through, at least enough to make me think the bead was textured instead of polished. There's another bead at the bottom that is too noisy in the Reinhard tone mapped image, but is clearly textured in the single best frame. This bead is also smoothed in the Mertens and somewhat smoothed in the local tone mapped crop.

I don't know if I'd call this a failure, but I'm sure someone would. The plastic texture of the tree light itself comes through well in the Reinhard tone mapped crop, looks like noise in the local tone mapped crop and is invisible in the Mertens fusion crop (it's too clipped in the single best frame to be useful). Depending on the application, this could be desired or annoying.

The wind chime in the background had a fair amount of movement that resolved surprisingly well. While still blurry, it is still identifiable. I was actually hoping to see more ghosting.

In a dark crop, I started to wonder if a hue in the very dark background was being made up, but I wonder if it is a valid hue that was just used liberally. The red background shadow in the noisiest shadows crop seems wrong at first glance, but in reality that background is lit by the street lamp which exists in a red Japanese maple tree (whose leaves are falling) and in the mid-ground there is another red Japanese maple tree (whose leaves are also falling). The red hue choice is valid, but maybe extreme. I can see how it could be favored in this fairly dark region, but I would want to look for this kind of thing in several other scenes before saying that is definitely what is happening.

One paragraph:
Some detail of the beads in the ornament is smoothed away as part of the Mertens fusion and the local tone mapping. These beads, where visible, indicate more texture in the single best frame and the Reinhard globally tone mapped crops. I find it interesting that the Reinhard tone mapped crop distinctly shows the plastic housing of the tree light, a bit of it is visible in the local tone mapped crop and none of it is visible in the Mertens fusion. The wind chime in the corner did move and that movement is visible in the plots, but did not result in as much ghosting as I expected.

## Sample data and privacy (patch 016)

**Decided**

- **Commit crops, not frames.** The repository is public and the scene is my house. The
  committed sample is the ornament zoom (500 × 500 sensor px, the centre of the ornament crop)
  and the sill-right crop only, from every frame, as raw
  DN planes (`sample/<set>_<crop>.npy`). Each has a JSON sidecar with file names, exposure times,
  ISO, white level and the crop position. No full frame, no thumbnail, no figure of the scene,
  no other EXIF (no GPS), and none of the `crop_*.png` figures, which show the whole frame.
  `images/` and `output/` stay in `.gitignore`.
- **Raw and unaligned**, with 8 plane px of margin: exactly what `load_bracket` gives for that
  region, so every step can run on the sample unchanged and alignment shifts stay inside real
  data.
- **Written only on request** (`--sample`). A run with no step flags never rewrites committed
  files.
- **A preview of exactly what the files hold** goes to `output/project3/sample/` (ignored by
  git), to check before committing.

**Rejected**

- **Committing the crop figures** (`crop_ornament.png`, `crop_sill_right.png`): their left panel
  is the whole frame.
- **A downsampled full frame as the sample:** it would show the house.
- **The full ornament crop** (1460 × 1100 sensor px): about 51 MB for 15 frames, and git keeps
  every committed version.

**Open questions**

- _Settled (Q25):_ the full ornament crop would be about 51 MB for all 15 frames, against the
  assignment's "a few megabytes", so the sample uses the ornament zoom: about 8.5 MB, plus 0.8 MB
  for the sill, 9.3 MB in all.
- Note for the write-up: the ornament zoom is still a picture of that part of the scene; privacy
  here means "no more than the crops".

**Verification** (`tests/test_hdr.py`)

- The crop equals the source planes exactly, and its margin is clamped at the frame edge.
- The sidecar serializes to JSON, and save → load gives back identical planes and frames.
- The sample constants give the ornament zoom and sill right, under 10 MB in all.
- `--sample` writes only the four sample files, puts the preview in `output/`, and stays under 95
  columns; a default run writes nothing to `sample/`.

**Code:** `project3.py :: run_sample, SAMPLE_CROPS`; `my_library/hdr.py :: export_bracket_crops,
load_bracket_sample`; `my_library/hdr_figures.py :: plot_sample_preview`; Project 2
`sample_data.save_burst_sample`, `load_burst_sample`.

---

## Verifications performed (index)

One line per check, newest last. Details are in each part above. **Tested** = unit test or synthetic
case; **measured** = run on my real captures; **planned** = in the tracker's verification plan, not
done yet.

| Status | Kind     | Check                                                                                                               | Compared against                                                                                               | Result                                                                                                                                                                     | Where                                     |
| :----- | :------- | :------------------------------------------------------------------------------------------------------------------ | :------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------- |
| ✅     | tested   | Linearity fit, offset vs. curve verdict, clip exclusion, drift detection (13 tests)                                 | Exact synthetic lines, 1/2.2 gamma, injected offsets and drift                                                 | All pass                                                                                                                                                                   | `tests/test_linearity_test.py`            |
| ✅     | tested   | Neighbor correlation sign, plane removal, pair choice (12 tests)                                                    | White, high-passed and blurred synthetic noise                                                                 | All pass                                                                                                                                                                   | `tests/test_neighbor_correlation_test.py` |
| ✅     | measured | DNG linearity, Set B (ISO 200, steady bulb)                                                                         | Best line through the origin; dark-frame black level                                                           | LINEAR; exponent 0.990 [0.966, 1.008]; black 527.2 vs. 527.4 DN                                                                                                            | Part 0                                    |
| ✅     | measured | Same test, Set A (ISO 64, sunset)                                                                                   | Set B                                                                                                          | Borderline curve explained by changing light                                                                                                                               | Part 0                                    |
| ✅     | measured | Spatial processing of the noise                                                                                     | Pure-noise band; Set A vs. Set B                                                                               | ≈ −0.08 in both sets, 5× the band                                                                                                                                          | Part 0                                    |
| ✅     | measured | Vendor `NoiseProfile` tag read                                                                                      | Project 1 / 2 PTC (comparison still open)                                                                      | K 0.920 DN/e⁻, read 3.13 e⁻ (vendor model)                                                                                                                                 | Part 0                                    |
| ✅     | tested   | Project 2 library synced into this repo; `noise_measurement.py` differences reviewed line by line                   | Project 2's own test suite (8 files, minus 11 tests tied to `project2.py`, COCO or a figure script)            | 219 pass, including the Part 0 tests                                                                                                                                       | `tests/`                                  |
| ✅     | tested   | Clip level found on the course sensor model: at the white level, at a lower 4077 DN ceiling, NaN when nothing clips | `psu_imaging.expose_and_digitize` (Prof. McNames)                                                              | Exact                                                                                                                                                                      | `tests/test_hdr.py`                       |
| ✅     | tested   | Clipped share, median signal and stops per frame                                                                    | Closed form on a `psu` bracket over 4 decades of light                                                         | Within 0.5 points (clipped) and 3% (median) at every exposure                                                                                                              | `tests/test_hdr.py`                       |
| ✅     | tested   | Frames sorted by exposure, mixed ISO refused, K from PTC then NoiseProfile                                          | Fake files with known metadata                                                                                 | Exact                                                                                                                                                                      | `tests/test_hdr.py`                       |
| ✅     | tested   | Focus window avoids clipped areas; reference frame choice                                                           | Synthetic scenes with known light                                                                              | Exact (1/4 s reference, worked by hand in the test)                                                                                                                        | `tests/test_hdr.py`                       |
| ✅     | tested   | Alignment reference = the frame carrying the merge; noise compared as recorded (patch 032)                          | Hand-built ladder masks; closed-form inverse-variance variance on a flat field                                 | Exact; within 0.2%; end to end the heaviest frame is unshifted                                                                                                             | `tests/test_hdr.py`                       |
| ✅     | tested   | `run_bracket` end to end: outputs written, every printed line ≤ 95 characters                                       | Synthetic 7-frame bracket                                                                                      | Pass                                                                                                                                                                       | `tests/test_hdr.py`                       |
| ✅     | measured | The real ISO 200 bracket: clip levels, clipped and dim shares, focus at both ends                                   | My captures; declared white level                                                                              | R and B clip at 4095 DN (= declared); green unmeasured; 1.6% clipped at 1 s; focus check covered 4 of 15 frames (failure mode 3)                                           | Part 1                                    |
| ✅     | tested   | Focus ratio: equal sharpness reads 1, one blurred frame is flagged from both sides                                  | Course sensor model (`psu`), blur σ = 2 px                                                                     | Strong pairs 0.96–1.00; blurred frame about 3 before, 0.25 after                                                                                                           | `tests/test_hdr.py`                       |
| ✅     | tested   | Edge-contrast noise term; independence from brightness                                                              | Pure noise (G = N); the same texture at 10× and 1000×                                                          | Within 3% and 0.1%                                                                                                                                                         | `tests/test_hdr.py`                       |
| ✅     | tested   | Linearity input feeds `linearity_test.py` correctly                                                                 | `psu` bracket (linear) and the same through a 1/2.2 gamma                                                      | LINEAR (exponent 1 ± 0.02) and NOT LINEAR                                                                                                                                  | `tests/test_hdr.py`                       |
| ✅     | tested   | Ceiling table, sensor-to-plane crops, read noise source                                                             | Hand-built frames and metadata                                                                                 | Exact                                                                                                                                                                      | `tests/test_hdr.py`                       |
| ✅     | tested   | Both steps end to end: one load shared, all outputs written, lines ≤ 95 characters                                  | Synthetic 9-frame bracket                                                                                      | Pass                                                                                                                                                                       | `tests/test_hdr.py`                       |
| ✅     | measured | Focus ratios, ceiling table and linearity on the real ISO 200 bracket                                               | My captures; simulator (focus); noise-model error bars (linearity)                                             | Sill linear (exponent 1.001 [0.994, 1.012]); flat white curved (patch suspect); no focus-slip pattern, ratios lean 1.00–1.42; green reaches 4095                           | Parts 1, 1b                               |
| ✅     | tested   | Clip threshold as a fraction of the span; ceiling table counts at it                                                | Hand-built frames (a green pixel at 4077 DN counts as clipped)                                                 | Exact                                                                                                                                                                      | `tests/test_hdr.py`                       |
| ✅     | tested   | Focus check flags a frame whose edges sink into its noise                                                           | `psu` bracket with one edgeless frame; fails on the old gate                                                   | Both pairs "check", ratios > 10 and < 0.1                                                                                                                                  | `tests/test_hdr.py`                       |
| ✅     | tested   | Noise correlation sum S, binned ratio, G1–G2 correlation, K_true                                                    | Sharpened synthetic noise with known Σh²; Poisson electrons through a known K                                  | S within 0.02–0.04 of 1/Σh²; K and read noise within 2%                                                                                                                    | `tests/test_neighbor_correlation_test.py` |
| ✅     | tested   | Focus noise term with correlated greens                                                                             | `psu` flat field with G2 = G1                                                                                  | Edge/noise 0 with ρ = 1, 1 with ρ = 0 (as predicted)                                                                                                                       | `tests/test_hdr.py`                       |
| ✅     | tested   | Weighted linearity fit, noise model, scatter, CIs                                                                   | `scipy.optimize.curve_fit` (absolute sigma); simulated patch means; known 0.5% scatter; 300 simulated brackets | Exact to 1e-6; within 5%; recovered; CI coverage 94% (slope), 92–93% (intercept)                                                                                           | `tests/test_linearity_test.py`            |
| ✅     | measured | Noise correlation sum and K_true, ISO 200                                                                           | Two estimators; flat vs. dark pair                                                                             | S = 0.590 [0.575, 0.603] (agree; flat ≈ dark); ρ(G1, G2) = 0.212; K_true 0.466 DN/e⁻                                                                                       | Part 0                                    |
| ✅     | measured | Weighted linearity on the real bracket, moved patches                                                               | Noise model (K, read, S, patch size)                                                                           | All 6 curves LINEAR, exponents 1.001–1.002, intercepts +0.02 to +0.08 DN; scatter beyond noise 0.36–1.30%                                                                  | Part 1b                                   |
| ✅     | measured | Bulb probe and focus after the clip and ρ fixes                                                                     | Previous run                                                                                                   | Probe on the bulb; its green falls 4095 → 4018 DN as exposure grows (Q17); focus 0.92–1.48, one pair flagged, no focus-slip pattern                                        | Part 1                                    |
| ✅     | tested   | Clipping from the whole bracket (ladder)                                                                            | `psu` bracket with a 77 DN pull-down of saturated pixels in the long frames; truth L t >= 1                    | All blocks >= 5% past saturation caught (direct mask: < 5%); 0.4% false at 90-97%; monotone; warm pixels not clipped; 2 px growth covers a 1 px shift; hot pixel not grown | `tests/test_hdr.py`                       |
| ✅     | tested   | Bracket alignment: known sub-pixel shifts and a rotation on simulated brackets                                      | `psu` brackets with known shifts; Project 2 phase correlation                                                  | Within 0.2 px per frame, RMS < 0.07 px; cross-correlation beats phase correlation; 0.3° rotation detected                                                                  | Part 2                                    |
| ✅     | measured | Alignment of the real ISO 200 bracket                                                                               | Phase correlation; residual before and after                                                                   | Up to 1.84 plane px, in three steps; phase correlation within 0.19 px; rotation ≤ 0.030° (below the floor)                                                                 | Part 2                                    |
| ✅     | tested   | Merge: bias, predicted noise, inverse-variance gain, consistency check, resampling factor                           | Monte Carlo on `psu`; bilinear-shifted white noise                                                             | Predicted sd within 10%; unbiased; dark sd < 0.7× notebook; a 5%-high frame stands out                                                                                     | Part 3                                    |
| ⬜     | measured | Merge of the real ISO 200 bracket: frame consistency, noise by band                                                 | Each frame vs. the merge; the reference burst (item 7)                                                         |                                                                                                                                                                            | Part 3                                    |
| ⬜     | planned  | Laplacian pyramid rebuild                                                                                           | Exact to float rounding                                                                                        |                                                                                                                                                                            | `tests/test_hdr.py`                       |
| ⬜     | planned  | Radiance merge                                                                                                      | Synthetic bracket with known E                                                                                 |                                                                                                                                                                            | `tests/test_hdr.py`                       |
| ⬜     | planned  | Merged noise propagation                                                                                            | Monte Carlo over simulated brackets                                                                            |                                                                                                                                                                            | `tests/test_hdr.py`                       |
| ⬜     | planned  | Mertens fusion                                                                                                      | OpenCV `createMergeMertens`                                                                                    |                                                                                                                                                                            | `tests/test_hdr.py`                       |
| ⬜     | planned  | Reinhard global tone map                                                                                            | Closed form                                                                                                    |                                                                                                                                                                            | `tests/test_hdr.py`                       |
| ⬜     | planned  | Alignment on exposure-scaled frames                                                                                 | Known synthetic shifts                                                                                         |                                                                                                                                                                            | `tests/test_hdr.py`                       |
| ⬜     | planned  | Merged noise on real data                                                                                           | Many-frame tripod reference, its residual noise reported                                                       |                                                                                                                                                                            | Part 6                                    |

---

| ✅ | tested | Merged SNR and DR, reference comparison, burst outlier score (6 tests) | Monte Carlo merge, analytic read-noise limit, injected bias and light | All pass | Part 6 |
| ⬜ | planned | Merged noise vs. the tripod burst on real data | Noise model per band | Waiting on the run | Part 6 |
| ✅ | tested | Reference registration checks (2 tests) | Known shift, 4° rotation, unrelated scene | Recovered / rejected | Part 6 |
| ✅ | tested | Reinhard global tone map, slope (4 tests) | Notebook A formula, numerical derivative | All pass | Part 4 |
| ✅ | tested | Mertens fusion, pyramids (5 tests) | `cv2.createMergeMertens`, exact pyramid rebuild | Match within 0.002 mean | Part 5 |
| ✅ | tested | Flat-block noise check 7e (2 tests) | 0.25 px shifted merge, step edge | Excess removed on flat blocks | Part 6 |
| ✅ | tested | Local tone map, detail kept (5 tests) | Power curves, Reinhard's slope, two-room scene | All pass | Part 4 |
| ✅ | tested | Stage timer, sample-mode run, crop shift (3 tests) | Fake clock; end-to-end on a committed crop | All pass | Part 7 |
| ✅ | tested | Chi map, window picker, detail CI, compare step (4 tests) | Planted moving block and hot spot; detail_kept | All pass | Part 8 |

## Still unsure about (running list for the statement)

- Whether a noise model measured on files with a neighbor correlation of about -0.08 is the right one for the merge weights and the dynamic-range numbers (see Part 0). _(Per pixel: yes, on K_PTC. Physical counts: K_PTC x S; see Part 0, Which K for what.)_
- Whether EXIF exposure times are accurate at the short end (one candidate for the dim-end swing, not yet tested).
- Whether the roughly 2% session drift matters for a 12-frame bracket, and whether better lighting removes it.
- What an absent `NoiseReductionApplied` tag means for this DNG.
- What causes the neighbor correlation (capture-pipeline sharpening, DNG writer, or a sensor or readout effect), and whether it changes with signal level.
- Whether the Project 1 single-frame dynamic range (10.93 stops, measured on Set A at ISO 64 under changing light) is a usable comparison point for a bracket at a different ISO. It is processed like the current files, but it was not measured under the same conditions.
- Whether Project 2's ISO 200 PTC and dark frames still describe the Project 3 captures (same camera and app; Lightroom may have updated since).
- ~~Whether any tree lights blink.~~ Answered (Q2, Q8): steady, with no flicker seen at 1/10000 s.
- Where green clips. The bulb's green falls from 4095 to about 4018 DN as exposure grows, below the 4059 DN threshold, so green-clipped pixels near the lights may pass as unclipped (tracker Q17; check before the merge).
- Whether translation-only alignment is enough for the handheld set (the assignment reports up to 2° rotation from touching the screen).
- Whether the focus ratio's remaining low-signal bias (to about 0.83 when edges are near the noise, on simulated data) is the same on real files, where sharpening (ρ ≈ −0.08 on flat fields) may act more strongly at edges.
- Why the focus ratios lean above 1 on real files when the simulator gives 0.96–1.00.
- ~~Whether the flat white patch is uniform and unclipped in the ISO 200 bracket.~~ Answered: the moved patch (1060, 3690) is linear (Part 1b).
- Why the vendor `NoiseProfile` K (0.920 DN/e⁻) is 2x the unfiltered K (0.466 DN/e⁻) (Part 0).
- Why sill left G1 shows 2x the frame-to-frame scatter of G2 (Part 1b; winter break, Q23).
- Why a saturated green pixel reads lower with more light (Part 1; winter break, Q17).
- ~~Whether the frames' disagreement in the merge is extra noise or a bias.~~ Mostly noise: bias under 1% on flat blocks, noise 1.6–1.8x the model there while one frame alone reads 1.03–1.07 (7e, 7f; Part 6). What the merge adds is still open.
- How the merge's measured noise compares with the best (1 s) single frame measured the same way: 7f uses the 1/8 s frame, which matches the reference's exposure, not the best frame (Part 6).
- Whether Mertens and the local tone map erase real texture (beads on the ornament) or only lower its contrast below what I can see; no reference for texture at that scale (Part 8).
- _(add as they come up)_
