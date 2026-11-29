# Project 3 Decisions and Verification Log

Track A, bracketed-exposure HDR pipeline. Working document: update it as work happens, and use it as the source for the decisions-and-verification statement and the report.

Last updated: 2026-11-28

**How to use this file**
- One section per part of the project. Each has the same headings: *Decided*, *Rejected*, *Verification*, *Open questions*, *Code*.
- Code is referenced as `module.py :: function_name`, with no line numbers, because those move.
- Mark each claim as **measured** (I ran it on real data), **tested** (a unit test or synthetic case covers it), or **assumed** (not checked yet). Keep the distinction when writing the report.
- Failure modes I actually hit go under *Verification*, in the order I found them.

**AI tools used (running list, for the statement)**
- Claude (Anthropic chat interface): drafted the proposal; explained exposure bracketing, Mertens fusion, and bootstrap confidence intervals; wrote `linearity_test.py` and `tests/test_linearity_test.py`, building on my Project 2 `my_library`. I ran the script on my own captures and decided what to change next.
- *(add tools and what they did for later parts)*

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
- Reused from Project 2: `my_library.image_metadata` (`get_image_paths`, `raw_metadata`, `assert_one_camera`), `my_library.linear_light.green_plane_from_raw`, `my_library.camera_specs.IPHONE_16_PRO_MAX`
- Tests: `tests/test_linearity_test.py`

**Run**
```
uv run linearity_test.py <folder of flat white DNGs>
uv run linearity_test.py <folder> --grid 3        # also bootstrap over patches
```
Outputs (written under the `--out` folder): `linearity.png`, `linearity_fits.csv`, `linearity_levels.csv`, `linearity_responsivity.csv`.

### Captures

| | Set A (old) | Set B (new) |
|---|---|---|
| Folder | `images/iPhone16/Lightroom/ISO64_Sunset/` | `images/iPhone16/Lightroom/Project3/linearity/` |
| Purpose | HW3 noise and linear light flat fields | Project 3 linearity test |
| ISO | 64 | 200 |
| Files / shutter times | 54 / 27 | 53 / 22 |
| Light | Sunset daylight (changing) | One non-LED, non-dimming bulb |
| Camera handling | not recorded here | Tripod, remote trigger; I touched the phone to change shutter speed, but not during exposure |
| Lightroom state | Older version, visible sharpening seen on other images from this period | Updated to reduce processing on DNG (version and setting: **TODO record**) |
| Capture order | unknown (files sorted by name) | **TODO**: confirm file-name order matches capture order |

### Decided

- **Test the mean of a flat patch against exposure time, on the two green planes only.** Greens are the best-sampled channel and `green_plane_from_raw` already handles them. Red and blue are not tested. *(assumed OK for a linearity check; revisit if white balance in the merge turns out to matter)*
- **Three tests of linearity, each with a 95% bootstrap CI.** Intercept (a black-level error shows up here, converted to DN by `analyze_curves`), residual from the best line through the origin, and the log-log exponent (a tone curve or gamma shows as an exponent far from 1; a 1/2.2 gamma gives 0.45).
- **Bootstrap over exposure levels, not pixels** (`bootstrap_fit_ci`). Pixels in one patch share a shutter time and are not independent measurements. With `--grid` greater than 1, `bootstrap_patch_ci` resamples patches too.
- **Separate "straight line missing the origin" from "curved"** (`fit_linearity` returns `line_resid`; `analyze_curves` uses it for the verdict). An offset is a black-level problem. A curve is a tone-curve problem. They need different fixes.
- **Verdict thresholds are my defaults, not standards:** exponent within 0.02 of 1 (`--tol-exp`) and residual of at most 1% of top-of-range signal (`--tol-resid`). Say so in the report.
- **Clip detection uses 0.99 of the span, not 1.0** (`collect_levels(clip_level=0.99)`). See failure mode 1 below.
- **Drop exposures above 0.9 mean signal** (`build_curves(max_level=0.9)`) so shoulder compression near saturation does not bend the fit. *(assumed; not tested whether 0.9 is the right cutoff)*
- **Order frames by EXIF capture time, falling back to file name** (`collect_levels`, `capture_time`). The printed output states which was used.
- **Report repeat spread in DN, and in percent only where the signal is at least 20 DN above black** (`check_series(min_dn=20)`). See failure mode 3.

### Rejected

- **Judging linearity by eye on a tone-mapped image.** A tone-mapped and a linear image can look equally fine on screen.
- **Bootstrapping over pixels.** Gives an uselessly tiny interval.
- **One "NOT LINEAR" verdict for both offsets and curves.** My first version did this and mislabeled a 12 DN black-level error as a curve (failure mode 2).
- **Trusting the sunset set (Set A) as a clean test.** The light was changing. It can't separate lighting from DNG processing.
- **Reusing Project 1 ISO 64 dark pairs for Set B.** Noise floor and conversion gain depend on ISO. Set B is ISO 200.

### Verification

**Tested (unit and synthetic, `tests/test_linearity_test.py`, 13 tests passing):**

| Test | What it checks |
|---|---|
| `test_perfect_line_has_unit_exponent_and_zero_intercept` | Exact line gives exponent 1, intercept 0 |
| `test_wrong_black_level_shows_up_as_intercept_in_dn` | A 20 DN black error is recovered, and called an offset not a curve |
| `test_gamma_tone_curve_is_flagged_not_linear` | 1/2.2 gamma gives exponent 0.4545 and `NOT LINEAR (curved)` |
| `test_linear_with_noise_passes_and_ci_contains_truth` | Noisy line passes, CI contains 1 |
| `test_small_offset_with_noise_is_not_called_a_tone_curve` | An 8 DN offset with noise stays an offset |
| `test_too_few_points_is_reported_not_fitted` | Fewer than 5 usable exposures is reported, not fitted |
| `test_clipped_exposures_are_excluded` | Clipped exposures are dropped |
| `test_patch_slices_stay_inside_and_center_patch_is_centered` | Patch geometry |
| `test_collect_levels_recovers_signal_from_fake_files` | File-reading path with fake raw frames (no real DNG used) |
| `test_capture_time_is_none_for_a_missing_file` | Falls back instead of crashing |
| `test_relative_error_at_dim_points_is_reported_even_when_full_scale_residual_is_small` | The dim-point check catches what the full-scale residual hides |
| `test_drift_is_visible_in_responsivity_vs_capture_order` | Drift injected along a shuffled capture order is found |
| `test_sorted_sweep_is_flagged_as_unable_to_separate_drift_from_exposure` | A steady-order sweep triggers the confound warning |

**Measured on real data (as run, my numbers):**

*Set A, ISO 64, sunset light:*
- Verdict `NOT LINEAR (curved)`: free-intercept line misses by 1.07% (threshold 1%), exponent 1.0293 [1.0271, 1.0310].
- Intercept -13.45 DN [-19.49, -6.79], black-level estimate 514.6 DN. Dark frames from HW3 gave about 527.4 DN, declared 528. The fit disagreeing with the dark frames means the intercept is curvature extrapolated to zero, not a real black-level error.
- Repeat spread within pairs maximum 0.40%, which only compares frames shot back to back and cannot see drift across the sweep.
- Conclusion: borderline. **Not** evidence of a tone curve. The changing light is a confound I can't remove from this set.

*Set B, ISO 200, steady bulb:*
- Verdict `LINEAR` for both green planes: exponent 0.9903 [0.9663, 1.0084], intercept -0.81 DN [-2.80, +0.50], black-level estimate 527.2 DN (declared 528, my HW3 dark frames about 527.4), residual rms 0.16% and max 0.51% of top-of-range signal. 20 points used, 2 excluded.
- The black level now agrees with the independent dark-frame value. That is the strongest single check so far.
- **Unresolved (not yet explained):** the signal rises only 1.5% from 0.002 s (0.0071342) to 0.0025 s (0.0072387), for a 25% longer exposure, and 22% from 0.002 s to 0.003125 s for a 56% longer exposure. These are dim points (about 25 to 31 DN above black) where the full-scale residual hides relative errors. The updated script now reports the worst relative error among dim points; **TODO: rerun Set B with it and record the number.**

**Failure modes I actually hit, in order:**
1. **Clip detection blind to the real ceiling.** Set A's top exposures plateau at a mean signal of 0.9949, which I derive as about 4077 DN. It is not the 4095 in `camera_specs.py`. My first clip check looked for 1.0, so it missed these frames. The four excluded points were caught by the 0.9 cutoff. Fixed with `clip_level=0.99`. **TODO: recheck the saturation value in `camera_specs.py`.**
2. **Black-level error labeled as a tone curve.** A synthetic 12 DN offset biased the exponent to 1.037 and was called `NOT LINEAR`. Fixed by adding `line_resid` and the `LINEAR WITH OFFSET` verdict in `analyze_curves`, with a test.
3. **False flicker warning on Set B.** The 14.5% spread at 0.0001 s was 0.07 DN on a signal of about 0.5 DN above black, so a percentage meant nothing there. Fixed by reporting DN, and a percent only above `min_dn`, in `check_series`.
4. **Possible mains ripple in Set B (not confirmed).** From the table I computed that pair spread looks small near whole multiples of 1/120 s and larger elsewhere. This is a pattern, not a flicker measurement. The updated script prints the heuristic in `check_series`. **TODO: rerun and record whether it fires.**

**Assumed, not checked:**
- That `ExposureTime` in the EXIF matches the actual integration time at short shutter values. This is the most likely cause of the dim-point anomaly above, and it matters for HDR since a bright window lands at short exposures.
- That Lightroom's updated setting actually removed sharpening and noise reduction. The linearity test is nearly blind to both because a flat-field mean is barely changed by sharpening.
- Real-DNG behavior of the new drift and responsivity code. Only synthetic data has exercised it.

### Open questions

- Is the dim-end behavior (small signal growth between 0.002 s and 0.0025 s) from EXIF exposure time, mains ripple, an exposure-dependent offset, or processing? Planned separation, in order of cost:
  1. Dark frames with the lens covered at the same shutter times. If black stays near 527.4 DN at every shutter value, the offset explanation is out.
  2. Repeat the sweep in shuffled order, with one mid-range exposure repeated at start, middle, and end. This separates drift (follows capture order) from an exposure or processing error (follows exposure).
  3. A brighter lamp, or the bulb closer, so short exposures reach mid-signal, and ideally a DC or battery source with no mains ripple.
- Check `NoiseReductionApplied` (tag 50935) and `NoiseProfile` (tag 51041) on Set B with `my_library.image_metadata.read_tiff_tags` and `compare_noise_profile`. Also compare the spatial correlation of pair differences against Set A, since sharpening and denoising show up there.
- The drift check has limited power. In a synthetic shuffled test, 3% ripple scatter hid a real 1.5% drift. Do not read a flat trend as proof the light was steady.
- The p-values printed by `drift_report` are not corrected for multiple tests.

### What goes in the write up

- Linearity plot (`linearity.png`) and the Set B numbers above, with the black-level cross-check against the dark frames.
- The Set A vs Set B contrast as a worked example: a 1% "curve" that went away when the light was steady.
- Failure modes 1 to 3 as examples of finding my own tool wrong.
- Honest statement of what remains unexplained (dim-end anomaly) and what would settle it.

---

## Part 1: Capture (main bracket, flat fields, handheld, darks)

*(fill in)*

- **Capture log location:** *(TODO)*
- **Decided / Rejected:**
- **Verification:** first and last frame zoomed in for focus; metadata `ExposureTime` read from each file; frame count per bracket.
- **Open questions:**
- **Code:**

## Part 2: Alignment (Project 2 burst alignment reuse)

*(fill in)*

- **Decided / Rejected:** *(note whether Project 2 alignment was finished, or whether tripod brackets and an OpenCV stopgap were used)*
- **Verification:**
- **Open questions:**
- **Code:**

## Part 3: Weighted merge to a radiance map

*(fill in)*

- **Decided / Rejected:** weighting scheme, how clipped and dark pixels are handled, black level source (declared 528, dark-frame measured, or Part 0 estimate).
- **Verification:** merged radiance vs tripod many-frame average; propagated PTC noise model vs measured noise.
- **Open questions:**
- **Code:**

## Part 4: Tone mapping (global and local)

*(fill in)*

- **Decided / Rejected:** which would I ship, and why.
- **Verification:** full-resolution crops, not downsampled figures.
- **Code:**

## Part 5: Baselines (Mertens exposure fusion, best single frame)

*(fill in)*

- **Decided / Rejected:** how Mertens is compared (crops, local contrast, flat-region noise), since it yields no stops-of-range number.
- **Verification:**
- **Code:**

## Part 6: Evaluation (dynamic range, noise, uncertainty)

*(fill in)*

- **Decided:** headline is usable dynamic range at SNR >= 1 (same as Project 1: 10.93 +/- 0.01 stops), secondary at SNR >= 10. Noise floor from a PTC fitted below 10% saturation, from flat-field and dark-field pairs.
- **TODO:** state which ISO each number was measured at. Project 1 was ISO 64 (PTC and dark pairs); Set B is ISO 200.
- **Verification:**
- **Open questions:**
- **Code:**

## Part 7: Speed (end-to-end time, per-stage)

*(fill in)* Mean over repeated runs with spread, first run discarded, image size, laptop CPU.

## Part 8: Failure analysis and fabrication

*(fill in)* At least three failure crops. Where could the merge invent or erase detail (averaging away moving objects, ghosting, color shifts from channels clipping at different exposures), and how did I check?

---

## Still unsure about (running list for the statement)

- Whether the DNG processing is now low enough for the PTC and noise model to hold (see Part 0 open questions).
- Whether EXIF exposure times are accurate at the short end.
- *(add as they come up)*
