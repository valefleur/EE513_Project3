# EE 513 Project 3: A Bracketed-Exposure HDR Pipeline

**Track A, computational photography.** A Christmas ornament hangs on a lit tree in front of a
dark window at night. One phone photo can't hold both the brightest bulb and the darkest corner
of the room: either the bulbs blow out to white or the shadows sink into noise. This project
shoots the scene 15 times at shutter speeds from 1/10000 s to 1 s, lines the frames up, merges
them into one linear map of the light in the scene, and turns that map back into a picture a
screen can show. Along the way it measures how much range the merge recovers, checks the result
against a 30-frame tripod average, and compares it with the best single frame and with a
well-known shortcut, exposure fusion.

Everything runs from one command on a small committed crop of the data, every core function is
tested against a known answer, and every number in the results comes with what it was measured
against and an uncertainty.

## Quick start

```bash
uv sync                                          # dependencies (Python 3.12, NumPy, OpenCV, scikit-image, rawpy, ...)
uv run python project3.py --data sample          # THE ONE COMMAND: the pipeline on the committed crop, about 40 s
uv run pytest                                    # 319 tests on synthetic data; no images needed
```

The one command runs alignment, the merge, the noise and dynamic-range checks, both tone maps,
the exposure-fusion baseline and the side-by-side comparison on `sample/Bracket1_ornament_zoom.npy`,
and writes everything to `output/project3_sample/`. It prints each check as a table (at most 95
characters wide) and writes the figures, CSV files and LaTeX tables next to them.

More commands, for the full capture set (which lives in `images/`, not in the repository):

```bash
uv run python project3.py                        # every step on the full bracket -> output/project3/
uv run python project3.py --merge                # one step (it runs what it needs first)
uv run python project3.py --noise                # dynamic range, and the merge vs. the 30-frame tripod reference
uv run python project3.py --tonemap --localtone  # global (Reinhard) and local tone maps
uv run python project3.py --fusion               # the Mertens exposure-fusion baseline, checked against OpenCV
uv run python project3.py --compare              # results table, the four outputs side by side, failure windows
uv run python project3.py --speed --repeats 5    # per-stage timing, first run discarded (not in the default run)
uv run python project3.py --sample               # rebuild sample/ from the full bracket
uv run python project3.py --data sample --speed  # time the pipeline on the committed crop
uv run python project3.py --help                 # every flag, and the folders each one defaults to
```

Every step writes to its own numbered folder, and every file in it carries the same number, so
they sort in pipeline order: `output/project3/07_noise/07_noise.png`. The numbers match the
check labels printed to the terminal (check 7d lives in `07_noise/`). Defaults (folders, crop
positions, the white-balance preset, the merge method) are named constants at the top of
[`project3.py`](project3.py). Progress and open questions are in
[`PROJECT3_TRACKER.md`](PROJECT3_TRACKER.md); every decision, check and failure I found is in
[`DECISIONS.md`](DECISIONS.md).

### Data in this repository

Following the course's guidance on data in git, the raw captures are not committed (`images/`
and `output/` are in `.gitignore`), and the repository keeps binaries to a minimum.
[`sample/`](sample/) holds enough to run the pipeline:

- `Bracket1_ornament_zoom.npy` (8.5 MB): every one of the 15 bracket frames, cropped to a
  532 × 532 pixel window around the ornament, as raw digital numbers (uint16, four Bayer planes
  R, G1, G2, B, not aligned). Its `.json` sidecar records the source files, the exposure times,
  ISO, white level and where the crop sits on the sensor, so crops and alignment line up with
  the full frame.
- `Bracket1_sill_right.npy` (0.7 MB): the same for a small, plain patch of the window sill, a
  second, cheaper input (`--sample-crop sill_right`).

The camera constants measured in Project 2 at ISO 200 (black level 527.5 DN, the photon-transfer
noise model, white-balance gains and color matrices from Project 1's ColorChecker) are committed
as small CSV and JSON files in [`calibration/`](calibration/) and [`misc/`](misc/). The full
captures are described in the [capture log](#capture-log) below, and the terminal output of
every step on the full data is kept in `misc/proj3_*_output.txt`.

## What inspired this project

The line "I simply blended them in using the HDR in Lightroom" in the landscape photography video
below. If HDR were really that simple, everyone would do it, so I wanted to find out what is
inside that software tool.

[![Watch the inspiration video (starts at 2:09)](https://img.youtube.com/vi/21cnEBHd9go/maxresdefault.jpg)](https://youtu.be/21cnEBHd9go?t=129)

_Click the thumbnail to watch, starting at the relevant moment._

## The problem

A camera pixel counts light until it is full, then stops. On this phone at ISO 200 one frame
records about 10.4 stops between its noise floor and full, a ratio of about 1300 to 1. The
ornament scene spans about 10 stops between its 0.1st and 99.9th brightness percentiles, and
much more if you count the bulbs themselves. Whatever shutter speed I pick, part of the scene is
lost.

Bracketing fixes this by taking several frames at different shutter speeds: the short ones keep
the bulbs, the long ones keep the shadows. Turning them into one picture raises four questions,
each answered with a measurement:

1. **Are the raw values really proportional to light?** The merge assumes so. If the phone bends
   its raw data, the merge would stitch together pieces that don't agree.
2. **Do the frames line up?** I changed the shutter speed by touching the phone, and every touch
   moves it a little.
3. **How much range does the merge recover, and how noisy is it?** Measured against a model of
   the sensor's noise and against an independent 30-frame tripod average of the same scene.
4. **How do you show 20+ stops on a screen that shows about 8?** One curve for every pixel
   (global tone map), a curve that adapts to each area (local tone map), or skip the merge and
   blend the frames directly (exposure fusion).

## The method

```mermaid
flowchart LR
    A[15 bracketed DNGs<br/>ISO 200, 1/10000 s to 1 s] --> B[Black level, clip masks<br/>exposure ladder]
    B --> C[Align: chained neighbor shifts<br/>cross-correlation]
    C --> D[Inverse-variance merge<br/>linear radiance map]
    D --> E1[Global tone map<br/>Reinhard]
    D --> E2[Local tone map<br/>virtual exposures, fused]
    D --> F[Dynamic range, noise<br/>vs. tripod reference]
    C --> G[Mertens exposure fusion<br/>baseline]
```

_(The pipeline diagram is optional for this project; it is kept because it already existed.)_

1. **Load and check the bracket** (`--bracket`, `--linearity`). Each DNG is read as four raw
   Bayer planes. Black level (527.5 DN) and the clip threshold (0.99 of the span, 4059 DN) come
   from calibration. A pixel counts as clipped if it is at the threshold, and also if a shorter
   frame says it should be (the "exposure ladder"), because the green channel of this sensor
   reads _lower_ when it saturates hard. Linearity is tested on patches that never clip: raw
   signal against shutter time should be a straight line through the origin.
2. **Align** (`--align`). The tripod moved up to 16 sensor pixels across the bracket. Frames one
   stop apart are compared on the light range they both record, their shift measured by
   cross-correlation, and the shifts chained to the 1 s frame, which carries most of the merge.
   Quadrant shifts check for rotation. On simulated brackets this is accurate to about 0.05 px.
3. **Merge** (`--merge`). In each pixel, each unclipped frame gives an estimate of the light rate
   (signal / exposure time). They are averaged with inverse-variance weights from the measured
   noise model (photon noise plus read noise), so the frame with the most light counts most.
   Weights fade out just below clipping, and the exposure times are measured from the frames
   themselves rather than trusted from EXIF. The result is a linear radiance map, written as
   `06_radiance.hdr`.
4. **Measure** (`--noise`). Predicted noise is propagated through the merge to give its dynamic
   range at SNR ≥ 1 and SNR ≥ 10, with intervals from the noise model's own fit errors. Then the
   merge is compared with a 30-frame tripod average at 1/8 s, registered to it, in five brightness
   bands: brightness bias, and measured noise against predicted noise, with tile-bootstrap
   intervals. A control runs the same comparison on a single frame.
5. **Tone map** (`--tonemap`, `--localtone`). Global: Reinhard's curve _d_ = _sY_ / (1 + _sY_) on
   luminance, with _s_ setting the scene's log-average to middle gray. Local: the radiance map is
   "re-photographed" in software every 2 stops, and those virtual exposures are blended band by
   band in a Laplacian pyramid, as in exposure fusion.
6. **Baseline** (`--fusion`). Mertens exposure fusion of the real frames: each pixel comes mostly
   from the frames that show it with contrast, color and mid-gray brightness, blended band by
   band. No radiance map, so it gives a picture but no measurement. Checked against OpenCV's
   implementation.
7. **Compare** (`--compare`). The best single frame, Mertens fusion, and the radiance map under
   both tone maps, side by side, scored on how much fine detail each keeps in the darkest and
   brightest parts of the scene, plus failure windows found automatically.

Code borrowed or adapted from Professor James McNames' course notebooks (the merge, Reinhard's
curve, the pyramids and the fusion weights) is credited in the docstrings where it is used.

## Results

All numbers are from the 15-frame bracket `Reshoot_ISO200/Bracket1` (full frame, 4030 × 3022
pixels after demosaicing), ISO 200, iPhone 16 Pro Max main camera. Brackets are 95% intervals.

| Output                             | Dynamic range, SNR ≥ 1 (stops) | Dynamic range, SNR ≥ 10 (stops) | Usable share of the scene | Fine detail kept, brightest 1% | Fine detail kept, darkest 25% | Range kept |             Time (s) |
| :--------------------------------- | -----------------------------: | ------------------------------: | ------------------------: | -----------------------------: | ----------------------------: | ---------: | -------------------: |
| Best single frame (1 s)            |           10.35 [10.33, 10.37] |               5.38 [5.36, 5.39] |                     93.2% |              0.23 [0.21, 0.24] |             1.13 [1.12, 1.14] |       0.59 |                  n/a |
| Mertens fusion (baseline)          |              n/a (no radiance) |                             n/a |                       n/a |              0.37 [0.35, 0.40] |             1.59 [1.57, 1.62] |       0.74 |           82.9 ± 4.4 |
| Merged + global (Reinhard)         |           23.91 [23.89, 23.93] |            19.40 [19.38, 19.41] |                     99.8% |              0.25 [0.24, 0.27] |             0.91 [0.91, 0.92] |       0.60 | 16.0 (sum of stages) |
| **Merged + local (what I'd ship)** |           23.91 [23.89, 23.93] |            19.40 [19.38, 19.41] |                     99.8% |              0.36 [0.34, 0.39] |             1.90 [1.85, 1.95] |       0.74 |           32.7 ± 2.0 |

How to read it:

- **Dynamic range** is what the capture can record, predicted by the photon-transfer noise model:
  from the brightest light the shortest frame holds to the dimmest light where the merge reaches
  that signal-to-noise ratio. The intervals cover only the model's fit errors (2000 draws), not
  whether the model is right; the next table tests that.
- **Usable share**: blocks of the scene that are not clipped and have SNR ≥ 10.
- **Fine detail kept**: how much of the scene's local contrast (log brightness minus its 4-pixel
  blur) survives on the display, from 0 (flattened or clipped) to 1 (all of it). Above 1 means
  the display _amplifies_ local variation, which in the shadows is mostly noise. Intervals from
  resampling 64 × 64 tiles.
- **Range kept**: how much of the brightness ratio between the darkest quarter and the brightest
  1% survives on the display (1 would be the scene's whole range, which no screen shows).
- **Time**: mean ± sd over 5 runs after a discarded warm-up, load to finished image, Apple M1
  (8 cores), CPU only. Speed was optional for this project.

**Is the merge as good as the model says?** Compared with a 30-frame tripod average of the same
scene (registered to the bracket; all three registration checks passed):

| Band (by brightness) | Merge brightness bias, flat areas | Merge noise / model, flat areas | Single frame noise / model, flat areas (control) |
| :------------------- | --------------------------------: | ------------------------------: | -----------------------------------------------: |
| Darkest 25%          |             +0.14% [+0.07, +0.21] |               1.68 [1.56, 1.82] |                                1.03 [1.02, 1.04] |
| 25–50%               |             −0.23% [−0.32, −0.15] |               1.87 [1.75, 2.04] |                                1.07 [1.05, 1.08] |
| 50–75%               |             −0.18% [−0.30, −0.06] |               3.58 [2.25, 4.46] |                                1.16 [1.12, 1.21] |

The merge's brightness is right to within a quarter of a percent (95% intervals within 0.32%;
none includes zero, so the small biases are real). Its noise is not as low as
predicted: 1.7–1.9 times the model in the darker half of the scene, where misalignment can't
matter, while a single frame measured the same way matches its model to within 3–7% there. So the comparison is sound and the merge
adds noise its model misses. The dynamic-range numbers above are therefore best read as an upper
bound. Where that extra noise comes from is still open (see [DECISIONS.md](DECISIONS.md), Part 6).

_For the report, the same tables as LaTeX: `11c_compare/11c_results.txt`,
`07_noise/07_reference_check_flat.txt` and `07_noise/07_reference_control.txt`._

<img width="800" alt="11c_chi_map_crop" src="https://github.com/user-attachments/assets/40b4ce43-757b-49cd-bf75-77ed7d5a9938" />

> The local tone map next to the best single frame and the max |chi|, on the crop with the most movement.

<img width="200" height="200" alt="10_local_ornament_zoom" src="https://github.com/user-attachments/assets/1a185b9d-f25f-454d-bfb9-1d4e6a2f32d6" />

> Local tone mapped ornament, up close.

### What the numbers say

#### The phone's raw files really are linear

Raw signal against shutter time, six curves on patches that never clip: exponents 1.000–1.003,
intercepts within 0.04 DN of zero, largest residual 0.17%. This is the assumption the whole merge
rests on, and it holds.

| Patch (green plane) |    Exponent [95% CI] |  Intercept, DN [95% CI] | Largest miss of a line through the origin |
| :------------------ | -------------------: | ----------------------: | ----------------------------------------: |
| Sill left (G1)      | 1.003 [1.002, 1.013] | +0.031 [+0.012, +0.051] |                                     0.12% |
| Sill right (G1)     | 1.000 [0.993, 1.008] | +0.023 [+0.000, +0.048] |                                     0.10% |
| White card (G1)     | 1.002 [1.000, 1.009] | +0.038 [+0.016, +0.062] |                                     0.16% |
| Sill left (G2)      | 1.003 [1.003, 1.013] | +0.028 [+0.009, +0.048] |                                     0.17% |
| Sill right (G2)     | 1.000 [0.993, 1.009] | +0.023 [−0.001, +0.048] |                                     0.11% |
| White card (G2)     | 1.002 [1.000, 1.009] | +0.040 [+0.018, +0.064] |                                     0.16% |

An exponent of 1 means signal is proportional to shutter time; an intercept near 0 DN means the
black level is right (the slides' first suspect when the line misses the origin). Each fit uses
all 15 frames that leave the patch unclipped, weighted by their expected noise.

<img width="800" alt="04_linearity_loglog" src="https://github.com/user-attachments/assets/3fa33e94-bf44-48e9-87a0-5798e1003c0d" />

> Exposure time vs. the signal above the black level in digital numbers.

#### Touching the phone moves it, and the merge has to undo that

Between the first and last frame the tripod drifted 8 plane pixels (16 sensor pixels), a step each
time I changed the shutter speed, most of it at the short end (4.6 plane pixels between 1/10000 s
and 1/1000 s), with less than 0.06° of rotation. Without alignment
every edge in the merge would be drawn several times.
<img width="1200" alt="05_alignment" src="https://github.com/user-attachments/assets/71e61f43-6fdd-44ce-a19b-1175fb20af14" />

> Each frame's shift against the 1 s frame (the last of the bracket), which the others are aligned to.

#### Merging recovers about 13.5 stops, on paper

One frame: 10.35 stops at SNR ≥ 1 (62 dB). The merged bracket: 23.91 stops (144 dB), a gain of
13.56 stops, almost exactly the 13.3-stop spread of shutter speeds plus the extra light the long
frames collect. The scene itself spans about 10 stops, so the merge has room to spare: 99.8% of
it is usable, against 93.2% for the best single frame.

Weighting matters, a little. Predicted noise of the merge in each brightness band, against the
notebook's simpler merge (total signal / total time) and the best single frame alone:

| Brightness band | Light (e⁻/s) | Inverse-variance merge | Notebook merge, Σz / ΣΔt | Best single frame |
| :-------------- | -----------: | ---------------------: | -----------------------: | ----------------: |
| Darkest 25%     |          317 |                  4.13% |                    4.34% |             5.70% |
| 25–50%          |          612 |                  2.93% |                    3.00% |             4.08% |
| 50–75%          |          879 |                  2.43% |                    2.47% |             3.40% |
| 75–99%          |        1,679 |                  1.82% |                    1.84% |             2.55% |
| Brightest 1%    |       21,607 |                  1.41% |                    1.41% |             2.00% |

These are predictions from the noise model (sd / signal, median per band). The longest unclipped
frame holds twice the light of the next, so it dominates either way and the weighting only gains
about 5% in the darkest quarter; merging gains about 28% over that frame alone. The measured
noise (table above) is 1.7–1.9 times these in the darker half.

<img width="800" alt="07_noise" src="https://github.com/user-attachments/assets/8ea5762a-c913-4d21-8fa9-d9dfab61a8c2" />

> SNR against brightness for one frame and for the merge, with the SNR = 1 and SNR = 10 lines.

#### Shutter speeds are close to what EXIF says

Each pair of neighboring frames was compared on the pixels both record well: the measured
exposure ratios are within −1.8% to +0.5% of what EXIF reports. The four shortest frames
(1/10000 s to 1/2000 s) read +1.5% (interval −2.2% to +5.4%), consistent with EXIF.

| Neighboring frames  | EXIF ratio | Measured ratio [95% CI] | Difference | Blocks compared |
| :------------------ | ---------: | ----------------------: | ---------: | --------------: |
| 1/2000 s → 1/1000 s |      2.000 |    1.985 [1.939, 2.023] |     −0.76% |             261 |
| 1/1000 s → 1/500 s  |      2.000 |    2.000 [1.970, 2.051] |     −0.00% |             376 |
| 1/500 s → 1/250 s   |      2.000 |    1.964 [1.929, 2.008] |     −1.80% |             357 |
| 1/250 s → 1/125 s   |      2.000 |    1.996 [1.976, 2.020] |     −0.18% |             621 |
| 1/125 s → 1/60 s    |      2.083 |    2.095 [2.087, 2.104] |     +0.54% |           3,468 |
| 1/60 s → 1/30 s     |      2.000 |    1.990 [1.986, 1.993] |     −0.50% |          16,849 |
| 1/30 s → 1/15 s     |      2.000 |    2.010 [2.009, 2.012] |     +0.50% |          40,080 |
| 1/15 s → 1/8 s      |      1.875 |    1.879 [1.878, 1.880] |     +0.20% |         109,264 |
| 1/8 s → 1/4 s       |      2.000 |    2.005 [2.004, 2.006] |     +0.24% |         296,042 |
| 1/4 s → 1/2 s       |      2.000 |    2.006 [2.006, 2.007] |     +0.31% |       1,001,889 |
| 1/2 s → 1 s         |      2.000 |    2.000 [1.999, 2.000] |     −0.03% |       2,198,992 |

The three shortest pairs share too few well-exposed blocks, so EXIF is used there. Three steps
are not exact doublings (1/10000 → 1/8000 s is 1.25, 1/125 → 1/60 s is 125/60 = 2.083, and 1/15 →
1/8 s is 15/8 = 1.875); the measurement picks up the two it can measure to within 0.6%.

#### One curve can't show both the bulbs and the room

Two linear scalings of the same radiance map, one set for the bulbs and one for the room, are
4.3 stops apart. Reinhard's curve shows both, but it keeps only 5% of the local contrast at the
brightest 0.1% of the scene: the bulbs and the ornament's highlights flatten out. The local tone
map keeps 0.36 of the fine detail in the brightest 1%, against 0.25 for Reinhard.

| Curve                      | Pixels lost to black | Lost to white | A color channel at 255 | Local contrast kept at the median | At the brightest 0.1% |
| :------------------------- | -------------------: | ------------: | ---------------------: | --------------------------------: | --------------------: |
| Linear, set for the lights |                0.00% |         0.01% |                  0.27% |                              1.00 |                  1.00 |
| Linear, set for the room   |                0.00% |         1.25% |                 30.25% |                              1.00 |                  0.00 |
| Reinhard _sY_ / (1 + _sY_) |                0.00% |         0.00% |                 19.56% |                              0.85 |                  0.05 |

Set for the room, 30% of the pixels have a color channel blown out. Reinhard's curve never lets
anything reach white, but it keeps only 5% of the contrast at the top, and a bright colored light
can still push one channel to 255 (19.6% of pixels here; whether a color cast from the
white-balance preset adds to that is still an open question). The linear curve set for the lights keeps every bulb but leaves the room nearly
black.

<img width="800" alt="08_tonemap_ornament_zoom" src="https://github.com/user-attachments/assets/3a9be009-0152-45c2-8fce-8aaf5e5423d8" />

> Linear for the lights, linear for the room, Reinhard, and the three curves.

<img width="800" alt="10_virtual_exposures_ornament" src="https://github.com/user-attachments/assets/c15b7eed-7ffe-4230-a9db-373b7d912d2d" />

> The virtual exposures the local tone map blends, and the result on the right.

#### Exposure fusion is a good-looking shortcut, but it measures nothing

Mertens fusion keeps as much fine detail as the local tone map (0.37 vs. 0.36 in the brightest
1%) and compresses the range the same (0.74), but it never builds a radiance map, so it can't say
how bright anything was or how much range it captured. It also took 2.5 times as long here. With
OpenCV's weight settings it reproduces OpenCV's `createMergeMertens` on this bracket to float
rounding (PSNR 141 dB at 1/4 size); the notebook's weights it uses differ by design (mean
difference 0.009 on a 0–1 scale, 39.6 dB), mostly in flat dark areas. OpenCV wants RGB order here,
not its usual BGR; fed BGR, the first run of this check compared against the wrong image.

While building the local tone map I found a weakness in Mertens' weights: the saturation term is
zero on anything gray or white, which makes every weight there zero and turns the blend into a
plain average. On a simulated bright white window, that average leaned on the overexposed
frames and kept 0.45 of the window's texture; without the saturation term, 0.66 (Reinhard's
curve: 0.15).

<img width="800" alt="09_fusion_crops" src="https://github.com/user-attachments/assets/0a5b4aa9-cdb8-4bd5-9650-dd9c5f084d15" />

> A plot showing which frame each pixel comes from, and three ways of blending: pixel by pixel,
> smoothed weights, band by band. Note the halo effect on the light in the pixel by pixel fusion.

#### Which tone map I would ship

The local one. It shows better color and more information in the dark areas, and the very bright
areas keep some detail without looking off. The colors reflecting off the ornament come out more
subtle and richer. It is the expensive stage, though: 17.0 ± 2.0 s of the 32.7 ± 2.0 s pipeline,
against 0.32 ± 0.08 s for Reinhard's curve, so for some applications the global tone map is the
right choice.

<img width="800" alt="10_localtone_crops" src="https://github.com/user-attachments/assets/13676c39-7799-4170-b88f-03bdb1650e65" />

> Global with Reinhard vs. local vs. Mertens on the ornament crops.

## Failure analysis and fabrication

The pipeline looks for its own failures. Every frame is compared with the merge in units of its
own noise (a "chi" value); where some frame is more than 5 noise standard deviations away, the
frames disagree, because something moved, the alignment is off, or a frame reads wrong. The
window where this happens most is the wind chime on the porch, above and to the right of the
window, where 17.9% of the blocks disagree.

<img width="800" alt="11c_failures" src="https://github.com/user-attachments/assets/f949813d-27db-45eb-aa20-023857d51ced" />

> The best single frame, Mertens fusion, the global tone map using Reinhard's, the local tone map,
> and the disagreement map side by side. Movement is really only seen in the light; the same
> object's movement is hidden in the shadows. The merged and local tone mapped crop has less
> ghosting than the single best frame, though there was minimal ghosting in the first place.
> The red hue in the dark background shadows is actually part of the scene -- a streetlight
> is filtering through red maple trees in the back background.

Where this pipeline could show something that was not in the scene, and how I checked:

- **The merge** averages every unclipped frame, so anything that moved between frames is drawn
  as an average of moments, and because the color channels clip at different exposures, it can
  take on a color that was never there. The wind chime moved, but showed less ghosting than I
  expected: blurry, still recognizable. The disagreement map marks every such spot.
- **The tone maps** take each area from the exposures that show it best. On the ornament, Mertens
  fusion and the local tone map smoothed the texture of some beads that the best single frame or
  Reinhard's curve shows, making textured beads look polished. The plastic texture of a tree bulb
  survives Reinhard, looks like noise in the local map and disappears in Mertens fusion.
- **The local tone map** lifts the shadows, and their noise with them (fine detail kept 1.90 in
  the darkest quarter). A strong red cast in the darkest background looked invented at first, but
  that area really is lit by a street lamp through two red Japanese maples.
- **Checks:** full-resolution crops of every output against the best single frame and the
  global curve (one monotonic curve for every pixel, which can't invent structure), the
  disagreement map, and the comparison with the separately captured tripod average.

## Capture log

Every frame: iPhone 16 Pro Max, 1× main camera (6.765 mm, 24 mm equivalent, ƒ/1.78), Adobe
Lightroom for iOS, DNG, ISO 200, the camera calibrated in Projects 1 and 2. Anyone reproducing
this will shoot their own frames, so the procedure matters more than the files.

| Set                | Folder (under `images/iPhone16/Lightroom/Project3/`) | Frames | ISO | Shutter                                                                                            | What and how                                                                                                                 |
| :----------------- | :--------------------------------------------------- | -----: | :-- | :------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| HDR bracket (used) | `Reshoot_ISO200/Bracket1`                            |     15 | 200 | 1/10000, 1/8000, 1/4000, 1/2000, 1/1000, 1/500, 1/250, 1/125, 1/60, 1/30, 1/15, 1/8, 1/4, 1/2, 1 s | Shortest to longest, about one stop apart (two at the short end), one shot per speed. `APC_1224`–`APC_1253`                  |
| Spare bracket      | `Reshoot_ISO200/Bracket2`                            |     15 | 200 | same                                                                                               | The second shot at each speed, kept in case                                                                                  |
| Tripod reference   | `Reshoot_ISO200/Burst_125ths`                        |     30 | 200 | 1/8 s                                                                                              | Burst for the many-frame average the merge is checked against. `APC_1285`–`APC_1314`                                         |
| Second burst       | `Reshoot_ISO200/Burst_25ths`                         |     30 | 200 | 1/4 s                                                                                              | Not used in the reported results                                                                                             |
| First bracket      | `Bracket_Dark_ISO200`                                |     15 | 200 | 1/10000–1 s                                                                                        | Shot in reverse order; replaced by the reshoot after the tripod and phone moved and the white card was missing for its burst |
| Linearity          | `linearity`                                          |     53 | 200 | 22 speeds, 1/10000–1/2 s                                                                           | White paper over the lens, one non-LED, non-dimming bulb; shot Nov 28                                                        |
| Dark frames        | (Project 2 calibration)                              |     12 | 200 | 1/10 s                                                                                             | Lens covered; black level 527.5 DN                                                                                           |

**The scene.** The ornament on a Christmas tree in the foreground, house plants and a window in
the mid-ground, a porch and more plants in the background. The tree lights were on steady (no
blinking seen even at 1/10000 s). A porch light and a street light light the background
indirectly. A white card sits in the scene for the linearity check. This set was taken around 4 am on Thursday Dec. 10th, 2026.

**What moved.** A wind chime on the porch moved a little in the brackets and in the 1/8 s burst,
a little more in the 1/4 s burst. Most of the scene, including the ornament, was still. There is
a person in the background of the 1/4 s burst.

**Capture settings.**

- Lightroom camera in Professional mode, HDR off, DNG. Confirmed.
- ISO 200 for every frame; shutter set by hand for each frame.
- Focus: Locked with Lightroom's focus lock feature, and the pipeline's focus check (3c) compares each frame's sharpness with the next longer one's anyway.
- White balance: Locked, and ignored anyway.
- Tripod, and how the shutter was pressed: Used a bluetooth trigger and a telescoping tripod, which probably added to the shifting.
  Changing the shutter speed meant touching the phone, which moved it up to 16 sensor pixels
  over the bracket; alignment undoes it.
- Lightroom version and develop settings written into the DNG: Adobe Lightroom 12.0.0 (iOS) See `misc/XMP.txt` for more info.

**What I'd do differently.** I would find an app that is easier to use and possibly allows for taking an exposure bracket automatically. I learned from trial and error to shoot the reference burst right after the bracket.

## Repository layout

| Path                                                     | What it holds                                                                                                                  |
| :------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------- |
| [`project3.py`](project3.py)                             | The command-line tool: one function per step, the constants, the checks and the printed tables                                 |
| [`my_library/hdr.py`](my_library/hdr.py)                 | The core algorithms: clipping, alignment, merge, noise and dynamic range, tone maps, pyramids and fusion, comparison, timing   |
| [`my_library/hdr_figures.py`](my_library/hdr_figures.py) | Every figure                                                                                                                   |
| `my_library/` (other files)                              | Reused from Projects 1 and 2: raw loading, calibration, noise measurement, burst alignment, the ISP stages, LaTeX table writer |
| [`tests/`](tests/)                                       | 319 tests, each against a known answer: OpenCV, notebook formulas, analytic limits, Monte Carlo, simulated brackets            |
| [`sample/`](sample/)                                     | The committed crops for the one-command run                                                                                    |
| [`calibration/`](calibration/)                           | Camera constants from Project 2 (black level, noise model, defects)                                                            |
| [`misc/`](misc/)                                         | Terminal output of every step on the full data, capture notes, color matrices                                                  |
| [`DECISIONS.md`](DECISIONS.md)                           | Every decision, what was rejected, how each was checked, and what I'm still unsure about                                       |
| [`PROJECT3_TRACKER.md`](PROJECT3_TRACKER.md)             | Progress, open questions, patch log                                                                                            |

## Acknowledgments

This project builds on course material from **Professor James McNames** (EE 513), including
lecture content and the course Jupyter notebooks. Code borrowed or adapted from those notebooks
is credited to him in the source files where it is used. It also reuses code from my own earlier
projects: [Project 1](https://github.com/valefleur/EE513_Project1) (camera calibration) and
[Project 2](https://github.com/valefleur/EE513_Project2) (an image signal processor from raw).

## References

- T. Mertens, J. Kautz, F. Van Reeth, "Exposure Fusion," Pacific Graphics, 2007.
- E. Reinhard, M. Stark, P. Shirley, J. Ferwerda, "Photographic Tone Reproduction for Digital
  Images," SIGGRAPH, 2002.
- P. Debevec, J. Malik, "Recovering High Dynamic Range Radiance Maps from Photographs,"
  SIGGRAPH, 1997.
- P. Burt, E. Adelson, "The Laplacian Pyramid as a Compact Image Code," IEEE Transactions on
  Communications, 1983.
- J. Janesick, _Photon Transfer_, SPIE Press, 2007.

## Topics this project visits

**Image processing**

- Raw Bayer data: black level, white level, the four color planes, demosaicing
- Clip detection, including a sensor whose green reads lower when it saturates harder
- Image registration: cross-correlation, phase correlation, sub-pixel peaks, chained shifts,
  rotation from quadrant shifts, Fourier (all-pass) vs. bilinear resampling
- Merging exposures into a linear radiance map; the HDR file format
- White balance and camera-to-sRGB color matrices; the sRGB transfer curve
- Global tone mapping (Reinhard) and its local-contrast slope
- Gaussian and Laplacian pyramids, and blending band by band
- Exposure fusion (Mertens) and its weights: contrast, saturation, well-exposedness
- Local tone mapping from virtual exposures
- Halos, ghosting and seams: how blending can draw things that aren't there

**Statistics and measurement**

- Photon transfer: conversion gain, read noise, shot noise, and noise propagation
- Inverse-variance weighting, and what it does to a mean's variance
- Signal-to-noise ratio and dynamic range in stops and decibels
- Chi (normalized residual) maps for spotting disagreement
- Bootstrap intervals, including tile (block) bootstrap for spatially correlated data
- Monte Carlo propagation of calibration uncertainty
- Half-split (even/odd) estimates of a reference's own noise
- Control measurements, and selection bias (choosing blocks on the same noise you measure)
- Weighted line fits for linearity, with intercepts as a black-level check
- Repeated timing with a discarded warm-up, mean ± sd

**Photography**

- Bracketing by shutter speed, not ISO (ISO scales signal and noise together)
- Exposure value and stops; why shutter speed is the variable that adds range
- Tripods, touch-induced camera movement, and locking focus and exposure
- Shooting a many-frame tripod reference, and keeping a capture log
- Raw (DNG) vs. processed output; what Lightroom writes into a DNG and what it doesn't change

**Physics**

- Light arrives as photons: Poisson (shot) noise grows as the square root of the signal
- Full-well capacity and saturation of a pixel
- Linearity of the sensor's response to light
- Parallax: why a moved camera can't be corrected with a single image transform
- Scene radiance vs. display brightness, and the limits of a display's range
