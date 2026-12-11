---
title: The pipeline, step by step
---

# The pipeline, step by step

From RAW frames to the unprocessed HDR: which frames, which pixels, how they are aligned and merged. Rendering the
final picture from the HDR is on the [composite page](composite.md). Scripts are in `scripts/`; every parameter below is
a constant at the top of the script and is copied into the JSON file written next to the result.

![The workflow on one page](images/07_workflow.png)

*The workflow on one page.*

<div class="toc" markdown="1">
[1. Frame selection](#1-frame-selection) · [2. RAW decode](#2-raw-decode-linear-and-unclipped) ·
[3. Which pixels may be used](#3-which-pixels-may-be-used) · [4. Alignment on the sun](#4-alignment-on-the-sun) ·
[5. The moon moves](#5-the-moon-moves-measured-and-taken-out) · [6. Sensor dust](#6-sensor-dust) · [7. HDR merge](#7-hdr-merge) ·
[8. Commands](#8-commands)
</div>

## 1. Frame selection

`analyze_sharpness.py`, `classify_and_plot.py`

The tripod was touched twice: when the solar filter came off just after second contact, and again around the third
bracket and third contact. A shaken frame is a doubled or smeared copy of the sun; mixed into an HDR it blurs everything.

**Method A, limb width (totality frames).** The moon's limb is a sharp step. In 72 directions the 10–90 % rise distance
$$w(\theta)$$ of the radial profile is measured, and a motion blur of length $$L$$ in direction $$\varphi$$ is fitted:

$$ w(\theta)^2 = w_0^2 + \big(L\cos(\theta-\varphi)\big)^2 $$

Only sectors with contrast above 25× the noise inside the moon are used, and outliers beyond 3·MAD are dropped
(prominences make the limb look wider). Sharp 1/15 s frames give $$L$$ = 1.5–3.2 px.

**Method B, 1:1 side by side (all frames).** Frames of the same exposure are cropped at the same position relative to the
moon track and compared by eye. At third contact this is the only usable method: the glare widens the limb and method A
returns false values of 16–34 px.

| Frame | Exposure | Blur L | Decision |
|---|---|---|---|
| 08728 | 6 s | 18 px | shaken (filter removed during the exposure), left out |
| 08766 | 4 s | 18 px | shaken, left out |
| 08767 | 1/15 s | 6.7 px | shaken, left out |
| 08769 | 1/4 s | 9.0 px | shaken, left out |
| 08771 | 1 s | 4.4 px | slightly soft, kept at weight 0.5 |
| 08774, 08775 | 1/60 s | — | camera bumped at third contact (double image, diagonal smear), left out of the HDR |
| all others | | ≤ 3.8 px | sharp |

In the third bracket the long exposures are blurred while the short ones of the same seconds (08768, 08770, 08772) are
sharp: the camera vibrated for a few seconds and the short exposures froze it.

## 2. RAW decode, linear and unclipped

`hdr_lib.py` · `decode_linear()`

- rawpy (LibRaw) with no gamma, no auto-brightness and no highlight clipping. Black level 512, white level 16383; the
  result is divided by (16383 − 512)/16383 so that **1.0 = sensor saturation**.
- Camera white balance (the camera was set to Manual = Daylight) and the camera colour matrix applied in float, without
  clipping. A standard conversion clips the red channel at about 40 % here, because the corona is so orange.
- Output: linear ProPhoto RGB (D50), float32, with an embedded linear ICC profile.
- Hot pixels in long exposures repaired from their neighbours.
- Check: output proportional to the RAW values. Decoding on a second computer gave bit-identical moon fits.

## 3. Which pixels may be used

`hdr_lib.saturation_weight()`

A pixel near saturation is not linear any more and must not enter the HDR. The weight is computed from the **raw Bayer
data**: the maximum of the 5×5 sensor neighbourhood (everything the demosaic touches) is compared with full well:

| Neighbourhood maximum | Weight |
|---|---|
| ≤ 80 % of full well | 1 |
| 80–92 % | smooth step |
| ≥ 92 % | 0 |

Is 80–92 % safe? Neighbouring exposures of HDR02 were compared pixel by pixel (long-exposure S/t over short-exposure
S/t), binned by how full the long exposure is:

| Long exposure, fraction of full well | 1/4 s → 1 s | 1 s → 4 s |
|---|---|---|
| 0.10–0.20 | 0.9997 | 1.0003 |
| 0.50–0.60 | 1.0012 | 1.0013 |
| 0.75–0.80 | 1.0020 | 1.0024 |
| 0.85–0.90 | 1.0023 | 1.0028 |
| 0.90–0.95 | 1.0026 | 1.0022 |
| > 0.95 | — | 0.66 (saturated) |

The sensor is linear within 0.3 % up to 95 % of full well, so everything that is used is linear.

## 4. Alignment on the sun

`align.py` → `05_aligned/alignment.json`

The obvious approach, fitting the moon's circle in every frame, fails: the moon moves over the sun, and the fitted
circle has a bias that depends on exposure (1–3.5 px between exposures; at 1/1000 s the limb cannot be fitted at all).
So the frames are aligned on the **sun's own structure**, the corona and the prominences.

**Registration image.** Log radiance $$\ln(S/t)$$ minus a masked 12 px Gaussian (a high-pass), so that frames of very
different exposure look alike. Mask: unsaturated, more than 5σ above the noise, between 1.06 and 3.2 R.

**Pairs.** Each frame is matched by Lucas–Kanade (translation) with the next frame of the same exposure, the first frame
of that exposure, and the closest frame (within 10 s) of every exposure at most 6 stops away; 8–12-stop pairs share no
unsaturated signal. Same-exposure pairs more than 10 s apart are used only for ≥ 1/60 s and with the mask starting at
1.25 R: over 40 s the innermost corona, cut by the moving limb, partly moves with the moon.

**Global solve.** Positions $$S_i$$ with $$S_b - S_a = d_{ab}$$ for all pairs, least squares with Cauchy weights
(scale $$\max(0.15\,\text{px},\,1.4826\cdot\text{MAD})$$), one frame fixed.

| | Totality | HDR05 | HDR06 | HDR07 |
|---|---|---|---|---|
| Pairs | 87 | 8 | 6 | 5 |
| Weighted rms | **0.100 px** | 0.113 px | 0.126 px | 0.064 px |

Within each bracket all frames agree to < 0.5 px; the camera drifted 0–0.8 px between the 26 frames at 1/15 s, and jumped
about 6 px in the third bracket.

**Third contact.** The diamond ring's glare changes from frame to frame and ruins whole-corona registration (pairs
disagree by 20 px). The sharp structure in the **limb annulus 0.97–1.4 R** (limb, prominences, chromosphere, beads) is
not affected: high-passed at 6 px it gives NCC 0.66–0.88. Within 2 s the moon moves less than 0.5 px, so this
structure moves rigidly with the sun. Frames whose whole limb is saturated (08780, 08787, 08790, 08792) are registered on
the smooth outer glare with a gain term, about 1 px accurate; they are later left out of the merge.

## 5. The moon moves: measured and taken out

The moon-limb fits (only those with rms ≤ 3 px and R within 3 px of the median, 37 of 42) are modelled as

$$ \mathbf{m}_i - \mathbf{S}_i = \mathbf{M}_0 + \mathbf{b}_{\text{exposure}} + \mathbf{v}\,(t_i - t_\text{ref}) $$

with one bias $$\mathbf{b}$$ per exposure (zero for 1/15 s). Result:
**v = (0.051, −0.163) ± 0.005 px/s, \|v\| = 0.170 px/s = 0.36″/s**, model rms 0.30 px. Over the 63 s of HDR01 the moon
moves about 11 px. The merge uses the model position $$\mathbf{M}_0 + \mathbf{v}(t - t_\text{ref})$$ of every frame.

![The moon at the start and the end of totality](images/05_moon_start_vs_end.jpg)

*Aligned on the sun: the moon at the start and at the end of totality, ×4 close-ups at the leading and trailing limb.
The dashed line is the limb at the start. Sensor-fixed patterns (dust, fixed-pattern noise) are divided out, otherwise
they jump with the camera drift.*

## 6. Sensor dust

`dust_flat.py` → `05_aligned/dust_flat_*.tif`

Comparing two aligned frames tile by tile, the background texture was shifted by exactly the difference of the two
frames' **camera drift**: it belongs to the sensor, not to the sky. Dust shadows: round, 25–45 px, 1–9 % deep. Aligned on
the sun, each frame has its dust somewhere else, and the stack shows smeared, doubled spots.

1. **Detect** in sensor coordinates, from all frames with a bright smooth background: log ratio to a masked 40 px local
   background, photon-weighted mean, 3 px smoothing. Darker than 0.6 %, ≥ 150 px, round, more than 2.2 R from the sun
   and 40 px from the edge → 40 dust shadows, grown by 12 px.
2. **Measure** the flat $$F$$ (1 = no dust) inside those regions against a background interpolated across them;
   neutral (the same $$F$$ for R, G, B: a dust shadow is geometric).
3. **Two flats.** At third contact the background is light scattered inside the lens, arriving from other directions, so
   the same dust casts its shadow 2–5 px elsewhere. One flat from long totality frames, one from third-contact frames.
4. **Apply** in the merge: each frame is divided by the flat shifted to its own sensor position.

Check: contrast at the 40 dust positions 1–9 % before, **0.1 % median, 0.33 % worst** after (the noise level).

## 7. HDR merge

`hdr_merge.py` → `06_HDR_output/<group>/<group>_A_linear_32f.tif`

Per pixel and colour channel, the exposure-time weighted estimate (maximum likelihood under photon noise):

$$ R = \frac{\sum_i f_i\,m_i\,S_i}{\sum_i f_i\,m_i\,t_i} $$

$$S_i$$ aligned linear signal, $$t_i$$ exposure time, $$m_i$$ saturation weight (§3), $$f_i$$ frame weight (0.5
for 08771). Long exposures dominate where they are unsaturated; where they saturate their weight is 0. Unit: saturation
per second. Nothing is clipped.

**The moon.** Each frame contributes to the corona only outside **its own** moon (model position, radius + 2.5 px), with
a smoothstep ramp over the next 4 px. Without the ramp, frames joined in steps as the moon moved, and the base of the
HDR01 prominence showed horizontal streaks (brightness dropping 20–25 % exactly where the frame count jumped). The moon
disk itself is merged from frames shifted onto the moon, so earthshine is not smeared.

**Limb fallback.** Just outside the reference moon some pixels have no unsaturated sample outside every frame's own
moon. They take the larger of two lower bounds: the merge with zero margin, and the shortest frame that is more than
2.5 px from its own limb (saturated there, so a lower bound).

**Third contact.** Frames registered only through the glare (about 1 px) are left out: their saturation boundary left
ring-shaped seams. The 1/4 s frames 08778 and 08785 are left out too: they contain a lens ghost of the crescent, which
became a "second circle" in the HDR. Pixels saturated in every frame (the photosphere) carry no information and are
marked in `<group>_clipped_all_frames.png`.

| Group | Frames | Sky level s | Brightest | Dynamic range |
|---|---|---|---|---|
| HDR01 | 42 | 0.0131 | 26.2 | 11.0 stops |
| HDR02 | 7 | 0.0117 | 29.5 | 11.3 stops |
| HDR03 | 6 | 0.0125 | 27.1 | 11.1 stops |
| HDR08 | 5 | 0.0153 | 20.5 | 10.4 stops |

Outputs: **A**, linear 32-bit; **B**, one global hue-preserving asinh stretch, 16-bit, for a first look.

## 8. Commands

```
python scripts/align.py            # about 12 min, writes about 22 GB of aligned frames
python scripts/dust_flat.py
python scripts/hdr_merge.py [group ...]
```

Next: [rendering the composite](composite.md).
