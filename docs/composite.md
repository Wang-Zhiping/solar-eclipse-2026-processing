---
title: Rendering the composite
---

# Rendering the composite

The HDR (see [the pipeline](pipeline.md)) holds 10–12 stops of linear radiance. No single tone curve shows the
faint outer corona, the bright inner corona, the prominences and the dark moon at once. So the three parts are rendered
**separately**, each with its own curve, and joined with masks computed from the data. Script: `hdr_composite.py`;
every parameter is a constant at the top and is written to `<group>_composite_wb095.json`.

![Unprocessed HDR vs final composite](images/09_hdr_vs_composite.jpg)

*HDR02. Left: the HDR with one global curve and the camera's colour. Right: the final composite.*

<div class="toc" markdown="1">
[1. Why separate parts](#1-why-separate-parts) · [2. Corona](#2-corona) · [3. Prominences](#3-prominences) ·
[4. The moon and the black point](#4-the-moon-and-the-black-point) · [5. The limb](#5-the-limb) · [6. Colour](#6-colour) ·
[7. Brightness](#7-brightness) · [8. Commands and outputs](#8-commands-and-outputs)
</div>

## 1. Why separate parts

![Layers](images/06_layers.jpg)

*The separate renders of HDR02 as grey tone values: corona, prominences (×4), moon (brightened), and the joined result.*

All work is done on luminance $$Y$$; the colour is carried by the linear chromaticity of the HDR, so hue is never
invented. Each part produces a tone value $$D\in[0,1)$$; the masks decide which part is shown where.

## 2. Corona

- Log luminance $$l = \operatorname{asinh}(Y/2s_0)$$, $$s_0$$ = noise level (smooth through zero, never clipped).
- Radial profile $$\mu(r)$$: median over 2160 angles at every radius around the moon centre, smoothed separately
  inside and outside the limb.
- **Radial fall-off:** only 35 % of the average fall-off $$\mu(r)$$ is kept (`ENV_GAMMA`), so the corona still fades outward.
- **Structure:** difference-of-Gaussian bands at 1.5 / 4 / 12 / 36 px with gains 0.25 / 1 / 1 / 0.5, then ×1.5;
  the largest scales (streamers and coronal holes) kept at 60 %, otherwise coronal holes go black. The Gaussians are
  masked and computed separately inside and outside the moon, otherwise the limb rings.
- **Curve:** $$D = \tanh(1.5\,u)$$, $$u$$ normalised to the 99.9th percentile at 1.03–1.3 R. $$\tanh$$ never
  reaches 1, so nothing clips.

## 3. Prominences

![Prominence, HDR02](images/03_prominence.jpg)

*The largest prominence, HDR02 (first bracket, 7 frames within 6 s).*

**Mask from the data.** In HDR01 the corona has ln(R/G) = 0.32–0.38 and the prominences and chromosphere 1.05–1.46; the
two are well separated. Mask = smooth step of ln(R/G) from 0.60 to 0.90 × smooth step of brightness from 2 to 3× the inner
corona, only at 0.995–1.3 R, grown 2 px and feathered 1.5 px. Nothing is painted by hand.

**Own tone range.** The largest prominence is only about 90 × 32 px. Joined as max(corona, prominence), the bright inner
corona became its floor and it looked like a flat red blob. Now, inside the mask:

- the range starts at the 5th percentile inside the mask ($$D$$ = 0.45);
- the overall shape above 5 px is compressed to 40 %, everything finer is kept ×2.3, plus 1 at the 1 px scale;
- the prominence **replaces** the corona inside the mask, and the ×2 highlight roll-off of §7 is not applied there.

Knots, threads and dark gaps appear, matching the structure in the raw red channel. Resolution is limited to about
2–3″ (lens and seeing): the fine filaments of telescope pictures are not in this data.

**Which group.** HDR02 (6 s) has the cleanest prominences. HDR01 spans 63 s: the 1/15 s frames are saturated in the
prominence core, so only short exposures spread over the minute fill it, while the moon covers more of it; the
"early" and "late" data meet along the square edges of the saturated areas and leave faint straight streaks.

## 4. The moon and the black point

- **Black point.** Inside the moon the measured luminance equals the sky 3 R away (Y ≈ 0.0143 in HDR01): it is the
  sky **in front of** the moon (air and lens scatter), not the moon. The black point is set there: sky and moon go black.
  At third contact the moon is full of glare (15–300× brighter), so the black point comes from the sky at 4.5–5.5 R.
- **Earthshine.** After removing the radial profile and a quadratic surface (scatter gradient), a large pattern
  remains inside the moon. Brackets with no frame in common show the same pattern: correlation 0.87 (HDR02–HDR03), 0.53,
  0.67. It is the lunar maria lit by the Earth, not noise. It is kept, smoothed 6 px, at ±90 % of the base level.
- **Base level from the data:** the corona curve evaluated inside the moon gives $$D$$ ≈ 0.023, then ×1.4 (display).

## 5. The limb

In a 1:1 crop the limb looked doubled: a bright line at R and an almost black line at R + 1 px. The HDR itself rises
monotonically there (one edge). The cause was the detail bands overshooting on the steep step.

- Within R − 2 … R + 5 px (6 px transition) **no spatial filter**: a curve monotonic in the data, joining the outside
  rendering at R + 5 px and never below the sky black point.
- The prominence mask is carried down to the limb (it had stopped 15–45 % short, so a brighter corona line showed below
  the prominences).
- Within 3 px of the limb the colour is the local corona colour: the blue-left / yellow-right fringe is the lens's lateral
  colour; prominences keep their own colour.

Check: radial profiles in 72 directions from R − 1 to R + 10 px, counting places where brightness drops by more than 0.03
and rises again:

| Group | Before | After | In the HDR data itself |
|---|---|---|---|
| HDR01 | 21 | **0** | 6 |
| HDR02 | 23 | 3 (≤ 0.045) | 1 |
| HDR03 | — | 3 (≤ 0.034) | 1 |
| HDR08 | — | 5 (≤ 0.06) | 6 |
| HDR05 | 17 | **0** | 4 |
| HDR07 | — | **0** | 3 |

## 6. Colour

**The camera saw an orange corona.** White balance was set to Daylight. The inner corona comes out at linear
R:G:B = 2.19 : 1 : 0.30, the same with a standard LibRaw development. The reason: the sun was 9.0° above the horizon, its
light crossed about 6 air masses, and the corona (the K-corona is sunlight scattered by electrons) was lit by that
reddened sunlight, like a sunset. That is the true record from the ground.

**A neutral corona.** Electron scattering does not depend on wavelength, so above the atmosphere the K-corona has the
colour of sunlight. Setting the inner corona (1.1–1.5 R, prominences excluded) to white gives, independently for every
group, the gains (sRGB linear) 0.550, 1.200, 3.93–4.05 (totality) and 0.549, 1.200, 4.23–4.33 (third contact). They
agree, so this is a stable correction, not a per-image adjustment.

**The final images use strength 0.95:** gains raised to the power 0.95, i.e. 95 % of the way from the camera colour to
white. Prominences: red in the camera colour (R:G:B ≈ 1 : 0.06 : 0.06 in single frames, the HDR and LibRaw alike); the
blue gain also lifts H-alpha's leak into the blue channel, so they turn pink-magenta.

**Hue is never changed by the tone curve.** Chromaticity is first brought into the sRGB gamut by mixing towards the grey
of the same luminance (no negative channels), then $$D$$ drives the **brightest channel**. Pixels saturated in every
frame (the photosphere) have no colour information and are white.

## 7. Brightness

$$x = D^{1.8}$$ is replaced by $$g(x) = 1-(1-x)^2$$: darks and mid-tones exactly ×2 (slope 2 at 0), the top stays at 1,
monotonic and smooth, nothing clipped. Prominences are exempt (§3).

## 8. Commands and outputs

```
python scripts/hdr_process.py [group ...]                    # processed version + 12 filter layers
python scripts/hdr_composite.py --strength=0.95 [group ...]  # final composite
python scripts/make_view_srgb.py [group ...]                 # sRGB previews
```

- `composite_wb095/<group>_CS095_32f.tif`: linear ProPhoto, 32-bit, display-referred (0 = black, 1 = white), all values in 0..1.
- `composite_wb095/<group>_CS095_16bit.tif`: ProPhoto gamma 1.8.
- `composite/<group>_part_corona|part_prominence|part_moon_16bit.tif` and `mask_prominence|mask_moon`: the parts and
  masks, for re-blending in Photoshop.
- `processed/` and `layers/`: radial-gradient-compressed version and every filter as a layer (log luminance, radial
  profile, RGC, NRGF, four detail bands, Larson–Sekanina 2° / 5° / 10°, moon mask).

Next: [third contact and the diamond ring](contact.md).
