---
title: Eclipse 2026 — corona, prominences and diamond ring
---

<div class="hero">
<div class="eyebrow">Total solar eclipse · 12 August 2026 · northern Spain</div>
<h1>Ninety seconds of totality, twelve stops of light</h1>
<p class="intro">One camera, a 500 mm lens and a fixed tripod. Brackets from 1/1000 s to 4 s, merged into 32-bit HDR images of the corona, the prominences and the diamond ring, in Python from RAW frames, with fixed parameters.</p>
<p class="meta">Sony A7C II + 150–500 mm at 500 mm · ISO 100 · 14-bit RAW · code written with an AI coding agent</p>
<div class="hero-stats">
<div class="hero-stat"><b>42</b><span>sharp totality frames in the main HDR</span></div>
<div class="hero-stat"><b>12 <small>stops</small></b><span>exposure range, 1/1000 s – 4 s</span></div>
<div class="hero-stat"><b>0.10 <small>px</small></b><span>alignment error (weighted rms)</span></div>
<div class="hero-stat"><b>0.17 <small>px/s</small></b><span>moon motion over the sun, measured</span></div>
<div class="hero-stat"><b>40</b><span>sensor dust shadows removed</span></div>
<div class="hero-stat"><b>0</b><span>hand-painted masks or retouching</span></div>
</div>
</div>

On 12 August 2026 the moon covered the sun for about a minute and a half over northern Spain, with the sun only 9° above
the horizon. A single camera on a fixed tripod recorded the second contact, the whole of totality in exposure brackets
from 1/1000 s to 4 s, and the diamond ring at third contact. This site documents how those RAW frames became seven
32-bit HDR images. Every frame is decoded linearly without clipping, aligned on the sun to about a tenth of a pixel
while the moon's own motion (0.17 px/s) is measured and taken out, cleaned of the camera's dust shadows, and merged per
pixel from the exposures that are not near saturation. The corona, the prominences and the moon are then rendered
separately, each with its own tone curve, and joined with masks computed from the data. No step was retouched by hand;
every parameter is a constant in the code and is written to a JSON file next to each result.

![Totality, HDR of 42 frames](images/01_totality.jpg)

*Totality: HDR of 42 frames over 63 s, 1/1000 s to 4 s. Corona streamers, red prominences, and the dark moon with its
faint earthshine.*

<div class="toc" markdown="1">
Contents of this page: [1. Camera and frames](#1-camera-and-frames) · [2. The seven HDR images](#2-the-seven-hdr-images) ·
[3. The pipeline at a glance](#3-the-pipeline-at-a-glance) · [4. Parameters](#4-parameters) ·
[5. How each claim was checked](#5-how-each-claim-was-checked) · [6. What kind of picture this is](#6-what-kind-of-picture-this-is) ·
[7. Detailed pages and code](#7-detailed-pages-and-code)
</div>

## 1. Camera and frames

| | |
|---|---|
| Camera | **Sony A7C II**, 14-bit uncompressed RAW |
| Lens | Tamron 150–500 mm F5–6.7 (A057) at **500 mm** |
| ISO | 100 |
| Mount | fixed tripod, no tracking |
| Pixel scale | 2.11 arcsec per pixel, about 1500 km on the sun; the moon is 895 px across |
| Frames that day | 525 RAW |
| Frames used here | 87 (08710–08796), from the thin crescent before second contact to just after third contact |
| Second contact | between 19:28:33.1 and 19:28:39.1 (camera clock, UTC+1) |
| Third contact | between 19:30:15.2 and 19:30:24.7 |
| Totality | about 92–111 s (limited by the gaps between frames) |
| Sun altitude | 9.0°, air mass about 6 |

Exposure times were cycled through seven steps: 1/1000, 1/250, 1/60, 1/15, 1/4, 1 and 4 s. Four frames were shaken and
left out (08728 when the filter came off, 08766, 08767, 08769); 08771 is slightly soft and gets half weight.

## 2. The seven HDR images

![The seven HDR images](images/08_all_hdr_images.jpg)

*Top: totality (HDR01 all frames, HDR02, HDR03, HDR08 single brackets). Bottom: third contact, about 2 s each.*

| Image | Frames | Time (camera clock) | Exposures | What it shows | Dynamic range |
|---|---|---|---|---|---|
| HDR01 | 42 | 19:29:06 – 19:30:09 | 1/1000 – 4 s | all sharp totality frames: smoothest and most extended corona | 11.0 stops |
| HDR02 | 7 | 19:29:29 – 19:29:33 | 1/1000 – 4 s | first bracket: **the cleanest prominences** | 11.3 stops |
| HDR03 | 6 | 19:29:48 – 19:29:50 | 1/1000 – 1 s | second bracket | 11.1 stops |
| HDR08 | 5 | 19:30:05 – 19:30:09 | 1/1000 – 4 s | third bracket: chromosphere appearing at third contact | 10.4 stops |
| HDR05 | 4 | 19:30:27 – 19:30:29 | 1/1000 – 1/15 s | Baily's beads, beginning of the diamond ring | 12.2 stops |
| HDR06 | 3 | 19:30:34 – 19:30:35 | 1/250 – 1/15 s | diamond ring, long pink chromosphere arc | 8.7 stops |
| HDR07 | 4 | 19:30:36 – 19:30:39 | 1/1000 – 1/15 s | latest diamond ring, strongest glare | 10.4 stops |

Dynamic range = brightest unsaturated radiance over the sky level, in stops. One extra picture, the diamond ring
from the single frame 08775 (1/60 s, 19:30:24.8), is described on the [third-contact page](contact.md).

## 3. The pipeline at a glance

Each step is described in detail, with its settings and checks, on the page linked in the last column.

| # | Step | Method | Check | Detail |
|---|---|---|---|---|
| 1 | Frame selection | motion-blur length from the width of the moon's limb in 72 directions; 1:1 side-by-side for the glare-dominated frames | blur ≤ 3.8 px kept | [pipeline §1](pipeline.md#1-frame-selection) |
| 2 | RAW decode | black level, white level, camera white balance and colour matrix in float; linear ProPhoto RGB; no clipping | output proportional to RAW | [§2](pipeline.md#2-raw-decode-linear-and-unclipped) |
| 3 | Saturation weight | from the raw Bayer data: weight 1 below 80 % of full well, 0 above 92 % | sensor linear within 0.3 % up to 95 % | [§3](pipeline.md#3-which-pixels-may-be-used) |
| 4 | Alignment, totality | high-passed log radiance 1.06–3.2 R, Lucas–Kanade translation for 87 frame pairs, global least squares with Cauchy weights | 0.100 px weighted rms | [§4](pipeline.md#4-alignment-on-the-sun) |
| 5 | Moon motion | moon-limb circle fits vs time, one bias per exposure | v = 0.170 px/s, rms 0.30 px | [§5](pipeline.md#5-the-moon-moves-measured-and-taken-out) |
| 6 | Alignment, third contact | limb annulus 0.97–1.4 R high-passed, where glare cannot reach | 0.06–0.13 px rms | [§4](pipeline.md#4-alignment-on-the-sun) |
| 7 | Dust flat | 40 dust shadows measured from the eclipse frames, divided out at each frame's own sensor position | 1–9 % → 0.1 % | [§6](pipeline.md#6-sensor-dust) |
| 8 | HDR merge | per pixel and channel Σ S / Σ t over unsaturated frames; each frame's own moon excluded with a 4 px ramp | no seams at the limb | [§7](pipeline.md#7-hdr-merge) |
| 9 | Corona | 35 % of the radial fall-off kept, structure ×1.5 at 1.5–36 px | — | [composite §2](composite.md#2-corona) |
| 10 | Prominences | mask from colour (ln R/G) and brightness; own tone range; knots and threads ×2.3 | mask = data, no painting | [composite §3](composite.md#3-prominences) |
| 11 | Moon | black point = sky in front of the moon; earthshine texture kept | texture repeats in independent brackets (r = 0.87) | [composite §4](composite.md#4-the-moon-and-the-black-point) |
| 12 | Limb | no detail filters within a few px of the edge; lens colour fringe replaced | 72 directions: 21 → 0 double edges | [composite §5](composite.md#5-the-limb) |
| 13 | Colour | white balance strength 0.95 between camera colour and a neutral K-corona | gains agree across groups | [composite §6](composite.md#6-colour) |
| 14 | Third contact | crescent and beads from the group's shortest frame under one smooth curve | glare profiles: 32 → 5 reversals | [third contact](contact.md) |

## 4. Parameters

### 4.1 Measured from the frames

| Quantity | Value |
|---|---|
| Moon radius | 447.5 px (fixed for third-contact fits) |
| Moon motion relative to the sun | (0.051, −0.163) ± 0.005 px/s, \|v\| = 0.170 px/s = 0.36″/s |
| Camera drift during totality | about 10 px on the sensor; 6 px jump between two frames at third contact |
| Sensor linearity | long/short ratio 0.9997–1.0028 up to 95 % of full well |
| Shutter | 1/60 s frames about 5 % darker than nominal relative to 1/15 s |
| Dust shadows | 40, 25–45 px across, 1–9 % deep |
| Corona colour (camera white balance) | inner corona R:G:B = 2.19 : 1 : 0.30, orange: sunlight through about 6 air masses |
| Prominence colour | R:G:B ≈ 1 : 0.06–0.16 : 0.06, H-alpha red in every frame |

### 4.2 Processing parameters

| Step | Parameter | Value |
|---|---|---|
| Saturation weight | ramp (fraction of full well) | 1 below 0.80, 0 above 0.92, from the 5×5 raw neighbourhood |
| Alignment (totality) | high-pass; mask; pairs | 12 px Gaussian on log radiance; unsaturated, > 5σ, 1.06–3.2 R; ≤ 6 stops apart, ≤ 10 s |
| Alignment (third contact) | annulus; high-pass; pair rejection | 0.97–1.4 R; 6 px; NCC < 0.3 |
| Global solve | robust weights | Cauchy IRLS, scale max(0.15 px, 1.4826·MAD) |
| Moon exclusion in the merge | margin; ramp | R + 2.5 px; smoothstep over 4 px |
| Dust detection | threshold; size; zone | darker than 0.6 %; ≥ 150 px; > 2.2 R from the sun |
| Corona | radial fall-off kept; structure gain; bands | 35 %; 1.5; 1.5 / 4 / 12 / 36 px with gains 0.25 / 1 / 1 / 0.5 |
| Prominence mask | colour; brightness; zone | ln(R/G) 0.60 → 0.90; 2 → 3 × inner corona; 0.995–1.3 R |
| Prominences | large-scale compression; mid detail; fine detail | 40 % above 5 px; ×2.3; +1 at 1 px |
| Brightness | darks and mid-tones; highlights | ×2 via g(x) = 1 − (1 − x)²; rolled off, never clipped |
| Moon | brightness of the data-derived base | ×1.4 |
| Colour | white-balance strength | 0.95 (0 = camera, 1 = white inner corona) |
| Third-contact crescent | zone; luminance blend | 260 px around the saturated crescent; Y 6 → 40 (saturation/s) |

## 5. How each claim was checked

| What is claimed | How it was checked |
|---|---|
| Frames are aligned on the sun | global solve 0.100 px weighted rms, median residual 0.067 px; within each bracket all frames agree to < 0.5 px |
| The moon is not smeared | the moon moves 11 px during HDR01; every frame's own moon is excluded; the limb is a single sharp edge at 1:1 |
| Only linear data is used | ratio of neighbouring exposures stays within 0.3 % up to 95 % of full well; weights reach 0 at 92 % |
| Dust is gone | contrast at the 40 dust positions: 1–9 % before, 0.1 % median (max 0.33 %) after, at the noise level |
| The earthshine texture is real | the same pattern in brackets with no frame in common: r = 0.87 (HDR02–HDR03), 0.53, 0.67 |
| No double edge at the limb | radial profiles in 72 directions, counting dips > 0.03: HDR01 21 → 0, HDR05 17 → 0 |
| The crescent glare is smooth | 49 radial profiles around the crescent, counting outward rises > 0.03: 21 / 29 / 32 → 2 / 3 / 5 |
| The prominences are red in the data | single frames, the HDR and a standard LibRaw development all give R:G:B ≈ 1 : 0.06–0.16 : 0.06 |

## 6. What kind of picture this is

- Each HDR image combines frames taken within 2–6 s (63 s for HDR01). The sun is the reference; the moon is drawn where
  it was at the middle of each group.
- Corona, prominences and moon have separate tone curves. Brightness relations *between* these parts are a display
  choice; *within* each part the order of brightness is the data's.
- The colour is a choice between the camera's record (an orange corona, because the sun was 9° above the horizon) and a
  neutral corona as seen above the atmosphere. The final images use 0.95 of the way to neutral.
- Where every frame is saturated (the photosphere in the diamond ring) there is no information; it is shown white.
- Not verified: the absolute colour against a calibrated reference; detail finer than about 2–3″ (lens and seeing).
- The processing code was written with an AI coding agent and checked on 100 % crops; the photographs and the choices
  of what to show are the author's.

## 7. Detailed pages and code

| Page | What it covers |
|---|---|
| **[The pipeline, step by step](pipeline.md)** | frame selection, RAW decode, saturation, alignment, moon motion, dust, HDR merge |
| **[Rendering the composite](composite.md)** | corona, prominences, moon, limb, colour, brightness, and how the layers are joined |
| **[Third contact and the diamond ring](contact.md)** | Baily's beads, the crescent from one frame, the single frame 08775 |
| [Summary in numbers](summary.md) | the tables of sections 1–2 on one page |

Code: [github.com/Wang-Zhiping/solar-eclipse-2026-processing](https://github.com/Wang-Zhiping/solar-eclipse-2026-processing).
The repository holds code and small illustrations only, no raw data.

For AI agents: [AGENTS.md](https://github.com/Wang-Zhiping/solar-eclipse-2026-processing/blob/main/AGENTS.md) — how to apply this pipeline to another eclipse.
