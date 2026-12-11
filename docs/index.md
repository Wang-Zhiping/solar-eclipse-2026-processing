---
title: Eclipse 2026 — corona, prominences and diamond ring
---

<div class="hero">
<div class="eyebrow">Total solar eclipse · 12 August 2026 · northern Spain</div>
<h1>Ninety seconds of totality, twelve stops of light</h1>
<p class="intro">One camera, a 500 mm lens and a fixed tripod. 42 frames from 1/1000 s to 4 s, merged into one 32-bit HDR image of the corona, the prominences and the moon, in Python from RAW frames, with fixed parameters.</p>
<p class="meta">Sony A7C II + 150–500 mm at 500 mm · ISO 100 · 14-bit RAW · code written with an AI coding agent</p>
<div class="hero-stats">
<div class="hero-stat"><b>42</b><span>frames in one HDR</span></div>
<div class="hero-stat"><b>63 <small>s</small></b><span>of totality covered</span></div>
<div class="hero-stat"><b>12 <small>stops</small></b><span>exposure range, 1/1000 s – 4 s</span></div>
<div class="hero-stat"><b>0.10 <small>px</small></b><span>alignment error (weighted rms)</span></div>
<div class="hero-stat"><b>40</b><span>sensor dust shadows removed</span></div>
<div class="hero-stat"><b>0</b><span>hand-painted masks or retouching</span></div>
</div>
</div>

![Totality, HDR of 42 frames](images/01_totality.jpg)

*Totality: one HDR of 42 frames taken over 63 s, 1/1000 s to 4 s. Corona streamers, red prominences, and the dark moon
with its faint earthshine.*

<div class="toc" markdown="1">
Contents: [1. One HDR, 42 frames](#1-one-hdr-42-frames) · [2. How each part was processed](#2-how-each-part-was-processed) ·
[3. What kind of picture this is](#3-what-kind-of-picture-this-is) · [4. More detail and code](#4-more-detail-and-code)
</div>

## 1. One HDR, 42 frames

From the brightest prominence to the faintest outer corona the light spans about 11 stops, a factor of two thousand. No single exposure holds all of it, so the camera cycled through seven exposure times during totality. The main
picture, **HDR01**, uses every sharp totality frame: **42 frames from 19:29:06 to 19:30:09** (camera clock), 63 seconds.

| Exposure | Frames | What it contributes |
|---|---|---|
| 1/1000 s | 3 | prominence cores and the innermost corona, where everything longer is saturated |
| 1/250 s | 3 | inner corona |
| 1/60 s | 3 | inner corona |
| 1/15 s | **26** | the middle corona; 26 frames, so this zone has the least noise |
| 1/4 s | 2 | middle to outer corona |
| 1 s | 3 | outer corona (08771 slightly soft, half weight) |
| 4 s | 2 | the faintest outer streamers |
| **Total** | **42** | **11.0 stops** of dynamic range in the result |

Four frames were shaken by touching the tripod and left out (08766, 08767, 08769, and 08728 when the filter came off).
Six smaller HDR images (single brackets of a few seconds, and three of the diamond ring at third contact) were made the
same way; they are on the [numbers page](summary.md) and the [third-contact page](contact.md).

## 2. How each part was processed

**First, the 42 frames become one HDR** ([pipeline](pipeline.md)):

- **Linear decode.** Each RAW is decoded in float, without gamma and without clipping, so the value stays proportional to
  the light.
- **Only unsaturated pixels.** A pixel is used only where the sensor is below 80 % of full well (weight falls to 0 at
  92 %). Measured: the sensor is linear within 0.3 % up to 95 %.
- **Aligned on the sun, not the moon.** The moon moves over the sun (0.17 px per second, 11 px over the 63 s), so the
  frames are aligned on the corona and prominences: 0.10 px rms.
- **Dust removed.** 40 dust shadows on the sensor, measured from the eclipse frames themselves and divided out at each
  frame's own position.
- **Merged.** Per pixel, the sum of the signals over the sum of the exposure times, from the frames that are not
  saturated there. Each frame is used only outside its own moon, so the moving moon does not smear.

**Then each part of the picture gets its own treatment** ([composite](composite.md)), because no single curve shows the
faint outer corona, the bright prominences and the dark moon at once:

![HDR with one curve vs final](images/09_hdr_vs_composite.jpg)

*Left: the HDR with one global curve and the camera's colour. Right: the final picture.*

| Part | How it was processed |
|---|---|
| **Corona** | Most of the steep brightness drop from the limb outward is taken out (35 % kept, so it still fades), and the streamers and loops between 1.5 and 36 px are enhanced ×1.5. A smooth curve that never reaches white, so nothing clips. |
| **Prominences** | Found by their colour (much redder than the corona) and brightness: a mask computed from the data, nothing painted. Inside the mask they get their own tone range, so their knots and threads show instead of a flat red blob. |
| **Moon** | Set black at the brightness of the sky in front of it. The faint earthshine pattern is kept: it is real, because the same pattern appears in brackets that share no frame (correlation 0.87). |
| **Limb** | No sharpening within a few pixels of the moon's edge, otherwise it looks doubled; the lens's blue/yellow colour fringe is replaced by the local corona colour. |
| **Colour** | The camera saw an orange corona, because the sun was only 9° high and its light crossed about 6 air masses. The picture goes 95 % of the way to a neutral corona, as it would look above the atmosphere. |

![The separate layers](images/06_layers.jpg)

*The separate parts of one HDR, as grey tone values: corona, prominences, moon, and the joined result.*

## 3. What kind of picture this is

- 42 frames over 63 s, aligned on the sun; the moon is drawn at the middle time.
- Corona, prominences and moon have separate curves: the brightness *between* them is a display choice, the order of
  brightness *within* each is the data's.
- The colour is a choice between the camera's record (orange) and a neutral corona.
- The processing code was written with an AI coding agent and checked on 100 % crops; the photographs and the choices
  of what to show are the author's.

## 4. More detail and code

| Page | What it covers |
|---|---|
| [The pipeline, step by step](pipeline.md) | frame selection, decode, alignment, moon motion, dust, merge, with all numbers |
| [Rendering the composite](composite.md) | corona, prominences, moon, limb and colour in detail |
| [Third contact and the diamond ring](contact.md) | Baily's beads and the diamond ring |
| [Summary in numbers](summary.md) | camera, timeline, all seven HDR images |

Code: [github.com/Wang-Zhiping/solar-eclipse-2026-processing](https://github.com/Wang-Zhiping/solar-eclipse-2026-processing)
(code and small illustrations only, no raw data). For AI agents:
[AGENTS.md](https://github.com/Wang-Zhiping/solar-eclipse-2026-processing/blob/main/AGENTS.md).
