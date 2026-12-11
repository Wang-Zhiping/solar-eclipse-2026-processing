---
title: Third contact and the diamond ring
---

# Third contact and the diamond ring

At third contact the first sunlight comes through the valleys of the moon's limb (Baily's beads), then joins into a
thin, blinding crescent (the diamond ring). Within a second the brightest thing in the picture becomes more than a thousand times
brighter than the corona next to it, and it changes from frame to frame. This page shows what that means for an HDR,
and the three pictures made of it.

<div class="toc" markdown="1">
[1. The frames](#1-the-frames) · [2. Baily's beads in one frame](#2-bailys-beads-in-one-frame) ·
[3. The crescent from one frame](#3-the-crescent-from-one-frame) · [4. The diamond ring from frame 08775](#4-the-diamond-ring-from-frame-08775) ·
[5. Limits](#5-limits)
</div>

## 1. The frames

| Group | Frames used | Time (camera clock) | Left out, and why |
|---|---|---|---|
| — | 08774, 08775 | 19:30:24 | camera bumped (double image, diagonal smear); 08775 is used alone in §4 |
| HDR05 | 08776, 08777, 08779, 08781 | 19:30:27 – 29 | 08780 (1 s): limb fully saturated, its saturation boundary left a seam; 08778 (1/4 s): lens ghost of the crescent |
| HDR06 | 08783, 08784, 08786 | 19:30:34 – 35 | 08787 (1 s): saturated; 08785 (1/4 s): ghost |
| HDR07 | 08788, 08789, 08791, 08793 | 19:30:36 – 39 | 08790, 08792: saturated |

Alignment uses the limb annulus 0.97–1.4 R, high-passed, where glare cannot reach ([pipeline §4](pipeline.md#4-alignment-on-the-sun)):
0.06–0.13 px rms. The camera moved up to 6 px between frames 0.2 s apart.

The 1/4 s frames were left out after a "second circle" appeared around HDR06: an off-centre disk edge and arcs, a
reflection of the bright crescent inside the lens, present in single 1/4 s frames and absent at 1/15–1/250 s. With
exposure-time weighting the 1/4 s frame dominates the dark areas, so its ghost became part of the HDR.

## 2. Baily's beads in one frame

![Baily's beads, frame 08781, x4](images/11_beads_08781_x4.jpg)

*Frame 08781 alone, 1/1000 s, 19:30:29.4, enlarged ×4 (nearest pixel). Beads at position angles 139.2°, 140.8° and
142.4°; red chromosphere along the limb.*

Beads change within tenths of a second as valleys on the moon's limb open one by one; frames 0.2–2 s apart stacked
together blur them. So the close-up is one frame (`beads_closeup.py`). Along the limb at 0.995–1.01 R: beads at
Y = 1.0–1.46 (partly saturated), gaps 0.25–0.35, chromosphere 0.04–0.08. The curve
$$D = \operatorname{asinh}(Y/0.03)/\operatorname{asinh}(1.5/0.03)$$ keeps all three apart (beads 0.91–1, gaps
0.62–0.67, chromosphere 0.25–0.34). A first version made the white zone from a dilated saturation map; it was wider than
the 2–3 px gaps and glued the beads together, so white now follows brightness.

## 3. The crescent from one frame

![Crescent before and after](images/10_crescent_before_after.jpg)

*HDR05, HDR06, HDR07 (top to bottom). Left: the first composite. Right: crescent and glare from the group's shortest frame.*

**What was wrong.** Next to the crescent every long exposure is saturated, so there the HDR already *is* the shortest
frame. The problem was the rendering: the corona's curve (radial normalisation, structure enhancement) turned the
saturated crescent grey, put a bright ring at its edge, and flattened the glare into an orange plateau with arcs; further
out, glare of earlier, longer frames with a smaller crescent was mixed in.

**What is done now** (`BEADS_SINGLE_FRAME` in `hdr_composite.py`): the crescent zone comes from the group's shortest frame
(08781 at 1/1000 s, 08786 at 1/250 s, 08793 at 1/1000 s: one instant), under one smooth monotonic curve

$$ V = V_\text{lo}\,\Big(\frac{Y}{6}\Big)^{\gamma}, \qquad \text{saturated} \to 1 \text{ (white)} $$

with $$\gamma$$ set so that saturation maps to 1, and $$V_\text{lo}$$ the composite's own value where $$Y$$ = 6, so the
two meet without a step. Zone weight: smooth step in log luminance from $$Y$$ = 6 to 40 (saturation per second), within
260 px of the saturated crescent (90 px fade), and only 8 px into the moon (the limb is sharp; glare must not spread over
the moon).

Check: 49 radial profiles around the crescent, counting outward *rises* in brightness of more than 0.03 (glare should only
fall outward): **21 / 29 / 32 before, 2 / 3 / 5 after** (largest 0.05, on corona streamers).

## 4. The diamond ring from frame 08775

![Diamond ring, frame 08775](images/04_diamond_ring_08775.jpg)

*Frame 08775 alone, 1/60 s, 19:30:24.8: the closest usable frame to third contact. Short bright crescent, a separate bead at its
left end, pink chromosphere on both sides, the corona as a soft glow.*

08775 was left out of the HDR groups because the camera had just been bumped. It is still the best "diamond ring" of the
sequence, so it was processed on its own (`beads_08775.py`).

**Registration.** The frame is shifted about 45 px. Phase correlation and Lucas–Kanade from zero both failed. Starting
point: the moon limb fitted in 08775, minus the moon's own motion over the 2.7 s to the reference frame 08777 (0.46 px);
then Lucas–Kanade on the limb annulus, with ±70° around the crescent left out (the crescent grows in 2.7 s):
d = (18.4, 37.8) px, NCC 0.42.

**The frame is blurred.** At 100 % the top prominence is drawn into diagonal streaks and the crescent is widened about
25 px: the camera was still moving during the 1/60 s. At normal size (the moon is 895 px across) it is not visible.

**Two attempts:**

![Three versions of third contact](images/12_08775_compare.jpg)

*A: HDR05 composite (crescent from 08781). B: HDR05 with the crescent zone from 08775. C: 08775 alone.*

- **B, HDR05 corona + 08775 crescent: rejected.** The blurred crescent lies partly inside HDR05's moon, so half of it is
  masked away; a dark patch and a seam remain. Kept only as an experiment.
- **C, 08775 alone: chosen.** One global curve (asinh), colour 0.95 like the HDR images, no detail filters. The moon of a
  single frame is grey with lens glare; the smooth glare is subtracted inside the frame's own moon only where a pixel is
  about the glare level (ratio ≤ 1.5 removed, ≥ 4 untouched), so crescent, bead and chromosphere are not touched.
  Two earlier models failed: a cubic polynomial left a lump with an edge; a smoothed model that included the crescent
  subtracted part of the saturated crescent and turned it purple.

## 5. Limits

- The photosphere is saturated even at 1/1000 s (8453, 19567 and 15749 px in HDR05/06/07). There is no information; it
  is white.
- The crescent zone is one frame, with that frame's noise (lightly smoothed in the faint glare).
- 08775: about 25 px of motion blur, its moon about 5 px from HDR05's moon. It is a picture of its own, not a layer for HDR05.
- The glare around the crescent is asymmetric (scattering of the crescent in the lens); the radial methods remove only
  its rotationally symmetric part.
