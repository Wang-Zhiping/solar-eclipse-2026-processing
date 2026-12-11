# Guide for AI agents: processing another eclipse with this repository

Read this first if you are an AI coding agent asked to process a new set of total-solar-eclipse frames (exposure brackets
from a fixed or tracked mount) using this repository. It says what is reusable, what must be adapted, in which order to
work, what to measure after every step, and when to stop and ask the person.

Background reading, in this order: `docs/pipeline.md`, `docs/composite.md`, `docs/contact.md`, then
`docs/processing_log_zh.md` (the full log of the original run, in Chinese: every failed attempt and why).

## 0. What kind of code is where

| File | Reusable? | Notes |
|---|---|---|
| `scripts/hdr_lib.py` | **Yes.** | Linear decode, saturation weight, ProPhoto/ICC output. Camera-independent except the black/white level read from the RAW. |
| `scripts/align.py`, `dust_flat.py`, `hdr_merge.py` | **Yes, with new constants.** | Frame lists, exposure steps, annulus radii and the moon radius are constants at the top. |
| `scripts/hdr_process.py`, `hdr_composite.py` | **Yes, with new constants.** | Tone and colour parameters at the top; check them on the new data (sections 3-4). |
| `scripts/hdr_groups.json` | **No, data of this eclipse.** | Rebuild it: which frames go into which HDR group. |
| `scripts/beads_08775.py`, `diamond_ring.py`, `beads_closeup.py` | As a pattern. | Written for specific frames (08775, 08781). Copy and change the frame numbers. |
| `scripts/analyze_sharpness.py`, `classify_and_plot.py`, `exif_scan.py`, `group_timing.py` | Yes. | Frame selection and timing. |
| `figures/`, `tools/` | As a pattern. | Figures for this write-up. |

All scripts use `ROOT` = the parent of `scripts/`, with `01_RAW_original/` (RAW), `02_analysis/`, `03_totality_sharp/`,
`04_HDR_sets/`, `05_aligned/` and `06_HDR_output/` inside it.

## 1. Before you start: ask the person

Ask once, then proceed:

1. Where are the RAW frames, and where may working data go (aligned frames need about 250 MB each, tens of GB in total)?
2. Camera, lens, mount (fixed tripod or tracking), and whether the camera was touched during totality.
3. Was a solar filter on for some frames? Which frames are partial phase, which are totality?
4. What is wanted: corona only, prominences, diamond ring, a single picture or several?
5. Colour: the camera's record (often orange when the sun is low) or a neutral corona, or something between?
6. May long jobs run now? (Alignment of about 90 frames: about 12 minutes; a merge: minutes per group.)

Read EXIF for exposure, ISO, focal length and time (`exif_scan.py`). Never guess the mount or the colour choice.

## 2. Working rules

- **Never modify the RAW files.** Read them only.
- **Linear float until the composite.** No gamma, no clipping, no 8-bit intermediate.
- **Fixed parameters.** Every parameter is a constant at the top of a script and is written to the JSON next to the
  result. No per-image hand tuning; no hand-painted masks.
- **Never overwrite** a delivered file. New version = new file name.
- **Check at 100 %**, never on a picture scaled to fit the screen. Every step below names its check. A number that
  "looks fine" is not a check.
- **Variants for taste.** Colour strength, brightness and how much structure to show are taste: produce two or three
  versions and let the person choose.
- **Run long jobs in the background** and keep a written log of every step (what, why, the numbers).

## 3. Order of work and the check after each step

| # | Step | Script | Check before going on |
|---|---|---|---|
| 1 | List frames, exposure, time | `exif_scan.py`, `group_timing.py` | contacts located from the frame content (crescent, beads, corona); filter frames identified |
| 2 | Frame selection | `analyze_sharpness.py`, then 1:1 side by side | blur L per frame; at third contact use only the visual comparison (glare fakes a wide limb) |
| 3 | HDR groups | write `hdr_groups.json` | each group within a few seconds, except one "all frames" group; reasons for every left-out frame |
| 4 | Decode + saturation test | `hdr_lib.py` | ratio of neighbouring exposures vs fill level is 1 within ~0.3 % up to where the weight reaches 0 |
| 5 | Alignment | `align.py` | weighted rms well below 0.2 px; within a bracket all frames < 0.5 px; look at the residual list for pairs that disagree |
| 6 | Moon motion | `align.py` | the speed \|v\| close to the predicted lunar rate for this eclipse; model rms below about 0.5 px |
| 7 | Dust flat | `dust_flat.py` | dust contrast before/after at every detected position; nothing detected on the corona |
| 8 | HDR merge | `hdr_merge.py` | no step or ring at the limb (radial profiles); no ghosts (compare single frames of each exposure); clipped-in-all-frames map only on the photosphere |
| 9 | Composite | `hdr_composite.py` | double-edge count at the limb in 72 directions; prominence mask covers prominences only; earthshine pattern correlates between independent groups before you keep it |
| 10 | Third contact | `hdr_composite.py` (`BEADS_SINGLE_FRAME`), `beads_closeup.py` | glare profiles fall outward (count the rises); beads separated at 100 % |

## 4. Known failures and what fixed them

| Symptom | Cause | Fix |
|---|---|---|
| Frames align on the moon but the corona is soft | the moon moves over the sun, and limb fits are biased by exposure | align on the corona/prominence structure (high-passed log radiance) |
| Horizontal streaks at the base of a prominence | frames joined in steps as the moon moved | exclude each frame's own moon with a smooth ramp |
| Smeared, doubled dark spots | sensor dust moves with the camera drift | dust flat in sensor coordinates, applied at each frame's position; a second flat for glare frames |
| A "second circle" around the diamond ring | lens ghost of the crescent in long (1/4 s) frames | leave those frames out of third-contact groups |
| Ring-shaped seams around the crescent | frames registered only through glare (about 1 px) | leave them out of the merge |
| Limb looks doubled at 1:1 | detail filters overshoot on the limb step | no spatial filter within a few px of the limb |
| Prominence is a flat red blob | the inner corona sets its floor | own tone range, replace the corona inside the mask |
| Crescent grey with a bright edge, glare with arcs | corona curve applied to the crescent | crescent zone from the shortest frame under one smooth curve |
| Orange corona | low sun, long air path (true record) | a white-balance strength between camera colour and neutral K-corona; ask the person |

## 5. What to report to the person

- Frames used per group and every left-out frame with the reason.
- Alignment rms, moon motion, dynamic range per group.
- The checks of section 3 with their numbers, before and after any fix.
- What is a display choice (colour strength, brightness, structure gain) and what is measured.
- What was not verified.
