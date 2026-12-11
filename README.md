# Eclipse 2026 - corona, prominences and diamond ring, processed in Python

Total solar eclipse of 12 August 2026, northern Spain. One camera on a fixed tripod, exposure brackets from 1/1000 s to
4 s. A complete Python pipeline from RAW frames to seven 32-bit HDR images of the corona, the prominences and the
diamond ring. Everything is done in **32-bit float, linear data**, with **fixed parameters** (constants at the top of
each script, copied into a JSON file next to every result). No hand-painted masks, no retouching.

- **Camera**: Sony A7C II, Tamron 150-500 mm at 500 mm, ISO 100, 14-bit RAW
- **Frames**: 525 shot that day, 87 used here (from the thin crescent before second contact to just after third contact)
- This repository holds **code and small illustrations only**, no raw data.

Website: <https://wang-zhiping.github.io/solar-eclipse-2026-processing/> (Chinese version: [/zh/](https://wang-zhiping.github.io/solar-eclipse-2026-processing/zh/))

![Totality, HDR of 42 frames](docs/images/01_totality.jpg)

*Totality: HDR of 42 frames over 63 s, 1/1000 s to 4 s. Corona streamers, red prominences, and the dark moon with
faint earthshine.*

> The scripts expect to live in `<project>/scripts/`, with the RAW frames in `<project>/01_RAW_original/` and the
> working folders (`02_analysis/` ... `06_HDR_output/`) next to it. `ROOT` at the top of each script is the parent of
> `scripts/`. Copy `scripts/` into your own project folder, or change `ROOT`.

## Layout

| Folder | Content |
|---|---|
| `scripts/` | The pipeline: frame selection, alignment, dust flat, HDR merge, processed version, composite, third contact |
| `scripts/hdr_groups.json` | Which frames go into which HDR image, and why frames were left out |
| `figures/` | Figures for the write-up: moon motion during totality, the separate layers |
| `tools/make_site_images.py` | Builds the web-size images in `docs/images/` from the outputs |
| `docs/` | Website (GitHub Pages), English and Chinese (`docs/zh/`); `docs/processing_log_zh.md` is the full processing log (Chinese) |

Install: `pip install -r requirements.txt` (Python 3.11). Optional: ffmpeg for the moon-motion video.

## Pipeline

```
RAW --> 1 frame selection --> 2 linear decode --> 4 align on the sun --+--> 8 HDR merge --+--> 9-13 composite --> 32-bit TIFF
                                                  5 moon motion -------+                  |
                                                  7 dust flat ---------+                  +--> 14 third contact (single frame)
```

| # | Step | Method | Scripts |
|---|---|---|---|
| 1 | Frame selection | motion-blur length from the moon-limb width in 72 directions; 1:1 comparison for glare frames | `analyze_sharpness.py`, `classify_and_plot.py` |
| 2 | RAW decode | rawpy, linear, camera WB and matrix in float, no clipping, ProPhoto RGB | `hdr_lib.py` |
| 3 | Saturation weight | from the raw Bayer data, 1 below 80 % of full well, 0 above 92 % | `hdr_lib.py` |
| 4 | Alignment | high-passed log radiance of the corona and prominences, Lucas-Kanade pairs, robust global least squares | `align.py` |
| 5 | Moon motion | moon-limb fits vs time with one bias per exposure | `align.py` |
| 6 | Third-contact alignment | limb annulus 0.97-1.4 R, where glare cannot reach | `align.py` |
| 7 | Dust flat | 40 dust shadows measured from the eclipse frames, applied at each frame's sensor position | `dust_flat.py` |
| 8 | HDR merge | per pixel sum(S) / sum(t) over unsaturated frames; each frame's own moon excluded | `hdr_merge.py` |
| 9 | Processed version | radial-gradient compression, NRGF, detail bands, Larson-Sekanina, 12 layers | `hdr_process.py` |
| 10-13 | Composite | corona, prominences and moon rendered separately, joined with data masks; limb without filters; colour 0.95 | `hdr_composite.py` |
| 14 | Third contact | crescent from the shortest frame; Baily's beads close-up; single-frame diamond ring 08775 | `hdr_composite.py`, `beads_closeup.py`, `diamond_ring.py`, `beads_08775.py` |

## Some numbers

- Alignment: 0.100 px weighted rms over 87 frame pairs (totality); 0.06-0.13 px at third contact.
- Moon motion over the sun: (0.051, -0.163) +/- 0.005 px/s, |v| = 0.170 px/s = 0.36 arcsec/s; about 11 px over the
  63 s of HDR01, so every frame's own moon is excluded from the corona.
- Sensor linearity: neighbouring exposures agree within 0.3 % up to 95 % of full well.
- Dust: 40 shadows, 1-9 % deep, reduced to 0.1 % median (worst 0.33 %).
- Dynamic range of the seven HDR images: 8.7-12.2 stops.
- Colour: the camera recorded an orange corona (R:G:B = 2.19 : 1 : 0.30), because the sun was only 9 degrees high. The
  final images go 95 % of the way to a neutral K-corona; the gains agree across all groups.

## Honest notes

- Each HDR combines frames from 1-6 s (63 s for HDR01). The sun is the reference; the moon is drawn at the middle time.
- Corona, prominences and moon have separate tone curves: brightness *between* the parts is a display choice, the
  order of brightness *within* each part is the data's.
- The photosphere in the diamond ring is saturated in every frame; it is white because there is no information.
- Frame 08775 (the diamond ring) has about 25 px of motion blur from a bumped tripod; it is shown on its own, not
  merged.
- Not verified: absolute colour against a calibrated reference; detail finer than about 2-3 arcsec.
- The code was written with an AI coding agent and checked on 100 % crops and with numbers. Photographs and the choice
  of what to show are the author's.

For AI agents: [AGENTS.md](AGENTS.md) explains how to apply this pipeline to another eclipse.

## License

Code: MIT (see [LICENSE](LICENSE)). Photographs and images in `docs/images/`: (c) Zhiping Wang, all rights reserved; ask
before reuse.
