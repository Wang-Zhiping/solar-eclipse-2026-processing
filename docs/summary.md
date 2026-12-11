# Summary in numbers

Total solar eclipse of 12 August 2026, northern Spain. One camera on a fixed tripod. All numbers are read from the
frames' EXIF data and from the JSON files the scripts write.

![Full frame, HDR01](images/02_full_frame.jpg)

*HDR01, the whole frame (7028 × 4688 px), not cropped.*

## Camera and settings

| | |
|---|---|
| Body | Sony A7C II, 14-bit RAW |
| Lens | Tamron 150–500 mm F5–6.7 (A057) at 500 mm |
| ISO | 100 |
| Mount | fixed tripod, no tracking |
| Exposure steps | 1/1000, 1/250, 1/60, 1/15, 1/4, 1, 4 s (12 stops) |
| Pixel scale | 2.11″ per pixel; moon radius 447.5 px |
| Frames that day / in this work | 525 / 87 |
| Sun altitude at totality | 9.0° |

## Timeline (camera clock, UTC+1)

| Frames | Time | Content |
|---|---|---|
| 08712–08716 | 19:28:29 | thin crescent, through the solar filter |
| 08717–08721 | 19:28:31–33 | Baily's beads at second contact, filter |
| 08722–08727 | 19:28:39–55 | totality already, filter still on: chromosphere and prominences only |
| 08728–08773 | 19:29:02–19:30:11 | totality, filter off; 7-step brackets from 08754 |
| 08774–08793 | 19:30:24–38 | third contact: diamond ring and Baily's beads |

Totality lasted about 92–111 s (bounded by the frame gaps on both sides).

## What went into each picture

![The seven HDR images](images/08_all_hdr_images.jpg)

*Top: totality (HDR01 all 42 frames, HDR02, HDR03, HDR08 single brackets). Bottom: third contact.*

| Picture | Frames | Span | Exposures |
|---|---|---|---|
| HDR01 | 42 | 63 s | 1/1000 – 4 s |
| HDR02 | 7 | 4 s | 1/1000 – 4 s |
| HDR03 | 6 | 2 s | 1/1000 – 1 s |
| HDR08 | 5 | 4 s | 1/1000 – 4 s |
| HDR05 | 4 | 2 s | 1/1000 – 1/15 s |
| HDR06 | 3 | 1 s | 1/250 – 1/15 s |
| HDR07 | 4 | 2 s | 1/1000 – 1/15 s |
| Beads close-up | 1 (08781) | 1/1000 s | — |
| Diamond ring | 1 (08775) | 1/60 s | — |

## Measured

| | |
|---|---|
| Alignment, totality | 0.100 px weighted rms (87 pairs); third contact 0.064–0.126 px |
| Moon motion relative to the sun | 0.170 px/s = 0.36″/s, about 11 px during HDR01 |
| Sensor linearity | within 0.3 % up to 95 % of full well |
| Dynamic range of the HDRs | 8.7 – 12.2 stops |
| Dust shadows | 40, 1–9 % deep → 0.1 % after correction |
| Inner corona, camera colour | R:G:B = 2.19 : 1 : 0.30 (orange; sun 9° high) |
| Neutral-corona gains (sRGB linear) | 0.55 : 1.20 : 3.9–4.3, the same for all groups |
| Earthshine, independent brackets | correlation 0.87 |

## Output

Seven HDR images and one single-frame diamond ring, each a 32-bit float TIFF of 7028 × 4688 px in linear ProPhoto RGB
(display-referred, all values in 0..1, nothing clipped), plus 16-bit gamma-1.8 versions, the separate parts and masks,
and twelve filter layers per image.
