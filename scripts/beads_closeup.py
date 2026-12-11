"""
Baily's beads close-up from ONE frame (third contact, 1/1000 s), fixed parameters, fully reproducible.

Why one frame: the beads change within a fraction of a second (the moon's limb valleys open one after another), so
frames taken 0.2-2 s apart would smear them. 08781 (1/1000 s, 19:30:29.375 camera clock) is the shortest exposure and
shows 2-3 separate beads at the end of the photosphere arc. The arc before position angle ~142 deg is saturated even
at 1/1000 s (no colour information there -> white).

Input : 05_aligned/HDR05_C3_8776-8781/WZP08781.tif (+ _w.tif), linear ProPhoto, camera white balance, 1.0 = raw
        saturation; moon centre and radius from HDR05_C3_8776-8781_merge.json (same geometry)
Method: crop around position angle BEAD_PA on the limb;
        tone D = asinh(Y / STRETCH_S) / asinh(Y_TOP / STRETCH_S): beads, chromosphere and inner corona all visible,
        nothing clipped below Y_TOP (the raw saturation level after white balance);
        colour = chromaticity (camera white balance, sRGB-gamut fit by mixing with grey of the same luminance),
        D^1.8 drives the brightest channel (as in hdr_composite.py); the colour goes smoothly to white for
        D in WHITE_D (beads and arc, raw partly clipped there: colour unreliable)
Output: 06_HDR_output/beads_closeup/
        WZP08781_beads_16bit.tif  ProPhoto gamma 1.8, 1:1 pixels, crop +-HALF_R x R
        WZP08781_beads_32f.tif    the same, linear float32
        WZP08781_beads_x4_sRGB.jpg  4x enlarged (Lanczos), sRGB, for viewing
        WZP08781_context_sRGB.jpg   wider crop +-CONTEXT_R x R, 1:1, sRGB, for viewing
        WZP08781_beads.json       all parameters and derived numbers
"""
import os, sys, json
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H
import hdr_composite as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = 'HDR05_C3_8776-8781'
FRAME = 8781
BEAD_PA = 146.0          # deg, image coordinates (x right, y down): where the saturated arc ends (measured: last
                         # saturated pixels at 142-146 deg, limb annulus 0.97-1.04 R)
HALF_R = 0.22            # crop half-size in moon radii (~100 px)
CONTEXT_R = 0.6          # wider view
STRETCH_S = 0.03         # asinh softening (linear Y). Measured along the limb: beads Y = 1.0-1.46 (PA 139.2, 140.8,
                         # 142.4 deg), gaps 0.25-0.35, chromosphere 0.04-0.08 -> D = 0.91-1 / 0.62-0.67 / 0.25-0.34
Y_TOP = 1.5              # display white = brightest bead
CHROMA_SMOOTH = 0.7      # px, chroma noise only
WHITE_D = (0.85, 0.97)   # D range over which the colour goes to white (beads, arc)
ZOOM = 4


def render(rgb, wsat):
    M_s = (C.SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
    Y = np.maximum(rgb @ np.asarray(C.SRGB_Y @ M_s, np.float32), 0)          # luminance (same as sRGB-linear Y)
    D = np.clip(np.arcsinh(Y / STRETCH_S) / np.arcsinh(Y_TOP / STRETCH_S), 0, 1).astype(np.float32)
    c = cv2.GaussianBlur(rgb, (0, 0), CHROMA_SMOOTH) @ M_s.T
    Yc = (c @ C.SRGB_Y)[..., None]
    with np.errstate(invalid='ignore', divide='ignore'):
        f_lo = np.where(c < 0, Yc / (Yc - c), 1.0)
    fac = np.clip(np.nan_to_num(f_lo.min(axis=2), nan=1.0), 0, 1)
    c = np.maximum(Yc + fac[..., None] * (c - Yc), 0)
    mx = c.max(axis=2, keepdims=True)
    ratio = np.clip(np.nan_to_num(np.where(mx > 0, c / mx, 1.0), nan=1.0), 0, 1).astype(np.float32)
    # the brightest parts (beads, arc: raw partly clipped, colour unreliable) go smoothly to white by brightness.
    # Not the 5x5 max-filtered raw saturation map: it is wider than the 2-3 px gaps between beads and glues them
    t = np.clip((D - WHITE_D[0]) / (WHITE_D[1] - WHITE_D[0]), 0, 1)
    satw = (t * t * (3 - 2 * t))[..., None]
    ratio = ratio * (1 - satw) + satw
    lin_s = (D ** 1.8)[..., None] * ratio
    lin = np.clip(lin_s @ np.linalg.inv(M_s).T.astype(np.float32), 0, None)  # -> ProPhoto
    return lin.astype(np.float32), lin_s, float(satw.mean())


def srgb8(lin_s):
    s = np.clip(lin_s, 0, 1)
    s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)[..., ::-1]


def main():
    gd = os.path.join(ROOT, '06_HDR_output', GROUP)
    od = os.path.join(ROOT, '06_HDR_output', 'beads_closeup'); os.makedirs(od, exist_ok=True)
    mj = json.load(open(os.path.join(gd, f'{GROUP}_merge.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']
    ad = os.path.join(ROOT, '05_aligned', GROUP)
    rgb = tifffile.imread(os.path.join(ad, f'WZP{FRAME:05d}.tif')).astype(np.float32)
    wsat = cv2.imread(os.path.join(ad, f'WZP{FRAME:05d}_w.tif'), cv2.IMREAD_UNCHANGED)
    bx = cx + R * np.cos(np.radians(BEAD_PA)); by = cy + R * np.sin(np.radians(BEAD_PA))
    info = dict(frame=FRAME, group_geometry=GROUP, moon_centre=[cx, cy], R=R, bead_centre=[bx, by])
    for tag, half in (('beads', HALF_R), ('context', CONTEXT_R)):
        hp = int(round(half * R))
        y0, x0 = int(round(by)) - hp, int(round(bx)) - hp
        sl = (slice(y0, y0 + 2 * hp), slice(x0, x0 + 2 * hp))
        lin, lin_s, satfrac = render(rgb[sl], wsat[sl])
        info[tag] = dict(crop_xywh=[x0, y0, 2 * hp, 2 * hp], saturated_fraction=round(satfrac, 4))
        if tag == 'beads':
            H.write_tiff(os.path.join(od, f'WZP{FRAME:05d}_beads_32f.tif'), lin, gamma=1.0, flip=0,
                         description=f'WZP{FRAME:05d} Baily beads close-up, linear ProPhoto')
            H.write_tiff(os.path.join(od, f'WZP{FRAME:05d}_beads_16bit.tif'),
                         np.round(np.minimum(lin, 1.0) ** (1 / 1.8) * 65535).astype(np.uint16), gamma=1.8, flip=0,
                         description=f'WZP{FRAME:05d} Baily beads close-up, ProPhoto gamma 1.8')
            big = cv2.resize(srgb8(lin_s), None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_LANCZOS4)
            cv2.imwrite(os.path.join(od, f'WZP{FRAME:05d}_beads_x{ZOOM}_sRGB.jpg'), big, [cv2.IMWRITE_JPEG_QUALITY, 95])
        else:
            cv2.imwrite(os.path.join(od, f'WZP{FRAME:05d}_context_sRGB.jpg'), srgb8(lin_s), [cv2.IMWRITE_JPEG_QUALITY, 95])
    info['params'] = dict(BEAD_PA=BEAD_PA, HALF_R=HALF_R, CONTEXT_R=CONTEXT_R, STRETCH_S=STRETCH_S, Y_TOP=Y_TOP,
                          CHROMA_SMOOTH=CHROMA_SMOOTH, WHITE_D=WHITE_D, ZOOM=ZOOM)
    info['method'] = __doc__
    H.save_json(os.path.join(od, f'WZP{FRAME:05d}_beads.json'), info)
    print('done', info['beads'], info['context'])


if __name__ == '__main__':
    main()
