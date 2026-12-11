"""
Viewing images only (8-bit sRGB JPEG): processed P_16bit (ProPhoto, gamma 1.8) -> sRGB, centred crop around the moon.
Not part of the processing chain; the TIFFs remain the masters.
Output: 06_HDR_output/previews_sRGB/<id>_P_sRGB.jpg  (+ <id>_B_sRGB.jpg for comparison)
"""
import os, sys, json
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, '06_HDR_output')
VIEW_HALF_R = 3.2          # crop half-size in moon radii
VIEW_PX = 2000             # output size (square)
VIEW_FULL_W = 3500         # composite: full canvas downscaled to this width
SRGB_FROM_XYZD50 = np.array([[3.1338561, -1.6168667, -0.4906146],      # Bradford-adapted D50 -> sRGB (D65)
                             [-0.9787684, 1.9161415, 0.0334540],
                             [0.0719453, -0.2289914, 1.4052427]])


def to_srgb8(prophoto_g18_u16):
    lin = (prophoto_g18_u16.astype(np.float32) / 65535.0) ** 1.8
    M = (SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
    s = np.clip(lin @ M.T, 0, 1)
    s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)


# the two versions kept (user 2026-12-04): camera colour and the chosen final colour (--strength=0.95).
# The halfway / white comparison versions were deleted
VARIANTS = (('composite', 'C'), ('composite_wb095', 'CS095'))


def main(groups):
    od = os.path.join(OUT, 'previews_sRGB'); os.makedirs(od, exist_ok=True)
    for g in groups:
        mj = json.load(open(os.path.join(OUT, g, f'{g}_merge.json'), encoding='utf-8'))
        cx, cy = mj['moon_centre_display']; R = mj['moon_R']
        h = int(VIEW_HALF_R * R)
        for tag, path in (('P', os.path.join(OUT, g, 'processed', f'{g}_P_16bit.tif')),
                          ('B', os.path.join(OUT, g, f'{g}_B_16bit_asinh.tif'))):
            img = tifffile.imread(path)
            y0, x0 = int(cy) - h, int(cx) - h
            c = np.zeros((2 * h, 2 * h, 3), img.dtype)
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + 2 * h, img.shape[0]), min(x0 + 2 * h, img.shape[1])
            c[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
            v = cv2.resize(to_srgb8(c), (VIEW_PX, VIEW_PX), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(od, f'{g}_{tag}_sRGB.jpg'), v[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        for sub, tag in VARIANTS:
            cp = os.path.join(OUT, g, sub, f'{g}_{tag}_16bit.tif')
            if not os.path.exists(cp):
                continue
            v = to_srgb8(tifffile.imread(cp))    # masked composite: full canvas, no crop, plus a 1:1 crop around the moon
            full = cv2.resize(v, (VIEW_FULL_W, int(round(v.shape[0] * VIEW_FULL_W / v.shape[1]))), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(od, f'{g}_{tag}_full_sRGB.jpg'), full[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            hh = int(1.35 * R)
            crop = v[max(int(cy) - hh, 0):int(cy) + hh, max(int(cx) - hh, 0):int(cx) + hh]
            cv2.imwrite(os.path.join(od, f'{g}_{tag}_1to1_sRGB.jpg'), crop[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(g, 'done', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:] or [g['id'] for g in json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))['groups']])
