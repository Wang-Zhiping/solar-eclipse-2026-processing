"""
Builds the web-size illustrations in docs/images/ from the processing outputs (viewing only; 8-bit sRGB JPEG).

Usage: python tools/make_site_images.py <project root>
<project root> is the folder with 06_HDR_output/ (and xhs_post/, web_post/ for the figures made by figures/*.py).
The 16-bit composites (ProPhoto, gamma 1.8) are converted to sRGB with the same matrix as hdr_composite.py.
"""
import os, sys, json, shutil
import numpy as np, cv2, tifffile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'scripts'))
import hdr_lib as H
import hdr_composite as C

OUT = os.path.join(os.path.dirname(HERE), 'docs', 'images')
GROUPS = ['HDR01_corona_all', 'HDR02_corona_bracket1', 'HDR03_corona_bracket2', 'HDR08_corona_bracket3',
          'HDR05_C3_8776-8781', 'HDR06_C3_8783-8787', 'HDR07_C3_8788-8793']
M = (C.SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
FONT = cv2.FONT_HERSHEY_DUPLEX


def srgb16(path, sl):
    """16-bit ProPhoto gamma-1.8 TIFF crop -> 8-bit sRGB (BGR for OpenCV)."""
    a = tifffile.imread(path)[sl].astype(np.float32) / 65535
    s = np.clip((a ** 1.8) @ M.T, 0, 1)
    s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)[..., ::-1]


def moon(root, g):
    mj = json.load(open(os.path.join(root, '06_HDR_output', g, f'{g}_merge.json'), encoding='utf-8'))
    return mj['moon_centre_display'][0], mj['moon_centre_display'][1], mj['moon_R']


def crop(cx, cy, half):
    return slice(int(cy) - half, int(cy) + half), slice(int(cx) - half, int(cx) + half)


def label(im, text, scale=0.9):
    cv2.rectangle(im, (0, 0), (im.shape[1], int(44 * scale)), (0, 0, 0), -1)
    cv2.putText(im, text, (12, int(31 * scale)), FONT, scale, (235, 235, 240), 1, cv2.LINE_AA)
    return im


def save(name, im, q=88):
    cv2.imwrite(os.path.join(OUT, name), im, [cv2.IMWRITE_JPEG_QUALITY, q])
    print('wrote', name, im.shape[1], 'x', im.shape[0])


def main(root):
    os.makedirs(OUT, exist_ok=True)
    ho = os.path.join(root, '06_HDR_output')
    # 1. figures made by other scripts (copied)
    for src, dst in [('web_post/images/eclipse2026_totality.jpg', '01_totality.jpg'),
                     ('web_post/images/eclipse2026_full_frame.jpg', '02_full_frame.jpg'),
                     ('web_post/images/eclipse2026_prominence.jpg', '03_prominence.jpg'),
                     ('web_post/images/eclipse2026_moon_start_vs_end.jpg', '05_moon_start_vs_end.jpg'),
                     ('web_post/images/eclipse2026_layers.jpg', '06_layers.jpg'),
                     ('web_post/images/eclipse2026_workflow.png', '07_workflow.png'),
                     ('06_HDR_output/previews_sRGB/C3_beads_before_after.jpg', '10_crescent_before_after.jpg')]:
        shutil.copyfile(os.path.join(root, src), os.path.join(OUT, dst)); print('copied', dst)
    # 2. diamond ring, single frame 08775
    im = cv2.imread(os.path.join(ho, 'diamond_ring', '08775_single_ring_wb095_crop_sRGB.jpg'))
    save('04_diamond_ring_08775.jpg', cv2.resize(im, (1400, 1400), interpolation=cv2.INTER_AREA), 90)
    # 3. all seven HDR images (final colour), +-2 R around the moon
    tiles = []
    for g in GROUPS:
        cx, cy, R = moon(root, g)
        t = srgb16(os.path.join(ho, g, 'composite_wb095', f'{g}_CS095_16bit.tif'), crop(cx, cy, int(2.0 * R)))
        tiles.append(label(cv2.resize(t, (560, 560), interpolation=cv2.INTER_AREA), g, 0.6))
    tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4)])
    save('08_all_hdr_images.jpg', grid)
    # 4. unprocessed HDR (one global asinh curve) vs final composite, HDR02
    g = 'HDR02_corona_bracket1'; cx, cy, R = moon(root, g); sl = crop(cx, cy, int(1.8 * R))
    b = srgb16(os.path.join(ho, g, f'{g}_B_16bit_asinh.tif'), sl)
    f = srgb16(os.path.join(ho, g, 'composite_wb095', f'{g}_CS095_16bit.tif'), sl)
    w = 900
    pair = [label(cv2.resize(x, (w, w), interpolation=cv2.INTER_AREA), t, 0.75)
            for x, t in [(b, 'HDR, one global curve, camera colour'), (f, 'final composite, colour 0.95')]]
    save('09_hdr_vs_composite.jpg', np.hstack([pair[0], np.full((w, 10, 3), 255, np.uint8), pair[1]]))
    # 5. Baily's beads, 08781 (1/1000 s), x4
    im = cv2.imread(os.path.join(ho, 'beads_closeup', 'WZP08781_beads_x4_sRGB.jpg'))
    save('11_beads_08781_x4.jpg', im, 92)
    # 6. third contact: current composite / composite with 08775 beads / 08775 alone
    im = cv2.imread(os.path.join(ho, 'previews_sRGB', 'C3_beads_08775_compare.jpg'))
    save('12_08775_compare.jpg', cv2.resize(im, (1800, int(im.shape[0] * 1800 / im.shape[1])), interpolation=cv2.INTER_AREA))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(HERE)))
