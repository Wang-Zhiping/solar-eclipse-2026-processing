"""
"Rendered separately, then joined" figure (English), 1080 x 1440 (3:4), from one group's composite parts.
The parts are the real separate renders written by hdr_composite.py (06_HDR_output/<g>/composite/):
  part_corona / part_prominence / part_moon = each part's tone value D (grey), mask_prominence / mask_moon = the
  data-derived masks used to join them; the final image is the 0.95 colour version (composite_wb095, -> sRGB).
Panels:
  1 corona layer (whole D_c)                          3 moon layer (D_m inside the moon mask, stretched x MOON_STRETCH
  2 prominence layer (D_p x prominence mask), x4 crop    so the earthshine texture is visible)
  4 the joined final image (same crop as 1)
Output: figures_out/05_layers_<group>_en.jpg
"""
import os, sys, json
import numpy as np, cv2, tifffile
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import hdr_lib as H
import hdr_composite as C

G = 'HDR02_corona_bracket1'
HALF_R = 1.9                  # panels 1, 4: half width in moon radii
MOON_HALF_R = 1.08            # panel 3
PROM_HALF = 66                # panel 2: half size in native px (x4 -> 528)
MOON_STRETCH_PCT = 99.5       # panel 3: D_m / percentile inside the moon -> 1
W, HGT, PW, TOP, GAP = 1080, 1440, 520, 96, 13
def _font(cands):
    return next((f for f in cands if os.path.exists(f)), cands[-1])


FONT_B = _font([r'C:\Windows\Fonts\segoeuib.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf', 'DejaVuSans-Bold.ttf'])
FONT = _font([r'C:\Windows\Fonts\segoeui.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf', 'DejaVuSans.ttf'])
OUT = os.path.join(ROOT, 'figures_out')
M_S = (C.SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)


def srgb8(lin_pp):
    s = np.clip(lin_pp @ M_S.T, 0, 1)
    s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)


def grey8(d):
    return np.repeat((np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8)[..., None], 3, axis=2)


def main():
    gd = os.path.join(ROOT, '06_HDR_output', G)
    mj = json.load(open(os.path.join(gd, f'{G}_merge.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']
    rd = lambda n: tifffile.imread(os.path.join(gd, 'composite', f'{G}_{n}_16bit.tif')).astype(np.float32) / 65535
    Dc, Dp, Dm, pm, mm = rd('part_corona'), rd('part_prominence'), rd('part_moon'), rd('mask_prominence'), rd('mask_moon')
    fin = tifffile.imread(os.path.join(gd, 'composite_wb095', f'{G}_CS095_32f.tif'))

    def box(xc, yc, h):
        return slice(int(yc) - h, int(yc) + h), slice(int(xc) - h, int(xc) + h)

    hb = int(HALF_R * R)
    b1 = box(cx, cy, hb)
    p1 = grey8(Dc[b1])
    n, lab, st, cen = cv2.connectedComponentsWithStats((pm > 0.5).astype(np.uint8))
    i = 1 + int(np.argmax(st[1:, 4])); px, py = cen[i]
    b2 = box(px, py, PROM_HALF)
    p2 = grey8(Dp[b2] * pm[b2])
    hm = int(MOON_HALF_R * R)
    b3 = box(cx, cy, hm)
    inside = mm[b3] > 0.5
    p3 = grey8(Dm[b3] * mm[b3] / max(np.percentile(Dm[b3][inside], MOON_STRETCH_PCT), 1e-6))
    p4 = srgb8(fin[b1])
    panels = [(p1, 'Corona layer', 'radial gradient compressed, structure enhanced'),
              (p2, 'Prominence layer (x4)', 'own tone range, detail and colour kept'),
              (p3, 'Moon layer (brightened)', 'earthshine texture on the dark moon'),
              (p4, 'Joined with data-derived masks', 'final image, colour 0.95')]
    im = Image.new('RGB', (W, HGT), (0, 0, 0)); d = ImageDraw.Draw(im)
    ft, fl, fs = ImageFont.truetype(FONT_B, 40), ImageFont.truetype(FONT_B, 28), ImageFont.truetype(FONT, 23)
    d.text((40, 26), 'Rendered separately, then joined', font=ft, fill=(240, 240, 245))
    xs = [(W - 2 * PW) // 3, 2 * (W - 2 * PW) // 3 + PW]
    row_h = (HGT - TOP - 10) // 2
    for k, (img, t1, t2) in enumerate(panels):
        x, y = xs[k % 2], TOP + (k // 2) * row_h
        pim = Image.fromarray(img).resize((PW, PW), Image.NEAREST if k == 1 else Image.LANCZOS)
        im.paste(pim, (x, y))
        d.rectangle((x - 1, y - 1, x + PW, y + PW), outline=(70, 70, 80))
        d.text((x, y + PW + 10), f'{k + 1}  {t1}', font=fl, fill=(255, 210, 90))
        d.text((x, y + PW + 48), t2, font=fs, fill=(190, 190, 200))
    d.text((40, HGT - 40), f'{G[:5]}: first bracket, 7 frames 1/1000 s - 4 s. Layers are grey tone values before colour.',
           font=ImageFont.truetype(FONT, 20), fill=(120, 120, 135))
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f'05_layers_{G[:5]}_en.jpg')
    im.save(p, quality=95, subsampling=0)
    print('ok', p)


if __name__ == '__main__':
    main()
