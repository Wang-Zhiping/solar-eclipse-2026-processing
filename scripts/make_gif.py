"""
Animated GIFs of totality, aligned on the SUN (all totality frames share one coordinate frame in 05_aligned/totality,
sun registered by a robust graph of pairwise LK registrations, align.py). Viewing product, fixed parameters.

What moves in ~65 s (measured / physics):
  * the moon slides over the sun at 0.36 arcsec/s (alignment.json) = 0.17 px/s -> ~11 px over totality: it covers
    the prominence at the top more and more and uncovers the lower-left limb (third contact comes there)
  * prominences / corona: 1 px = 2.1 arcsec = ~1500 km on the sun. Quiescent prominences move 1-10 km/s
    (< 1 px in 65 s); the corona changes on hours. So in this time the sun itself looks static; any change seen is
    the moon's motion (plus noise).
Third-contact frames are not included: the C3 sets were registered separately (own reference frames), so they
would jump against the totality frames.

GIF 1  totality_moon_motion.gif: whole sun, frames with exposure 1/15 s and 1/60 s (others saturate or are noisy),
       radiance S/t (sRGB, colour = the chosen final version: HDR01 white-balance gains at COLOUR_STRENGTH)
       minus the sky veil (median inside VEIL_R x R of HDR01 = black),
       per-channel asinh with softening K_FRAC x top, top = TOP_PCT percentile of HDR01 in 1.03-1.10 R,
       then ^1.2: the SAME curve for every frame
GIF 2  prominence_zoom.gif: the top prominence, frames where it is not saturated (1/60, 1/250, 1/1000 s),
       curve fitted to the prominence (same for every frame), x ZOOM (nearest-neighbour: real pixels),
       Gaussian PROM_DENOISE px against the 1/1000 s noise
Output: 06_HDR_output/gif/ (+ make_gif.json with frame list and parameters)
"""
import os, sys, json
import numpy as np, cv2, tifffile
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H
import hdr_composite as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_GROUP = 'HDR01_corona_all'
EXCLUDE = {8728, 8766, 8767, 8769}          # shaken frames
WHOLE_EXPOSURES = (1 / 15, 1 / 60)
PROM_EXPOSURES = (1 / 60, 1 / 250, 1 / 1000)
HALF_R = 1.7                                 # whole-sun crop half-size in moon radii
WHOLE_PX = 640
TOP_PCT = 99.0
VEIL_R = 0.6                                 # black point = median radiance inside 0.6 R (sky veil, as in the composite)
K_FRAC = 0.01                                # asinh softening = this x top (log-like over ~5 decades)
WHOLE_DENOISE = 1.0                          # px Gaussian before the 0.42x downscale
PROM_HALF_R = 0.16                           # prominence crop half-size (moon radii), centred on the top prominence
ZOOM = 4
PROM_DENOISE = 0.8
FRAME_MS = 180
COLOUR_STRENGTH = 0.95                       # corona colour = the chosen final version (hdr_composite --strength=0.95)


def label(img_rgb8, text):
    im = Image.fromarray(img_rgb8)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 * len(text) + 10, 20], fill=(0, 0, 0))
    d.text((5, 4), text, fill=(255, 255, 0))
    return im


def main():
    aln = json.load(open(os.path.join(ROOT, '05_aligned', 'alignment.json'), encoding='utf-8'))
    gd = os.path.join(ROOT, '06_HDR_output', REF_GROUP)
    mj = json.load(open(os.path.join(gd, f'{REF_GROUP}_merge.json'), encoding='utf-8'))
    pj = json.load(open(os.path.join(gd, f'{REF_GROUP}_process.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']; s0 = pj['s0']
    od = os.path.join(ROOT, '06_HDR_output', 'gif'); os.makedirs(od, exist_ok=True)
    M_s = (C.SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
    # same colour as the chosen final images: the white-balance gains of HDR01 at COLOUR_STRENGTH (from its json)
    cj = json.load(open(os.path.join(gd, f'{REF_GROUP}_composite_wb{int(round(COLOUR_STRENGTH * 100)):03d}.json'),
                        encoding='utf-8'))
    M_s = (np.diag(cj['white_balance_gains_sRGB_linear']) @ M_s).astype(np.float32)

    frames = sorted(int(k) for k, v in aln['frames'].items() if v['set'] == 'totality' and int(k) not in EXCLUDE)
    def near(t, ts): return any(abs(t - x) / x < 0.05 for x in ts)

    # ---- curve for GIF 1, from the HDR (same for every frame)
    A = tifffile.imread(os.path.join(gd, f'{REF_GROUP}_A_linear_32f.tif')).astype(np.float32)
    h, w = A.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]; rr = np.hypot(xx - cx, yy - cy)
    As = A @ M_s.T
    top = float(np.percentile(As[(rr > 1.03 * R) & (rr < 1.10 * R)].max(axis=1), TOP_PCT))
    black = np.median(As[rr < VEIL_R * R], axis=0).astype(np.float32)      # sky veil in front of the moon = black
    kk = K_FRAC * top
    del As
    # top prominence: largest connected part of the composite prominence mask
    pm = tifffile.imread(os.path.join(gd, 'composite', f'{REF_GROUP}_mask_prominence_16bit.tif')) > 32767
    n_, lab, st, cen = cv2.connectedComponentsWithStats(pm.astype(np.uint8))
    i = 1 + int(np.argmax(st[1:, 4])); pcx, pcy = cen[i]
    ph = int(PROM_HALF_R * R)
    psl = (slice(int(pcy) - ph, int(pcy) + ph), slice(int(pcx) - ph, int(pcx) + ph))
    prom_hi = float(np.percentile((A[psl] @ M_s.T)[..., 0], 99.7))
    prom_lo = float(np.percentile((A[psl] @ M_s.T)[..., 0], 30))
    del A, rr, yy, xx
    hw = int(HALF_R * R)
    wsl = (slice(int(cy) - hw, int(cy) + hw), slice(int(cx) - hw, int(cx) + hw))

    g1, g2, used1, used2 = [], [], [], []
    for n in frames:
        fr = aln['frames'][str(n)]; t = fr['exposure_s']
        if not (near(t, WHOLE_EXPOSURES) or near(t, PROM_EXPOSURES)):
            continue
        S = tifffile.imread(os.path.join(ROOT, '05_aligned', 'totality', f'WZP{n:05d}.tif')).astype(np.float32)
        tm = fr['time_mid'][11:21]                     # camera clock hh:mm:ss.s
        txt = f'{n}  t={t:.4g}s  {tm}'
        if near(t, WHOLE_EXPOSURES):
            rad = cv2.GaussianBlur(S[wsl] / t, (0, 0), WHOLE_DENOISE) @ M_s.T - black
            v = np.clip(np.arcsinh(np.maximum(rad, 0) / kk) / np.arcsinh(top / kk), 0, 1) ** 1.2
            v8 = cv2.resize((v * 255 + 0.5).astype(np.uint8), (WHOLE_PX, WHOLE_PX), interpolation=cv2.INTER_AREA)
            g1.append(label(v8, txt)); used1.append(n)
        if near(t, PROM_EXPOSURES):
            rad = cv2.GaussianBlur(S[psl] / t, (0, 0), PROM_DENOISE) @ M_s.T
            rad = np.maximum(rad, 0); mx = np.maximum(rad.max(axis=2, keepdims=True), 1e-9)
            d = np.clip((mx - prom_lo) / (prom_hi - prom_lo), 0, 1)          # brightest channel drives, hue kept
            v = (d * np.clip(rad / mx, 0, 1)) ** (1 / 2.2)
            v8 = cv2.resize((v * 255 + 0.5).astype(np.uint8), None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
            g2.append(label(v8, txt)); used2.append(n)
        del S
        print(n, 'ok', flush=True)
    for name, seq in (('totality_moon_motion.gif', g1), ('prominence_zoom.gif', g2)):
        seq[0].save(os.path.join(od, name), save_all=True, append_images=seq[1:], duration=FRAME_MS, loop=0, optimize=True)
    H.save_json(os.path.join(od, 'make_gif.json'), dict(
        whole_frames=used1, prominence_frames=used2, moon_centre=[cx, cy], R=R, s0=s0, top=top,
        prominence_centre=[float(pcx), float(pcy)], prom_lo=prom_lo, prom_hi=prom_hi,
        params=dict(EXCLUDE=sorted(EXCLUDE), WHOLE_EXPOSURES=WHOLE_EXPOSURES, PROM_EXPOSURES=PROM_EXPOSURES,
                    HALF_R=HALF_R, WHOLE_PX=WHOLE_PX, TOP_PCT=TOP_PCT, VEIL_R=VEIL_R, K_FRAC=K_FRAC,
                    WHOLE_DENOISE=WHOLE_DENOISE, PROM_HALF_R=PROM_HALF_R, ZOOM=ZOOM,
                    PROM_DENOISE=PROM_DENOISE, FRAME_MS=FRAME_MS, COLOUR_STRENGTH=COLOUR_STRENGTH), method=__doc__))
    print('done', len(used1), len(used2))


if __name__ == '__main__':
    main()
