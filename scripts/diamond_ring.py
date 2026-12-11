"""
Diamond ring / Baily's beads image in the "natural glow" style (user's reference, 2026-12-04): black sky, black moon,
the bright crescent and beads white, the corona as a soft warm glow around the moon, but stronger (brighter, further
out) than in the reference. Fixed parameters, reproducible. Viewing / final-picture product from the HDR.

Input : 06_HDR_output/<GROUP>/<GROUP>_A_linear_32f.tif (unprocessed HDR, linear ProPhoto, camera white balance),
        <GROUP>_merge.json (moon centre, R), composite/<GROUP>_mask_moon_16bit.tif
Method (NO local contrast / structure enhancement: one global curve, so it looks like a single exposure):
  1. sRGB-linear; colour = camera white balance x (white-balance gains at COLOUR_STRENGTH, from the
     <GROUP>_composite_wbNNN.json written by hdr_composite.py --strength=...; 0 = camera colour)
  2. black point per channel = median of the far sky (SKY_ZONE x R): the glare-lit sky becomes black
  3. luminance Y; D = asinh(Y / k) / asinh(Y_TOP / k), k = K_FRAC x Y_TOP, Y_TOP = luminance of the crescent
     (TOP_PCT percentile in the limb zone). Smaller K_FRAC = stronger corona (lifts the faint glow)
  4. colour: chromaticity (gamut fit as in hdr_composite.py), D^1.8 drives the brightest channel;
     from WHITE_D[0] to WHITE_D[1] the colour goes smoothly to white (the crescent / beads, saturated anyway)
  5. moon black: x (1 - mask_moon); for a single frame (beads_08775.py) instead: smooth glare on that frame's own
     moon disk subtracted where a pixel is about the glare level (moon_glare, GLARE_* constants)
Output: 06_HDR_output/diamond_ring/<GROUP>_ring_<tag>_16bit.tif (ProPhoto g1.8, full canvas), _32f.tif (linear),
        _full_sRGB.jpg, _crop_sRGB.jpg (+-CROP_R x R), <GROUP>_ring_<tag>.json
"""
import os, sys, json
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H
import hdr_composite as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GROUP = 'HDR05_C3_8776-8781'            # beads visible (08781, 1/1000 s) + the corona of the longer frames
SKY_ZONE = (4.5, 5.5)                   # x R
TOP_ZONE = (0.98, 1.05)                 # x R: limb zone where the crescent is
TOP_PCT = 99.9
K_FRAC = 0.004                          # asinh softening (fraction of Y_TOP): corona lifted, "stronger" than the reference
CHROMA_SMOOTH = 1.5
WHITE_D = (0.80, 0.97)
CROP_R = 3.5
FULL_W = 3500
GLARE_INNER = 40.0                      # single frame: moon glare taken from the disk inside R - 40 px (smeared crescent outside)
GLARE_SIGMA = 40.0                      # px, smoothness of the glare model
GLARE_INSET, GLARE_EDGE = 3.0, 6.0      # glare subtracted up to 3 px inside the limb, 6 px ramp
GLARE_BRIGHT, GLARE_GROW = 5.0, 24     # > 5 x the disk median (+ 24 px around) is crescent, not glare
GLARE_KEEP = (1.5, 4.0)                # pixel / glare: <= 1.5 glare removed fully, >= 4 kept unchanged


def moon_glare(c, mcx, mcy, mR):
    """Smooth glare on the moon disk of a single frame (sRGB-linear c, after the black point), per channel:
    normalized Gaussian convolution (sigma GLARE_SIGMA px) of the data inside R - GLARE_INNER px (4x binned), which
    also extends it smoothly to the limb. The bright crescent, beads and chromosphere sit in the last GLARE_INNER px
    and are much smaller than GLARE_SIGMA, so they stay. Returns (Gc, weight, info): weight 1 inside the disk,
    GLARE_INSET px inside the limb, GLARE_EDGE px ramp."""
    h, w = c.shape[:2]
    b = 4
    pad = int(3 * GLARE_SIGMA)
    x0 = max((int(mcx - mR) - pad) // b * b, 0); x1 = min((int(mcx + mR) + pad) // b * b + b, w // b * b)
    y0 = max((int(mcy - mR) - pad) // b * b, 0); y1 = min((int(mcy + mR) + pad) // b * b + b, h // b * b)
    cs = c[y0:y1, x0:x1].reshape((y1 - y0) // b, b, (x1 - x0) // b, b, 3).mean(axis=(1, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:cs.shape[0], 0:cs.shape[1]].astype(np.float32)
    rb = np.hypot(x0 + (xx + 0.5) * b - mcx, y0 + (yy + 0.5) * b - mcy)
    disk = rb < mR - GLARE_INNER
    Ys = cs @ C.SRGB_Y
    thr = GLARE_BRIGHT * float(np.median(Ys[disk]))      # smeared crescent / beads reaching into the disk: not glare
    bright = cv2.dilate((Ys > thr).astype(np.uint8), np.ones((2 * GLARE_GROW // b + 1,) * 2, np.uint8)) > 0
    valid = (disk & ~bright).astype(np.float32)
    sb = GLARE_SIGMA / b
    den = cv2.GaussianBlur(valid, (0, 0), sb)
    Gb = cv2.GaussianBlur(cs * valid[..., None], (0, 0), sb) / np.maximum(den, 1e-3)[..., None]
    Gc = np.zeros((h, w, 3), np.float32); wt = np.zeros((h, w), np.float32)
    Gc[y0:y1, x0:x1] = np.maximum(cv2.resize(Gb, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR), 0)
    Y2, X2 = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    t = np.clip((mR - GLARE_INSET - np.hypot(X2 - mcx, Y2 - mcy)) / GLARE_EDGE, 0, 1)
    wt[y0:y1, x0:x1] = t * t * (3 - 2 * t)
    info = dict(centre=[mcx, mcy], R=mR, bright_threshold=thr, bright_px_binned=int((disk & bright).sum()), G_median_Y=float(np.median((Gc @ C.SRGB_Y)[wt > 0.99])),
                min_den_at_limb=float(den[(rb > mR - 10) & (rb < mR)].min()))
    return Gc, wt, info


def render(strength, A=None, name=None, source=None, moon_mask=True, glare_moon=None):
    """A: optional linear ProPhoto radiance array instead of the group's HDR (e.g. one aligned frame / t), same canvas;
    name: output base name (default <GROUP>_ring_<tag>); source: text for the json;
    moon_mask: False = step 5 off (for a single frame whose moon is not where the group's moon mask is);
    glare_moon: (cx, cy, R) of that frame's own moon -> the smooth glare on the moon disk is subtracted (moon_glare),
    so the moon is black but the (smeared) crescent and chromosphere at the limb, far brighter, stay."""
    gd = os.path.join(ROOT, '06_HDR_output', GROUP)
    mj = json.load(open(os.path.join(gd, f'{GROUP}_merge.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']
    M_s = (C.SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
    gains = [1.0, 1.0, 1.0]
    if strength > 0:
        k = int(round(strength * 100))
        cj = json.load(open(os.path.join(gd, f'{GROUP}_composite_wb{k:03d}.json'), encoding='utf-8'))
        gains = cj['white_balance_gains_sRGB_linear']
    M = (np.diag(gains) @ M_s).astype(np.float32)
    if A is None:
        A = tifffile.imread(os.path.join(gd, f'{GROUP}_A_linear_32f.tif')).astype(np.float32)
    c = A @ M.T
    del A
    h, w = c.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); rr = np.hypot(xx - cx, yy - cy)
    black = np.median(c[(rr > SKY_ZONE[0] * R) & (rr < SKY_ZONE[1] * R)], axis=0).astype(np.float32)
    c = c - black
    ginfo = None
    if glare_moon is not None:
        Gc, gw, ginfo = moon_glare(c, *glare_moon)
        # only where the pixel is about the glare level: features much brighter than the glare (crescent, beads,
        # chromosphere) are kept. q = Y / Y_glare; fraction removed 1 - smoothstep(q, GLARE_KEEP) (monotonic in Y)
        YG = np.maximum(Gc @ C.SRGB_Y, 1e-9)
        q = np.clip(((c @ C.SRGB_Y) / YG - GLARE_KEEP[0]) / (GLARE_KEEP[1] - GLARE_KEEP[0]), 0, 1)
        c = c - (gw * (1 - q * q * (3 - 2 * q)))[..., None] * Gc
        ginfo['keep_ratio'] = GLARE_KEEP
        del Gc, gw, YG, q
    Y = np.maximum(c @ C.SRGB_Y, 0)
    y_top = float(np.percentile(Y[(rr > TOP_ZONE[0] * R) & (rr < TOP_ZONE[1] * R)], TOP_PCT))
    kk = K_FRAC * y_top
    D = np.clip(np.arcsinh(Y / kk) / np.arcsinh(y_top / kk), 0, 1).astype(np.float32)
    # colour (same gamut handling as hdr_composite.py), brightest channel driven
    cs = cv2.GaussianBlur(c, (0, 0), CHROMA_SMOOTH)
    Yc = (cs @ C.SRGB_Y)[..., None]
    with np.errstate(invalid='ignore', divide='ignore'):
        f_lo = np.where(cs < 0, Yc / (Yc - cs), 1.0)
    fac = np.clip(np.nan_to_num(f_lo.min(axis=2), nan=1.0), 0, 1)
    cs = np.maximum(Yc + fac[..., None] * (cs - Yc), 0)
    mx = cs.max(axis=2, keepdims=True)
    ratio = np.clip(np.nan_to_num(np.where(mx > 0, cs / mx, 1.0), nan=1.0), 0, 1).astype(np.float32)
    del cs, Yc, f_lo, mx
    t = np.clip((D - WHITE_D[0]) / (WHITE_D[1] - WHITE_D[0]), 0, 1); wt = (t * t * (3 - 2 * t))[..., None]
    ratio = ratio * (1 - wt) + wt
    if moon_mask:
        mm = tifffile.imread(os.path.join(gd, 'composite', f'{GROUP}_mask_moon_16bit.tif')).astype(np.float32) / 65535
        D = D * (1 - mm)
    lin_s = (D ** 1.8)[..., None] * ratio
    lin = np.clip(lin_s @ np.linalg.inv(M_s).T.astype(np.float32), 0, None)
    od = os.path.join(ROOT, '06_HDR_output', 'diamond_ring'); os.makedirs(od, exist_ok=True)
    tag = 'camera' if strength == 0 else f'wb{int(round(strength * 100)):03d}'
    base = os.path.join(od, f'{name or GROUP + "_ring"}_{tag}')
    H.write_tiff(base + '_32f.tif', lin.astype(np.float32), gamma=1.0, flip=0, description=f'{GROUP} diamond ring, linear ProPhoto')
    H.write_tiff(base + '_16bit.tif', np.round(np.minimum(lin, 1) ** (1 / 1.8) * 65535).astype(np.uint16), gamma=1.8,
                 flip=0, description=f'{GROUP} diamond ring, ProPhoto gamma 1.8')
    s = np.clip(lin_s, 0, 1); s = np.where(s <= 0.0031308, 12.92 * s, 1.055 * s ** (1 / 2.4) - 0.055)
    v = (s * 255 + 0.5).astype(np.uint8)[..., ::-1]
    cv2.imwrite(base + '_full_sRGB.jpg', cv2.resize(v, (FULL_W, int(round(h * FULL_W / w))), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    hc = int(CROP_R * R)
    cv2.imwrite(base + '_crop_sRGB.jpg', v[max(int(cy) - hc, 0):int(cy) + hc, max(int(cx) - hc, 0):int(cx) + hc],
                [cv2.IMWRITE_JPEG_QUALITY, 92])
    H.save_json(base + '.json', dict(group=GROUP, source=source or f'{GROUP} HDR (A)', colour_strength=strength, gains_sRGB_linear=gains,
                                     black_sRGB_linear=black.tolist(), y_top=y_top, k=kk, centre=[cx, cy], R=R, moon_mask=moon_mask, moon_glare=ginfo,
                                     params=dict(SKY_ZONE=SKY_ZONE, TOP_ZONE=TOP_ZONE, TOP_PCT=TOP_PCT, K_FRAC=K_FRAC,
                                                 CHROMA_SMOOTH=CHROMA_SMOOTH, WHITE_D=WHITE_D, CROP_R=CROP_R),
                                     method=__doc__))
    print(tag, 'done  y_top=%.4g k=%.4g' % (y_top, kk), flush=True)


if __name__ == '__main__':
    for a in (sys.argv[1:] or ['0.95']):          # the chosen final colour (user 2026-12-04)
        render(float(a))
