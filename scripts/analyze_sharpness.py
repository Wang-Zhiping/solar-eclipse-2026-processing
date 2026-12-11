"""
Per-frame sharpness / shake analysis on LINEAR raw data (no demosaic, no tone curve).

Input  : Sony ARW files (read-only).
Data   : one green Bayer sub-array (G1), black-subtracted, divided by (white - black)
         -> linear, 0..1, 1 = sensor saturation. Pixel scale of this sub-array = 2 sensor px.
Metrics per frame
  - peak / saturation statistics
  - moon disk centre + radius (dark disk inside bright ring), when a ring is visible
  - limb edge width (10-90 % rise, in sensor px) in 72 directions around the limb
  - fit  w(theta)^2 = w0^2 + (L cos(theta-phi))^2  ->  L = blur length (sensor px), phi = blur direction
  - global edge sharpness S = p99.5(|grad|) / p99.9(I)   (works without a ring, e.g. crescents)
Outputs: CSV + per-frame limb crops for visual checking.
"""
import sys, os, csv, json, math
import numpy as np, rawpy, cv2, exifread
from fractions import Fraction



def exif(p):
    with open(p, 'rb') as f:
        t = exifread.process_file(f, details=False)
    def num(k):
        v = t[k].values[0]
        return float(Fraction(v.num, v.den)) if hasattr(v, 'num') else float(v)
    return dict(datetime=str(t['EXIF DateTimeOriginal']), subsec=str(t.get('EXIF SubSecTimeOriginal', '0')),
                exposure_s=num('EXIF ExposureTime'), fnumber=num('EXIF FNumber'), iso=str(t.get('EXIF ISOSpeedRatings')))


def green(r):
    raw = r.raw_image_visible.astype(np.float32)
    cols = r.raw_colors_visible
    # first green site of the 2x2 pattern
    pat = cols[:2, :2]
    gy, gx = [(y, x) for y in range(2) for x in range(2) if pat[y, x] == 1][0]
    g = raw[gy::2, gx::2]
    bl = float(np.mean(r.black_level_per_channel))
    wl = float(r.white_level)
    return (g - bl) / (wl - bl), r.sizes.flip


def find_moon(g):
    """Dark disk surrounded by bright ring. Returns (cx, cy, R) in G-array px or None."""
    small = cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    hi = np.percentile(small, 99.9)
    if hi <= 0:
        return None
    m = (small > 0.15 * hi).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    ring = (lab == k).astype(np.uint8)
    # holes inside the ring = moon
    inv = 1 - ring
    n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(inv)
    best = None
    for j in range(1, n2):
        x, y, w, h, a = st2[j]
        if x == 0 or y == 0 or x + w >= inv.shape[1] or y + h >= inv.shape[0]:
            continue  # touches border -> background, not the moon
        if a < 1500 or abs(w - h) > 0.25 * max(w, h):
            continue
        if best is None or a > best[2]:
            best = (cen2[j][0], cen2[j][1], a)
    if best is None:
        return None
    cx, cy = best[0] * 4 + 1.5, best[1] * 4 + 1.5
    R = math.sqrt(best[2] / math.pi) * 4
    # refine: radius of max radial derivative, averaged over angles
    return refine(g, cx, cy, R)


def radial_profiles(g, cx, cy, R, nang=360, r0=0.80, r1=1.20, dr=0.25):
    rs = np.arange(r0 * R, r1 * R, dr, dtype=np.float32)
    th = np.linspace(0, 2 * np.pi, nang, endpoint=False, dtype=np.float32)
    X = (cx + np.cos(th)[:, None] * rs[None, :]).astype(np.float32)
    Y = (cy + np.sin(th)[:, None] * rs[None, :]).astype(np.float32)
    P = cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return th, rs, P


def refine(g, cx, cy, R):
    for _ in range(3):
        th, rs, P = radial_profiles(g, cx, cy, R, nang=180)
        D = np.gradient(cv2.GaussianBlur(P, (0, 0), sigmaX=6, sigmaY=0.01), axis=1)
        rpk = rs[np.argmax(D, axis=1)]
        good = np.max(D, axis=1) > 0.2 * np.percentile(np.max(D, axis=1), 90)
        if good.sum() < 40:
            return None
        # least-squares circle through limb points
        xs = cx + np.cos(th[good]) * rpk[good]; ys = cy + np.sin(th[good]) * rpk[good]
        Am = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
        sol, *_ = np.linalg.lstsq(Am, xs ** 2 + ys ** 2, rcond=None)
        cx, cy = sol[0], sol[1]; R = math.sqrt(sol[2] + cx ** 2 + cy ** 2)
    return cx, cy, R


def edge_widths(g, cx, cy, R, nsec=72):
    th, rs, P = radial_profiles(g, cx, cy, R, nang=nsec * 7, r0=0.90, r1=1.10, dr=0.1)
    P = P.reshape(nsec, 7, -1).mean(axis=1)        # average 7 rays per 5 deg sector
    th = th.reshape(nsec, 7).mean(axis=1)
    out = []
    i_in = (rs < 0.95 * R)
    # noise of the dark moon interior (per 5-deg sector average), robust
    inner = P[:, i_in]
    sig = 1.4826 * np.median(np.abs(inner - np.median(inner, axis=1, keepdims=True))) + 1e-7
    for k in range(nsec):
        p = P[k]
        lo = np.median(p[i_in])
        # outer level: max within 25 G-px outside the limb
        win = (rs > R - 6) & (rs < R + 25)
        hi = p[win].max()
        if hi - lo < 25 * sig:        # too little contrast vs noise -> skip sector
            out.append(np.nan); continue
        f = (p - lo) / (hi - lo)
        ipk = np.where(win)[0][np.argmax(p[win])]
        j = ipk
        while j > 0 and f[j] > 0.9: j -= 1
        r90 = rs[j]
        while j > 0 and f[j] > 0.1: j -= 1
        r10 = rs[j]
        out.append((r90 - r10) * 2.0)  # G-array px -> sensor px
    return th, np.array(out)


def fit_blur(th, w):
    ok = np.isfinite(w)
    if ok.sum() < 24:   # need angular coverage (>= ~120 deg) to separate blur direction
        return dict(w0=np.nan, L=np.nan, phi_deg=np.nan, n_sectors=int(ok.sum()))
    t, y = th[ok], w[ok] ** 2
    M = np.c_[np.ones_like(t), np.cos(2 * t), np.sin(2 * t)]
    # robust: two passes, drop >3 MAD outliers (prominences can fake wide edges)
    for _ in range(2):
        c, *_ = np.linalg.lstsq(M, y, rcond=None)
        res = y - M @ c
        mad = np.median(np.abs(res - np.median(res))) + 1e-9
        keep = np.abs(res) < 3 * 1.4826 * mad
        M, y, t = M[keep], y[keep], t[keep]
    a, b, cc = c
    amp = math.hypot(b, cc)
    L = math.sqrt(max(2 * amp, 0)); w0 = math.sqrt(max(a - amp, 0))
    phi = 0.5 * math.degrees(math.atan2(cc, b)) % 180
    return dict(w0=w0, L=L, phi_deg=phi, n_sectors=int(len(t)))


def global_sharp(g):
    gb = cv2.GaussianBlur(g, (0, 0), 0.7)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3) / 8
    peak = min(np.percentile(g, 99.9), 1.0)
    mag = np.hypot(gx, gy)
    return dict(S=float(np.percentile(mag, 99.5) / (peak + 1e-9)),
                Sx=float(np.percentile(np.abs(gx), 99.5) / (peak + 1e-9)),
                Sy=float(np.percentile(np.abs(gy), 99.5) / (peak + 1e-9)))


def to_display(img, flip):
    # rawpy flip codes: 0 none, 3 180, 5 90 CCW, 6 90 CW
    if flip == 3: return cv2.rotate(img, cv2.ROTATE_180)
    if flip == 5: return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flip == 6: return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


T0 = None          # time origin (s), set in main
R_MOON = 224.6     # moon radius in G-array px, measured on the sharp 1/15 s totality burst
TRACK = None       # linear moon-centre track cx(t), cy(t)


def tsec(e):
    import datetime as dt
    d = dt.datetime.strptime(e['datetime'], '%Y:%m:%d %H:%M:%S')
    return (d - T0).total_seconds() + int(e['subsec'] or 0) / 10 ** len(e['subsec'] or '0')


def main():
  global T0, TRACK
  import datetime as dt
  SRC, OUT, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
  track_csv = sys.argv[5]   # CSV from a first pass, to fit the moon track
  T0 = dt.datetime(2026, 8, 12, 19, 0, 0)
  tr = [r for r in csv.DictReader(open(track_csv)) if r.get('R') and 0.99 * R_MOON < float(r['R']) < 1.01 * R_MOON
        and float(r.get('L') or 99) < 3.5]
  tt = np.array([tsec(r) for r in tr])
  TRACK = {k: np.polyfit(tt, [float(r[k]) for r in tr], 1)[::-1] for k in ('cx', 'cy')}
  res = {k: np.std([float(r[k]) for r in tr] - (TRACK[k][0] + TRACK[k][1] * tt)) for k in ('cx', 'cy')}
  print(f'moon track from {len(tr)} frames: residual rms cx={res["cx"]:.2f} cy={res["cy"]:.2f} G-px', flush=True)
  os.makedirs(os.path.join(OUT, 'crops'), exist_ok=True)
  rows = []
  for n in range(A, B + 1):
    p = os.path.join(SRC, f'WZP{n:05d}.ARW')
    if not os.path.exists(p):
        continue
    e = exif(p)
    with rawpy.imread(p) as r:
        g, flip = green(r)
    row = dict(file=os.path.basename(p), **e, flip=flip,
               peak=float(g.max()), p999=float(np.percentile(g, 99.9)),
               sat_frac=float((g > 0.98).mean()))
    row.update(global_sharp(g))
    t = tsec(e)
    moon = find_moon(g)
    src_c = 'measured'
    if not moon or not (0.97 * R_MOON < moon[2] < 1.03 * R_MOON):
        # no clean dark disk (short exposure, diamond ring, filter): use moon track fitted on totality frames
        moon = (TRACK['cx'][0] + TRACK['cx'][1] * t, TRACK['cy'][0] + TRACK['cy'][1] * t, R_MOON)
        src_c = 'track'
    cx, cy, R = moon
    th, w = edge_widths(g, cx, cy, R)
    okw = np.isfinite(w)
    row.update(t_s=t, centre_from=src_c, cx=cx, cy=cy, R=R,
               w_median=float(np.nanmedian(w)) if okw.any() else np.nan,
               w_max=float(np.nanmax(w)) if okw.any() else np.nan)
    row.update(fit_blur(th, w))
    c0, c1 = int(cx), int(cy); h = int(R * 1.35)
    crop = g[max(c1 - h, 0):c1 + h, max(c0 - h, 0):c0 + h]
    # display crop: asinh stretch relative to frame p99.9, for eyes only
    s = max(row['p999'], 1e-4)
    disp = np.arcsinh(np.clip(crop, 0, None) / s * 30) / np.arcsinh(30)
    disp = to_display((np.clip(disp, 0, 1) * 255).astype(np.uint8), flip)
    cv2.imwrite(os.path.join(OUT, 'crops', f'{n:05d}.png'), disp)
    rows.append(row)
    print(n, f"exp={e['exposure_s']:.4g}", f"S={row['S']:.3f}", f"L={row.get('L', float('nan')):.2f}", f"w0={row.get('w0', float('nan')):.2f}", flush=True)

  keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
  with open(os.path.join(OUT, f'sharpness_{A}_{B}.csv'), 'w', newline='') as f:
      w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
