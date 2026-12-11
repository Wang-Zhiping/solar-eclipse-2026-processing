"""
Dust flats (sensor dust shadows), measured from the eclipse frames themselves. Deterministic, fixed parameters.

Why (found 2026-12-04, user: "the background does not look perfectly aligned"):
  The sensor carries dust shadows: round dark blobs 25-45 px wide, 1-8 % deep. They are fixed to the SENSOR, the
  frames are aligned on the SUN, and the camera drifted ~10 px during totality (shift_raw_px in alignment.json).
  So in the aligned frames every dust shadow sits at a slightly different place, and the HDR merge stacks them into
  smeared / doubled blobs: the background looks "not aligned". (Tile phase correlation between aligned frames moved
  exactly by the difference of their shift_raw_px: the background texture is sensor-fixed, not sun-fixed.)

TWO flats: in the third-contact frames the background is glare scattered inside the lens, which reaches the sensor
  from other directions than image-forming light, so the same dust casts its shadow 2-5 px elsewhere (measured shadow
  centroids, 2026-12-04; a first flat built from both kinds of frame, dominated by the bright C3 glare, left
  dark/bright crescents in HDR01). So: flat 'totality' from long totality exposures (sky + corona light), used for the
  totality groups; flat 'c3' from third-contact glare frames, used for the C3 groups.

Method (all in RAW = sensor coordinates, flip 0 for every frame):
  per source: green channel g, usable mask m (saturation weight 1, g > G_MIN, outside EXCL_R x R of the sun/moon
           centre), local background bg = masked Gaussian (BG_SIGMA) of g, hp = log(g / bg)
  1. detection (both kinds together): weighted mean of hp (weight = m * g: photon count), smoothed DET_SMOOTH px;
     dust = connected regions with hp < -DET_THR, area >= MIN_AREA, roundness (area / bounding-ellipse area) >=
     MIN_FILL, centre further than DET_R_MIN x R from the sun and BORDER px from the image edge;
     each region dilated by DILATE px (covers the 2-5 px offset between the kinds) -> dust mask
  2. measurement, per kind: background recomputed WITHOUT the dust mask (masked Gaussian, i.e. interpolated across
     the blob), ratio_i = g / bg_i, F = weighted mean of ratio_i (weight m * g), smoothed F_SMOOTH px;
     F = 1 outside the dust mask, with a FEATHER px smooth transition. Neutral (same for R, G, B): dust shadows
     are geometric shadows of out-of-focus particles
Use: hdr_lib.dust_flat_aligned(shift, kind) moves F to an aligned frame (aligned(x) = raw(x - shift_raw_px)),
     hdr_merge.py divides every frame by it. Within DET_R_MIN x R of the sun F = 1 (make_gif / beads crops unaffected).
Output: 05_aligned/dust_flat_<kind>_32f.tif (float32, sensor coordinates), dust_flat_<kind>_preview.png, dust_flat.json
"""
import os, sys, json
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, '01_RAW_original')
AL = os.path.join(ROOT, '05_aligned')
SOURCES = {'totality': [8755, 8757, 8759, 8762, 8764, 8771, 8773],     # 1/4 s, 1 s, 4 s totality frames
           'c3': [8780, 8776, 8783, 8788]}                            # third-contact glare frames without lens ghost
G_MIN = 0.003
EXCL_R = 1.35          # x R around the moon centre of the frame
BG_SIGMA = 40.0        # px, local background
DET_SMOOTH = 3.0
DET_THR = 0.006        # log units (0.6 %)
MIN_AREA = 150         # px
MIN_FILL = 0.55
DILATE = 12            # px
F_SMOOTH = 1.5
FEATHER = 6.0
F_CLIP = (0.85, 1.05)
DET_R_MIN = 2.2        # x R: no detection closer to the sun (corona structure / prominences there are sun-fixed,
                       # a first run 2026-12-04 found a false "blob" ring at 1.35-1.6 R)
BORDER = 40            # px: no detection at the image edge (vignetting gradient)


def nblur(x, m, s):
    return cv2.GaussianBlur(x * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-6)


def main():
    aln = json.load(open(os.path.join(AL, 'alignment.json'), encoding='utf-8'))
    allsrc = [n for k in SOURCES for n in SOURCES[k]]
    mfs = [aln['frames'][str(n)]['moon_fit'] for n in allsrc]
    sun = [float(np.mean([m['cx'] for m in mfs])), float(np.mean([m['cy'] for m in mfs])),
           float(np.mean([m['R'] for m in mfs]))]           # sensor position of the sun (moves < 12 px)
    data = {}
    for n in allsrc:
        rgb, w, meta = H.decode_linear(os.path.join(RAW, f'WZP{n:05d}.ARW'))
        assert meta['flip'] == 0
        g = rgb[..., 1].astype(np.float32); del rgb
        mf = aln['frames'][str(n)]['moon_fit']
        h, wd = g.shape
        yy, xx = np.ogrid[0:h, 0:wd]
        far = np.hypot(xx - mf['cx'], yy - mf['cy']) > EXCL_R * mf['R']
        m = ((w > 0.999) & (g > G_MIN) & far).astype(np.float32)
        m = cv2.erode(m, np.ones((9, 9), np.uint8))
        data[n] = (g, m)
        print(n, 'usable %.3f' % m.mean(), flush=True)
    # 1. detection, all sources
    num = 0; den = 0
    for n, (g, m) in data.items():
        bg = nblur(g, m, BG_SIGMA)
        hp = np.log(np.maximum(g, 1e-6) / np.maximum(bg, 1e-6)) * m
        wt = m * g
        num = num + hp * wt; den = den + wt
    hp = np.where(den > 0, num / np.maximum(den, 1e-12), 0).astype(np.float32)
    cover = (den > 0).astype(np.float32)
    hps = nblur(hp, cover, DET_SMOOTH) * cover
    cand = (hps < -DET_THR).astype(np.uint8)
    nl, lab, st, cen = cv2.connectedComponentsWithStats(cand)
    dust = np.zeros_like(cand); blobs = []
    for i in range(1, nl):
        x, y, bw, bh, area = st[i]
        if area < MIN_AREA:
            continue
        if np.hypot(cen[i][0] - sun[0], cen[i][1] - sun[1]) < DET_R_MIN * sun[2]:
            continue
        if x < BORDER or y < BORDER or x + bw > hp.shape[1] - BORDER or y + bh > hp.shape[0] - BORDER:
            continue
        fill = area / (np.pi / 4 * bw * bh)
        if fill < MIN_FILL or max(bw, bh) > 3 * min(bw, bh) or max(bw, bh) > 120:
            continue
        dust[lab == i] = 1
        blobs.append(dict(x=float(cen[i][0]), y=float(cen[i][1]), w=int(bw), h=int(bh), area=int(area)))
    dust = cv2.dilate(dust, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE + 1, 2 * DILATE + 1)))
    print('dust blobs', len(blobs), flush=True)
    keep = 1 - dust.astype(np.float32)
    a = cv2.GaussianBlur(dust.astype(np.float32), (0, 0), FEATHER / 2)
    a = np.clip(a * 2, 0, 1)
    # 2. measurement per kind
    out = {}
    for kind, src in SOURCES.items():
        num = 0; den = 0
        for n in src:
            g, m = data[n]
            bg = nblur(g, m * keep, BG_SIGMA)
            wt = m * g
            num = num + (g / np.maximum(bg, 1e-6)) * wt; den = den + wt
        F = np.where(den > 0, num / np.maximum(den, 1e-12), 1).astype(np.float32)
        F = nblur(F, (den > 0).astype(np.float32), F_SMOOTH)
        F = np.clip(1 + (F - 1) * a * (den > 0), *F_CLIP).astype(np.float32)
        tifffile.imwrite(os.path.join(AL, f'dust_flat_{kind}_32f.tif'), F)
        v = np.clip((F - 0.94) / 0.08, 0, 1)
        cv2.imwrite(os.path.join(AL, f'dust_flat_{kind}_preview.png'),
                    (cv2.resize(v, (F.shape[1] // 4, F.shape[0] // 4), interpolation=cv2.INTER_AREA) * 255).astype(np.uint8))
        for b in blobs:
            b[f'depth_pct_{kind}'] = float(100 * (1 - F[int(b['y']), int(b['x'])]))
        out[kind] = dict(sources=src, F_min=float(F.min()))
        print(kind, 'F_min=%.4f' % F.min(), flush=True)
    old = os.path.join(AL, 'dust_flat_32f.tif')       # single flat of the first version (2026-12-04), superseded
    if os.path.exists(old):
        os.remove(old)
    H.save_json(os.path.join(AL, 'dust_flat.json'), dict(
        flats=out, n_blobs=len(blobs), blobs=blobs, sun_sensor=sun,
        params=dict(G_MIN=G_MIN, EXCL_R=EXCL_R, BG_SIGMA=BG_SIGMA, DET_SMOOTH=DET_SMOOTH, DET_THR=DET_THR,
                    MIN_AREA=MIN_AREA, MIN_FILL=MIN_FILL, DILATE=DILATE, F_SMOOTH=F_SMOOTH, FEATHER=FEATHER,
                    F_CLIP=F_CLIP, DET_R_MIN=DET_R_MIN, BORDER=BORDER), method=__doc__))
    print('done')


if __name__ == '__main__':
    main()
