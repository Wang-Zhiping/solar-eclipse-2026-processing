"""
Baily's beads / diamond ring from frame 08775 (user 2026-12-05). Fixed parameters, reproducible.

08775 (19:30:24.8, 1/60 s) is the closest sharp-enough frame to third contact: corona ring + a short very bright arc +
separate beads + pink chromosphere. It and 08774 were excluded from the HDR groups for shake (08775: diagonal smear,
moon fit rms 2.3 px vs ~1 px; 08774: double image, rms 10 px). The smear is 2-3 px: invisible at full-frame size.

1. Decode like align.py (H.decode_linear: linear, camera WB, ProPhoto, hot pixels, saturation weight) and register
   to the HDR05 frame of reference: LK (align.lk_translation) on the high-passed (C3_HP_SIGMA) log radiance in the limb
   annulus C3_ANNULUS x R against 08777, started from the moon-limb offset (the camera was bumped ~45 px) (same exposure 1/60 s, 2.7 s later, already aligned), both unsaturated,
   the crescent sector (+-EXCL_DEG around the HDR05 crescent) left out (the crescent grows in 2.7 s).
   -> 05_aligned/extra_C3_08775/WZP08775.tif + _w.tif, registration numbers in beads_08775.json
2. "Composite" version: HDR05 composite (corona, prominences, moon from the HDR05 frames 19:30:27-29) with the
   crescent / beads zone taken from 08775 instead of 08781 (hdr_composite.BEAD_FRAME_OVERRIDE; the zone also covers
   HDR05's own, later and longer crescent) -> 06_HDR_output/HDR05_C3_8776-8781/composite_wb095_beads08775/
   HDR05_C3_8776-8781_CS095_B08775_32f.tif / _16bit.tif
3. "Single frame" version (chosen): 08775 alone in the diamond_ring.py "glow" style (one global curve, colour 0.95),
   no HDR05 moon mask; the smooth glare on 08775's own moon disk subtracted (diamond_ring.moon_glare)
   -> 06_HDR_output/diamond_ring/08775_single_ring_wb095_*   (--single: only this step, from the aligned frame)
The frame has ~25 px diagonal motion blur (found at 100 %), so the composite version (2.) is an experiment only.
"""
import os, sys, json
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H
import align as AL
import hdr_composite as C
import diamond_ring as DR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAME = 8775
REF_FRAME = 8777
GROUP = 'HDR05_C3_8776-8781'
EXCL_DEG = 70.0
STRENGTH = 0.95
OUT_AL = os.path.join(ROOT, '05_aligned', 'extra_C3_08775')


def main():
    gd = os.path.join(ROOT, '06_HDR_output', GROUP)
    mj = json.load(open(os.path.join(gd, f'{GROUP}_merge.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']
    # crescent direction from HDR05's saturated-in-all-frames map
    clp = cv2.imread(os.path.join(gd, f'{GROUP}_clipped_all_frames.png'), cv2.IMREAD_GRAYSCALE) > 0
    e = 12; clp[:e] = clp[-e:] = False; clp[:, :e] = clp[:, -e:] = False
    ys, xs = np.nonzero(clp)
    ang_c = float(np.degrees(np.arctan2(np.median(ys) - cy, np.median(xs) - cx)))

    # ---- 1. decode + register
    rgb, w, meta = H.decode_linear(os.path.join(ROOT, '01_RAW_original', f'WZP{FRAME:05d}.ARW'))
    t = meta['exposure_s']
    aln = json.load(open(os.path.join(ROOT, '05_aligned', 'alignment.json'), encoding='utf-8'))
    rset = aln['frames'][str(REF_FRAME)]['set']; tr = aln['frames'][str(REF_FRAME)]['exposure_s']
    ref = tifffile.imread(os.path.join(ROOT, '05_aligned', rset, f'WZP{REF_FRAME:05d}.tif')).astype(np.float32)
    wref = cv2.imread(os.path.join(ROOT, '05_aligned', rset, f'WZP{REF_FRAME:05d}_w.tif'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    half = int(1.5 * R) + 40
    box = (slice(int(cy) - half, int(cy) + half), slice(int(cx) - half, int(cx) + half))
    yy, xx = np.mgrid[-half:half, -half:half].astype(np.float32)
    rr = np.hypot(xx, yy)
    da = (np.degrees(np.arctan2(yy, xx)) - ang_c + 180) % 360 - 180
    zone = (rr > AL.C3_ANNULUS[0] * R) & (rr < AL.C3_ANNULUS[1] * R) & (np.abs(da) > EXCL_DEG)
    Lr = AL.luminance(ref[box]) / tr; Lm = AL.luminance(rgb[box]) / t
    mr = ((wref[box] > 0.999) & zone).astype(np.float32); mm = ((w[box] > 0.999) & zone).astype(np.float32)
    hr = AL._highpass(np.maximum(Lr, 1e-6), mr, AL.C3_HP_SIGMA); hm = AL._highpass(np.maximum(Lm, 1e-6), mm, AL.C3_HP_SIGMA)
    # the camera was bumped (~45 px; phase correlation and LK from 0 both fail, tested): start from the moon. Moon limb
    # circle in 08775 (R fixed, crescent sector excluded, as align.py) vs the HDR05 moon in the aligned frame, corrected
    # for the moon's motion relative to the sun over the 2.7 s (totality model v)
    st = aln['sets'][rset]
    mref = np.array(st['moon_centre_in_aligned_frame_raw'][str(REF_FRAME)])
    v = np.array(aln['sets']['totality']['moon_motion_px_per_s'])
    dt = AL.tmid(meta) - aln['frames'][str(REF_FRAME)]['t_mid_s']
    moon = AL.fit_moon(AL.luminance(rgb) / t, w, mref[0], mref[1], st['R_common'], fixed_R=st['R_common'], auto_exclude=True)
    moon_off = np.array([moon['cx'], moon['cy']]) - mref
    d0 = moon_off - v * dt
    print(f'moon fit 08775 ({moon["cx"]:.2f},{moon["cy"]:.2f}) rms {moon["rms"]:.2f}; dt={dt:.2f}s -> start d0=({d0[0]:+.2f},{d0[1]:+.2f})', flush=True)
    d, ncc, npx = AL.lk_translation(hr, hm, mr, mm, d0=tuple(d0))   # feature at p in the reference is at p + d in 08775
    print(f'registration 08775 -> 08777 frame: d=({d[0]:+.3f},{d[1]:+.3f}) px  ncc={ncc:.3f}  npx={npx}', flush=True)
    del ref, Lr, Lm, hr, hm
    h, wd = w.shape
    M = np.float32([[1, 0, -d[0]], [0, 1, -d[1]]])          # aligned(x) = frame(x + d)
    al = cv2.warpAffine(rgb, M, (wd, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    aw = cv2.erode(cv2.warpAffine(w, M, (wd, h), flags=cv2.INTER_LINEAR, borderValue=0), np.ones((3, 3), np.uint8))
    del rgb, w
    os.makedirs(OUT_AL, exist_ok=True)
    fpath, wpath = os.path.join(OUT_AL, f'WZP{FRAME:05d}.tif'), os.path.join(OUT_AL, f'WZP{FRAME:05d}_w.tif')
    H.write_tiff(fpath, al.astype(np.float32), gamma=1.0, flip=meta['flip'],
                 description=f'08775 aligned to the HDR05 frame (via 08777), d=({d[0]:.3f},{d[1]:.3f}) px')
    cv2.imwrite(wpath, np.ascontiguousarray(H.to_display(np.round(aw * 255).astype(np.uint8), meta['flip'])))

    # ---- 2. composite: HDR05 + beads zone from 08775
    C.WB_MODE, C.WB_STRENGTH = 'K_corona', STRENGTH
    k = int(round(STRENGTH * 100))
    C.VARIANT = (f'composite_wb{k:03d}_beads{FRAME:05d}', f'CS{k:03d}_B{FRAME:05d}')
    C.BEAD_FRAME_OVERRIDE = dict(frame=FRAME, path=fpath, wpath=wpath, exposure_s=t, mask_tag=f'frame{FRAME:05d}')
    g = next(x for x in C.CFG['groups'] if x['id'] == GROUP)
    C.composite_group(g)

    # ---- 3. single frame, glow style
    single(al, t, moon, d)
    H.save_json(os.path.join(OUT_AL, 'beads_08775.json'), dict(
        frame=FRAME, exposure_s=t, time_mid=meta.get('time_mid'), reference_frame=REF_FRAME, d_px=d.tolist(), ncc=ncc,
        moon_fit=moon, moon_offset_px=moon_off.tolist(), start_d0_px=d0.tolist(), dt_s=dt,
        npx=npx, crescent_angle_deg=ang_c, params=dict(EXCL_DEG=EXCL_DEG, C3_ANNULUS=AL.C3_ANNULUS,
                                                        C3_HP_SIGMA=AL.C3_HP_SIGMA, STRENGTH=STRENGTH), method=__doc__))


def single(al, t, moon, d):
    """Step 3. The HDR05 moon mask would hide 08775's own (smeared) crescent: no mask; instead the smooth glare on
    08775's own moon disk (moon fit - d, in the aligned frame) is subtracted, so the moon is black."""
    mc = (moon['cx'] - d[0], moon['cy'] - d[1], moon['R'])
    DR.render(STRENGTH, A=(al / t).astype(np.float32), name=f'{FRAME:05d}_single_ring',
              source=f'frame {FRAME} alone (aligned, / t)', moon_mask=False, glare_moon=mc)


if __name__ == '__main__':
    if '--single' in sys.argv:          # step 3 only, from the aligned frame and beads_08775.json already written
        j = json.load(open(os.path.join(OUT_AL, 'beads_08775.json'), encoding='utf-8'))
        al = tifffile.imread(os.path.join(OUT_AL, f'WZP{FRAME:05d}.tif')).astype(np.float32)
        single(al, j['exposure_s'], j['moon_fit'], j['d_px'])
    else:
        main()
