"""
Step 2: HDR merge (the UNPROCESSED result). Deterministic, no tuning by eye.

Input : 05_aligned/<set>/WZPnnnnn.tif (+ _w.tif) and 05_aligned/alignment.json, scripts/hdr_groups.json
Radiance estimator (per pixel, per colour channel), exposure-time weighted = maximum likelihood for photon noise:
        R = sum_i f_i * m_i * S_i  /  sum_i f_i * m_i * t_i
    S_i : aligned linear signal (1.0 = sensor saturation), t_i : exposure time (s)
    m_i : saturation weight (0 near/at saturation, smooth ramp, from the raw CFA)
    f_i : frame weight from hdr_groups.json (0.5 for the slightly soft 08771, else 1)
Totality groups (HDR01-03): the moon moves relative to the sun, so
    * corona sum excludes each frame's OWN moon disk (r < R_i + MOON_EXCL_PX), so the limb is not smeared;
      outside it the frame's weight rises smoothly over MOON_EXCL_RAMP_PX (no steps where frames join)
    * the final moon disk is placed at the reference frame's position; inside it, the moon-aligned merge
      (each frame shifted by its own moon offset) is used: earthshine / scattered light, no smearing
    * pixels with no corona coverage after exclusion: limb fallback = the brighter of (unsaturated frames outside
      their own moon without margin) and (lower bound S/t of the shortest exposure outside its own moon + margin),
      map in <id>_limb_fallback.png; the rest
      (moon interior only) falls back to the plain merge and is then replaced by the moon-aligned merge
Pixels saturated in every frame (e.g. photosphere at 3rd contact) carry no information: they are filled with the
    clipped value of the shortest exposure and written to a separate mask. Nothing is invented.
C3 groups: frames whose limb zone is fully saturated (gain-registered in align.py) are excluded, see
    EXCLUDE_GAIN_REGISTERED_C3; 1/4 s frames with a lens ghost of the crescent (EXCLUDE_GHOST_FRAMES) likewise;
    listed in <id>_merge.json "excluded_frames".
Outputs (06_HDR_output/<group>/):
    <id>_A_linear_32f.tif       float32 radiance, linear ProPhoto (gamma 1.0 ICC). Unit: sensor-saturation per second
    <id>_B_16bit_asinh.tif      uint16, ONE global hue-preserving asinh stretch (parameters in JSON), ProPhoto g1.8 ICC
    <id>_coverage.png           number of frames that contributed per pixel (for checking)
    <id>_clipped_all_frames.png pixels saturated in every frame
    <id>_merge.json             every parameter and statistic
    <id>_preview.jpg            small preview of B (for quick viewing only)
"""
import os, sys, json, time
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder = parent of scripts\
AL = os.path.join(ROOT, '05_aligned')
OUT = os.path.join(ROOT, '06_HDR_output')
CFG = json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))
ALN = json.load(open(os.path.join(AL, 'alignment.json'), encoding='utf-8'))
MOON_EXCL_PX = 2.5          # exclude r < R_i + this from the corona sum
MOON_EXCL_RAMP_PX = 4.0     # then the frame's weight rises smoothly (smoothstep) to 1 at R_i + MOON_EXCL_PX + this.
                            # A hard cut left horizontal steps across the HDR01 prominence (2026-12-04): over 65 s the
                            # moon moves, so every 1-3 rows a new set of frames joined, each still slightly darkened by
                            # its own limb blur just outside R_i + 2.5 px (measured dips of 20-25 % at the steps)
MOON_EDGE_FEATHER = 1.5     # px, transition between moon-interior merge and corona merge at the reference limb
LIMB_BOX = 1.1              # x R: half-size of the box around the reference moon for the limb fallback / interior merge
ASINH_SKY_ANNULUS = (3.0, 3.6)   # x R: annulus whose median radiance sets the asinh softening s
ASINH_S_FACTOR = 1.0
# C3 groups: frames whose limb zone is fully saturated (align.py registered them only by gain-LK on the far
# glare, ~1 px) are not merged: near the sun they carry no data, far out only time-varying glare. Tested
# 2026-12-04 on HDR05: 08780 (1 s, scene 21 % brighter than 08778) left ring-shaped seams along its
# saturation boundary in every processed layer.
EXCLUDE_GAIN_REGISTERED_C3 = True
# C3: the 1/4 s frames carry a lens ghost of the bright crescent (offset disc / arcs below the moon), visible in the
# high-pass of the single aligned frame and absent in the 1/15-1/250 s frames of the same group. With exposure-time
# weighting the 1/4 s frame dominates the faint areas, so its ghost became a second circle in the HDR (user saw it
# in HDR06, 2026-12-04). Checked frame by frame: HDR07 has no 1/4 s frame and no ring.
# Sensor dust shadows (1-8 % deep, 25-45 px) are fixed to the sensor; the camera drifted ~10 px during totality, so
# merging sun-aligned frames smeared / doubled them ("background not aligned", user 2026-12-04). Every frame is divided
# by the dust flat of scripts/dust_flat.py, moved to the frame's own sensor position, before merging
# (flat 'totality' for totality frames, 'c3' for third-contact frames: the glare there shifts the shadows 2-5 px).
APPLY_DUST_FLAT = True
EXCLUDE_GHOST_FRAMES = {8778: 'lens ghost of the crescent (1/4 s): offset disc edge in the HDR',
                        8785: 'lens ghost of the crescent (1/4 s): second circle + arcs in the HDR'}


def raw_to_display_xy(x, y, flip, raw_shape):
    h, w = raw_shape
    if flip == 5: return y, (w - 1) - x
    if flip == 6: return (h - 1) - y, x
    if flip == 3: return (w - 1) - x, (h - 1) - y
    return x, y


def frame_set_dir(n):
    return os.path.join(AL, ALN['frames'][str(n)]['set'])


def load(n):
    img = tifffile.imread(os.path.join(frame_set_dir(n), f'WZP{n:05d}.tif')).astype(np.float32)
    w = cv2.imread(os.path.join(frame_set_dir(n), f'WZP{n:05d}_w.tif'), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    if APPLY_DUST_FLAT:
        fr = ALN['frames'][str(n)]
        F = H.dust_flat_aligned(fr['shift_raw_px'], 'totality' if fr['set'] == 'totality' else 'c3')
        if F is not None:
            img /= F[..., None]
    return img, w


def moon_in_aligned_display(n):
    """Moon centre + radius of frame n in the aligned (display) frame.
    Totality: uniform-motion MODEL position (valid also for frames whose own limb fit was rejected) and the common R.
    C3 sets: the frame's own limb fit (R fixed) + shift; frames without a usable fit use the set reference's moon."""
    fr = ALN['frames'][str(n)]
    st = ALN['sets'][fr['set']]
    if 'moon_centre_in_aligned_frame_raw' in st:
        cxr, cyr = st['moon_centre_in_aligned_frame_raw'][str(n)]
        R = st['R_common']
    else:
        if not fr.get('moon_fit_used'):
            fr = ALN['frames'][str(st['reference_frame'])]
        m = fr['moon_fit']
        cxr, cyr = m['cx'] + fr['shift_raw_px'][0], m['cy'] + fr['shift_raw_px'][1]
        R = m['R']
    x, y = raw_to_display_xy(cxr, cyr, fr['flip'], fr['image_shape_raw'])
    return x, y, R


def lum(rgb):
    M = H.XYZD50_FROM_PROPHOTO[1]
    return M[0] * rgb[..., 0] + M[1] * rgb[..., 1] + M[2] * rgb[..., 2]


def merge_group(g):
    gid, frames = g['id'], list(g['frames'])
    is_tot = g.get('set') == 'totality'
    excluded = {}
    if not is_tot and EXCLUDE_GAIN_REGISTERED_C3:
        st = ALN['sets'][g.get('set', gid)]
        for k in st.get('gain_registered_frames', {}):
            if int(k) in frames:
                frames.remove(int(k))
                excluded[int(k)] = ('limb zone fully saturated (registered only by gain-LK, ~1 px); the diamond '
                                    'brightens during the exposure, so its saturation boundary leaves seams')
    if not is_tot:
        for k, why in EXCLUDE_GHOST_FRAMES.items():
            if k in frames:
                frames.remove(k); excluded[k] = why
    if excluded:
        print(f'  {gid}: excluded {sorted(excluded)}', flush=True)
    fw = {int(k): v for k, v in CFG['frame_weights'].items()}
    od = os.path.join(OUT, gid); os.makedirs(od, exist_ok=True)
    t0 = time.time()
    exps = {n: ALN['frames'][str(n)]['exposure_s'] for n in frames}
    shortest = min(frames, key=lambda n: exps[n])
    num = den = num_all = den_all = cover = None
    # moon disk of the result is placed where the moon was at the group's middle time
    tmid_g = float(np.median([ALN['frames'][str(n)]['t_mid_s'] for n in frames]))
    ref_n = min(frames, key=lambda n: abs(ALN['frames'][str(n)]['t_mid_s'] - tmid_g)) if is_tot else None
    if is_tot:   # limb box around the reference moon; all frames' moons lie inside it (moon moves < 20 px)
        rcx, rcy, rR = moon_in_aligned_display(ref_n)
        half = int(rR * LIMB_BOX)
        x0, y0 = int(rcx) - half, int(rcy) - half
        box = (slice(y0, y0 + 2 * half), slice(x0, x0 + 2 * half))
        by, bx = np.mgrid[0:2 * half, 0:2 * half].astype(np.float32)
        num0 = np.zeros((2 * half, 2 * half, 3)); den0 = np.zeros((2 * half, 2 * half))
        tmin0 = np.full((2 * half, 2 * half), np.inf); lb0 = np.zeros((2 * half, 2 * half, 3), np.float32)
    stats = {}
    for n in frames:
        S, w = load(n)
        h, wd = w.shape
        if num is None:
            num = np.zeros((h, wd, 3), np.float64); den = np.zeros((h, wd), np.float64)
            num_all = np.zeros_like(num); den_all = np.zeros_like(den); cover = np.zeros((h, wd), np.uint16)
            yy, xx = np.mgrid[0:h, 0:wd].astype(np.float32)
        f = fw.get(n, 1.0)
        t = exps[n]
        m = w * f
        num_all += (m[..., None] * S); den_all += m * t
        if is_tot:
            cx, cy, R = moon_in_aligned_display(n)
            rr_i = np.hypot(xx - cx, yy - cy)
            outside = (rr_i > R + MOON_EXCL_PX).astype(np.float32)
            ramp = np.clip((rr_i - R - MOON_EXCL_PX) / MOON_EXCL_RAMP_PX, 0, 1)
            mc = m * (ramp * ramp * (3 - 2 * ramp))       # smooth fade-in: no steps where frames join
            del rr_i, ramp
            # limb fallback accumulators (box only): own moon excluded WITHOUT margin
            out0 = np.hypot(bx + x0 - cx, by + y0 - cy) > R
            mb = m[box] * out0
            num0 += mb[..., None] * S[box]; den0 += mb * t
            better = (outside[box] > 0) & (t < tmin0)     # lower bound only from frames clear of their limb blur
            tmin0[better] = t; lb0[better] = S[box][better] / t
        else:
            mc = m
        num += mc[..., None] * S; den += mc * t
        cover += (mc > 0.5).astype(np.uint16)
        stats[n] = dict(exposure_s=t, frame_weight=f, usable_fraction=float((w > 0.5).mean()))
        print(f'  {gid}: + {n} t={t:.4g}s  usable={stats[n]["usable_fraction"]:.3f}', flush=True)
        del S
    with np.errstate(invalid='ignore', divide='ignore'):
        Rad = num / den[..., None]
        Rad_all = num_all / den_all[..., None]
    nocov = den <= 0
    limbfb = None
    if is_tot:
        # Staged limb fallback for pixels with no unsaturated, outside-own-moon(+margin) sample.
        # (The plain all-frame merge would average in frames whose moon covers the pixel -> dark dashes
        #  at the base of the bright prominence in HDR01, found at 1:1 on 2026-12-04.)
        #   v1: unsaturated frames outside their own moon with margin 0 (biased low: own limb blur within 2.5 px)
        #   v2: lower bound S/t of the shortest exposure outside its own moon + MOON_EXCL_PX (saturated there)
        #   both are lower bounds -> take the one with the larger luminance (stage1 = v1, stage2 = v2)
        nb = nocov[box]
        with np.errstate(invalid='ignore', divide='ignore'):
            v1 = num0 / den0[..., None]
            has1, has2 = den0 > 0, np.isfinite(tmin0)
            use2 = has2 & (~has1 | (lum(lb0) > lum(np.nan_to_num(v1))))
            st2 = nb & use2
            st1 = nb & has1 & ~use2
            Rb = Rad[box]
            Rb[st1] = v1[st1]
            Rb[st2] = lb0[st2]
            Rad[box] = Rb
        nocov[box] = nb & ~st1 & ~st2
        outref = np.hypot(bx + x0 - rcx, by + y0 - rcy) > rR
        limbfb = np.zeros(Rad.shape[:2], np.uint8)
        lf = limbfb[box]; lf[st1 & outref] = 128; lf[st2 & outref] = 255; limbfb[box] = lf
        del num0, den0, tmin0, lb0
    fallback = nocov & (den_all > 0)
    Rad[fallback] = Rad_all[fallback]
    clipped = den_all <= 0
    info = dict(group=gid, frames=frames, excluded_frames=excluded, desc=g['desc'], frame_stats=stats, moon_excl_px=MOON_EXCL_PX, moon_excl_ramp_px=MOON_EXCL_RAMP_PX,
                fallback_pixels=int(fallback.sum()), clipped_all_frames_pixels=int(clipped.sum()))
    if is_tot:
        info['limb_fallback'] = dict(
            rule='pixels without an unsaturated sample outside the frame\'s own moon + MOON_EXCL_PX: '
                 'v1 = unsaturated frames outside own moon (margin 0, biased low by the own limb blur); v2 = lower bound '
                 'S/t of the shortest exposure outside its own moon + MOON_EXCL_PX (saturated there); the brighter of '
                 'v1 (stage1) / v2 (stage2) is used; rest -> plain all-frame merge (moon interior, '
                 'replaced by the moon-aligned merge below). Map: <id>_limb_fallback.png (128 stage1, 255 stage2), '
                 'counted outside the reference moon only',
            stage1_pixels_outside_ref_moon=int((st1 & outref).sum()), stage2_pixels_outside_ref_moon=int((st2 & outref).sum()),
            plain_fallback_pixels_outside_ref_moon=int((fallback[box] & outref).sum()))
    if clipped.any():   # fill with the shortest exposure's clipped value (no information there)
        S, _ = load(shortest)
        Rad[clipped] = S[clipped] / exps[shortest]
        info['clipped_fill'] = f'shortest exposure frame {shortest} value / {exps[shortest]} s'
        del S
    del num, den, num_all, den_all, Rad_all

    # ---- moon interior for totality groups: moon-aligned merge ----
    if is_tot:
        inum = np.zeros((2 * half, 2 * half, 3)); iden = np.zeros((2 * half, 2 * half))
        for n in frames:
            S, w = load(n)
            cx, cy, R = moon_in_aligned_display(n)
            dx, dy = rcx - cx, rcy - cy          # shift that brings this frame's moon onto the reference moon
            M = np.float32([[1, 0, dx - x0], [0, 1, dy - y0]])
            Sc = cv2.warpAffine(S, M, (2 * half, 2 * half), flags=cv2.INTER_CUBIC)
            wc = cv2.warpAffine(w, M, (2 * half, 2 * half), flags=cv2.INTER_LINEAR)
            inside = (np.hypot(bx - (rcx - x0), by - (rcy - y0)) < rR - MOON_EXCL_PX).astype(np.float32)
            mm = wc * inside * fw.get(n, 1.0)
            inum += mm[..., None] * Sc; iden += mm * exps[n]
            del S
        with np.errstate(invalid='ignore', divide='ignore'):
            interior = inum / iden[..., None]
        r = np.hypot(bx - (rcx - x0), by - (rcy - y0))
        a = np.clip((rR - r) / MOON_EDGE_FEATHER, 0, 1)          # 1 inside, 0 outside
        a[~np.isfinite(interior).all(axis=2)] = 0
        interior = np.nan_to_num(interior)
        Rad[box] = a[..., None] * interior + (1 - a[..., None]) * Rad[box]
        info.update(moon_reference_frame=ref_n, moon_ref_centre_display=[rcx, rcy], moon_ref_R=rR)

    Rad = np.nan_to_num(Rad).astype(np.float32)
    flip0 = 0   # aligned frames are already in display orientation
    H.write_tiff(os.path.join(od, f'{gid}_A_linear_32f.tif'), Rad, gamma=1.0, flip=flip0,
                 description=f'{gid} HDR radiance, linear ProPhoto; unit = sensor saturation per second')

    # ---- B: one global, hue-preserving asinh stretch ----
    Y = lum(Rad).astype(np.float32)
    if is_tot or True:
        rcx, rcy, rR = moon_in_aligned_display(ref_n if is_tot else frames[0])
        hh, ww = Y.shape
        yy, xx = np.ogrid[0:hh, 0:ww]
        rr = np.hypot(xx - rcx, yy - rcy) / rR
        ann = (rr > ASINH_SKY_ANNULUS[0]) & (rr < ASINH_SKY_ANNULUS[1])
        s = float(np.median(Y[ann])) * ASINH_S_FACTOR if ann.any() else float(np.percentile(Y, 10))
    s = max(s, 1e-9)
    ymax = float(Y.max())
    Yp = np.arcsinh(np.maximum(Y, 0) / s) / np.arcsinh(ymax / s)
    with np.errstate(invalid='ignore', divide='ignore'):
        g_ = np.where(Y > 0, Yp / Y, 0)
    out = Rad * g_[..., None]
    mx = out.max(axis=2)
    over = mx > 1
    out[over] /= mx[over][:, None]
    neg = (out < 0).any(axis=2)
    out = np.clip(out, 0, 1)
    H.write_tiff(os.path.join(od, f'{gid}_B_16bit_asinh.tif'), np.round(out * 65535).astype(np.uint16), gamma=1.8, flip=0,
                 description=f'{gid} global asinh stretch on luminance, s={s:.6g}, Ymax={ymax:.6g}, hue preserving')
    info.update(B_stretch=dict(formula='Y\' = asinh(Y/s)/asinh(Ymax/s); RGB\' = RGB*Y\'/Y; if max(RGB\')>1 divide by max',
                               s=s, s_rule=f'median luminance radiance in {ASINH_SKY_ANNULUS} x R annulus x {ASINH_S_FACTOR}',
                               Ymax=ymax, pixels_desaturated_to_fit=int(over.sum()), pixels_with_negative_channel_clipped=int(neg.sum())),
                moon_centre_display=[float(rcx), float(rcy)], moon_R=float(rR),
                radiance_stats=dict(Y_min=float(Y.min()), Y_p50=float(np.median(Y)), Y_max=ymax),
                dynamic_range_stops=float(np.log2(ymax / max(s, 1e-12))))
    # previews / maps (8-bit, for looking only)
    prev = cv2.resize((out ** (1 / 1.8) * 255).astype(np.uint8)[..., ::-1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(od, f'{gid}_preview.jpg'), prev, [cv2.IMWRITE_JPEG_QUALITY, 90])
    cv2.imwrite(os.path.join(od, f'{gid}_coverage.png'), np.clip(cover * (255 // max(len(frames), 1)), 0, 255).astype(np.uint8))
    cv2.imwrite(os.path.join(od, f'{gid}_clipped_all_frames.png'), (clipped * 255).astype(np.uint8))
    if limbfb is not None:
        cv2.imwrite(os.path.join(od, f'{gid}_limb_fallback.png'), limbfb)
    info['seconds'] = round(time.time() - t0, 1)
    H.save_json(os.path.join(od, f'{gid}_merge.json'), info)
    print(f'  {gid} done in {info["seconds"]}s  fallback={info["fallback_pixels"]} clipped={info["clipped_all_frames_pixels"]}'
          f'  DR(Ymax/s)={info["dynamic_range_stops"]:.1f} stops', flush=True)


if __name__ == '__main__':
    want = sys.argv[1:]
    for g in CFG['groups']:
        if not want or g['id'] in want:
            merge_group(g)
