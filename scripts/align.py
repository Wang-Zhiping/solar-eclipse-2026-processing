"""
Step 1: alignment. Deterministic; every number it produces is written to 05_aligned/alignment.json + .csv.

Usage:  python scripts/align.py                 measure + register + write aligned frames (~30 GB)
        python scripts/align.py --measure-only  measure + register, write only alignment.json/.csv

Per frame
  * decode_linear (hdr_lib)  ->  linear ProPhoto RGB, saturation weight
  * luminance radiance  L = Y / exposure_time
  * moon circle fit: 720 radial profiles, sub-pixel position of the steepest dark->bright step near the expected
    radius, robust least-squares circle (iterative 3-MAD rejection). Centre uncertainty ~ rms * sqrt(2 / n_used).
SUN registration (all sets) -- the corona / prominences / chromosphere are fixed to the sun
  * registration image: high-passed log radiance (log L minus masked Gaussian HP_SIGMA), mask = unsaturated
    (weight > 0.999) AND above REG_NSIG x noise (noise = MAD inside the moon) AND outside 1.06 x moon AND < 3.2 R
  * pairwise masked coarse-to-fine Lucas-Kanade translations ("edges"):
      totality: same level -> next frame in time + the level's first frame; other levels (<= PAIR_MAX_STOPS stops
                apart) -> the time-nearest frame within PAIR_MAX_DT s. Same-level edges longer than PAIR_MAX_DT
                ("long") only for levels >= LONG_MIN_EXP and with the mask starting at LONG_RMIN x R: the
                innermost corona is cut by the moon limb and partly moves WITH the moon (first graph run: long
                1/1000 s and 1 s edges had ~1.5 px residuals along v and pulled 08758 1.4 px off its bracket)
      C3 sets : see below
  * global robust least squares over all edges  S_b - S_a = d_ab  (Cauchy IRLS, scale = max(ROBUST_C_MIN,
    1.4826 MAD of residuals)), gauge S_ref = 0. Every edge, its residual and final weight are reported.
  Why not the moon limb for the sun: tested 2026-12-04, the limb-fit centre has an exposure-dependent bias of
  1-3.5 px (frames 0.3 s apart in one bracket register directly to ~0.1 px, the moon model put them 1-3.5 px
  apart). At 1/1000 s and 1/250 s the limb fit fails outright (rms ~16 px, R ~420 px). With the 30-sigma mask of
  the first version the 1/1000 s frames had only ~7000 mask pixels and LK diverged; with REG_NSIG = 5 all pairs
  up to 6 stops apart in bracket 1 agree to <= 0.4 px.
MOON model (totality) -- moon moves uniformly relative to the sun
  * GOOD fit: rms <= MOON_RMS_MAX and |R - median R| <= MOON_DR_MAX
  * moon_i - S_i = M0 + b_level + v (t_i - t_ref), least squares over GOOD fits; b_level = limb-fit bias of each
    exposure level relative to REF_LEVEL (1/15 s, b = 0). Gives v (moon motion) and the moon position in the
    aligned frame for every frame (model, no bias): M0 + v (t - t_ref).
  * comparison asked for: for every cross-level edge with two GOOD fits, direct registration vs the moon-only
    prediction (moon_b - moon_a) - v (t_b - t_a)  (= the first version's model, which ignored b_level)
C3 sets (diamond ring / beads, ~2 s each) -- see register_c3: limb-zone LK graph; frames whose limb is saturated
  are registered by LK + global gain on smoothed log radiance. Moon circle fits (R fixed) are reported only.
Output
  05_aligned/<set>/WZPnnnnn.tif   float32 linear ProPhoto (gamma 1.0 ICC), display orientation, shifted to the
                                  set's reference (sub-pixel, bicubic; borders filled with 0, weight 0 there)
  05_aligned/<set>/WZPnnnnn_w.tif uint8 saturation weight (255 = fully usable), same geometry
  05_aligned/alignment.json/.csv  all shifts, circle fits, model parameters, residuals, checks
"""
import os, sys, json, csv, time, datetime as dt
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder = parent of scripts\
RAW = os.path.join(ROOT, '01_RAW_original')
OUT = os.path.join(ROOT, '05_aligned')
GROUPS = json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))['groups']
R_MOON0 = 449.2            # px, initial guess only (from the totality burst, 224.6 green-subarray px x 2)
TRACK_G = dict(cx=(1756.5, 1762.9), cy=(1194.0, 1184.7))   # rough moon centre (green px) at 8729 / 8773, init only
HP_SIGMA = 12.0            # px, high-pass for registration (log L minus Gaussian blur)
MOON_MARGIN = 1.06         # mask moon disk out to this x R
LK_LEVELS = (4, 2, 1)
MOON_RMS_MAX = 3.0         # px, a totality moon fit is used for the model only if rms <= this ...
MOON_DR_MAX = 3.0          # px, ... and |R - median R| <= this
REG_NSIG = 5.0             # registration mask: radiance above median + REG_NSIG x noise (moon interior)
PAIR_MAX_DT = 10.0         # s, cross-level edges only between frames this close in time (totality)
PAIR_MAX_STOPS = 6.0       # max exposure difference of an edge (log2); 8-12 stop pairs have no common unsaturated signal
MIN_EDGE_NPX = 5000        # edges with fewer common mask pixels are dropped
LONG_MIN_EXP = 0.016       # s, long (> PAIR_MAX_DT) same-level edges only for levels >= 1/60 s ...
LONG_RMIN = 1.25           # ... and with the mask starting at this x R (innermost corona is cut by the moving moon)
ROBUST_C_MIN = 0.15        # px, minimum Cauchy scale in the graph solve
REF_LEVEL = 0.066667       # s, moon-limb bias reference level (1/15 s, 26 frames)
C3_RMS_GOOD = 2.5          # px, C3 moon fits with rms <= this ...
C3_MIN_NUSED = 300         # ... and at least this many limb points (C3 moon position, reported)
C3_ANNULUS = (0.97, 1.4)   # x R, limb zone used for C3 registration
C3_HP_SIGMA = 6.0          # px, high-pass for C3 limb-zone registration
C3_NCC_MIN = 0.3           # C3 limb edges need at least this correlation
C3_GAIN_SMOOTH = 6.0       # px, Gaussian on L for gain-LK (saturated-limb frames)
C3_GAIN_NSIG = 20.0        # gain-LK mask: smoothed L above this x noise
EXCL_HALF_DEG = 75.0       # deg, half width of the excluded photosphere sector in C3 fits
T0 = dt.datetime(2026, 8, 12, 19, 0, 0)
# fixed crop around the sun (raw orientation) kept in memory for measuring/registration; the moon stays within
# ~40 px of (3514, 2388) in every frame. Full frames are re-decoded when writing (deterministic).
CROP_CX, CROP_CY, CROP_HALF = 3514, 2388, int(3.3 * 449.2)
X0, Y0 = CROP_CX - CROP_HALF, CROP_CY - CROP_HALF


def tmid(meta):
    return (dt.datetime.fromisoformat(meta['time_mid']) - T0).total_seconds()


def luminance(rgb):
    return (H.XYZD50_FROM_PROPHOTO[1, 0] * rgb[..., 0] + H.XYZD50_FROM_PROPHOTO[1, 1] * rgb[..., 1]
            + H.XYZD50_FROM_PROPHOTO[1, 2] * rgb[..., 2]).astype(np.float32)


# ---------------- moon circle --------------------------------------------------------------------------
def fit_moon(L, w, cx, cy, R, nang=720, fixed_R=None, auto_exclude=False):
    """Returns dict(cx, cy, R, n_used, rms, sigma_c, ...) or None.
    fixed_R: fit only the centre with this radius. auto_exclude: skip +-EXCL_HALF_DEG around the brightest direction
    just outside the limb (photosphere / diamond side)."""
    if fixed_R is not None:
        R = fixed_R
    excl = None
    th = np.linspace(0, 2 * np.pi, nang, endpoint=False).astype(np.float32)
    for it in range(4):
        rs = np.arange(R - 40, R + 40, 0.25, dtype=np.float32)
        X = (cx + np.cos(th)[:, None] * rs[None]).astype(np.float32)
        Y = (cy + np.sin(th)[:, None] * rs[None]).astype(np.float32)
        P = cv2.remap(L, X, Y, cv2.INTER_LINEAR)
        Wp = cv2.remap(w, X, Y, cv2.INTER_LINEAR)
        if auto_exclude and it == 0:
            outside = P[:, rs > R + 5].mean(axis=1)
            k_ = 31                                              # circular smoothing over 15.5 deg
            sm = np.convolve(np.r_[outside[-k_:], outside, outside[:k_]], np.ones(k_) / k_, 'same')[k_:-k_]
            excl = (float(np.degrees(th[int(np.argmax(sm))])), EXCL_HALF_DEG)
        lp = np.log(np.maximum(P, 1e-6))
        lp = cv2.GaussianBlur(lp, (0, 0), sigmaX=6, sigmaY=0.01)      # 1.5 px along r
        D = np.gradient(lp, axis=1)
        k = np.argmax(D, axis=1)
        k = np.clip(k, 1, len(rs) - 2)
        a, b, c = D[np.arange(nang), k - 1], D[np.arange(nang), k], D[np.arange(nang), k + 1]
        off = 0.5 * (a - c) / np.where(np.abs(a - 2 * b + c) > 1e-12, a - 2 * b + c, 1e-12)
        rpk = rs[k] + np.clip(off, -1, 1) * 0.25
        strength = b
        ok = (strength > 0.25 * np.percentile(strength, 90)) & (np.abs(rpk - R) < 30)
        # saturated outside but dark inside is still a valid edge; reject if the INSIDE is saturated
        inside_ok = Wp[np.arange(nang), np.maximum(k - 20, 0)] > 0.5
        ok &= inside_ok
        if excl is not None:
            d = (np.degrees(th) - excl[0] + 180) % 360 - 180
            ok &= np.abs(d) > excl[1]
        xs = cx + np.cos(th) * rpk; ys = cy + np.sin(th) * rpk
        sel = ok.copy()
        ncx, ncy, nR = cx, cy, R
        for _ in range(4):
            if sel.sum() < 30:
                return None
            if fixed_R is None:
                A = np.c_[2 * xs[sel], 2 * ys[sel], np.ones(sel.sum())]
                s, *_ = np.linalg.lstsq(A, xs[sel] ** 2 + ys[sel] ** 2, rcond=None)
                ncx, ncy = s[0], s[1]; nR = np.sqrt(s[2] + ncx ** 2 + ncy ** 2)
            else:                                   # Gauss-Newton on the centre, radius fixed
                for _gn in range(10):
                    dx, dy = xs[sel] - ncx, ys[sel] - ncy
                    rho = np.hypot(dx, dy)
                    J = np.c_[-dx / rho, -dy / rho]
                    step, *_ = np.linalg.lstsq(J, -(rho - nR), rcond=None)
                    ncx += step[0]; ncy += step[1]
                    if np.hypot(*step) < 1e-4:
                        break
            res = np.hypot(xs - ncx, ys - ncy) - nR
            mad = 1.4826 * np.median(np.abs(res[sel] - np.median(res[sel]))) + 1e-6
            sel = ok & (np.abs(res) < 3 * mad)
        cx, cy, R = ncx, ncy, nR
    rms = float(np.std(res[sel]))
    return dict(cx=float(cx), cy=float(cy), R=float(R), n_used=int(sel.sum()), rms=rms,
                sigma_c=float(rms * np.sqrt(2.0 / max(sel.sum(), 1))), fixed_R=fixed_R,
                excluded_sector_deg=None if excl is None else [round(excl[0], 1), excl[1]])


# ---------------- registration ---------------------------------------------------------------------------
def highpass_log(L, mask):
    lg = np.log(np.maximum(L, 1e-7)).astype(np.float32)
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(lg * m, (0, 0), HP_SIGMA); den = cv2.GaussianBlur(m, (0, 0), HP_SIGMA)
    hp = np.where(den > 1e-3, lg - num / np.maximum(den, 1e-3), 0).astype(np.float32)
    return hp * m


def lk_translation(ref, mov, mref, mmov, d0=(0.0, 0.0), iters=30):
    """Find d with mov(x + d) ~ ref(x), minimising masked squared difference. Coarse-to-fine.
    Meaning: a feature at p in ref is at p + d in mov."""
    d = np.array(d0, float)
    for lev in LK_LEVELS:
        if lev > 1:
            r = cv2.resize(ref, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA)
            m = cv2.resize(mov, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA)
            mr = cv2.resize(mref, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA) > 0.99
            mm = cv2.resize(mmov, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA) > 0.99
        else:
            r, m, mr, mm = ref, mov, mref > 0.5, mmov > 0.5
        gy, gx = np.gradient(r)
        h, w = r.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(iters):
            dl = (d / lev).astype(np.float32)          # float32 maps (NumPy 2 would promote to float64)
            mw = cv2.remap(m, xx + dl[0], yy + dl[1], cv2.INTER_LINEAR)
            mmw = cv2.remap(mm.astype(np.float32), xx + dl[0], yy + dl[1], cv2.INTER_NEAREST) > 0.5
            msk = mr & mmw
            e = (mw - r)[msk]
            J = np.c_[gx[msk], gy[msk]]
            A = J.T @ J
            if np.linalg.cond(A) > 1e8:
                break
            step = -np.linalg.solve(A, J.T @ e)
            d += step * lev
            if np.hypot(*step) < 0.005:
                break
    df = d.astype(np.float32)
    mw = cv2.remap(mov, xx + df[0], yy + df[1], cv2.INTER_LINEAR)
    mmw = cv2.remap((mmov > 0.5).astype(np.float32), xx + df[0], yy + df[1], cv2.INTER_NEAREST) > 0.5
    msk = (mref > 0.5) & mmw
    ncc = float(np.corrcoef(mw[msk], ref[msk])[0, 1]) if msk.sum() > 100 else float('nan')
    return d, ncc, int(msk.sum())


# ---------------- main ----------------------------------------------------------------------------------
MODEL = {}     # filled by the totality set: v, R_common, t_ref  (used by the C3 sets)


def main(measure_only=False, only=None):
    """only: list of set names to (re)process; the other sets are kept from the existing alignment.json.
    If 'totality' is not re-processed, v and R_common for the C3 sets are read from the existing file."""
    t_start = time.time()
    sets = {}
    for g in GROUPS:
        key = g.get('set', g['id'])
        sets.setdefault(key, [])
        for n in g['frames']:
            if n not in sets[key]:
                sets[key].append(n)
    for k in sets: sets[k].sort()
    if 'totality' in sets:                  # totality first: C3 sets need v and R from it
        sets = {'totality': sets.pop('totality'), **sets}
    old = None
    if only:
        old = json.load(open(os.path.join(OUT, 'alignment.json'), encoding='utf-8'))
        if 'totality' not in only:
            st = old['sets']['totality']
            MODEL.update(v=np.array(st['moon_motion_px_per_s']), R_common=st['R_common'], t_ref=st['t_ref_s'])
        sets = {k: v for k, v in sets.items() if k in only}

    frames = {}
    if old:
        frames = {int(k): v for k, v in old['frames'].items() if v['set'] not in sets and v['set'] in
                  {g.get('set', g['id']) for g in GROUPS}}
    report = dict(created=dt.datetime.now().isoformat(timespec='seconds'), method=__doc__, measure_only=measure_only,
                  params=dict(R_MOON0=R_MOON0, HP_SIGMA=HP_SIGMA, MOON_MARGIN=MOON_MARGIN, LK_LEVELS=LK_LEVELS,
                              MOON_RMS_MAX=MOON_RMS_MAX, MOON_DR_MAX=MOON_DR_MAX, REG_NSIG=REG_NSIG,
                              PAIR_MAX_DT=PAIR_MAX_DT, PAIR_MAX_STOPS=PAIR_MAX_STOPS, MIN_EDGE_NPX=MIN_EDGE_NPX, LONG_MIN_EXP=LONG_MIN_EXP, LONG_RMIN=LONG_RMIN,
                              ROBUST_C_MIN=ROBUST_C_MIN, REF_LEVEL=REF_LEVEL, C3_RMS_GOOD=C3_RMS_GOOD, C3_MIN_NUSED=C3_MIN_NUSED, C3_ANNULUS=C3_ANNULUS, C3_HP_SIGMA=C3_HP_SIGMA, C3_NCC_MIN=C3_NCC_MIN, C3_GAIN_SMOOTH=C3_GAIN_SMOOTH, C3_GAIN_NSIG=C3_GAIN_NSIG, EXCL_HALF_DEG=EXCL_HALF_DEG,
                              SAT_LO=H.SAT_LO, SAT_HI=H.SAT_HI, HOT_FACTOR=H.HOT_FACTOR, HOT_ABS=H.HOT_ABS,
                              HOT_MIN_EXPOSURE=H.HOT_MIN_EXPOSURE, crop_raw=[X0, Y0, 2 * CROP_HALF]),
                  sets={})
    if old:
        report['sets'] = {k: v for k, v in old['sets'].items() if k not in sets and k in {g.get('set', g['id']) for g in GROUPS}}
        report['matrix_prophoto_from_wb_camera'] = old.get('matrix_prophoto_from_wb_camera')
        report['partial_rerun_of_sets'] = sorted(sets)
    os.makedirs(OUT, exist_ok=True)

    for skey, nums in sets.items():
        print(f'=== set {skey}: {len(nums)} frames', flush=True)
        is_tot = skey == 'totality'
        data = {}
        for n in nums:
            rgb, w, meta = H.decode_linear(os.path.join(RAW, f'WZP{n:05d}.ARW'))
            L = luminance(rgb) / np.float32(meta['exposure_s'])
            t = tmid(meta)
            f = (t - 1746.4) / (1811.2 - 1746.4)       # rough linear track (green px -> sensor px), init only
            cx0 = 2 * (TRACK_G['cx'][0] + f * (TRACK_G['cx'][1] - TRACK_G['cx'][0])) + 1
            cy0 = 2 * (TRACK_G['cy'][0] + f * (TRACK_G['cy'][1] - TRACK_G['cy'][0]))
            if is_tot:
                moon = fit_moon(L, w, cx0, cy0, R_MOON0)
            else:
                moon = fit_moon(L, w, cx0, cy0, MODEL['R_common'], fixed_R=MODEL['R_common'], auto_exclude=True)
            box = (slice(Y0, Y0 + 2 * CROP_HALF), slice(X0, X0 + 2 * CROP_HALF))
            mc = None if moon is None else dict(moon, cx=moon['cx'] - X0, cy=moon['cy'] - Y0)
            data[n] = dict(w=w[box].copy(), L=L[box].copy(), meta=meta, t=t, moon=mc, moon_full=moon, shape=list(L.shape))
            del rgb, w, L
            print(f"  {n} exp={meta['exposure_s']:.4g}s t={t:.2f} hot={meta['hot_pixels_repaired']} moon=" +
                  (f"({moon['cx']:.2f},{moon['cy']:.2f}) R={moon['R']:.2f} n={moon['n_used']} rms={moon['rms']:.2f}"
                   + (f" excl={moon['excluded_sector_deg']}" if moon['excluded_sector_deg'] else '') if moon else 'FAILED'),
                  flush=True)

        info = register_totality(data) if is_tot else register_c3(data)

        od = os.path.join(OUT, skey); os.makedirs(od, exist_ok=True)
        for n in nums:
            d = data[n]; sx, sy = info['shift'][n]           # aligned(x) = frame(x - shift)
            if not measure_only:
                M = np.float32([[1, 0, sx], [0, 1, sy]])
                rgb, wfull, _ = H.decode_linear(os.path.join(RAW, f'WZP{n:05d}.ARW'))   # identical to pass 1
                h, wdt = wfull.shape
                al = cv2.warpAffine(rgb, M, (wdt, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                aw = cv2.warpAffine(wfull, M, (wdt, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                aw = cv2.erode(aw, np.ones((3, 3), np.uint8))   # no weight leaking from interpolated saturated edges
                H.write_tiff(os.path.join(od, f'WZP{n:05d}.tif'), al.astype(np.float32), gamma=1.0, flip=d['meta']['flip'],
                             description=f'aligned linear ProPhoto, shift=({sx:.3f},{sy:.3f}) px raw orientation')
                cv2.imwrite(os.path.join(od, f'WZP{n:05d}_w.tif'),
                            np.ascontiguousarray(H.to_display(np.round(aw * 255).astype(np.uint8), d['meta']['flip'])))
                del rgb, wfull, al, aw
                print(f'  wrote {n}', flush=True)
            frames[n] = dict(set=skey, file=f'WZP{n:05d}.ARW',
                             **{k: v for k, v in d['meta'].items() if k != 'matrix_prophoto_from_wb_camera'},
                             t_mid_s=d['t'], moon_fit=d['moon_full'], moon_fit_used=n in info['moon_used'],
                             shift_raw_px=[sx, sy], image_shape_raw=d['shape'])
        report['sets'][skey] = {k: v for k, v in info.items() if k not in ('shift', 'moon_used')}
        report['sets'][skey]['reference_frame'] = info.get('reference')
        report['matrix_prophoto_from_wb_camera'] = data[nums[0]]['meta']['matrix_prophoto_from_wb_camera']
        del data
        report['frames'] = {str(k): v for k, v in sorted(frames.items())}
        H.save_json(os.path.join(OUT, 'alignment.json'), report)       # saved after every set
        print(f'  set done, {time.time() - t_start:.0f}s elapsed', flush=True)

    with open(os.path.join(OUT, 'alignment.csv'), 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(['frame', 'set', 'exposure_s', 't_mid_s(from 19:00 camera)', 'moon_cx_raw', 'moon_cy_raw', 'moon_R',
                     'moon_fit_rms_px', 'moon_fit_used', 'shift_x_raw_px', 'shift_y_raw_px', 'hot_pixels_repaired'])
        for k, v in sorted(frames.items()):
            m = v['moon_fit'] or {}
            wr.writerow([k, v['set'], v['exposure_s'], round(v['t_mid_s'], 3), round(m.get('cx', np.nan), 3),
                         round(m.get('cy', np.nan), 3), round(m.get('R', np.nan), 3), round(m.get('rms', np.nan), 3),
                         int(v['moon_fit_used']), round(v['shift_raw_px'][0], 3), round(v['shift_raw_px'][1], 3),
                         v['hot_pixels_repaired']])
    print('all done', f'{time.time() - t_start:.0f}s')


def corona_mask(d, moon, rmin=MOON_MARGIN, rmax=3.2):
    L, w = d['L'], d['w']
    h, wd = L.shape
    yy, xx = np.ogrid[0:h, 0:wd]
    r = np.hypot(xx - moon['cx'], yy - moon['cy'])
    inner = L[r < 0.8 * moon['R']]
    noise = 1.4826 * np.median(np.abs(inner - np.median(inner)))
    floor = np.median(inner) + REG_NSIG * noise
    return ((w > 0.999) & (L > floor) & (r > rmin * moon['R']) & (r < rmax * moon['R'])).astype(np.float32)


def stops(a, b):
    return abs(np.log2(a / b))


def measure_edges(pairs, data, prov, hp, mk, lv_of, label, kind='short'):
    out = []
    for a, b in pairs:
        d0 = (prov[b]['cx'] - prov[a]['cx'], prov[b]['cy'] - prov[a]['cy'])
        d, ncc, npx = lk_translation(hp[a], hp[b], mk[a], mk[b], d0=d0)
        ok = bool(npx >= MIN_EDGE_NPX and np.isfinite(ncc) and np.all(np.isfinite(d)))
        out.append(dict(a=a, b=b, exp_a=lv_of[a], exp_b=lv_of[b], dt_s=float(data[b]['t'] - data[a]['t']),
                        kind=kind, d=d.tolist(), ncc=ncc, npx=npx, used=ok))
        print(f'    {label} {a}({lv_of[a]:.4g}s) -> {b}({lv_of[b]:.4g}s): d=({d[0]:+.3f},{d[1]:+.3f}) ncc={ncc:.3f} npx={npx}'
              + ('' if ok else '  DROPPED'), flush=True)
    return out


def solve_graph(nums, edges, ref):
    """S_b - S_a = d_ab over the used edges, Cauchy IRLS, S_ref = 0. Adds residual / weight to every used edge."""
    idx = {n: i for i, n in enumerate(nums)}
    E = [e for e in edges if e['used']]
    deg = {n: 0 for n in nums}
    for e in E:
        deg[e['a']] += 1; deg[e['b']] += 1
    lonely = [n for n in nums if deg[n] == 0]
    if lonely:
        raise RuntimeError(f'frames without any usable registration edge: {lonely}')
    A = np.zeros((len(E) + 1, len(nums)))
    bx = np.zeros(len(E) + 1); by = np.zeros(len(E) + 1)
    for k, e in enumerate(E):
        A[k, idx[e['b']]] = 1; A[k, idx[e['a']]] = -1; bx[k], by[k] = e['d']
    A[-1, idx[ref]] = 1                                     # gauge
    w = np.ones(len(E) + 1); w[-1] = 1e3
    c = ROBUST_C_MIN
    for it in range(50):
        sw = np.sqrt(w)
        sx, *_ = np.linalg.lstsq(A * sw[:, None], bx * sw, rcond=None)
        sy, *_ = np.linalg.lstsq(A * sw[:, None], by * sw, rcond=None)
        rx, ry = bx - A @ sx, by - A @ sy
        r = np.hypot(rx, ry)[:-1]
        c = max(ROBUST_C_MIN, 1.4826 * float(np.median(r)))
        w_new = np.r_[1.0 / (1.0 + (r / c) ** 2), 1e3]
        if np.max(np.abs(w_new - w)) < 1e-6:
            break
        w = w_new
    for k, e in enumerate(E):
        e['residual'] = [float(rx[k]), float(ry[k])]; e['residual_abs'] = float(r[k]); e['weight'] = float(w[k])
    S = {n: np.array([sx[idx[n]], sy[idx[n]]]) for n in nums}
    wsum = np.sum(w[:-1])
    stats = dict(n_edges=len(edges), n_used=len(E), irls_iterations=it + 1, cauchy_scale_px=c,
                 weighted_rms_px=float(np.sqrt(np.sum(w[:-1] * r ** 2) / wsum)),
                 median_abs_residual_px=float(np.median(r)), max_abs_residual_px=float(np.max(r)),
                 n_edges_residual_gt_1px=int(np.sum(r > 1.0)))
    print(f'    graph: {len(E)} edges, weighted rms {stats["weighted_rms_px"]:.3f} px, median |res| '
          f'{stats["median_abs_residual_px"]:.3f} px, max {stats["max_abs_residual_px"]:.3f} px, '
          f'{stats["n_edges_residual_gt_1px"]} edges > 1 px', flush=True)
    return S, stats


def provisional_moon(data, nums, good, R):
    prov = {}
    for n in nums:
        src = n if n in good else min(good, key=lambda k: abs(data[k]['t'] - data[n]['t']))
        prov[n] = dict(cx=data[src]['moon']['cx'], cy=data[src]['moon']['cy'], R=R)
    return prov


def register_totality(data):
    nums = sorted(data)
    lv_of = {n: round(data[n]['meta']['exposure_s'], 6) for n in nums}
    fitted = [n for n in nums if data[n]['moon']]
    R_med = float(np.median([data[n]['moon']['R'] for n in fitted if data[n]['moon']['rms'] <= MOON_RMS_MAX]))
    good = [n for n in fitted if data[n]['moon']['rms'] <= MOON_RMS_MAX and abs(data[n]['moon']['R'] - R_med) <= MOON_DR_MAX]
    R_common = float(np.median([data[n]['moon']['R'] for n in good]))
    prov = provisional_moon(data, nums, good, R_common)
    hp, mk = {}, {}
    for n in nums:
        m = corona_mask(data[n], prov[n])
        hp[n] = highpass_log(data[n]['L'], m); mk[n] = m
    # ---- edges
    levels = {}
    for n in nums:
        levels.setdefault(lv_of[n], []).append(n)
    # short edges (|dt| <= PAIR_MAX_DT): normal mask from 1.06 R. Long same-level edges (|dt| > PAIR_MAX_DT, levels
    # >= LONG_MIN_EXP only): mask from LONG_RMIN x R, because the innermost corona is cut by the moon limb and so moves
    # partly WITH the moon (tested: long 1/1000, 1 s edges had residuals of ~1.5 px along v).
    pairs, long_pairs = set(), set()
    for e, ns in levels.items():
        ns = sorted(ns, key=lambda k: data[k]['t'])
        for a, b in list(zip(ns[:-1], ns[1:])) + [(ns[0], b) for b in ns[1:]]:
            if abs(data[b]['t'] - data[a]['t']) <= PAIR_MAX_DT:
                pairs.add((min(a, b), max(a, b)))
            elif e >= LONG_MIN_EXP:
                long_pairs.add((min(a, b), max(a, b)))
    for n in nums:
        for e2, ns in levels.items():
            if e2 == lv_of[n] or stops(e2, lv_of[n]) > PAIR_MAX_STOPS:
                continue
            cand = [k for k in ns if abs(data[k]['t'] - data[n]['t']) <= PAIR_MAX_DT]
            if cand:
                k = min(cand, key=lambda k: abs(data[k]['t'] - data[n]['t']))
                pairs.add((min(n, k), max(n, k)))
    pairs = sorted(pairs); long_pairs = sorted(long_pairs)
    print(f'    R_common={R_common:.2f} px ; good moon fits {len(good)}/{len(nums)} ; {len(pairs)} short + '
          f'{len(long_pairs)} long registration edges', flush=True)
    edges = measure_edges(pairs, data, prov, hp, mk, lv_of, 'reg')
    del hp, mk
    hpl, mkl = {}, {}
    for n in sorted({k for p in long_pairs for k in p}):
        m = corona_mask(data[n], prov[n], rmin=LONG_RMIN)
        hpl[n] = highpass_log(data[n]['L'], m); mkl[n] = m
    edges += measure_edges(long_pairs, data, prov, hpl, mkl, lv_of, 'reg-long', kind='long')
    del hpl, mkl
    ref_n = 8762 if 8762 in nums else nums[len(nums) // 2]
    S, gstats = solve_graph(nums, edges, ref_n)
    # ---- moon model:  moon_i - S_i = M0 + b_level + v (t_i - tref)
    tref = float(np.median([data[n]['t'] for n in nums]))
    blev = sorted({lv_of[n] for n in good} - {REF_LEVEL})
    npar = 4 + 2 * len(blev)
    rows, rhs, who = [], [], []
    for n in good:
        for ax, key in ((0, 'cx'), (1, 'cy')):
            a = np.zeros(npar); a[ax] = data[n]['t'] - tref; a[2 + ax] = 1
            if lv_of[n] != REF_LEVEL:
                a[4 + 2 * blev.index(lv_of[n]) + ax] = 1
            rows.append(a); rhs.append(data[n]['moon'][key] - S[n][ax]); who.append((n, ax))
    A = np.array(rows); b = np.array(rhs)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = b - A @ sol
    cov = np.linalg.inv(A.T @ A) * float(res @ res) / max(len(b) - npar, 1)
    err = np.sqrt(np.diag(cov))
    v, M0 = sol[:2], sol[2:4]
    bias = {str(REF_LEVEL): dict(b=[0.0, 0.0], err=[0.0, 0.0], n=sum(lv_of[n] == REF_LEVEL for n in good), reference=True)}
    for i, e in enumerate(blev):
        bias[str(e)] = dict(b=sol[4 + 2 * i: 6 + 2 * i].tolist(), err=err[4 + 2 * i: 6 + 2 * i].tolist(),
                            n=sum(lv_of[n] == e for n in good))
    moon_res = {n: [0.0, 0.0] for n in good}
    for (n, ax), r_ in zip(who, res):
        moon_res[n][ax] = float(r_)
    print(f'    moon motion relative to sun v = ({v[0]:.4f}+-{err[0]:.4f}, {v[1]:.4f}+-{err[1]:.4f}) px/s  '
          f'|v|={np.hypot(*v):.4f} px/s = {np.hypot(*v) * 2.11:.3f} arcsec/s ; moon model rms {np.sqrt(np.mean(res ** 2)):.3f} px', flush=True)
    per_level = {}
    for e in sorted(levels):
        rr = np.array([moon_res[n] for n in good if lv_of[n] == e])
        if len(rr):
            per_level[str(e)] = dict(n=len(rr), rms_x=float(np.sqrt(np.mean(rr[:, 0] ** 2))), rms_y=float(np.sqrt(np.mean(rr[:, 1] ** 2))))
        bb = bias.get(str(e))
        print(f'      level {e:>8}: good fits {len(rr):2d}' +
              (f'  moon residual rms x={per_level[str(e)]["rms_x"]:.3f} y={per_level[str(e)]["rms_y"]:.3f} px' if len(rr) else '') +
              (f'  limb bias b=({bb["b"][0]:+.3f},{bb["b"][1]:+.3f}) +-({bb["err"][0]:.3f},{bb["err"][1]:.3f}) px' if bb else '  (no good fit, no bias)'),
              flush=True)
    # ---- comparison: direct registration vs moon-only prediction (first-version model, no bias term)
    comp = []
    for e in edges:
        a_, b_ = e['a'], e['b']
        if e['exp_a'] == e['exp_b'] or not e['used'] or a_ not in good or b_ not in good:
            continue
        pred = np.array([data[b_]['moon']['cx'] - data[a_]['moon']['cx'], data[b_]['moon']['cy'] - data[a_]['moon']['cy']]) \
            - v * (data[b_]['t'] - data[a_]['t'])
        d = np.array(e['d'])
        comp.append(dict(pair=[a_, b_], exposures=[e['exp_a'], e['exp_b']], direct=d.tolist(), moon_only_model=pred.tolist(),
                         diff=(d - pred).tolist(), diff_abs=float(np.hypot(*(d - pred)))))
        print(f'    direct vs moon-only {a_}({e["exp_a"]:.4g})-{b_}({e["exp_b"]:.4g}): direct ({d[0]:+.3f},{d[1]:+.3f}) '
              f'moon ({pred[0]:+.3f},{pred[1]:+.3f}) diff {np.hypot(*(d - pred)):.3f} px', flush=True)
    shift = {n: (-S[n]).tolist() for n in nums}                   # S_ref = 0
    moon_al = {n: [float(M0[0] + v[0] * (data[n]['t'] - tref) + X0), float(M0[1] + v[1] * (data[n]['t'] - tref) + Y0)] for n in nums}
    moon_al_meas = {n: [float(data[n]['moon']['cx'] - S[n][0] + X0), float(data[n]['moon']['cy'] - S[n][1] + Y0)] for n in good}
    MODEL.update(v=v, R_common=R_common, t_ref=tref)
    cd = [c_['diff_abs'] for c_ in comp]
    return dict(shift=shift, moon_used=good, reference=ref_n,
                method='sun: robust graph of pairwise LK registrations; moon: uniform motion + per-level limb bias',
                R_median_all_fits=R_med, R_common=R_common, good_moon_fits=good,
                rejected_moon_fits={str(n): (None if not data[n]['moon'] else dict(R=data[n]['moon']['R'], rms=data[n]['moon']['rms']))
                                    for n in nums if n not in good},
                registration_edges=edges, registration_graph=gstats, sun_position_px={n: S[n].tolist() for n in nums},
                moon_motion_px_per_s=v.tolist(), moon_motion_err_px_per_s=err[:2].tolist(),
                moon_motion_arcsec_per_s=float(np.hypot(*v) * 2.11), moon_M0_crop_px=M0.tolist(),
                moon_limb_bias_per_level=bias, moon_model_rms_px=float(np.sqrt(np.mean(res ** 2))),
                moon_model_rms_per_level=per_level, moon_model_residuals=moon_res, t_ref_s=tref,
                moon_centre_in_aligned_frame_raw=moon_al, moon_centre_in_aligned_frame_raw_measured=moon_al_meas,
                direct_vs_moon_only_model=comp,
                direct_vs_moon_only_summary=dict(n=len(cd), median_diff_px=float(np.median(cd)) if cd else None,
                                                 max_diff_px=float(np.max(cd)) if cd else None))


def lk_gain(ref, mov, mref, mmov, d0=(0.0, 0.0), iters=40, levels=(8, 4, 2, 1)):
    """LK translation + global log-gain: mov(x + d) ~ ref(x) + g on (smoothed) log radiance. For frames whose limb is
    saturated: the large-scale glare/corona brightness distribution is sun-fixed, g absorbs the brightening diamond."""
    d = np.array(d0, float); g = 0.0
    for lev in levels:
        r = cv2.resize(ref, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA) if lev > 1 else ref
        m = cv2.resize(mov, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA) if lev > 1 else mov
        mr = (cv2.resize(mref, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA) if lev > 1 else mref) > 0.99
        mm = (cv2.resize(mmov, None, fx=1 / lev, fy=1 / lev, interpolation=cv2.INTER_AREA) if lev > 1 else mmov).astype(np.float32)
        gy, gx = np.gradient(r)
        hh, ww = r.shape
        Y, X = np.mgrid[0:hh, 0:ww].astype(np.float32)
        for _ in range(iters):
            dl = (d / lev).astype(np.float32)
            mw = cv2.remap(m, X + dl[0], Y + dl[1], cv2.INTER_LINEAR)
            mmw = cv2.remap(mm, X + dl[0], Y + dl[1], cv2.INTER_NEAREST) > 0.5
            k = mr & mmw
            if k.sum() < 100:
                return d, g, int(k.sum())
            e = (mw - r - g)[k]
            J = np.c_[gx[k], gy[k], -np.ones(int(k.sum()))]
            step = -np.linalg.solve(J.T @ J, J.T @ e)
            d += step[:2] * lev; g += step[2]
            if np.hypot(*step[:2]) < 0.002:
                break
    return d, g, int(k.sum())


def register_c3(data):
    """C3 sets (diamond ring / beads, ~2 s). Findings 2026-12-04 (1:1 crops + tests):
      * the camera moved by up to ~6 px between frames 0.2 s apart (limb AND prominences shift together)
      * the diamond-ring glare biases the moon CIRCLE fit (08776: ~5 px) and breaks corona-wide registration
      * within 2 s the moon moves < 0.5 px relative to the sun, so the sharp limb-zone structure (limb edge,
        prominences, chromosphere, beads) moves rigidly with the camera
    Primary: LK on high-passed (C3_HP_SIGMA) log radiance in the limb annulus C3_ANNULUS x R, unsaturated in both,
    all pairs <= PAIR_MAX_STOPS, robust graph solve (tested: ncc 0.66-0.88, two annulus widths agree to 0.02 px).
    Frames with no usable limb edge (limb saturated, e.g. 1 s frames in the diamond ring): LK + global log-gain on
    Gaussian(C3_GAIN_SMOOTH) log radiance where BOTH frames are unsaturated and > C3_GAIN_NSIG x noise, outside
    1.1 R, against the graph-solved frame with the closest exposure (validated against the limb method: 0.5-1.3 px;
    such a frame contributes only far from the sun, where the corona is smooth). All other partners are reported."""
    nums = sorted(data)
    lv_of = {n: round(data[n]['meta']['exposure_s'], 6) for n in nums}
    fitted = [n for n in nums if data[n]['moon']]
    good = [n for n in fitted if data[n]['moon']['rms'] <= C3_RMS_GOOD and data[n]['moon']['n_used'] >= C3_MIN_NUSED]
    cen = np.median([[data[n]['moon']['cx'], data[n]['moon']['cy']] for n in (good or fitted)], axis=0)
    R = MODEL['R_common']
    L0 = data[nums[0]]['L']
    h, wd = L0.shape
    yy, xx = np.ogrid[0:h, 0:wd]
    r = np.hypot(xx - cen[0], yy - cen[1])
    ann = (r > C3_ANNULUS[0] * R) & (r < C3_ANNULUS[1] * R)
    hp, mk = {}, {}
    for n in nums:
        m = ((data[n]['w'] > 0.999) & ann).astype(np.float32)
        hp[n] = _highpass(np.maximum(data[n]['L'], 1e-6), m, C3_HP_SIGMA); mk[n] = m
    pairs = [(a, b) for i, a in enumerate(nums) for b in nums[i + 1:] if stops(lv_of[a], lv_of[b]) <= PAIR_MAX_STOPS]
    prov = {n: dict(cx=cen[0], cy=cen[1], R=R) for n in nums}
    edges = measure_edges(pairs, data, prov, hp, mk, lv_of, 'limb')
    for e in edges:                                    # an edge needs real common structure
        if e['used'] and not (e['ncc'] >= C3_NCC_MIN):
            e['used'] = False
            print(f'    limb edge {e["a"]}-{e["b"]} dropped (ncc {e["ncc"]:.3f} < {C3_NCC_MIN})', flush=True)
    del hp, mk
    connected = sorted({e['a'] for e in edges if e['used']} | {e['b'] for e in edges if e['used']})
    tm = float(np.median([data[n]['t'] for n in nums]))
    ref = min(connected, key=lambda n: abs(data[n]['t'] - tm))
    S, gstats = solve_graph(connected, edges, ref)
    # ---- frames without a usable limb: gain-LK on smoothed log radiance
    gain_reg = {}
    for n in [k for k in nums if k not in connected]:
        def prep(k):
            Ls = cv2.GaussianBlur(data[k]['L'], (0, 0), C3_GAIN_SMOOTH)
            far = data[k]['L'][r > 3.0 * R]
            noise = 1.4826 * np.median(np.abs(np.diff(far.ravel()))) / np.sqrt(2) / C3_GAIN_SMOOTH
            m = ((data[k]['w'] > 0.999) & (Ls > C3_GAIN_NSIG * noise) & (r > 1.1 * R)).astype(np.float32)
            return np.log(np.maximum(Ls, 1e-9)).astype(np.float32), cv2.erode(m, np.ones((5, 5), np.uint8))
        ln, mn = prep(n)
        est = []
        for a in sorted(connected, key=lambda k: (stops(lv_of[k], lv_of[n]), abs(data[k]['t'] - data[n]['t']))):
            if stops(lv_of[a], lv_of[n]) > PAIR_MAX_STOPS:
                continue
            la, ma = prep(a)
            d, g, npx = lk_gain(la, ln, ma, mn)
            est.append(dict(partner=a, partner_exp=lv_of[a], d=d.tolist(), gain=float(np.exp(g)), npx=npx,
                            S=(S[a] + d).tolist()))
            print(f'    gain-LK {a}({lv_of[a]:.4g}s) -> {n}({lv_of[n]:.4g}s): d=({d[0]:+.3f},{d[1]:+.3f}) gain={np.exp(g):.3f} npx={npx}'
                  f' -> S=({S[a][0] + d[0]:+.3f},{S[a][1] + d[1]:+.3f})', flush=True)
        if not est:
            raise RuntimeError(f'C3 frame {n}: no limb edge and no gain-LK partner')
        S[n] = np.array(est[0]['S'])
        allS = np.array([e_['S'] for e_ in est])
        gain_reg[n] = dict(used_partner=est[0]['partner'], estimates=est,
                           spread_px=(allS.std(axis=0).tolist() if len(est) > 1 else None))
    shift = {n: (-S[n]).tolist() for n in nums}
    # moon (circle fits, R fixed) reported in the aligned frame; one common moon position for the merge = median
    moon_al = {n: [data[n]['moon']['cx'] - S[n][0] + X0, data[n]['moon']['cy'] - S[n][1] + Y0] for n in fitted}
    use_m = [n for n in good if n in moon_al] or list(moon_al)
    mc = np.median([moon_al[n] for n in use_m], axis=0).tolist()
    for n in nums:
        print(f'    C3 {n} ({lv_of[n]:.4g}s): shift=({shift[n][0]:+.3f},{shift[n][1]:+.3f})' +
              (f'  moon fit in aligned frame ({moon_al[n][0]:.2f},{moon_al[n][1]:.2f}) rms={data[n]["moon"]["rms"]:.2f}'
               if n in moon_al else ''), flush=True)
    return dict(shift=shift, moon_used=use_m, reference=ref,
                method='limb-annulus LK graph (sharp limb-zone structure); saturated-limb frames: gain-LK on smoothed log radiance',
                R_common=R, frames_with_good_moon_fit=good, registration_edges=edges, registration_graph=gstats,
                gain_registered_frames=gain_reg, sun_position_px={n: S[n].tolist() for n in nums},
                moon_fit_in_aligned_frame_raw=moon_al,
                moon_centre_in_aligned_frame_raw={n: mc for n in nums},
                moon_fit_spread_in_aligned_frame_px=np.std([moon_al[n] for n in use_m], axis=0).tolist(),
                time_span_s=float(max(data[n]['t'] for n in nums) - min(data[n]['t'] for n in nums)))


def _highpass(L, mask, sigma):
    lg = np.log(np.maximum(L, 1e-7)).astype(np.float32)
    m = mask.astype(np.float32)
    num = cv2.GaussianBlur(lg * m, (0, 0), sigma); den = cv2.GaussianBlur(m, (0, 0), sigma)
    return (np.where(den > 1e-3, lg - num / np.maximum(den, 1e-3), 0) * m).astype(np.float32)


if __name__ == '__main__':
    only = [a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('--only=')]
    main(measure_only='--measure-only' in sys.argv, only=only[0].split(',') if only else None)
