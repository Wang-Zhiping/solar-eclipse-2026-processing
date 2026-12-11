"""
Step 4: masked composite ("natural" final image). Deterministic: every parameter is a constant below and is written
to <id>_composite.json. Masks are computed from the data (brightness, colour, geometry), never painted by hand.

Input : 06_HDR_output/<id>/<id>_A_linear_32f.tif, <id>_merge.json, <id>_process.json (s0), <id>_clipped_all_frames.png
Idea  : the three parts of the scene have very different brightness and need different tone curves. Each part is
        rendered on its own and the parts are joined with soft masks:
  corona      log luminance l = asinh(Y/(2 s0)), radial mean profile mu(r) (as hdr_process). st = l - mu(r).
              structure  = AZ_GAMMA * G(AZ_SIGMA) st + (st - G(AZ_SIGMA) st) + sum_k MS_GAINS[k] * DoG band_k(st)
                           (large-scale streamer / coronal-hole contrast compressed, fine structure kept + boosted;
                            masked blur, moon and corona separate)
              envelope   = ENV_GAMMA * (mu(r) - l_veil)
                           l_veil (black point), measured, not chosen:
                             totality: median l inside VEIL_R x R of the moon = sky brightness in front of the moon
                             C3:       median l in the VEIL_SKY_C3 annulus (the moon is full of diamond-ring glare)
                           Everything at or below the veil -> black; the natural radial fall-off is kept, compressed.
              l_c = envelope + STRUCT_GAIN * structure;  D_c = tone(l_c / hi_c, TONE_K),
              hi_c = percentile C_HI_PCT of l_c in the C_HI_ZONE annulus (prominences excluded)
  prominences mask = smoothstep on colour ln(R/G) (PROM_RED_T) x smoothstep on brightness (PROM_Y_T) inside PROM_ZONE,
              dilated PROM_DILATE px, feathered PROM_FEATHER px. Corona ln(R/G) = 0.32-0.38, prominences and
              chromosphere 1.05-1.46 (HDR01, as-shot colour).
              l_p = l_base + PROM_BIG_GAMMA * (B - l_base) + PROM_MID_GAIN * (l - B)
                    + PROM_DETAIL_GAIN * (l - G(PROM_DETAIL_SIGMA) l),   B = G(PROM_BIG_SIGMA) l
              (the overall "blob" brightness compressed, knots and threads amplified)
              D_p = PROM_D_LO + (1 - PROM_D_LO) * tone((l_p - l_base) / (l_top - l_base), PROM_TONE_K)
              l_base = percentile PROM_LO_PCT of l in the mask, l_top = percentile PROM_TOP_PCT of l_p in the mask.
              PROM_JOIN = 'replace': inside the mask D_p replaces the corona (with max(D_c, D_p) the bright inner
              corona set the floor and the prominence became a flat blob); no EXPOSURE roll-off inside the mask
  moon        totality: earthshine. m = l - mu(r) - quadratic surface fitted inside MOON_FIT_R (veil gradient),
              Gaussian MOON_TEX_SMOOTH px, D_m = base * (1 + MOON_TEX_REL * tanh(m / (2 robust std))), fading to
              base between (MOON_TEX_R - MOON_TEX_FADE) and MOON_TEX_R. Verified as real: groups with no common
              frame agree (HDR02 vs HDR03 correlation 0.87).
              base = median of the corona curve D_c inside the moon: the moon gets exactly the brightness the same
              black point and tone curve give the data there (~0.023; the light in front of the moon is sky glow,
              slightly brighter than the far sky). C3: flat MOON_BASE_D_C3 (the moon interior is lens glare).
              Both x MOON_BRIGHTNESS (user 2026-12-04: "a little brighter").
  limb band   R - LIMB_IN .. R + LIMB_OUT px, fading over LIMB_FADE px: no spatial filters there (they overshot on the
              steep limb ramp = bright line at R + dark line at R+1 = "double edge"). Corona: l_c = a curve monotonic
              in l through the same point as outside (mu_out = mu(R + LIMB_OUT)): ENV_GAMMA (l - l_veil) below mu_out,
              ENV_GAMMA (mu_out - l_veil) + STRUCT_GAIN (l - mu_out) above. Prominences: l_p = l_base +
              PROM_BIG_GAMMA (l - l_base). Prominence mask grown PROM_LIMB_GROW px (weighted by the band and by
              clip((l - l_veil) / (l_base - l_veil)): dark gap pixels are not taken in, D_p has a 0.45 floor) and cut
              at R - LIMB_IN (it reaches the moon edge, no corona sliver underneath). Colour within LIMB_COLOUR_PX of the limb =
              local corona colour just outside (lens lateral chromatic aberration fringe), prominences excluded.
              Checked: radial profiles at 72 angles, no dip > 0.03 between R-1 and R+10 px.
  beads (C3)  crescent / Baily's beads zone from the group's shortest frame under one smooth curve (BEADS_SINGLE_FRAME,
              user 2026-12-05); zone map composite/<id>_mask_beads_single_frame_16bit.tif
  tone(u, k)  = tanh(k * softplus(u)), softplus width TONE_TOE: smooth, always inside (0, 1), nothing clipped.
  colour      1. chromaticity of the HDR (Gaussian CHROMA_SMOOTH px) in sRGB-linear
              2. white balance WB_MODE = 'as_shot' (default): the camera's own (EXIF WhiteBalance = Manual,
                 LightSource = Daylight). Checked: LibRaw's standard sRGB pipeline with the camera WB gives the same
                 inner-corona colour R:G:B = 2.19 : 1 : 0.30 (linear). The corona is orange because the sun stood 9.0 deg
                 high (northern Spain, 18:29:44 UTC; air mass 6.1): sunset-coloured sunlight lights the corona.
                 Option 'K_corona': inner corona (WB_ZONE, prominences excluded) -> white ("colour above the atmosphere").
              3. gamut: where a channel is negative, mix with the grey of the same luminance (hue kept) -> sRGB gamut
                 In 'K_corona' the prominence mask keeps the camera colour (PROM_KEEP_CAMERA_COLOUR): red, not pink.
              4. g(D^1.8) drives the BRIGHTEST channel (max-RGB) everywhere, g(x) = 1 - (1 - x)^EXPOSURE
                 (x EXPOSURE brighter in darks and mid-tones, highlights rolled off to 1, nothing clipped): hue exact, nothing overflows, and the
                 H-alpha red of the prominences keeps its gradation instead of clipping to one red
              5. inside the moon: one colour = median colour of the moon interior (the real colour of the sky veil
                 there, without chroma noise); white where saturated in every frame (no colour information there,
                 SAT_DILATE / SAT_FEATHER); black in the frame-border strip without data (BORDER_PX)
              6. sRGB-linear -> ProPhoto (sRGB gamut lies inside ProPhoto)
Outputs (06_HDR_output/<id>/composite/), full canvas, no crop:
  <id>_C_16bit.tif   uint16 ProPhoto gamma 1.8 (the final image)
  <id>_C_32f.tif     float32 linear ProPhoto (same image, linear, for further work in 32-bit)
  <id>_part_corona_16bit.tif, _part_prominence_16bit.tif, _part_moon_16bit.tif   each part's tone value D (grey)
  <id>_mask_prominence_16bit.tif, _mask_moon_16bit.tif                              the masks used to join them
Extra version, `python hdr_composite.py --white [group ...]` (WB_MODE = 'K_corona', everything else identical):
  06_HDR_output/<id>/composite_white/<id>_CW_16bit.tif, <id>_CW_32f.tif, and <id>_composite_white.json.
  `--half`: the K-corona gains at half strength (gains ** 0.5): corona colour between the camera's orange and white
  -> composite_half/<id>_CH_16bit.tif, <id>_CH_32f.tif, <id>_composite_half.json.
  Parts and masks are the same as above (they do not depend on the white balance) and are not written again.
"""
import os, sys, json, time
import numpy as np, cv2, tifffile
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H
import hdr_process as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, '06_HDR_output')
CFG = json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))

VEIL_R = 0.6                    # x R (totality)
VEIL_SKY_C3 = (4.5, 5.5)        # x R: C3 groups, sky annulus for the black point
ENV_GAMMA = 0.35                # fraction of the (log) radial fall-off kept
AZ_GAMMA = 0.6                  # fraction of the large-scale (> AZ_SIGMA) azimuthal contrast kept (streamers vs holes)
AZ_SIGMA = 36.0                 # px
STRUCT_GAIN = 1.5               # structure (relative to the radial mean) amplified 1.5x: corona detail stands out
MS_SIGMAS = (1.5, 4.0, 12.0, 36.0)
MS_GAINS = (0.25, 1.0, 1.0, 0.5)
C_HI_ZONE = (1.03, 1.3)         # x R
C_HI_PCT = 99.9
TONE_K = 1.5                    # corona: D = tanh(TONE_K * u) (D drives the brightest channel)
TONE_TOE = 0.02
PROM_ZONE = (0.995, 1.3)        # x R
PROM_RED_T = (0.60, 0.90)       # ln(R/G) smoothstep
PROM_Y_T = (2.0, 3.0)           # x corona median luminance at 1.02 R: smoothstep on brightness
PROM_COLOUR_SMOOTH = 1.0        # px Gaussian on R, G before the ratio (noise)
PROM_DILATE = 2                 # px
PROM_FEATHER = 1.5              # px Gaussian
PROM_DETAIL_SIGMA = 1.0         # px: fine detail (knots, thin threads) ...
PROM_DETAIL_GAIN = 1.0          #     ... amplified by this
PROM_BIG_SIGMA = 5.0            # px: the prominence's overall brightness (the "blob") ...
PROM_BIG_GAMMA = 0.4            #     ... compressed to 40 %, everything finer than PROM_BIG_SIGMA kept x PROM_MID_GAIN
PROM_MID_GAIN = 2.3             # was 2.0; user 2026-12-04: "dark parts a bit darker, a little more contrast"
PROM_TONE_K = 1.2               # prominences: own curve over their own range
PROM_D_LO = 0.45                # prominence display range starts here (its own dimmest part, 5th percentile); was 0.55
PROM_LO_PCT = 5.0
PROM_JOIN = 'replace'           # inside the mask the prominence part REPLACES the corona (user 2026-12-04: more detail).
                                # Before: max(corona, prominence) -> the bright inner corona at the limb set the floor and
                                # the prominence had only the top ~10 % of the range: a flat blob
PROM_NO_EXPOSURE = True         # the x EXPOSURE roll-off is not applied inside the mask (it flattens the top of the range)
PROM_TOP_PCT = 99.8             # percentile of l_p inside the mask = top of the prominence tone curve
MOON_TEX_R = 0.99               # x R: earthshine texture used inside this radius
MOON_FIT_R = 0.88               # x R: quadratic veil fit only here (the veil rises steeply near the limb)
MOON_TEX_FADE = 0.03            # x R: fades to the base level over this width towards MOON_TEX_R
MOON_TEX_SMOOTH = 6.0           # px (maria are 50-200 px; 2 px left mostly noise)
MOON_BASE_D = 'data'            # totality: moon base = median of the corona tone curve D_c inside the moon (same black
                                # point and curve as the sky, ~0.023). Was 0.05 = about 4x too bright in linear (user 2026-12-04)
MOON_BASE_D_C3 = 0.023          # C3: the moon interior is lens glare (no information) -> the totality data value
WB_STRENGTH = 1.0               # K_corona gains ** this (set by --white = 1.0 / --half = 0.5)
VARIANT = ('composite', 'C')    # output sub-folder and file tag (camera colour); --white / --half change it
EXPOSURE = 2.0                 # overall brightness factor (darks/mids x2, highlights rolled off, nothing clipped)
PROM_KEEP_CAMERA_COLOUR = 0.0   # white version only: 1 = prominences keep the camera colour (red). 0 = the white
                                # balance applies to them too (pink): the user's choice 2026-12-04 ("keep the pink")
MOON_TEX_REL = 0.9             # earthshine amplitude as a fraction of the base: D_m in (0.1, 1.9) x base, never clipped
MOON_EDGE_FEATHER = 1.0         # px between moon part and the rest
MOON_BRIGHTNESS = 1.4           # x the data moon base (tone value D). User 2026-12-04: "the moon is still too dark, a
                                # little brighter": 1.4 in D = x1.8 in linear light (sRGB ~7/255 -> ~13/255), texture kept
LIMB_IN, LIMB_OUT, LIMB_FADE = 2.0, 5.0, 6.0   # px: limb band R-LIMB_IN .. R+LIMB_OUT, fading out over LIMB_FADE.
                                # Inside it the corona and prominence curves are MONOTONIC in the data (no detail filters):
                                # the multi-scale structure terms (Gaussians split at R) overshot on the steep limb ramp and
                                # made a bright line at R and an almost black one at R+1 px = a "double edge" (user's 1:1
                                # screenshot of HDR01, 2026-12-04; the merged data itself rises monotonically there)
PROM_LIMB_GROW = 3              # px: prominence mask carried down to the moon edge (see prominence mask), within the
                                # limb band; there the prominence brightness also fades to black with the data
LIMB_COLOUR_PX = 3.0            # px: limb colour fringe (lens lateral chromatic aberration) -> local corona colour
BORDER_PX = 12                  # frame border strip (as hdr_process)
SAT_DILATE = 3                  # px: saturated-in-all-frames area grown by this (debayer colour fringe) ...
SAT_FEATHER = 1.5               # px ... and feathered; there the colour is set neutral
CHROMA_SMOOTH = 1.0             # px Gaussian on RGB for the chromaticity ratio only
WB_MODE = 'as_shot'             # 'as_shot': the camera's white balance (Manual = Daylight, EXIF) = the real recorded
                                # colour (user's choice 2026-12-04). 'K_corona': inner corona -> white (option)
WB_ZONE = (1.1, 1.5)            # x R
# C3 groups: crescent / Baily's beads zone from ONE frame (user 2026-12-05, option B: "the beads look strange, worse
# than a single frame"). Why: near the crescent every longer frame is saturated, so the HDR there already IS the
# shortest frame, but the corona rendering (radial profile + structure terms) made the saturated crescent grey (D ~0.57),
# a bright ring at its saturation edge and a flat, hard-edged orange plateau of glare with concentric arcs. Further out
# the glare of the earlier, longer frames (smaller crescent) is mixed in. In the zone the image is now the group's
# SHORTEST frame (one instant) under one smooth monotonic curve: V = V_lo * (Y / BEAD_Y_LO) ** gamma, max-RGB in
# display-linear sRGB, gamma so that saturation -> 1 (white) and V_lo = the median final composite value where the
# frame's radiance is BEAD_Y_LO (matching level at the zone edge). Colour = the frame's own (same white-balance gains),
# neutral where saturated. Zone weight = smoothstep(log Y, log BEAD_Y_LO, log BEAD_Y_HI) x (within BEAD_ZONE_PX of the
# frame's saturated crescent, fading over BEAD_ZONE_FADE) x (inside the moon only BEAD_IN_MOON_PX at the limb: the
# limb is sharp, the lens glare over the moon is not wanted). Radiance in units of the HDR (saturation per second).
BEADS_SINGLE_FRAME = True
BEAD_Y_LO, BEAD_Y_HI = 6.0, 40.0
BEAD_ZONE_PX, BEAD_ZONE_FADE = 260.0, 90.0
BEAD_IN_MOON_PX = 8.0
BEAD_SMOOTH = (1.0, 2.5)        # px Gaussian on the frame: bright (crescent) / faint glare (photon noise of one frame)
BEAD_SAT_W = 0.5                # saturation weight (05_aligned _w.tif) below this = saturated
# Another frame for the zone (set by scripts/beads_08775.py; None = the group's shortest frame):
#   dict(frame=n, path=aligned float32 tif, wpath=its _w.tif, exposure_s=t, mask_tag='frame08775')
# With an override the zone also covers the group's OWN crescent (HDR saturated in every frame + its glare, by the HDR
# radiance), so the later, longer crescent of the group cannot show next to the frame's beads.
BEAD_FRAME_OVERRIDE = None
GAMUT_FIT = 'sRGB'              # colours desaturated (constant luminance and hue) into this gamut, so the
                                # H-alpha red of the prominences keeps its detail on any screen instead of clipping


SRGB_FROM_XYZD50 = np.array([[3.1338561, -1.6168667, -0.4906146],      # Bradford-adapted D50 -> sRGB (D65)
                             [-0.9787684, 1.9161415, 0.0334540],
                             [0.0719453, -0.2289914, 1.4052427]])
SRGB_Y = np.array([0.2126, 0.7152, 0.0722], np.float32)


def smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tone(u, k=None):
    su = TONE_TOE * np.logaddexp(0, u / TONE_TOE)          # softplus: smooth toe, >0
    return np.tanh((TONE_K if k is None else k) * su).astype(np.float32)          # < 1 for every input: nothing can overflow


def bead_zone(mj, lin_s, cx, cy, R, gains, hdr_rgb=None, hdr_sat=None):
    """C3: replace the crescent / beads zone of the display-linear sRGB image lin_s by the shortest frame (see
    BEADS_SINGLE_FRAME), or by BEAD_FRAME_OVERRIDE. Returns (weight map of the zone, info)."""
    ov = BEAD_FRAME_OVERRIDE
    if ov:
        n, t, fpath, wpath = ov['frame'], ov['exposure_s'], ov['path'], ov['wpath']
    else:
        aln = json.load(open(os.path.join(ROOT, '05_aligned', 'alignment.json'), encoding='utf-8'))
        n = min(mj['frames'], key=lambda k: aln['frames'][str(k)]['exposure_s'])
        fr = aln['frames'][str(n)]; t = fr['exposure_s']
        fd = os.path.join(ROOT, '05_aligned', fr['set'])
        fpath, wpath = os.path.join(fd, f'WZP{n:05d}.tif'), os.path.join(fd, f'WZP{n:05d}_w.tif')
    w = cv2.imread(wpath, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255.0
    h, wd = w.shape
    e = BORDER_PX
    sat_full = w < BEAD_SAT_W
    if ov and hdr_sat is not None:
        sat_full = sat_full | hdr_sat           # zone geometry also around the group's own crescent
    sat_full[:e] = sat_full[-e:] = False; sat_full[:, :e] = sat_full[:, -e:] = False
    yo, xo = np.ogrid[0:h, 0:wd]                # only near the limb (a shifted frame has an empty, weight-0 border)
    sat_full &= np.hypot(xo - cx, yo - cy) < 1.5 * R
    if not sat_full.any():
        return np.zeros((h, wd), np.float32), dict(used=False, reason='no saturated crescent in the shortest frame')
    ys, xs = np.nonzero(sat_full)
    m = int(BEAD_ZONE_PX) + 20
    y0, y1, x0, x1 = max(ys.min() - m, 0), min(ys.max() + m, h), max(xs.min() - m, 0), min(xs.max() + m, wd)
    sl = (slice(y0, y1), slice(x0, x1))
    S = tifffile.imread(fpath)[sl].astype(np.float32) / t
    wb, sat = w[sl], sat_full[sl]
    M_s = (SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
    c1 = cv2.GaussianBlur(S, (0, 0), BEAD_SMOOTH[0]) @ M_s.T * np.float32(gains)
    c2 = cv2.GaussianBlur(S, (0, 0), BEAD_SMOOTH[1]) @ M_s.T * np.float32(gains)
    del S
    Y1 = np.maximum(c1 @ SRGB_Y, 1e-6)
    k = smoothstep(np.log(Y1), np.log(BEAD_Y_HI), np.log(10 * BEAD_Y_HI))[..., None]
    c = k * c1 + (1 - k) * c2                     # faint glare: more smoothing (one frame's photon noise)
    del c1, c2, k
    Yb = np.maximum(c @ SRGB_Y, 1e-6)
    fsat = (wb < BEAD_SAT_W) & sat_full[sl]
    Ysat = float(np.median(Yb[fsat])) if fsat.any() else float(Yb.max())
    # zone brightness: the frame's own; with an override also the HDR's (its own crescent and glare are replaced too)
    Yz = Yb
    if ov and hdr_rgb is not None:
        Yh = (cv2.GaussianBlur(hdr_rgb[sl], (0, 0), BEAD_SMOOTH[1]) @ M_s.T * np.float32(gains)) @ SRGB_Y
        Yz = np.maximum(Yb, Yh)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy); del yy, xx
    dist = cv2.distanceTransform((~sat).astype(np.uint8), cv2.DIST_L2, 5)
    geo = 1 - smoothstep(dist, BEAD_ZONE_PX - BEAD_ZONE_FADE, BEAD_ZONE_PX)
    b = (smoothstep(np.log(Yz), np.log(BEAD_Y_LO), np.log(BEAD_Y_HI)) * geo
         * smoothstep(rr - R, -BEAD_IN_MOON_PX, 0)).astype(np.float32)
    comp = lin_s[sl]
    ring = (Yz > BEAD_Y_LO) & (Yz < 1.4 * BEAD_Y_LO) & (geo > 0.99) & (rr > R + 3)
    V_lo = float(np.median(comp.max(axis=2)[ring])) if ring.sum() > 50 else float(np.median(comp.max(axis=2)[b > 0.05]))
    gam = float(np.log(1 / V_lo) / np.log(Ysat / BEAD_Y_LO))
    Vb = np.clip(V_lo * (Yb / BEAD_Y_LO) ** gam, 0, 1)
    cp = np.maximum(c, 0)
    ch = cp / np.maximum(cp.max(axis=2, keepdims=True), 1e-12)
    nt = np.clip(cv2.GaussianBlur(1 - wb, (0, 0), 1.5), 0, 1)[..., None]       # saturated -> neutral white
    ch = nt + (1 - nt) * ch
    lin_s[sl] = (1 - b[..., None]) * comp + b[..., None] * (Vb[..., None] * ch)
    bw = np.zeros((h, wd), np.float32); bw[sl] = b
    return bw, dict(used=True, frame=n, exposure_s=t, box=[int(x0), int(y0), int(x1), int(y1)], Y_saturated=Ysat,
                    V_lo=V_lo, gamma=gam, ring_pixels=int(ring.sum()), zone_pixels_gt_half=int((b > 0.5).sum()))


def composite_group(g):
    gid = g['id']
    gd = os.path.join(OUT, gid)
    white = WB_MODE == 'K_corona'       # extra versions: separate folder and names, the as-shot version is never touched
    sub, ctag = VARIANT
    od = os.path.join(gd, sub); os.makedirs(od, exist_ok=True)
    jtag = sub
    t0 = time.time()
    mj = json.load(open(os.path.join(gd, f'{gid}_merge.json'), encoding='utf-8'))
    pj = json.load(open(os.path.join(gd, f'{gid}_process.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']; s0 = pj['s0']
    rgb = tifffile.imread(os.path.join(gd, f'{gid}_A_linear_32f.tif')).astype(np.float32)
    Y = P.lum(rgb)
    h, w = Y.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy)
    l = np.arcsinh(Y / (2 * s0)).astype(np.float32)
    rmax = float(np.max([np.hypot(cx - x, cy - y) for x in (0, w) for y in (0, h)]))
    P.R_LIMB[0] = R
    rb, mu, _ = P.radial_stats(l, cx, cy, rmax)
    mu_img = np.interp(rr, rb, mu).astype(np.float32)
    inside = (rr < R).astype(np.float32); outside = 1 - inside

    def mblur(img, s):
        o = np.zeros_like(img)
        for m in (inside, outside):
            o += m * cv2.GaussianBlur(img * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-6)
        return o

    # ---------------- corona
    is_tot = g.get('set') == 'totality'
    if is_tot:
        l_veil = float(np.median(l[rr < VEIL_R * R]))
    else:     # C3: the moon disk is filled with diamond-ring glare -> black point from the far sky instead
        l_veil = float(np.median(l[(rr > VEIL_SKY_C3[0] * R) & (rr < VEIL_SKY_C3[1] * R)]))
    st = l - mu_img
    prev, extra = st, np.zeros_like(st)
    for s, gk in zip(MS_SIGMAS, MS_GAINS):
        cur = mblur(st, s); extra += gk * (prev - cur); prev = cur
    large = mblur(st, AZ_SIGMA)
    l_c = ENV_GAMMA * (mu_img - l_veil) + STRUCT_GAIN * (AZ_GAMMA * large + (st - large) + extra)
    del prev, cur, extra, large
    # limb band: a curve that is MONOTONIC in l and uses no spatial filter, referred to a CONSTANT mean
    # mu_out = mu(R + LIMB_OUT):  l >= mu_out: ENV (mu_out - l_veil) + STRUCT_GAIN (l - mu_out)  (as l_c just outside)
    #                             l <  mu_out: ENV (l - l_veil)       (as the envelope: reaches the sky black point at
    #                                                                   l_veil and never goes below it -> no black ring)
    lb = smoothstep(-(rr - R - LIMB_OUT), -LIMB_FADE, 0).astype(np.float32) * (rr > R - LIMB_IN - LIMB_FADE)
    mu_out = float(np.interp(R + LIMB_OUT, rb, mu))
    l_lim = np.where(l >= mu_out, ENV_GAMMA * (mu_out - l_veil) + STRUCT_GAIN * (l - mu_out), ENV_GAMMA * (l - l_veil))
    l_c = (1 - lb) * l_c + lb * l_lim
    del l_lim

    # ---------------- prominence mask (colour x brightness, limb zone)
    Rs = cv2.GaussianBlur(rgb[..., 0], (0, 0), PROM_COLOUR_SMOOTH)
    Gs = cv2.GaussianBlur(rgb[..., 1], (0, 0), PROM_COLOUR_SMOOTH)
    with np.errstate(invalid='ignore', divide='ignore'):
        red = np.log(np.maximum(Rs, 1e-9) / np.maximum(Gs, 1e-9))
    del Rs, Gs
    y_lim = float(np.interp(1.02 * R, rb, 2 * s0 * np.sinh(mu)))         # corona median luminance at 1.02 R
    zone = (rr > PROM_ZONE[0] * R) & (rr < PROM_ZONE[1] * R)
    pm = smoothstep(red, *PROM_RED_T) * smoothstep(Y / y_lim, *PROM_Y_T) * zone
    pm = cv2.dilate(pm.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PROM_DILATE + 1,) * 2))
    pm = np.clip(cv2.GaussianBlur(pm, (0, 0), PROM_FEATHER), 0, 1)
    # at the limb the mask is only partial (0.15-0.45 at R .. R+1 px: limb-blurred colour), so a sliver of the brighter
    # corona showed between moon and prominence as an extra line: between R - LIMB_IN and R + PROM_LIMB_GROW the mask
    # takes the maximum over a PROM_LIMB_GROW px disc (the prominence reaches down to the moon edge)
    pg = cv2.dilate(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PROM_LIMB_GROW + 1,) * 2))
    # the growth follows the limb band weight lb (full to R + LIMB_OUT, fading over LIMB_FADE): a hard limit at R + 3 px
    # left a notch in the mask there (high - low - high, found in HDR02/03/08 at the bottom limb).
    # Cut at R - LIMB_IN (not at R): the moon mask is feathered 1 px inside R, a cut at R let the bright corona into
    # that ring under the prominences; inside the moon the moon part covers it anyway
    # The grown part also follows the data brightness: D_p has a floor PROM_D_LO (0.45), so dark pixels at the moon edge
    # taken into the mask became a pink rim that is not in the data (HDR08). Growth x clip((l - l_veil) / (l_base0 -
    # l_veil)), l_base0 = PROM_LO_PCT percentile of l in the ungrown mask: dark pixels stay corona (dark there)
    core = pm > 0.5
    l_base0 = float(np.percentile(l[core], PROM_LO_PCT)) if core.sum() > 50 else float(l.max())
    gfac = np.clip((l - l_veil) / max(l_base0 - l_veil, 1e-6), 0, 1).astype(np.float32)
    pm = (pm + (np.maximum(pm, pg) - pm) * lb * gfac) * (rr > R - LIMB_IN)
    del core, gfac
    del red, pg

    # corona display range: annulus without prominences
    zc = (rr > C_HI_ZONE[0] * R) & (rr < C_HI_ZONE[1] * R) & (pm < 0.01)
    hi_c = float(np.percentile(l_c[zc], C_HI_PCT))
    D_c = tone(l_c / hi_c)

    # ---------------- prominence part
    has_prom = bool((pm > 0.5).sum() > 50)
    l_base = float(np.percentile(l[pm > 0.5], PROM_LO_PCT)) if has_prom else float(np.arcsinh(y_lim / (2 * s0)))
    big = mblur(l, PROM_BIG_SIGMA)
    l_p = (l_base + PROM_BIG_GAMMA * (big - l_base) + PROM_MID_GAIN * (l - big)
           + PROM_DETAIL_GAIN * (l - mblur(l, PROM_DETAIL_SIGMA)))
    # limb band: no detail filters (they overshoot on the limb ramp), a monotonic line in l through the same point:
    # big -> l at the limb, i.e. l_base + PROM_BIG_GAMMA * (l - l_base)
    l_p = (1 - lb) * l_p + lb * (l_base + PROM_BIG_GAMMA * (l - l_base))
    del big
    l_top = float(np.percentile(l_p[pm > 0.5], PROM_TOP_PCT)) if has_prom else l_base + 1.0
    D_base = float(tone(np.float32(ENV_GAMMA * (np.interp(1.02 * R, rb, mu) - l_veil) / hi_c)))
    D_p = PROM_D_LO + (1 - PROM_D_LO) * tone((l_p - l_base) / (l_top - l_base), PROM_TONE_K)
    del l_p

    # ---------------- moon (earthshine)
    half = int(R)
    by0, bx0 = int(cy) - half, int(cx) - half
    box = (slice(by0, by0 + 2 * half), slice(bx0, bx0 + 2 * half))
    rb_ = rr[box]
    mres = l[box] - mu_img[box]
    fit = rb_ < MOON_FIT_R * R
    yv, xv = np.nonzero(fit)
    A = np.c_[np.ones(len(xv)), xv, yv, xv * xv, yv * yv, xv * yv].astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, mres[fit].astype(np.float64), rcond=None)
    yA, xA = np.mgrid[0:2 * half, 0:2 * half].astype(np.float64)
    surf = coef[0] + coef[1] * xA + coef[2] * yA + coef[3] * xA ** 2 + coef[4] * yA ** 2 + coef[5] * xA * yA
    tex = cv2.GaussianBlur((mres - surf).astype(np.float32), (0, 0), MOON_TEX_SMOOTH)
    tex -= np.median(tex[fit])
    tsd = float(1.4826 * np.median(np.abs(tex[fit])))
    fade = np.clip((MOON_TEX_R * R - rb_) / (MOON_TEX_FADE * R), 0, 1)
    m_base = MOON_BRIGHTNESS * (float(np.median(D_c[box][fit])) if is_tot else MOON_BASE_D_C3)
    D_m = np.full((h, w), m_base, np.float32)
    if is_tot:     # earthshine only in totality (C3: glare inside the moon, no texture visible)
        D_m[box] = m_base * (1 + MOON_TEX_REL * np.tanh(tex / (2 * tsd)) * fade)
    mm = np.clip((R - rr) / MOON_EDGE_FEATHER, 0, 1).astype(np.float32)

    # ---------------- join + colour
    D_out = D_c * (1 - pm) + (D_p if PROM_JOIN == 'replace' else np.maximum(D_c, D_p)) * pm
    D = D_out * (1 - mm) + D_m * mm
    clp = cv2.imread(os.path.join(gd, f'{gid}_clipped_all_frames.png'), cv2.IMREAD_GRAYSCALE)
    nodata = np.zeros((h, w), bool)
    if clp is not None:          # frame-border strip without data after alignment -> black sky (not photosphere)
        e = np.zeros((h, w), bool); e[:BORDER_PX, :] = e[-BORDER_PX:, :] = True; e[:, :BORDER_PX] = e[:, -BORDER_PX:] = True
        nodata = (clp > 0) & e
        D[nodata] = 0.0
    # saturated in every frame (C3 photosphere): the colour carries no information -> neutral white, not prominence
    satw = np.zeros((h, w), np.float32)
    if clp is not None and ((clp > 0) & ~nodata).any():
        s_ = ((clp > 0) & ~nodata).astype(np.uint8)
        s_ = cv2.dilate(s_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SAT_DILATE + 1,) * 2))
        satw = np.clip(cv2.GaussianBlur(s_.astype(np.float32), (0, 0), SAT_FEATHER), 0, 1)
    # colour. 1) chromaticity of the HDR, converted to sRGB-linear and pulled into the sRGB gamut by mixing with its
    #    own grey (same luminance, same hue) only where a channel is negative -> a displayable colour of the same hue.
    # 2) the tone value D drives the BRIGHTEST channel (max-RGB). The H-alpha red of the prominences (R/G ~ 4) is far
    #    outside every screen gamut; with luminance-driven mapping (or ProPhoto values shown on a screen) every
    #    prominence pixel clips to the same red and the detail disappears. Here R carries the full gradation.
    M_s = (SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)
    c = cv2.GaussianBlur(rgb, (0, 0), CHROMA_SMOOTH) @ M_s.T            # chroma noise only (luminance untouched)
    wb_gain = [1.0, 1.0, 1.0]
    if WB_MODE == 'K_corona':
        # white reference = median colour of the inner corona (K-corona = photospheric light scattered by free
        # electrons, wavelength-independent -> the colour of sunlight). Gains keep the luminance unchanged.
        zwb = (rr > WB_ZONE[0] * R) & (rr < WB_ZONE[1] * R) & (pm < 0.01) & (Y > 0)
        cm = np.median(c[zwb], axis=0)
        gn = float(cm @ SRGB_Y) / np.maximum(cm, 1e-12)
        # prominences keep the camera colour (mask): H-alpha is a 656 nm line, its blue signal is only the blue
        # filter's leak; the x4 blue gain (made for the reddened continuum) would turn the red prominences pink
        gn = gn ** WB_STRENGTH          # 1 = white corona, 0.5 = halfway (geometric) between camera colour and white
        gmix = 1 + (gn.astype(np.float32) - 1) * (1 - pm[..., None] * PROM_KEEP_CAMERA_COLOUR)
        c *= gmix
        wb_gain = gn.tolist()
    Yc = (c @ SRGB_Y)[..., None]
    with np.errstate(invalid='ignore', divide='ignore'):
        f_lo = np.where(c < 0, Yc / (Yc - c), 1.0)
    fac = np.clip(np.nan_to_num(f_lo.min(axis=2), nan=1.0), 0, 1)
    over = fac < 1
    c = np.maximum(Yc + fac[..., None] * (c - Yc), 0)
    del f_lo, Yc
    mxc = c.max(axis=2)
    Yc2 = c @ SRGB_Y
    with np.errstate(invalid='ignore', divide='ignore'):
        r_max = np.where(mxc[..., None] > 0, c / mxc[..., None], 1.0)       # D drives the brightest channel
    ratio = np.clip(np.nan_to_num(r_max, nan=1.0, posinf=1.0, neginf=1.0), 0, 1).astype(np.float32)
    # limb colour fringe (lateral chromatic aberration of the lens: bluish on one side, yellowish on the other, 1-2 px):
    # within LIMB_COLOUR_PX of the limb the colour is the corona colour just outside (masked Gaussian of the colour at
    # r > R + LIMB_COLOUR_PX + 1), fading back over 3 px; prominences keep their own colour. Brightness untouched.
    ob = (rr > R + LIMB_COLOUR_PX + 1).astype(np.float32)
    ref = cv2.GaussianBlur(ratio * ob[..., None], (0, 0), 4.0) / np.maximum(cv2.GaussianBlur(ob, (0, 0), 4.0), 1e-6)[..., None]
    cb = (smoothstep(-(rr - R - LIMB_COLOUR_PX), -3.0, 0) * (rr > R - LIMB_IN - 1) * (1 - pm))[..., None].astype(np.float32)
    ratio = ratio * (1 - cb) + np.clip(ref, 0, 1) * cb
    del ob, ref, cb
    # inside the moon: the real colour there is the sky veil's; one median colour (no chroma noise in the dark)
    moon_col = np.median(ratio[rr < MOON_FIT_R * R], axis=0)
    ratio = ratio * (1 - mm[..., None]) + moon_col * mm[..., None]
    ratio = ratio * (1 - satw[..., None]) + satw[..., None]             # neutral where saturated in all frames
    del c, mxc, Yc2, r_max
    # brightness: x EXPOSURE in the darks and mid-tones, the brightest stays at 1 without clipping:
    #   g(x) = 1 - (1 - x)^EXPOSURE, slope EXPOSURE at 0, g(1) = 1, monotonic (user 2026-12-04: "about 2x brighter")
    x = D ** 1.8
    gx = 1 - (1 - x) ** EXPOSURE
    if PROM_NO_EXPOSURE:
        gx = gx * (1 - pm) + x * pm
    lin_s = gx[..., None] * ratio                                       # sRGB-linear
    del x, gx
    del ratio
    mx = lin_s.max(axis=2); scaled = mx > 1                             # bright saturated corona: scale the pixel
    lin_s[scaled] /= mx[scaled][:, None]                                #   down as a whole (hue kept, no channel clipped)
    over = over | scaled
    del mx
    beads = dict(used=False)
    bmask = None
    if not is_tot and BEADS_SINGLE_FRAME:
        hsat = ((clp > 0) & ~nodata) if clp is not None else None
        bmask, beads = bead_zone(mj, lin_s, cx, cy, R, wb_gain, hdr_rgb=rgb, hdr_sat=hsat)
        print(f'  {gid} beads zone: {beads}', flush=True)
    lin = np.clip(lin_s @ np.linalg.inv(M_s).T.astype(np.float32), 0, None)   # -> ProPhoto (sRGB gamut is inside it)
    del lin_s
    neg = 0
    wtxt = f', K-corona white balance at strength {WB_STRENGTH:g} (1 = white corona)' if white else ''
    H.write_tiff(os.path.join(od, f'{gid}_{ctag}_32f.tif'), lin.astype(np.float32), gamma=1.0, flip=0,
                 description=f'{gid} masked composite{wtxt}, linear ProPhoto (display-referred)')
    enc = np.minimum(lin, 1.0) ** (1 / 1.8)       # in-gamut sRGB is inside ProPhoto [0,1]; min() is float-rounding safety only
    H.write_tiff(os.path.join(od, f'{gid}_{ctag}_16bit.tif'), np.round(enc * 65535).astype(np.uint16), gamma=1.8, flip=0,
                 description=f'{gid} masked composite (corona / prominences / moon){wtxt}, ProPhoto gamma 1.8')
    # parts and masks do not depend on the white balance: written by every run into composite\ (2026-12-04: only the
    # chosen 0.95 version is produced now, so they must not depend on the camera-colour run)
    pd_ = os.path.join(gd, 'composite'); os.makedirs(pd_, exist_ok=True)
    for name, img in (('part_corona', D_c), ('part_prominence', D_p), ('part_moon', D_m),
                      ('mask_prominence', pm), ('mask_moon', mm)):
        P.write_gray(os.path.join(pd_, f'{gid}_{name}_16bit.tif'), np.round(np.clip(img, 0, 1) * 65535).astype(np.uint16),
                     f'{gid} composite {name}')
    if bmask is not None:
        mtag = BEAD_FRAME_OVERRIDE['mask_tag'] if BEAD_FRAME_OVERRIDE else 'single_frame'
        P.write_gray(os.path.join(pd_, f'{gid}_mask_beads_{mtag}_16bit.tif'),
                     np.round(np.clip(bmask, 0, 1) * 65535).astype(np.uint16), f'{gid} zone taken from the shortest frame')
    info = dict(group=gid, centre_display=[cx, cy], R=R, s0=s0, l_veil=l_veil,
                Y_veil=float(2 * s0 * np.sinh(l_veil)), hi_corona=hi_c, corona_Y_at_1_02R=y_lim,
                prominence=dict(found=has_prom, mask_pixels_gt_half=int((pm > 0.5).sum()), l_base=l_base, l_top=l_top,
                                D_base=D_base),
                white_balance_gains_sRGB_linear=wb_gain, veil_source='moon interior' if is_tot else f'sky {VEIL_SKY_C3} x R',
                border_nodata_pixels=int(nodata.sum()),
                moon=dict(base_D=m_base, quadratic_coef=coef.tolist(), texture_robust_std=tsd),
                pixels_scaled_into_gamut=int(over.sum()), pixels_negative_channel=neg, beads_single_frame=beads,
                params=dict(VEIL_R=VEIL_R, VEIL_SKY_C3=VEIL_SKY_C3, BORDER_PX=BORDER_PX, SAT_DILATE=SAT_DILATE, SAT_FEATHER=SAT_FEATHER, ENV_GAMMA=ENV_GAMMA, AZ_GAMMA=AZ_GAMMA, AZ_SIGMA=AZ_SIGMA,
                            CHROMA_SMOOTH=CHROMA_SMOOTH, STRUCT_GAIN=STRUCT_GAIN, MS_SIGMAS=MS_SIGMAS, MS_GAINS=MS_GAINS,
                            C_HI_ZONE=C_HI_ZONE, C_HI_PCT=C_HI_PCT, TONE_K=TONE_K, TONE_TOE=TONE_TOE, PROM_ZONE=PROM_ZONE,
                            PROM_RED_T=PROM_RED_T, PROM_Y_T=PROM_Y_T, PROM_COLOUR_SMOOTH=PROM_COLOUR_SMOOTH,
                            PROM_DILATE=PROM_DILATE, PROM_FEATHER=PROM_FEATHER, PROM_DETAIL_SIGMA=PROM_DETAIL_SIGMA,
                            PROM_DETAIL_GAIN=PROM_DETAIL_GAIN, PROM_TOP_PCT=PROM_TOP_PCT, MOON_TEX_R=MOON_TEX_R,
                            MOON_TEX_FADE=MOON_TEX_FADE, MOON_FIT_R=MOON_FIT_R, PROM_TONE_K=PROM_TONE_K, PROM_D_LO=PROM_D_LO, GAMUT_FIT=GAMUT_FIT, WB_MODE=WB_MODE, WB_ZONE=WB_ZONE, MOON_TEX_SMOOTH=MOON_TEX_SMOOTH, MOON_BASE_D=MOON_BASE_D,
                            MOON_BASE_D_C3=MOON_BASE_D_C3, MOON_TEX_REL=MOON_TEX_REL, EXPOSURE=EXPOSURE, PROM_KEEP_CAMERA_COLOUR=PROM_KEEP_CAMERA_COLOUR, WB_STRENGTH=WB_STRENGTH,
                            PROM_BIG_SIGMA=PROM_BIG_SIGMA, PROM_BIG_GAMMA=PROM_BIG_GAMMA, PROM_MID_GAIN=PROM_MID_GAIN,
                            PROM_LO_PCT=PROM_LO_PCT, PROM_JOIN=PROM_JOIN, PROM_NO_EXPOSURE=PROM_NO_EXPOSURE, MOON_EDGE_FEATHER=MOON_EDGE_FEATHER,
                            BEADS_SINGLE_FRAME=BEADS_SINGLE_FRAME, BEAD_Y_LO=BEAD_Y_LO, BEAD_Y_HI=BEAD_Y_HI,
                            BEAD_ZONE_PX=BEAD_ZONE_PX, BEAD_ZONE_FADE=BEAD_ZONE_FADE, BEAD_IN_MOON_PX=BEAD_IN_MOON_PX,
                            BEAD_SMOOTH=BEAD_SMOOTH, BEAD_SAT_W=BEAD_SAT_W,
                            MOON_BRIGHTNESS=MOON_BRIGHTNESS, LIMB_IN=LIMB_IN, LIMB_OUT=LIMB_OUT, LIMB_FADE=LIMB_FADE, PROM_LIMB_GROW=PROM_LIMB_GROW, LIMB_COLOUR_PX=LIMB_COLOUR_PX),
                seconds=round(time.time() - t0, 1), method=__doc__)
    H.save_json(os.path.join(gd, f'{gid}_{jtag}.json'), info)
    print(f'  {gid} {jtag} wb_gain={[round(x, 3) for x in wb_gain]} in {info["seconds"]}s  veil Y={info["Y_veil"]:.4g} hi_c={hi_c:.3f} '
          f'prom px={info["prominence"]["mask_pixels_gt_half"]} tex_sd={tsd:.4f}', flush=True)


if __name__ == '__main__':
    # --white: extra version with WB_MODE = 'K_corona' -> composite_white\<id>_CW_*.tif, <id>_composite_white.json
    if '--white' in sys.argv:
        WB_MODE, WB_STRENGTH, VARIANT = 'K_corona', 1.0, ('composite_white', 'CW')
    elif '--half' in sys.argv:          # corona colour halfway between the camera's orange and white (user 2026-12-04)
        WB_MODE, WB_STRENGTH, VARIANT = 'K_corona', 0.5, ('composite_half', 'CH')
    else:                               # --strength=0.95: any strength (0 = camera colour, 1 = white corona)
        for a in sys.argv[1:]:
            if a.startswith('--strength='):
                WB_STRENGTH = float(a.split('=', 1)[1]); k = int(round(WB_STRENGTH * 100))
                WB_MODE, VARIANT = 'K_corona', (f'composite_wb{k:03d}', f'CS{k:03d}')
    want = [a for a in sys.argv[1:] if not a.startswith('--')]
    for g in CFG['groups']:
        if not want or g['id'] in want:
            composite_group(g)
