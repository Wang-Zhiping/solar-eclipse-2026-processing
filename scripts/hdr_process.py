"""
Step 3: processed version + separate filter layers. Deterministic: every parameter is a constant below and is
written to <id>_process.json. No manual / visual tweaking.

Input : 06_HDR_output/<id>/<id>_A_linear_32f.tif (HDR radiance, linear ProPhoto) and <id>_merge.json (moon centre/R)
Every operation works on the luminance Y; colour is carried as the linear chromaticity ratio RGB/Y of the
UNPROCESSED HDR (hue and saturation preserved, no colour invented).

  0  log-like luminance   l = asinh(Y / (2 s0))   (= ln(Y/s0) for Y >> s0, smooth through 0 and negative noise:
                          nothing is clipped). s0 = photon/read-noise level: 1.4826*MAD of (Y - Gauss_3px(Y)) in the
                          NOISE_ANNULUS around the moon centre.
  1  radial profile       polar resampling of l around the moon centre (POLAR_ANGLES angles x 1 px), per radius
                          mu(r) = median, sigma(r) = 1.4826*MAD over angles (out-of-frame samples ignored)
  2  radial gradient compression (RGC)      l_rgc = l - RGC_BETA * mu(r)
     NRGF layer (Morgan et al. 2006)        z = (l - mu(r)) / sigma(r)
  3  multi-scale structure enhancement     difference-of-Gaussians bands of l_rgc at MS_SIGMAS:
                          band_k = G(s_{k-1}) l_rgc - G(s_k) l_rgc   (s_0 = 0)
                          l_proc = l_rgc + sum_k MS_GAINS[k] * band_k
  4  Larson-Sekanina      LS_dtheta = 2 l - rot(l, +dtheta) - rot(l, -dtheta)   about the moon centre, bicubic,
                          for each dtheta in LS_DTHETA_DEG (rotational gradient, dr = 0)
Outputs (06_HDR_output/<id>/processed/ and /layers/):
  processed/<id>_P_32f.tif      float32 linear ProPhoto (gamma 1.0 ICC): Y_out = exp(l_proc - P_REF), unbounded
                                (no clipping; P_REF = l_proc percentile P_REF_PCT so the bulk sits <= 1)
  processed/<id>_P_16bit.tif    uint16 ProPhoto gamma 1.8: display value D = 0.5 + 0.5*tanh(TANH_K*(u - 0.5)),
                                u = (l_proc - lo) / (hi - lo), lo/hi = percentiles DISP_PCT of l_proc inside
                                DISP_RADIUS x R. tanh never reaches 0/1 -> nothing is hard-clipped; linear luminance
                                D^1.8 with the HDR chromaticity, hue-preserving fit into gamut
  processed/<id>_P_preview.jpg  small 8-bit preview (viewing only)
  layers/<id>_Lnn_<name>_32f.tif   float32 single-channel layer (raw values, signed where applicable)
  layers/<id>_Lnn_<name>_16bit.tif uint16 single-channel: signed layers 0.5 + 0.5*tanh(x / (LAYER_K * robust std))
                                   (50 % grey = 0, for Overlay / Soft Light / Linear Light); unsigned layers
                                   mapped like the processed image
  <id>_process.json             all parameters and derived numbers
"""
import os, sys, json, time
import numpy as np, cv2, tifffile
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, '06_HDR_output')
CFG = json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))

NOISE_ANNULUS = (3.0, 3.6)       # x R
POLAR_ANGLES = 2160              # 1/6 deg
PROFILE_SMOOTH_PX = 3.0          # Gaussian smoothing of mu(r), sigma(r) along r (inside / outside the limb separately)
R_LIMB = [None]                  # set per group (moon radius) for radial_stats
RGC_BETA = 0.90                  # fraction of the mean radial fall-off removed in the processed image
MS_SIGMAS = (1.5, 4.0, 12.0, 36.0)   # px, band edges
MS_GAINS = (0.25, 1.0, 1.0, 0.5)     # extra gain per band (0 = unchanged)
LS_DTHETA_DEG = (2.0, 5.0, 10.0)
P_REF_PCT = 99.9
DISP_INNER, DISP_RADIUS = 1.02, 4.0   # x R, corona annulus for the display percentiles / layer statistics
DISP_EXCL_CLIPPED_R = 0.5        # x R: pixels this close to "saturated in all frames" (C3 photosphere) are left out of
                                 # the statistics (glare core). Tested on HDR05: without it the processed image was black
BORDER_PX = 12                   # frame border strip without data after alignment (not photosphere)
DISP_PCT = (0.5, 99.95)
TANH_K = 4.0
LAYER_K = 4.0                    # signed 16-bit layers: x / (LAYER_K * robust std)


def lum(rgb):
    M = H.XYZD50_FROM_PROPHOTO[1]
    return (M[0] * rgb[..., 0] + M[1] * rgb[..., 1] + M[2] * rgb[..., 2]).astype(np.float32)


def radial_stats(l, cx, cy, rmax):
    """median and robust sigma of l over angles, per 1-px radius bin (0..rmax)."""
    nr = int(np.ceil(rmax))
    flags = cv2.INTER_LINEAR + cv2.WARP_POLAR_LINEAR + cv2.WARP_FILL_OUTLIERS
    pol = cv2.warpPolar(l, (nr, POLAR_ANGLES), (cx, cy), nr, flags)          # rows = angle, cols = radius
    valid = cv2.warpPolar(np.ones_like(l), (nr, POLAR_ANGLES), (cx, cy), nr, flags) > 0.999
    pol = np.where(valid, pol, np.nan)
    with np.errstate(all='ignore'):
        mu = np.nanmedian(pol, axis=0)
        sig = 1.4826 * np.nanmedian(np.abs(pol - mu[None]), axis=0)
    r = np.arange(nr) + 0.5
    ok = np.isfinite(mu) & np.isfinite(sig) & (sig > 0)
    mu = np.interp(r, r[ok], mu[ok]); sig = np.interp(r, r[ok], sig[ok])
    # smooth along r (PROFILE_SMOOTH_PX), moon interior and exterior separately so the limb step stays sharp;
    # removes concentric ring artefacts from bin-to-bin noise (worst where only part of the circle is in frame)
    for arr in (mu, sig):
        for seg in (r < R_LIMB[0], r >= R_LIMB[0]):
            if seg.sum() > 3:
                arr[seg] = ndi.gaussian_filter1d(arr[seg], PROFILE_SMOOTH_PX, mode='nearest')
    return r, mu.astype(np.float32), sig.astype(np.float32)


def rotate(img, cx, cy, deg):
    M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def tanh_display(x, lo, hi):
    u = (x - lo) / (hi - lo)
    return (0.5 + 0.5 * np.tanh(TANH_K * (u - 0.5))).astype(np.float32)


def with_colour(Yd_lin, rgb, Y):
    """linear RGB with luminance Yd_lin and the chromaticity of the HDR (rgb, Y); hue-preserving gamut fit."""
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(Y[..., None] > 0, rgb / Y[..., None], 1.0)
    ratio = np.nan_to_num(ratio, nan=1.0, posinf=1.0, neginf=1.0).astype(np.float32)
    return Yd_lin[..., None] * ratio


def write_gray(path, img, description):
    tifffile.imwrite(path, np.ascontiguousarray(img), photometric='minisblack', compression=None,
                     description=description, metadata=None, software='eclipse pipeline (Python, hdr_process.py)')


def process_group(g):
    gid = g['id']
    gd = os.path.join(OUT, gid)
    pd_, ld = os.path.join(gd, 'processed'), os.path.join(gd, 'layers')
    os.makedirs(pd_, exist_ok=True); os.makedirs(ld, exist_ok=True)
    t0 = time.time()
    mj = json.load(open(os.path.join(gd, f'{gid}_merge.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']
    rgb = tifffile.imread(os.path.join(gd, f'{gid}_A_linear_32f.tif')).astype(np.float32)
    Y = lum(rgb)
    h, w = Y.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy)

    # 0: noise level and log-like luminance
    ann = (rr > NOISE_ANNULUS[0] * R) & (rr < NOISE_ANNULUS[1] * R)
    hpY = Y - cv2.GaussianBlur(Y, (0, 0), 3.0)
    s0 = float(1.4826 * np.median(np.abs(hpY[ann] - np.median(hpY[ann]))))
    l = np.arcsinh(Y / (2 * s0)).astype(np.float32)
    del hpY

    # 1: radial profile
    rmax = float(np.max([np.hypot(cx - x, cy - y) for x in (0, w) for y in (0, h)]))
    R_LIMB[0] = R
    rb, mu, sig = radial_stats(l, cx, cy, rmax)
    mu_img = np.interp(rr, rb, mu).astype(np.float32)
    sig_img = np.interp(rr, rb, sig).astype(np.float32)
    del rr

    # 2: RGC + NRGF
    l_rgc = l - RGC_BETA * mu_img
    nrgf = (l - mu_img) / sig_img

    # 3: multi-scale bands. Normalised convolution, moon disk and corona blurred SEPARATELY, so no band leaks across
    #    the limb (otherwise every band rings at the moon edge).
    inside = (np.hypot(xx - cx, yy - cy) < R).astype(np.float32)
    outside = 1.0 - inside

    def mblur(img, s):
        out = np.zeros_like(img)
        for m in (inside, outside):
            num = cv2.GaussianBlur(img * m, (0, 0), s); den = cv2.GaussianBlur(m, (0, 0), s)
            out += m * num / np.maximum(den, 1e-6)
        return out
    bands, prev = [], l_rgc
    for s in MS_SIGMAS:
        cur = mblur(l_rgc, s)
        bands.append(prev - cur); prev = cur
    l_proc = l_rgc + sum(gk * b for gk, b in zip(MS_GAINS, bands))

    # 4: Larson-Sekanina
    ls = {d: 2 * l - rotate(l, cx, cy, d) - rotate(l, cx, cy, -d) for d in LS_DTHETA_DEG}

    # ---- processed outputs
    p_ref = float(np.percentile(l_proc, P_REF_PCT))
    Yp32 = np.exp(l_proc - p_ref).astype(np.float32)
    H.write_tiff(os.path.join(pd_, f'{gid}_P_32f.tif'), with_colour(Yp32, rgb, Y), gamma=1.0, flip=0,
                 description=f'{gid} processed (RGC beta={RGC_BETA}, multiscale {MS_SIGMAS}/{MS_GAINS}), linear, unbounded')
    yy2, xx2 = np.ogrid[0:h, 0:w]
    r2 = np.hypot(xx2 - cx, yy2 - cy)
    disp = (r2 > DISP_INNER * R) & (r2 < DISP_RADIUS * R)      # corona annulus only (moon excluded)
    del r2
    # pixels saturated in every frame (C3 photosphere) and their glare core: excluded from the statistics
    clp = cv2.imread(os.path.join(gd, f'{gid}_clipped_all_frames.png'), cv2.IMREAD_GRAYSCALE)
    n_excl = 0
    if clp is not None:
        clp = clp > 0
        clp[:BORDER_PX, :] = clp[-BORDER_PX:, :] = False; clp[:, :BORDER_PX] = clp[:, -BORDER_PX:] = False   # border = no data
        if clp.any():
            rad = int(round(DISP_EXCL_CLIPPED_R * R))
            dist = cv2.distanceTransform((~clp).astype(np.uint8), cv2.DIST_L2, 5)
            core = dist < rad
            n_excl = int((disp & core).sum())
            disp &= ~core
    lo, hi = (float(v) for v in np.percentile(l_proc[disp], DISP_PCT))
    D = tanh_display(l_proc, lo, hi)
    lin = with_colour(D ** 1.8, rgb, Y)
    mx = lin.max(axis=2); over = mx > 1
    lin[over] /= mx[over][:, None]
    neg = int((lin < 0).any(axis=2).sum())
    enc = np.clip(lin, 0, 1) ** (1 / 1.8)
    H.write_tiff(os.path.join(pd_, f'{gid}_P_16bit.tif'), np.round(enc * 65535).astype(np.uint16), gamma=1.8, flip=0,
                 description=f'{gid} processed, tanh display map lo={lo:.5g} hi={hi:.5g} k={TANH_K}')
    prev_img = cv2.resize((enc * 255).astype(np.uint8)[..., ::-1], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(pd_, f'{gid}_P_preview.jpg'), prev_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    del lin, enc, Yp32

    # ---- layers
    layer_info = {}

    def put(idx, name, img, signed, note):
        img = img.astype(np.float32)
        base = os.path.join(ld, f'{gid}_L{idx:02d}_{name}')
        write_gray(base + '_32f.tif', img, f'{gid} layer {name}: {note}')
        if signed == 'mask':
            u16 = img
            m16 = dict(map='identity (0/1 mask)')
        elif signed:
            sd = float(1.4826 * np.median(np.abs(img[disp] - np.median(img[disp])))) or 1.0
            u16 = 0.5 + 0.5 * np.tanh(img / (LAYER_K * sd))
            m16 = dict(map='0.5+0.5*tanh(x/(LAYER_K*robust_std))', robust_std=sd, LAYER_K=LAYER_K)
        else:
            a, b = (float(v) for v in np.percentile(img[disp], DISP_PCT))
            u16 = tanh_display(img, a, b)
            m16 = dict(map='0.5+0.5*tanh(TANH_K*((x-lo)/(hi-lo)-0.5))', lo=a, hi=b, TANH_K=TANH_K)
        write_gray(base + '_16bit.tif', np.round(u16 * 65535).astype(np.uint16), f'{gid} layer {name} 16-bit: {m16}')
        layer_info[f'L{idx:02d}_{name}'] = dict(note=note, signed=signed, min=float(img.min()), max=float(img.max()), map_16bit=m16)
        print(f'    layer L{idx:02d}_{name}', flush=True)

    put(1, 'log_luminance', l, False, f'asinh(Y/(2 s0)), s0={s0:.5g}')
    put(2, 'radial_mean_profile', mu_img, False, 'mu(r): median over angles of layer L01')
    put(3, 'RGC', l_rgc, False, f'L01 - {RGC_BETA} * L02')
    put(4, 'NRGF', nrgf, True, '(L01 - mu(r)) / sigma(r)')
    edges = (0.0,) + MS_SIGMAS
    for k, b in enumerate(bands):
        put(5 + k, f'detail_{edges[k]:g}-{edges[k + 1]:g}px', b, True, f'DoG band of L03, sigma {edges[k]:g}->{edges[k + 1]:g} px')
    for j, d in enumerate(LS_DTHETA_DEG):
        put(5 + len(bands) + j, f'LarsonSekanina_{d:g}deg', ls[d], True, f'2 L01 - rot(+{d:g}) - rot(-{d:g}) about moon centre')
    moon = (np.hypot(xx - cx, yy - cy) < R).astype(np.float32)
    put(5 + len(bands) + len(LS_DTHETA_DEG), 'moon_mask', moon, 'mask', f'1 inside the moon disk (R={R:.2f} px)')

    info = dict(group=gid, source=f'{gid}_A_linear_32f.tif', centre_display=[cx, cy], R=R, s0=s0,
                params=dict(NOISE_ANNULUS=NOISE_ANNULUS, POLAR_ANGLES=POLAR_ANGLES, PROFILE_SMOOTH_PX=PROFILE_SMOOTH_PX, RGC_BETA=RGC_BETA, MS_SIGMAS=MS_SIGMAS,
                            MS_GAINS=MS_GAINS, LS_DTHETA_DEG=LS_DTHETA_DEG, P_REF_PCT=P_REF_PCT, DISP_INNER=DISP_INNER, DISP_RADIUS=DISP_RADIUS,
                            DISP_EXCL_CLIPPED_R=DISP_EXCL_CLIPPED_R, BORDER_PX=BORDER_PX,
                            DISP_PCT=DISP_PCT, TANH_K=TANH_K, LAYER_K=LAYER_K),
                P_32f=dict(formula='Y = exp(l_proc - P_REF), RGB = Y * RGB_hdr / Y_hdr', P_REF=p_ref,
                           max=float(np.exp(float(l_proc.max()) - p_ref))),
                P_16bit=dict(lo=lo, hi=hi, pixels_scaled_into_gamut=int(over.sum()), pixels_negative_channel_clipped=neg,
                             stats_pixels_excluded_glare_core=n_excl),
                layers=layer_info, seconds=round(time.time() - t0, 1), method=__doc__)
    H.save_json(os.path.join(gd, f'{gid}_process.json'), info)
    print(f'  {gid} processed in {info["seconds"]}s  s0={s0:.4g} lo={lo:.3f} hi={hi:.3f}', flush=True)


if __name__ == '__main__':
    want = sys.argv[1:]
    for g in CFG['groups']:
        if not want or g['id'] in want:
            print(f'=== {g["id"]}', flush=True)
            process_group(g)
