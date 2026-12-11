"""
Moon-motion video for the post (viewing product, fixed parameters, reproducible).

Why a new one (the old 06_HDR_output/gif/totality_moon_motion.gif "shakes"):
  * the moon moves only 0.17 px/s = ~10 px during totality (moon radius 447 px), invisible in a whole-sun view
  * the frames are aligned on the sun (corona checked: stable to < 1 px), but the camera drifted ~14 px on the sensor,
    so everything fixed to the SENSOR (dust shadows, fixed-pattern noise) jumps around in the aligned frames
  * 24 of the 29 frames were shot within 9 s, the other 5 over the next 50 s: played one frame per step, the motion
    is uneven and the loop jumps back 10 px

What this script does:
  1. sensor pattern: ratio of every frame to the HDR01 radiance, moved back to sensor coordinates, median over all
     frames, small scales only (divided by its own Gaussian, SENSOR_HP px) -> divided out of every frame at its own
     sensor position (the dust flat of dust_flat.py is 1 near the sun, so this is needed here)
  2. time bins: frames closer than BIN_GAP s are averaged (radiance S/t, weight = saturation weight x exposure)
     -> 7 moments, all real data, no interpolation
  3. the same tone curve for every moment (as make_gif.py: asinh, colour 0.95); black = each moment's own sky veil in\n     front of the moon (the sky brightens towards third contact; one black point made the last moment grey)
  4. layout 1080 x 1440 (3:4): whole sun + two x ZOOM close-ups of the limb where the moon moves in (top prominence)
     and out (lower left); a dashed line marks the moon limb at the first moment, from the moon-motion fit
  5. time-lapse: every moment is held for (time to the next one) / SPEEDUP, at least MIN_HOLD s
Output: figures_out/04_moon_motion.mp4 / .gif / _still.jpg, make_moon_motion.json (Chinese labels, default)
        --en: figures_out/04_moon_motion_en.mp4 / .gif / _still_en.jpg, make_moon_motion_en.json (English labels)
"""
import os, sys, json
import numpy as np, cv2, tifffile
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import hdr_lib as H
import hdr_composite as C

OUT = os.path.join(ROOT, 'figures_out')
REF = 'HDR01_corona_all'
EXCLUDE = {8728, 8766, 8767, 8769}
EXPOSURES = (1 / 15, 1 / 60)
BIN_GAP = 0.5                 # s: frames closer than this (gap to the previous frame) go into one moment
SENSOR_HP = 25.0              # px: sensor pattern = ratio / Gaussian(ratio, SENSOR_HP)
SENSOR_MOON_PAD = 8.0         # px: ratio not used within R + this of the frame's moon centre
DENOISE = 0.8
TOP_PCT, VEIL_R, K_FRAC, GAMMA = 99.0, 0.6, 0.01, 1.2
W, HGT = 1080, 1440
WHOLE_HALF_W = 1.55           # whole-sun panel: half width in moon radii
WHOLE_Y0, WHOLE_H = 120, 900
ZOOM = 4
PANEL_W, PANEL_H, PANEL_Y = 524, 330, 1050
SPEEDUP = 10.0
MIN_HOLD = 0.6
END_HOLD = 1.5
FPS = 30
COLOUR_STRENGTH = 0.95
FONT_CANDIDATES = [r'C:\Windows\Fonts\msyh.ttc', '/System/Library/Fonts/PingFang.ttc',
                   '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 'DejaVuSans.ttf']   # first one found is used
FONT = next((f for f in FONT_CANDIDATES if os.path.exists(f)), FONT_CANDIDATES[-1])


def find_ffmpeg():
    """ffmpeg for the H.264 re-encode: $FFMPEG, else the imageio-ffmpeg binary, else 'ffmpeg' on PATH, else None."""
    import shutil
    if os.environ.get('FFMPEG'):
        return os.environ['FFMPEG']
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which('ffmpeg')


FFMPEG = find_ffmpeg()
TEXTS = {
    'zh': dict(title='月亮在日面前移动（真实照片，以太阳对齐）', time='全食第 {:4.1f} 秒', legend='蓝色虚线 = 第一张时月亮的边缘',
               caps=['放大×4  月亮前进的一侧：日珥被盖住', '放大×4  月亮离开的一侧：边缘露出来'],
               still_title='月亮 {:.0f} 秒里移动了约 {:.0f} 像素：开始 vs 结束', row='{}（全食第 {:.1f} 秒）', start='开始', end='结束'),
    'en': dict(title='The moon sliding across the sun (aligned on the sun)', time='totality + {:4.1f} s',
               legend='blue dashed line = moon limb in the first frame',
               caps=['x4  leading edge: prominence covered', 'x4  trailing edge: limb uncovered'],
               still_title='The moon moved ~{1:.0f} px in {0:.0f} s: start vs end', row='{} (totality + {:.1f} s)', start='Start', end='End'),
}
LANG = 'en' if '--en' in sys.argv else 'zh'
TXT = TEXTS[LANG]
SUFFIX = '_en' if LANG == 'en' else ''
OUT_DIR = OUT
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    aln = json.load(open(os.path.join(ROOT, '05_aligned', 'alignment.json'), encoding='utf-8'))
    gd = os.path.join(ROOT, '06_HDR_output', REF)
    mj = json.load(open(os.path.join(gd, f'{REF}_merge.json'), encoding='utf-8'))
    cx, cy = mj['moon_centre_display']; R = mj['moon_R']
    cj = json.load(open(os.path.join(gd, f'{REF}_composite_wb{int(round(COLOUR_STRENGTH * 100)):03d}.json'), encoding='utf-8'))
    M_s = (np.diag(cj['white_balance_gains_sRGB_linear']) @ C.SRGB_FROM_XYZD50 @ np.asarray(H.XYZD50_FROM_PROPHOTO)).astype(np.float32)

    frames = [n for n in sorted(int(k) for k, v in aln['frames'].items() if v['set'] == 'totality')
              if n not in EXCLUDE and any(abs(aln['frames'][str(n)]['exposure_s'] - e) / e < 0.05 for e in EXPOSURES)]
    F = {n: aln['frames'][str(n)] for n in frames}
    t0 = F[frames[0]]['t_mid_s']
    # moon motion: linear fit of the per-frame moon centres (aligned coordinates)
    ts = np.array([F[n]['t_mid_s'] - t0 for n in frames])
    # moon_fit is in raw (sensor) coordinates; aligned = raw + shift_raw_px
    mc = np.array([[F[n]['moon_fit']['cx'] + F[n]['shift_raw_px'][0], F[n]['moon_fit']['cy'] + F[n]['shift_raw_px'][1]]
                   for n in frames])
    A_ = np.c_[np.ones_like(ts), ts]
    px_, py_ = np.linalg.lstsq(A_, mc[:, 0], rcond=None)[0], np.linalg.lstsq(A_, mc[:, 1], rcond=None)[0]
    moon = lambda t: (px_[0] + px_[1] * t, py_[0] + py_[1] * t)
    v = np.array([px_[1], py_[1]])
    print('moon velocity px/s', v, '|v|', np.hypot(*v))

    # working box (aligned coordinates) around the sun, with margin for the sensor drift
    hw = int(WHOLE_HALF_W * R); hh = int(hw * WHOLE_H / W) + 1
    hb = max(hw, hh) + 30
    X0, Y0 = int(cx) - hb, int(cy) - hb
    box = (slice(Y0, Y0 + 2 * hb), slice(X0, X0 + 2 * hb))
    yy, xx = np.mgrid[Y0:Y0 + 2 * hb, X0:X0 + 2 * hb].astype(np.float32)
    A = tifffile.imread(os.path.join(gd, f'{REF}_A_linear_32f.tif'))[box].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy)
    As = A @ M_s.T
    top = float(np.percentile(As[(rr > 1.03 * R) & (rr < 1.10 * R)].max(axis=1), TOP_PCT))
    black = np.median(As[rr < VEIL_R * R], axis=0).astype(np.float32)
    kk = K_FRAC * top
    AL = A.mean(axis=2); del As

    # ---- load frames (radiance, weight), ratios in sensor coordinates
    s0 = np.array(F[frames[0]]['shift_raw_px'])
    rad, wts, ratios = {}, {}, []
    for n in frames:
        t = F[n]['exposure_s']
        S = tifffile.imread(os.path.join(ROOT, '05_aligned', 'totality', f'WZP{n:05d}.tif'))[box].astype(np.float32)
        w = cv2.imread(os.path.join(ROOT, '05_aligned', 'totality', f'WZP{n:05d}_w.tif'),
                       cv2.IMREAD_UNCHANGED)[box].astype(np.float32) / 255.0
        rad[n] = S / t; wts[n] = w
        mx, my = moon(F[n]['t_mid_s'] - t0)
        ok = (w > 0.99) & (np.hypot(xx - mx, yy - my) > R + SENSOR_MOON_PAD) & (AL > 0)
        r = np.where(ok, rad[n].mean(axis=2) / np.maximum(AL, 1e-12), np.nan).astype(np.float32)
        d = np.array(F[n]['shift_raw_px']) - s0
        M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
        ratios.append(cv2.warpAffine(r, M, r.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                     borderValue=np.nan))          # sensor coords: Q(u) = r(u + d)
        print(n, 'loaded', flush=True)
    Q = np.stack(ratios); del ratios
    P = np.nanmedian(Q, axis=0); cnt = np.isfinite(Q).sum(axis=0); del Q
    good = (cnt >= len(frames) // 2) & np.isfinite(P)
    P = np.where(good, P, 1.0).astype(np.float32)
    gw = cv2.GaussianBlur(good.astype(np.float32), (0, 0), SENSOR_HP)
    Ps = cv2.GaussianBlur(np.where(good, P, 0).astype(np.float32), (0, 0), SENSOR_HP) / np.maximum(gw, 1e-6)
    P = np.where(good, P / np.maximum(Ps, 1e-6), 1.0).astype(np.float32)
    P = np.clip(P, 0.8, 1.2)
    print('sensor pattern: p1/p99', np.percentile(P[good], [1, 99]))
    for n in frames:
        d = np.array(F[n]['shift_raw_px']) - s0
        Pn = cv2.warpAffine(P, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), P.shape[::-1], flags=cv2.INTER_LINEAR,
                            borderValue=1.0)                     # aligned frame n: pattern at x - d
        rad[n] /= Pn[..., None]

    # ---- time bins
    bins, cur = [], [frames[0]]
    for a, b in zip(frames, frames[1:]):
        if F[b]['t_mid_s'] - F[a]['t_mid_s'] > BIN_GAP:
            bins.append(cur); cur = []
        cur.append(b)
    bins.append(cur)
    moments = []
    for bn in bins:
        num = sum(rad[n] * (wts[n] * F[n]['exposure_s'])[..., None] for n in bn)
        den = sum(wts[n] * F[n]['exposure_s'] for n in bn)[..., None]
        R_ = np.where(den > 0, num / np.maximum(den, 1e-12), np.mean([rad[n] for n in bn], axis=0))
        tm = float(np.mean([F[n]['t_mid_s'] for n in bn]) - t0)
        x = cv2.GaussianBlur(R_, (0, 0), DENOISE) @ M_s.T
        mxm, mym = moon(tm)                         # black = this moment's own sky veil in front of the moon
        bk = np.median(x[np.hypot(xx - mxm, yy - mym) < VEIL_R * R], axis=0)
        x = x - bk
        img = np.clip(np.arcsinh(np.maximum(x, 0) / kk) / np.arcsinh(top / kk), 0, 1) ** GAMMA
        moments.append(dict(frames=bn, t=tm, black=bk.tolist(), img=(img * 255 + 0.5).astype(np.uint8)))
        print('moment', round(tm, 2), bn)
    del rad, wts

    # ---- layout
    f_t, f_s, f_m = ImageFont.truetype(FONT, 40), ImageFont.truetype(FONT, 26), ImageFont.truetype(FONT, 30)
    sc = W / (2 * hw)
    wx0, wy0 = cx - hw - X0, cy - WHOLE_H / sc / 2 - Y0           # whole panel origin in box coords
    pc = json.load(open(os.path.join(ROOT, '06_HDR_output', 'gif', 'make_gif.json'), encoding='utf-8'))['prominence_centre']
    u_in = np.array([pc[0] - cx, pc[1] - cy]); u_in /= np.hypot(*u_in)
    u_out = -v / np.hypot(*v)
    m0 = moon(moments[0]['t'])
    pts = [(cx + R * u[0], cy + R * u[1]) for u in (u_in, u_out)]
    pw, ph = PANEL_W / ZOOM, PANEL_H / ZOOM
    porg = [(p[0] - pw / 2 - X0, p[1] - ph / 2 - Y0) for p in pts]
    pan_x = [(W - 2 * PANEL_W) // 3, 2 * (W - 2 * PANEL_W) // 3 + PANEL_W]
    caps = TXT['caps']

    def crop(img, ox, oy, s, ow, oh):
        M = np.float32([[s, 0, -ox * s], [0, s, -oy * s]])
        return cv2.warpAffine(img, M, (ow, oh), flags=cv2.INTER_CUBIC if s < 2 else cv2.INTER_NEAREST)

    def dashed(d, ox, oy, s, x_off, y_off, clipbox):
        ang = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
        xs = (m0[0] - X0 + R * np.cos(ang) - ox) * s + x_off; ys = (m0[1] - Y0 + R * np.sin(ang) - oy) * s + y_off
        x0c, y0c, x1c, y1c = clipbox
        for i in range(0, len(ang) - 1, 8):
            seg = [(xs[j], ys[j]) for j in range(i, i + 5)]
            if all(x0c <= a <= x1c and y0c <= b <= y1c for a, b in seg):
                d.line(seg, fill=(90, 200, 255), width=2)

    rendered = []
    t_end = moments[-1]['t']
    for k, m in enumerate(moments):
        cv_ = Image.new('RGB', (W, HGT), (0, 0, 0))
        cv_.paste(Image.fromarray(crop(m['img'], wx0, wy0, sc, W, WHOLE_H)), (0, WHOLE_Y0))
        d = ImageDraw.Draw(cv_)
        dashed(d, wx0, wy0, sc, 0, WHOLE_Y0, (0, WHOLE_Y0, W, WHOLE_Y0 + WHOLE_H))
        for i in range(2):
            ox, oy = porg[i]
            cv_.paste(Image.fromarray(crop(m['img'], ox, oy, ZOOM, PANEL_W, PANEL_H)), (pan_x[i], PANEL_Y))
            dashed(d, ox, oy, ZOOM, pan_x[i], PANEL_Y, (pan_x[i], PANEL_Y, pan_x[i] + PANEL_W, PANEL_Y + PANEL_H))
            d.rectangle((pan_x[i] - 1, PANEL_Y - 1, pan_x[i] + PANEL_W, PANEL_Y + PANEL_H), outline=(80, 80, 90))
            tw = d.textlength(caps[i], font=f_s)
            d.text((pan_x[i] + PANEL_W / 2 - tw / 2, PANEL_Y + PANEL_H + 10), caps[i], font=f_s, fill=(200, 200, 210))
            # where the close-ups are, in the whole view
            bx = (porg[i][0] - wx0) * sc; by = (porg[i][1] - wy0) * sc + WHOLE_Y0
            d.rectangle((bx, by, bx + pw * sc, by + ph * sc), outline=(255, 210, 90), width=2)
        d.text((40, 30), TXT['title'], font=f_t, fill=(240, 240, 245))
        d.text((40, WHOLE_Y0 + 12), TXT['time'].format(m['t']), font=f_m, fill=(255, 210, 90))
        lg = TXT['legend']
        d.text((40, WHOLE_Y0 + WHOLE_H - 46), lg, font=f_s, fill=(90, 200, 255))
        # progress bar
        d.rectangle((40, 96, W - 40, 102), fill=(50, 50, 60))
        d.rectangle((40, 96, 40 + (W - 80) * m['t'] / t_end, 102), fill=(255, 210, 90))
        hold = END_HOLD if k == len(moments) - 1 else max(MIN_HOLD, (moments[k + 1]['t'] - m['t']) / SPEEDUP)
        rendered.append((np.array(cv_), hold))

    # ---- still picture (for image-only posts): whole sun at the end, close-ups at the start and the end
    st = Image.new('RGB', (W, HGT), (0, 0, 0)); d = ImageDraw.Draw(st)
    d.text((40, 24), TXT['still_title'].format(t_end, np.hypot(*v) * t_end), font=f_t, fill=(240, 240, 245))
    ws = 0.55
    whole = Image.fromarray(rendered[-1][0][WHOLE_Y0:WHOLE_Y0 + WHOLE_H]).resize((int(W * ws), int(WHOLE_H * ws)), Image.LANCZOS)
    st.paste(whole, ((W - whole.width) // 2, 90))
    yr = 90 + whole.height + 16
    for k, (m, lab) in enumerate(((moments[0], TXT['start']), (moments[-1], TXT['end']))):
        src = rendered[0][0] if k == 0 else rendered[-1][0]
        d.text((pan_x[0], yr), TXT['row'].format(lab, m['t']), font=f_m, fill=(255, 210, 90))
        for i in range(2):
            st.paste(Image.fromarray(src[PANEL_Y:PANEL_Y + PANEL_H, pan_x[i]:pan_x[i] + PANEL_W]), (pan_x[i], yr + 44))
            d.rectangle((pan_x[i] - 1, yr + 43, pan_x[i] + PANEL_W, yr + 44 + PANEL_H), outline=(80, 80, 90))
        yr += 44 + PANEL_H + 12
    for i in range(2):
        tw = d.textlength(caps[i], font=f_s)
        d.text((pan_x[i] + PANEL_W / 2 - tw / 2, yr), caps[i], font=f_s, fill=(200, 200, 210))
    st.save(os.path.join(OUT_DIR, f'04_moon_motion_still{SUFFIX}.jpg'), quality=95, subsampling=0)
    print('still: bottom at', yr + 34)

    # ---- write
    gp = os.path.join(OUT_DIR, f'04_moon_motion{SUFFIX}.gif')
    ims = [Image.fromarray(a) for a, _ in rendered]
    ims[0].save(gp, save_all=True, append_images=ims[1:], duration=[int(h * 1000) for _, h in rendered], loop=0, optimize=True)
    mp = os.path.join(OUT_DIR, f'04_moon_motion{SUFFIX}.mp4')
    for cc in ('avc1', 'mp4v'):
        vw = cv2.VideoWriter(mp, cv2.VideoWriter_fourcc(*cc), FPS, (W, HGT))
        if vw.isOpened():
            break
    for loop in range(3):
        for a, h in rendered:
            for _ in range(int(round(h * FPS))):
                vw.write(a[..., ::-1])
    vw.release()
    # OpenCV here has no H.264 encoder (openh264 DLL missing) and phones / browsers often do not play mp4v:
    # re-encode with ffmpeg if one is found (FFMPEG), H.264 yuv420p CRF 18
    import subprocess
    if FFMPEG and os.path.exists(FFMPEG):
        tmp = mp[:-4] + '_h264.mp4'
        r = subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', mp, '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                            '-crf', '18', '-preset', 'slow', '-movflags', '+faststart', tmp])
        if r.returncode == 0:
            os.replace(tmp, mp); cc = 'h264 (ffmpeg)'
    H.save_json(os.path.join(OUT_DIR, f'make_moon_motion{SUFFIX}.json'), dict(
        moments=[dict(t=m['t'], frames=m['frames'], black=m['black']) for m in moments], moon_velocity_px_s=v.tolist(),
        moon_shift_total_px=float(np.hypot(*v) * t_end), R=R, top=top, mp4_codec=cc,
        params=dict(EXCLUDE=sorted(EXCLUDE), EXPOSURES=EXPOSURES, BIN_GAP=BIN_GAP, SENSOR_HP=SENSOR_HP,
                    SENSOR_MOON_PAD=SENSOR_MOON_PAD, DENOISE=DENOISE, TOP_PCT=TOP_PCT, VEIL_R=VEIL_R, K_FRAC=K_FRAC,
                    GAMMA=GAMMA, ZOOM=ZOOM, SPEEDUP=SPEEDUP, MIN_HOLD=MIN_HOLD, END_HOLD=END_HOLD, FPS=FPS,
                    COLOUR_STRENGTH=COLOUR_STRENGTH), method=__doc__))
    print('done', len(moments), 'moments, codec', cc, 'total px', np.hypot(*v) * t_end)


if __name__ == '__main__':
    main()
