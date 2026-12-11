"""
Phase labels + shake verdicts for frames 08712-08793, timeline plot, and copy of selected RAW files.

Phase boundaries were set by 1:1 inspection of the linear raw data (see PROCESSING_LOG.md):
  08712-08716  thin crescent (filter on), only shown as context, NOT selected (partial phase)
  08717-08721  2nd contact: Baily's beads (filter on)
  08722-08727  totality, first seconds, filter still on: chromosphere + prominences
  08728-08773  totality, filter off: corona (HDR brackets from 08754)
  08774-08793  3rd contact: diamond ring + Baily's beads (beads merge into a thin crescent towards 08793)
Shake verdicts:
  measured blur length L (moon-limb edge-width fit, sensor px) where the limb is clean (totality),
  plus visual side-by-side comparison of same-exposure frames at 1:1 for every frame.
"""
import csv, os, shutil, datetime as dt
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder = parent of scripts\
RAW = os.path.join(ROOT, '01_RAW_original')
ANA = os.path.join(ROOT, '02_analysis')
SEL = os.path.join(ROOT, '03_totality_sharp')

PHASES = [  # (first, last, key, Chinese label, English label, colour)
    (8712, 8716, 'partial',   '偏食 细月牙（仅作参照，不入选）', 'partial, thin crescent (context only)', '#b0b0b0'),
    (8717, 8721, 'C2_beads',  '食既 贝利珠（加滤镜）',          'C2 Baily\'s beads (filter on)',          '#e8a33d'),
    (8722, 8727, 'C2_chromo', '全食初 色球层/日珥（滤镜未摘）',  'totality start, filter on: chromosphere', '#c4568f'),
    (8728, 8773, 'totality',  '全食 日冕',                      'totality: corona',                      '#3b6fd8'),
    (8774, 8793, 'C3_ring',   '生光 钻石环 + 贝利珠',            'C3 diamond ring + Baily\'s beads',      '#e0574f'),
]
FOLDER = {'C2_beads': 'A_C2_Bailys_beads_filter', 'C2_chromo': 'B_C2_chromosphere_filter',
          'totality': 'C_totality_corona', 'C3_ring': 'D_C3_diamond_ring_beads'}

SHAKEN = {8728: '取滤镜时相机移动，月面边缘双影 / double limb, camera moved while removing filter',
          8766: '4 s 曝光中相机震动，月面边缘明显双影 / double limb during 4 s exposure',
          8767: '第三轮包围中受震动，日珥发糊 / smeared prominences (3rd bracket disturbed)',
          8769: '第三轮包围中受震动，日珥发糊 / smeared prominences (3rd bracket disturbed)'}
SLIGHT = {8771: '轻微发软（第三轮包围），可用，HDR 中降权 / slightly soft, usable with lower weight'}
GLARE = {8782: '4 s，光球眩光淹没，几乎无可用细节 / flooded by photosphere glare',
         8787: '1 s，光球眩光淹没 / flooded by photosphere glare',
         8792: '1 s，光球眩光淹没 / flooded by photosphere glare'}
LABEL_POS = {'partial': (5.0, 0.80), 'C2_beads': (16.0, 0.52), 'C2_chromo': (32.0, 0.26)}  # (x s, y) of label for narrow phases
L_SHARP, L_SHAKE = 3.5, 5.0   # sensor px, for the plot reference lines


def phase_of(n):
    for a, b, k, zh, en, c in PHASES:
        if a <= n <= b:
            return k, zh, en, c
    return None


rows = list(csv.DictReader(open(os.path.join(ANA, 'sharpness_8710_8796.csv'))))
data = []
for r in rows:
    n = int(r['file'][3:8])
    ph = phase_of(n)
    if ph is None:
        continue
    t = dt.datetime.strptime(r['datetime'], '%Y:%m:%d %H:%M:%S') + dt.timedelta(seconds=int(r['subsec']) / 10 ** len(r['subsec']))
    # Sony writes the END of the exposure into Exif (gap to previous frame = own exposure + 0.16 s), so use start:
    t = t - dt.timedelta(seconds=float(r['exposure_s']))
    L = float(r['L']) if r['L'] not in ('', 'nan') else np.nan
    reliable = ph[0] in ('totality', 'C2_chromo') and r['centre_from'] == 'measured' or ph[0] == 'totality'
    if n in SHAKEN:   v, note = 'shaken', SHAKEN[n]
    elif n in SLIGHT: v, note = 'slight', SLIGHT[n]
    elif n in GLARE:  v, note = 'glare', GLARE[n]
    else:             v, note = 'sharp', ''
    data.append(dict(frame=n, file=r['file'], time=t, exposure_s=float(r['exposure_s']), fnumber=float(r['fnumber']),
                     phase=ph[0], phase_zh=ph[1], phase_en=ph[2], colour=ph[3], verdict=v, note=note,
                     blur_L_px=L if (ph[0] == 'totality') else np.nan, peak=float(r['peak'])))

# ---------------- CSV of decisions ----------------
with open(os.path.join(ANA, 'frame_selection.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['frame', 'file', 'exposure_start(camera clock)', 'exposure_s', 'f_number', 'phase', '阶段', 'verdict', '判定',
                'blur_length_px(sensor, totality only)', 'selected', 'note / 说明'])
    zh = {'sharp': '清晰', 'slight': '轻微发软', 'shaken': '抖动', 'glare': '眩光过曝'}
    for d in data:
        sel = d['phase'] != 'partial' and d['verdict'] != 'shaken'
        d['selected'] = sel
        w.writerow([d['frame'], d['file'], d['time'].strftime('%H:%M:%S.%f')[:-3], d['exposure_s'], d['fnumber'],
                    d['phase'], d['phase_zh'], d['verdict'], zh[d['verdict']],
                    '' if np.isnan(d['blur_L_px']) else round(d['blur_L_px'], 2), 'yes' if sel else 'no', d['note']])

# ---------------- plot ----------------
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
fig, (axh, ax, ax2) = plt.subplots(3, 1, figsize=(17, 11.8), sharex=True, gridspec_kw=dict(height_ratios=[1.15, 3, 1.25], hspace=0.06))
T = lambda d: (d['time'] - data[0]['time']).total_seconds()
t0 = data[0]['time']

for a, b, k, zhl, en, c in PHASES:
    ts = [T(d) for d in data if a <= d['frame'] <= b]
    if not ts: continue
    for axx in (ax, ax2):
        axx.axvspan(min(ts) - 0.6, max(ts) + 0.6, color=c, alpha=0.10 if k != 'partial' else 0.06, lw=0)
    axh.axvspan(min(ts) - 0.6, max(ts) + 0.6, ymin=0, ymax=0.14, color=c, alpha=0.85, lw=0)
    xm = (min(ts) + max(ts)) / 2
    lab = f'{zhl}\n{en}\n{a:05d}–{b:05d}'
    if k in LABEL_POS:
        axh.annotate(lab, (xm, 0.14), xytext=LABEL_POS[k], textcoords='data', ha='center', va='bottom', fontsize=8.5,
                     color=c, fontweight='bold', arrowprops=dict(arrowstyle='-', color=c, lw=0.8))
    else:
        axh.text(xm, 0.18, lab, ha='center', va='bottom', fontsize=9.5, color=c, fontweight='bold')

axh.set_ylim(0, 1); axh.axis('off')
mk = {'sharp': dict(marker='o', s=34), 'slight': dict(marker='^', s=60), 'shaken': dict(marker='X', s=110),
      'glare': dict(marker='s', s=46)}
for d in data:
    st = mk[d['verdict']]
    face = d['colour'] if d['verdict'] in ('sharp', 'slight') else 'none'
    edge = 'red' if d['verdict'] == 'shaken' else d['colour']
    if d['verdict'] == 'shaken': face = 'red'
    ax.scatter(T(d), d['exposure_s'], marker=st['marker'], s=st['s'], facecolors=face, edgecolors=edge, linewidths=1.3, zorder=3)
    if d['verdict'] in ('shaken', 'slight', 'glare'):
        ax.annotate(f"{d['frame']:05d}", (T(d), d['exposure_s']), xytext=(4, 6 if d['frame'] != 8792 else -14), textcoords='offset points', fontsize=8,
                    color='red' if d['verdict'] == 'shaken' else '#444')

ax.set_yscale('log')
ax.set_ylim(5e-4, 60)
ax.set_ylabel('曝光时间 exposure time (s, 对数 log)')
ax.set_yticks([1/1000, 1/250, 1/60, 1/15, 1/4, 1, 4, 6])
ax.set_yticklabels(['1/1000', '1/250', '1/60', '1/15', '1/4', '1', '4', '6'])
ax.grid(True, which='major', axis='y', alpha=0.3)
axh.set_title('2026-08-12 日全食 · Sony A7C II + 150–500 mm @ 500 mm · 帧 08712–08793 时间轴与抖动判定\n'
             'Total solar eclipse timeline, phase and shake verdict per frame   (数据：RAW 线性绿通道，分析于 2026-12-04)',
             fontsize=12)

# contacts (bracketed by the last/first frame on either side)
def tof(n): return next(T(d) for d in data if d['frame'] == n)
c2a, c2b = tof(8721) + 1/13, tof(8722)
c3a, c3b = tof(8773) + 4.0, tof(8774)
for (x0, x1, lab) in ((c2a, c2b, '第二接触 C2\n（08721 与 08722 之间）'), (c3a, c3b, '第三接触 C3\n（08773 与 08774 之间）')):
    for axx in (ax, ax2):
        axx.axvspan(x0, x1, color='k', alpha=0.25, lw=0)
    ax.text((x0 + x1) / 2, 7e-4, lab, ha='center', va='bottom', fontsize=8.5)
dur = (c3a - c2b, c3b - c2a)
ax.text(0.5 * (c2b + c3a), 20, f'全食持续约 totality ≈ {dur[0]:.0f}–{dur[1]:.0f} s（相机时钟）', ha='center', fontsize=10)

leg = [Line2D([], [], marker='o', ls='', color='k', mfc='k', label='清晰 sharp'),
       Line2D([], [], marker='^', ls='', color='k', mfc='k', label='轻微发软（可用，HDR 降权） slightly soft'),
       Line2D([], [], marker='X', ls='', color='red', mfc='red', ms=10, label='抖动/重影（剔除） shaken, rejected'),
       Line2D([], [], marker='s', ls='', color='k', mfc='none', label='光球眩光过曝（非抖动） glare-flooded')]
ax.legend(handles=leg, loc='lower left', bbox_to_anchor=(0.235, 0.0), fontsize=9, framealpha=0.95)

# lower panel: blur length
tt = [T(d) for d in data if not np.isnan(d['blur_L_px'])]
LL = [d['blur_L_px'] for d in data if not np.isnan(d['blur_L_px'])]
cc = ['red' if d['verdict'] == 'shaken' else ('#e0a000' if d['verdict'] == 'slight' else '#3b6fd8')
      for d in data if not np.isnan(d['blur_L_px'])]
ax2.scatter(tt, np.minimum(LL, 12), c=cc, s=28, zorder=3)
for x, y in zip(tt, LL):
    if y > 12: ax2.annotate(f'{y:.0f}', (x, 12), xytext=(3, -10), textcoords='offset points', fontsize=8, color='red')
ax2.axhline(L_SHARP, color='#3b6fd8', ls='--', lw=0.8); ax2.axhline(L_SHAKE, color='red', ls='--', lw=0.8)
ax2.text(tt[0] - 2, L_SHARP + 0.2, f'≤{L_SHARP} 清晰', fontsize=8, color='#3b6fd8', ha='right')
ax2.text(tt[0] - 2, L_SHAKE + 0.2, f'>{L_SHAKE} 抖动', fontsize=8, color='red', ha='right')
ax2.set_ylim(0, 13)
ax2.set_ylabel('模糊长度 blur length\n(传感器像素 sensor px)')
ax2.text(0.995, 0.92, '只在月面边缘干净的全食帧上测量；贝利珠/钻石环帧受眩光干扰，改为 1:1 同档位人眼比对',
         transform=ax2.transAxes, ha='right', va='top', fontsize=8.5, color='#444')
ax2.grid(True, axis='y', alpha=0.3)
xt = np.arange(0, T(data[-1]) + 1, 10)
ax2.set_xticks(xt)
ax2.set_xticklabels([(t0 + dt.timedelta(seconds=float(x))).strftime('%H:%M:%S') for x in xt], rotation=45, fontsize=8)
ax2.set_xlabel('曝光开始时刻 exposure start, camera time（相机设为 UTC+01:00；Exif 记录的是曝光结束时刻，已减去曝光时间）')
ax.set_xlim(-3, T(data[-1]) + 3)
out = os.path.join(ANA, 'timeline_08712-08793.png')
fig.savefig(out, dpi=150, bbox_inches='tight')
print('plot ->', out)

# ---------------- copy selected RAW (originals untouched) ----------------
n_copy = 0
for d in data:
    if d['phase'] == 'partial':
        continue
    if d['verdict'] == 'shaken':
        dst = os.path.join(SEL, 'X_rejected_shaken')
    else:
        dst = os.path.join(SEL, FOLDER[d['phase']])
    os.makedirs(dst, exist_ok=True)
    tgt = os.path.join(dst, d['file'])
    if not os.path.exists(tgt):
        shutil.copy2(os.path.join(RAW, d['file']), tgt)
    n_copy += 1
print('selected/copied', n_copy)
from collections import Counter
print(Counter((d['phase'], d['verdict']) for d in data))



