"""1:1 crops (green sub-array) at ONE fixed position relative to the moon track, so frames of the same
exposure can be compared side by side for shake. For eyes only (asinh-stretched 8-bit preview).
usage: fixed_zoom.py RAWDIR OUTPNG dx dy half stretch_pct groups...
  dx, dy : crop centre offset from moon centre, in units of R (raw orientation)
  groups : comma-separated frame lists, one row per group, e.g. 8774,8776,8783,8788"""
import sys, os, numpy as np, rawpy, cv2, csv
sys.path.insert(0, os.path.dirname(__file__))
from analyze_sharpness import green, to_display

src, out = sys.argv[1], sys.argv[2]
dx, dy, half, pct = float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
groups = [[int(v) for v in s.split(',')] for s in sys.argv[7:]]
cen = {r['file'][3:8]: (float(r['cx']), float(r['cy']), float(r['R']))
       for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '02_analysis', 'sharpness_8710_8796.csv')))}
rows = []
for grp in groups:
    tiles = []
    for n in grp:
        cx, cy, R = cen[f'{n:05d}']
        with rawpy.imread(os.path.join(src, f'WZP{n:05d}.ARW')) as r:
            g, flip = green(r)
        x, y = int(cx + dx * R), int(cy + dy * R)
        c = g[y - half:y + half, x - half:x + half]
        hi = max(np.percentile(c, pct), 1e-4)
        d = np.arcsinh(np.clip(c, 0, None) / hi * 10) / np.arcsinh(10)
        d = cv2.cvtColor(to_display((np.clip(d, 0, 1) * 255).astype(np.uint8), flip), cv2.COLOR_GRAY2BGR)
        cv2.putText(d, str(n), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(d)
    rows.append(tiles)
w = max(len(t) for t in rows)
blank = np.zeros_like(rows[0][0])
cv2.imwrite(out, np.vstack([np.hstack(t + [blank] * (w - len(t))) for t in rows]))
