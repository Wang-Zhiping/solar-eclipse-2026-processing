"""1:1 (green sub-array) zoom on the moon limb where the sunlight is brightest, for visual bead / shake checks.
usage: limb_zoom.py RAWDIR OUTPNG cx cy R n1 n2 ...   (cx, cy, R = moon circle in G-array px)"""
import sys, os, numpy as np, rawpy, cv2
sys.path.insert(0, os.path.dirname(__file__))
from analyze_sharpness import green, to_display  # noqa: E402  (module guarded below)

src, out = sys.argv[1], sys.argv[2]
cx, cy, R = map(float, sys.argv[3:6])
frames = [int(x) for x in sys.argv[6:]]
H = 130
tiles = []
ann = None
for n in frames:
    with rawpy.imread(os.path.join(src, f'WZP{n:05d}.ARW')) as r:
        g, flip = green(r)
    if ann is None:
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        rr = np.hypot(xx - cx, yy - cy)
        ann = (rr > R - 15) & (rr < R + 40)
    sm = cv2.GaussianBlur(g, (0, 0), 4)
    sm[~ann] = 0
    y, x = np.unravel_index(np.argmax(sm), sm.shape)
    c = g[y - H:y + H, x - H:x + H]
    hi = np.percentile(c, 99.7)
    d = np.arcsinh(np.clip(c, 0, None) / hi * 20) / np.arcsinh(20)
    d = to_display((np.clip(d, 0, 1) * 255).astype(np.uint8), flip)
    d = cv2.resize(d, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    d = cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)
    cv2.putText(d, str(n), (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    tiles.append(d)
cols = 6
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))

