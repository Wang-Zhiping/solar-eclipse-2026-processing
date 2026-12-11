"""Tile per-frame crops (from analyze_sharpness.py) into one labelled sheet, for visual checking only."""
import sys, os, cv2, numpy as np
d, out, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 7
size = int(sys.argv[6]) if len(sys.argv) > 6 else 300
tiles = []
for n in range(a, b + 1):
    p = os.path.join(d, f'{n:05d}.png')
    if not os.path.exists(p): continue
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    cv2.putText(im, str(n), (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(im)
while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))
