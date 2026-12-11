"""Contact sheet of embedded camera previews (only for orientation, not for processing)."""
import sys, os, glob, io
import numpy as np, rawpy, cv2

src, out, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
cols = int(sys.argv[5]) if len(sys.argv) > 5 else 12
tw = 220
tiles = []
for n in range(a, b + 1):
    p = os.path.join(src, f'WZP{n:05d}.ARW')
    if not os.path.exists(p):
        continue
    with rawpy.imread(p) as r:
        th = r.extract_thumb()
    img = cv2.imdecode(np.frombuffer(th.data, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    img = cv2.resize(img, (tw, int(h * tw / w)), interpolation=cv2.INTER_AREA)
    cv2.putText(img, str(n), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    tiles.append(img)
th_ = tiles[0].shape[0]
rows = []
for i in range(0, len(tiles), cols):
    row = tiles[i:i + cols]
    row += [np.zeros_like(tiles[0])] * (cols - len(row))
    rows.append(np.hstack(row))
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
print(len(tiles), 'tiles')
