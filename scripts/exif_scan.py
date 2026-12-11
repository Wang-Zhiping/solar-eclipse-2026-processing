import sys, os, csv, glob, exifread
from fractions import Fraction

src = sys.argv[1]; out = sys.argv[2]
rows = []
for p in sorted(glob.glob(os.path.join(src, '*.ARW'))):
    with open(p, 'rb') as f:
        t = exifread.process_file(f, details=False)
    g = lambda k: str(t.get(k, ''))
    def num(k):
        v = t.get(k)
        if v is None: return ''
        r = v.values[0]
        return float(Fraction(r.num, r.den)) if hasattr(r, 'num') else float(r)
    rows.append(dict(file=os.path.basename(p), datetime=g('EXIF DateTimeOriginal'),
                     subsec=g('EXIF SubSecTimeOriginal'), offset=g('EXIF OffsetTimeOriginal'),
                     exposure_s=num('EXIF ExposureTime'), fnumber=num('EXIF FNumber'),
                     iso=g('EXIF ISOSpeedRatings') or g('EXIF PhotographicSensitivity'),
                     focal_mm=num('EXIF FocalLength'), model=g('Image Model'), lens=g('EXIF LensModel'),
                     drive=g('EXIF ExposureProgram'), bias=g('EXIF ExposureBiasValue')))
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows))
