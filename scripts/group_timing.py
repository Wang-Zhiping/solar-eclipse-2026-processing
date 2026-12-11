"""Time span of every HDR group (first exposure start -> last exposure end), from Exif. Writes 02_analysis/hdr_group_timing.csv"""
import os, sys, json, csv, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
import hdr_lib as H
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))['groups']
rows = []
for g in G:
    I = {n: H.exif_info(os.path.join(ROOT, '01_RAW_original', f'WZP{n:05d}.ARW')) for n in g['frames']}
    s = min(dt.datetime.fromisoformat(I[n]['time_start']) for n in I)
    e = max(dt.datetime.fromisoformat(I[n]['exif_time_end']) for n in I)
    exp = sum(I[n]['exposure_s'] for n in I)
    rows.append([g['id'], len(I), s.time().isoformat(timespec='milliseconds'), e.time().isoformat(timespec='milliseconds'),
                 round((e - s).total_seconds(), 2), round(exp, 3)])
    print(f'{g["id"]:24s} {len(I):2d} frames  {rows[-1][2]} -> {rows[-1][3]}  span {rows[-1][4]:6.2f} s  (exposures sum {exp:.2f} s)')
with open(os.path.join(ROOT, '02_analysis', 'hdr_group_timing.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['group', 'n_frames', 'first_start_camera', 'last_end_camera', 'span_s', 'sum_exposure_s']); w.writerows(rows)
