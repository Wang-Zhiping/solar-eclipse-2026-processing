"""Recreate 04_HDR_sets/<group>/ (plain copies of the source RAWs of every HDR / stack group) from hdr_groups.json.
These folders are only for convenience; align.py reads directly from 01_RAW_original."""
import os, json, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
cfg = json.load(open(os.path.join(ROOT, 'scripts', 'hdr_groups.json'), encoding='utf-8'))
for g in cfg['groups']:
    d = os.path.join(ROOT, '04_HDR_sets', g['id'])
    os.makedirs(d, exist_ok=True)
    for n in g['frames']:
        src = os.path.join(ROOT, '01_RAW_original', f'WZP{n:05d}.ARW')
        dst = os.path.join(d, os.path.basename(src))
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
    print(f"{g['id']:<24} {len(g['frames'])} files")
