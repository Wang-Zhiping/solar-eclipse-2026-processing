"""
Shared, deterministic building blocks for the eclipse pipeline (no manual / visual tweaking anywhere).

decode_linear(path)  ARW -> linear float32 RGB in ProPhoto primaries (D50), NO clipping, NO tone curve.
    1. hot-pixel repair on the CFA (isolated single-pixel outliers, long exposures only), logged
    2. LibRaw demosaic (AHD) with white balance = 1 and camera colour space = raw, 16-bit linear,
       adjust_maximum_thr = 0 (no data-dependent rescaling) -> value = (raw - black) / (white - black)
    3. our own float white balance (camera as-shot multipliers, identical for every frame)
    4. our own colour matrix: camera -> linear sRGB (dcraw method from the Adobe matrix) -> XYZ D65
       -> Bradford -> D50 -> ProPhoto. Float, negative / >1 values preserved.
    Units: 1.0 = green-channel sensor saturation level. Divide by exposure time to get radiance.
saturation_weight(raw)  per-pixel weight 0..1 from the raw CFA (0 where any nearby sensor site is near saturation)
icc_profile(gamma)  minimal ICC v2 matrix/TRC profile for ProPhoto primaries with given gamma (1.0 = linear)
write_tiff(...)     float32 or uint16 TIFF with embedded ICC, rotated to camera display orientation
"""
import struct, json, os, datetime as dt
from fractions import Fraction
import numpy as np, rawpy, exifread
from scipy import ndimage as ndi
import tifffile

BLACK, WHITE = 512.0, 16383.0
SAT_HI, SAT_LO = 0.92, 0.80          # weight 0 at >= SAT_HI of full scale, 1 at <= SAT_LO (smooth ramp)
HOT_MIN_EXPOSURE = 0.2               # s; hot-pixel repair only for exposures >= this
HOT_FACTOR, HOT_ABS = 2.0, 40.0      # hot if value > HOT_FACTOR * max(8 same-colour neighbours) + HOT_ABS (ADU)

# --- colour matrices -------------------------------------------------------------------------------
XYZ_FROM_SRGB = np.array([[0.412453, 0.357580, 0.180423],
                          [0.212671, 0.715160, 0.072169],
                          [0.019334, 0.119193, 0.950227]])
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
D65 = np.array([0.95047, 1.0, 1.08883]); D50 = np.array([0.96422, 1.0, 0.82521])
XYZD50_FROM_PROPHOTO = np.array([[0.7976749, 0.1351917, 0.0313534],
                                 [0.2880402, 0.7118741, 0.0000857],
                                 [0.0000000, 0.0000000, 0.8252100]])


def bradford(src, dst):
    s, d = BRADFORD @ src, BRADFORD @ dst
    return np.linalg.inv(BRADFORD) @ np.diag(d / s) @ BRADFORD


def camera_to_prophoto(rgb_xyz_matrix):
    cam_xyz = np.asarray(rgb_xyz_matrix, float)[:3, :3]          # camera <- XYZ(D65), Adobe matrix
    cam_rgb = cam_xyz @ XYZ_FROM_SRGB                             # camera <- linear sRGB
    cam_rgb = cam_rgb / cam_rgb.sum(axis=1, keepdims=True)        # dcraw normalisation (white -> white)
    srgb_cam = np.linalg.inv(cam_rgb)                             # linear sRGB <- white-balanced camera
    pp = np.linalg.inv(XYZD50_FROM_PROPHOTO) @ bradford(D65, D50) @ XYZ_FROM_SRGB @ srgb_cam
    return pp, srgb_cam


# --- exif ------------------------------------------------------------------------------------------
def exif_info(path):
    with open(path, 'rb') as f:
        t = exifread.process_file(f, details=False)
    def num(k):
        v = t[k].values[0]
        return float(Fraction(v.num, v.den)) if hasattr(v, 'num') else float(v)
    ss = str(t.get('EXIF SubSecTimeOriginal', '0'))
    end = dt.datetime.strptime(str(t['EXIF DateTimeOriginal']), '%Y:%m:%d %H:%M:%S') + dt.timedelta(seconds=int(ss) / 10 ** len(ss))
    exp = num('EXIF ExposureTime')
    return dict(exposure_s=exp, fnumber=num('EXIF FNumber'), iso=int(str(t['EXIF ISOSpeedRatings'])),
                exif_time_end=end.isoformat(timespec='milliseconds'),
                time_start=(end - dt.timedelta(seconds=exp)).isoformat(timespec='milliseconds'),
                time_mid=(end - dt.timedelta(seconds=exp / 2)).isoformat(timespec='milliseconds'))


# --- raw helpers -----------------------------------------------------------------------------------
def repair_hot_pixels(cfa):
    """In-place on a CFA mosaic (uint16). Each of the 4 CFA sub-planes is treated separately.
    Returns number of repaired pixels."""
    n = 0
    ring = np.ones((3, 3), bool); ring[1, 1] = False
    for oy in (0, 1):
        for ox in (0, 1):
            p = cfa[oy::2, ox::2].astype(np.float32)
            nbmax = ndi.maximum_filter(p, footprint=ring, mode='nearest')
            hot = p > HOT_FACTOR * nbmax + HOT_ABS
            if hot.any():
                med = ndi.median_filter(p, footprint=ring, mode='nearest')
                p[hot] = med[hot]
                cfa[oy::2, ox::2] = p.astype(cfa.dtype)
                n += int(hot.sum())
    return n


def saturation_weight(cfa_norm):
    """cfa_norm: (raw-black)/(white-black) on the mosaic. Max over the 4x4 neighbourhood (all colours that feed
    the demosaic of a pixel), then smooth ramp SAT_LO..SAT_HI -> 1..0."""
    m = ndi.maximum_filter(cfa_norm, size=5, mode='nearest')
    w = np.clip((SAT_HI - m) / (SAT_HI - SAT_LO), 0, 1)
    return (w * w * (3 - 2 * w)).astype(np.float32)   # smoothstep


def decode_linear(path, repair_hot=True):
    info = exif_info(path)
    with rawpy.imread(path) as r:
        assert list(r.black_level_per_channel) == [512] * 4 and r.white_level == 16383
        cfa = r.raw_image_visible
        nhot = repair_hot_pixels(cfa) if (repair_hot and info['exposure_s'] >= HOT_MIN_EXPOSURE) else 0
        cfa_norm = (cfa.astype(np.float32) - BLACK) / (WHITE - BLACK)
        wsat = saturation_weight(cfa_norm)
        wb = np.array(r.camera_whitebalance[:3], float); wb = wb / wb[1]
        pp, srgb_cam = camera_to_prophoto(r.rgb_xyz_matrix)
        rgb16 = r.postprocess(demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD, use_camera_wb=False,
                              use_auto_wb=False, user_wb=[1.0, 1.0, 1.0, 1.0], output_color=rawpy.ColorSpace.raw,
                              gamma=(1, 1), no_auto_bright=True, output_bps=16, user_flip=0,
                              adjust_maximum_thr=0.0, user_black=512, user_sat=16383,
                              highlight_mode=rawpy.HighlightMode.Clip, half_size=False)
        flip = r.sizes.flip
    # LibRaw output = (raw - black) / white * 65535 (verified: ratio exactly (16383-512)/16383 on all channels),
    # so rescale to (raw - black) / (white - black):  1.0 = saturation. Then white balance (float, unclipped).
    cam = rgb16.astype(np.float32) * np.float32(WHITE / (WHITE - BLACK) / 65535.0) * wb.astype(np.float32)
    rgb = np.einsum('ij,hwj->hwi', pp.astype(np.float32), cam, optimize=True)
    meta = dict(info, hot_pixels_repaired=nhot, wb_multipliers=wb.round(5).tolist(),
                matrix_prophoto_from_wb_camera=pp.round(6).tolist(), flip=flip)
    return rgb, wsat, meta


# --- ICC + TIFF ------------------------------------------------------------------------------------
def _s15f16(x): return struct.pack('>i', int(round(x * 65536)))


def icc_profile(gamma=1.0, name=None):
    name = name or f'ProPhoto RGB (D50), gamma {gamma:g}'
    def xyz(v): return b'XYZ ' + b'\0' * 4 + b''.join(_s15f16(c) for c in v)
    def curv(g): return b'curv' + b'\0' * 4 + struct.pack('>I', 1) + struct.pack('>H', int(round(g * 256))) + b'\0\0'
    def desc(s):
        a = s.encode('ascii') + b'\0'
        body = b'desc' + b'\0' * 4 + struct.pack('>I', len(a)) + a + b'\0' * 4 + b'\0' * 4 + b'\0' * 2 + b'\0' + b'\0' * 67
        return body + b'\0' * ((4 - len(body) % 4) % 4)
    def text(s):
        b = b'text' + b'\0' * 4 + s.encode('ascii') + b'\0'
        return b + b'\0' * ((4 - len(b) % 4) % 4)
    M = XYZD50_FROM_PROPHOTO
    tags = [(b'desc', desc(name)), (b'cprt', text('No copyright, generated by hdr_lib.py')),
            (b'wtpt', xyz(D50)), (b'rXYZ', xyz(M[:, 0])), (b'gXYZ', xyz(M[:, 1])), (b'bXYZ', xyz(M[:, 2])),
            (b'rTRC', curv(gamma)), (b'gTRC', curv(gamma)), (b'bTRC', curv(gamma))]
    off = 128 + 4 + 12 * len(tags); table = b''; data = b''
    for sig, body in tags:
        table += sig + struct.pack('>II', off + len(data), len(body)); data += body
    body = struct.pack('>I', len(tags)) + table + data
    size = 128 + len(body)
    hdr = (struct.pack('>I', size) + b'none' + struct.pack('>I', 0x02100000) + b'mntrRGB XYZ ' +
           struct.pack('>6H', 2026, 12, 4, 0, 0, 0) + b'acsp' + b'MSFT' + b'\0' * 4 + b'none' + b'none' + b'\0' * 8 +
           struct.pack('>I', 0) + b''.join(_s15f16(c) for c in D50) + b'none' + b'\0' * 44)
    assert len(hdr) == 128
    return hdr + body


def to_display(img, flip):
    if flip == 3: return img[::-1, ::-1]
    if flip == 5: return np.rot90(img, 1)       # 90 deg CCW
    if flip == 6: return np.rot90(img, -1)      # 90 deg CW
    return img


def write_tiff(path, img, gamma, flip=5, description=''):
    img = np.ascontiguousarray(to_display(img, flip))
    tifffile.imwrite(path, img, photometric='rgb', planarconfig='contig', compression=None,
                     extratags=[(34675, 7, None, icc_profile(gamma), True)], description=description,
                     metadata=None, software='eclipse pipeline (Python, hdr_lib.py)')


def save_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


# --- dust flat (scripts/dust_flat.py) ---------------------------------------------------------------
_DUST = {}


def dust_flat_aligned(shift_raw_px, kind):
    """The sensor dust flat ('totality' or 'c3', scripts/dust_flat.py) moved into an aligned frame:
    aligned(x) = raw(x - shift). 1.0 where there is no dust. Divide the aligned frame (all channels) by it.
    Returns None if 05_aligned/dust_flat_<kind>_32f.tif does not exist."""
    if kind not in _DUST:
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '05_aligned',
                         f'dust_flat_{kind}_32f.tif')
        _DUST[kind] = tifffile.imread(p).astype(np.float32) if os.path.exists(p) else None
    F = _DUST[kind]
    if F is None:
        return None
    import cv2
    M = np.float32([[1, 0, shift_raw_px[0]], [0, 1, shift_raw_px[1]]])
    return cv2.warpAffine(F, M, (F.shape[1], F.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
