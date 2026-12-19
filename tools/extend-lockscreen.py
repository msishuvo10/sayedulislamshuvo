"""
Widen the lock-screen photo: grows the scene on every side so the lamp can sit smaller on the screen.

    python tools/extend-lockscreen.py <photo 16:9> <out.png>

Made for the lamp-post photo (sky at the top, a wall on each side, dark ground at the bottom):
- the sides continue the walls along their own top edges: the photo is mirrored in a frame that is
  sheared to the slope of each wall's top edge, so the edge goes on as a straight line;
- the top repeats the sky (mirrored) and darkens slowly; the bottom repeats the ground and fades to black.
Only the fine texture comes from the mirror. The broad colour is the photo's edge carried straight on
(along the wall slope at the sides), so its own darker edges are not mirrored into stripes. The plants'
texture fades out after a short way (fine grain takes its place), so nothing looks reflected.
Every join is continuous. The result is the input for tools/make-lockscreen.py.
"""
import sys
import numpy as np
import cv2

UNIT_W = 2000              # sizes below are in units of a 2000-px-wide copy of the photo
EXT = dict(left=450, right=480, top=450, bottom=530)
PHOTO_OUT_W = 5486         # width of the photo itself in the output, so a 2800-unit view is 7680 px (8K)
BANDS = dict(left=(20, 880), right=(1610, 1990))   # where each wall's top edge is measured
SKY_ROWS = 330             # sky rows above the lamp that the top may repeat
GROUND_ROWS = 220          # ground rows that the bottom may repeat
GROUND_FROM = 780          # below this row the sides are plants and ground: their texture fades out
BROAD = 30                 # blur (units) that splits broad colour from fine texture
STEP = 60                  # how far in (units) the edge's fall-off is measured
FALL = 130                 # how far out (units) that fall-off carries on before it levels off


def load(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f'cannot read {path}')
    img = img[..., :3][..., ::-1]
    return img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)


def wall_lines(photo):
    """Fit a straight line to the top edge of each wall (sky above is clearly brighter)."""
    h, w, _ = photo.shape
    sm = cv2.resize(photo, (UNIT_W, round(UNIT_W * h / w)), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(sm[..., 2], (0, 0), 3)
    lines = {}
    for side, (lo, hi) in BANDS.items():
        xs, ys = [], []
        for x in range(lo, hi, 10):
            col = b[:, x]
            below = np.nonzero(col[100:900] < 0.55 * np.median(col[20:150]))[0]
            if len(below):
                xs.append(x)
                ys.append(below[0] + 100)
        slope, y0 = np.polyfit(xs, ys, 1)
        resid = np.abs(np.array(ys) - (slope * np.array(xs) + y0)).max()
        if resid > 8:
            sys.exit(f'{side} wall edge is not a straight line (off by {resid:.0f} px); check BANDS')
        lines[side] = slope
        print(f'{side} wall edge: slope {slope:.4f}, fits within {resid:.1f} px')
    return lines


def reflect(v, a, b):
    """Mirror v into [a, b] again and again (continuous at every turn)."""
    p = 2 * (b - a)
    t = np.mod(v - a, p)
    return a + np.where(t > b - a, p - t, t)


def sample(img, x, y, scale):
    """Bilinear sample of img at points given in units (scale = img px per unit)."""
    x, y = np.broadcast_arrays(x, y)
    return cv2.remap(img, (x * scale - 0.5).astype(np.float32), (y * scale - 0.5).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def smooth(e0, e1, v):
    t = np.clip((v - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    photo = load(sys.argv[1])
    slope = wall_lines(photo)
    h0, w0, _ = photo.shape
    k = PHOTO_OUT_W / UNIT_W                                  # output px per unit
    W, H = UNIT_W, UNIT_W * h0 / w0                           # photo size in units
    src = cv2.resize(photo, (PHOTO_OUT_W, round(H * k)), interpolation=cv2.INTER_AREA)
    del photo
    # broad colour, kept small (it is smooth): 1 px here = LK output px
    LK = 8
    broad = cv2.GaussianBlur(cv2.resize(src, (src.shape[1] // LK, src.shape[0] // LK), interpolation=cv2.INTER_AREA),
                             (0, 0), BROAD * k / LK)
    # fine grain of the sky, to put where the photo's texture fades out
    sky = src[int(40 * k):int(300 * k), int(100 * k):int(800 * k)]
    grain = float(np.std(sky - cv2.GaussianBlur(sky, (0, 0), 1.2)))
    sky_level = float(sky.mean())
    rng = np.random.default_rng(7)

    cw = round((W + EXT['left'] + EXT['right']) * k)
    ch = round((H + EXT['top'] + EXT['bottom']) * k)
    out = np.zeros((ch, cw, 3), np.uint16)
    xu = (np.arange(cw, dtype=np.float32) + 0.5) / k - EXT['left']
    left, right = xu < 0, xu > W
    xs = np.where(left, reflect(xu, 0, BANDS['left'][1]),
                  np.where(right, reflect(xu, BANDS['right'][0], W), xu))
    shift = np.where(left, slope['left'] * (xs - xu), np.where(right, slope['right'] * (xs - xu), 0))
    # where the broad colour comes from: the photo's edge column, along the wall slope
    xe = np.clip(xu, 0, W)
    shift_e = np.where(left, slope['left'] * (xe - xu), np.where(right, slope['right'] * (xe - xu), 0))
    out_x = np.maximum(0, np.maximum(-xu, xu - W))
    for r0 in range(0, ch, 512):
        r1 = min(ch, r0 + 512)
        yu = (np.arange(r0, r1, dtype=np.float32)[:, None] + 0.5) / k - EXT['top']
        y1 = yu + shift[None, :]
        ys = np.where(y1 < 0, reflect(y1, 0, SKY_ROWS), np.where(y1 > H, reflect(y1, H - GROUND_ROWS, H), y1))
        mx = np.broadcast_to(xs[None, :] * k - 0.5, ys.shape).astype(np.float32)
        my = (ys * k - 0.5).astype(np.float32)
        strip = cv2.remap(src, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        lf_mirror = cv2.remap(broad, (mx + 0.5) / LK - 0.5, (my + 0.5) / LK - 0.5, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        ye0 = yu + shift_e[None, :]
        ye = np.clip(ye0, 0, H)
        lf_edge = sample(broad, xe[None, :], ye, k / LK)
        # carry the photo's own fall-off on past its edge (it gets darker towards its edges), so the
        # brightness keeps its slope at the join instead of turning flat there
        inward = np.where(left, 1.0, np.where(right, -1.0, 0.0))[None, :]
        x_in = xe[None, :] + inward * STEP
        y_in = ye + np.where(left, slope['left'], np.where(right, slope['right'], 0))[None, :] * (x_in - xe[None, :])
        g_side = (lf_edge - sample(broad, x_in, y_in, k / LK)) / STEP
        g_top = (lf_edge - sample(broad, xe[None, :], ye + STEP, k / LK)) / STEP
        d_top = np.maximum(0, -ye0)
        lf_t = (lf_edge + g_side * (FALL * (1 - np.exp(-out_x[None, :] / FALL)))[..., None]
                + g_top * (FALL * (1 - np.exp(-d_top / FALL)))[..., None])
        lf_t = np.maximum(lf_t, 0.3 * lf_edge)
        # how much of the photo's own texture to keep: all of it, except plants and ground away from the photo
        below = np.maximum(0, y1 - H)
        ground = smooth(GROUND_FROM - 40, GROUND_FROM + 80, ys)
        keep = (1 - ground * smooth(0, 120, out_x[None, :])) * (1 - smooth(0, 160, below))
        fine = strip - lf_mirror
        noise = rng.standard_normal(ys.shape, dtype=np.float32) * grain
        noise *= np.sqrt(np.clip(lf_t.mean(axis=2) / max(sky_level, 1e-4), 0, 1))
        res = lf_t + keep[..., None] * fine + ((1 - keep) * noise)[..., None]
        # a little darker still the further from the photo, and much darker at the bottom
        m = ((1 - 0.06 * smooth(0, 480, out_x[None, :])) * (1 - 0.12 * smooth(0, 450, d_top))
             * (1 - 0.8 * smooth(0, 420, below)))
        out[r0:r1] = np.clip(res * m[..., None] * 65535 + 0.5, 0, 65535).astype(np.uint16)
    cv2.imwrite(sys.argv[2], out[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    print(f'wrote {sys.argv[2]}: {cw} x {ch}; photo at x {EXT["left"] * k:.0f}, y {EXT["top"] * k:.0f}, '
          f'{PHOTO_OUT_W} px wide ({k:.4f} px per unit)')


if __name__ == '__main__':
    main()
