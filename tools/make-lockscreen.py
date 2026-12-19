#!/usr/bin/env python3
"""Builds the lock-screen wallpaper set from the 16:9 lamp-post photo.

usage:  python tools/make-lockscreen.py <photo 16:9> [out dir]
        (out dir defaults to assets/lockscreen)

Give it the biggest copy of the photo you have: it is scaled down to 8K (7680 x 4320) and
every smaller size is made from that, so phones and laptops download only what they need.
The current set comes from the 2000 px photo enlarged to 8000 x 4500 with DaVinci Resolve
Studio's AI Super Scale (2x Enhanced, run twice). With the full-size camera file, run this
again on that file instead.

For every screen shape it writes:
  lock-<shape>-<width>.webp      the wallpaper, in several widths
  lock-<shape>-fg-<width>.webp   only the lamp post (transparent elsewhere), same widths; laid over
                                 the clock, so the time reads as standing behind the lamp post
  lock-<shape>-blur.webp         a soft-focus copy, the frosted-glass fill of the clock digits
Shapes:  landscape (laptops, desktops, ultra-wide monitors, phones and tablets on their side),
         tablet (upright tablets, square-ish windows), tall (phones).
It prints the LOCK_SHAPES block for the lock script and the <picture> markup for index.html.
"""
import json, os, sys
import numpy as np
import cv2
from PIL import Image

MASTER_W = 7680                      # 8K UHD; bigger photos are scaled down to this
SHAPES = {                           # shape: (width / height as a fraction, widths to write)
    'landscape': ((16, 9), (1920, 2880, 3840, 5760, 7680)),
    'tablet':    ((3, 4),  (810, 1215, 1620, 2160, 3240)),
    'tall':      ((6, 13), (520, 780, 1040, 1560, 1994)),      # 9 : 19.5
}
MEDIA = {'tall': '(max-aspect-ratio: 11/20)', 'tablet': '(max-aspect-ratio: 1/1)'}


def luminance(f):
    return 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]


def find_lamp(rgb):
    """Alpha mask (0..1, full frame) of the lamp post, plus anchor points, in this picture's pixels."""
    h, w, _ = rgb.shape
    # the glowing glass: the largest very bright blob (found on a small copy, it is only a size unit)
    f = max(1, w // 2000)
    small = cv2.resize(rgb, (w // f, h // f), interpolation=cv2.INTER_AREA) if f > 1 else rgb
    n, lab, stats, cent = cv2.connectedComponentsWithStats((luminance(small.astype(np.float32)) > 235).astype(np.uint8), 8)
    if n < 2:
        sys.exit('could not find the lamp glass (no bright area)')
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    gx, gy = cent[i][0] * f, cent[i][1] * f
    s = float(stats[i, cv2.CC_STAT_WIDTH] * f)        # glass width = size unit for this photo
    k = s / 101.0                                     # the settings below were tuned on a photo where s = 101 px
    odd = lambda v: max(3, int(round(v)) | 1)

    # work only on the area around the lamp
    x0, x1 = int(max(0, gx - 1.7 * s)), int(min(w, gx + 4.2 * s))
    y0, y1 = int(max(0, gy - 3.8 * s)), int(min(h, gy + 4.5 * s))
    roi = rgb[y0:y1, x0:x1].astype(np.float32)
    R, G, B = roi[..., 0], roi[..., 1], roi[..., 2]
    lum = luminance(roi)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

    # metal parts are dark olive, the night sky and walls behind them are clearly blue
    blue_excess = B - np.maximum(R, G)
    metal = np.clip((12.0 - blue_excess) / 10.0, 0, 1)      # 1 when hardly blue, 0 when sky/wall blue
    glass = np.clip((lum - 110.0) / 90.0, 0, 1)             # the glass and its bright rim
    # beside and below the glass only the glow counts (dark specks there are photo noise, not metal)
    near_glass = ((xx - gx) ** 2 + (yy - gy) ** 2 < (0.95 * s) ** 2) & (yy > gy - 0.25 * s)
    metal[near_glass] = 0
    a = np.maximum(metal, glass)

    # find the pole (a dark column to the right of the glass) and, below the glass, keep only that column
    band = (yy > gy + 0.6 * s) & (yy < gy + 2.0 * s) & (xx > gx + 0.8 * s) & (xx < gx + 3.5 * s) & (metal > 0.5)
    pole_x = float(np.median(xx[band])) if band.any() else gx + 2.1 * s
    off_pole = (yy > gy + 0.8 * s) & (np.abs(xx - pole_x) > 0.36 * s)
    metal[off_pole] = 0
    glass[off_pole] = 0
    a = np.maximum(metal, glass)

    # keep only what is connected to the glass
    core = cv2.dilate((a > 0.5).astype(np.uint8), np.ones((odd(3 * k),) * 2, np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(core, 8)
    keep = (lab == lab[int(gy) - y0, int(gx) - x0]).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((odd(5 * k),) * 2, np.uint8)).astype(np.float32)
    metal *= keep
    glass *= keep
    # smooth outline for the metal: photo noise makes its edge lumpy, so blur the hard shape a little and
    # cut it again with a steep ramp; the result follows the real shape with a clean, anti-aliased edge
    hard = (metal > 0.5).astype(np.float32)
    soft = cv2.GaussianBlur(hard, (0, 0), max(1.0, 0.02 * s))
    # cut a little outside the middle of the edge (about 0.4 blur widths), so the cut-out also covers
    # the thin light halo an AI-enlarged photo has around dark edges
    metal = np.clip((soft - 0.35) / 0.14 + 0.5, 0, 1)
    a = np.maximum(metal, glass)
    # fade the cut at the bottom of the box, so no hard line shows if anything ever sits there
    ramp = int(0.8 * s)
    fade = np.ones(y1 - y0, np.float32)
    fade[-ramp:] = np.linspace(1, 0, ramp)
    a *= fade[:, None]
    a = cv2.GaussianBlur(a, (0, 0), 0.6)                          # anti-alias the last pixel

    # colour of the cut-out's edge: the edge pixels of the metal still hold some sky (and the light halo an
    # enlarged photo gets around dark edges), which shows as a pale line over the clock. Give them the
    # colour of the metal just inside instead (normalised blur of the solid metal pixels).
    inner = ((metal > 0.97) & (glass < 0.05)).astype(np.float32)
    sig = max(2.0, 0.03 * s)
    den = cv2.GaussianBlur(inner, (0, 0), sig)
    num = cv2.GaussianBlur(roi * inner[..., None], (0, 0), sig)
    fill = num / np.maximum(den, 1e-4)[..., None]
    edge = ((a > 0.002) & (metal >= glass) & (inner < 1) & (den > 1e-3))[..., None]
    fg_roi = np.where(edge, fill, roi)

    ys, xs = np.nonzero(a > 0.5)
    top = int(ys.min())
    top_xs = xs[ys < top + 0.25 * s]
    alpha = np.zeros((h, w), np.float32)
    alpha[y0:y1, x0:x1] = a
    fg = rgb.copy()
    fg[y0:y1, x0:x1] = np.clip(np.round(fg_roi), 0, 255).astype(np.uint8)
    anchors = {'glass': [gx, gy], 'glassW': s, 'arcTop': [float(top_xs.mean()) + x0, float(top + y0)], 'poleX': pole_x}
    return alpha, fg, anchors


def save_set(out, shape, rgb, fg_rgb, alpha, anchors, widths):
    h, w, _ = rgb.shape
    written = []
    for wd in widths:
        if wd > w:
            continue
        ht = int(round(wd * h / w))
        bg = cv2.resize(rgb, (wd, ht), interpolation=cv2.INTER_AREA) if wd != w else rgb
        al = cv2.resize(alpha, (wd, ht), interpolation=cv2.INTER_AREA) if wd != w else alpha
        fc = cv2.resize(fg_rgb, (wd, ht), interpolation=cv2.INTER_AREA) if wd != w else fg_rgb
        method = 6 if wd <= 4000 else 4
        Image.fromarray(bg).save(os.path.join(out, f'lock-{shape}-{wd}.webp'), 'WEBP', quality=92, method=method)
        rgba = np.dstack([fc, (np.clip(al, 0, 1) * 255).round().astype(np.uint8)])
        Image.fromarray(rgba).save(os.path.join(out, f'lock-{shape}-fg-{wd}.webp'), 'WEBP',
                                   quality=92, alpha_quality=100, method=method)
        written.append(wd)
    # soft-focus copy for the glass digits: made small, it is blurred anyway
    sw, sh = max(1, w // 8), max(1, h // 8)
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (0, 0), 0.012 * max(sw, sh))
    Image.fromarray(blur).save(os.path.join(out, f'lock-{shape}-blur.webp'), 'WEBP', quality=88, method=6)
    norm = lambda p: [round(p[0] / w, 4), round(p[1] / h, 4)]
    info = {'w': w, 'h': h, 'glass': norm(anchors['glass']), 'glassW': round(anchors['glassW'] / w, 4),
            'arcTop': norm(anchors['arcTop']), 'poleX': round(anchors['poleX'] / w, 4)}
    return info, written


def shift(anchors, dx):
    a = json.loads(json.dumps(anchors))
    for key in ('glass', 'arcTop'):
        a[key][0] -= dx
    a['poleX'] -= dx
    return a


def load(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f'cannot read {path}')
    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 257.0
    img = img[..., :3][..., ::-1]                          # BGR(A) -> RGB
    h, w = img.shape[:2]
    if w > MASTER_W:
        img = cv2.resize(img, (MASTER_W, int(round(h * MASTER_W / w))), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.clip(np.round(img), 0, 255).astype(np.uint8))


def picture_html(cls, files, sizes_of):
    lines = [f'<picture class="lk-pic {cls}">']
    for shape in ('tall', 'tablet'):
        lines.append(f'  <source media="{MEDIA[shape]}" sizes="{sizes_of[shape]}" srcset="{files[shape]}">')
    lines.append(f'  <img src="{files["landscape-default"]}" sizes="{sizes_of["landscape"]}" srcset="{files["landscape"]}" alt="" fetchpriority="high">')
    lines.append('</picture>')
    return '\n'.join(lines)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join('assets', 'lockscreen')
    os.makedirs(out, exist_ok=True)
    land = load(sys.argv[1])
    h, w, _ = land.shape
    alpha, fg, anc = find_lamp(land)
    shapes, written = {}, {}

    shapes['landscape'], written['landscape'] = save_set(out, 'landscape', land, fg, alpha, anc, SHAPES['landscape'][1])
    # upright crops, centred between the glass and the pole so the whole lamp stays in frame
    cx = (anc['glass'][0] + anc['poleX']) / 2
    for shape in ('tablet', 'tall'):
        (rw, rh), widths = SHAPES[shape]
        cw = int(round(h * rw / rh))
        x0 = int(round(min(max(cx - cw / 2, 0), w - cw)))
        crop = np.ascontiguousarray(land[:, x0:x0 + cw])
        shapes[shape], written[shape] = save_set(out, shape, crop, np.ascontiguousarray(fg[:, x0:x0 + cw]), np.ascontiguousarray(alpha[:, x0:x0 + cw]),
                                                 shift(anc, x0), widths)

    sizes_of = {}
    for shape, ((rw, rh), _) in SHAPES.items():
        sizes_of[shape] = f'(min-aspect-ratio: {rw}/{rh}) 100vw, {round(100 * rw / rh, 2)}vh'
    pics = {}
    for cls, part in (('lk-bg', ''), ('lk-fg', 'fg-')):
        files = {shape: ', '.join(f'assets/lockscreen/lock-{shape}-{part}{wd}.webp {wd}w' for wd in written[shape]) for shape in SHAPES}
        files['landscape-default'] = f'assets/lockscreen/lock-landscape-{part}{written["landscape"][0]}.webp'
        pics[cls] = picture_html(cls, files, sizes_of)

    print('const LOCK_SHAPES = ' + json.dumps(shapes, separators=(',', ':')) + ';')
    print()
    print(pics['lk-bg'])
    print(pics['lk-fg'])


if __name__ == '__main__':
    main()
