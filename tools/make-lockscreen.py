#!/usr/bin/env python3
"""Builds the lock-screen wallpaper set from the 16:9 lamp-post photo.

usage:  python tools/make-lockscreen.py <widened photo> [out dir]
        (out dir defaults to assets/lockscreen)

Give it the photo widened by tools/extend-lockscreen.py. Each screen shape gets a view framed
around the lamp (FRAME below: how wide the view is and where the lamp sits in it), made at up to
8K (7680 px wide) and in smaller widths, so phones and laptops download only what they need.
The current set: the 2000 px photo enlarged to 8000 x 4500 with DaVinci Resolve Studio's AI Super
Scale (2x Enhanced, run twice), then widened. With the full-size camera file, run both tools on it.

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

SHAPES = {                           # shape: (width / height as a fraction, widths to write)
    'landscape': ((16, 9), (1920, 2880, 3840, 5760, 7680)),
    'tablet':    ((3, 4),  (810, 1215, 1620, 2160, 3240)),
    'tall':      ((6, 13), (520, 780, 1040, 1560, 1994)),      # 9 : 19.5
}
FRAME = {                            # shape: (view width in lamp-glass widths, lamp arc top as a share of the height)
    'landscape': (27.5, 0.42),
    'tablet':    (15.0, 0.38),
    'tall':      (9.0, 0.36),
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


def reframe(anchors, x0, y0, f):
    """Anchor points after cropping at (x0, y0) and scaling by f."""
    return {'glass': [(anchors['glass'][0] - x0) * f, (anchors['glass'][1] - y0) * f], 'glassW': anchors['glassW'] * f,
            'arcTop': [(anchors['arcTop'][0] - x0) * f, (anchors['arcTop'][1] - y0) * f], 'poleX': (anchors['poleX'] - x0) * f}


def load(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f'cannot read {path}')
    if img.dtype == np.uint16:
        img = img.astype(np.float32) / 257.0
    img = img[..., :3][..., ::-1]                          # BGR(A) -> RGB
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
    master = load(sys.argv[1])
    h, w, _ = master.shape
    alpha, fg, anc = find_lamp(master)
    shapes, written = {}, {}
    # each view is centred between the glass and the pole, so the whole lamp stays in frame
    cx = (anc['glass'][0] + anc['poleX']) / 2
    for shape, ((rw, rh), widths) in SHAPES.items():
        span, arc = FRAME[shape]
        cw = span * anc['glassW']
        ch = cw * rh / rw
        x0, y0 = cx - cw / 2, anc['arcTop'][1] - arc * ch
        if x0 < 0 or y0 < 0 or x0 + cw > w or y0 + ch > h:
            sys.exit(f'{shape}: the view ({cw:.0f} x {ch:.0f} at {x0:.0f}, {y0:.0f}) goes past the photo '
                     f'({w} x {h}); widen it more or make FRAME smaller')
        out_w = max(widths)
        out_h = int(round(out_w * rh / rw))
        f = out_w / cw
        if f > 1.02:
            print(f'note: {shape} is enlarged {f:.2f}x', file=sys.stderr)
        # crop and scale in one step (an affine warp), so the view need not start on a whole pixel
        M = np.float32([[f, 0, -x0 * f], [0, f, -y0 * f]])
        interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
        warp = lambda img: cv2.warpAffine(img, M, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE)
        if f < 1:   # warpAffine has no area filter: shrink first, then place
            sm = lambda img: cv2.resize(img, (int(round(w * f)), int(round(h * f))), interpolation=cv2.INTER_AREA)
            M2 = np.float32([[1, 0, -x0 * f], [0, 1, -y0 * f]])
            warp = lambda img: cv2.warpAffine(sm(img), M2, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        shapes[shape], written[shape] = save_set(out, shape, warp(master), warp(fg), np.clip(warp(alpha), 0, 1),
                                                 reframe(anc, x0, y0, f), widths)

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
