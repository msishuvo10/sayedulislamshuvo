#!/usr/bin/env python3
"""Builds the lock-screen wallpaper set from the lamp-post photos.

usage:  python tools/make-lockscreen.py <photo 16:9> <photo extra-wide> [out dir]
        (out dir defaults to assets/lockscreen)

Run it again with the full-size camera files to replace the current set.

For every screen shape it writes three files:
  lock-<shape>.webp       the wallpaper
  lock-<shape>-fg.webp    only the lamp post (transparent elsewhere); laid over the clock,
                          so the time reads as standing behind the lamp post
  lock-<shape>-blur.webp  a soft-focus copy, used as the frosted fill of the clock digits
Shapes:  wide (phones on their side, ultra-wide monitors), landscape (laptops, desktops,
         tablets on their side), tablet (upright tablets, square-ish windows), tall (phones).
It prints the LOCK_SHAPES block that index.html needs (picture sizes + where the lamp is).
"""
import json, os, sys
import numpy as np
import cv2
from PIL import Image

MAX_W = 2560          # widest file we keep for computers; larger photos are scaled down to this


def find_lamp(rgb):
    """Alpha mask (0..1) of the lamp post, plus anchor points, in this picture's pixels."""
    h, w, _ = rgb.shape
    f = rgb.astype(np.float32)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    lum = 0.2126 * R + 0.7152 * G + 0.0722 * B

    # the glowing glass: the largest very bright blob
    n, lab, stats, cent = cv2.connectedComponentsWithStats((lum > 235).astype(np.uint8), 8)
    if n < 2:
        sys.exit('could not find the lamp glass (no bright area)')
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    gx, gy = cent[i]
    s = float(stats[i, cv2.CC_STAT_WIDTH])            # glass width = size unit for this photo

    # metal parts are dark olive, the night sky and walls behind them are clearly blue
    blue_excess = B - np.maximum(R, G)
    metal = np.clip((12.0 - blue_excess) / 10.0, 0, 1)      # 1 when hardly blue, 0 when sky/wall blue
    glass = np.clip((lum - 110.0) / 90.0, 0, 1)             # the glass and its bright rim
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # beside and below the glass only the glow counts (dark specks there are photo noise, not metal)
    near_glass = ((xx - gx) ** 2 + (yy - gy) ** 2 < (0.95 * s) ** 2) & (yy > gy - 0.25 * s)
    metal[near_glass] = 0
    a = np.maximum(metal, glass)

    # find the pole (a dark column to the right of the glass) and, below the glass, keep only that column
    band = (yy > gy + 0.6 * s) & (yy < gy + 2.0 * s) & (xx > gx + 0.8 * s) & (xx < gx + 3.5 * s) & (metal > 0.5)
    pole_x = float(np.median(xx[band])) if band.any() else gx + 2.1 * s
    below = yy > gy + 0.8 * s
    a[below & (np.abs(xx - pole_x) > 0.36 * s)] = 0

    # keep the area around the lamp only, and only what is connected to the glass
    x0, x1 = int(max(0, gx - 1.7 * s)), int(min(w, gx + 4.2 * s))
    y0, y1 = int(max(0, gy - 3.8 * s)), int(min(h, gy + 4.5 * s))
    roi = np.zeros((h, w), np.float32)
    roi[y0:y1, x0:x1] = 1
    a *= roi
    core = cv2.dilate((a > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8))
    n, lab, _, _ = cv2.connectedComponentsWithStats(core, 8)
    keep = (lab == lab[int(gy), int(gx)]).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((5, 5), np.uint8)).astype(np.float32)
    a = a * keep
    # fade the cut at the bottom of the box, so no hard line shows if anything ever sits there
    fade = np.ones(h, np.float32)
    ramp = int(0.8 * s)
    fade[y1 - ramp:y1] = np.linspace(1, 0, ramp)
    fade[y1:] = 0
    a *= fade[:, None]
    a = cv2.GaussianBlur(a, (0, 0), 0.6)              # soften jagged photo edges a touch

    ys, xs = np.nonzero(a > 0.5)
    top = int(ys.min())
    top_xs = xs[ys < top + 0.25 * s]
    anchors = {
        'glass': [float(gx), float(gy)],
        'glassW': s,
        'arcTop': [float(top_xs.mean()), float(top)],
        'poleX': pole_x,
        'box': [int(xs.min()), int(top), int(xs.max()), int(y1)],
    }
    return a, anchors


def save_set(out, shape, rgb, alpha, anchors, quality=90):
    h, w, _ = rgb.shape
    Image.fromarray(rgb).save(os.path.join(out, f'lock-{shape}.webp'), 'WEBP', quality=quality, method=6)
    rgba = np.dstack([rgb, (alpha * 255).round().astype(np.uint8)])
    Image.fromarray(rgba).save(os.path.join(out, f'lock-{shape}-fg.webp'), 'WEBP',
                                       quality=90, alpha_quality=100, method=6)
    sigma = 0.012 * max(w, h)
    blur = cv2.GaussianBlur(rgb, (0, 0), sigma)
    small = cv2.resize(blur, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
    Image.fromarray(small).save(os.path.join(out, f'lock-{shape}-blur.webp'), 'WEBP', quality=80, method=6)
    norm = lambda p: [round(p[0] / w, 4), round(p[1] / h, 4)]
    return {
        'w': w, 'h': h,
        'glass': norm(anchors['glass']),
        'glassW': round(anchors['glassW'] / w, 4),
        'arcTop': norm(anchors['arcTop']),
        'poleX': round(anchors['poleX'] / w, 4),
    }


def shift(anchors, dx, dy):
    a = json.loads(json.dumps(anchors))
    for k in ('glass', 'arcTop'):
        a[k][0] -= dx; a[k][1] -= dy
    a['poleX'] -= dx
    return a


def load(path):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    if rgb.shape[1] > MAX_W:
        scale = MAX_W / rgb.shape[1]
        rgb = cv2.resize(rgb, (MAX_W, round(rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join('assets', 'lockscreen')
    os.makedirs(out, exist_ok=True)
    land, wide = load(sys.argv[1]), load(sys.argv[2])
    shapes = {}

    a, anc = find_lamp(wide)
    shapes['wide'] = save_set(out, 'wide', wide, a, anc)

    a, anc = find_lamp(land)
    shapes['landscape'] = save_set(out, 'landscape', land, a, anc)

    # upright crops, centred between the glass and the pole so the whole lamp stays in frame
    h, w, _ = land.shape
    cx = (anc['glass'][0] + anc['poleX']) / 2
    for shape, ratio in (('tablet', 3 / 4), ('tall', 9 / 19.5)):
        cw = int(round(h * ratio))
        x0 = int(round(min(max(cx - cw / 2, 0), w - cw)))
        crop = np.ascontiguousarray(land[:, x0:x0 + cw])
        shapes[shape] = save_set(out, shape, crop, a[:, x0:x0 + cw], shift(anc, x0, 0))

    print('const LOCK_SHAPES = ' + json.dumps(shapes, separators=(',', ':')) + ';')


if __name__ == '__main__':
    main()
