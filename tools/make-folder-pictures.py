"""The little pictures that come out of the SHOWREEL, PORTFOLIO and PHOTO GALLERY desktop folders.
Run from the project folder:  python tools/make-folder-pictures.py
One row per folder, three square pictures each (left, middle, right) -> assets/folders/peek.webp"""
from PIL import Image

SIZE = 112
# file, middle of the crop (share of width, height), side of the square (share of the height)
ROWS = [
    [('assets/projects/hello-abbu-bts/camera-check.webp', .38, .40, .62),      # showreel
     ('assets/projects/hello-abbu-bts/monitor.webp', .55, .42, .80),
     ('assets/projects/hello-abbu-bts/gimbal.webp', .38, .50, .95)],
    [('assets/projects/potato-chips.jpg', .24, .36, .72),                      # portfolio
     ('assets/projects/hello-abbu.jpg', .78, .50, .72),
     ('assets/projects/wallpaper.jpg', .26, .50, .82)],
    [('photos/06.hand.jpg', .50, .50, .90),                                    # photo gallery
     ('photos/08.mutedreality.jpg', .42, .50, .85),
     ('photos/09.silentthundersignal.jpg', .50, .50, .80)],
]
sheet = Image.new('RGB', (SIZE * 3, SIZE * len(ROWS)))
for r, row in enumerate(ROWS):
    for c, (file, cx, cy, side) in enumerate(row):
        im = Image.open(file).convert('RGB')
        w, h = im.size
        d = min(h * side, w)
        x, y = min(max(0, cx * w - d / 2), w - d), min(max(0, cy * h - d / 2), h - d)
        sheet.paste(im.crop((int(x), int(y), int(x + d), int(y + d))).resize((SIZE, SIZE), Image.LANCZOS), (c * SIZE, r * SIZE))
sheet.save('assets/folders/peek.webp', quality=82, method=6)
