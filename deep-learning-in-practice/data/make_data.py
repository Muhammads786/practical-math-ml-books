"""Northstar Retail data for Book 6, Deep Learning in Practice.

Every file is synthetic and generated from fixed seeds by this script, so it is
free of licence questions and needs no download. The generated files are
committed next to this script; the labs read those files, so no number in the
book depends on how a library version draws or samples.

    python make_data.py            # writes every file into this folder

Files
  dockets.npz       handwritten digits from scanned delivery dockets, 28 x 28 grey
  catalogue.npz     product photos from Northstar's studio, 32 x 32 colour, 10 classes
  catalogue_newstudio.npz  2,000 photos from the new studio: warmer light, wider lens (Chapter 8)
  catalogue_fresh.npz      4,000 later photos from the old studio, for calibration (Chapter 18)
  catalogue_newstudio_final.npz  1,000 later new-studio photos, opened once in Chapter 19
  supplier.npz      a supplier's larger catalogue in a different photo style (pretraining)
  shelves.npz       64 x 64 shelf photos with a pixel mask of empty gaps
  reviews.csv       short customer reviews with a 1-5 star rating
  fridges.csv.gz    per-10-minute fridge sensor readings with failure labels

Needs numpy, pillow, scipy and pandas. No fonts: digits are drawn from strokes.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.ndimage import center_of_mass, gaussian_filter, map_coordinates, shift

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------- dockets
# Each digit is one or more strokes of control points in a unit box (y down).
# Several variants per digit, as people write them differently.
DIGITS = {
    0: [[[(.5, .1), (.28, .25), (.24, .55), (.36, .86), (.62, .88), (.76, .6), (.72, .25), (.5, .1)]],
        [[(.58, .12), (.32, .2), (.26, .6), (.44, .9), (.7, .76), (.72, .3), (.5, .14)]]],
    1: [[[(.5, .1), (.5, .9)]],
        [[(.32, .28), (.52, .1), (.52, .9)]],
        [[(.34, .26), (.52, .1), (.52, .9)], [(.34, .9), (.7, .9)]]],
    2: [[[(.26, .3), (.42, .12), (.66, .13), (.74, .32), (.58, .56), (.26, .88), (.78, .87)]],
        [[(.25, .28), (.45, .1), (.7, .18), (.66, .42), (.3, .86), (.42, .8), (.78, .88)]]],
    3: [[[(.26, .18), (.5, .1), (.72, .25), (.5, .47), (.76, .66), (.56, .9), (.26, .82)]],
        [[(.25, .14), (.74, .14), (.46, .44), (.74, .62), (.6, .9), (.26, .84)]]],
    4: [[[(.62, .9), (.62, .1), (.2, .64), (.82, .64)]],
        [[(.3, .1), (.3, .52), (.74, .52)], [(.7, .1), (.7, .92)]],
        [[(.32, .1), (.24, .58), (.8, .58)], [(.64, .3), (.64, .92)]]],
    5: [[[(.72, .12), (.33, .12)], [(.33, .12), (.29, .46), (.56, .4), (.76, .6), (.6, .88), (.27, .82)]],
        [[(.7, .1), (.34, .14), (.3, .44), (.66, .5), (.66, .8), (.3, .88)]]],
    6: [[[(.68, .12), (.42, .28), (.28, .58), (.38, .87), (.64, .86), (.72, .66), (.52, .52), (.3, .62)]],
        [[(.6, .1), (.36, .5), (.34, .82), (.58, .9), (.7, .7), (.5, .56), (.34, .66)]]],
    7: [[[(.22, .14), (.78, .14), (.44, .9)]],
        [[(.22, .14), (.78, .14), (.44, .9)], [(.36, .52), (.7, .52)]]],
    8: [[[(.5, .5), (.3, .3), (.5, .1), (.7, .3), (.5, .5), (.26, .7), (.5, .9), (.74, .7), (.5, .5)]],
        [[(.66, .2), (.5, .1), (.32, .24), (.68, .7), (.5, .9), (.3, .72), (.66, .3), (.66, .2)]]],
    9: [[[(.7, .34), (.5, .48), (.3, .34), (.4, .12), (.64, .13), (.7, .34), (.62, .9)]],
        [[(.7, .3), (.48, .46), (.3, .3), (.48, .12), (.7, .3), (.7, .9)]]],
}


def catmull(points, n=24):
    """A smooth curve through the control points (Catmull-Rom spline)."""
    p = np.asarray(points, float)
    if len(p) == 2:
        t = np.linspace(0, 1, n)[:, None]
        return p[0] + t * (p[1] - p[0])
    q = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1], q[i], q[i + 1], q[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                             + (-a + 3 * b - 3 * c + d) * t ** 3))
    out.append(q[-2])
    return np.array(out)


def elastic(img, rng, alpha=34.0, sigma=5.0):
    """Small random warps, like a hand that doesn't draw the same stroke twice."""
    dx = gaussian_filter(rng.uniform(-1, 1, img.shape), sigma) * alpha
    dy = gaussian_filter(rng.uniform(-1, 1, img.shape), sigma) * alpha
    y, x = np.meshgrid(np.arange(img.shape[0]), np.arange(img.shape[1]), indexing="ij")
    return map_coordinates(img, [y + dy, x + dx], order=1, mode="constant")


def writer_styles(k, rng):
    """Each docket writer has a habit: a slant, a pen width, a size and favourite shapes."""
    return [dict(slant=float(np.clip(rng.normal(.15, .2), -.2, .5)), width=rng.uniform(4, 15), sx=rng.uniform(.7, 1.05),
                 rot=rng.normal(0, 8), wobble=rng.uniform(.03, .08),
                 bend={d: rng.normal(0, .05, (12, 2)) for d in DIGITS},   # their own way of shaping each digit
                 variant={d: rng.integers(len(v)) for d, v in DIGITS.items()})
            for _ in range(k)]


def draw_digit(d, rng, style, big=112):
    v = style["variant"][d] if rng.random() < .8 else rng.integers(len(DIGITS[d]))
    variant = DIGITS[d][v]
    ang = np.deg2rad(style["rot"] + rng.normal(0, 7))
    shear = style["slant"] + rng.normal(0, .1)
    sx, sy = style["sx"] * rng.uniform(.9, 1.1), rng.uniform(.8, 1.05)
    A = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ \
        np.array([[sx, -shear], [0, sy]])
    im = Image.new("L", (big, big), 0)
    dr = ImageDraw.Draw(im)
    width = max(3, int(style["width"] + rng.normal(0, 1.5)))
    for stroke in variant:
        pts = np.asarray(stroke) + style["bend"][d][:len(stroke)] + rng.normal(0, style["wobble"], (len(stroke), 2))
        curve = catmull(pts)
        curve = (curve - .5) @ A.T + .5
        xy = [tuple(v) for v in curve * big]
        dr.line(xy, fill=255, width=width, joint="curve")
        r = width / 2
        for x, y in (xy[0], xy[-1]):
            dr.ellipse([x - r, y - r, x + r, y + r], fill=255)
    a = np.asarray(im, float)
    a = elastic(a, rng, alpha=rng.uniform(30, 90))
    if rng.random() < .15:                              # the pen skipped: a gap in the stroke
        yy, xx = rng.integers(20, 92, 2)
        a[yy - 6:yy + 6, xx - 6:xx + 6] = 0
    a = np.asarray(Image.fromarray(a.clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), float)
    ys, xs = np.nonzero(a > 30)
    if len(ys) == 0:
        return None
    box = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = box.shape
    s = 20 / max(h, w)                                  # fit in a 20 x 20 box, like MNIST
    small = np.asarray(Image.fromarray(box.clip(0, 255).astype(np.uint8)).resize(
        (max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS), float)
    out = np.zeros((28, 28))
    hh, ww = small.shape
    out[(28 - hh) // 2:(28 - hh) // 2 + hh, (28 - ww) // 2:(28 - ww) // 2 + ww] = small
    cy, cx = center_of_mass(out)
    out = shift(out, (14 - cy, 14 - cx), order=1, mode="constant")
    return out


def scan_noise(img, rng):
    """What the docket scanner adds: faint box lines, specks and grey paper."""
    a = img.copy()
    if rng.random() < .25:                              # the printed box around the field
        r = rng.integers(1, 4)
        a[r, :] = np.maximum(a[r, :], rng.uniform(60, 140))
        a[27 - r, :] = np.maximum(a[27 - r, :], rng.uniform(60, 140))
    if rng.random() < .3:
        k = rng.integers(1, 6)
        idx = rng.integers(0, 28, (k, 2))
        a[idx[:, 0], idx[:, 1]] = np.maximum(a[idx[:, 0], idx[:, 1]], rng.uniform(80, 200, k))
    a = a + rng.normal(0, rng.uniform(0, 12), a.shape) + rng.uniform(0, 25)
    return a.clip(0, 255).astype(np.uint8)


def make_dockets(n=30_000, seed=6):
    rng = np.random.default_rng(seed)
    # docket fields hold more 0s and 1s than 8s: quantities and prices
    p = np.array([14, 13, 10, 9, 9, 10, 8, 9, 8, 10], float)
    y = rng.choice(10, n, p=p / p.sum())
    X = np.zeros((n, 28, 28), np.uint8)
    styles = writer_styles(400, rng)
    writer = rng.integers(0, 400, n)                    # who filled in the docket
    for i in range(n):
        img = None
        while img is None:
            img = draw_digit(int(y[i]), rng, styles[writer[i]])
        X[i] = scan_noise(img, rng)
    np.savez_compressed(HERE / "dockets.npz", images=X, labels=y.astype(np.int64),
                        writer=writer.astype(np.int64))
    return X, y


# --------------------------------------------------------------- catalogue
CLASSES = ["mug", "bottle", "lamp", "chair", "shirt", "plant", "book", "clock", "bag", "shoe"]


def _col(rng, sat=(.35, .9), val=(.35, .95)):
    import colorsys
    h = rng.random()
    r, g, b = colorsys.hsv_to_rgb(h, rng.uniform(*sat), rng.uniform(*val))
    return int(r * 255), int(g * 255), int(b * 255)


def _shade(c, f):
    return tuple(int(max(0, min(255, v * f))) for v in c)


def draw_product(k, rng, style, S=96, zoom=1.0):
    """One product photo. style 'studio' (Northstar) or 'supplier' (flat catalogue art)."""
    if style == "studio":
        top, bot = np.array(_col(rng, (0, .25), (.55, .95))), np.array(_col(rng, (0, .25), (.35, .8)))
        grad = np.linspace(0, 1, S)[:, None, None]
        bg = (top * (1 - grad) + bot * grad) * np.ones((S, S, 3))
        im = Image.fromarray(bg.astype(np.uint8))
        outline, ow = None, 0
    else:
        im = Image.new("RGB", (S, S), (250, 250, 250) if rng.random() < .8 else _col(rng, (0, .15), (.85, 1)))
        outline, ow = (30, 30, 30), 3
    dr = ImageDraw.Draw(im)
    c = _col(rng) if style == "studio" else _col(rng, (.6, 1), (.75, 1))
    c2 = _shade(c, .7)
    sc = (rng.uniform(.45, 1.2) if style == "studio" else rng.uniform(.95, 1.15)) * zoom
    jit = 13 if style == "studio" else 4
    cx, cy = S / 2 + rng.normal(0, jit), S / 2 + rng.normal(0, jit)
    if style == "studio" and rng.random() < .3:         # product close to the backdrop colour
        c = tuple(int(v) for v in (np.array(c) * .4 + bg[S // 2, S // 2] * .6))
        c2 = _shade(c, .8)
    if style == "studio" and rng.random() < .35:        # a prop left on the set
        px, py, pr = rng.uniform(0, S, 2).tolist() + [rng.uniform(6, 16)]
        pc = _col(rng, (0, .5), (.3, .9))
        if rng.random() < .5:
            dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=pc)
        else:
            dr.rectangle([px - pr, py - pr / 2, px + pr, py + pr / 2], fill=pc)
    P = lambda x, y: (cx + (x - .5) * S * sc, cy + (y - .5) * S * sc)
    poly = lambda pts, fill: dr.polygon([P(*q) for q in pts], fill=fill, outline=outline, width=ow)
    box = lambda x0, y0, x1, y1: [*P(x0, y0), *P(x1, y1)]
    if style == "studio":                               # a soft floor shadow
        sh = Image.new("L", (S, S), 0)
        ImageDraw.Draw(sh).ellipse(box(.25, .78, .75, .9), fill=90)
        sh = sh.filter(ImageFilter.GaussianBlur(4))
        im.paste(Image.new("RGB", (S, S), (20, 20, 20)), mask=sh)
        dr = ImageDraw.Draw(im)
    name = CLASSES[k]
    if name == "mug":
        dr.ellipse(box(.58, .38, .8, .64), outline=c2, width=int(5 * sc))
        dr.rectangle(box(.28, .3, .64, .78), fill=c, outline=outline, width=ow)
        dr.ellipse(box(.28, .26, .64, .34), fill=c2, outline=outline, width=ow)
    elif name == "bottle":
        w = rng.uniform(.13, .2)
        dr.rectangle(box(.5 - w, .38, .5 + w, .86), fill=c, outline=outline, width=ow)
        poly([(.5 - w, .38), (.45, .24), (.55, .24), (.5 + w, .38)], c)
        dr.rectangle(box(.45, .14, .55, .24), fill=_col(rng), outline=outline, width=ow)
        dr.rectangle(box(.5 - w, .5, .5 + w, .64), fill=(235, 235, 225))
    elif name == "lamp":
        poly([(.3, .48), (.38, .16), (.62, .16), (.7, .48)], c)
        dr.rectangle(box(.48, .48, .52, .8), fill=(90, 90, 90))
        dr.ellipse(box(.34, .78, .66, .88), fill=c2, outline=outline, width=ow)
    elif name == "chair":
        dr.rectangle(box(.3, .14, .38, .58), fill=c2, outline=outline, width=ow)
        dr.rectangle(box(.3, .5, .72, .58), fill=c, outline=outline, width=ow)
        for x in (.31, .68):
            dr.rectangle(box(x, .58, x + .04, .88), fill=c2)
    elif name == "shirt":
        poly([(.3, .2), (.42, .16), (.5, .22), (.58, .16), (.7, .2), (.84, .36), (.74, .44),
              (.68, .38), (.68, .84), (.32, .84), (.32, .38), (.26, .44), (.16, .36)], c)
        dr.line([P(.5, .22), P(.5, .84)], fill=c2, width=1)
    elif name == "plant":
        dr.polygon([P(.34, .6), P(.66, .6), P(.6, .88), P(.4, .88)], fill=(170, 90, 60) if style == "studio" else c,
                   outline=outline, width=ow)
        g = _col(rng, (.5, .9), (.3, .7))
        g = (g[0] // 3, max(g[1], 110), g[2] // 3)
        dr.line([P(.5, .6), P(.5, .36)], fill=(60, 110, 50), width=3)
        for _ in range(rng.integers(4, 8)):
            a = rng.uniform(-2.6, -.5)
            x, y = .5 + .2 * np.cos(a), .58 + .3 * np.sin(a)
            dr.ellipse(box(x - .08, y - .05, x + .08, y + .05), fill=g, outline=outline, width=max(0, ow - 1))
    elif name == "book":
        t = rng.uniform(-.06, .06)
        poly([(.3 + t, .16), (.68 + t, .16), (.68 - t, .86), (.3 - t, .86)], c)
        dr.line([P(.36 + t, .16), P(.36 - t, .86)], fill=c2, width=3)
        dr.line([P(.42, .4), P(.62, .4)], fill=(240, 240, 230), width=2)
    elif name == "clock":
        dr.ellipse(box(.22, .2, .78, .76), fill=(240, 238, 230), outline=c, width=int(6 * sc) + ow)
        a1, a2 = rng.uniform(0, 2 * np.pi, 2)
        for a, L in ((a1, .2), (a2, .14)):
            dr.line([P(.5, .48), P(.5 + L * np.cos(a), .48 + L * np.sin(a))], fill=(30, 30, 30), width=3)
        for a in np.arange(12) * np.pi / 6:
            dr.point(P(.5 + .23 * np.cos(a), .48 + .23 * np.sin(a)), fill=(30, 30, 30))
    elif name == "bag":
        dr.arc(box(.36, .16, .64, .5), 180, 360, fill=c2, width=int(5 * sc))
        poly([(.26, .36), (.74, .36), (.8, .86), (.2, .86)], c)
    elif name == "shoe":
        poly([(.16, .62), (.44, .58), (.5, .42), (.64, .44), (.86, .66), (.86, .76), (.16, .76)], c)
        dr.rectangle(box(.16, .76, .86, .82), fill=(240, 240, 240) if rng.random() < .6 else c2,
                     outline=outline, width=ow)
    if style == "studio" and rng.random() < .3:         # something in front of the product
        px, py = cx + rng.normal(0, S * .18), cy + rng.normal(0, S * .18)
        pr = rng.uniform(8, 20)
        dr = ImageDraw.Draw(im)
        dr.ellipse([px - pr, py - pr, px + pr, py + pr], fill=_col(rng, (0, .6), (.2, .9)))
    if style == "studio" and rng.random() < .25:        # out of focus
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1.5, 3.5)))
    if style == "studio":                               # a squat or tall version of the product
        w = int(S * rng.uniform(.8, 1.2))
        im = im.resize((w, S), Image.BILINEAR)
        im = im.crop(((w - S) // 2, 0, (w - S) // 2 + S, S)) if w >= S else \
            ImageOps.pad(im, (S, S), color=tuple(int(v) for v in bg[S // 2, 0]))
    a = np.asarray(im, float)
    if style == "studio":                               # light, colour cast and sensor noise
        a = a * rng.uniform(.6, 1.25) + rng.normal(0, 14, 3)
        a = a + rng.normal(0, 5, a.shape)
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if rng.random() < .5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean(0)
    img = img.rotate(rng.normal(0, 12 if style == "studio" else 6), resample=Image.BILINEAR,
                     fillcolor=tuple(int(v) for v in edge))
    if style == "studio":                               # the camera frames a little tighter
        m = S // 8
        img = img.crop((m, m, S - m, S - m))
    return np.asarray(img.resize((32, 32), Image.LANCZOS))


def make_catalogue(n, style, seed, name):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    X = np.stack([draw_product(int(k), rng, style) for k in y])
    np.savez_compressed(HERE / name, images=X, labels=y.astype(np.int64), classes=np.array(CLASSES))
    return X, y


def make_new_studio(n=2_000, seed=66, name="catalogue_newstudio.npz"):
    """Photos from Northstar's new studio (Chapter 8): warmer, brighter lights, and a
    wider lens, so products look smaller and sit anywhere in the frame."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    out = []
    for k in y:
        a = draw_product(int(k), rng, "studio", zoom=0.75).astype(float)
        a = a * np.array([1.18, 1.02, 0.74]) * rng.uniform(1.0, 1.2) + 12   # warm light
        out.append(a.clip(0, 255).astype(np.uint8))
    np.savez_compressed(HERE / name, images=np.stack(out), labels=y.astype(np.int64),
                        classes=np.array(CLASSES))


# ----------------------------------------------------------------- shelves
def make_shelves(n=1_500, seed=63, S=64):
    """Shelf photos: three shelves of products; the mask marks empty gaps (1) to restock.
    The back wall has panels and pegboard holes; some products are close to its colour,
    some are pushed to the back (dark and short, but not a gap); photos may be soft."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, S, S, 3), np.uint8)
    M = np.zeros((n, S, S), np.uint8)
    for i in range(n):
        back = np.array(_col(rng, (0, .2), (.25, .55)), float)
        im = Image.new("RGB", (S, S), tuple(int(v) for v in back))
        mask = Image.new("L", (S, S), 0)
        dr, dm = ImageDraw.Draw(im), ImageDraw.Draw(mask)
        seam = tuple(int(v) for v in back * .8)
        for x in range(int(rng.integers(0, 16)), S, 16):      # panel seams
            dr.line([x, 0, x, S], fill=seam)
        if rng.random() < .5:                                   # pegboard holes
            for yy in range(2, S, 5):
                for xx in range(2 + (yy // 5) % 2 * 2, S, 5):
                    dr.point((xx, yy), fill=tuple(int(v) for v in back * .6))
        gap_rate = rng.uniform(.05, .35)                # some stores restock less often
        for r in range(3):
            y1 = 20 * r + 20
            dr.rectangle([0, y1, S, y1 + 2], fill=(200, 200, 205))   # the shelf edge
            x = int(rng.integers(0, 4))
            while x < S:
                w = int(rng.integers(4, 9))
                if rng.random() < gap_rate:            # an empty facing
                    dm.rectangle([x, y1 - 16, x + w - 1, y1 - 1], fill=1)
                else:
                    h = int(rng.integers(8, 16))
                    c = _col(rng, (.3, .9), (.4, 1))
                    if rng.random() < .25:                          # close to the wall
                        c = tuple(int(v) for v in back * rng.uniform(.8, 1.25) + rng.normal(0, 10, 3))
                    if rng.random() < .15:                          # pushed to the back
                        h, c = int(rng.integers(4, 8)), _shade(c, .5)
                    dr.rectangle([x, y1 - h, x + w - 2, y1 - 1], fill=c)
                    if rng.random() < .5:
                        dr.rectangle([x, y1 - h + 2, x + w - 2, y1 - h + 3], fill=(240, 240, 240))
                if rng.random() < .3:                               # a price tag
                    dr.rectangle([x + 1, y1, x + 3, y1 + 2], fill=(250, 240, 120))
                x += w
        if rng.random() < .5:
            im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.5, 1.0)))
        a = np.asarray(im, float)
        a = a * np.linspace(rng.uniform(.6, 1.1), rng.uniform(.6, 1.1), S)[None, :, None]   # uneven light
        a = a + rng.normal(0, 5, a.shape)
        X[i] = a.clip(0, 255).astype(np.uint8)
        M[i] = np.asarray(mask)
    np.savez_compressed(HERE / "shelves.npz", images=X, masks=M)
    return X, M


# ----------------------------------------------------------------- reviews
GENERIC = {1: ["great", "excellent", "good", "fantastic", "lovely"],
           -1: ["terrible", "awful", "bad", "disappointing", "poor"]}
TOPIC = {   # what is reviewed, and the words people use for it
    "the {p}": {1: ["sturdy", "comfortable", "reliable", "beautiful", "solid", "handy", "well made"],
                -1: ["broken", "flimsy", "faulty", "scratched", "useless", "badly made"]},
    "the delivery": {1: ["fast", "quick", "on time", "early"], -1: ["late", "slow", "delayed"]},
    "the price": {1: ["fair", "reasonable", "good value"], -1: ["steep", "too high", "a rip-off"]},
    "the staff": {1: ["helpful", "friendly", "polite"], -1: ["rude", "unhelpful", "dismissive"]},
    "the packaging": {1: ["neat", "secure", "tidy"], -1: ["damaged", "torn", "crushed"]},
}
STRONG, WEAK = ["really", "very", "extremely", "so"], ["a bit", "slightly", "a little", "somewhat"]
NO_MOD = {"on time", "early", "too high", "a rip-off", "well made", "badly made", "good value"}


ABSOLUTE = {"excellent", "fantastic", "great", "awful", "terrible"}


def clause(rng, product, topic):
    """One clause about one topic, and its true sentiment score."""
    pol = 1 if rng.random() < .5 else -1
    word = rng.choice(TOPIC[topic][pol] + GENERIC[pol])
    val, mod = 1.0, ""
    neg = rng.random() < .3
    u = rng.random()
    if word not in NO_MOD:
        if neg:
            if pol > 0 and u < .35:                     # "not very helpful"
                mod = rng.choice(["very", "really"]) + " "
        elif u < .25:
            mod = rng.choice(["really", "absolutely"] if word in ABSOLUTE else STRONG) + " "
            val = 1.6
        elif u < .4 and pol < 0 and word not in ABSOLUTE:   # "a bit flimsy"
            mod, val = rng.choice(WEAK) + " ", .5
    if neg:                                            # negation flips, and softens, the word
        verb = rng.choice(["is not", "was not", "isn't", "wasn't"])
        score = -pol * (.4 if mod else .7)             # "not very good" is only mildly bad
    else:
        verb = rng.choice(["is", "was", "seemed", "felt"]) if "{p}" in topic else rng.choice(["is", "was"])
        score = pol * val
    return f"{topic.format(p=product)} {verb} {mod}{word}", score


def review(rng, with_score=False):
    """One review: product, text and stars (and, if asked, the true sentiment
    score the stars were drawn from; Chapter 14 uses it to find the best
    accuracy any model could reach)."""
    product = rng.choice(CLASSES)
    k = rng.choice([1, 2, 2, 3])
    topics = rng.choice(list(TOPIC), size=k, replace=False)
    parts = [clause(rng, product, str(t)) for t in topics]
    if k >= 2 and rng.random() < .5:                   # "X but Y": the part after "but" counts more
        text = ", ".join(t for t, _ in parts[:-1]) + " but " + parts[-1][0]
        score = sum(v for _, v in parts[:-1]) * .5 + parts[-1][1] * 1.5
    else:
        text = " and ".join(t for t, _ in parts)
        score = sum(v for _, v in parts)
    if rng.random() < .06:                             # sarcasm: a happy word, an unhappy fact
        text = rng.choice(["oh great, ", "perfect, just perfect: ", "lovely, "]) + \
            rng.choice(["it broke on day one", "it arrived in pieces", "the handle fell off"])
        score = -2.0
    text = text[0].upper() + text[1:] + rng.choice([".", "!", ".", "..."])
    stars = int(np.clip(np.round(3 + 1.1 * score + rng.normal(0, .45)), 1, 5))
    return (product, text, stars, score) if with_score else (product, text, stars)


def review_scores(n=40_000, seed=64):
    """The true sentiment score behind each review in reviews.csv, in order."""
    rng = np.random.default_rng(seed)
    return np.array([review(rng, with_score=True)[3] for _ in range(n)])


def make_reviews(n=40_000, seed=64):
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = [review(rng) for _ in range(n)]
    df = pd.DataFrame(rows, columns=["product", "text", "stars"])
    df.insert(0, "review_id", np.arange(1, n + 1))
    df.to_csv(HERE / "reviews.csv", index=False)
    return df


# ----------------------------------------------------------------- fridges
def make_fridges(n_fridges=120, days=60, seed=65):
    """Store fridges every 10 minutes. Some develop a fault: the compressor works a little
    harder and the temperature wanders more, for 1 to 5 days, then the fridge fails; a
    quarter of faults give only hours of warning. Harmless events look similar: a door left
    ajar for a few hours, and hot days when a store's air conditioning struggles.
    'fails_24h' = 1 in the 24 hours before a failure."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    T = days * 144
    t = np.arange(T)
    frames = []
    hot = {s: rng.random(days) < .12 for s in range(1, n_fridges // 4 + 1)}   # store hot days
    for f in range(n_fridges):
        store = f // 4 + 1
        set_point = rng.uniform(2.5, 4.5)
        hour = (t % 144) / 6
        traffic = np.clip(np.sin((hour - 7) / 14 * np.pi), 0, None) * rng.uniform(1, 3)
        door = rng.poisson(traffic)
        fail = np.zeros(T, bool)
        decay = np.zeros(T)
        if rng.random() < .55:                          # this fridge will fail, once or twice
            for _ in range(rng.integers(1, 3)):
                end = int(rng.integers(144 * 8, T - 10))
                span = int(rng.integers(144, 144 * 5)) if rng.random() < .75 \
                    else int(rng.integers(18, 72))      # 1-5 days of decline, or only hours
                start = end - span
                decay[start:end] = np.maximum(decay[start:end], np.linspace(0, 1, span) ** 2)
                fail[end:min(T, end + 36)] = True       # 6 hours down, then repaired
        nuisance = np.zeros(T)
        for _ in range(rng.poisson(3)):                 # a door left ajar for 2-8 hours
            a = int(rng.integers(0, T - 48))
            nuisance[a:a + int(rng.integers(12, 48))] = rng.uniform(.5, 1)
        heat = np.repeat(hot[store], 144) * rng.uniform(.5, 1)
        compressor = np.clip(.35 + .05 * door + .25 * decay + .25 * nuisance + .15 * heat
                             + rng.normal(0, .07, T), 0, 1)
        temp = (set_point + .25 * door + 1.4 * decay * (1 + np.sin(t / 3)) + 1.5 * nuisance
                + .6 * heat + rng.normal(0, .35, T))
        temp = np.where(fail, temp + 6 + rng.normal(0, 1, T), temp)
        compressor = np.where(fail, 0.0, compressor)
        idx = np.flatnonzero(np.diff(fail.astype(int)) == 1) + 1
        soon = np.zeros(T, bool)
        for e in idx:
            soon[max(0, e - 144):e] = True
        frames.append(pd.DataFrame({
            "fridge": f + 1, "store": store, "step": t,
            "time": pd.Timestamp("2026-07-01") + pd.to_timedelta(t * 10, unit="min"),
            "temp_c": temp.round(2), "door_opens": door, "compressor": compressor.round(3),
            "failed": fail.astype(int), "fails_24h": soon.astype(int)}))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(HERE / "fridges.csv.gz", index=False)
    return df


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["dockets", "catalogue", "newstudio", "fresh", "final", "supplier", "shelves", "reviews", "fridges"]
    if "dockets" in which:
        make_dockets()
    if "catalogue" in which:
        make_catalogue(12_000, "studio", 61, "catalogue.npz")
    if "newstudio" in which:
        make_new_studio()
    if "fresh" in which:
        make_catalogue(4_000, "studio", 67, "catalogue_fresh.npz")
    if "final" in which:
        make_new_studio(1_000, seed=1919, name="catalogue_newstudio_final.npz")
    if "supplier" in which:
        make_catalogue(24_000, "supplier", 62, "supplier.npz")
    if "shelves" in which:
        make_shelves()
    if "reviews" in which:
        make_reviews()
    if "fridges" in which:
        make_fridges()
