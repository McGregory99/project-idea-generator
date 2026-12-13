"""m_plantas - all the vegetation (prefix veg_). Follows build/DISENO.md.

* Palms: pygmy date palms (Phoenix roebelenii, photos 03/13/20/26): slender tapered multi-trunks with the
  knobbly leaf-base pattern (shared leaf texture), crowns of 15-20 arching pinnate fronds with individual
  geometry leaflets, a few dead hanging fronds. Two tall neighbour date palms.
* Cycas revoluta rosettes (photos 03/16/26): stiff glossy dark fronds, woolly crown, scaly stump.
* Ponytail palm (Beaucarnea, photo 20) against the street wall by the steps.
* Lemon tree, neighbour trees, shrubs (oleander, hibiscus, pittosporum, jasmine), bougainvillea draped over
  the west wall top and the street wall, aloes and small succulents in the picon beds, potted plants on the
  porch (sansevieria, geranium, aloe, echeveria), grass tufts along the lawn edge, a fern.
* Warm string lights spiralling up the palm by the steps (emissive bulbs, kind 'bake'; tarde + noche).

Foliage masses are alpha cards that sample ONE shared RGBA texture build/tex/hojas.png (4x4 cells of 512 px,
painted procedurally below with numpy/PIL, regenerated only when TEX_VER changes); trunks also sample their
bark from it. Every veg mesh carries point attributes 'wind' (0 at the ground -> 1 at frond tips / outer
leaves), 'tex' (1 = colour from hojas.png) and a colour attribute 'vc' (albedo of untextured vertices).
Everything is authored in WEB coordinates (x east, y up, z south)."""
import math
import os
import random

import bpy
import numpy as np

import lib
from lib import PI, material

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, 'tex', 'hojas.png')
TEX_VER = 'veg-tex-3'
TS = 2048                     # texture size
CS = 512                      # cell size
RNG = random.Random(5150)


def rr(a, b):
    return RNG.uniform(a, b)


# cells of hojas.png (column, row from the top)
CELL = {'bark_palm': (0, 0), 'bark_cycas': (1, 0), 'bark_grey': (2, 0), 'grass': (3, 0),
        'olea': (0, 1), 'hibisco': (1, 1), 'buganvilla': (2, 1), 'limon': (3, 1),
        'ficus': (0, 2), 'pitos': (1, 2), 'helecho': (2, 2), 'jazmin': (3, 2),
        'geranio': (0, 3), 'panicula': (1, 3), 'olea_flor': (2, 3), 'buganvilla2': (3, 3)}


def cell_uv(name, inset=3.0):
    """(u0, v0, u1, v1) of a cell in Blender UV space (v up), inset by `inset` texels."""
    c, r = CELL[name]
    m = inset / TS
    return (c / 4 + m, 1 - (r + 1) / 4 + m, (c + 1) / 4 - m, 1 - r / 4 - m)


# ================================================================================================
# the shared leaf texture (numpy + PIL)
# ================================================================================================
def _hex(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64)


def _pnoise(n, beta, rnd, ax=1.0, ay=1.0):
    """periodic (tileable) 1/f^beta noise, zero mean unit std. ax/ay > 1 squash features along that axis."""
    w = rnd.standard_normal((n, n))
    F = np.fft.fft2(w)
    fy = np.fft.fftfreq(n)[:, None] * ay
    fx = np.fft.fftfreq(n)[None, :] * ax
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    F *= f ** (-beta)
    F[0, 0] = 0
    r = np.real(np.fft.ifft2(F))
    return (r - r.mean()) / (r.std() + 1e-9)


def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _lerp(a, b, t):
    t = np.asarray(t)[..., None] if np.ndim(t) else t
    return a + (b - a) * t


def _bark_scales(n, rnd, nc, nr, aspect, c_scale, c_light, c_crev, c_fib, knob=0.82, fib=0.5, tone=0.12):
    """tileable trunk bark: staggered lattice of leaf-base scales (knobs lit from above), dark crevices
    and fibre. Rows of the image are up the trunk (row 0 = top)."""
    y, x = np.mgrid[0:n, 0:n] / n
    rv = y * nr
    row = np.floor(rv)
    cu = x * nc + 0.5 * (row % 2)
    col_ = np.floor(cu) % nc
    fu = (cu % 1.0) - 0.5
    fv = (rv % 1.0) - 0.5
    # per-scale random tone (hash of row/col)
    hsh = np.sin(row * 12.9898 + col_ * 78.233) * 43758.5453
    hsh = hsh - np.floor(hsh)
    wob = 0.06 * _pnoise(n, 2.0, rnd)
    d = np.abs(fu) * 2 * aspect + np.abs(fv + 0.08 * fu * fu) * 2 + wob
    inside = _smooth(knob + 0.12, knob - 0.08, d)
    # knob shading: top (fv < 0) lighter, lower lip darker + cast shadow under the lip
    sh = 0.55 + 0.75 * (-fv) + 0.25 * (1 - d)
    shadow = _smooth(0.25, 0.48, fv) * 0.45
    fine = _pnoise(n, 1.1, rnd, ax=1.0, ay=3.0)
    fibre = _pnoise(n, 1.4, rnd, ax=6.0, ay=1.0)          # vertical streaks
    base = _lerp(c_scale, c_light, np.clip(sh * 0.6 + 0.15 * fine, 0, 1))
    base = base * (1 + tone * (hsh[..., None] - 0.5) * 2)
    crev = _lerp(c_crev, c_fib, np.clip(0.5 + 0.35 * fibre, 0, 1) * fib)
    out = _lerp(crev, base, inside)
    out = out * (1 - shadow[..., None] * inside[..., None] * 0.0) * (1 - 0.25 * shadow[..., None] * (1 - inside[..., None]))
    out = out * (1 + 0.06 * fine[..., None])
    return np.clip(out, 0, 255)


def _bark_grey(n, rnd):
    """grey bark (lemon / beaucarnea / trees): elephant-skin plates with dark cracks, lenticels."""
    a = _pnoise(n, 1.6, rnd, ax=1.0, ay=1.6)
    b = _pnoise(n, 1.9, rnd)
    ridge = 1 - np.abs(a)
    cracks = _smooth(0.86, 0.97, ridge)
    fine = _pnoise(n, 0.9, rnd)
    c0, c1, ck = _hex('#6f6a60'), _hex('#a29d90'), _hex('#3b3731')
    base = _lerp(c0, c1, np.clip(0.55 + 0.22 * b + 0.08 * fine, 0, 1))
    out = _lerp(base, ck, cracks * 0.85)
    # small horizontal lenticels
    len_ = _pnoise(n, 0.6, rnd, ax=0.25, ay=4.0)
    out = _lerp(out, _hex('#c4bfb2'), _smooth(2.3, 2.9, len_) * 0.5)
    return np.clip(out, 0, 255)


class Painter:
    """vector painting of leaves / twigs / flowers on a 2x supersampled cell (PIL)."""

    def __init__(self, rnd, ss=2):
        from PIL import Image, ImageDraw
        self.S = CS * ss
        self.ss = ss
        self.img = Image.new('RGBA', (self.S, self.S), (0, 0, 0, 0))
        self.dr = ImageDraw.Draw(self.img)
        self.rnd = rnd

    # leaf outline half-width profiles (t along the blade 0..1)
    @staticmethod
    def prof(kind, t):
        if kind == 'lanza':
            return np.sin(PI * t) ** 0.8 * (1 - 0.25 * t)
        if kind == 'oval':
            return np.sin(PI * np.clip(t, 0, 1) ** 0.72) ** 0.85
        if kind == 'elip':
            return np.sin(PI * t) ** 0.8
        if kind == 'corazon':
            return np.sin(PI * np.clip(t, 0, 1) ** 0.62) ** 0.7
        if kind == 'redonda':
            return np.sin(PI * np.clip(t, 0, 1) ** 0.55) ** 0.65
        if kind == 'hoja_hierba':
            return (1 - t) ** 0.9
        if kind == 'petalo':
            return np.sin(PI * np.clip(t, 0, 1) ** 0.6) ** 0.6
        return np.sin(PI * t)

    def leaf(self, x, y, ang, L, W, kind, c_lit, c_shd, rib=None, bend=0.0, serr=0.0, n=16):
        """leaf with its base at (x, y) (cell px, y down), pointing at `ang` (radians, 0 = +x, ccw up)."""
        t = np.linspace(0, 1, n)
        hw = self.prof(kind, t) * W / 2
        if serr > 0:
            hw = hw * (1 + serr * (np.arange(n) % 2))
        xs = t * L
        off = bend * L * t * t
        ca, sa = math.cos(ang), math.sin(ang)

        def tr(px, py):
            return [(x + ca * u - sa * v, y - (sa * u + ca * v)) for u, v in zip(px, py)]
        up = tr(xs, off + hw)
        mid = tr(xs, off)
        lo = tr(xs, off - hw)
        self.dr.polygon(up + mid[::-1], fill=tuple(int(c) for c in c_lit) + (255,))
        self.dr.polygon(mid + lo[::-1], fill=tuple(int(c) for c in c_shd) + (255,))
        if rib is not None and L > 10:
            self.dr.line(mid[:-2], fill=tuple(int(c) for c in rib) + (255,), width=max(1, int(W * 0.07)))

    def stem(self, pts, w0, w1, col):
        n = len(pts)
        for i in range(n - 1):
            w = w0 + (w1 - w0) * i / max(1, n - 2)
            self.dr.line([tuple(pts[i]), tuple(pts[i + 1])], fill=tuple(int(c) for c in col) + (255,),
                         width=max(1, int(w)))
            r = w / 2
            self.dr.ellipse([pts[i + 1][0] - r, pts[i + 1][1] - r, pts[i + 1][0] + r, pts[i + 1][1] + r],
                            fill=tuple(int(c) for c in col) + (255,))

    def disc(self, x, y, r, col):
        self.dr.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(c) for c in col) + (255,))

    def result(self):
        from PIL import Image
        return self.img.resize((CS, CS), Image.LANCZOS)


def _vary(c, rnd, v=0.12, warm=0.0):
    f = 1 + rnd.uniform(-v, v)
    c = np.asarray(c, np.float64) * f
    if warm:
        c = c + np.array([1.0, 0.8, -0.6]) * warm * rnd.uniform(0, 1) * 40
    return np.clip(c, 0, 255)


def _twigs(P, rnd, n_side, spread=0.5, top=0.1, curl=0.0):
    """main twig from the bottom centre up + side twigs; returns [(pts (k,2), width0, width1, depth)]."""
    S = P.S
    out = []
    x0 = S * (0.5 + rnd.uniform(-0.04, 0.04))
    x1 = S * (0.5 + rnd.uniform(-0.12, 0.12))
    cx = S * (0.5 + rnd.uniform(-0.15, 0.15))
    t = np.linspace(0, 1, 14)[:, None]
    p0, pc, p1 = np.array([x0, S * 0.995]), np.array([cx, S * 0.5]), np.array([x1, S * top])
    main = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * pc + t * t * p1
    out.append((main, S * 0.022, S * 0.006, 0.0))
    for k in range(n_side):
        u = 0.18 + 0.62 * (k + rnd.uniform(0.1, 0.9)) / n_side
        i = int(u * 13)
        base = main[i]
        d = main[min(13, i + 1)] - main[max(0, i - 1)]
        a = math.atan2(-d[1], d[0])
        side = 1 if k % 2 == 0 else -1
        a2 = a + side * rnd.uniform(0.45, 0.95) * spread * 2
        L = S * rnd.uniform(0.28, 0.42) * (1.1 - 0.5 * u)
        tt = np.linspace(0, 1, 9)[:, None]
        dirv = np.array([math.cos(a2), -math.sin(a2)])
        perp = np.array([dirv[1], -dirv[0]])
        bend = side * rnd.uniform(-0.15, 0.25) * L + curl * L
        pts = base + dirv * tt * L + perp * (tt * tt) * bend * 0.5
        out.append((pts, S * 0.012, S * 0.004, rnd.uniform(0, 1)))
    return out


def _paint_foliage(rnd, kind, L, W, c_lit, c_shd, c_rib, twig_col, n_side=4, per=7, bend=0.15, serr=0.0,
                   ang=(0.55, 1.15), flowers=None, n_flowers=0, top=0.1, extra=None):
    P = Painter(rnd)
    S = P.S
    tw = _twigs(P, rnd, n_side, top=top)
    leaves = []
    for (pts, w0, w1, depth) in tw:
        k = len(pts)
        seg = np.diff(pts, axis=0)
        cum = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        tot = cum[-1]
        nl = max(3, int(per * tot / (S * 0.35)))
        for j in range(nl):
            u = (j + 0.5 + rnd.uniform(-0.3, 0.3)) / nl
            s = u * tot
            i = min(k - 2, int(np.searchsorted(cum, s)) - 1)
            i = max(0, i)
            f = (s - cum[i]) / max(1e-6, cum[i + 1] - cum[i])
            p = pts[i] + (pts[i + 1] - pts[i]) * f
            d = pts[i + 1] - pts[i]
            a = math.atan2(-d[1], d[0])
            side = 1 if j % 2 == 0 else -1
            la = a + side * rnd.uniform(*ang) * (1.0 - 0.5 * u)
            ll = L * S * (0.65 + 0.5 * math.sin(PI * min(1, u * 1.1))) * rnd.uniform(0.85, 1.15)
            leaves.append((rnd.uniform(0, 1) * 0.7 + depth * 0.3, p, la, ll, side))
        # terminal leaves
        d = pts[-1] - pts[-2]
        a = math.atan2(-d[1], d[0])
        for da in (-0.35, 0.0, 0.35):
            leaves.append((rnd.uniform(0.5, 1.0), pts[-1], a + da + rnd.uniform(-0.15, 0.15),
                           L * S * rnd.uniform(0.7, 0.95), 1))
    for (pts, w0, w1, depth) in tw:
        P.stem(pts, w0, w1, twig_col)
    leaves.sort(key=lambda q: q[0])
    for (dep, p, la, ll, side) in leaves:
        sh = 0.62 + 0.45 * dep
        lit = _vary(np.asarray(c_lit) * sh, rnd, 0.08, warm=0.25)
        shd = _vary(np.asarray(c_shd) * sh, rnd, 0.08)
        rib = np.asarray(c_rib) * sh
        P.leaf(p[0], p[1], la, ll, ll * W / L, kind, lit, shd, rib=rib, bend=side * bend * rnd.uniform(0.3, 1.2),
               serr=serr)
    if flowers:
        for i in range(n_flowers):
            pts = tw[rnd.randrange(len(tw))][0]
            j = rnd.randrange(len(pts) // 2, len(pts))
            p = pts[j] + np.array([rnd.uniform(-1, 1), rnd.uniform(-1, 1)]) * S * 0.06
            flowers(P, p[0], p[1], rnd)
    if extra:
        extra(P, rnd)
    return P.result()


def _fl_hibiscus(P, x, y, rnd):
    S = P.S
    r = S * rnd.uniform(0.07, 0.095)
    a0 = rnd.uniform(0, 6.3)
    red = np.array([206, 32, 40]) * rnd.uniform(0.9, 1.08)
    for k in range(5):
        a = a0 + k * 2 * PI / 5
        P.leaf(x, y, a, r, r * 0.95, 'petalo', np.clip(red * 1.12, 0, 255), red * 0.82, rib=red * 0.7)
    P.disc(x, y, r * 0.22, (120, 10, 25))
    a = a0 + 0.6
    P.stem([(x, y), (x + math.cos(a) * r * 0.9, y - math.sin(a) * r * 0.9)], S * 0.007, S * 0.005, (235, 205, 80))


def _fl_jasmine(P, x, y, rnd):
    S = P.S
    for c in range(rnd.randint(3, 6)):
        cx, cy = x + rnd.uniform(-1, 1) * S * 0.035, y + rnd.uniform(-1, 1) * S * 0.035
        r = S * rnd.uniform(0.018, 0.026)
        a0 = rnd.uniform(0, 6.3)
        for k in range(5):
            P.leaf(cx, cy, a0 + k * 2 * PI / 5, r, r * 0.7, 'petalo', (244, 241, 232), (214, 210, 198))
        P.disc(cx, cy, r * 0.2, (230, 205, 120))


def _fl_oleander(P, x, y, rnd):
    S = P.S
    pink = np.array([226, 120, 158]) * rnd.uniform(0.92, 1.05)
    for c in range(rnd.randint(3, 5)):
        cx, cy = x + rnd.uniform(-1, 1) * S * 0.04, y + rnd.uniform(-1, 1) * S * 0.04
        r = S * rnd.uniform(0.028, 0.036)
        a0 = rnd.uniform(0, 6.3)
        for k in range(5):
            P.leaf(cx, cy, a0 + k * 2 * PI / 5, r, r * 0.75, 'petalo', np.clip(pink * 1.08, 0, 255), pink * 0.85)
        P.disc(cx, cy, r * 0.18, (190, 70, 110))


def _fl_geranium(P, x, y, rnd):
    S = P.S
    red = np.array([214, 36, 44]) * rnd.uniform(0.92, 1.06)
    R = S * rnd.uniform(0.06, 0.08)
    for c in range(14):
        a = rnd.uniform(0, 6.3)
        rr_ = R * math.sqrt(rnd.uniform(0, 1))
        cx, cy = x + math.cos(a) * rr_, y + math.sin(a) * rr_
        r = S * rnd.uniform(0.018, 0.024)
        a0 = rnd.uniform(0, 6.3)
        sh = rnd.uniform(0.8, 1.1)
        for k in range(5):
            P.leaf(cx, cy, a0 + k * 2 * PI / 5, r, r * 0.9, 'petalo', np.clip(red * sh * 1.1, 0, 255), red * sh * 0.85)


def _fl_bracts(P, x, y, rnd, base=(194, 31, 120)):
    S = P.S
    mag = np.array(base) * rnd.uniform(0.85, 1.1)
    for c in range(rnd.randint(4, 8)):
        cx, cy = x + rnd.uniform(-1, 1) * S * 0.07, y + rnd.uniform(-1, 1) * S * 0.07
        r = S * rnd.uniform(0.028, 0.04)
        a0 = rnd.uniform(0, 6.3)
        sh = rnd.uniform(0.75, 1.12)
        for k in range(3):
            P.leaf(cx, cy, a0 + k * 2 * PI / 3, r, r * 1.05, 'corazon', np.clip(mag * sh * 1.15, 0, 255),
                   mag * sh * 0.8, rib=mag * sh * 0.65)
        P.disc(cx, cy, r * 0.12, (240, 235, 215))


def _paint_grass(rnd):
    P = Painter(rnd)
    S = P.S
    blades = []
    for i in range(95):
        x0 = S * (0.5 + rnd.gauss(0, 0.16))
        h = S * rnd.uniform(0.35, 0.97)
        lean = rnd.gauss(0, 0.28)
        w = S * rnd.uniform(0.012, 0.022)
        dry = rnd.random() < 0.12
        blades.append((rnd.random(), x0, h, lean, w, dry))
    blades.sort()
    for (dep, x0, h, lean, w, dry) in blades:
        t = np.linspace(0, 1, 10)
        xs = x0 + lean * h * t ** 1.6
        ys = S - h * t + h * 0.12 * (lean ** 2) * t ** 2
        hw = w * (1 - t) ** 0.8 / 2 + 0.6
        sh = 0.6 + 0.5 * dep
        cb = np.array([52, 84, 30]) * sh
        ct = (np.array([176, 160, 96]) if dry else np.array([128, 168, 72])) * sh
        L = list(zip(xs - hw, ys))
        R = list(zip(xs + hw, ys))
        for k in range(9):
            c = cb + (ct - cb) * (k / 8)
            poly = [L[k], L[k + 1], R[k + 1], R[k]]
            P.dr.polygon(poly, fill=tuple(int(v) for v in np.clip(c, 0, 255)) + (255,))
    return P.result()


def _paint_fern(rnd):
    P = Painter(rnd)
    S = P.S
    t = np.linspace(0, 1, 30)[:, None]
    p0, pc, p1 = np.array([S * 0.5, S]), np.array([S * 0.42, S * 0.5]), np.array([S * 0.58, S * 0.04])
    rach = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * pc + t * t * p1
    P.stem(rach, S * 0.012, S * 0.004, (70, 88, 40))
    for i in range(3, 29):
        u = i / 29
        p = rach[i]
        d = rach[i + 1] - rach[i - 1]
        a = math.atan2(-d[1], d[0])
        L = S * 0.27 * math.sin(PI * min(1, 0.15 + u * 0.95)) ** 0.7 * (1.05 - 0.3 * u)
        for side in (1, -1):
            pa = a + side * 1.15
            # pinna: lobed -> small oblong leaflets along a mini-rachis
            n = max(3, int(L / (S * 0.018)))
            for j in range(n):
                v = (j + 0.5) / n
                q = (p[0] + math.cos(pa) * L * v, p[1] - math.sin(pa) * L * v)
                ll = L * 0.32 * (1 - 0.7 * v)
                c = np.array([96, 140, 52]) * rnd.uniform(0.85, 1.1)
                P.leaf(q[0], q[1], pa + side * 0.9, ll, ll * 0.55, 'redonda', c * 1.05, c * 0.8)
                P.leaf(q[0], q[1], pa - side * 0.35, ll * 0.7, ll * 0.45, 'redonda', c * 1.0, c * 0.78)
    return P.result()


def _paint_panicle(rnd):
    """Beaucarnea flower panicle: a tan feathery plume of tiny florets."""
    P = Painter(rnd)
    S = P.S
    t = np.linspace(0, 1, 20)[:, None]
    p0, pc, p1 = np.array([S * 0.5, S]), np.array([S * 0.47, S * 0.5]), np.array([S * 0.53, S * 0.05])
    ax = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * pc + t * t * p1
    P.stem(ax, S * 0.012, S * 0.004, (150, 120, 80))
    for i in range(2, 19):
        u = i / 19
        L = S * 0.42 * math.sin(PI * min(1.0, 0.25 + u * 0.8)) * (1.1 - 0.6 * u)
        for side in (1, -1):
            a = PI / 2 + side * rnd.uniform(0.6, 1.1)
            pts = [ax[i] + np.array([math.cos(a), -math.sin(a)]) * L * v + np.array([0, -1]) * L * 0.25 * v * v
                   for v in np.linspace(0, 1, 6)]
            P.stem(pts, S * 0.005, S * 0.002, (160, 130, 90))
            for pnt in pts[1:]:
                for _ in range(9):
                    q = pnt + np.array([rnd.gauss(0, 1), rnd.gauss(0, 1)]) * S * 0.025
                    c = np.array([200, 168, 118]) * rnd.uniform(0.7, 1.12)
                    P.disc(q[0], q[1], S * rnd.uniform(0.005, 0.009), np.clip(c, 0, 255))
    return P.result()


def make_texture(path=TEX):
    """paint hojas.png (2048^2 RGBA, 4x4 cells). Deterministic."""
    from PIL import Image, ImageFilter, PngImagePlugin
    rs = np.random.default_rng(31)
    rnd = random.Random(31)
    atlas = np.zeros((TS, TS, 4), np.float64)

    def put(name, rgba):
        c, r = CELL[name]
        atlas[r * CS:(r + 1) * CS, c * CS:(c + 1) * CS] = rgba

    def opaque(rgb):
        return np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255.0)], 2)
    put('bark_palm', opaque(_bark_scales(CS, rs, 9, 4, 0.95, _hex('#776d60'), _hex('#aaa192'), _hex('#2a241f'),
                                         _hex('#6e5a44'), knob=0.86, fib=0.6)))
    put('bark_cycas', opaque(_bark_scales(CS, rs, 11, 6, 0.75, _hex('#5d4c38'), _hex('#93805f'), _hex('#241b14'),
                                          _hex('#9a8460'), knob=0.9, fib=0.8, tone=0.16)))
    put('bark_grey', opaque(_bark_grey(CS, rs)))

    def arr(im):
        return np.asarray(im, np.float64)
    put('grass', arr(_paint_grass(rnd)))
    G = lambda h: _hex(h)
    put('olea', arr(_paint_foliage(rnd, 'lanza', 0.26, 0.042, G('#4f6e36'), G('#36522a'), G('#7d9460'),
                                   (88, 80, 60), n_side=5, per=9, bend=0.08, ang=(0.45, 0.9))))
    put('hibisco', arr(_paint_foliage(rnd, 'oval', 0.13, 0.085, G('#3f6a2a'), G('#2c4d20'), G('#5c8040'),
                                      (80, 70, 50), n_side=5, per=8, bend=0.1, serr=0.06,
                                      flowers=_fl_hibiscus, n_flowers=4)))
    put('buganvilla', arr(_paint_foliage(rnd, 'corazon', 0.085, 0.06, G('#4b7a30'), G('#33561f'),
                                         G('#5f8a44'), (96, 80, 58), n_side=5, per=9, bend=0.05,
                                         flowers=lambda P, x, y, r: _fl_bracts(P, x, y, r), n_flowers=11)))
    put('limon', arr(_paint_foliage(rnd, 'elip', 0.15, 0.07, G('#3d6328'), G('#27451b'), G('#5a7c40'),
                                    (90, 84, 70), n_side=5, per=8, bend=0.12)))
    put('ficus', arr(_paint_foliage(rnd, 'elip', 0.1, 0.05, G('#4a7034'), G('#34522a'), G('#628246'),
                                    (96, 88, 72), n_side=6, per=11, bend=0.08)))
    put('pitos', arr(_paint_foliage(rnd, 'redonda', 0.1, 0.055, G('#5a8040'), G('#3d5e2b'), G('#6f9050'),
                                    (92, 84, 64), n_side=6, per=10, bend=0.06)))
    put('helecho', arr(_paint_fern(rnd)))
    put('jazmin', arr(_paint_foliage(rnd, 'elip', 0.075, 0.034, G('#3e6a2c'), G('#2a4c1e'), G('#557a3c'),
                                     (84, 76, 56), n_side=6, per=11, bend=0.1,
                                     flowers=_fl_jasmine, n_flowers=9)))
    put('geranio', arr(_paint_foliage(rnd, 'redonda', 0.1, 0.1, G('#4c7a34'), G('#365a26'), G('#6c9450'),
                                      (90, 110, 60), n_side=4, per=6, bend=0.0,
                                      flowers=_fl_geranium, n_flowers=4)))
    put('panicula', arr(_paint_panicle(rnd)))
    put('olea_flor', arr(_paint_foliage(rnd, 'lanza', 0.26, 0.042, G('#4f6e36'), G('#36522a'), G('#7d9460'),
                                        (88, 80, 60), n_side=5, per=9, bend=0.08, ang=(0.45, 0.9),
                                        flowers=_fl_oleander, n_flowers=6)))
    put('buganvilla2', arr(_paint_foliage(rnd, 'corazon', 0.08, 0.058, G('#4b7a30'), G('#33561f'),
                                          G('#5f8a44'), (96, 80, 58), n_side=6, per=8, bend=0.05,
                                          flowers=lambda P, x, y, r: _fl_bracts(P, x, y, r, (210, 40, 140)),
                                          n_flowers=16)))
    # edge padding: transparent texels take the colour of nearby leaves (no dark fringes when filtered)
    a = atlas[..., 3] / 255.0
    rgb = atlas[..., :3]
    # PIL resizes RGBA premultiplied -> rgb is already straight colour on the anti-aliased edges
    fill = rgb.copy()
    got = a >= 0.5
    for rad in (2, 6, 18, 50):
        pm = Image.fromarray(np.clip(rgb * a[..., None], 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rad))
        am = Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(rad))
        pm = np.asarray(pm, np.float64)
        am = np.asarray(am, np.float64) / 255.0
        est = pm / np.maximum(am, 1e-3)[..., None]
        need = (~got) & (am > 0.01)
        fill[need] = est[need]
        got = got | need
    fill[~got] = (60, 85, 40)
    out = np.concatenate([np.clip(fill, 0, 255), atlas[..., 3:4]], 2).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text('veg_ver', TEX_VER)
    Image.fromarray(out, 'RGBA').save(path, pnginfo=info, optimize=False)
    return path


def ensure_texture():
    try:
        from PIL import Image
        if os.path.exists(TEX):
            im = Image.open(TEX)
            if im.info.get('veg_ver') == TEX_VER and im.size == (TS, TS):
                return TEX
    except Exception:
        pass
    return make_texture(TEX)


# ================================================================================================
# geometry accumulator (numpy chunks -> one mesh with attributes)
# ================================================================================================
def nrm(v):
    v = np.asarray(v, np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


UP = np.array([0.0, 1.0, 0.0])


class Acc:
    """collects vertices (web coords) + faces with per-loop UVs, per-vertex wind/tex/colour."""

    def __init__(self):
        self.P, self.W, self.T, self.C = [], [], [], []
        self.faces, self.uvs, self.mi, self.sm = [], [], [], []
        self.n = 0

    def add(self, P, F, W, T=0.0, C=(0.3, 0.4, 0.2), UV=None, mi=0, smooth=False):
        """P (k,3) web; F list/array of faces (local indices); W (k,) or scalar; C (k,3) or (3,) linear;
        UV: None or array (nfaces, nverts, 2) / list per face."""
        P = np.asarray(P, np.float64).reshape(-1, 3)
        k = len(P)
        W = np.broadcast_to(np.asarray(W, np.float64), (k,))
        T = np.broadcast_to(np.asarray(T, np.float64), (k,))
        C = np.broadcast_to(np.asarray(C, np.float64), (k, 3))
        self.P.append(P)
        self.W.append(np.clip(W, 0, 1))
        self.T.append(T)
        self.C.append(C)
        F = np.asarray(F) if not isinstance(F, list) else F
        if isinstance(F, np.ndarray):
            fl = (F + self.n).tolist()
        else:
            fl = [[i + self.n for i in f] for f in F]
        self.faces.extend(fl)
        if UV is None:
            for f in fl:
                self.uvs.append(np.zeros((len(f), 2)))
        else:
            for u in UV:
                self.uvs.append(np.asarray(u, np.float64))
        self.mi.extend([mi] * len(fl))
        self.sm.extend([smooth] * len(fl))
        base = self.n
        self.n += k
        return base

    def obj(self, name, mats, kind='veg', wind=0.5):
        if not self.n:
            return None
        P = np.concatenate(self.P)
        B = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
        me = bpy.data.meshes.new(name)
        me.from_pydata(B.tolist(), [], self.faces)
        uv = me.uv_layers.new(name='UVMap')
        uv.data.foreach_set('uv', np.concatenate(self.uvs).astype(np.float32).ravel())
        me.polygons.foreach_set('material_index', np.array(self.mi, np.int32))
        me.polygons.foreach_set('use_smooth', np.array(self.sm, bool))
        for nm, arr in (('wind', np.concatenate(self.W)), ('tex', np.concatenate(self.T))):
            a = me.attributes.new(nm, 'FLOAT', 'POINT')
            a.data.foreach_set('value', arr.astype(np.float32))
        C = np.concatenate(self.C)
        ca = me.color_attributes.new('vc', 'FLOAT_COLOR', 'POINT')
        ca.data.foreach_set('color', np.concatenate([C, np.ones((len(C), 1))], 1).astype(np.float32).ravel())
        for m in mats:
            me.materials.append(m)
        me.update()
        ob = bpy.data.objects.new(name, me)
        lib.link(ob)
        lib.tag(ob, kind, 'base', 1.0, wind=wind)
        return ob


def lin(h):
    return np.array(lib.col(h)[:3])


# ================================================================================================
# scene knowledge: ground levels + obstacles (other modules' solids, web AABBs x0,x1,y0,y1,z0,z1)
# ================================================================================================
GY = {'patio': 0.048, 'lawn': 0.026, 'picon': 0.038, 'tierra': 0.032}
LAWN = []
HOLES = [(1.45, 17.75, 0.62), (1.9, 15.2, 0.72), (-4.95, 18.05, 0.58)]
PICON = [(-6.45, -6.8, -4.25, 5.6), (-6.45, 5.6, -5.8, 19.45), (5.75, -6.8, 6.45, 8.2), (4.6, 15.85, 6.45, 19.45)]
OBST = [
    (-6.80, -6.40, -1.0, 1.78, -7.15, 19.5),      # west garden wall (+ coping)
    (6.40, 6.80, -1.0, 1.78, -7.15, 19.5),        # east garden wall
    (-6.80, 6.80, -1.0, 1.78, -7.15, -6.75),      # north garden wall
    (-8.65, 8.65, -1.0, 2.68, 19.42, 19.80),      # street wall
    (2.68, 2.98, -1.0, 3.44, 19.36, 19.84),       # gate pillars
    (4.22, 4.52, -1.0, 3.44, 19.36, 19.84),
    (-6.45, 2.62, 1.86, 1.99, 19.36, 19.46),      # conduit on the street wall
    (-1.56, -1.44, 1.45, 1.73, 19.34, 19.46),     # wall lamp
    (-3.98, 3.98, -1.0, 3.05, -6.58, 5.58),       # house + porch
    (-4.25, 4.25, 2.75, 3.65, -6.85, 5.85),       # roof slab, parapet + tile eave
    (2.60, 4.60, -1.0, 1.22, 15.95, 19.47),       # deck + steps
    (2.54, 2.67, -1.0, 2.24, 15.98, 19.36),       # railings
    (4.53, 4.66, -1.0, 2.24, 15.98, 19.36),
    (-1.90, -0.10, -1.0, 0.88, 18.42, 19.02),     # benches
    (4.85, 5.45, -1.0, 0.88, 11.52, 13.28),
    (-4.08, -2.32, -1.0, 0.88, 12.05, 13.15),
    (4.54, 5.26, -1.0, 0.92, 14.89, 15.61),       # urns
    (3.78, 4.42, 1.1, 2.0, 18.73, 19.37),
    (-5.66, -4.84, -1.0, 1.04, 8.69, 9.51),
    (-3.60, -3.00, -1.0, 0.84, 5.75, 6.35),
    (4.22, 4.88, -1.0, 0.88, 5.72, 6.38),
    (1.08, 1.32, -1.0, 0.33, 17.2, 17.44),        # terracotta lantern
]
EXTRA_OBST = []


def obstacles():
    return OBST + EXTRA_OBST


def in_poly(x, z, poly):
    c = False
    n = len(poly)
    for i in range(n):
        ax, az = poly[i]
        bx, bz = poly[i - 1]
        if (az > z) != (bz > z) and x < (bx - ax) * (z - az) / (bz - az + 1e-12) + ax:
            c = not c
    return c


def ground_y(x, z):
    for (hx, hz, r) in HOLES:
        if (x - hx) ** 2 + (z - hz) ** 2 < r * r:
            return GY['tierra']
    if LAWN and in_poly(x, z, LAWN):
        return GY['lawn']
    for (x0, z0, x1, z1) in PICON:
        if x0 <= x <= x1 and z0 <= z <= z1:
            return GY['picon']
    if abs(x) > 6.8 or z < -7.15 or z > 19.8:
        return 0.0
    return GY['patio']


def hits(P, margin=0.02, ground=True):
    """True if any point (k,3) is inside an obstacle (or under the local ground)."""
    P = np.asarray(P).reshape(-1, 3)
    for (x0, x1, y0, y1, z0, z1) in obstacles():
        m = ((P[:, 0] > x0 - margin) & (P[:, 0] < x1 + margin) & (P[:, 1] > y0 - margin) & (P[:, 1] < y1 + margin)
             & (P[:, 2] > z0 - margin) & (P[:, 2] < z1 + margin))
        if m.any():
            return True
    if ground:
        if (P[:, 1] < 0.0).any():
            return True
    return False


def push_out(P, margin=0.03, iters=3):
    """rigidly translate a small group of points (a card) out of every obstacle it pokes into."""
    P = np.array(P, np.float64)
    for _ in range(iters):
        moved = False
        for (x0, x1, y0, y1, z0, z1) in obstacles():
            lo = np.array([x0, y0, z0]) - margin
            hi = np.array([x1, y1, z1]) + margin
            ins = np.all((P > lo) & (P < hi), axis=1)
            if not ins.any():
                continue
            Q = P[ins]
            # candidate moves: push along -x,+x,-z,+z,+y so that every inside point leaves
            cands = [np.array([lo[0] - Q[:, 0].max(), 0, 0]), np.array([hi[0] - Q[:, 0].min(), 0, 0]),
                     np.array([0, 0, lo[2] - Q[:, 2].max()]), np.array([0, 0, hi[2] - Q[:, 2].min()]),
                     np.array([0, hi[1] - Q[:, 1].min(), 0])]
            mv = min(cands, key=lambda v: np.abs(v).sum())
            P += mv
            moved = True
        if not moved:
            break
    return P


# ================================================================================================
# primitives
# ================================================================================================
def frames_along(pts):
    """tangents + rotation-minimising normals along a polyline (web coords)."""
    pts = np.asarray(pts, np.float64)
    n = len(pts)
    T = np.zeros_like(pts)
    T[1:-1] = pts[2:] - pts[:-2]
    T[0] = pts[1] - pts[0]
    T[-1] = pts[-1] - pts[-2]
    T = nrm(T)
    ref = np.array([1.0, 0, 0]) if abs(T[0][1]) > 0.9 else UP
    N = np.zeros_like(pts)
    N[0] = nrm(np.cross(np.cross(T[0], ref), T[0]))
    for i in range(1, n):
        v = N[i - 1] - T[i] * np.dot(N[i - 1], T[i])
        N[i] = nrm(v)
    Bn = np.cross(T, N)
    return T, N, Bn


def tube(acc, pts, radii, sides, col, wind, tex_cell=None, band=0.25, mi=0, cap=False, smooth=True, bump=None,
         uv_rep=1.0):
    """swept tube along web polyline pts with radii[i]; col (3,) or (k,3) linear per ring;
    wind per ring; tex_cell: bark cell name -> UVs into hojas.png (u around, v = length/band)."""
    pts = np.asarray(pts, np.float64)
    k = len(pts)
    T, N, Bn = frames_along(pts)
    a = np.linspace(0, 2 * PI, sides, endpoint=False)
    ca, sa = np.cos(a), np.sin(a)
    R = np.asarray(radii, np.float64)[:, None]
    if bump is not None:
        R = R * bump
    V = pts[:, None, :] + R[..., None] * (ca[None, :, None] * N[:, None, :] + sa[None, :, None] * Bn[:, None, :])
    V = V.reshape(-1, 3)
    W = np.repeat(np.broadcast_to(np.asarray(wind, np.float64), (k,)), sides)
    C = np.asarray(col, np.float64)
    C = np.repeat(np.broadcast_to(C, (k, 3)), sides, axis=0) if C.ndim == 2 else C
    F = []
    UV = []
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if tex_cell:
        u0, v0, u1, v1 = cell_uv(tex_cell)
    for i in range(k - 1):
        for j in range(sides):
            jj = (j + 1) % sides
            F.append([i * sides + j, i * sides + jj, (i + 1) * sides + jj, (i + 1) * sides + j])
            if tex_cell:
                # band-local v (wraps every `band` metres, the cell is tileable)
                b0 = s[i] / band
                bi = math.floor(b0 + 1e-6)
                va, vb = b0 - bi, s[i + 1] / band - bi
                vb = min(vb, 1.0)
                ua, ub = (j / sides) * uv_rep % 1.0, (j / sides) * uv_rep % 1.0 + uv_rep / sides
                ub = min(ub, 1.0)
                UV.append([(u0 + (u1 - u0) * ua, v0 + (v1 - v0) * va), (u0 + (u1 - u0) * ub, v0 + (v1 - v0) * va),
                           (u0 + (u1 - u0) * ub, v0 + (v1 - v0) * vb), (u0 + (u1 - u0) * ua, v0 + (v1 - v0) * vb)])
            else:
                UV.append([(0, 0)] * 4)
    # outward winding check: with N, Bn and ccw angle the quads above face outward when T x ... verify once
    f = F[0]
    nf = np.cross(V[f[1]] - V[f[0]], V[f[3]] - V[f[0]])
    cen = pts[0]
    if np.dot(nf, V[f[0]] - cen) < 0:
        F = [ff[::-1] for ff in F]
        UV = [uu[::-1] for uu in UV]
    if cap:
        c = len(V)
        V = np.vstack([V, pts[-1:]])
        W = np.concatenate([W, W[-1:]])
        if C.ndim == 2:
            C = np.vstack([C, C[-1:]])
        last = (k - 1) * sides
        for j in range(sides):
            ff = [last + j, last + (j + 1) % sides, c]
            nf = np.cross(V[ff[1]] - V[ff[0]], V[ff[2]] - V[ff[0]])
            if np.dot(nf, T[-1]) < 0:
                ff = ff[::-1]
            F.append(ff)
            UV.append([(0, 0)] * 3 if not tex_cell else [(u0, v0)] * 3)
    acc.add(V, F, W, 1.0 if tex_cell else 0.0, C, UV=UV, mi=mi, smooth=smooth)


def ellipsoid(acc, c, r, col, wind, seg=8, rings=5, mi=0, jitter=0.0, rot=None, smooth=True, flat_bottom=None):
    """low-poly ellipsoid (web centre c, radii r (3,)), outward normals."""
    c = np.asarray(c, np.float64)
    r = np.asarray(r, np.float64)
    V = [c + np.array([0, -r[1], 0])]
    for i in range(1, rings):
        th = PI * i / rings - PI / 2
        for j in range(seg):
            ph = 2 * PI * j / seg
            d = np.array([math.cos(th) * math.cos(ph), math.sin(th), math.cos(th) * math.sin(ph)])
            if jitter:
                d = d * (1 + RNG.uniform(-jitter, jitter))
            V.append(c + d * r)
    V.append(c + np.array([0, r[1], 0]))
    V = np.array(V)
    if rot is not None:
        V = c + (V - c) @ rot.T
    if flat_bottom is not None:
        V[:, 1] = np.maximum(V[:, 1], flat_bottom)
    F = []
    top = len(V) - 1
    for j in range(seg):
        jj = (j + 1) % seg
        F.append([0, 1 + jj, 1 + j])
        F.append([top, 1 + (rings - 2) * seg + j, 1 + (rings - 2) * seg + jj])
    for i in range(rings - 2):
        for j in range(seg):
            jj = (j + 1) % seg
            a, b = 1 + i * seg + j, 1 + i * seg + jj
            F.append([a, b, b + seg, a + seg])
    # winding: check first quad faces away from the centre
    f = F[2 * seg] if rings > 2 else F[0]
    nf = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
    if np.dot(nf, V[f[0]] - c) < 0:
        F = [ff[::-1] for ff in F]
    W = np.broadcast_to(np.asarray(wind, np.float64), (len(V),))
    if callable(col):
        C = np.array([col(v) for v in V])
    else:
        C = col
    acc.add(V, F, W, 0.0, C, mi=mi, smooth=smooth)
    return V


def card(acc, c, n, up, w, h, cell, wind_lo, wind_hi, flip=False, anchor=0.5, push=True, mi=1):
    """alpha card into a hojas.png cell. c = anchor point; anchor 0.5 = centred, 0 = card base at c."""
    n = nrm(n)
    u = nrm(up - n * np.dot(up, n))
    r = nrm(np.cross(u, n))
    base = np.asarray(c, np.float64) - u * h * anchor
    P = np.array([base - r * w / 2, base + r * w / 2, base + r * w / 2 + u * h, base - r * w / 2 + u * h])
    if push:
        P = push_out(P)
        if P[:, 1].min() < 0.01:
            P[:, 1] += 0.01 - P[:, 1].min()
    u0, v0, u1, v1 = cell_uv(cell)
    if flip:
        u0, u1 = u1, u0
    UV = [[(u0, v0), (u1, v0), (u1, v1), (u0, v1)]]
    acc.add(P, [[0, 1, 2, 3]], np.array([wind_lo, wind_lo, wind_hi, wind_hi]), 1.0, (0.2, 0.3, 0.1), UV=UV, mi=mi)
    return P


def rand_dir(up_bias=0.0):
    while True:
        v = np.array([RNG.gauss(0, 1), RNG.gauss(0, 1) + up_bias, RNG.gauss(0, 1)])
        L = np.linalg.norm(v)
        if L > 1e-6:
            return v / L


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    # web rotation about +y (three.js sense: x -> -z for positive a when looking from above? use matrix below)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# ================================================================================================
# pinnate fronds (palms + cycas), vectorised per frond
# ================================================================================================
def frond_geo(base, yaw, pitch, L, droop, lat=0.0):
    nseg = 10
    hdir = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
    S = np.array([-math.sin(yaw), 0.0, math.cos(yaw)])
    s = np.linspace(0, 1, nseg + 1)
    sm = (s[:-1] + s[1:]) / 2
    ph = pitch - droop * sm ** 1.6
    d = np.cos(ph)[:, None] * hdir + np.sin(ph)[:, None] * UP
    pts = np.asarray(base) + np.vstack([[0, 0, 0], np.cumsum(d * L / nseg, axis=0)])
    pts = pts + S[None, :] * (lat * s ** 2 * L)[:, None]
    return s, pts, S


def frond(acc, base, yaw, pitch, L, droop, P, rnd_tint=1.0, dead=False, mi=0, check=True):
    """one pinnate frond. P: dict of species params (see PALM / CYCAS). Returns False if it collides."""
    for attempt in range(9):
        s, pts, S = frond_geo(base, yaw, pitch, L, droop, P.get('lat', 0.0) * RNG.uniform(-1, 1))
        if not check or not hits(pts[2:], 0.04):
            break
        pitch += 0.13
        L *= 0.95
        droop *= 0.9
    else:
        return False
    T, _, _ = frames_along(pts)
    N = nrm(np.cross(S[None, :], T))
    roll = P.get('roll', 0.0) * RNG.uniform(-1, 1)
    rs = roll * s
    S2 = np.cos(rs)[:, None] * S[None, :] + np.sin(rs)[:, None] * N
    N2 = np.cos(rs)[:, None] * N - np.sin(rs)[:, None] * S[None, :]
    # rachis
    w0 = P['wind0']
    wr = w0 + (1 - w0) * s
    rr_ = P['rachis_r'] * (1 - 0.75 * s) * (L / P['L'])
    crach = P['c_dead_rachis'] if dead else P['c_rachis']
    tube(acc, pts, rr_, 3, lin(crach), wr, smooth=False, mi=mi)
    # leaflets
    n = P['pairs']
    if dead:
        n = int(n * 0.8)
    pet = P['pet']
    si = pet + (1 - pet) * (np.arange(n) + 0.5 + np.array([RNG.uniform(-0.25, 0.25) for _ in range(n)])) / n
    si = np.clip(si, pet, 0.99)
    t = (si - pet) / (1 - pet)
    p = np.stack([np.interp(si, s, pts[:, k]) for k in range(3)], 1)
    Ti = nrm(np.stack([np.interp(si, s, T[:, k]) for k in range(3)], 1))
    Si = nrm(np.stack([np.interp(si, s, S2[:, k]) for k in range(3)], 1))
    Ni = nrm(np.stack([np.interp(si, s, N2[:, k]) for k in range(3)], 1))
    if P['kind'] == 'palm':
        ll = P['ll'] * (0.42 + 0.58 * np.sin(PI * (0.1 + 0.9 * t) ** 0.75) ** 0.9) * (1 - 0.2 * t)
    else:
        ll = P['ll'] * (0.3 + 0.7 * np.sin(PI * (0.04 + 0.94 * t)) ** 0.45)
    ll = ll * (L / P['L']) ** 0.5 * np.array([RNG.uniform(0.88, 1.1) for _ in range(n)])
    al = P['alpha'][0] + (P['alpha'][1] - P['alpha'][0]) * t
    vb = P['vang']
    ldr = P['ldroop'] * (1.8 if dead else 1.0)
    lw = P['lw']
    wind_i = w0 + (1 - w0) * si
    cb, ct = (lin(P['c_dead0']), lin(P['c_dead1'])) if dead else (lin(P['c_base']), lin(P['c_tip']))
    if P['segs'] == 2:
        us = np.array([0.0, 0.3, 0.3, 0.68, 0.68, 1.0])
        ws = np.array([0.0, -0.5, 0.5, -0.42, 0.42, 0.0])
        faces = np.array([[0, 1, 2, 2], [1, 3, 4, 2], [3, 5, 4, 4]])
    else:
        us = np.array([0.0, 0.42, 0.42, 1.0])
        ws = np.array([0.0, -0.5, 0.5, 0.0])
        faces = np.array([[0, 1, 2, 2], [1, 3, 2, 2]])
    nv = len(us)
    for side in (1.0, -1.0):
        sa, ca_ = np.sin(al)[:, None], np.cos(al)[:, None]
        jit = np.array([RNG.uniform(-0.12, 0.12) for _ in range(n)])[:, None]
        d = nrm(ca_ * Ti + sa * (side * math.cos(vb) * Si + (math.sin(vb) + jit) * Ni))
        a = nrm(np.cross(Ni, d))
        # (n, nv, 3)
        q = (p[:, None, :] + d[:, None, :] * (ll[:, None, None] * us[None, :, None])
             - UP[None, None, :] * (ldr * ll[:, None, None] * (us[None, :, None] ** 2))
             + a[:, None, :] * (lw * ws[None, :, None] * (0.55 + 0.45 * np.sqrt(ll[:, None, None] / P['ll']))))
        q[:, 0, :] += d * 0.004
        # orientation: first tri normal vs frond normal
        nf = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        flip = (np.einsum('ij,ij->i', nf, Ni) < 0)
        V = q.reshape(-1, 3)
        tint = np.array([RNG.uniform(0.86, 1.12) for _ in range(n)]) * rnd_tint
        C = (cb[None, None, :] + (ct - cb)[None, None, :] * (us[None, :, None] ** 0.9)) * tint[:, None, None]
        if not dead and P.get('brown_tips', 0) > 0:
            bt = np.array([RNG.random() < P['brown_tips'] for _ in range(n)])
            C[bt, -1, :] = lin('#8a7445')
        W = np.clip(wind_i[:, None] + 0.15 * us[None, :], 0, 1)
        F = []
        for i in range(n):
            o = i * nv
            for f in faces:
                ff = [o + f[0], o + f[1], o + f[2]] if f[2] == f[3] else [o + f[0], o + f[1], o + f[2], o + f[3]]
                F.append(ff[::-1] if flip[i] else ff)
        acc.add(V, F, W.ravel(), 0.0, C.reshape(-1, 3), mi=mi)
    return True


PALM = dict(kind='palm', L=1.25, pet=0.24, pairs=34, ll=0.27, lw=0.016, alpha=(0.95, 0.5), vang=0.42, ldroop=0.42,
            segs=2, rachis_r=0.014, wind0=0.32, roll=0.35, lat=0.06,
            c_base='#4c6526', c_tip='#8e9a48', c_rachis='#8a8a50', c_dead0='#7a5c34', c_dead1='#a88a5c',
            c_dead_rachis='#6e5636', brown_tips=0.06)
PALM_TALL = dict(PALM, L=2.3, pairs=40, ll=0.42, lw=0.024, alpha=(1.0, 0.55), vang=0.55, ldroop=0.18, segs=1,
                 rachis_r=0.03, roll=0.2, c_base='#3f5a26', c_tip='#7d8c46', brown_tips=0.1)
CYCAS = dict(kind='cycas', L=1.05, pet=0.16, pairs=54, ll=0.15, lw=0.0075, alpha=(1.12, 0.8), vang=0.3,
             ldroop=0.03, segs=1, rachis_r=0.009, wind0=0.12, roll=0.1, lat=0.03,
             c_base='#213d17', c_tip='#3f6a28', c_rachis='#4a5a2c', c_dead0='#6a5a2c', c_dead1='#9a8650',
             c_dead_rachis='#5a4a2a', brown_tips=0.04)


# ================================================================================================
# palms
# ================================================================================================
def trunk_curve(x, z, gy, h, lean, dirn):
    """old-page trunk path: leans with t^2 (crown positions agreed with m_jardin's spots)."""
    t = np.linspace(0, 1, max(6, int(h / 0.125)) + 1)
    P = np.stack([x + math.sin(dirn) * lean * t * t * h * 0.32, gy - 0.04 + t * (h + 0.04),
                  z + math.cos(dirn) * lean * t * t * h * 0.32], 1)
    return t, P


def palm(acc, x, z, trunks, Pp=PALM, nf=(15, 19), tall=False, dead=2, name=''):
    gy = ground_y(x, z)
    tops = []
    for k, (h, lean, dirn, r) in enumerate(trunks):
        t, P = trunk_curve(x, z, gy, h, lean, dirn)
        rad = r * (1.1 - 0.22 * t) + r * 0.45 * np.exp(-t * h / 0.14)
        bump = (1 + 0.035 * np.where(np.arange(len(t)) % 2 == 0, 1, -1))[:, None]
        tube(acc, P, rad, 12 if tall else 10, lin('#6d6255'), 0.22 * t ** 2, tex_cell='bark_palm',
             band=0.3 if not tall else 0.45, bump=bump)
        top = P[-1]
        tops.append((P, rad))
        # crown boot: knobbly mass of leaf bases (untextured, brownish olive)
        hb = 0.42 if tall else 0.3
        ax = nrm(P[-1] - P[-2])
        bp = np.array([top - ax * hb * 0.9 + ax * hb * f for f in np.linspace(0, 1, 6)])
        br = r * np.array([0.92, 1.25, 1.55, 1.6, 1.35, 0.7]) * (1.15 if tall else 1.0)
        cb = np.array([lin('#6a6052'), lin('#6b5e3e'), lin('#76683c'), lin('#7a7440'), lin('#6f7a3c'), lin('#6f8040')])
        tube(acc, bp, br, 10, cb, 0.22 + 0.05 * np.linspace(0, 1, 6), cap=True)
        # fronds
        N = RNG.randint(*nf)
        y0 = RNG.uniform(0, 6.28)
        crown = top + ax * hb * 0.3
        Ls = Pp['L'] * (0.92 + 0.06 * h / 3.3) * RNG.uniform(0.95, 1.05)
        for i in range(N):
            age = i / (N - 1)
            yaw = y0 + i * 2.39996 + RNG.uniform(-0.2, 0.2)
            if age < 0.18:
                pitch = RNG.uniform(1.05, 1.32)
                droop = RNG.uniform(0.4, 0.7)
                L = Ls * RNG.uniform(0.7, 0.85)
            else:
                pitch = 0.95 - 1.05 * age + RNG.uniform(-0.12, 0.12)
                droop = 0.7 + 1.1 * age + RNG.uniform(-0.15, 0.15)
                L = Ls * RNG.uniform(0.9, 1.08)
            hd = np.array([math.cos(yaw), 0, math.sin(yaw)])
            b = crown - ax * hb * 0.5 * age + hd * r * (0.5 + 0.8 * age)
            tint = 1.0 + (0.12 * age if age > 0.6 else 0.0)
            frond(acc, b, yaw, pitch, L, droop, Pp, rnd_tint=tint)
        for i in range(dead):
            yaw = y0 + RNG.uniform(0, 6.28)
            hd = np.array([math.cos(yaw), 0, math.sin(yaw)])
            b = crown - ax * hb * 0.85 + hd * r * 1.2
            frond(acc, b, yaw, RNG.uniform(-1.3, -1.05), Ls * RNG.uniform(0.75, 0.95), RNG.uniform(0.0, 0.3), Pp,
                  dead=True)
    return tops


# ================================================================================================
# cycas
# ================================================================================================
def cycas(acc, x, z, s):
    gy = ground_y(x, z)
    h = 0.32 * s
    r = 0.15 * s
    yy = np.linspace(gy - 0.03, gy + h, 5)
    P = np.stack([np.full(5, x), yy, np.full(5, z)], 1)
    rad = r * np.array([1.25, 1.12, 1.0, 1.0, 1.05])
    tube(acc, P, rad, 12, lin('#5e4d3a'), 0.0, tex_cell='bark_cycas', band=0.2)
    top = np.array([x, gy + h, z])
    # woolly crown dome
    ellipsoid(acc, top + np.array([0, 0.02, 0]), (r * 0.95, 0.09 * s, r * 0.95),
              lambda v: lin('#8a6e48') * RNG.uniform(0.85, 1.1), 0.05, seg=10, rings=4, jitter=0.1)
    N = int(26 * min(1.2, s))
    y0 = RNG.uniform(0, 6.28)
    for i in range(N):
        age = i / (N - 1)
        yaw = y0 + i * 2.39996 + RNG.uniform(-0.12, 0.12)
        hd = np.array([math.cos(yaw), 0, math.sin(yaw)])
        pitch = 1.0 - 0.75 * age + RNG.uniform(-0.1, 0.1)
        droop = 0.45 + 0.6 * age + RNG.uniform(-0.1, 0.1)
        L = CYCAS['L'] * s * RNG.uniform(0.88, 1.08) * (0.8 if age < 0.15 else 1.0)
        b = top + hd * r * (0.3 + 0.5 * age) + np.array([0, 0.05 - 0.07 * age, 0])
        tint = 1.0 + (0.18 * age ** 2)
        frond(acc, b, yaw, pitch, L, droop, CYCAS, rnd_tint=tint)


# ================================================================================================
# foliage masses (alpha cards around a dark core)
# ================================================================================================
def foliage(acc, C, R, cells, density=2.6, size=0.42, core=True, wind=(0.25, 0.9), up_bias=0.35, bottom=None,
            core_col='#1d3016', inner=0.6, hang=0.0, flat_y=None):
    """ellipsoidal cloud of leaf cards (centre C, radii R) + low-poly dark core."""
    C = np.asarray(C, np.float64)
    R = np.asarray(R, np.float64)
    a, b, c = R
    area = 4 * PI * (((a * b) ** 1.6 + (a * c) ** 1.6 + (b * c) ** 1.6) / 3) ** (1 / 1.6)
    n = max(8, int(area * density / (size * size * 0.75)))
    for i in range(n):
        d = rand_dir(up_bias)
        k = RNG.uniform(inner, 1.0) ** 0.6
        p = C + d * R * k
        if bottom is not None and p[1] < bottom + size * 0.3:
            p[1] = bottom + size * 0.3 + RNG.uniform(0, 0.1)
        out = nrm(d / np.maximum(R, 1e-3))
        nv = nrm(out + rand_dir() * 0.75)
        if hang > 0 and RNG.random() < hang:
            upv = nrm(-UP + out * 0.6 + rand_dir() * 0.3)
        else:
            upv = nrm(UP * 0.7 + out * 0.8 + rand_dir() * 0.5)
        sz = size * RNG.uniform(0.75, 1.2)
        cell = cells[RNG.randrange(len(cells))] if isinstance(cells, (list, tuple)) else cells
        rel = (p[1] - (C[1] - R[1])) / max(1e-3, 2 * R[1])
        wl = wind[0] + (wind[1] - wind[0]) * (0.5 * k + 0.5 * rel) * 0.8
        card(acc, p, nv, upv, sz, sz, cell, max(0.0, wl - 0.15), min(1.0, wl + 0.1), flip=RNG.random() < 0.5)
    if core:
        Rc = R * inner * 0.95
        cc = C.copy()
        # shrink the core away from obstacles
        for _ in range(6):
            pts = np.array([cc + np.array([sx * Rc[0], sy * Rc[1], sz_ * Rc[2]]) * 0.8
                            for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz_ in (-1, 0, 1)])
            if not hits(pts, 0.03):
                break
            Rc = Rc * 0.8
        fb = flat_y if flat_y is not None else (bottom + 0.02 if bottom is not None else None)
        ellipsoid(acc, cc, Rc, lambda v: lin(core_col) * RNG.uniform(0.8, 1.15), wind[0], seg=8, rings=5,
                  jitter=0.15, flat_bottom=fb)
    return n


def shrub(acc, x, z, w, h, cells, d=None, density=2.6, size=None, stems=3, gy=None, core_col='#1d3016'):
    gy = ground_y(x, z) if gy is None else gy
    d = d if d is not None else w
    size = size or (0.32 + 0.1 * min(1.5, h))
    C = np.array([x, gy + h * 0.52, z])
    R = np.array([w / 2, h / 2, d / 2])
    # keep the bush itself out of walls: shift / squash the ellipsoid
    for _ in range(8):
        probe = np.array([C + np.array([sx * R[0], sy * R[1] * 0.9, sz * R[2]]) * 0.85
                          for sx in (-1, 0, 1) for sy in (-0.6, 0, 0.6) for sz in (-1, 0, 1)])
        if not hits(probe, 0.02, ground=False):
            break
        R = R * np.array([0.9, 0.97, 0.9])
    for i in range(stems):
        a = RNG.uniform(0, 6.28)
        p0 = np.array([x + RNG.uniform(-0.05, 0.05), gy - 0.02, z + RNG.uniform(-0.05, 0.05)])
        p1 = C + np.array([math.cos(a) * R[0] * 0.35, -R[1] * 0.1, math.sin(a) * R[2] * 0.35])
        pts = np.array([p0 + (p1 - p0) * f for f in np.linspace(0, 1, 3)])
        tube(acc, pts, np.array([0.018, 0.013, 0.008]) * (0.7 + 0.3 * h), 4, lin('#4e4334'), 0.0, smooth=False)
    return foliage(acc, C, R, cells, density=density, size=size, bottom=gy, core_col=core_col)


def tree(acc, x, z, h, cr, cells, trunks=1, fruit=None, nfruit=0, gy=None, density=2.4, size=0.42,
         bark=True, core_col='#1b2d15', squash=0.8):
    """small tree: trunk(s) + branches + card canopy (centre at h - cr*squash)."""
    gy = ground_y(x, z) if gy is None else gy
    cy = gy + h - cr * squash
    C = np.array([x, cy, z])
    R = np.array([cr, cr * squash, cr])
    for _ in range(8):
        probe = np.array([C + np.array([sx * R[0], sy * R[1], sz * R[2]]) * 0.85
                          for sx in (-1, 0, 1) for sy in (-0.7, 0, 0.7) for sz in (-1, 0, 1)])
        if not hits(probe, 0.02, ground=False):
            break
        C = C + np.array([0, 0.08, 0])
        R = R * np.array([0.92, 0.95, 0.92])
    fork = gy + max(0.5, (C[1] - R[1]) * 0.85 - gy)
    for k in range(trunks):
        a = RNG.uniform(0, 6.28)
        sp = 0.06 * (trunks > 1)
        p0 = np.array([x + math.cos(a) * sp, gy - 0.03, z + math.sin(a) * sp])
        p1 = np.array([x + math.cos(a) * (sp + 0.12), fork, z + math.sin(a) * (sp + 0.12)])
        pts = np.array([p0 + (p1 - p0) * f + np.array([RNG.uniform(-0.03, 0.03), 0, RNG.uniform(-0.03, 0.03)]) * (f * (1 - f) * 4)
                        for f in np.linspace(0, 1, 6)])
        r0 = (0.05 + 0.02 * cr) / math.sqrt(trunks)
        tube(acc, pts, r0 * np.linspace(1.15, 0.8, 6), 7, lin('#6a645a'), 0.08 * np.linspace(0, 1, 6) ** 2,
             tex_cell='bark_grey' if bark else None, band=0.5)
        # branches into the canopy
        nb = 4 + int(cr * 2)
        for j in range(nb):
            b = 2 * PI * j / nb + RNG.uniform(-0.3, 0.3)
            el = RNG.uniform(0.5, 1.1)
            dvec = np.array([math.cos(b) * math.cos(el), math.sin(el), math.sin(b) * math.cos(el)])
            q0 = p1
            q2 = C + dvec * R * RNG.uniform(0.5, 0.8)
            q1 = (q0 + q2) / 2 + np.array([0, 0.1, 0])
            tt = np.linspace(0, 1, 4)[:, None]
            pts2 = (1 - tt) ** 2 * q0 + 2 * (1 - tt) * tt * q1 + tt * tt * q2
            tube(acc, pts2, r0 * 0.55 * np.linspace(1, 0.35, 4), 5, lin('#5f5a50'),
                 0.1 + 0.3 * np.linspace(0, 1, 4), smooth=False)
    foliage(acc, C, R, cells, density=density, size=size, core_col=core_col, wind=(0.2, 0.75), up_bias=0.2)
    if fruit:
        for i in range(nfruit):
            d = rand_dir(-0.1)
            p = C + d * R * RNG.uniform(0.8, 0.98)
            if hits([p], 0.02):
                continue
            rot = np.eye(3)
            ellipsoid(acc, p, np.array([0.036, 0.045, 0.036]) * RNG.uniform(0.85, 1.15),
                      lambda v: lin(fruit) * RNG.uniform(0.9, 1.08), 0.6, seg=7, rings=4)
    return C, R
