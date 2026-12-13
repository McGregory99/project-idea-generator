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
TEX_VER = 'veg-tex-6'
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


def _bark_scales(n, rnd, nc, nr, aspect, c_scale, c_light, c_crev, c_fib, knob=0.82, fib=0.5, tone=0.12, m=1,
                 rjit=0.12, shade=(0.55, 0.75, 0.25)):
    """tileable trunk bark: staggered lattice of leaf-base scales (knobs lit from above), dark crevices
    and fibre. Rows of the image are up the trunk (row 0 = top)."""
    y, x = np.mgrid[0:n, 0:n] / n
    x = x + 0.018 * _pnoise(n, 2.2, rnd)
    y = y + 0.012 * _pnoise(n, 2.2, rnd)
    rv = y * nr
    row = np.floor(rv)
    rj = np.sin(row * 4.17 + 1.3) * rjit
    cu = x * nc + (row * m / nr) % 1.0 + rj
    col_ = np.floor(cu) % nc
    fu = (cu % 1.0) - 0.5
    fv = (rv % 1.0) - 0.5
    # per-scale random tone (hash of row/col)
    hsh = np.sin(row * 12.9898 + col_ * 78.233) * 43758.5453
    hsh = hsh - np.floor(hsh)
    wob = 0.06 * _pnoise(n, 2.0, rnd)
    hs2 = np.sin(row * 7.13 + col_ * 3.71) * 9631.3
    hs2 = hs2 - np.floor(hs2)
    d = (np.abs(fu) * 2 * aspect + np.abs(fv + 0.08 * fu * fu) * 2 + wob) / (0.9 + 0.2 * hs2)
    inside = _smooth(knob + 0.12, knob - 0.08, d)
    # knob shading: top (fv < 0) lighter, lower lip darker + cast shadow under the lip
    sh = shade[0] + shade[1] * (-fv) + shade[2] * (1 - d)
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
        dry = rnd.random() < 0.22
        blades.append((rnd.random(), x0, h, lean, w, dry))
    blades.sort()
    for (dep, x0, h, lean, w, dry) in blades:
        t = np.linspace(0, 1, 10)
        xs = x0 + lean * h * t ** 1.6
        ys = S - h * t + h * 0.12 * (lean ** 2) * t ** 2
        hw = w * (1 - t) ** 0.8 / 2 + 0.6
        sh = 0.6 + 0.5 * dep
        cb = np.array([70, 96, 40]) * sh
        ct = (np.array([180, 166, 104]) if dry else np.array([140, 162, 78])) * sh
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
                for _ in range(14):
                    q = pnt + np.array([rnd.gauss(0, 1), rnd.gauss(0, 1)]) * S * 0.02
                    c = np.array([206, 180, 132]) * rnd.uniform(0.7, 1.12)
                    P.disc(q[0], q[1], S * rnd.uniform(0.003, 0.0055), np.clip(c, 0, 255))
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
    # palm: dull grey-brown irregular knobs (photos 13/20/26), low contrast, little baked top light
    put('bark_palm', opaque(_bark_scales(CS, rs, 8, 5, 0.85, _hex('#7a6c5c'), _hex('#968a78'), _hex('#5a4e42'),
                                         _hex('#80705a'), knob=1.0, fib=0.8, tone=0.3, m=1,
                                         rjit=0.25, shade=(0.7, 0.35, 0.15))))
    put('bark_cycas', opaque(_bark_scales(CS, rs, 10, 6, 0.7, _hex('#5e4c37'), _hex('#8f7a58'), _hex('#3a2e22'),
                                          _hex('#a08a64'), knob=1.02, fib=0.8, tone=0.2, m=2)))
    put('bark_grey', opaque(_bark_grey(CS, rs)))

    def arr(im):
        return np.asarray(im, np.float64)
    put('grass', arr(_paint_grass(rnd)))
    G = lambda h: _hex(h)
    put('olea', arr(_paint_foliage(rnd, 'lanza', 0.26, 0.042, G('#4f6e36'), G('#36522a'), G('#7d9460'),
                                   (88, 80, 60), n_side=7, per=11, bend=0.08, ang=(0.45, 0.9))))
    put('hibisco', arr(_paint_foliage(rnd, 'oval', 0.13, 0.085, G('#3f6a2a'), G('#2c4d20'), G('#5c8040'),
                                      (80, 70, 50), n_side=7, per=10, bend=0.1, serr=0.06,
                                      flowers=_fl_hibiscus, n_flowers=4)))
    put('buganvilla', arr(_paint_foliage(rnd, 'corazon', 0.085, 0.06, G('#4b7a30'), G('#33561f'),
                                         G('#5f8a44'), (96, 80, 58), n_side=7, per=10, bend=0.05,
                                         flowers=lambda P, x, y, r: _fl_bracts(P, x, y, r), n_flowers=11)))
    put('limon', arr(_paint_foliage(rnd, 'elip', 0.15, 0.07, G('#3d6328'), G('#27451b'), G('#5a7c40'),
                                    (90, 84, 70), n_side=7, per=10, bend=0.12)))
    put('ficus', arr(_paint_foliage(rnd, 'elip', 0.1, 0.05, G('#4a7034'), G('#34522a'), G('#628246'),
                                    (96, 88, 72), n_side=8, per=13, bend=0.08)))
    put('pitos', arr(_paint_foliage(rnd, 'redonda', 0.1, 0.055, G('#5a8040'), G('#3d5e2b'), G('#6f9050'),
                                    (92, 84, 64), n_side=8, per=12, bend=0.06)))
    put('helecho', arr(_paint_fern(rnd)))
    put('jazmin', arr(_paint_foliage(rnd, 'elip', 0.075, 0.034, G('#3e6a2c'), G('#2a4c1e'), G('#557a3c'),
                                     (84, 76, 56), n_side=8, per=12, bend=0.1,
                                     flowers=_fl_jasmine, n_flowers=9)))
    put('geranio', arr(_paint_foliage(rnd, 'redonda', 0.1, 0.1, G('#4c7a34'), G('#365a26'), G('#6c9450'),
                                      (90, 110, 60), n_side=4, per=6, bend=0.0,
                                      flowers=_fl_geranium, n_flowers=4)))
    put('panicula', arr(_paint_panicle(rnd)))
    put('olea_flor', arr(_paint_foliage(rnd, 'lanza', 0.26, 0.042, G('#4f6e36'), G('#36522a'), G('#7d9460'),
                                        (88, 80, 60), n_side=7, per=11, bend=0.08, ang=(0.45, 0.9),
                                        flowers=_fl_oleander, n_flowers=6)))
    put('buganvilla2', arr(_paint_foliage(rnd, 'corazon', 0.08, 0.058, G('#4b7a30'), G('#33561f'),
                                          G('#5f8a44'), (96, 80, 58), n_side=7, per=10, bend=0.05,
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


_OB = {'n': -1}
AREAS = []          # neighbour open ground [(polygon [(x, z)], ground y)] from m_entorno


def obstacles():
    return OBST + EXTRA_OBST


def ob_arrays():
    ob = OBST + EXTRA_OBST
    if _OB['n'] != len(ob):
        A = np.array(ob, np.float64).reshape(-1, 6)
        _OB['lo'] = A[:, [0, 2, 4]]
        _OB['hi'] = A[:, [1, 3, 5]]
        _OB['n'] = len(ob)
    return _OB['lo'], _OB['hi']


def inside_mask(P, margin):
    lo, hi = ob_arrays()
    return np.all((P[:, None, :] > lo[None] - margin) & (P[:, None, :] < hi[None] + margin), axis=2)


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
    if abs(x) > 6.76 or z < -7.12 or z > 19.78:
        for poly, y in AREAS:
            if in_poly(x, z, poly):
                return y
        return 0.0
    for (hx, hz, r) in HOLES:
        if (x - hx) ** 2 + (z - hz) ** 2 < r * r:
            return GY['tierra']
    if LAWN and in_poly(x, z, LAWN):
        return GY['lawn']
    for (x0, z0, x1, z1) in PICON:
        if x0 <= x <= x1 and z0 <= z <= z1:
            return GY['picon']
    return GY['patio']


def hits(P, margin=0.02, ground=True):
    """True if any point (k,3) is inside an obstacle (or below y = 0)."""
    P = np.asarray(P, np.float64).reshape(-1, 3)
    if inside_mask(P, margin).any():
        return True
    return bool(ground and (P[:, 1] < 0.0).any())


def push_out(P, margin=0.03, iters=4):
    """rigid translation that moves a small point set (card samples) out of every obstacle it pokes into."""
    P = np.array(P, np.float64)
    mv_tot = np.zeros(3)
    for _ in range(iters):
        M = inside_mask(P, margin)
        if not M.any():
            break
        lo, hi = ob_arrays()
        j = int(np.where(M.any(0))[0][0])
        l, h = lo[j] - margin, hi[j] + margin
        Q = P[M[:, j]]
        cands = [np.array([l[0] - Q[:, 0].max(), 0, 0]), np.array([h[0] - Q[:, 0].min(), 0, 0]),
                 np.array([0, 0, l[2] - Q[:, 2].max()]), np.array([0, 0, h[2] - Q[:, 2].min()]),
                 np.array([0, h[1] - Q[:, 1].min(), 0])]
        mv = min(cands, key=lambda v: np.abs(v).sum())
        P += mv
        mv_tot += mv
    return P, mv_tot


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
    acc.add(V, F, W, 1.0 if tex_cell else 0.0, C, UV=UV, mi=1 if tex_cell else mi, smooth=smooth)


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
        smp = np.array([base + r * w * a + u * h * b for a in (-0.5, 0.0, 0.5) for b in (0.0, 0.5, 1.0)])
        _, mv = push_out(smp)
        P = P + mv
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
    lat = P.get('lat', 0.0) * RNG.uniform(-1, 1)
    sgn = 1 if RNG.random() < 0.5 else -1
    for attempt in range(12):
        s, pts, S = frond_geo(base, yaw, pitch, L, droop, lat)
        if not check or not hits(pts[2:], 0.04):
            break
        if attempt % 3 == 2:
            yaw += 0.3 * sgn
        else:
            pitch = min(0.95, pitch + 0.1)
            L *= 0.93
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
    if P['segs'] == 0:
        us = np.array([0.0, 0.0, 1.0])
        ws = np.array([-0.5, 0.5, 0.0])
        faces = np.array([[0, 1, 2, 2]])
    elif P['segs'] == 2:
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


PALM = dict(kind='palm', L=1.25, pet=0.2, pairs=46, ll=0.3, lw=0.023, alpha=(0.9, 0.45), vang=0.3, ldroop=0.3,
            segs=1, rachis_r=0.014, wind0=0.32, roll=0.35, lat=0.06,
            c_base='#4e6a2a', c_tip='#94a24e', c_rachis='#8a8a50', c_dead0='#7a5c34', c_dead1='#a88a5c',
            c_dead_rachis='#6e5636', brown_tips=0.06)
PALM_TALL = dict(PALM, L=2.3, pairs=44, ll=0.42, lw=0.03, alpha=(1.0, 0.55), vang=0.5, ldroop=0.18, segs=0,
                 rachis_r=0.03, roll=0.2, c_base='#3f5a26', c_tip='#7d8c46', brown_tips=0.1)
CYCAS = dict(kind='cycas', L=1.05, pet=0.16, pairs=56, ll=0.17, lw=0.011, alpha=(1.12, 0.8), vang=0.3,
             ldroop=0.03, segs=0, rachis_r=0.009, wind0=0.12, roll=0.1, lat=0.03,
             c_base='#27461b', c_tip='#4a7a30', c_rachis='#4a5a2c', c_dead0='#6a5a2c', c_dead1='#9a8650',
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
        br = r * np.array([0.95, 1.05, 1.13, 1.08, 0.85, 0.4]) * (1.15 if tall else 1.0)
        cb = np.array([lin('#6e6456'), lin('#6a5a3e'), lin('#70603c'), lin('#6e6a3a'), lin('#5f6c34'), lin('#5f7034')])
        tube(acc, bp, br, 10, cb, 0.22 + 0.05 * np.linspace(0, 1, 6), cap=True)
        # fronds
        N = RNG.randint(*nf)
        y0 = RNG.uniform(0, 6.28)
        crown = top + ax * hb * 0.3
        Ls = Pp['L'] * (0.92 + 0.06 * h / 3.3) * RNG.uniform(0.95, 1.05)
        for i in range(N):
            age = i / (N - 1)
            yaw = y0 + i * 2.39996 + RNG.uniform(-0.2, 0.2)
            if age < 0.15:
                pitch = RNG.uniform(0.72, 0.92)
                droop = RNG.uniform(0.4, 0.65)
                L = Ls * RNG.uniform(0.75, 0.9)
            else:
                pitch = 0.78 - 1.1 * age + RNG.uniform(-0.12, 0.12)
                droop = 0.8 + 1.0 * age + RNG.uniform(-0.15, 0.15)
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
    ellipsoid(acc, top + np.array([0, -0.01, 0]), (r * 0.8, 0.06 * s, r * 0.8),
              lambda v: lin('#6e5638') * RNG.uniform(0.85, 1.1), 0.05, seg=10, rings=4, jitter=0.1)
    N = int(30 * min(1.2, s))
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
def foliage(acc, C, R, cells, density=3.4, size=0.42, core=True, wind=(0.25, 0.9), up_bias=0.35, bottom=None,
            core_col='#2a4020', inner=0.55, hang=0.0, flat_y=None):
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


def shrub(acc, x, z, w, h, cells, d=None, density=3.6, size=None, stems=3, gy=None, core_col='#273d1d'):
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


def tree(acc, x, z, h, cr, cells, trunks=1, fruit=None, nfruit=0, gy=None, density=3.4, size=0.42,
         bark=True, core_col='#283e1e', squash=0.8):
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
    foliage(acc, C, R, cells, density=density, size=size, core_col=core_col, wind=(0.2, 0.75), up_bias=0.2,
            inner=0.45)
    if fruit:
        for i in range(nfruit):
            d = rand_dir(-0.1)
            p = C + d * R * RNG.uniform(0.86, 1.02)
            if hits([p], 0.02):
                continue
            rot = np.eye(3)
            ellipsoid(acc, p, np.array([0.036, 0.045, 0.036]) * RNG.uniform(0.85, 1.15),
                      lambda v: lin(fruit) * RNG.uniform(0.9, 1.08), 0.6, seg=7, rings=4)
    return C, R


# ================================================================================================
# strap / sword leaves (beaucarnea, aloe, sansevieria, echeveria)
# ================================================================================================
def strap(acc, p0, d0, L, w, curve, cols, wind, nseg=4, keel=0.0, twist=0.0, taper=0.9, side=None, mi=0):
    """leaf blade as a strip with a mid rib: L/M/R vertices per station; curve = downward bend factor;
    keel > 0 raises the mid rib (aloe V); cols: (c_base, c_tip) or callable(u, j) -> colour (j 0/1/2 = L/M/R)."""
    d0 = nrm(d0)
    sd = nrm(np.cross(d0, UP)) if side is None else nrm(side)
    if np.linalg.norm(sd) < 1e-6:
        sd = np.array([1.0, 0, 0])
    nn = nrm(np.cross(sd, d0))
    us = np.linspace(0, 1, nseg + 1)
    V, C, W = [], [], []
    for u in us:
        c = p0 + d0 * L * u - UP * curve * L * u * u
        ww = w * (1 - u) ** taper if u < 1 else 0.0
        ww = max(ww, 0.0)
        ang = twist * u
        sdu = sd * math.cos(ang) + nn * math.sin(ang)
        nnu = nn * math.cos(ang) - sd * math.sin(ang)
        pts = [c - sdu * ww / 2, c + nnu * keel * ww, c + sdu * ww / 2] if u < 1 else [c]
        for j, q in enumerate(pts):
            V.append(q)
            if callable(cols):
                C.append(cols(u, j if u < 1 else 1))
            else:
                C.append(cols[0] + (cols[1] - cols[0]) * u)
            W.append(wind[0] + (wind[1] - wind[0]) * u)
    F = []
    for i in range(nseg - 1):
        a = 3 * i
        F.append([a, a + 3, a + 4, a + 1])
        F.append([a + 1, a + 4, a + 5, a + 2])
    a = 3 * (nseg - 1)
    tip = 3 * nseg
    F.append([a, tip, a + 1])
    F.append([a + 1, tip, a + 2])
    V = np.array(V)
    nf = np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][3]] - V[F[0][0]])
    if np.dot(nf, nn) < 0:
        F = [f[::-1] for f in F]
    acc.add(V, F, np.array(W), 0.0, np.array(C), mi=mi)


def beaucarnea(acc, x, z):
    """ponytail palm against the street wall (photo 20): elephant-foot base, grey arms, hair-like tufts,
    tan flower plumes."""
    gy = ground_y(x, z)
    ys = np.array([-0.04, 0.06, 0.18, 0.34, 0.55, 0.85, 1.2, 1.5])
    rs = np.array([0.36, 0.37, 0.33, 0.25, 0.17, 0.125, 0.11, 0.1])
    P = np.stack([x + 0.0 * ys, gy + ys, z - 0.03 * ys], 1)
    tube(acc, P, rs, 14, lin('#77736a'), 0.0, tex_cell='bark_grey', band=0.45)
    fork = P[-1]
    arms = [(-2.6, 0.95, 1.25), (-1.4, 1.05, 1.05), (-0.3, 0.8, 1.35), (-2.0, 1.35, 0.8), (0.9, 1.0, 0.95)]
    tips = []
    for (az, el, L) in arms:
        dv = np.array([math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el)])
        p2 = fork + dv * L
        p1 = fork + dv * L * 0.45 + np.array([0, 0.12, 0])
        tt = np.linspace(0, 1, 5)[:, None]
        pts = (1 - tt) ** 2 * fork + 2 * (1 - tt) * tt * p1 + tt * tt * p2
        if hits(pts[1:], 0.05):
            continue
        tube(acc, pts, np.linspace(0.075, 0.045, 5), 7, lin('#7a756a'), 0.05 + 0.15 * np.linspace(0, 1, 5),
             tex_cell='bark_grey', band=0.45, cap=True)
        tips.append(p2)
    cb, ct, cdry = lin('#3f5f2a'), lin('#6f8a44'), lin('#a59468')
    for p in tips:
        for i in range(46):
            yaw = RNG.uniform(0, 6.28)
            el = RNG.uniform(0.25, 1.35)
            d = np.array([math.cos(yaw) * math.cos(el), math.sin(el), math.sin(yaw) * math.cos(el)])
            L = RNG.uniform(0.55, 0.95)
            dry = RNG.random() < 0.12
            for _ in range(4):
                tip = p + d * L - UP * 1.15 * L
                mid = p + d * L * 0.5 - UP * 1.15 * L * 0.25
                if not hits(np.array([mid, tip]), 0.03):
                    break
                L *= 0.75
            cols = (cb, cdry if dry else ct)
            strap(acc, p + d * 0.02, d, L, 0.016, 1.15, cols, (0.3, 1.0), nseg=4, twist=RNG.uniform(-1, 1))
    # flower plumes (photo 20), crossed card pairs
    for p in tips[1:3]:
        a = RNG.uniform(0, 3.14)
        hgt = RNG.uniform(0.7, 0.9)
        dvec = nrm(np.array([RNG.uniform(-0.2, 0.2), 1.0, RNG.uniform(-0.2, 0.2)]))
        for k in range(2):
            n = np.array([math.cos(a + k * PI / 2), 0, math.sin(a + k * PI / 2)])
            card(acc, p + UP * 0.05, n, dvec, hgt * 0.8, hgt, 'panicula', 0.35, 0.9, anchor=0.0, flip=k == 1)
    return tips


def aloe(acc, x, z, s=1.0, gy=None, kind='aloe', n=None):
    gy = ground_y(x, z) if gy is None else gy
    n = n or RNG.randint(14, 18)
    if kind == 'aloe':
        c0, c1, ct = lin('#9aa98c'), lin('#6f8f6c'), lin('#8a6a4e')
    else:   # agave attenuata
        c0, c1, ct = lin('#a7b893'), lin('#7f9a70'), lin('#9aa070')
    y0 = RNG.uniform(0, 6.28)
    for i in range(n):
        age = i / (n - 1)
        yaw = y0 + i * 2.39996
        el = 1.35 - 1.0 * age + RNG.uniform(-0.1, 0.1)
        d = np.array([math.cos(yaw) * math.cos(el), math.sin(el), math.sin(yaw) * math.cos(el)])
        L = s * (0.28 + 0.3 * age) * RNG.uniform(0.85, 1.15)
        w = s * (0.05 + 0.03 * age)
        p0 = np.array([x, gy + 0.02 + 0.03 * (1 - age) * s, z]) + np.array([math.cos(yaw), 0, math.sin(yaw)]) * 0.02 * s
        for _ in range(4):
            tipp = p0 + d * L - UP * (0.35 + 0.5 * age) * L
            if tipp[1] > gy + 0.03 and not hits([tipp], 0.02):
                break
            el += 0.2
            d = np.array([math.cos(yaw) * math.cos(el), math.sin(el), math.sin(yaw) * math.cos(el)])
        red = RNG.random() < 0.35

        def cols(u, j, c0=c0, c1=c1, ct=ct, red=red):
            c = c0 + (c1 - c0) * min(1, u * 1.6)
            if j == 1:
                c = c * 0.9
            if red and u > 0.75:
                c = c + (ct - c) * (u - 0.75) * 3
            return c
        strap(acc, p0, d, L, w, 0.35 + 0.5 * age, cols, (0.0, 0.35), nseg=4, keel=-0.25, taper=0.8)


def echeveria(acc, x, y, z, s=1.0):
    n = 13
    y0 = RNG.uniform(0, 6.28)
    cb, ct = lin('#8fae9e'), lin('#b99a94')
    for i in range(n):
        age = i / (n - 1)
        yaw = y0 + i * 2.39996
        el = 1.1 - 0.85 * age
        d = np.array([math.cos(yaw) * math.cos(el), math.sin(el), math.sin(yaw) * math.cos(el)])
        L = s * (0.035 + 0.035 * age)
        hd = np.array([math.cos(yaw), 0, math.sin(yaw)])
        p0 = np.array([x, y, z]) + hd * 0.006
        side = np.cross(d, UP)
        if np.linalg.norm(side) < 1e-6:
            side = np.array([1.0, 0, 0])
        side = nrm(side)
        w = L * 0.55
        V = np.array([p0, p0 + d * L * 0.45 - side * w / 2 + UP * 0.004, p0 + d * L * 0.45 + side * w / 2 + UP * 0.004,
                      p0 + d * L])
        F = [[0, 1, 2], [1, 3, 2]]
        nf = np.cross(V[1] - V[0], V[2] - V[0])
        if nf[1] < 0:
            F = [f[::-1] for f in F]
        acc.add(V, F, 0.05, 0.0, np.array([cb, cb, cb, ct]))


def sansevieria(acc, x, y, z, s=1.0, n=None):
    n = n or RNG.randint(9, 13)
    dark, light, edge = lin('#2c4526'), lin('#5a7a44'), lin('#c9b955')
    for i in range(n):
        a = RNG.uniform(0, 6.28)
        rr0 = RNG.uniform(0.0, 0.09) * s
        p0 = np.array([x + math.cos(a) * rr0, y - 0.02, z + math.sin(a) * rr0])
        lean = RNG.uniform(0.05, 0.3)
        d = nrm(np.array([math.cos(a) * lean, 1.0, math.sin(a) * lean]))
        L = s * RNG.uniform(0.38, 0.72)
        side = np.array([-math.sin(a + RNG.uniform(-1, 1)), 0, math.cos(a + RNG.uniform(-1, 1))])
        band = RNG.uniform(0, 6)

        def cols(u, j, band=band):
            if j != 1:
                return edge
            return dark + (light - dark) * (0.5 + 0.5 * math.sin(u * 22 + band)) * 0.55
        strap(acc, p0, d, L, s * RNG.uniform(0.045, 0.065), 0.04, cols, (0.0, 0.35), nseg=5, keel=0.12,
              twist=RNG.uniform(-0.8, 0.8), taper=0.35, side=side)


def fern(acc, x, z, s=1.0):
    gy = ground_y(x, z)
    n = 7
    for i in range(n):
        yaw = 2 * PI * i / n + RNG.uniform(-0.3, 0.3)
        el = RNG.uniform(0.6, 1.1)
        d = np.array([math.cos(yaw) * math.cos(el), math.sin(el), math.sin(yaw) * math.cos(el)])
        side = np.array([-math.sin(yaw), 0, math.cos(yaw)])
        nv = nrm(np.cross(side, d))
        if nv[1] < 0:
            nv = -nv
        card(acc, np.array([x, gy + 0.01, z]), nv, d, 0.32 * s, 0.5 * s, 'helecho', 0.05, 0.6, anchor=0.0)


# ================================================================================================
# bougainvillea over a wall top
# ================================================================================================
def drape(acc, axis, c, a0, a1, ytop, half, sides=((1, 0.9),), mound=0.35, cells=('buganvilla', 'buganvilla2'),
          density=1.0):
    """bougainvillea mass on a wall top: axis 'z' = wall along z at x=c (a0..a1 along z), 'x' = along x at z=c.
    sides: ((+1/-1, hang length), ...) which faces it spills down."""
    L = a1 - a0

    def P(along, off, y):
        return np.array([c + off, y, along]) if axis == 'z' else np.array([along, y, c + off])

    def On(s):
        return np.array([s, 0, 0.0]) if axis == 'z' else np.array([0, 0, s])
    n_top = int(L * 15 * density)
    for i in range(n_top):
        al = a0 + RNG.uniform(0, 1) * L
        prof = math.sin(PI * (al - a0) / L) ** 0.4
        off = RNG.uniform(-half - 0.1, half + 0.1)
        bump = 0.6 + 0.4 * math.sin(al * 2.3 + c) * math.sin(al * 0.9 + 1.7)
        y = ytop + 0.04 + RNG.uniform(0.02, mound) * prof * bump
        nv = nrm(UP + rand_dir() * 0.8 + On(np.sign(off)) * 0.4)
        upv = nrm(On(np.sign(off) if off != 0 else 1) + rand_dir() * 0.6 + UP * 0.2)
        card(acc, P(al, off, y), nv, upv, 0.42, 0.42, cells[RNG.randrange(len(cells))], 0.3, 0.85,
             flip=RNG.random() < 0.5)
    for (sgn, hang) in sides:
        n_h = int(L * 4.5 * density)
        for i in range(n_h):
            al = a0 + RNG.uniform(0.02, 0.98) * L
            prof = math.sin(PI * (al - a0) / L) ** 0.5
            hl = hang * prof * RNG.uniform(0.35, 1.0)
            y = ytop + 0.12
            k = 0
            while hl > 0.12 and k < 4:
                sz = RNG.uniform(0.32, 0.46)
                off = sgn * (half + 0.05 + RNG.uniform(0.0, 0.12))
                nv = nrm(On(sgn) + rand_dir() * 0.35)
                upv = nrm(-UP + rand_dir() * 0.35)
                card(acc, P(al + RNG.uniform(-0.05, 0.05), off, y), nv, upv, sz, sz,
                     cells[RNG.randrange(len(cells))], 0.4, 0.95, anchor=0.0, flip=RNG.random() < 0.5)
                y -= sz * 0.7
                hl -= sz * 0.7
                k += 1
    # woody stems along the top + core mass
    pts = np.array([P(a0 + L * f, RNG.uniform(-0.05, 0.05), ytop + 0.07 + 0.05 * math.sin(PI * f)) for f in np.linspace(0, 1, 7)])
    tube(acc, pts, np.full(7, 0.018), 4, lin('#5a4a38'), 0.2, smooth=False)
    nb = max(1, int(L / 0.55))
    for i in range(nb):
        al = a0 + L * (i + 0.5) / nb + RNG.uniform(-0.1, 0.1)
        prof = math.sin(PI * (al - a0) / L) ** 0.4
        hh = mound * 0.3 * prof * RNG.uniform(0.7, 1.1)
        ll = L / nb * 0.55
        cc = P(al, RNG.uniform(-0.03, 0.03), ytop + 0.06 + hh * 0.5)
        R = np.array([half * 0.9, hh * 0.6 + 0.03, ll]) if axis == 'z' else np.array([ll, hh * 0.6 + 0.03, half * 0.9])
        ellipsoid(acc, cc, R, lambda v: lin('#24341a') * RNG.uniform(0.85, 1.15), 0.25, seg=8, rings=4,
                  jitter=0.15, flat_bottom=ytop + 0.065)


def climber(acc, x0, z0, x1, z1, gy, top, cells, axis_off):
    """bougainvillea trunk climbing from the bed up a wall face to its top (woody stems)."""
    for k in range(3):
        pts = []
        for f in np.linspace(0, 1, 7):
            pts.append(np.array([x0 + (x1 - x0) * f + RNG.uniform(-0.04, 0.04), gy - 0.02 + (top - gy) * f,
                                 z0 + (z1 - z0) * f + RNG.uniform(-0.06, 0.06)]) + axis_off)
        tube(acc, np.array(pts), np.linspace(0.03, 0.012, 7), 5, lin('#5c4c3a'), 0.12 * np.linspace(0, 1, 7),
             smooth=False)


# ================================================================================================
# grass tufts
# ================================================================================================
def tuft(acc, x, z, s=1.0, gy=None):
    gy = ground_y(x, z) if gy is None else gy
    a = RNG.uniform(0, PI)
    w = RNG.uniform(0.14, 0.24) * s
    h = RNG.uniform(0.08, 0.17) * s
    lean = rand_dir() * 0.25
    for k in range(2):
        n = np.array([math.cos(a + k * PI / 2), 0, math.sin(a + k * PI / 2)])
        card(acc, np.array([x, gy - 0.008, z]), n, nrm(UP + lean), w, h, 'grass', 0.0, 0.55, anchor=0.0,
             push=False, flip=RNG.random() < 0.5)


def lawn_poly_default():
    """old-page lawn outline (beziers sampled)."""
    def bez3(p0, p1, p2, p3, n=12):
        return [tuple((1 - t) ** 3 * np.array(p0) + 3 * (1 - t) ** 2 * t * np.array(p1) + 3 * (1 - t) * t * t * np.array(p2)
                      + t ** 3 * np.array(p3)) for t in np.linspace(0, 1, n)]

    def bez2(p0, p1, p2, n=8):
        return [tuple((1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t * t * np.array(p2))
                for t in np.linspace(0, 1, n)]
    P = bez3((-5.8, 9.9), (-3.6, 8.1), (1.1, 7.8), (3.5, 8.5)) + bez2((3.5, 8.5), (4.5, 8.9), (4.5, 10))[1:]
    P += [(4.5, 14.3)] + bez3((4.5, 14.3), (4.5, 15.2), (2.45, 15.1), (2.45, 16.1))[1:]
    P += [(2.45, 19.3), (-5.8, 19.3)]
    return P


def grass(acc):
    poly = LAWN or lawn_poly_default()
    n = len(poly)
    pts = []
    for i in range(n):
        ax, az = poly[i]
        bx, bz = poly[(i + 1) % n]
        L = math.hypot(bx - ax, bz - az)
        if L < 1e-6:
            continue
        tx, tz = (bx - ax) / L, (bz - az) / L
        nx, nz = tz, -tx
        mx, mz = (ax + bx) / 2, (az + bz) / 2
        if not in_poly(mx + nx * 0.05, mz + nz * 0.05, poly):
            nx, nz = -nx, -nz
        k = int(L / 0.07)
        for j in range(k):
            f = (j + RNG.uniform(0, 1)) / max(1, k)
            off = RNG.uniform(0.0, 0.16) ** 1.3
            pts.append((ax + (bx - ax) * f + nx * (off + 0.02), az + (bz - az) * f + nz * (off + 0.02),
                        RNG.uniform(0.8, 1.25)))
    # rims of the soil beds + bases of the steps
    for (hx, hz, r) in HOLES:
        for j in range(int(2 * PI * r / 0.06)):
            a = RNG.uniform(0, 2 * PI)
            rr0 = r + RNG.uniform(0.01, 0.12)
            pts.append((hx + math.cos(a) * rr0, hz + math.sin(a) * rr0, RNG.uniform(0.9, 1.3)))
    # sparse taller patches inside the lawn
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    k = 0
    while k < 14:
        x, z = RNG.uniform(min(xs), max(xs)), RNG.uniform(min(zs), max(zs))
        if in_poly(x, z, poly):
            for j in range(RNG.randint(3, 7)):
                pts.append((x + RNG.gauss(0, 0.12), z + RNG.gauss(0, 0.12), RNG.uniform(0.6, 0.95)))
            k += 1
    # around the bench legs and along the bottom of the steps
    for (bx, bz, w, d) in ((-1.0, 18.72, 1.7, 0.5), (-3.2, 12.6, 1.7, 0.5)):
        for j in range(26):
            pts.append((bx + RNG.uniform(-w / 2, w / 2), bz + RNG.choice((-1, 1)) * RNG.uniform(0.25, 0.4),
                        RNG.uniform(0.8, 1.2)))
    for j in range(30):
        pts.append((2.48 + RNG.uniform(0.0, 0.1), RNG.uniform(16.0, 19.3), RNG.uniform(0.9, 1.3)))
    for (x, z, s) in pts:
        if not in_poly(x, z, poly):
            continue
        if any((x - hx) ** 2 + (z - hz) ** 2 < r * r for hx, hz, r in HOLES):
            continue
        if hits([(x, 0.05, z)], 0.04, ground=False):
            continue
        tuft(acc, x, z, s, gy=GY['lawn'])
    return len(pts)


# ================================================================================================
# string lights on the palm by the steps
# ================================================================================================
def string_lights(acc_cable, P, rad, mats):
    """spiral of clear festoon bulbs up one trunk: cable (veg) + bulbs (bake, emissive)."""
    k = len(P)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    H = s[-1]
    T, N, Bn = frames_along(P)
    y0, y1, turns = 0.38, 0.93 * H, 3.3
    m = 140
    ss = np.linspace(y0, y1, m)
    th = np.linspace(0, turns * 2 * PI, m) + 0.6
    cen = np.stack([np.interp(ss, s, P[:, j]) for j in range(3)], 1)
    Ni = nrm(np.stack([np.interp(ss, s, N[:, j]) for j in range(3)], 1))
    Bi = nrm(np.stack([np.interp(ss, s, Bn[:, j]) for j in range(3)], 1))
    ri = np.interp(ss, s, rad) * 1.04 + 0.012
    outw = np.cos(th)[:, None] * Ni + np.sin(th)[:, None] * Bi
    wire = cen + outw * ri[:, None]
    tube(acc_cable, wire, np.full(m, 0.003), 4, lin('#1c1b19'), 0.05 + 0.15 * (ss / H) ** 2, smooth=False)
    bulbs = Acc()
    nb = 26
    idx = np.linspace(3, m - 4, nb).astype(int)
    out = []
    for n_, i in enumerate(idx):
        o = outw[i]
        sock = wire[i] + o * 0.012
        c = sock + o * 0.02 - UP * 0.05
        tube(bulbs, np.array([sock + UP * 0.005, sock - UP * 0.022 + o * 0.01]), np.array([0.008, 0.008]), 5,
             lin('#1e1e1e'), 0.0, mi=1, cap=True)
        ellipsoid(bulbs, c, (0.023, 0.027, 0.023), lin('#f3ead8'), 0.0, seg=8, rings=5, mi=0)
        out.append(c)
        if n_ % 2 == 0:
            lib.add_glow(float(c[0]), float(c[1]), float(c[2]), '#ffcf86', 0.3, ('tarde', 'noche'))
    ob = bulbs.obj('veg_bombillas', mats, kind='bake')
    if ob is not None:
        ob['dens'] = 0.3
    return out


# ================================================================================================
# materials
# ================================================================================================
def make_mats():
    M = {}
    M['vc'] = material('veg_vc', atlas='veg', rough=0.55, base=lambda nb: nb.mix(
        1.0, nb.attr('vc', 'Color'), nb.ramp(nb.noise(nb.pos(), 7.0, 3), [(0.3, '#d2d2d2'), (0.7, '#ffffff')]),
        blend='MULTIPLY'))
    M['tex'] = material('veg_hojas', atlas='veg', rough=0.6,
                        base=lambda nb: nb.image(TEX, nb.uv(), out='Color'),
                        alpha=lambda nb: nb.image(TEX, nb.uv(), out='Alpha'))
    M['bulb'] = material('veg_bombilla', base='#f3ead8', rough=0.1, atlas='ext', emit='#ffb050', emit_strength=5.0,
                         emit_moods=('tarde', 'noche'))
    M['black'] = material('veg_casquillo', base='#1e1e1e', rough=0.4, atlas='ext')
    return M


def plant_pot(acc, x, y, z, r, kind):
    """fill a pot whose soil is at y (rim radius r)."""
    if kind == 'sansevieria':
        sansevieria(acc, x, y, z, s=min(1.0, r / 0.2))
    elif kind == 'geranio':
        C = np.array([x, y + 0.2, z])
        foliage(acc, C, np.array([r * 1.25, 0.2, r * 1.25]), 'geranio', density=3.0, size=0.26, bottom=y,
                wind=(0.1, 0.6), core_col='#26401c', inner=0.5, flat_y=y + 0.01)
    elif kind == 'aloe':
        aloe(acc, x, z, s=r / 0.3, gy=y, kind='aloe', n=12)
    elif kind == 'agave':
        aloe(acc, x, z, s=r / 0.28, gy=y, kind='agave', n=12)
    else:   # echeveria cluster
        n = max(1, int((r / 0.07) ** 2 * 0.8))
        for i in range(n):
            a = RNG.uniform(0, 6.28)
            q = r * 0.62 * math.sqrt(RNG.uniform(0, 1))
            echeveria(acc, x + math.cos(a) * q, y + 0.005, z + math.sin(a) * q, s=RNG.uniform(0.8, 1.2))


POT_KIND = [((-0.25, 5.95), 'geranio'), ((0.55, 5.85), 'sansevieria'), ((3.35, -1.1), 'sansevieria'),
            ((-2.4, 2.45), 'sansevieria'), ((5.25, 9.45), 'aloe'), ((3.62, 6.0), 'echeveria'),
            ((4.95, 16.3), 'echeveria')]


def neighbour_areas():
    """lib.NOTES['neighbour_gardens'] (m_entorno) -> list of (polygon [(x,z)], ground y). Tolerant parser."""
    ng = lib.NOTES.get('neighbour_gardens')
    out = []
    if not ng:
        return out
    items = ng.values() if isinstance(ng, dict) else ng
    for it in items:
        try:
            y = 0.0
            poly = None
            if isinstance(it, dict):
                y = float(it.get('y', it.get('ground_y', 0.0)))
                if 'poly' in it or 'pts' in it or 'outline' in it:
                    poly = [tuple(map(float, p[:2])) for p in (it.get('poly') or it.get('pts') or it.get('outline'))]
                elif 'rect' in it:
                    x0, z0, x1, z1 = map(float, it['rect'][:4])
                    poly = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
            elif isinstance(it, (list, tuple)) and len(it) >= 4 and all(isinstance(v, (int, float)) for v in it):
                x0, z0, x1, z1 = map(float, it[:4])
                y = float(it[4]) if len(it) > 4 else 0.0
                poly = [(min(x0, x1), min(z0, z1)), (max(x0, x1), min(z0, z1)), (max(x0, x1), max(z0, z1)),
                        (min(x0, x1), max(z0, z1))]
            elif isinstance(it, (list, tuple)) and len(it) >= 3 and isinstance(it[0], (list, tuple)):
                poly = [tuple(map(float, p[:2])) for p in it]
                if len(it[0]) > 2:
                    y = float(it[0][2]) if len(it[0]) == 3 and False else y
            if poly and len(poly) >= 3:
                out.append((poly, y))
        except Exception:
            continue
    return out


def poly_area(poly):
    a = 0.0
    for i in range(len(poly)):
        x0, z0 = poly[i - 1]
        x1, z1 = poly[i]
        a += x0 * z1 - x1 * z0
    return abs(a) / 2


def sample_in(poly, margin=0.6, tries=200):
    xs = [p[0] for p in poly]
    zs = [p[1] for p in poly]
    for _ in range(tries):
        x, z = RNG.uniform(min(xs), max(xs)), RNG.uniform(min(zs), max(zs))
        if in_poly(x, z, poly) and all(in_poly(x + dx, z + dz, poly) for dx, dz in
                                       ((margin, 0), (-margin, 0), (0, margin), (0, -margin))):
            return x, z
    return None


def tris_of(acc):
    return sum(len(f) - 2 for f in acc.faces)


OUR = (-6.75, 6.75, -7.1, 19.76)     # our plot (outer wall faces)


def neighbours(acc, budget=26000):
    """trees + shrubs in the neighbours' open ground, climbers on their street walls, street trees."""
    if not AREAS:
        for (x, z, h, cr, c) in ((7.7, -4.4, 4.3, 1.5, 'ficus'), (7.75, 11.6, 3.7, 1.3, 'pitos'),
                                 (-7.6, -7.4, 3.5, 1.2, 'ficus')):
            tree(acc, x, z, h, cr, (c,), gy=0.0, density=2.0, size=0.5)
        for (x, z) in ((-7.7, -4.6), (-7.8, 9.5), (-7.6, 12.4), (-7.7, 15.2), (-7.8, 18.2), (7.7, -1.6),
                       (7.8, 1.0), (7.6, 3.2), (7.7, 8.2), (7.8, 15.4), (7.6, 17.9), (-4.6, -8.0), (-1.6, -8.1),
                       (1.6, -8.0), (4.6, -8.1)):
            shrub(acc, x, z, RNG.uniform(1.0, 1.4), RNG.uniform(1.4, 2.1),
                  (('pitos',), ('olea',), ('ficus',), ('jazmin',))[RNG.randrange(4)], gy=0.0, density=2.0)
        return
    # keep the neighbour palms' trunks clear
    for (x, z) in ((-7.75, 6.6), (7.8, -6.2)):
        EXTRA_OBST.append((x - 0.6, x + 0.6, -1, 3.0, z - 0.6, z + 0.6))
    # agreed old-page trees, when they fall in open ground
    for (x, z, h, cr, c) in ((7.7, -4.4, 4.3, 1.5, 'ficus'), (7.75, 11.6, 3.7, 1.3, 'pitos'),
                             (-7.6, -7.4, 3.5, 1.2, 'ficus')):
        if any(in_poly(x, z, poly) for poly, y in AREAS):
            tree(acc, x, z, h, cr, (c,), density=2.0, size=0.5)
            EXTRA_OBST.append((x - 0.3, x + 0.3, -1, 1.5, z - 0.3, z + 0.3))

    def near_ours(px, pz):
        cx = min(max(px, OUR[0]), OUR[1])
        cz = min(max(pz, OUR[2]), OUR[3])
        return math.hypot(px - cx, pz - cz)
    order = sorted(AREAS, key=lambda a: near_ours(sum(p[0] for p in a[0]) / len(a[0]), sum(p[1] for p in a[0]) / len(a[0])))
    for poly, y in order:
        if tris_of(acc) > budget:
            break
        A = poly_area(poly)
        cx = sum(p[0] for p in poly) / len(poly)
        cz = sum(p[1] for p in poly) / len(poly)
        dist = near_ours(cx, cz)
        near = dist < 9.0
        # shrubs along the edges that run against our garden walls (seen over the wall tops)
        if near:
            n = len(poly)
            for i in range(n):
                ax, az = poly[i - 1]
                bx, bz = poly[i]
                mx, mz = (ax + bx) / 2, (az + bz) / 2
                if near_ours(mx, mz) > 0.4:
                    continue
                L = math.hypot(bx - ax, bz - az)
                tx, tz = (bx - ax) / max(L, 1e-6), (bz - az) / max(L, 1e-6)
                nx, nz = -tz, tx
                if not in_poly(mx + nx * 0.3, mz + nz * 0.3, poly):
                    nx, nz = -nx, -nz
                k = int(L / 2.3)
                for j in range(k):
                    f = (j + 0.5 + RNG.uniform(-0.2, 0.2)) / k
                    x = ax + (bx - ax) * f + nx * 0.75
                    z = az + (bz - az) * f + nz * 0.75
                    if not in_poly(x, z, poly) or hits([(x, y + 0.8, z)], 0.5, ground=False):
                        continue
                    shrub(acc, x, z, RNG.uniform(1.0, 1.4), RNG.uniform(1.5, 2.3),
                          (('pitos',), ('olea',), ('ficus',), ('jazmin',), ('hibisco',))[RNG.randrange(5)],
                          gy=y, density=2.0)
        nt = int(A / (30.0 if near else 55.0))
        nt = min(nt, 3 if near else 2)
        for k in range(nt):
            q = sample_in(poly, 1.5)
            if not q or hits([(q[0], y + 1.0, q[1])], 1.2, ground=False):
                continue
            if near:
                tree(acc, q[0], q[1], RNG.uniform(3.4, 4.8), RNG.uniform(1.2, 1.7), (('ficus',), ('pitos',))[k % 2],
                     gy=y, density=2.6, size=0.55)
            else:
                tree(acc, q[0], q[1], RNG.uniform(3.6, 5.5), RNG.uniform(1.4, 2.0), (('ficus',), ('pitos',))[k % 2],
                     gy=y, density=1.8, size=0.8)
            EXTRA_OBST.append((q[0] - 0.3, q[0] + 0.3, -1, y + 1.5, q[1] - 0.3, q[1] + 0.3))
    # bougainvillea on the neighbours' street walls
    for wc in (lib.NOTES.get('wall_climbers') or []):
        try:
            x0, yt, z0, x1, z1 = (float(v) for v in wc[:5])
        except Exception:
            continue
        if abs(z1 - z0) < abs(x1 - x0):
            EXTRA_OBST.append((min(x0, x1) - 0.3, max(x0, x1) + 0.3, -1, yt, (z0 + z1) / 2 - 0.17, (z0 + z1) / 2 + 0.17))
            drape(acc, 'x', (z0 + z1) / 2, min(x0, x1), max(x0, x1), yt, 0.17, sides=((1, 0.9), (-1, 0.4)))
        else:
            EXTRA_OBST.append(((x0 + x1) / 2 - 0.17, (x0 + x1) / 2 + 0.17, -1, yt, min(z0, z1) - 0.3, max(z0, z1) + 0.3))
            drape(acc, 'z', (x0 + x1) / 2, min(z0, z1), max(z0, z1), yt, 0.17, sides=((1, 0.9), (-1, 0.4)))
    for st in (lib.NOTES.get('street_trees') or []):
        try:
            x, y, z = float(st[0]), float(st[1]), float(st[2])
            h = float(st[3]) if len(st) > 3 else 5.0
        except Exception:
            continue
        tree(acc, x, z, h, h * 0.32, ('ficus',), gy=y, density=1.4, size=0.75)


# ================================================================================================
def build():
    lib.seed(5150)
    RNG.seed(5150)
    global LAWN
    ensure_texture()
    # --- read what the other modules told us (all optional) ---
    gyn = lib.NOTES.get('ground_y') or {}
    for k in GY:
        if k in gyn:
            GY[k] = float(gyn[k])
    if 'lawn_y' in lib.NOTES:
        GY['lawn'] = float(lib.NOTES['lawn_y'])
    LAWN = [tuple(p[:2]) for p in lib.NOTES.get('lawn', [])] if lib.NOTES.get('lawn') else []
    if not lib.NOTES.get('ground_y'):          # no m_jardin: proxy ground (2 cm slab)
        for k in GY:
            GY[k] = 0.02
    if lib.NOTES.get('lawn_holes'):
        HOLES[:] = [tuple(h[:3]) for h in lib.NOTES['lawn_holes']]
    if lib.NOTES.get('picon'):
        PICON[:] = [tuple(p[:4]) for p in lib.NOTES['picon']]
    EXTRA_OBST.clear()
    _OB['n'] = -1
    AREAS[:] = neighbour_areas()
    M = make_mats()
    mats = [M['vc'], M['tex']]

    def newobj(name, fn, *a, wind=0.5, **kw):
        acc = Acc()
        r = fn(acc, *a, **kw)
        acc.obj(name, mats, wind=wind)
        return r

    def trunk_obst(tops, hmax=2.2):
        for (P, rad) in tops:
            for i in range(0, len(P) - 1, 2):
                if P[i][1] > hmax:
                    break
                r = rad[i] + 0.02
                EXTRA_OBST.append((P[i][0] - r, P[i][0] + r, P[i][1] - 0.2, P[i][1] + 0.3, P[i][2] - r, P[i][2] + r))

    # --- palms (old-page positions; pygmy date palms) ---
    acc = Acc()
    tops = palm(acc, 1.45, 17.75, [(3.3, .35, 2.6, .1), (2.6, .5, 4.0, .09)], nf=(16, 19))
    trunk_obst(tops)
    cable = Acc()
    string_lights(cable, tops[0][0], tops[0][1], [M['bulb'], M['black']])
    acc.obj('veg_palmera_escalera', mats)
    cable.obj('veg_luces_cable', mats, wind=0.1)
    P0 = tops[0][0]
    for f, w in ((0.42, 5.0), (0.72, 5.0)):
        i = int(f * (len(P0) - 1))
        lib.lamp(float(P0[i][0] + 0.16), float(P0[i][1]), float(P0[i][2] + 0.12), '#ffb060', w, radius=0.1,
                 moods=('tarde', 'noche'), name='veg_luces_palmera')
    for (nm, x, z, tr) in (('oeste', -6.05, 12.0, [(4.3, .3, 1.0, .11), (3.6, .45, 2.3, .1), (2.9, .6, -.4, .09)]),
                           ('este', 5.85, 7.6, [(3.8, .35, -2.0, .1), (3.1, .5, -.8, .09)]),
                           ('casa', -5.3, -2.4, [(3.1, .3, .6, .1)])):
        acc = Acc()
        trunk_obst(palm(acc, x, z, tr))
        acc.obj('veg_palmera_' + nm, mats)
    acc = Acc()
    palm(acc, -7.75, 6.6, [(7.0, .15, .5, .17)], Pp=PALM_TALL, nf=(20, 24), tall=True, dead=3)
    acc.obj('veg_palmera_vecina_o', mats)
    acc = Acc()
    palm(acc, 7.8, -6.2, [(6.2, .2, -.6, .16)], Pp=PALM_TALL, nf=(19, 22), tall=True, dead=3)
    acc.obj('veg_palmera_vecina_e', mats)
    # --- cycas ---
    for i, (x, z, s) in enumerate(((1.9, 15.2, 1.0), (5.65, 17.6, 1.15), (-4.95, 3.2, 0.95))):
        newobj('veg_cica_%d' % (i + 1), cycas, x, z, s, wind=0.3)
        EXTRA_OBST.append((x - 0.2 * s, x + 0.2 * s, -1, 0.45 * s, z - 0.2 * s, z + 0.2 * s))
    # --- ponytail palm against the street wall by the steps (photo 20) + fern at the palm's foot ---
    newobj('veg_pata_elefante', beaucarnea, 2.0, 18.98)
    EXTRA_OBST.append((1.62, 2.38, -1, 1.5, 18.6, 19.36))
    newobj('veg_helecho', fern, 0.98, 18.02, 0.9)
    # --- lemon tree ---
    acc = Acc()
    tree(acc, -4.95, 18.05, 2.45, 0.85, ('limon',), trunks=3, fruit='#e9c434', nfruit=26, density=5.0, size=0.36)
    acc.obj('veg_limonero', mats)
    # --- shrubs along the walls (old-page positions) ---
    SH = [(-5.98, 6.3, 0.9, 1.1, 1.0, ('pitos',)), (-5.98, 7.9, 0.9, 1.5, 1.1, ('olea',)),
          (-5.98, 9.95, 0.8, 1.0, 0.85, ('pitos',)), (-6.0, 13.85, 0.85, 1.2, 1.1, ('jazmin',)),
          (-6.0, 15.6, 0.85, 1.6, 1.2, ('olea', 'olea_flor')), (-6.0, 17.2, 0.85, 1.2, 1.0, ('pitos',)),
          (5.95, -6.1, 0.95, 2.0, 1.3, ('olea',)), (5.95, -4.3, 0.95, 1.5, 1.25, ('hibisco',)),
          (5.95, -2.6, 0.95, 2.1, 1.35, ('olea', 'olea_flor')), (5.95, -0.8, 0.95, 1.4, 1.2, ('hibisco',)),
          (5.95, 1.0, 0.95, 2.2, 1.4, ('olea',)), (5.95, 2.8, 0.95, 1.5, 1.25, ('hibisco',)),
          (5.95, 4.6, 0.95, 2.0, 1.35, ('olea', 'olea_flor')),
          (5.95, 16.35, 0.85, 1.3, 0.95, ('hibisco',)), (6.0, 18.95, 0.8, 1.5, 0.85, ('hibisco',)),
          (-5.95, -5.9, 0.9, 1.2, 1.1, ('pitos',))]
    acc = Acc()
    for (x, z, w, h, d, cells) in SH:
        shrub(acc, x, z, w, h, cells, d=d)
    acc.obj('veg_arbustos', mats, wind=0.5)
    # --- bougainvillea: west wall top (+ magenta bush behind the house) and the street wall ---
    acc = Acc()
    drape(acc, 'z', -6.6, -1.5, 5.1, 1.755, 0.175, sides=((1, 0.95), (-1, 0.5)))
    climber(acc, -6.25, 1.6, -6.35, 1.9, GY['picon'], 1.75, None, np.array([0.0, 0, 0]))
    drape(acc, 'z', -6.6, -4.9, -3.1, 1.755, 0.175, sides=((1, 1.2), (-1, 0.4)), density=1.1)
    shrub(acc, -6.05, -4.0, 0.75, 1.4, ('buganvilla', 'buganvilla2'), d=1.4)
    drape(acc, 'x', 19.605, -6.4, -3.6, 2.655, 0.18, sides=((1, 1.05), (-1, 0.32)))
    climber(acc, -6.2, 19.28, -6.0, 19.3, GY['picon'], 2.62, None, np.array([0.0, 0, 0]))
    acc.obj('veg_buganvillas', mats, wind=0.5)
    # --- aloes + small succulents in the picon beds ---
    acc = Acc()
    for (x, z, s) in ((-4.6, -5.6, 1.1), (-5.2, -0.4, 1.0), (-4.6, 1.7, 1.15), (-5.85, 0.9, 0.9),
                      (-5.6, 4.5, 1.05), (-4.6, -3.6, 0.95), (-5.85, -1.6, 0.9), (6.1, 6.55, 0.85)):
        aloe(acc, x, z, s, kind='aloe' if RNG.random() < 0.6 else 'agave')
    for (x, z) in ((-4.75, -4.65), (-5.0, 0.55), (-4.55, 3.55), (6.15, 7.15), (4.85, 18.95), (-4.5, -6.3),
                   (-5.7, 2.6), (6.0, 15.95)):
        for i in range(RNG.randint(3, 6)):
            xx, zz = x + RNG.uniform(-0.2, 0.2), z + RNG.uniform(-0.2, 0.2)
            if not hits([(xx, 0.06, zz)], 0.06, ground=False):
                echeveria(acc, xx, ground_y(xx, zz) + 0.002, zz, RNG.uniform(0.8, 1.4))
    acc.obj('veg_suculentas', mats, wind=0.1)
    # --- potted plants (m_jardin pot notes [x, rim y, z, r], else the old-page pots) ---
    acc = Acc()
    pots = lib.NOTES.get('pots') or [[-0.25, 0.38, 5.95, 0.18], [0.55, 0.38, 5.85, 0.18], [3.35, 0.48, -1.1, 0.18],
                                     [-2.4, 0.5, 2.45, 0.19]]
    for i, p in enumerate(pots):
        x, y, z, r = (float(v) for v in p[:4])
        kind = None
        for (q, k) in POT_KIND:
            if abs(q[0] - x) < 0.3 and abs(q[1] - z) < 0.3:
                kind = k
        kind = kind or ('sansevieria', 'geranio', 'aloe', 'echeveria')[i % 4]
        plant_pot(acc, x, y - 0.03, z, r, kind)
    acc.obj('veg_macetas', mats, wind=0.3)
    # --- neighbour trees + shrubs (m_entorno's open ground if it tells us, else the old-page spots) ---
    acc = Acc()
    neighbours(acc)
    acc.obj('veg_vecinos', mats, wind=0.4)
    # --- grass tufts along the lawn edge, the soil beds and in taller patches ---
    newobj('veg_cesped', grass, wind=0.4)
    lib.NOTES['veg'] = {'tex': 'tex/hojas.png', 'cells': {k: list(cell_uv(k, 0)) for k in CELL}}
