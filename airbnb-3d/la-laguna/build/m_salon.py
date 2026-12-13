"""m_salon - living room + kitchen + hall furnishing of the La Laguna guest apartment.

Prefix / tag: sal_   Atlas: 'int' for everything (glass panes kind='glass', plant leaves kind='veg').
Photos matched: 07 11 15 18 21 22 25 27 28 30 31 32 (living room + kitchen), 08 36 (hall).

Layout (web coords, floor FL = 0.15, ceiling 2.95) - wall faces this module furnishes against:
  living room: west x=-3.48 (kitchen run), east x=0.20 (z>-1.5) / 0.24 (z<-1.72), south z=1.88,
               north z=-3.50 (black accent wall x -2.41..0.24, glazed hall door x -3.35..-2.45)
  hall:        z -4.89..-3.62, x -3.48..0.24, open alcove x -3.48..-2.31 up to z=-6.28
Openings respected: west-wall window z -3.2..-2.4 (sill y 1.25), south-wall window x -3.3..-2.55 (the
fridge stands in front of it, as in the real flat), east-wall window z -0.6..0.6 (dining table under it).
The glazed mahogany vitrine of photos 28/31 stands in the SE corner on the south wall, just east of the
entrance door (x -0.66..-0.06, back on z=1.88), under the TV on the east wall.
Ceiling-hung pieces (fan, paper lanterns) are grp='ceil' so they disappear with the ceilings in the cutaway.

Everything is built here; nothing is imported from other m_* modules. Extra textures (figurative prints,
rugs) are drawn with PIL into build/tex/sal_*.png on first build (deterministic).
Set SAL_CTX=1 to add preview-only context (accent paint, skirting, doors) when previewing with _proxy_casa
(objects kind='helper', never exported); not needed with the real m_casa.
"""
import os, math, random
import numpy as np
import bpy, bmesh
from mathutils import Vector, Matrix, noise as mnoise
import lib
from lib import material, lamp, PI

FL, TOP = 0.15, 2.95
HERE = os.path.dirname(os.path.abspath(__file__))
TEXD = os.path.join(HERE, 'tex')
TEXV = 3
RND = random.Random(5)


def rr(a, b):
    return RND.uniform(a, b)


# =================================================================================================
# geometry kit: build meshes in WEB local coordinates, one object per piece of furniture
# =================================================================================================
class MB:
    """Mesh builder. Points are web (x, y-up, z-south) local coords; a current transform (web-space
    4x4 Matrix) can be pushed for sub-parts. face(..., out=v) orients the face so its normal points
    along v (web vector) - every primitive passes an outward hint so the bake never sees flipped faces."""

    def __init__(self, name):
        self.name = name
        self.v = []
        self.f = []
        self.mats = []
        self.M = Matrix.Identity(4)
        self._stack = []

    def push(self, M):
        self._stack.append(self.M)
        self.M = self.M @ M

    def pop(self):
        self.M = self._stack.pop()

    def mi(self, m):
        for i, x in enumerate(self.mats):
            if x is m:
                return i
        self.mats.append(m)
        return len(self.mats) - 1

    def add(self, p):
        self.v.append((self.M @ Vector((p[0], p[1], p[2]))).to_tuple())
        return len(self.v) - 1

    def d(self, o):
        return (self.M.to_3x3() @ Vector(o)).to_tuple()

    def face(self, idx, mat, out=None, uv=None, smooth=False, col=None, longu=True, local_out=True):
        if out is not None and local_out:
            out = self.d(out)
        self.f.append((tuple(idx), self.mi(mat), out, uv, smooth, col, longu))

    # ---------------------------------------------------------------- primitives
    def box(self, x0, x1, y0, y1, z0, z1, mat, skip='', smooth=False, uvs=None, col=None, fmat=None):
        c = [self.add(p) for p in ((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
                                   (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))]
        F = {'x': ((0, 4, 7, 3), (-1, 0, 0)), 'X': ((1, 2, 6, 5), (1, 0, 0)),
             'y': ((0, 1, 5, 4), (0, -1, 0)), 'Y': ((3, 7, 6, 2), (0, 1, 0)),
             'z': ((0, 3, 2, 1), (0, 0, -1)), 'Z': ((4, 5, 6, 7), (0, 0, 1))}
        for k, (q, o) in F.items():
            if k in skip:
                continue
            uv = None
            if uvs and k in uvs:
                uv = uvs[k]
            self.face([c[i] for i in q], (fmat or {}).get(k, mat), out=o, smooth=smooth, uv=uv,
                      col=(col.get(k) if isinstance(col, dict) else col))

    def quad(self, pts, mat, out, uv=None, smooth=False, col=None, longu=True):
        ids = [self.add(p) for p in pts]
        self.face(ids, mat, out=out, uv=uv, smooth=smooth, col=col, longu=longu)

    def rbox(self, cx, y0, cz, w, h, d, r, mat, step=0.08, bulge=None, nz=0.0, nf=7.0, seed=0.0,
             skip='y', smooth=True, deform=None, seg=2, col=None):
        """Rounded ('soft') box: x/z centred, y from y0. r edge radius, bulge={'+y':m,...} pillows the
        flat faces, nz = noise wrinkle amplitude (m). skip: faces to omit ('y' bottom by default).
        deform(p) -> p works on local (x, y-from-bottom, z)."""
        hx, hy, hz = w / 2, h / 2, d / 2
        r = max(1e-4, min(r, hx * 0.98, hy * 0.98, hz * 0.98))
        bulge = bulge or {}

        def axis(half):
            e = [0.0, r * (1 - math.tan(math.pi / 8)), r] if seg == 2 else [0.0, r]
            inner = 2 * (half - r)
            n = max(1, int(math.ceil(inner / step))) if inner > 1e-6 else 0
            pts = [-half + t for t in e]
            pts += [-half + r + inner * i / n for i in range(1, n)] if n else []
            pts += [half - t for t in reversed(e)]
            o = []
            for p in pts:
                if not o or p - o[-1] > 1e-7:
                    o.append(p)
            return o
        AX = (axis(hx), axis(hy), axis(hz))
        HH = (hx, hy, hz)
        cache = {}
        off = Vector((seed * 13.1, seed * 7.7, seed * 3.3))

        def vert(p):
            key = tuple(round(c, 6) for c in p)
            if key in cache:
                return cache[key]
            p = Vector(p)
            inner = Vector([max(-(HH[i] - r), min(HH[i] - r, p[i])) for i in range(3)])
            n = p - inner
            L = n.length
            n = n / L if L > 1e-9 else Vector((0, 1, 0))
            q = inner + n * r
            u = [inner[i] / (HH[i] - r) if HH[i] - r > 1e-6 else 0.0 for i in range(3)]
            for a, nm in enumerate('xyz'):
                for sgn, sk in ((1, '+'), (-1, '-')):
                    B = bulge.get(sk + nm, 0.0)
                    if B and n[a] * sgn > 0:
                        wgt = 1.0
                        for b in range(3):
                            if b != a:
                                wgt *= max(0.0, 1 - u[b] * u[b])
                        q[a] += sgn * B * wgt * (n[a] * sgn) ** 2
            if nz:
                q += n * nz * mnoise.noise(q * nf + off)
            q = Vector((q.x, q.y + hy, q.z))
            if deform:
                q = Vector(deform(q))
            idx = self.add((cx + q.x, y0 + q.y, cz + q.z))
            cache[key] = idx
            return idx
        faces = [  # (fixed axis, sign, axis u, axis v, skip key)
            (0, 1, 1, 2, 'X'), (0, -1, 1, 2, 'x'), (1, 1, 0, 2, 'Y'), (1, -1, 0, 2, 'y'),
            (2, 1, 0, 1, 'Z'), (2, -1, 0, 1, 'z')]
        for fa, sg, au, av, key in faces:
            if key in skip:
                continue
            U, Vv = AX[au], AX[av]
            grid = []
            for a in U:
                row = []
                for b in Vv:
                    p = [0, 0, 0]
                    p[fa] = sg * HH[fa]
                    p[au] = a
                    p[av] = b
                    row.append(vert(p))
                grid.append(row)
            o = [0, 0, 0]
            o[fa] = sg
            for i in range(len(U) - 1):
                for j in range(len(Vv) - 1):
                    self.face((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]), mat,
                              out=tuple(o), smooth=smooth, col=col)

    def grid(self, P, mat, out, uv=None, smooth=True, close_u=False, col=None, keep=None):
        """P[i][j] points; quads between rows i and columns j. out(i, j, centre)->vector or a vector.
        keep(i, j) -> False drops that quad (hidden faces)."""
        ids = [[self.add(p) for p in row] for row in P]
        nr, nc = len(P), len(P[0])
        jmax = nc if close_u else nc - 1
        for i in range(nr - 1):
            for j in range(jmax):
                if keep is not None and not keep(i, j):
                    continue
                j2 = (j + 1) % nc
                q = (ids[i][j], ids[i + 1][j], ids[i + 1][j2], ids[i][j2])
                cen = [sum(P[a][b][k] for a, b in ((i, j), (i + 1, j), (i + 1, j2), (i, j2))) / 4 for k in range(3)]
                o = out(i, j, cen) if callable(out) else out
                fuv = None
                if uv is not None:
                    fuv = [uv[i][j], uv[i + 1][j], uv[i + 1][j2], uv[i][j2]]
                self.face(q, mat, out=o, uv=fuv, smooth=smooth, col=col)

    def lathe(self, cx, y0, cz, prof, mat, n=24, inward=False, cap_top=False, cap_bot=False,
              smooth=True, mats=None, a0=0.0):
        """Surface of revolution about the vertical axis at (cx, cz); prof = [(r, y), ...] (y relative).
        UV: u = angle x max radius (m), v = profile arc length (m). mats: optional per-segment list."""
        rmax = max(p[0] for p in prof) or 0.01
        P, UV = [], []
        acc = 0.0
        for k, (r, y) in enumerate(prof):
            if k:
                acc += math.hypot(r - prof[k - 1][0], y - prof[k - 1][1])
            row, urow = [], []
            for i in range(n + 1):
                a = a0 + 2 * PI * i / n
                row.append((cx + math.cos(a) * r, y0 + y, cz + math.sin(a) * r))
                urow.append((2 * PI * i / n * rmax, acc))
            P.append(row)
            UV.append(urow)
        ids = [[self.add(p) for p in row] for row in P]
        for k in range(len(prof) - 1):
            m = mats[k] if mats else mat
            for i in range(n):
                q = (ids[k][i], ids[k + 1][i], ids[k + 1][i + 1], ids[k][i + 1])
                a = a0 + 2 * PI * (i + 0.5) / n
                rad = (math.cos(a), 0.0, math.sin(a))
                dr = prof[k + 1][0] - prof[k][0]
                dy = prof[k + 1][1] - prof[k][1]
                # profile normal in (r, y): rotate tangent -> (dy, -dr) points outward for upward profiles
                nr_, ny_ = dy, -dr
                if inward:
                    nr_, ny_ = -nr_, -ny_
                o = (rad[0] * nr_, ny_, rad[2] * nr_)
                if abs(nr_) < 1e-9 and abs(ny_) < 1e-9:
                    o = None
                self.face(q, m, out=o, uv=[UV[k][i], UV[k + 1][i], UV[k + 1][i + 1], UV[k][i + 1]],
                          smooth=smooth)
        for cap, k, sgn in ((cap_top, len(prof) - 1, 1), (cap_bot, 0, -1)):
            if cap and prof[k][0] > 1e-5:
                r, y = prof[k]
                c = self.add((cx, y0 + y, cz))
                for i in range(n):
                    a = a0 + 2 * PI * i / n
                    b = a0 + 2 * PI * (i + 1) / n
                    uvq = [(r * math.cos(a), r * math.sin(a)), (r * math.cos(b), r * math.sin(b)), (0, 0)]
                    self.face((ids[k][i], ids[k][i + 1], c), mats[-1] if mats else mat, out=(0, sgn, 0),
                              uv=uvq, smooth=False)

    def cyl(self, cx, y0, cz, r, h, mat, n=16, top=True, bot=False, smooth=True):
        self.lathe(cx, y0, cz, [(r, 0), (r, h)], mat, n=n, cap_top=top, cap_bot=bot, smooth=smooth)

    def tube(self, spine, radii, mat, sides=8, cap0=False, cap1=False, smooth=True, squash=None):
        """Tube along a polyline spine (web points). radii: float or list. squash: (sx, sy) scales the
        section along the frame's N/B axes."""
        sp = [Vector(p) for p in spine]
        n = len(sp)
        if not isinstance(radii, (list, tuple)):
            radii = [radii] * n
        T = []
        for i in range(n):
            a = sp[max(0, i - 1)]
            b = sp[min(n - 1, i + 1)]
            T.append((b - a).normalized())
        ref = Vector((0, 1, 0)) if abs(T[0].y) < 0.9 else Vector((1, 0, 0))
        N = (ref - T[0] * ref.dot(T[0])).normalized()
        rings, uvr = [], []
        acc = 0.0
        sx, sy = squash or (1.0, 1.0)
        for i in range(n):
            if i:
                acc += (sp[i] - sp[i - 1]).length
                N = (N - T[i] * N.dot(T[i])).normalized()
            B = T[i].cross(N)
            row, urow = [], []
            for k in range(sides + 1):
                a = 2 * PI * k / sides
                p = sp[i] + (N * math.cos(a) * sx + B * math.sin(a) * sy) * radii[i]
                row.append(self.add(p))
                urow.append((acc, a * radii[i]))
            rings.append(row)
            uvr.append(urow)
        for i in range(n - 1):
            for k in range(sides):
                c = (sp[i] + sp[i + 1]) / 2
                a = 2 * PI * (k + 0.5) / sides
                Bv = T[i].cross(N)
                o = None
                q = (rings[i][k], rings[i + 1][k], rings[i + 1][k + 1], rings[i][k + 1])
                pv = Vector(self.v[q[0]]) + Vector(self.v[q[2]])
                o = (pv / 2 - (self.M @ c)).to_tuple()
                self.face(q, mat, out=o, uv=[uvr[i][k], uvr[i + 1][k], uvr[i + 1][k + 1], uvr[i][k + 1]],
                          smooth=smooth, local_out=False)
        for cap, i, sg in ((cap0, 0, -1), (cap1, n - 1, 1)):
            if cap:
                c = self.add(sp[i])
                for k in range(sides):
                    self.face((rings[i][k], rings[i][k + 1], c), mat, out=(T[i] * sg).to_tuple(), smooth=False)

    def frame(self, W, H, prof, mat, cy=0.0, mats=None, back=False):
        """Mitred picture frame in a wall-local plane (x along wall, y up, z out of the wall).
        prof = [(a, t)]: a inset from the OUTER edge, t height off the wall; outer edge first.
        UV: u along the side (m), v along the profile (m). mats: per-profile-segment materials."""
        acc = [0.0]
        for k in range(1, len(prof)):
            acc.append(acc[-1] + math.hypot(prof[k][0] - prof[k - 1][0], prof[k][1] - prof[k - 1][1]))
        hw, hh = W / 2, H / 2
        sides = [  # (corner a, corner b) as functions of inset, inward direction
            (lambda a: (-hw + a, cy - hh + a), lambda a: (hw - a, cy - hh + a), (0, 1)),
            (lambda a: (hw - a, cy - hh + a), lambda a: (hw - a, cy + hh - a), (-1, 0)),
            (lambda a: (hw - a, cy + hh - a), lambda a: (-hw + a, cy + hh - a), (0, -1)),
            (lambda a: (-hw + a, cy + hh - a), lambda a: (-hw + a, cy - hh + a), (1, 0))]
        for A, B, inw in sides:
            for k in range(len(prof) - 1):
                a0, t0 = prof[k]
                a1, t1 = prof[k + 1]
                p00, p01 = A(a0), B(a0)
                p10, p11 = A(a1), B(a1)
                da, dt = a1 - a0, t1 - t0
                o = (-dt * inw[0], -dt * inw[1], da)
                L0 = math.hypot(p01[0] - p00[0], p01[1] - p00[1])
                L1 = math.hypot(p11[0] - p10[0], p11[1] - p10[1])
                s0 = (L0 - L1) / 2
                uv = [(0, acc[k]), (s0, acc[k + 1]), (s0 + L1, acc[k + 1]), (L0, acc[k])]
                self.quad([(p00[0], p00[1], t0), (p10[0], p10[1], t1), (p11[0], p11[1], t1), (p01[0], p01[1], t0)],
                          mats[k] if mats else mat, out=o, uv=uv)

    def panel(self, x0, x1, y0, y1, z, mat, out=(0, 0, 1), uv01=True):
        """Single quad facing +z (or -z) in local coords with 0..1 UVs."""
        uv = [(0, 0), (1, 0), (1, 1), (0, 1)] if uv01 else None
        self.quad([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], mat, out=out, uv=uv)

    # ---------------------------------------------------------------- object
    def build(self, x=0.0, y=0.0, z=0.0, ry=0.0, kind='bake', grp='base', dens=1.0):
        if not self.f:
            return None
        bm = bmesh.new()
        bv = [bm.verts.new(lib.V(*p)) for p in self.v]
        uvl = bm.loops.layers.uv.new('UVMap')
        cl = None
        if any(f[5] is not None for f in self.f):
            cl = bm.loops.layers.color.new('Col')
        for idx, mi, out, uv, sm, colv, lu in self.f:
            if len(set(idx)) < 3:
                continue
            try:
                fa = bm.faces.new([bv[i] for i in idx])
            except ValueError:
                continue
            fa.material_index = mi
            fa.smooth = sm
            uvmap = None
            if uv is not None:
                uvmap = {bv[i]: uv[k] for k, i in enumerate(idx)}
            fa.normal_update()
            if out is not None:
                o = lib.V(*out)
                if o.length > 1e-9 and fa.normal.dot(o) < 0:
                    fa.normal_flip()
            if uvmap is not None:
                for l in fa.loops:
                    l[uvl].uv = uvmap.get(l.vert, (0, 0))
            else:
                n = fa.normal
                axn = max(range(3), key=lambda i: abs(n[i]))
                a, b = [(1, 2), (0, 2), (0, 1)][axn]
                pts = [(l.vert.co[a], l.vert.co[b]) for l in fa.loops]
                swap = False
                if lu:
                    ua = max(p[0] for p in pts) - min(p[0] for p in pts)
                    vb = max(p[1] for p in pts) - min(p[1] for p in pts)
                    swap = vb > ua * 1.05
                for l, (p, q) in zip(fa.loops, pts):
                    l[uvl].uv = (q, p) if swap else (p, q)
            if cl is not None:
                c = colv if colv is not None else (1, 1, 1)
                for l in fa.loops:
                    l[cl] = (c[0], c[1], c[2], 1.0)
        bm.normal_update()
        ob = lib._new_obj(self.name, bm, self.mats, x, y, z, ry, kind, grp, dens, 'Escena')
        return ob


def RX(a):
    return Matrix.Rotation(a, 4, 'X')


def RY(a):
    return Matrix.Rotation(a, 4, 'Y')


def RZ(a):
    return Matrix.Rotation(a, 4, 'Z')


def TR(x, y, z):
    return Matrix.Translation((x, y, z))


def mat_window(mb, W, H, m, pw, mat, art, cy=0.0):
    """passe-partout (4 strips, 4 mm thick) inside a frame of moulding width m, opening margin pw,
    with the artwork recessed 1.5 mm behind the mat face. Wall-local coords."""
    x0, x1 = -W / 2 + m - 0.004, W / 2 - m + 0.004
    y0, y1 = cy - H / 2 + m - 0.004, cy + H / 2 - m + 0.004
    ix0, ix1, iy0, iy1 = x0 + pw, x1 - pw, y0 + pw, y1 - pw
    for (a, b, c, d, sk) in ((x0, x1, y0, iy0, 'z'), (x0, x1, iy1, y1, 'z'), (x0, ix0, iy0, iy1, 'zyY'), (ix1, x1, iy0, iy1, 'zyY')):
        mb.box(a, b, c, d, 0.002, 0.006, mat, skip=sk)
    mb.panel(ix0, ix1, iy0, iy1, 0.0045, art)


def offset_poly(pts, d):
    """offset a 2D polyline (counter-clockwise outline -> outward) by d."""
    out = []
    n = len(pts)
    for i in range(n):
        a = Vector(pts[max(0, i - 1)])
        b = Vector(pts[min(n - 1, i + 1)])
        t = (b - a).normalized()
        nn = Vector((t.y, -t.x))
        out.append((pts[i][0] + nn.x * d, pts[i][1] + nn.y * d))
    return out


def resample(pts, step):
    """resample a 2D polyline at roughly constant spacing (keeps corners)."""
    out = [pts[0]]
    for i in range(1, len(pts)):
        a, b = Vector(pts[i - 1]), Vector(pts[i])
        L = (b - a).length
        k = max(1, int(math.ceil(L / step)))
        for j in range(1, k + 1):
            p = a.lerp(b, j / k)
            out.append((p.x, p.y))
    return out


def arc_len(pts):
    acc = [0.0]
    for i in range(1, len(pts)):
        acc.append(acc[-1] + math.dist(pts[i], pts[i - 1]))
    return acc


# =================================================================================================
# textures drawn with PIL (figurative designs that nodes cannot do): tapestry, rugs, prints
# =================================================================================================
def _lowfreq(rs, h, w, cells=6, amp=1.0):
    from PIL import Image
    g = rs.rand(cells, cells)
    im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return (np.asarray(im).astype(np.float32) / 255 - 0.5) * 2 * amp


def _save(name, arr_or_img):
    from PIL import Image
    os.makedirs(TEXD, exist_ok=True)
    p = os.path.join(TEXD, 'sal_%s_v%d.png' % (name, TEXV))
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(np.clip(arr_or_img, 0, 255).astype(np.uint8))
    im.save(p)
    return p


def tex_path(name):
    return os.path.join(TEXD, 'sal_%s_v%d.png' % (name, TEXV))


def _motif(d, cx, cy, s, kind, ink, fill, rs):
    """botanical sampler motif (embroidery look)"""
    lw = max(2, int(s * 0.09))
    if kind == 0:   # sprig with leaves and a flower
        d.line([(cx, cy + s), (cx, cy - s * 0.4)], fill=ink, width=lw)
        for k in range(3):
            yy = cy + s * (0.7 - 0.4 * k)
            for sg in (-1, 1):
                d.ellipse([cx + sg * s * 0.05 - (s * 0.38 if sg < 0 else 0), yy - s * 0.12,
                           cx + sg * s * 0.05 + (s * 0.38 if sg > 0 else 0), yy + s * 0.12], outline=ink, width=lw)
        d.ellipse([cx - s * 0.3, cy - s * 0.95, cx + s * 0.3, cy - s * 0.35], fill=fill, outline=ink, width=lw)
    elif kind == 1:  # tulip
        d.line([(cx, cy + s), (cx, cy)], fill=ink, width=lw)
        d.polygon([(cx - s * 0.4, cy - s * 0.1), (cx - s * 0.25, cy - s * 0.85), (cx, cy - s * 0.45),
                   (cx + s * 0.25, cy - s * 0.85), (cx + s * 0.4, cy - s * 0.1), (cx, cy + s * 0.15)], fill=fill, outline=ink)
        d.arc([cx - s * 0.6, cy + s * 0.2, cx, cy + s * 0.9], 270, 360, fill=ink, width=lw)
        d.arc([cx, cy + s * 0.2, cx + s * 0.6, cy + s * 0.9], 180, 270, fill=ink, width=lw)
    elif kind == 2:  # carnation fan
        d.line([(cx, cy + s), (cx, cy - s * 0.1)], fill=ink, width=lw)
        for k in range(7):
            a = math.radians(200 + k * 20)
            d.line([(cx, cy - s * 0.1), (cx + math.cos(a) * s * 0.8, cy - s * 0.1 + math.sin(a) * s * 0.8)], fill=ink, width=lw)
        d.pieslice([cx - s * 0.5, cy - s * 0.6, cx + s * 0.5, cy + s * 0.4], 200, 340, fill=fill)
    elif kind == 3:  # berry branch
        d.line([(cx - s * 0.7, cy + s * 0.8), (cx + s * 0.6, cy - s * 0.7)], fill=ink, width=lw)
        for k in range(5):
            t = 0.15 + k * 0.17
            px, py = cx - s * 0.7 + t * s * 1.3, cy + s * 0.8 - t * s * 1.5
            d.ellipse([px - s * 0.12 + s * 0.2, py - s * 0.12, px + s * 0.12 + s * 0.2, py + s * 0.12], fill=fill, outline=ink)
            d.ellipse([px - s * 0.3 - s * 0.1, py - s * 0.08, px - s * 0.1, py + s * 0.08], outline=ink, width=lw)
    else:  # rosette
        for k in range(8):
            a = 2 * math.pi * k / 8
            px, py = cx + math.cos(a) * s * 0.45, cy + math.sin(a) * s * 0.45
            d.ellipse([px - s * 0.22, py - s * 0.22, px + s * 0.22, py + s * 0.22], outline=ink, width=lw)
        d.ellipse([cx - s * 0.22, cy - s * 0.22, cx + s * 0.22, cy + s * 0.22], fill=fill, outline=ink)


def make_textures():
    from PIL import Image, ImageDraw, ImageFilter
    os.makedirs(TEXD, exist_ok=True)
    rs = np.random.RandomState(42)
    # ---- tapestry (photos 11/21): pink-beige linen sampler with rows of brownish-red botanical motifs
    if not os.path.exists(tex_path('tapiz')):
        W, H = 1200, 820
        a = np.zeros((H, W, 3), np.float32)
        a[:] = (212, 182, 165)
        a += rs.normal(0, 5, (H, W, 1))
        a += (np.sin(np.arange(W) * 2.3)[None, :, None] * 3)
        a += (np.sin(np.arange(H) * 1.7)[:, None, None] * 3)
        a += _lowfreq(rs, H, W, 5, 9)[..., None]
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([30, 30, W - 31, H - 31], outline=(150, 92, 78), width=5)
        d.rectangle([44, 44, W - 45, H - 45], outline=(170, 115, 98), width=2)
        # central darker panel (seen in photo 11)
        d.rectangle([W * 0.44, H * 0.40, W * 0.60, H * 0.72], fill=(186, 140, 120), outline=(140, 80, 66), width=4)
        cols, rows = 9, 6
        for r_ in range(rows):
            for c_ in range(cols):
                cx = 110 + c_ * (W - 220) / (cols - 1) + rs.uniform(-14, 14)
                cy = 110 + r_ * (H - 220) / (rows - 1) + rs.uniform(-10, 10)
                if W * 0.42 < cx < W * 0.62 and H * 0.38 < cy < H * 0.74:
                    continue
                kind = rs.randint(5)
                ink = tuple(int(v) for v in (rs.uniform(120, 150), rs.uniform(60, 78), rs.uniform(50, 62)))
                fill = tuple(int(v) for v in (rs.uniform(176, 196), rs.uniform(118, 140), rs.uniform(100, 118)))
                _motif(d, cx, cy, rs.uniform(34, 46), kind, ink, fill, rs)
        _motif(d, W * 0.52, H * 0.56, 70, 0, (120, 58, 46), (200, 150, 130), rs)
        im = im.filter(ImageFilter.GaussianBlur(1.1)).resize((600, 410), Image.LANCZOS)
        _save('tapiz', im)
    # ---- Persian (Bukhara) rug 0.85 x 1.35 m, long axis = image height
    if not os.path.exists(tex_path('alfombra')):
        W, H = 340, 540
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        X = (xx + 0.5) / W * 0.85
        Y = (yy + 0.5) / H * 1.35
        a = np.zeros((H, W, 3), np.float32)
        red = np.array((128, 22, 26), np.float32)
        a[:] = red
        dist = np.minimum(np.minimum(X, 0.85 - X), np.minimum(Y, 1.35 - Y))
        navy = np.array((38, 28, 44), np.float32)
        ivory = np.array((206, 186, 152), np.float32)
        dred = np.array((96, 18, 24), np.float32)
        # border: thin bands + main navy band with red/ivory lozenges (kotchak)
        a[(dist > 0.010) & (dist < 0.016)] = ivory
        a[(dist > 0.016) & (dist < 0.022)] = dred
        band = (dist > 0.022) & (dist < 0.088)
        a[band] = navy
        t = np.where(np.minimum(X, 0.85 - X) < np.minimum(Y, 1.35 - Y), Y, X)
        ph = (t / 0.05) % 1.0
        lz = np.abs(ph - 0.5) * 0.05 + np.abs(dist - 0.055)
        a[band & (lz < 0.02)] = (150, 32, 32)
        a[band & (lz < 0.012)] = navy
        a[band & (lz < 0.006)] = ivory
        a[(dist > 0.088) & (dist < 0.093)] = ivory
        a[(dist > 0.093) & (dist < 0.100)] = dred
        a[(dist > 0.100) & (dist < 0.104)] = navy
        field = dist > 0.104
        # faint lattice + scattered small stars in the field
        for k in range(5):
            gy = 0.215 + k * 0.23
            gx = 0.425
            dx = np.abs(X - gx) / 0.205
            dy = np.abs(Y - gy) / 0.095
            d8 = np.maximum(np.maximum(dx, dy), (dx + dy) / 1.38)
            g = field & (d8 < 1.0)
            a[g] = ivory
            a[g & (d8 < 0.94)] = navy
            inner = g & (d8 < 0.88)
            quad = ((X - gx) * (Y - gy)) > 0
            a[inner & quad] = (134, 26, 28)
            a[inner & ~quad] = (52, 34, 50)
            # hooked motif in each quarter (small stepped diamond)
            for sx_ in (-1, 1):
                for sy_ in (-1, 1):
                    qx, qy = gx + sx_ * 0.095, gy + sy_ * 0.042
                    dq = np.abs(X - qx) / 0.04 + np.abs(Y - qy) / 0.022
                    a[inner & (dq < 1.0)] = ivory
                    a[inner & (dq < 0.6)] = (134, 26, 28) if (sx_ * sy_ < 0) else (60, 40, 58)
            dd = dx * 0.205 / 0.06 + dy * 0.095 / 0.035
            a[inner & (dd < 1.0)] = ivory
            a[inner & (dd < 0.7)] = navy
            a[inner & (dd < 0.35)] = (170, 60, 40)
            # minor guls (small crosses) between the main ones and beside them
            if k < 4:
                my = gy + 0.115
                for mx in (gx, gx - 0.21, gx + 0.21):
                    dm = np.abs(X - mx) / 0.045 + np.abs(Y - my) / 0.03
                    a[field & (dm < 1.0)] = navy
                    a[field & (dm < 0.55)] = ivory
                    a[field & (dm < 0.3)] = (150, 34, 30)
        # abrash: slightly different red batches along the length
        abr = 1.0 + 0.06 * np.sin(Y * 9.0 + 1.3) * np.sin(Y * 3.1)
        a *= abr[..., None]
        a *= (1 + _lowfreq(rs, H, W, 7, 0.08))[..., None]
        a += rs.normal(0, 7, (H, W, 1))
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6))
        _save('alfombra', im)
    # ---- patchwork kitchen runner 0.60 x 1.25: 4 x 8 encaustic tiles
    if not os.path.exists(tex_path('patch')):
        T = 64
        W, H = 4 * T, 8 * T
        a = np.zeros((H, W, 3), np.float32)
        u = (np.arange(T) + 0.5) / T * 2 - 1
        x, y = np.meshgrid(u, u)
        r = np.hypot(x, y)
        th = np.arctan2(y, x)
        P = {'red': (190, 58, 46), 'navy': (38, 58, 104), 'ochre': (214, 160, 52), 'teal': (54, 130, 128),
             'black': (36, 34, 38), 'cream': (238, 226, 202), 'sky': (92, 148, 196), 'green': (98, 140, 78),
             'pink': (204, 104, 124), 'orange': (222, 112, 52)}
        pals = [('cream', 'red', 'navy'), ('navy', 'cream', 'ochre'), ('ochre', 'black', 'cream'),
                ('cream', 'teal', 'red'), ('red', 'cream', 'black'), ('sky', 'cream', 'navy'),
                ('cream', 'black', 'orange'), ('green', 'cream', 'red'), ('pink', 'cream', 'navy'),
                ('orange', 'navy', 'cream'), ('cream', 'navy', 'ochre')]
        designs = [
            lambda: (np.abs(x) + np.abs(y) < 0.78, np.abs(x) + np.abs(y) < 0.36),
            lambda: (r < 0.82, (r < 0.52) & (r > 0.3)),
            lambda: (np.minimum.reduce([np.hypot(x - 0.42, y), np.hypot(x + 0.42, y), np.hypot(x, y - 0.42),
                                        np.hypot(x, y + 0.42)]) < 0.4, r < 0.2),
            lambda: ((np.maximum(np.abs(x), np.abs(y)) < 0.55) | (np.abs(x) + np.abs(y) < 0.8), r < 0.24),
            lambda: (((np.floor((x + 1) * 2) + np.floor((y + 1) * 2)) % 2) > 0, r < 0.0),
            lambda: ((np.abs(x) < 0.2) | (np.abs(y) < 0.2), np.minimum.reduce(
                [np.hypot(x - 1, y - 1), np.hypot(x + 1, y - 1), np.hypot(x - 1, y + 1), np.hypot(x + 1, y + 1)]) < 0.5),
            lambda: (r < 0.78 * (0.55 + 0.45 * np.abs(np.cos(2 * th))), r < 0.18),
            lambda: (((x + y) * 2.2 % 2) > 1, np.abs(x) + np.abs(y) < 0.3),
        ]
        prs = np.random.RandomState(9)
        for ty in range(8):
            for tx in range(4):
                c0, c1, c2 = (np.array(P[k], np.float32) for k in pals[prs.randint(len(pals))])
                m1, m2 = designs[prs.randint(len(designs))]()
                tile = np.zeros((T, T, 3), np.float32)
                tile[:] = c0
                tile[m1] = c1
                tile[m2] = c2
                edge = np.maximum(np.abs(x), np.abs(y)) > 0.9
                tile[edge] = c2
                a[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T] = tile
        bw = 5
        a[:bw, :] = a[-bw:, :] = (40, 44, 70)
        a[:, :bw] = a[:, -bw:] = (40, 44, 70)
        a *= (1 + _lowfreq(rs, H, W, 6, 0.06))[..., None]
        a += rs.normal(0, 6, (H, W, 1))
        _save('patch', Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.5)))
    # ---- small prints
    if not os.path.exists(tex_path('semillas')):
        W, H = 200, 260
        im = Image.new('RGB', (W, H), (228, 216, 192))
        d = ImageDraw.Draw(im)
        for r_ in range(4):
            for c_ in range(3):
                cx, cy = 45 + c_ * 55, 42 + r_ * 58
                d.ellipse([cx - 18, cy - 24, cx + 18, cy + 24], fill=(132, 88, 52), outline=(90, 58, 34), width=2)
                d.ellipse([cx - 9, cy - 16, cx + 3, cy - 2], fill=(170, 126, 84))
                d.line([(cx, cy - 22), (cx, cy + 22)], fill=(96, 62, 36), width=2)
        _save('semillas', im.filter(ImageFilter.GaussianBlur(0.8)))
    if not os.path.exists(tex_path('ventana')):
        W, H = 240, 300
        a = np.zeros((H, W, 3), np.float32)
        a[:] = (236, 230, 218)
        a += _lowfreq(rs, H, W, 4, 8)[..., None]
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, H - 1], outline=(214, 204, 186), width=18)
        d.rectangle([78, 60, 162, 160], fill=(92, 58, 34))
        for k in range(9):
            d.line([(84, 68 + k * 10), (156, 68 + k * 10)], fill=(130, 88, 54), width=4)
        d.line([(120, 60), (120, 160)], fill=(70, 44, 26), width=3)
        d.rectangle([70, 160, 170, 168], fill=(120, 80, 48))
        for k in range(26):
            px, py = 120 + rs.normal(0, 26), 196 + rs.normal(0, 18)
            d.ellipse([px - 7, py - 5, px + 7, py + 5], fill=(int(rs.uniform(50, 80)), int(rs.uniform(96, 126)), 50))
        for k in range(10):
            px, py = 120 + rs.normal(0, 24), 186 + rs.normal(0, 12)
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(196, 60, 60))
        d.polygon([(100, 220), (140, 220), (134, 250), (106, 250)], fill=(150, 84, 52))
        _save('ventana', im.filter(ImageFilter.GaussianBlur(1.2)))
    if not os.path.exists(tex_path('helecho')):
        W, H = 220, 300
        im = Image.new('RGB', (W, H), (234, 228, 214))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, H - 1], outline=(220, 212, 196), width=16)
        d.line([(110, 270), (118, 40)], fill=(78, 96, 70), width=3)
        for k in range(16):
            t = k / 15
            py = 260 - t * 210
            L = 70 * math.sin(math.pi * (0.15 + 0.8 * t)) * (1 - 0.6 * t)
            for sg in (-1, 1):
                d.line([(112 + t * 6, py), (112 + t * 6 + sg * L, py - 18)], fill=(90, 112, 80), width=3)
                for j in range(5):
                    q = (j + 1) / 6
                    qx = 112 + t * 6 + sg * L * q
                    qy = py - 18 * q
                    d.line([(qx, qy), (qx + sg * 4, qy + 9)], fill=(104, 128, 92), width=2)
        _save('helecho', im.filter(ImageFilter.GaussianBlur(0.7)))
    if not os.path.exists(tex_path('lavanda')):
        W, H = 220, 300
        im = Image.new('RGB', (W, H), (236, 232, 222))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W - 1, H - 1], outline=(222, 214, 200), width=16)
        for k in range(5):
            x0 = 70 + k * 20
            d.line([(110, 270), (x0, 60 + abs(k - 2) * 14)], fill=(96, 110, 80), width=2)
            for j in range(9):
                t = j / 9
                px = 110 + (x0 - 110) * (1 - t * 0.35)
                py = 60 + abs(k - 2) * 14 + t * 70
                d.ellipse([px - 5, py - 6, px + 5, py + 6], fill=(126 + j * 3, 96, 160))
        d.rectangle([92, 230, 128, 236], fill=(190, 150, 110))
        _save('lavanda', im.filter(ImageFilter.GaussianBlur(0.7)))
    if not os.path.exists(tex_path('mandala')):
        W, H = 256, 180
        a = np.zeros((H, W, 3), np.float32)
        a[:] = (178, 140, 100)
        a += (np.sin(np.arange(H) * 0.9 + rs.rand(H) * 2)[:, None, None] * 6)
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        wt = (244, 240, 232)
        d.rectangle([8, 8, W - 9, H - 9], outline=wt, width=2)
        for cx, cy, s in ((128, 90, 56), (36, 34, 26), (220, 34, 26), (36, 146, 26), (220, 146, 26)):
            for ring in (1.0, 0.72, 0.45):
                d.ellipse([cx - s * ring, cy - s * ring, cx + s * ring, cy + s * ring], outline=wt, width=2)
            for k in range(16):
                ang = 2 * math.pi * k / 16
                px, py = cx + math.cos(ang) * s * 0.86, cy + math.sin(ang) * s * 0.86
                d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=wt)
            d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=wt)
        _save('mandala', im)
    if not os.path.exists(tex_path('cartel')):
        W, H = 192, 128
        im = Image.new('RGB', (W, H), (238, 236, 230))
        d = ImageDraw.Draw(im)
        d.ellipse([12, 18, 92, 98], outline=(200, 30, 30), width=9)
        d.line([(24, 30), (80, 86)], fill=(200, 30, 30), width=9)
        d.rectangle([30, 54, 74, 64], fill=(30, 30, 30))
        d.rectangle([104, 40, 176, 52], fill=(40, 40, 40))
        d.rectangle([104, 66, 164, 78], fill=(40, 40, 40))
        _save('cartel', im)
    if not os.path.exists(tex_path('folletos')):
        W, H = 256, 192
        a = np.zeros((H, W, 3), np.float32)
        a[:] = (240, 238, 232)
        im = Image.fromarray(a.astype(np.uint8))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, W, 70], fill=(40, 110, 170))
        d.rectangle([0, 70, 120, 192], fill=(214, 82, 60))
        d.rectangle([130, 84, 246, 140], fill=(90, 150, 90))
        for k in range(5):
            d.rectangle([132, 150 + k * 8, 240 - k * 10, 154 + k * 8], fill=(60, 60, 60))
        d.rectangle([14, 20, 180, 40], fill=(245, 245, 245))
        _save('folletos', im)


# =================================================================================================
# materials
# =================================================================================================
def hx(c, f=1.0):
    c = c.lstrip('#')
    r, g, b = (min(255, max(0, int(int(c[i:i + 2], 16) * f))) for i in (0, 2, 4))
    return '#%02x%02x%02x' % (r, g, b)


def MAT(name, base, rough=0.55, **kw):
    return material('sal_' + name, base, rough=rough, atlas='int', **kw)


def m_var(name, c, var=0.06, scale=6.0, detail=5.0, rough=0.55, **kw):
    return MAT(name, lambda nb: nb.mix(nb.noise(nb.pos(), scale, detail, 0.55), hx(c, 1 - var), hx(c, 1 + var)),
               rough, **kw)


def m_wood(name, c0, c1, c2, lines=70.0, distort=5.0, fig=2.0, rot=0.0, pores=0.25):
    def base(nb):
        uv = nb.uv(rot=rot) if rot else nb.uv()
        st = nb.math_v(uv, (0.06, 1.0, 0.06), 'MULTIPLY')
        w = nb.wave(st, scale=lines, distort=distort, detail=3.0, kind='BANDS', direction='Y', profile='SIN')
        n = nb.noise(nb.math_v(uv, (0.5, 5.0, 0.5), 'MULTIPLY'), fig, 4.0, 0.6)
        f = nb.math(nb.math(w, 0.42, 'MULTIPLY'), nb.math(n, 0.58, 'MULTIPLY'), 'ADD')
        c = nb.ramp(f, [(0.22, c0), (0.5, c1), (0.82, c2)])
        p = nb.noise(nb.math_v(uv, (1.5, 160.0, 1.5), 'MULTIPLY'), 1.0, 2.0, 0.5)
        pm = nb.maprange(p, 0.62, 0.75, 0.0, pores)
        return nb.mix(pm, c, hx(c0, 0.7))
    return MAT(name, base, 0.4)


def m_butcher(name, rot):
    def base(nb):
        uv = nb.uv(rot=rot) if rot else nb.uv()
        b = nb.brick(uv, '#c48c57', '#e0ad74', '#8e5f35', w=0.62, h=0.042, offset=0.5, mortar_size=0.0012,
                     bias=0.0, smooth=0.0)
        st = nb.math_v(uv, (0.06, 1.0, 0.06), 'MULTIPLY')
        w = nb.wave(st, scale=90.0, distort=4.0, detail=3.0, kind='BANDS', direction='Y')
        g = nb.mix(nb.math(w, 0.18, 'MULTIPLY'), b, '#8a5a30')
        n = nb.noise(nb.pos(), 5.0, 4.0)
        return nb.mix(nb.maprange(n, 0.3, 0.7, 0.0, 0.12), g, '#f0c896')
    return MAT(name, base, 0.45)


def m_brushed(name, c0, c1, rot=0.0):
    def base(nb):
        uv = nb.uv(rot=rot) if rot else nb.uv()
        s = nb.noise(nb.math_v(uv, (2.0, 260.0, 2.0), 'MULTIPLY'), 1.0, 3.0, 0.6)
        n = nb.noise(nb.pos(), 3.0, 3.0)
        f = nb.math(nb.math(s, 0.6, 'MULTIPLY'), nb.math(n, 0.4, 'MULTIPLY'), 'ADD')
        return nb.ramp(f, [(0.3, c0), (0.7, c1)])
    return MAT(name, base, 0.3)


def m_quilt(name, c0, c1, cl, cell=0.075):
    def base(nb):
        q = nb.uv(scale=1.0 / cell, rot=PI / 4)
        s = nb.sep(q)
        fx = nb.math(nb.math(nb.math(s[0], 0, 'FRACT'), 0.5, 'SUBTRACT'), 0, 'ABSOLUTE')
        fy = nb.math(nb.math(nb.math(s[1], 0, 'FRACT'), 0.5, 'SUBTRACT'), 0, 'ABSOLUTE')
        px = nb.math(1.0, nb.math(nb.math(fx, 2.0, 'MULTIPLY'), 2.0, 'POWER'), 'SUBTRACT')
        py = nb.math(1.0, nb.math(nb.math(fy, 2.0, 'MULTIPLY'), 2.0, 'POWER'), 'SUBTRACT')
        puff = nb.math(px, py, 'MULTIPLY')
        c = nb.mix(puff, c0, c1)
        ln = nb.math(nb.maprange(fx, 0.46, 0.5), nb.maprange(fy, 0.46, 0.5), 'MAXIMUM')
        c = nb.mix(nb.math(ln, 0.8, 'MULTIPLY'), c, cl)
        n = nb.noise(nb.pos(), 4.0, 4.0)
        return nb.mix(nb.maprange(n, 0.3, 0.7, 0.0, 0.25), c, hx(c0, 0.85))
    return MAT(name, base, 0.9)


def m_fabric(name, c, var=0.05, weave=0.035):
    def base(nb):
        n1 = nb.noise(nb.pos(), 9.0, 6.0, 0.6)
        n2 = nb.noise(nb.pos(), 90.0, 2.0, 0.5)
        f = nb.math(nb.math(n1, 0.7, 'MULTIPLY'), nb.math(n2, 0.3, 'MULTIPLY'), 'ADD')
        cc = nb.mix(f, hx(c, 1 - var), hx(c, 1 + var))
        w = nb.wave(nb.uv(), scale=150.0, distort=0.0, detail=0.0, kind='BANDS', direction='X')
        return nb.mix(nb.math(w, weave, 'MULTIPLY'), cc, hx(c, 0.8))
    return MAT(name, base, 0.9)


def m_velvet(name, c):
    def base(nb):
        n = nb.noise(nb.pos(), 14.0, 5.0, 0.62, distort=0.6)
        return nb.ramp(n, [(0.3, hx(c, 0.78)), (0.55, c), (0.75, hx(c, 1.18))])
    return MAT(name, base, 0.95)


def m_gold(name, c=('#6e5020', '#a88238', '#d4b062'), stripes=None):
    def base(nb):
        n = nb.noise(nb.pos(), 60.0, 6.0, 0.6)
        col = nb.ramp(n, [(0.32, c[0]), (0.5, c[1]), (0.68, c[2])])
        if stripes:
            uv = nb.uv(scale=1.0 / stripes, rot=PI / 4)
            w = nb.wave(uv, scale=1.0, distort=0.0, detail=0.0, kind='BANDS', direction='X')
            col = nb.mix(nb.math(w, 0.55, 'MULTIPLY'), col, c[0])
        return col
    return MAT(name, base, 0.35)


def m_image(name, key, rough=0.8, tint=None):
    p = tex_path(key)

    def base(nb):
        im = nb.image(p, nb.uv())
        if tint:
            return nb.mix(0.15, im, tint, blend='MULTIPLY')
        return im
    return MAT(name, base, rough)


# hall mirror (photo 08): gilt frame W x H, bottom at MIR_Y, on the hall's north wall face z = -4.89
MIR_CX, MIR_W, MIR_H, MIR_Y = -1.975, 0.54, 1.50, FL + 0.38
MIR_X0, MIR_X1 = MIR_CX - MIR_W / 2 + 0.065, MIR_CX + MIR_W / 2 - 0.065     # visible glass inside the frame
MIR_FLOOR = FL + 0.62           # top of the reflected floor band (bottom ~0.18 m of the glass, as in photo 08)


def mirror_fake(nb):
    """A baked mirror cannot reflect: paint the reflection photo 08 shows (world-position driven, the
    mirror is a single static object). Left to right: reflected louvred door + dark sapele door frame
    (~30% from the left), the pale lilac wall, a narrow jamb strip at the right; at the bottom a pale
    floor-tile band with grout lines under a white skirting line."""
    s = nb.sep(nb.pos())
    X, Z = s[0], s[2]                                   # Blender X = web x, Z = web y (height)
    hx = nb.maprange(X, MIR_X0, MIR_X1)
    wall = nb.ramp(nb.maprange(Z, MIR_FLOOR + 0.05, MIR_Y + MIR_H - 0.1), [(0.0, '#b4abba'), (1.0, '#cdc5d3')])
    skirt = nb.maprange(Z, MIR_FLOOR + 0.038, MIR_FLOOR + 0.042)       # 0 in the skirting band, 1 above
    c = nb.mix(skirt, '#d6d1c9', wall)
    # door strips: louvred leaf (slatted) then the solid sapele frame, and the far jamb on the right
    wood_m = nb.ramp(hx, [(0.0, '#000000'), (0.05, '#ffffff'), (0.36, '#000000'), (0.87, '#ffffff'), (0.93, '#000000')],
                     interp='CONSTANT')
    slats = nb.wave(nb.pos(), 10.5, 0.0, 0.0, 'BANDS', 'Z', 'SIN')
    louvre = nb.mix(nb.maprange(slats, 0.3, 0.8), '#2e170b', '#5e3a22')
    louvre_m = nb.ramp(hx, [(0.0, '#000000'), (0.05, '#ffffff'), (0.20, '#000000')], interp='CONSTANT')
    wood = nb.mix(louvre_m, '#4a2414', louvre)
    c = nb.mix(wood_m, c, wood)
    # floor band below the reflected skirting
    tiles = nb.brick(nb.comb(X, nb.math(Z, 3.0, 'MULTIPLY'), 0.0),      # tiles foreshortened in the reflection
                     '#cfc9c0', '#d6d0c7', '#a29c93', w=0.30, h=0.30, offset=0.0, mortar_size=0.007, smooth=0.2)
    c = nb.mix(nb.maprange(Z, MIR_FLOOR - 0.002, MIR_FLOOR), tiles, c)
    # faint unevenness so the glass is not a flat print
    return nb.mix(nb.maprange(nb.noise(nb.pos(), 2.5, 2.0), 0.3, 0.7, 0.0, 0.08), c, '#7a7480')


def build_materials():
    M = {}
    M['white'] = m_var('blanco_mueble', '#e3e1db', 0.025, 4.0)
    M['white_app'] = m_var('blanco_electro', '#e7e6e1', 0.02, 3.0)
    M['leg'] = MAT('pata_metal', '#9fa1a2', 0.3)
    M['butcher'] = m_butcher('encimera', PI / 2)
    M['butcher_e'] = m_butcher('encimera_canto', 0.0)
    M['pine'] = m_wood('pino', '#b7814c', '#cf9a62', '#e2b37c', lines=60, fig=2.5)
    M['steel'] = m_brushed('acero', '#8f8b86', '#bdb9b3', rot=PI / 2)
    M['steel_h'] = m_brushed('acero_h', '#8f8b86', '#bdb9b3')
    M['chrome'] = MAT('cromo', lambda nb: nb.ramp(nb.noise(nb.pos(), 18.0, 3.0), [(0.3, '#8e9295'), (0.7, '#d2d5d6')]), 0.2)
    M['black'] = m_var('negro', '#1c1c1e', 0.15, 10.0, rough=0.5)
    M['dark'] = m_var('gris_oscuro', '#2c2d30', 0.1, 10.0, rough=0.5)
    M['glass_d'] = MAT('vidrio_oscuro', lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 3.0, 2.0), 0.4, 0.6), '#1c2124', '#3a4246'), 0.1)
    M['brass'] = MAT('laton', lambda nb: nb.ramp(nb.noise(nb.pos(), 25.0, 5.0), [(0.3, '#7d5d24'), (0.5, '#a8833d'), (0.7, '#cfae68')]), 0.3)
    M['iron'] = m_var('hierro', '#262626', 0.12, 20.0, rough=0.6)
    M['tile'] = MAT('azulejo_gris', lambda nb: nb.mix(
        nb.maprange(nb.noise(nb.uv(), 4.0, 8.0, 0.7, distort=0.4), 0.25, 0.75), nb.brick(
            nb.uv(), '#6b6a68', '#7a7875', '#a29f98', w=0.30, h=0.30, offset=0.0, mortar_size=0.003, smooth=0.2),
        '#5a5957', blend='MULTIPLY'), 0.5)
    M['red_enamel'] = m_var('esmalte_rojo', '#9c2a22', 0.08, 8.0)
    M['wicker'] = MAT('mimbre', lambda nb: nb.mix(nb.math(nb.wave(nb.uv(), 60.0, 2.0, 2.0, 'BANDS', 'X'), 0.45, 'MULTIPLY'),
                                                 nb.mix(nb.wave(nb.uv(), 40.0, 1.0, 1.0, 'BANDS', 'Y'), '#a77b47', '#c79e66'),
                                                 '#6e4c28'), 0.8)
    M['ceramic'] = m_var('ceramica_blanca', '#e8e5de', 0.03, 8.0, rough=0.3)
    M['soil'] = m_var('tierra', '#3a2a20', 0.2, 30.0)
    M['leaf'] = material('sal_hoja', lambda nb: nb.mix(nb.noise(nb.pos(), 30.0, 3.0), '#3e6a2a', '#6a9440'), rough=0.6, atlas='veg')
    M['leaf_lt'] = material('sal_hoja_clara', lambda nb: nb.mix(nb.noise(nb.pos(), 30.0, 3.0), '#5c8a3a', '#8cb25a'), rough=0.6, atlas='veg')
    M['flower'] = material('sal_flor', '#f2efe6', rough=0.6, atlas='veg')
    # living room
    M['slip'] = m_fabric('funda_crema', '#e4dccb', 0.04)
    M['quilt'] = m_quilt('colcha', '#9a8e90', '#b2a6a6', '#7e7274')
    M['velvet_br'] = m_velvet('terciopelo_marron', '#5a3d2d')
    M['velvet_red'] = m_velvet('terciopelo_rojo', '#7e1720')
    M['velvet_ol'] = m_velvet('terciopelo_oliva', '#56582f')
    M['paper'] = MAT('papel_lampara', lambda nb: nb.mix(nb.noise(nb.math_v(nb.pos(), (1.0, 1.0, 0.15), 'MULTIPLY'), 40.0, 4.0),
                                                       '#e9dcbf', '#f6ecd6'), 0.9,
                     emit=lambda nb: nb.mix(nb.noise(nb.math_v(nb.pos(), (1.0, 1.0, 0.15), 'MULTIPLY'), 40.0, 4.0), '#ffc27a', '#ffd9a3'),
                     emit_strength=5.0, emit_moods=('tarde', 'noche'))
    M['lampbase'] = m_var('base_lampara', '#2a2522', 0.1, 10.0)
    M['gold'] = m_gold('oro')
    M['gold_rope'] = m_gold('oro_cordon', stripes=0.012)
    M['gilt'] = m_gold('dorado_viejo', ('#5a4420', '#8f6d34', '#c09a52'))
    M['mat_pp'] = m_var('paspartu', '#e0d4bf', 0.03, 6.0)
    M['tapiz'] = m_image('tapiz', 'tapiz', 0.95)
    M['rug'] = m_image('alfombra', 'alfombra', 1.0)
    M['fringe'] = MAT('flecos', lambda nb: nb.mix(nb.wave(nb.uv(), 300.0, 0.0, 0.0, 'BANDS', 'X'), '#bfae90', '#ece2cc'), 1.0)
    M['patch'] = m_image('patchwork', 'patch', 1.0)
    M['teal'] = MAT('mesita_azul', lambda nb: nb.ramp(nb.noise(nb.pos(), 18.0, 6.0, 0.65), [
        (0.25, '#3a5f6a'), (0.5, '#4f7d89'), (0.68, '#6f98a0'), (0.8, '#a3b8b4')]), 0.6)
    M['vase'] = MAT('jarron_rosa', lambda nb: nb.ramp(nb.noise(nb.pos(), 22.0, 6.0, 0.6), [
        (0.3, '#a8685c'), (0.5, '#c88c7c'), (0.72, '#e2b9ab')]), 0.8)
    M['vase_w'] = m_var('jarron_motivo', '#ece4d8', 0.05, 30.0)
    M['glass_c'] = m_var('vidrio_claro', '#c7d0cc', 0.06, 12.0, rough=0.1)
    M['maho'] = m_wood('caoba', '#3b1a0e', '#5a2814', '#7a3a1c', lines=75, distort=6.0, fig=2.2, pores=0.2)
    M['maho_lt'] = m_wood('caoba_clara', '#5e2f17', '#7d4220', '#9a5a2c', lines=75, distort=6.0, fig=2.2)
    M['walnut'] = m_wood('nogal', '#2f1a10', '#4a2a18', '#5e3820', lines=70, distort=5.0, fig=2.0)
    M['door_wood'] = m_wood('madera_puerta', '#6e3a1a', '#93552a', '#b06d36', lines=70, distort=5.0)
    M['cane'] = MAT('rejilla', lambda nb: nb.mix(nb.math(nb.brick(nb.uv(), '#000000', '#000000', '#ffffff', w=0.011, h=0.011,
                                                                    offset=0.0, mortar_size=0.0032, smooth=0.3, out='Fac'),
                                                         nb.brick(nb.uv(rot=PI / 4), '#000000', '#000000', '#ffffff', w=0.0155,
                                                                  h=0.0155, offset=0.0, mortar_size=0.0024, smooth=0.3, out='Fac'),
                                                         'MAXIMUM'),
                                                 '#3a2416', '#d2b07a'), 0.8)

    def stripes(nb):
        uv = nb.uv()
        w = nb.wave(uv, 28.0, 0.0, 0.0, 'BANDS', 'X', 'SAW')
        c = nb.ramp(w, [(0.0, '#e8ddc2'), (0.45, '#e8ddc2'), (0.46, '#b7975f'), (0.6, '#b7975f'), (0.61, '#8a6a40'),
                        (0.66, '#8a6a40'), (0.67, '#e3d6b8')], interp='CONSTANT')
        n = nb.noise(nb.pos(), 30.0, 3.0)
        return nb.mix(nb.maprange(n, 0.3, 0.7, 0.0, 0.15), c, '#6e5434')
    M['stripe'] = MAT('tela_rayas', stripes, 0.9)
    M['tv'] = m_var('tv_marco', '#151517', 0.08, 10.0, rough=0.3)
    M['screen'] = MAT('tv_pantalla', lambda nb: nb.mix(nb.maprange(nb.sep(nb.uv())[0], 0.0, 1.0), '#0a0b0e', '#191b21'), 0.1)
    M['glass'] = material('sal_vidrio', '#b8c6cc', rough=0.05, atlas='glass')
    M['mirror'] = MAT('espejo', mirror_fake, 0.05)
    M['books'] = MAT('libros', lambda nb: nb.mix(nb.math(nb.noise(nb.pos(), 40.0, 3.0), 0.3, 'MULTIPLY'),
                                                nb.attr('Col'), '#141010', blend='MULTIPLY'), 0.7)
    M['paper_w'] = m_var('papel_blanco', '#ecebe6', 0.03, 20.0)
    M['fan'] = m_var('ventilador', '#1d1e20', 0.08, 12.0, rough=0.4)
    M['diffuser'] = MAT('difusor', '#efede6', 0.4, emit='#ffe8c8', emit_strength=6.0, emit_moods=('dia', 'tarde', 'noche'))

    def lantern_lines(nb):
        uv = nb.uv()
        s = nb.sep(uv)
        st = nb.wave(nb.comb(nb.math(s[0], 1.0 / 1.382, 'MULTIPLY'), 0.0, 0.0), 8.0 / 6.283, 0.0, 0.0, 'BANDS', 'X', 'SIN')
        stm = nb.maprange(st, 0.82, 0.95)
        rib = nb.wave(nb.comb(0.0, s[1], 0.0), 0.314 / 0.028 / 20 * 20, 0.0, 0.0, 'BANDS', 'Y', 'SIN')
        ribm = nb.maprange(rib, 0.9, 1.0, 0.0, 0.35)
        return stm, ribm

    def lantern(nb):
        stm, ribm = lantern_lines(nb)
        c = nb.mix(stm, '#f4c3ce', '#d77b93')
        return nb.mix(ribm, c, '#c98896')

    def lantern_emit(nb):
        # lit paper glows pale (not the pink albedo), so the hall does not turn pink at night; the
        # stripes and wire ribs stay faintly visible
        stm, ribm = lantern_lines(nb)
        c = nb.mix(stm, '#ffe6e0', '#f2c9cc')
        return nb.mix(ribm, c, '#e9c6c6')
    # The paper also glows by day (photo 08: lanterns lit in daylight), at ~1/3 strength. 'mood_emit' is a
    # plain on/off switch per material, so the day dimming reads the switch of a day-only probe material
    # through a driver (AVERAGE of one variable: no python expression, safe without auto-run). If the
    # driver ever fails to evaluate, the factor stays at 1 (full glow by day).
    probe = MAT('farolillo_dia', '#000000', 1.0, emit='#000000', emit_strength=0.0, emit_moods=('dia',))
    probe.use_fake_user = True        # used by no object: keep it through bake.py's .blend save/reload

    def lantern_day_dim(nb, bsdf):
        strength = bsdf.inputs['Emission Strength'].links[0].from_socket     # mood_emit * 3.0
        dd = nb.node('ShaderNodeValue')
        dd.name = dd.label = 'day_dim'
        dd.outputs[0].default_value = 0.0
        fc = dd.outputs[0].driver_add('default_value')
        fc.driver.type = 'AVERAGE'
        var = fc.driver.variables.new()
        var.type = 'SINGLE_PROP'
        var.targets[0].id_type = 'MATERIAL'
        var.targets[0].id = probe
        var.targets[0].data_path = 'node_tree.nodes["mood_emit"].outputs[0].default_value'
        k = nb.math(nb.math(dd.outputs[0], -2.0 / 3.0), 1.0, 'ADD')          # 1 (tarde/noche) .. 1/3 (dia)
        nb.set(bsdf.inputs['Emission Strength'], nb.math(strength, k))
    M['lantern'] = MAT('farolillo', lantern, 0.9, emit=lantern_emit, emit_strength=3.0,
                       emit_moods=('dia', 'tarde', 'noche'), build=lantern_day_dim)
    M['cord'] = MAT('cable_blanco', '#e6e4de', 0.5)
    M['bin'] = MAT('cubo', lambda nb: nb.checker(nb.uv(scale=1.0, rot=PI / 4), '#1e1e1e', '#e6e3dc', scale=45.0), 0.4)
    M['seeds'] = m_image('lamina_semillas', 'semillas', 0.9)
    M['print_win'] = m_image('lamina_ventana', 'ventana', 0.9)
    M['print_fern'] = m_image('lamina_helecho', 'helecho', 0.9)
    M['print_lav'] = m_image('lamina_lavanda', 'lavanda', 0.9)
    M['mandala'] = m_image('caja_mandala', 'mandala', 0.7)
    M['sign'] = m_image('cartel', 'cartel', 0.5)
    M['leaflet'] = m_image('folletos', 'folletos', 0.6)
    M['box_wood'] = m_wood('caja_madera', '#a6784b', '#bd8f60', '#d0a676', lines=60)
    M['spice_r'] = m_var('especia_roja', '#8e3218', 0.1, 60.0)
    M['spice_y'] = m_var('especia_amarilla', '#c2922a', 0.1, 60.0)
    M['spice_g'] = m_var('especia_verde', '#5a6430', 0.1, 60.0)
    M['salt'] = m_var('sal_blanca', '#dcd7cc', 0.05, 60.0)
    M['oil'] = MAT('aceite', lambda nb: nb.ramp(nb.maprange(nb.height(), 1.8, 2.1), [(0, '#7a6414'), (1, '#b8a246')]), 0.1)
    M['cap_red'] = m_var('tapon_rojo', '#b0201c', 0.08, 20.0)
    M['yellow'] = m_var('amarillo', '#d8b62a', 0.08, 20.0)
    M['bottle'] = m_var('botella_agua', '#b9c9cf', 0.06, 10.0, rough=0.1)
    M['ceil_rose'] = MAT('roseton', '#e4e1da', 0.5)
    M['skin_dark'] = m_var('ceramica_oscura', '#3a2e2a', 0.12, 20.0, rough=0.3)
    return M


# =================================================================================================
# KITCHEN (west wall x = -3.48; photos 15 22 27 28 32)
# =================================================================================================
KX = -3.48          # wall face
KF = -2.88          # cabinet front plane


def _fix_inside_out(ob):
    """Reverse every face of a closed mesh whose signed volume is negative (normals pointing in)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    if bm.calc_volume(signed=True) < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.normal_update()
        bm.to_mesh(ob.data)
        ob.data.update()
    bm.free()


def kitchen(M):
    yb = FL
    top = FL + 0.90
    mb = MB('sal_cocina')
    # ---- fridge (white combi, photo 22) z 1.27..1.865
    z0, z1 = 1.27, 1.865
    mb.box(KX + 0.02, KF + 0.005, yb, yb + 0.03, z0 + 0.02, z1 - 0.02, M['dark'], skip='xy')
    mb.rbox((KX + 0.005 + KF) / 2, yb + 0.03, (z0 + z1) / 2, KF - KX - 0.005, 1.47, z1 - z0, 0.014, M['white_app'],
            step=0.5, seg=2, skip='xy')
    for (ya, yc) in ((yb + 0.035, yb + 0.60), (yb + 0.61, yb + 1.49)):
        mb.rbox(KF + 0.02, ya, (z0 + z1) / 2, 0.035, yc - ya, z1 - z0 - 0.006, 0.01, M['white_app'], step=0.5, skip='xy')
        mb.box(KF + 0.035, KF + 0.04, yc - 0.32 if yc > 1 else ya + 0.06, yc - 0.06 if yc > 1 else ya + 0.32,
               z0 + 0.02, z0 + 0.035, M['dark'], skip='x')
    # ---- base cabinets A (z 0.655..1.245) and B (z -0.505..0.085), on legs
    for (za, zc, drawer) in ((0.655, 1.245, True), (-0.505, 0.085, False)):
        # B is the sink cabinet: no top face, it would cap the brass bowl (bottom at FL+0.738) at FL+0.855
        mb.box(KX + 0.01, KF, yb + 0.10, yb + 0.855, za + 0.003, zc - 0.003, M['white'], skip='xX' if drawer else 'xXY')
        if drawer:
            mb.rbox(KF + 0.01, yb + 0.705, (za + zc) / 2, 0.02, 0.145, zc - za - 0.008, 0.003, M['white'], step=0.5, seg=1, skip='x')
            mb.rbox(KF + 0.01, yb + 0.103, (za + zc) / 2, 0.02, 0.597, zc - za - 0.008, 0.003, M['white'], step=0.5, seg=1, skip='x')
            hy = yb + 0.78
        else:
            mb.rbox(KF + 0.01, yb + 0.103, (za + zc) / 2, 0.02, 0.75, zc - za - 0.008, 0.003, M['white'], step=0.5, seg=1, skip='x')
            hy = yb + 0.80
        zm = (za + zc) / 2
        mb.box(KF + 0.035, KF + 0.047, hy - 0.006, hy + 0.006, zm - 0.13, zm + 0.13, M['chrome'], skip='x')
        for zz in (zm - 0.12, zm + 0.12):
            mb.box(KF + 0.02, KF + 0.036, hy - 0.004, hy + 0.004, zz - 0.004, zz + 0.004, M['chrome'], skip='x')
        for lx in (KX + 0.06, KF - 0.04):
            for lz in (za + 0.04, zc - 0.04):
                mb.cyl(lx, yb, lz, 0.013, 0.10, M['leg'], n=10, top=False)
    # ---- open shelving unit (pine) z 0.085..0.655
    sa, sc_ = 0.088, 0.652
    for px in (KX + 0.02, KF - 0.035):
        for pz in (sa, sc_ - 0.035):
            mb.box(px, px + 0.035, yb, yb + 0.86, pz, pz + 0.035, M['pine'], skip='y')
    for pz in (sa, sc_ - 0.035):
        mb.box(KX + 0.055, KF - 0.035, yb + 0.80, yb + 0.855, pz + 0.005, pz + 0.03, M['pine'])
        mb.box(KX + 0.055, KF - 0.035, yb + 0.05, yb + 0.09, pz + 0.005, pz + 0.03, M['pine'])
    mb.box(KF - 0.035, KF - 0.005, yb + 0.81, yb + 0.855, sa + 0.035, sc_ - 0.035, M['pine'])
    for sy in (yb + 0.09, yb + 0.46):
        mb.box(KX + 0.03, KF - 0.008, sy, sy + 0.018, sa + 0.035, sc_ - 0.035, M['pine'], skip='', uvs=None)
    # items on the shelves
    mb.box(KX + 0.10, KX + 0.36, yb + 0.478, yb + 0.60, 0.36, 0.62, M['wicker'])          # basket
    mb.rbox(KX + 0.30, yb + 0.478, 0.21, 0.22, 0.09, 0.22, 0.03, M['black'], step=0.5)      # sandwich maker
    mb.cyl(KX + 0.26, yb + 0.108, 0.24, 0.085, 0.09, M['red_enamel'], n=20)
    mb.cyl(KX + 0.26, yb + 0.108, 0.47, 0.08, 0.075, M['red_enamel'], n=20)
    for (pz, r) in ((0.24, 0.085), (0.47, 0.08)):
        mb.box(KX + 0.26 - 0.01, KX + 0.26 + 0.01, yb + 0.17, yb + 0.185, pz - r - 0.03, pz - r + 0.005, M['black'])
    # ---- washing machine z -1.125..-0.525
    wz0, wz1 = -1.125, -0.525
    wm = (wz0 + wz1) / 2
    mb.rbox((KX + 0.01 + KF + 0.005) / 2, yb, wm, KF + 0.005 - KX - 0.01, 0.85, wz1 - wz0, 0.02, M['white_app'],
            step=0.5, skip='xy')
    door_y = yb + 0.40
    ring = []
    for i in range(33):
        a = 2 * PI * i / 32
        ring.append((KF + 0.012, door_y + math.sin(a) * 0.19, wm + math.cos(a) * 0.19))
    mb.tube(ring, 0.026, M['chrome'], sides=10, squash=(0.6, 1.0))
    mb.push(TR(KF + 0.008, door_y, wm) @ RZ(-PI / 2))
    mb.lathe(0, 0, 0, [(0.17, 0.0), (0.12, 0.012), (0.0, 0.02)], M['glass_d'], n=24)
    mb.pop()
    mb.box(KF + 0.0045, KF + 0.009, yb + 0.745, yb + 0.835, wz0 + 0.03, wz1 - 0.03, M['white_app'], skip='x')
    mb.box(KF + 0.009, KF + 0.012, yb + 0.76, yb + 0.82, wz1 - 0.20, wz1 - 0.04, M['white'], skip='x')
    mb.box(KF + 0.009, KF + 0.011, yb + 0.775, yb + 0.81, wm - 0.06, wm + 0.03, M['dark'], skip='x')
    mb.push(TR(KF + 0.009, yb + 0.79, wz0 + 0.12) @ RZ(-PI / 2))
    mb.cyl(0, 0, 0, 0.03, 0.022, M['chrome'], n=16)
    mb.pop()
    # microwave on the washer
    mb.rbox(-3.17, yb + 0.85, wm, 0.36, 0.26, 0.45, 0.012, M['black'], step=0.5, skip='y')
    mb.box(-3.17 + 0.18, -3.17 + 0.183, yb + 0.88, yb + 1.08, wm - 0.20, wm + 0.08, M['glass_d'], skip='x')
    mb.box(-3.17 + 0.18, -3.17 + 0.183, yb + 0.90, yb + 1.06, wm - 0.21 + 0.30, wm - 0.21 + 0.40, M['dark'], skip='x')
    # pedal bin (black/white pattern)
    mb.rbox(-3.30, yb, -1.29, 0.27, 0.42, 0.24, 0.02, M['bin'], step=0.5)
    mb.rbox(-3.30, yb + 0.42, -1.29, 0.275, 0.035, 0.245, 0.012, M['black'], step=0.5)
    # ---- backsplash (grey large tiles, photo 22) z -0.85..1.255, y top..top+0.60
    mb.box(KX, KX + 0.008, top, top + 0.60, -0.85, 1.255, M['tile'], skip='xy')
    # ---- hood (brushed steel) over the hob (z 0.08..0.66)
    hz0, hz1 = 0.07, 0.67
    hb, hc = yb + 1.58, yb + 1.64
    mb.box(KX + 0.002, KX + 0.50, hb, hc, hz0, hz1, M['steel'], skip='xY')
    cz0, cz1, cxx = 0.255, 0.485, KX + 0.23
    p = [(KX + 0.50, hc, hz0), (KX + 0.50, hc, hz1), (cxx, yb + 1.84, cz1), (cxx, yb + 1.84, cz0)]
    mb.quad(p, M['steel'], out=(1, 1.2, 0))
    mb.quad([(KX + 0.002, hc, hz1), (KX + 0.50, hc, hz1), (cxx, yb + 1.84, cz1), (KX + 0.002, yb + 1.84, cz1)], M['steel'], out=(0, 0.6, 1))
    mb.quad([(KX + 0.002, hc, hz0), (KX + 0.50, hc, hz0), (cxx, yb + 1.84, cz0), (KX + 0.002, yb + 1.84, cz0)], M['steel'], out=(0, 0.6, -1))
    mb.box(KX + 0.002, cxx, yb + 1.84, TOP - 0.002, cz0, cz1, M['steel_h'], skip='xy')
    mb.box(KX + 0.02, KX + 0.48, hb - 0.004, hb, hz0 + 0.02, hz1 - 0.02, M['iron'], skip='Y')
    # ---- countertop (butcher block) with the sink hole
    ct_x0, ct_x1, ct_z0, ct_z1 = KX + 0.005, KF + 0.025, -0.515, 1.245
    sink_x, sink_z, sink_r = -3.17, -0.21, 0.19
    hole = [(sink_x + math.cos(2 * PI * i / 32) * sink_r, sink_z + math.sin(2 * PI * i / 32) * sink_r) for i in range(32)]
    ob = mb.build()
    ct = lib.prism(lib.rect(ct_x0, ct_z0, ct_x1, ct_z1), 0.04, M['butcher'], 0, FL + 0.86, 0, vertical=False,
                   holes=[hole], name='sal_encimera', mats={'face': M['butcher'], 'edge': M['butcher_e']}, dens=1.3)
    lib.bevel_obj(ct, 0.003, 1)
    _fix_inside_out(ct)     # the holed prism comes out inside-out (top normals down): flip it if so
    # ---- sink, tap, hob, small appliances
    k = MB('sal_cocina_det')
    # downward profile: the lathe's default normals already face into the bowl (inward + up)
    k.lathe(sink_x, top, sink_z, [(0.19, 0.0005), (0.19, -0.05), (0.18, -0.12), (0.15, -0.155), (0.04, -0.162), (0.0, -0.162)],
            M['brass'], n=32, inward=False)
    k.lathe(sink_x, top, sink_z, [(0.214, 0.0), (0.212, 0.003), (0.19, 0.004)], M['brass'], n=32)
    k.cyl(sink_x, top - 0.161, sink_z, 0.035, 0.002, M['chrome'], n=16)
    # tap (gooseneck)
    tx, tz = KX + 0.075, sink_z
    k.cyl(tx, top, tz, 0.026, 0.05, M['chrome'], n=16)
    sp = [(tx, top + 0.05, tz), (tx, top + 0.20, tz)]
    for i in range(1, 9):
        a = PI * i / 8
        sp.append((tx + 0.075 - math.cos(a) * 0.075, top + 0.20 + math.sin(a) * 0.065, tz))
    sp.append((tx + 0.15, top + 0.15, tz))
    k.tube(sp, 0.011, M['chrome'], sides=10, cap1=True)
    k.tube([(tx, top + 0.07, tz + 0.02), (tx - 0.01, top + 0.09, tz + 0.09)], 0.007, M['chrome'], sides=8, cap1=True)
    # hob (gas, 4 burners) on the shelving unit
    hx0, hx1, hz0, hz1 = KX + 0.04, KF - 0.03, 0.08, 0.66
    k.rbox((hx0 + hx1) / 2, top, (hz0 + hz1) / 2, hx1 - hx0, 0.008, hz1 - hz0, 0.004, M['steel_h'], step=0.6, seg=1)
    for (bx, bz, br) in ((KX + 0.17, 0.22, 0.05), (KX + 0.17, 0.52, 0.04), (KX + 0.40, 0.22, 0.04), (KX + 0.40, 0.52, 0.05)):
        k.lathe(bx, top + 0.008, bz, [(br + 0.02, 0.0), (br, 0.012), (br * 0.9, 0.02)], M['dark'], n=20)
        k.cyl(bx, top + 0.02, bz, br * 0.8, 0.008, M['black'], n=20)
    for (gz0, gz1) in ((0.09, 0.365), (0.375, 0.65)):
        for gx in (hx0 + 0.02, hx1 - 0.03):
            k.box(gx, gx + 0.01, top + 0.008, top + 0.03, gz0, gz1, M['iron'])
        for gz in (gz0, gz1 - 0.01):
            k.box(hx0 + 0.02, hx1 - 0.02, top + 0.008, top + 0.03, gz, gz + 0.01, M['iron'])
        gm = (gz0 + gz1) / 2
        for gx in (KX + 0.17, KX + 0.40):
            k.box(gx - 0.005, gx + 0.005, top + 0.02, top + 0.032, gz0, gz1, M['iron'])
        k.box(hx0 + 0.02, hx1 - 0.02, top + 0.02, top + 0.032, gm - 0.005, gm + 0.005, M['iron'])
    for kz in (0.13, 0.26, 0.48, 0.61):
        k.cyl(hx1 - 0.035, top + 0.008, kz, 0.017, 0.022, M['black'], n=12)
    # pod coffee machine (generic, black) + mandala box + cutting board (photo 32/22)
    cm_x, cm_z = KX + 0.20, 1.12
    k.lathe(cm_x + 0.07, top, cm_z, [(0.075, 0.0), (0.075, 0.025), (0.06, 0.03)], M['black'], n=20, cap_top=True)
    k.rbox(cm_x - 0.02, top, cm_z, 0.19, 0.30, 0.17, 0.06, M['black'], step=0.5, bulge={'+y': 0.02})
    k.rbox(cm_x + 0.05, top + 0.20, cm_z, 0.10, 0.07, 0.15, 0.03, M['black'], step=0.5)
    k.box(cm_x + 0.075, cm_x + 0.095, top + 0.11, top + 0.20, cm_z - 0.05, cm_z + 0.05, M['dark'])
    k.box(KF - 0.20, KF - 0.02, top, top + 0.10, 0.80, 1.06, M['box_wood'], fmat={'Y': M['mandala']},
          uvs={'Y': [(0, 1), (1, 1), (1, 0), (0, 0)]})
    k.push(TR(KX + 0.03, top, 0.88) @ RZ(0.16))
    k.rbox(0, 0, 0, 0.016, 0.36, 0.25, 0.006, M['box_wood'], step=0.5, seg=1)
    k.pop()
    # kettle (steel jug) between hob and sink
    kx, kz = KX + 0.20, -0.42
    k.lathe(kx, top, kz, [(0.085, 0.0), (0.09, 0.01), (0.088, 0.03), (0.082, 0.20), (0.075, 0.225), (0.05, 0.235)],
            M['steel_h'], n=24, cap_top=True)
    k.tube([(kx + 0.0, top + 0.06, kz - 0.083), (kx, top + 0.06, kz - 0.13), (kx, top + 0.19, kz - 0.13),
            (kx, top + 0.21, kz - 0.08)], 0.014, M['black'], sides=8)
    k.cyl(kx, top + 0.235, kz, 0.03, 0.012, M['black'], n=12)
    # dish soap + sponge
    k.rbox(KX + 0.10, top, 0.01, 0.05, 0.18, 0.08, 0.012, M['yellow'], step=0.5)
    k.box(KX + 0.16, KX + 0.25, top, top + 0.03, -0.02, 0.04, M['spice_g'])
    k.build(dens=0.8)
    # ---- wall details: shelves with jars and plants, spoons, seed print, sign
    w = MB('sal_cocina_pared')
    for (s0, s1, sy) in ((-0.34, 0.16, FL + 1.76), (-1.07, -0.57, FL + 1.88)):
        w.box(KX + 0.002, KX + 0.185, sy, sy + 0.025, s0, s1, M['pine'], skip='x')
        for bz in (s0 + 0.07, s1 - 0.07):
            w.box(KX + 0.002, KX + 0.008, sy - 0.15, sy, bz - 0.012, bz + 0.012, M['iron'], skip='x')
            w.box(KX + 0.008, KX + 0.16, sy - 0.008, sy, bz - 0.01, bz + 0.01, M['iron'])
            dg = [(KX + 0.01, sy - 0.14, bz), (KX + 0.14, sy - 0.01, bz)]
            w.tube(dg, 0.005, M['iron'], sides=6)
    sy = FL + 1.785
    jars = [(-0.30, M['spice_r']), (-0.24, M['spice_y']), (-0.18, M['salt']), (-0.12, M['spice_g'])]
    for (jz, jm) in jars:
        w.cyl(KX + 0.09, sy, jz, 0.024, 0.075, jm, n=12)
        w.cyl(KX + 0.09, sy + 0.075, jz, 0.025, 0.018, M['black'], n=12)
    w.lathe(KX + 0.09, sy, 0.02, [(0.032, 0.0), (0.032, 0.16), (0.012, 0.20), (0.011, 0.23)], M['oil'], n=14)
    w.cyl(KX + 0.09, sy + 0.23, 0.02, 0.013, 0.02, M['cap_red'], n=10)
    w.lathe(KX + 0.09, sy, 0.10, [(0.03, 0.0), (0.03, 0.12), (0.01, 0.15), (0.01, 0.17)], M['bottle'], n=12)
    w.cyl(KX + 0.09, sy + 0.17, 0.10, 0.011, 0.015, M['black'], n=10)
    pots = [(-1.00, FL + 1.905), (-0.82, FL + 1.905), (-0.64, FL + 1.905)]
    for (pz, py) in pots:
        w.lathe(KX + 0.09, py, pz, [(0.04, 0.0), (0.05, 0.08), (0.052, 0.085), (0.046, 0.085), (0.045, 0.075)], M['ceramic'], n=16)
        w.cyl(KX + 0.09, py + 0.07, pz, 0.045, 0.002, M['soil'], n=16)
    # wooden spoons on the wall (photo 22)
    for (sz, sl) in ((1.13, 0.30), (1.21, 0.27)):
        w.push(TR(KX + 0.012, FL + 1.55, sz))
        w.tube([(0, 0.11, 0), (0, sl, 0)], 0.009, M['box_wood'], sides=6, cap1=True, squash=(0.5, 1))
        w.push(TR(0.0, 0.065, 0) @ RZ(-PI / 2) @ Matrix.Scale(1.45, 4, (1, 0, 0)))
        w.lathe(0, 0.0, 0, [(0.0, 0.0), (0.012, 0.002), (0.02, 0.006), (0.023, 0.012)], M['box_wood'], n=14)
        w.pop()
        w.pop()
    # seed-pod print in a gilt frame left of the hood
    w.push(TR(KX, FL + 2.0, 0.93) @ RY(PI / 2))
    w.frame(0.32, 0.42, [(0, 0), (0, 0.02), (0.012, 0.028), (0.028, 0.022), (0.035, 0.01), (0.035, 0.004)], M['gold'])
    w.panel(-0.125, 0.125, -0.175, 0.175, 0.006, M['seeds'])
    w.pop()
    # no-smoking sign on the backsplash
    w.push(TR(KX + 0.008, FL + 1.06, 1.17) @ RY(PI / 2))
    w.box(-0.075, 0.075, -0.05, 0.05, 0.0, 0.003, M['paper_w'], skip='z', fmat={'Z': M['sign']},
          uvs={'Z': [(0, 0), (1, 0), (1, 1), (0, 1)]})
    w.pop()
    w.build(dens=0.7)
    # plants on the high shelf (veg)
    veg = MB('sal_plantas_cocina')
    for k_, (pz, py) in enumerate(pots):
        plant(veg, KX + 0.09, py + 0.072, pz, M, k_, flowers=(k_ == 2))
    veg.build(kind='veg')
    # ---- patchwork runner (photo 15/22)
    r = MB('sal_alfombra_cocina')
    rx0, rx1, rz0, rz1 = -2.76, -2.16, -0.17, 1.08
    r.box(rx0, rx1, FL, FL + 0.006, rz0, rz1, M['patch'], skip='y',
          uvs={'Y': [(0, 0), (0, 1), (1, 1), (1, 0)]})
    r.build(dens=1.2)


def plant(mb, x, y, z, M, k, flowers=False):
    rs = random.Random(100 + k)
    n = 9 if not flowers else 7
    for i in range(n):
        a = 2 * PI * i / n + rs.uniform(-0.3, 0.3)
        L = rs.uniform(0.07, 0.12)
        el = rs.uniform(0.6, 1.1)
        bx, by, bz = x, y, z
        tip = (x + math.cos(a) * L * math.cos(el), y + L * math.sin(el) + 0.02, z + math.sin(a) * L * math.cos(el))
        side = Vector((-math.sin(a), 0, math.cos(a))) * rs.uniform(0.018, 0.028)
        mid = Vector(((bx + tip[0]) / 2, (by + tip[1]) / 2 + 0.01, (bz + tip[2]) / 2))
        pts = [(bx, by, bz), (mid + side).to_tuple(), tip, (mid - side).to_tuple()]
        mb.quad(pts, M['leaf'] if i % 2 else M['leaf_lt'], out=(0, 1, 0))
    if flowers:
        for i in range(5):
            a = 2 * PI * i / 5
            cx, cy, cz = x + math.cos(a) * 0.035, y + 0.10 + rs.uniform(0, 0.03), z + math.sin(a) * 0.035
            s = 0.016
            mb.quad([(cx - s, cy, cz - s), (cx + s, cy, cz - s), (cx + s, cy, cz + s), (cx - s, cy, cz + s)], M['flower'], out=(0, 1, 0))
            mb.tube([(x, y, z), (cx, cy - 0.005, cz)], 0.002, M['leaf'], sides=4)


# =================================================================================================
# SOFA WALL (north wall z = -3.50, black accent; photos 11 21 25)
# =================================================================================================
SZ = -3.50


def sofa(M):
    """slip-covered 2.5 seater with a quilted throw and two brown velvet cushions"""
    W, D = 1.76, 0.90
    sx, sz = -1.055, SZ + 0.025 + D / 2
    ax = W / 2 - 0.105        # arm centre
    inner = ax - 0.105        # inner face of the arms
    mb = MB('sal_sofa')
    # arms (rolled, flared at the top)

    def flare(sg):
        def f(q):
            t = max(0.0, (q.y - 0.36) / 0.26)
            return (q.x + sg * 0.022 * t * t, q.y, q.z)
        return f
    for sg in (-1, 1):
        mb.rbox(sg * ax, 0, -0.005, 0.21, 0.62, D - 0.02, 0.085, M['slip'], step=0.07,
                bulge={'+x': 0.012, '-x': 0.012, '+y': 0.012, '+z': 0.01}, nz=0.003, seed=sg, deform=flare(sg))
    # body (seat + back) as a swept profile between the arms
    prof = [(0.445, 0.0), (0.452, 0.10), (0.448, 0.30), (0.438, 0.385), (0.41, 0.428), (0.37, 0.448), (0.25, 0.458),
            (0.05, 0.452), (-0.10, 0.44), (-0.15, 0.462), (-0.165, 0.55), (-0.185, 0.70), (-0.205, 0.82),
            (-0.235, 0.872), (-0.29, 0.895), (-0.36, 0.89), (-0.41, 0.86), (-0.435, 0.80), (-0.445, 0.6), (-0.445, 0.02)]
    prof = resample(prof, 0.035)
    xs = [-inner - 0.03 + (2 * inner + 0.06) * i / 40 for i in range(41)]

    def seat_dip(x, z, y):
        dy = dz = 0.0
        if z > -0.12 and y > 0.40:           # two seat cushions
            dy = -0.011 * math.cos(2 * PI * x / inner)
        if z < -0.12 and 0.48 < y < 0.86:    # two back cushions
            dz = 0.012 * (1 - math.cos(2 * PI * x / inner)) * 0.5 * math.sin(PI * (y - 0.48) / 0.38)
        return dy, dz

    P = []
    for x in xs:
        row = []
        for (z, y) in prof:
            dy, dz = seat_dip(x, z, y)
            row.append((x, y + dy, z + dz))
        P.append(row)
    nprof = len(prof)

    def body_out(i, j, c):
        a, b = prof[j], prof[min(j + 1, nprof - 1)]
        dz, dy = b[0] - a[0], b[1] - a[1]
        return (0, -dz, dy) if (dz or dy) else (0, 1, 0)
    # quilted throw: offset of the profile over seat + back, from the hem (y 0.11) to the back (y 0.72)
    itop = max(range(nprof), key=lambda i: prof[i][1])
    i0 = next(i for i in range(nprof) if prof[i][1] >= 0.105)
    i1 = max(i for i in range(itop, nprof) if prof[i][1] >= 0.70)

    def body_keep(i, j):
        if 1 <= i <= len(xs) - 3 and i0 <= j < i1:
            return False                      # under the throw
        if prof[j][0] < -0.43 and prof[min(j + 1, nprof - 1)][0] < -0.43 and prof[j][1] < 0.78:
            return False                      # back panel facing the wall (2.5 cm gap)
        return True
    # outward for CCW (z right, y up) travelled up the front, back over the top, down the back:
    mb.grid(P, M['slip'], out=lambda i, j, c: _prof_out(prof, j), keep=body_keep)
    tp = offset_poly(prof[i0:i1 + 1], 0.012)
    tl = arc_len(tp)
    xs2 = [-inner + 0.004 + (2 * inner - 0.008) * i / 40 for i in range(41)]
    P2, UV2 = [], []
    for x in xs2:
        row, urow = [], []
        for k, (z, y) in enumerate(tp):
            dy, dz = seat_dip(x, z, y)
            w = 0.004 * mnoise.noise(Vector((x * 6, y * 6, z * 6)))
            row.append((x, y + dy + w, z + dz + w))
            urow.append((x, tl[k]))
        P2.append(row)
        UV2.append(urow)
    mb.grid(P2, M['quilt'], out=lambda i, j, c: _prof_out(tp, j), uv=UV2)
    # side edges of the throw: close the 12 mm gap down to the slipcover (reads as fabric thickness)
    for (row, sgn) in ((P2[0], -1), (P2[-1], 1)):
        xe = row[0][0]
        base = []
        for k in range(len(tp)):
            z, y = prof[i0 + k]
            dy, dz = seat_dip(xe, z, y)
            base.append((xe, y + dy, z + dz))
        mb.grid([base, row], M['quilt'], out=(sgn, 0, 0), uv=[[(p_[2], p_[1]) for p_ in base], [(p_[2], p_[1]) for p_ in row]])
    # throw flaps over the arms
    for sg in (-1, 1):
        # hugs the arm (rbox r .085, flare + bulge) with a few mm of gap, short drop on the outside
        R = 0.085 + 0.012
        xi = sg * (inner - 0.010)
        xo = sg * (ax + 0.105 + 0.022 + 0.006)
        yt = 0.62 + 0.019

        def x_out(y):
            fl = 0.022 * max(0.0, (y - 0.36) / 0.26) ** 2
            bu = 0.012 * max(0.0, 1 - ((y - 0.31) / 0.225) ** 2)
            return sg * (ax + 0.105 + fl + bu + 0.006)
        sec = [(xi, 0.455), (xi, yt - R)]
        for k in range(1, 6):
            a = PI / 2 * k / 6
            sec.append((xi + sg * R * (1 - math.cos(a)), yt - R + R * math.sin(a)))
        sec += [(xi + sg * R, yt), (xo - sg * R, yt)]
        for k in range(1, 6):
            a = PI / 2 * k / 6
            sec.append((xo - sg * R + sg * R * math.sin(a), yt - R * (1 - math.cos(a))))
        sec += [(xo, yt - R), (x_out(0.52), 0.52), (x_out(0.48), 0.48)]
        sl = arc_len(sec)
        zs = [-0.40 + 0.815 * i / 16 for i in range(17)]
        P3, UV3 = [], []
        for z in zs:
            row, urow = [], []
            for k, (x, y) in enumerate(sec):
                w = 0.003 * mnoise.noise(Vector((x * 7, y * 7, z * 7 + sg)))
                row.append((x + sg * w, y + w, z))
                urow.append((z, sl[k]))
            P3.append(row)
            UV3.append(urow)
        cxm = sg * ax

        def fo(i, j, c, cxm=cxm):
            return (c[0] - cxm, c[1] - 0.45, 0)
        mb.grid(P3, M['quilt'], out=fo, uv=UV3)
    # cushions
    for (cxp, yaw, lean, rz_, cz_) in ((-0.42, 0.10, 0.20, 0.06, -0.075), (0.47, -0.18, 0.25, -0.10, -0.085)):
        mb.push(TR(cxp, 0.462, cz_) @ RY(yaw) @ RZ(rz_) @ RX(-lean))
        mb.rbox(0, 0, 0.0, 0.44, 0.43, 0.12, 0.055, M['velvet_br'], step=0.06,
                bulge={'+z': 0.035, '-z': 0.035}, nz=0.004, seed=cxp, skip='', deform=lambda q: (q.x, q.y, q.z + 0.0))
        mb.pop()
    mb.build(sx, FL, sz, 0.0, dens=1.3)


def _prof_out(prof, j):
    n = len(prof)
    a, b = prof[j], prof[min(j + 1, n - 1)]
    if a == b:
        a = prof[max(0, j - 1)]
    dz, dy = b[0] - a[0], b[1] - a[1]
    # CCW outline in (z right, y up) -> outward normal (dy, -dz) in (z, y)
    return (0.0, -dz, dy)


def sofa_wall(M):
    sofa(M)
    # ---- tapestry in a wide gilt frame (photos 11/21)
    t = MB('sal_tapiz')
    W, H = 1.40, 0.98
    prof = [(0, 0), (0, 0.022), (0.008, 0.034), (0.02, 0.042), (0.034, 0.044), (0.045, 0.038), (0.052, 0.03),
            (0.062, 0.034), (0.072, 0.03), (0.08, 0.018), (0.085, 0.012), (0.085, 0.006)]
    t.frame(W, H, prof, M['gold'], cy=H / 2)
    mat_window(t, W, H, 0.085, 0.055, M['mat_pp'], M['tapiz'], cy=H / 2)
    t.build(-1.055, FL + 1.32, SZ + 0.015, 0.0, dens=1.5)
    # ---- blue-turquoise console table (photo 11) + pink sun vase + votive
    c = MB('sal_mesita')
    cw, cd, ch = 0.46, 0.34, 0.70
    for lx in (-cw / 2 + 0.03, cw / 2 - 0.03):
        for lz in (-cd / 2 + 0.03, cd / 2 - 0.03):
            sp = [(lx, 0.0, lz), (lx, 0.03, lz), (lx, 0.06, lz), (lx, 0.30, lz), (lx, 0.52, lz), (lx, 0.56, lz)]
            c.tube(sp, [0.018, 0.016, 0.014, 0.016, 0.02, 0.02], M['teal'], sides=8)
            c.cyl(lx, 0.0, lz, 0.02, 0.035, M['gilt'], n=10)
            c.cyl(lx, 0.52, lz, 0.023, 0.025, M['gilt'], n=10)
    c.box(-cw / 2 + 0.01, cw / 2 - 0.01, 0.54, 0.66, -cd / 2 + 0.01, cd / 2 - 0.01, M['teal'], skip='z')
    c.rbox(0, 0.66, 0, cw + 0.03, 0.035, cd + 0.03, 0.008, M['teal'], step=0.5, skip='')
    c.box(-cw / 2 + 0.04, cw / 2 - 0.04, 0.695, 0.698, -cd / 2 + 0.04, cd / 2 - 0.04, M['skin_dark'], skip='y')
    c.box(-0.15, 0.15, 0.56, 0.645, cd / 2 - 0.01, cd / 2 - 0.004, M['teal'], skip='z')
    c.lathe(0, 0.60, cd / 2 - 0.004, [(0.012, 0.0), (0.012, 0.008), (0.0, 0.018)], M['gilt'], n=10)
    for lx in (-cw / 2 + 0.025, cw / 2 - 0.025):
        c.box(lx - 0.022, lx + 0.022, 0.56, 0.645, cd / 2 - 0.012, cd / 2 + 0.002, M['gilt'], skip='z')
    vy = 0.7
    vprof = [(0.0, 0.0), (0.05, 0.0), (0.075, 0.02), (0.10, 0.08), (0.105, 0.13), (0.09, 0.19), (0.06, 0.24), (0.035, 0.27),
             (0.028, 0.29), (0.034, 0.31), (0.026, 0.315)]
    c.lathe(-0.06, vy, -0.02, vprof, M['vase'], n=24)
    def vr(y):
        for k in range(len(vprof) - 1):
            (r0, y0), (r1, y1) = vprof[k], vprof[k + 1]
            if y0 <= y <= y1 and y1 > y0:
                return r0 + (r1 - r0) * (y - y0) / (y1 - y0)
        return 0.03

    def onv(px, py, lift=0.0025):
        r = vr(py)
        return (-0.06 + px, vy + py, -0.02 + math.sqrt(max(1e-6, r * r - px * px)) + lift)
    my = 0.125
    for k in range(14):
        a = 2 * PI * k / 14
        c.quad([onv(math.cos(a) * 0.026, my + math.sin(a) * 0.026), onv(math.cos(a + 0.12) * 0.05, my + math.sin(a + 0.12) * 0.05),
                onv(math.cos(a + 0.23) * 0.026, my + math.sin(a + 0.23) * 0.026), onv(math.cos(a + 0.11) * 0.024, my + math.sin(a + 0.11) * 0.024)],
               M['vase_w'], out=(0, 0, 1))
    disc = [[onv(math.cos(2 * PI * j / 12) * 0.022 * i / 3, my + math.sin(2 * PI * j / 12) * 0.022 * i / 3, 0.003) for j in range(13)]
            for i in range(4)]
    c.grid(disc, M['vase_w'], out=(0, 0, 1))
    c.lathe(0.13, vy, 0.04, [(0.0, 0.0), (0.03, 0.0), (0.032, 0.06), (0.029, 0.062), (0.027, 0.006), (0.0, 0.006)], M['glass_c'], n=14)
    c.build(-2.17, FL, SZ + 0.02 + cd / 2 + 0.015, 0.0, dens=1.1)
    # ---- column paper floor lamp in the NE corner
    lp = MB('sal_lampara_pie')
    lp.rbox(0, 0, 0, 0.27, 0.03, 0.27, 0.008, M['lampbase'], step=0.5, seg=1)
    rs_ = []
    hw, rc = 0.12, 0.018
    for (cx_, cz_, a0) in ((hw - rc, hw - rc, 0), (-(hw - rc), hw - rc, PI / 2), (-(hw - rc), -(hw - rc), PI), (hw - rc, -(hw - rc), 1.5 * PI)):
        for k in range(4):
            a = a0 + PI / 2 * k / 3
            rs_.append((cx_ + math.cos(a) * rc, cz_ + math.sin(a) * rc))
    ys = [0.035, 0.30, 0.70, 1.10, 1.40]
    per = arc_len(rs_ + [rs_[0]])
    P, UV = [], []
    for yv in ys:
        row, urow = [], []
        for k, (xx, zz) in enumerate(rs_ + [rs_[0]]):
            row.append((xx, yv, zz))
            urow.append((per[k], yv))
        P.append(row)
        UV.append(urow)
    lp.grid(P, M['paper'], out=lambda i, j, c_: (c_[0], 0, c_[2]), uv=UV)
    lp.tube([(0, 0.03, 0), (0, 1.0, 0)], 0.008, M['lampbase'], sides=6)
    lp.build(0.06, FL, SZ + 0.20, 0.0, dens=1.2)
    lamp(0.06, FL + 1.18, SZ + 0.20, '#ffb06a', 22.0, radius=0.06, moods=('tarde', 'noche'), name='sal_lamp_pie',
         glow=(0.9, '#ffcf8f'))
    # ---- red velvet footstool with gilt cabriole legs (photo 21)
    fs = MB('sal_taburete')
    for lx in (-0.17, 0.17):
        for lz in (-0.12, 0.12):
            sgx, sgz = (1 if lx > 0 else -1), (1 if lz > 0 else -1)
            sp = []
            for (yy, o) in ((0.27, 0.0), (0.24, 0.012), (0.18, 0.008), (0.10, -0.01), (0.03, -0.012), (0.0, 0.0)):
                sp.append((lx + sgx * o * 0.7, yy, lz + sgz * o * 0.7))
            fs.tube(sp, [0.02, 0.022, 0.017, 0.012, 0.012, 0.015], M['gilt'], sides=8)
    fs.box(-0.20, 0.20, 0.23, 0.29, -0.15, 0.15, M['gilt'])
    fs.rbox(0, 0.285, 0, 0.42, 0.075, 0.32, 0.03, M['velvet_red'], step=0.06, bulge={'+y': 0.02}, nz=0.002)
    fs.build(-2.18, FL, -2.86, 0.08, dens=1.0)
    # ---- red Persian rug in front of the sofa (photo 11)
    rg = MB('sal_alfombra_salon')
    rw, rl = 0.85, 1.35
    rg.box(-rl / 2, rl / 2, 0, 0.007, -rw / 2, rw / 2, M['rug'], skip='y',
           uvs={'Y': [(0, 0), (1, 0), (1, 1), (0, 1)]})
    for sg in (-1, 1):
        x0 = sg * rl / 2
        rg.quad([(x0, 0.003, -rw / 2 + 0.01), (x0 + sg * 0.05, 0.002, -rw / 2 + 0.01), (x0 + sg * 0.05, 0.002, rw / 2 - 0.01),
                 (x0, 0.003, rw / 2 - 0.01)], M['fringe'], out=(0, 1, 0), uv=[(0, 0), (0, 0.05), (0.83, 0.05), (0.83, 0)])
    rg.build(-0.95, FL, -2.13, 0.05, dens=1.3)


# =================================================================================================
# DINING (table against the east wall under the window; photos 15 18 22 31)
# =================================================================================================
def cabriole(mb, x, z, ytop, dx, dz, mat, scale=1.0, sides=8):
    """cabriole leg from (x, ytop, z) to the floor; (dx, dz) unit outward direction of the knee."""
    pts = [(1.00, 0.0, 0.030), (0.93, 0.016, 0.031), (0.82, 0.02, 0.028), (0.66, 0.006, 0.022), (0.46, -0.016, 0.017),
           (0.26, -0.026, 0.014), (0.11, -0.024, 0.013), (0.04, -0.012, 0.017), (0.0, -0.004, 0.019)]
    sp, rad = [], []
    for (t, o, r) in pts:
        sp.append((x + dx * o * scale, ytop * t, z + dz * o * scale))
        rad.append(r * scale)
    mb.tube(sp, rad, mat, sides=sides, cap0=True)


def shaped_board(mb, u0, u1, ytop, ybot, t, mat, at, axis='z', outward=1, n=24):
    """apron board: runs along `axis` from u0 to u1 at the other coordinate `at`, thickness t inward,
    top straight at ytop, bottom line ybot(u)."""
    us = [u0 + (u1 - u0) * i / n for i in range(n + 1)]

    def P(u, y, d):
        return (at - outward * d, y, u) if axis == 'z' else (u, y, at - outward * d)
    on = (outward, 0, 0) if axis == 'z' else (0, 0, outward)
    inn = tuple(-c for c in on)
    for i in range(n):
        a, b = us[i], us[i + 1]
        for dd, o in ((0.0, on), (t, inn)):
            mb.quad([P(a, ybot(a), dd), P(b, ybot(b), dd), P(b, ytop, dd), P(a, ytop, dd)], mat, out=o)
        mb.quad([P(a, ybot(a), 0), P(b, ybot(b), 0), P(b, ybot(b), t), P(a, ybot(a), t)], mat, out=(0, -1, 0))


def chair(M, name, x, z, ry, dens=1.0):
    mb = MB(name)
    sh = 0.42
    # seat rails + cushion
    mb.box(-0.215, 0.215, sh - 0.07, sh, 0.17, 0.205, M['maho'])
    mb.box(-0.20, 0.20, sh - 0.06, sh, -0.215, -0.185, M['maho'])
    for sg in (-1, 1):
        mb.box(sg * 0.215 - 0.017, sg * 0.215 + 0.017, sh - 0.065, sh, -0.20, 0.19, M['maho'])
    mb.rbox(0, sh - 0.005, -0.005, 0.47, 0.065, 0.45, 0.028, M['stripe'], step=0.06, bulge={'+y': 0.018}, nz=0.0015)
    # legs
    for sg in (-1, 1):
        cabriole(mb, sg * 0.20, 0.175, sh - 0.01, sg * 0.6, 0.8, M['maho'], scale=0.75)
        # back leg + post: floor (splayed) -> seat -> crest (raked back)
        sp = [(sg * 0.19, 0.0, -0.255), (sg * 0.195, 0.2, -0.22), (sg * 0.20, sh, -0.20), (sg * 0.195, 0.62, -0.215),
              (sg * 0.185, 0.80, -0.235), (sg * 0.175, 0.93, -0.255)]
        mb.tube(sp, [0.014, 0.016, 0.018, 0.017, 0.016, 0.016], M['maho'], sides=8, cap1=True, cap0=True)
    # back frame + cane panel
    def outline(n=28):
        pts = []
        for i in range(n + 1):
            t = i / n
            xx = -0.16 + 0.32 * t
            pts.append((xx, 0.88 + 0.05 * math.sin(PI * t)))
        return pts
    top = outline()
    zc = lambda xx: -0.225 - 0.02 * (1 - (xx / 0.17) ** 2) - 0.01
    crest = [(xx, yy + 0.012, zc(xx) - 0.012 * 0) for (xx, yy) in top]
    mb.tube([(-0.19, 0.89, -0.245)] + crest + [(0.19, 0.89, -0.245)], 0.016, M['maho'], sides=8, squash=(1.0, 0.7))
    mb.tube([(-0.19, 0.54, -0.21)] + [(-0.16 + 0.32 * i / 8, 0.53 + 0.015 * math.sin(PI * i / 8), zc(-0.16 + 0.32 * i / 8) + 0.01) for i in range(9)]
            + [(0.19, 0.54, -0.21)], 0.014, M['maho'], sides=8, squash=(1.0, 0.8))
    # cane panel (two layers so both sides bake)
    xsN, ysN = 10, 10
    for side, dd in ((1, 0.0), (-1, -0.004)):
        P, UV = [], []
        for i in range(ysN + 1):
            v = i / ysN
            row, urow = [], []
            for j in range(xsN + 1):
                u = j / xsN
                xx = -0.17 + 0.34 * u
                ytop = 0.88 + 0.05 * math.sin(PI * u) - 0.005
                yy = 0.545 + (ytop - 0.545) * v
                row.append((xx, yy, zc(xx) + dd))
                urow.append((xx, yy))
            P.append(row)
            UV.append(urow)
        mb.grid(P, M['cane'], out=(0, 0, side), uv=UV, smooth=True)
    mb.build(x, FL, z, ry, dens=dens)


TZ = -1.02      # dining table centre z (against the east wall, photo 18)


def dining(M):
    tx, tz = -0.255, TZ
    L, Wd, H = 1.40, 0.85, 0.76
    t = MB('sal_mesa')
    t.rbox(0, H - 0.032, 0, Wd, 0.032, L, 0.012, M['maho'], step=0.5, seg=2, skip='')
    t.rbox(0, H - 0.046, 0, Wd - 0.03, 0.016, L - 0.03, 0.008, M['maho'], step=0.5, seg=1, skip='')
    ay0 = H - 0.046

    def bot_long(u):
        s = abs(u) / 0.58
        return ay0 - 0.10 + 0.04 * (math.cos(PI * min(1, s)) * 0.5 + 0.5) * (1 if s < 1 else 0) + 0.02 * (s > 0.85)

    def bot_short(u):
        s = abs(u) / 0.30
        return ay0 - 0.09 + 0.035 * (math.cos(PI * min(1, s)) * 0.5 + 0.5)
    for sg in (-1, 1):
        shaped_board(t, -0.62, 0.62, ay0, bot_long, 0.02, M['maho'], at=sg * (Wd / 2 - 0.05), axis='z', outward=sg)
        shaped_board(t, -0.32, 0.32, ay0, bot_short, 0.02, M['maho'], at=sg * (L / 2 - 0.05), axis='x', outward=sg)
    for sx_ in (-1, 1):
        for sz_ in (-1, 1):
            cabriole(t, sx_ * (Wd / 2 - 0.07), sz_ * (L / 2 - 0.07), ay0 + 0.005, sx_ * 0.7071, sz_ * 0.7071, M['maho'])
    # things on the table: remote, mandala box, leaflets, paper-towel holder
    top = H
    t.rbox(-0.22, top, -0.25, 0.05, 0.02, 0.19, 0.008, M['black'], step=0.5, seg=1)
    t.box(0.08, 0.34, top, top + 0.09, -0.52, -0.34, M['box_wood'], fmat={'Y': M['mandala']},
          uvs={'Y': [(0, 1), (0, 0), (1, 0), (1, 1)]})
    for k, (lx, lz, a) in enumerate(((0.12, 0.05, 0.25), (0.15, 0.12, -0.15), (0.10, 0.20, 0.5))):
        t.push(TR(lx, top + 0.002 + 0.0025 * k, lz) @ RY(a))
        t.quad([(-0.075, 0, -0.105), (0.075, 0, -0.105), (0.075, 0, 0.105), (-0.075, 0, 0.105)], M['leaflet'], out=(0, 1, 0),
               uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
        t.pop()
    t.cyl(0.25, top, 0.48, 0.07, 0.008, M['chrome'], n=20)
    t.cyl(0.25, top + 0.008, 0.48, 0.006, 0.30, M['chrome'], n=8)
    t.lathe(0.25, top + 0.012, 0.48, [(0.02, 0.0), (0.062, 0.0), (0.062, 0.24), (0.02, 0.24)], M['paper_w'], n=24)
    t.lathe(-0.05, top, 0.40, [(0.0, 0.0), (0.035, 0.0), (0.037, 0.19), (0.03, 0.22), (0.013, 0.25), (0.013, 0.27)], M['bottle'], n=14)
    t.cyl(-0.05, top + 0.27, 0.40, 0.015, 0.02, M['cap_red'], n=10)
    t.build(tx, FL, tz, 0.0, dens=1.3)
    # chairs: two on the west side, one at each end
    chair(M, 'sal_silla', tx - Wd / 2 - 0.22, tz - 0.34, PI / 2)
    chair(M, 'sal_silla', tx - Wd / 2 - 0.23, tz + 0.33, PI / 2 + 0.06)
    chair(M, 'sal_silla', tx - 0.02, tz - L / 2 - 0.25, 0.05)
    chair(M, 'sal_silla', tx + 0.01, tz + L / 2 + 0.25, PI - 0.04)


# =================================================================================================
# TV + glazed display cabinet + door pelmet (photos 28 31)
# =================================================================================================
def tv_vitrine(M):
    tv = MB('sal_tv')
    tw, th = 0.97, 0.565
    tv.rbox(0, -th / 2, 0.045, tw, th, 0.03, 0.004, M['tv'], step=0.5, seg=1, skip='z')
    tv.panel(-tw / 2 + 0.012, tw / 2 - 0.012, -th / 2 + 0.014, th / 2 - 0.012, 0.0625, M['screen'])
    tv.box(-0.10, 0.10, -0.12, 0.12, 0.0, 0.03, M['dark'], skip='z')
    tv.build(0.20, FL + 1.62, 1.20, -PI / 2, dens=0.9)
    # display cabinet (vitrine), photos 28 31: on the south wall just east of the white entrance door,
    # under the TV, front facing north (back against the wall face z = 1.88), clear of the door architrave
    v = MB('sal_vitrina')
    W, D = 0.60, 0.38
    hw, hd = W / 2, D / 2
    for lx in (-hw + 0.04, hw - 0.04):
        for lz in (-hd + 0.04, hd - 0.04):
            v.lathe(lx, 0, lz, [(0.016, 0.0), (0.02, 0.02), (0.014, 0.05), (0.022, 0.08), (0.026, 0.10)], M['maho'], n=10, cap_top=False)
    v.box(-hw, hw, 0.10, 0.44, -hd, hd, M['maho'], skip='z')
    v.rbox(0, 0.30, hd + 0.008, W - 0.05, 0.12, 0.016, 0.004, M['maho_lt'], step=0.5, seg=1, skip='z')
    v.rbox(0, 0.125, hd + 0.008, W - 0.05, 0.16, 0.016, 0.004, M['maho_lt'], step=0.5, seg=1, skip='z')
    for kx in (-0.13, 0.13):
        v.push(TR(kx, 0.36, hd + 0.016) @ RX(PI / 2))
        v.lathe(0, 0, 0, [(0.009, 0.0), (0.011, 0.008), (0.0, 0.016)], M['brass'], n=10)
        v.pop()
    v.box(-hw, -hw + 0.02, 0.44, 1.24, -hd, hd, M['maho'])
    v.box(hw - 0.02, hw, 0.44, 1.24, -hd, hd, M['maho'])
    v.box(-hw + 0.02, hw - 0.02, 0.44, 1.24, -hd, -hd + 0.012, M['maho_lt'], skip='z')
    v.box(-hw, hw, 1.24, 1.27, -hd, hd, M['maho'], skip='z')
    v.rbox(0, 1.27, 0.012, W + 0.05, 0.03, D + 0.025, 0.008, M['maho'], step=0.5, seg=1, skip='z')
    v.rbox(0, 1.30, 0.016, W + 0.08, 0.035, D + 0.035, 0.01, M['maho'], step=0.5, seg=1, skip='z')
    for sy in (0.74, 1.00):
        v.box(-hw + 0.02, hw - 0.02, sy, sy + 0.014, -hd + 0.012, hd - 0.04, M['maho_lt'])
    # doors: frames with muntins
    dz0, dz1 = hd - 0.005, hd + 0.015
    for (x0, x1) in ((-hw + 0.02, -0.003), (0.003, hw - 0.02)):
        y0, y1 = 0.46, 1.225
        st = 0.035
        v.box(x0, x0 + st, y0, y1, dz0, dz1, M['maho'], skip='z')
        v.box(x1 - st, x1, y0, y1, dz0, dz1, M['maho'], skip='z')
        v.box(x0 + st, x1 - st, y0, y0 + st, dz0, dz1, M['maho'], skip='z')
        v.box(x0 + st, x1 - st, y1 - st, y1, dz0, dz1, M['maho'], skip='z')
        xm = (x0 + x1) / 2
        v.box(xm - 0.006, xm + 0.006, y0 + st, y1 - st, dz0 + 0.004, dz1, M['maho'])
        for k in (1, 2):
            yy = y0 + st + (y1 - y0 - 2 * st) * k / 3
            v.box(x0 + st, x1 - st, yy - 0.006, yy + 0.006, dz0 + 0.004, dz1, M['maho'])
    v.lathe(-0.012, 0.84, dz1, [(0.006, 0.0), (0.0, 0.01)], M['brass'], n=8)
    # contents: wine glasses, cups, plates
    for k in range(4):
        gx = -0.20 + k * 0.13
        v.lathe(gx, 1.014, -0.03, [(0.0, 0.0), (0.03, 0.0), (0.03, 0.003), (0.004, 0.008), (0.004, 0.09), (0.03, 0.11),
                                   (0.036, 0.15), (0.033, 0.19)], M['glass_c'], n=14)
    for k in range(3):
        gx = -0.18 + k * 0.17
        v.lathe(gx, 0.754, -0.02, [(0.0, 0.0), (0.03, 0.0), (0.04, 0.02), (0.042, 0.07), (0.04, 0.072), (0.035, 0.012), (0.0, 0.012)],
                M['ceramic'], n=16)
    v.lathe(0.0, 0.44, -0.03, [(0.0, 0.0), (0.10, 0.0), (0.12, 0.012), (0.12, 0.05), (0.0, 0.05)], M['ceramic'], n=20)
    v.lathe(0.0, 1.335, 0.0, [(0.0, 0.0), (0.05, 0.0), (0.09, 0.03), (0.12, 0.07), (0.115, 0.075), (0.085, 0.035), (0.0, 0.02)],
            M['skin_dark'], n=24)
    v.build(VX, FL, VZ, VRY, dens=1.0)
    g = MB('sal_vitrina_vidrio')
    for (x0, x1) in ((-hw + 0.055, -0.038), (0.038, hw - 0.055)):
        g.panel(x0, x1, 0.495, 1.19, hd + 0.005, M['glass'])
    g.build(VX, FL, VZ, VRY, kind='glass')
    # wooden pelmet over the entrance door (inside, photo 28)
    p = MB('sal_cenefa')
    pw = 1.62

    def pb(u):
        s = abs(u) / (pw / 2)
        return 0.035 + 0.05 * (1 - min(1, s / 0.35)) ** 2 + 0.02 * (s > 0.9)
    shaped_board(p, -pw / 2, pw / 2, 0.17, pb, 0.02, M['maho_lt'], at=0.13, axis='x', outward=1, n=40)
    p.box(-pw / 2, pw / 2, 0.17, 0.19, 0.0, 0.15, M['maho_lt'], skip='z')
    for sg in (-1, 1):
        p.box(sg * pw / 2 - (0.02 if sg > 0 else 0), sg * pw / 2 + (0.02 if sg < 0 else 0), 0.03, 0.17, 0.0, 0.13, M['maho_lt'], skip='z')
    p.build(-1.40, FL + 2.38, 1.88, PI, dens=0.8)


# =================================================================================================
# CEILING FAN with round light (photos 15 18 22)
# =================================================================================================
FANX, FANZ = -1.64, -0.80
VX, VZ, VRY = -0.36, 1.88 - 0.005 - 0.19, PI   # vitrine centre (south wall E of the entrance door, faces north;
#                                                 cornice x -0.70..-0.02 clears the door architrave edge at -0.73)


def ceiling_fan(M):
    f = MB('sal_ventilador')
    f.cyl(0, TOP - 0.055, 0, 0.065, 0.07, M['fan'], n=24, top=False, bot=True)
    f.tube([(0, TOP - 0.06, 0), (0, TOP - 0.25, 0)], 0.012, M['fan'], sides=10)
    prof = [(0.03, 0.19), (0.06, 0.175), (0.10, 0.155), (0.235, 0.14), (0.25, 0.135), (0.255, 0.12), (0.255, 0.02),
            (0.25, 0.006), (0.24, 0.0)]
    f.lathe(0, TOP - 0.44, 0, list(reversed(prof)), M['fan'], n=40)
    f.lathe(0, TOP - 0.44, 0, [(0.0, -0.012), (0.12, -0.009), (0.2, -0.004), (0.241, 0.001)], M['diffuser'], n=40)
    f.build(FANX, 0, FANZ, 0.0, grp='ceil', dens=0.9)          # hidden with the ceilings in the cutaway
    lamp(FANX, TOP - 0.47, FANZ, '#ffd2a0', 70.0, moods=('noche',), kind='AREA', size=0.42, name='sal_lamp_techo',
         glow=(0.7, '#ffe6c4'))
    # white LED ceiling light, lit in the day photos (15 18 22) too
    lamp(FANX, TOP - 0.47, FANZ, '#ffe8cc', 18.0, moods=('dia', 'tarde'), kind='AREA', size=0.42, name='sal_lamp_techo_t')
    # warm spot under the hood (photo 28)
    lamp(KX + 0.25, FL + 1.55, 0.37, '#ffb060', 5.0, radius=0.02, moods=('noche',), name='sal_lamp_campana')
    hl = MB('sal_campana_luz')
    for zz in (0.25, 0.49):
        hl.cyl(KX + 0.25, FL + 1.572, zz, 0.025, 0.004, M['diffuser'], n=12, top=False, bot=True)
    hl.build(dens=0.3)


# =================================================================================================
# HALL (photos 08 36): mirror, bookcase in the alcove, pink paper lanterns, armchair, prints
# =================================================================================================
def hall(M):
    # gilt mirror on the hall's north wall segment x -2.31..-1.60 (z face -4.89)
    m = MB('sal_espejo')
    W, H = MIR_W, MIR_H
    prof = [(0, 0), (0, 0.025), (0.008, 0.035), (0.016, 0.04), (0.022, 0.036), (0.026, 0.042), (0.034, 0.046), (0.042, 0.042),
            (0.048, 0.034), (0.055, 0.03), (0.062, 0.02), (0.065, 0.008)]
    mats = [M['gilt']] * 4 + [M['gold_rope']] * 4 + [M['gilt']] * 4
    m.frame(W, H, prof, M['gilt'], cy=H / 2, mats=mats)
    m.box(-W / 2 + 0.06, W / 2 - 0.06, 0.06, H - 0.06, 0.003, 0.008, M['mirror'], skip='z')
    m.build(MIR_CX, MIR_Y, -4.89, 0.0, dens=1.2)      # M['mirror'] is painted in world coords: keep in sync
    # bookcase filling the alcove (north wall z=-6.28)
    b = MB('sal_libreria')
    W, D, Hh = 1.13, 0.34, 2.05
    hw, hd = W / 2, D / 2
    b.box(-hw, -hw + 0.03, 0.0, Hh, -hd, hd, M['walnut'], skip='xz')
    b.box(hw - 0.03, hw, 0.0, Hh, -hd, hd, M['walnut'], skip='Xz')
    b.box(-hw + 0.03, hw - 0.03, 0.0, Hh - 0.08, -hd, -hd + 0.015, M['walnut'], skip='z')
    b.box(-hw + 0.03, hw - 0.03, 0.0, 0.09, hd - 0.02, hd - 0.005, M['walnut'], skip='')
    shelves = [0.09, 0.47, 0.85, 1.23, 1.61, Hh - 0.10]
    for sy in shelves:
        b.box(-hw + 0.03, hw - 0.03, sy, sy + 0.022, -hd + 0.015, hd - 0.01, M['walnut'])
    b.rbox(0, Hh - 0.08, 0.005, W + 0.02, 0.05, D + 0.01, 0.006, M['walnut'], step=0.5, seg=1, skip='z')
    b.rbox(0, Hh - 0.03, 0.012, W + 0.05, 0.03, D + 0.025, 0.008, M['walnut'], step=0.5, seg=1, skip='z')
    for (p0, p1) in ((-hw, -hw + 0.05), (hw - 0.05, hw)):
        b.box(p0, p1, 0.09, Hh - 0.08, hd - 0.005, hd + 0.012, M['walnut'], skip='z')
    rs = random.Random(31)
    sets = [((0.10, 0.12, 0.34), (0.75, 0.62, 0.25)), ((0.30, 0.08, 0.08), (0.78, 0.66, 0.3)), ((0.14, 0.20, 0.16), (0.8, 0.7, 0.35)),
            ((0.42, 0.36, 0.30), (0.2, 0.17, 0.12)), ((0.66, 0.60, 0.52), (0.35, 0.25, 0.15))]

    def books(sy, x0, x1, hmin, hmax, setc=None):
        x = x0
        while x < x1 - 0.03:
            bw = rs.uniform(0.022, 0.042) if setc is None else 0.036
            bh = rs.uniform(hmin, hmax) if setc is None else hmax
            bd = rs.uniform(0.17, 0.23) if setc is None else 0.22
            if setc is None:
                c = (rs.uniform(0.08, 0.6), rs.uniform(0.06, 0.4), rs.uniform(0.05, 0.35))
                band = (min(1, c[0] * 1.6), min(1, c[1] * 1.6), min(1, c[2] * 1.6))
            else:
                c, band = setc
            z0 = hd - 0.03 - bd
            y0 = sy + 0.022
            b.box(x, x + bw, y0, y0 + bh, z0, z0 + bd, M['books'], skip='yz', col={'x': c, 'X': c, 'Y': (0.75, 0.7, 0.6), 'Z': c})
            for (ya, yb_) in ((0.80, 0.86), (0.12, 0.16)):
                b.quad([(x, y0 + bh * ya, z0 + bd + 0.002), (x + bw, y0 + bh * ya, z0 + bd + 0.002),
                        (x + bw, y0 + bh * yb_, z0 + bd + 0.002), (x, y0 + bh * yb_, z0 + bd + 0.002)], M['books'],
                       out=(0, 0, 1), col=band)
            x += bw + rs.uniform(0.0, 0.004)
    books(shelves[4], -hw + 0.04, hw - 0.04, 0.24, 0.24, sets[0])
    books(shelves[3], -hw + 0.04, 0.10, 0.25, 0.25, sets[1])
    books(shelves[3], 0.12, hw - 0.04, 0.22, 0.30)
    b.box(-0.40, 0.05, shelves[2] + 0.022, shelves[2] + 0.17, -0.10, 0.12, M['wicker'])
    books(shelves[2], 0.10, hw - 0.04, 0.20, 0.28)
    for k in range(4):
        cc = [(0.7, 0.15, 0.12), (0.12, 0.3, 0.6), (0.85, 0.75, 0.2), (0.2, 0.5, 0.25)][k]
        b.box(-0.45 + k * 0.01, -0.05 + k * 0.012, shelves[1] + 0.022 + k * 0.052, shelves[1] + 0.07 + k * 0.052, -0.13, 0.13,
              M['books'], col=cc)
    books(shelves[1], 0.05, hw - 0.04, 0.22, 0.30)
    books(shelves[0], -hw + 0.04, hw - 0.04, 0.26, 0.26, sets[3])
    b.build(-2.895, FL, -6.28 + hd + 0.005, 0.0, dens=0.8)
    # pink paper lanterns
    lp = []
    n = 26
    for i in range(n + 1):
        t = i / n
        a = -PI / 2 + PI * t
        r = 0.215 * math.cos(a) + (0.004 if i % 2 else 0.0)
        y = 0.18 * math.sin(a)
        lp.append((max(r, 0.0), y))
    lp[0] = (0.07, lp[0][1] + 0.02)
    lp[-1] = (0.045, lp[-1][1] - 0.01)
    for (lx, lz) in ((-1.55, -4.25), (-2.90, -5.45)):
        L = MB('sal_farolillo')
        L.lathe(0, 0, 0, lp, M['lantern'], n=28)
        L.tube([(0, 0.17, 0), (0, TOP - 2.56 - 0.0, 0)], 0.003, M['cord'], sides=6)
        L.cyl(0, TOP - 2.56 - 0.02, 0, 0.04, 0.03, M['ceil_rose'], n=16, top=False, bot=True)
        L.build(lx, 2.56, lz, 0.0, grp='ceil', dens=0.9)
        lamp(lx, 2.56, lz, '#ffe6e0', 18.0, radius=0.08, moods=('noche',), name='sal_lamp_farol',
             glow=(0.55, '#ffdcdc'))
        # by day the lanterns are lit too (photo 08): the hall has no window of its own
        lamp(lx, 2.50, lz, '#fff1ea', 12.0, radius=0.08, moods=('dia',), name='sal_lamp_farol_d')
    # gilt cane armchair with olive velvet (photo 36) beside the living-room door
    armchair(M, -1.98, -3.62 - 0.33, PI)
    # framed prints
    for (px, pz, ry, key) in ((-0.95, -3.62, PI, 'print_fern'), (-0.30, -4.89, 0.0, 'print_lav')):
        pr = MB('sal_lamina')
        pr.frame(0.36, 0.46, [(0, 0), (0, 0.018), (0.01, 0.024), (0.022, 0.02), (0.026, 0.008), (0.026, 0.003)], M['walnut'])
        pr.panel(-0.154, 0.154, -0.204, 0.204, 0.004, M[key])
        pr.build(px, FL + 1.55, pz + (0.0 if ry == 0 else 0.0), ry, dens=0.8)


def armchair(M, x, z, ry):
    a = MB('sal_butaca')
    sh = 0.40
    for sg in (-1, 1):
        cabriole(a, sg * 0.25, 0.20, sh, sg * 0.6, 0.8, M['gilt'], scale=0.9)
        sp = [(sg * 0.24, 0.0, -0.27), (sg * 0.245, 0.2, -0.24), (sg * 0.25, sh, -0.22), (sg * 0.24, 0.62, -0.25), (sg * 0.215, 0.86, -0.29)]
        a.tube(sp, [0.017, 0.019, 0.021, 0.02, 0.018], M['gilt'], sides=8, cap0=True, cap1=True)
        # arm: from the back post forward to the arm support over the front leg
        arm = [(sg * 0.245, 0.62, -0.24), (sg * 0.27, 0.64, -0.10), (sg * 0.285, 0.63, 0.06), (sg * 0.28, 0.60, 0.14)]
        a.tube(arm, 0.02, M['gilt'], sides=8, cap1=True)
        a.tube([(sg * 0.28, 0.60, 0.14), (sg * 0.27, 0.50, 0.16), (sg * 0.255, sh, 0.19)], 0.017, M['gilt'], sides=8)
        a.push(TR(sg * 0.275, 0.635, -0.06))
        a.rbox(0, 0.0, 0, 0.05, 0.03, 0.20, 0.012, M['velvet_ol'], step=0.5)
        a.pop()
    a.box(-0.27, 0.27, sh - 0.07, sh, 0.17, 0.21, M['gilt'])
    a.box(-0.25, 0.25, sh - 0.06, sh, -0.24, -0.21, M['gilt'])
    for sg in (-1, 1):
        a.box(sg * 0.26 - 0.018, sg * 0.26 + 0.018, sh - 0.065, sh, -0.22, 0.19, M['gilt'])
    a.rbox(0, sh - 0.005, -0.01, 0.56, 0.09, 0.47, 0.04, M['velvet_ol'], step=0.06, bulge={'+y': 0.03}, nz=0.002)
    # shield back: gilt frame + cane panel
    zc = lambda xx: -0.25 - 0.02 * (1 - (xx / 0.2) ** 2)
    ol = []
    for i in range(41):
        t = i / 40
        ang = PI * t
        xx = -0.20 * math.cos(ang)
        yy = 0.70 + 0.20 * math.sin(ang) ** 0.8
        ol.append((xx, yy))
    ring = [(-0.20, 0.50)] + ol + [(0.20, 0.50)]
    ring3 = [(xx, yy, zc(max(-0.2, min(0.2, xx)))) for (xx, yy) in ring]
    a.tube(ring3 + [ring3[0]], 0.018, M['gilt'], sides=8, squash=(1.0, 0.7))
    a.lathe(0, 0.90, -0.27, [(0.0, 0.0), (0.03, 0.0), (0.02, 0.03), (0.0, 0.04)], M['gilt'], n=10)
    for side, dd in ((1, 0.0), (-1, -0.004)):
        P, UV = [], []
        for i in range(11):
            v = i / 10
            row, urow = [], []
            for j in range(13):
                u = j / 12
                xx = -0.19 + 0.38 * u
                ytop = 0.70 + 0.19 * max(0.0, 1 - (xx / 0.19) ** 2) ** 0.45 if abs(xx) < 0.19 else 0.70
                yy = 0.51 + (ytop - 0.51) * v
                row.append((xx, yy, zc(xx) + dd))
                urow.append((xx, yy))
            P.append(row)
            UV.append(urow)
        a.grid(P, M['cane'], out=(0, 0, side), uv=UV)
    a.build(x, FL, z, ry, dens=1.1)


# =================================================================================================
# wall pictures in the living room (east wall)
# =================================================================================================
def pictures(M):
    p = MB('sal_cuadro_ventana')
    W, H = 0.46, 0.56
    prof = [(0, 0), (0, 0.025), (0.01, 0.034), (0.022, 0.038), (0.032, 0.032), (0.04, 0.036), (0.05, 0.028), (0.058, 0.014),
            (0.06, 0.006)]
    p.frame(W, H, prof, M['gold'], cy=0.0)
    mat_window(p, W, H, 0.058, 0.035, M['mat_pp'], M['print_win'], cy=0.0)
    p.build(0.24, FL + 1.78, -2.55, -PI / 2, dens=1.0)


# =================================================================================================
# preview-only context (accent paint, skirting, doors) - off unless SAL_CTX=1
# =================================================================================================
def preview_context(M):
    blk = MAT('ctx_negro', '#1f1f21', 0.6)
    ter = MAT('ctx_terracota', '#b5532e', 0.7)
    sk = MAT('ctx_zocalo', '#dedbd4', 0.4)
    c = MB('sal_ctx')
    c.box(-2.41, 0.24, FL, TOP, SZ, SZ + 0.003, blk, skip='z')
    # west wall terracotta with the window hole z -3.2..-2.4 (y 1.25..2.30)
    x = KX
    for (z0, z1, y0, y1) in ((-3.50, -3.2, FL, TOP), (-2.4, 1.88, FL, TOP), (-3.2, -2.4, FL, 1.25), (-3.2, -2.4, 2.30, TOP)):
        c.box(x, x + 0.003, y0, y1, z0, z1, ter, skip='x')
    c.box(-3.48, -3.35, FL, TOP, SZ, SZ + 0.003, ter, skip='z')
    c.box(-3.35, -2.41, FL + 2.15, TOP, SZ, SZ + 0.003, ter, skip='z')
    for (x0, x1, z0, z1) in ((-2.45, 0.20, SZ + 0.003, SZ + 0.013), (0.19, 0.20, -1.5, 1.88), (0.23, 0.24, -3.5, -1.72),
                             (-0.8, 0.20, 1.865, 1.875)):
        c.box(x0, x1, FL, FL + 0.07, z0, z1, sk)
    # cornice
    for (x0, x1, z0, z1) in ((-3.477, 0.20, SZ + 0.003, SZ + 0.08), (-3.477, 0.20, 1.80, 1.88), (-3.477, -3.40, -3.5, 1.88), (0.12, 0.20, -3.5, 1.88)):
        c.box(x0, x1, TOP - 0.10, TOP - 0.005, z0, z1, sk, skip='Y')
    dw = M['door_wood']
    # hall glazed double door (open into the hall) and the white entrance door (closed)
    for (hxp, s) in ((-3.35, 1), (-2.45, -1)):
        c.push(TR(hxp, FL, -3.56) @ RY(s * 1.35))
        c.box(0 if s > 0 else -0.45, 0.45 if s > 0 else 0, 0, 2.12, -0.02, 0.02, dw)
        c.pop()
    c.box(-2.0, -0.8, FL, FL + 2.3, 1.86, 1.88, MAT('ctx_puerta_blanca', '#e8e6e0', 0.4), skip='Z')
    c.build()
    for ob in bpy.data.objects:
        if ob.name.startswith('sal_ctx'):
            ob['kind'] = 'helper'


# =================================================================================================
def build():
    lib.seed(77)
    RND.seed(5)
    make_textures()
    M = build_materials()
    kitchen(M)
    sofa_wall(M)
    dining(M)
    tv_vitrine(M)
    ceiling_fan(M)
    pictures(M)
    hall(M)
    if os.environ.get('SAL_CTX') == '1' and 'm_casa' not in os.environ.get('SAL_WITH', ''):
        preview_context(M)
    lib.NOTES['salon'] = dict(
        lights={'fan': [FANX, TOP - 0.47, FANZ], 'floor_lamp': [0.06, FL + 1.18, SZ + 0.20],
                'lanterns': [[-1.55, 2.56, -4.25], [-2.90, 2.56, -5.45]]},
        tv=[0.17, FL + 1.62, 1.20], table=[-0.255, FL + 0.76, TZ], sofa=[-1.055, FL, -3.02],
        vitrine=[VX, FL, VZ])
