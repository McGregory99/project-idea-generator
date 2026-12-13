"""m_casa - the house SHELL of the La Laguna villa (no furniture).

Exterior render walls + painted interior faces with every opening of DISENO (deep reveals, sills with
drip, interior marble sills), partitions, floors (glossy white ceramic inside, octagonal terracotta
with small inserts on the porch, dark red bullnose step), skirting, ceilings + plaster cornices,
accent paint (terracotta kitchen wall, black sofa wall, branch wallpaper in the bedroom, tiled
bathroom, lilac hall), white casement windows, louvred shutters (mallorquinas), entrance double door,
dark wood interior doors (open), glazed living/hall double door, porch arcades with arches, roll-down
screens, lanterns, roof (azotea slab, parapets, tile eave, tank, AC unit, aerial, downpipe), caps.

All geometry is authored in WEB coordinates (x east, y up, z south) - see DISENO.md.
"""
import math
import bmesh
from mathutils import Vector, Matrix
import lib
from lib import PI, material, lamp

FL, TOP, WT, IT = 0.15, 2.95, 0.22, 0.12
PY = 0.12                    # porch floor top
RT = 0.25                    # roof slab thickness
PT = 0.18                    # parapet thickness
RX0, RX1, RZ0, RZ1 = -3.95, 3.95, -6.55, 5.55     # roof slab extents
FR = 0.10                    # outer reveal depth (window frame plane behind the outer face)

M = {}                       # materials by short key


# ================================================================================================
# small geometry helpers (web coordinates)
# ================================================================================================
def wv(p):
    return Vector((p[0], -p[2], p[1]))


def add(a, b, s=1.0):
    return (a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a):
    l = math.sqrt(dot(a, a)) or 1.0
    return (a[0] / l, a[1] / l, a[2] / l)


def newell(pts):
    nx = ny = nz = 0.0
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    return (nx, ny, nz)


class MB:
    """Mesh builder: faces in web coords, shared vertices, per-face materials, metre UVs."""

    def __init__(self, name, kind='bake', grp='base', dens=1.0):
        self.name, self.kind, self.grp, self.dens = name, kind, grp, dens
        self.bm = bmesh.new()
        self.mats = []
        self.vc = {}
        self.uvf = {}

    def mi(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def vert(self, p, share=True):
        if share:
            k = (round(p[0], 4), round(p[1], 4), round(p[2], 4))
            v = self.vc.get(k)
            if v is None or not v.is_valid:
                v = self.bm.verts.new(wv(p))
                self.vc[k] = v
            return v
        return self.bm.verts.new(wv(p))

    def face(self, pts, m, want=None, uvs=None, share=True, smooth=False):
        if want is not None and dot(newell(pts), want) < 0:
            pts = list(reversed(pts))
            if uvs:
                uvs = list(reversed(uvs))
        vs, us = [], []
        for i, p in enumerate(pts):
            v = self.vert(p, share)
            if vs and v is vs[-1]:
                continue
            vs.append(v)
            if uvs:
                us.append(uvs[i])
        if len(vs) > 2 and vs[0] is vs[-1]:
            vs.pop()
            if uvs:
                us.pop()
        if len(vs) < 3 or len(set(vs)) < len(vs):
            return None
        try:
            f = self.bm.faces.new(vs)
        except ValueError:
            return None
        f.material_index = self.mi(m)
        f.smooth = smooth
        if uvs:
            self.uvf[f] = us
        return f

    def quad(self, a, b, c, d, m, want=None, smooth=False):
        return self.face([a, b, c, d], m, want, smooth=smooth)

    def tri_ngons(self):
        ng = [f for f in self.bm.faces if len(f.verts) > 4]
        if ng:
            bmesh.ops.triangulate(self.bm, faces=ng, quad_method='BEAUTY', ngon_method='BEAUTY')

    def done(self, name=None):
        bm = self.bm
        if not bm.faces:
            bm.free()
            return None
        self.tri_ngons()
        bm.normal_update()
        uvl = bm.loops.layers.uv.new('UVMap')
        for f in bm.faces:
            u = self.uvf.get(f)
            if u and len(u) == len(f.loops):
                for l, uv in zip(f.loops, u):
                    l[uvl].uv = uv
                continue
            n = f.normal
            wn = (abs(n.x), abs(n.z), abs(n.y))       # web |x|,|y|,|z|
            ax = max(range(3), key=lambda i: wn[i])
            for l in f.loops:
                X, Y, Z = l.vert.co
                x, y, z = X, Z, -Y
                l[uvl].uv = (x, z) if ax == 1 else ((z, y) if ax == 0 else (x, y))
        ob = lib._new_obj(name or self.name, bm, self.mats, 0, 0, 0, 0, self.kind, self.grp, self.dens, 'Escena')
        return ob


def grid(mb, P, us, vs, holes, matf, want):
    """Plane split into cells at all breaks; cells inside holes skipped. P(u,v)->web point."""
    us = sorted(set(round(u, 5) for u in us))
    vs = sorted(set(round(v, 5) for v in vs))
    for i in range(len(us) - 1):
        for j in range(len(vs) - 1):
            um, vm = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
            if any(a < um < b and c < vm < d for (a, b, c, d) in holes):
                continue
            m = matf(um, vm)
            if m is None:
                continue
            mb.face([P(us[i], vs[j]), P(us[i + 1], vs[j]), P(us[i + 1], vs[j + 1]), P(us[i], vs[j + 1])], m, want)


def breaks(u0, u1, holes, extra=(), idx=(0, 1)):
    out = [u0, u1] + [x for x in extra if u0 < x < u1]
    for h in holes:
        for k in idx:
            if u0 < h[k] < u1:
                out.append(h[k])
    return out


def sweep(mb, path, prof, mat, up=(0, 1, 0), side=1, closed=False, caps=(False, False), cap_extra=(),
          smooth=False, ustart=0.0):
    """Sweep a 2D profile [(d,h)] along a polyline (web points, in a plane normal to `up`).
    d goes along the (mitred) side vector side*norm(up x t), h along `up`. Profiles are walked with
    the solid on the right, so the outward normal of a profile segment is (-dh, dd)."""
    n = len(path)
    segs = n if closed else n - 1
    T = []
    S = []
    for i in range(segs):
        a, b = path[i], path[(i + 1) % n]
        t = norm(sub(b, a))
        T.append(t)
        S.append(norm(cross(up, t)) if side > 0 else norm(cross(t, up)))
    mit = []
    for k in range(n):
        if closed:
            s0, s1 = S[k - 1], S[k % segs]
        else:
            s0 = S[k - 1] if k > 0 else S[0]
            s1 = S[k] if k < segs else S[-1]
        m = add(s0, s1)
        c = 1.0 + dot(s0, s1)
        mit.append((m[0] / c, m[1] / c, m[2] / c) if c > 1e-6 else s1)
    plen = [0.0]
    for j in range(len(prof) - 1):
        plen.append(plen[-1] + math.hypot(prof[j + 1][0] - prof[j][0], prof[j + 1][1] - prof[j][1]))
    alen = [ustart]
    for i in range(segs):
        a, b = path[i], path[(i + 1) % n]
        alen.append(alen[-1] + math.sqrt(dot(sub(b, a), sub(b, a))))

    def Q(k, j):
        d, h = prof[j]
        return add(add(path[k % n], mit[k % n], d), up, h)

    for i in range(segs):
        for j in range(len(prof) - 1):
            dd, dh = prof[j + 1][0] - prof[j][0], prof[j + 1][1] - prof[j][1]
            want = add(tuple(x * -dh for x in S[i]), up, dd)
            k1 = i + 1
            mb.face([Q(i, j), Q(k1, j), Q(k1, j + 1), Q(i, j + 1)], mat, want,
                    uvs=[(alen[i], plen[j]), (alen[i + 1], plen[j]), (alen[i + 1], plen[j + 1]), (alen[i], plen[j + 1])],
                    smooth=smooth)
    if not closed:
        for which, k, tv in ((0, 0, T[0]), (1, n - 1, T[-1])):
            if not caps[which]:
                continue
            pts = [Q(k, j) for j in range(len(prof))]
            for (d, h) in cap_extra:
                pts.append(add(add(path[k], mit[k], d), up, h))
            mb.face(pts, mat, tuple(-x for x in tv) if which == 0 else tv)


def ellipse_pts(cx, cy, hw, rise, seg=24, a0=PI, a1=0.0):
    return [(cx + math.cos(a0 + (a1 - a0) * i / seg) * hw, cy + math.sin(a0 + (a1 - a0) * i / seg) * rise)
            for i in range(seg + 1)]


def inside_poly(x, z, poly):
    c = False
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        if (z1 > z) != (z2 > z):
            xi = x1 + (z - z1) * (x2 - x1) / (z2 - z1)
            if x < xi:
                c = not c
    return c


def side_for(path, poly, up=(0, 1, 0), want_inside=True):
    a, b = path[0], path[1]
    t = norm(sub(b, a))
    s = norm(cross(up, t))
    mid = add(a, sub(b, a), 0.5)
    p = add(mid, s, 0.03)
    ins = inside_poly(p[0], p[2], poly)
    return 1 if ins == want_inside else -1


class Frame:
    """Local frame of an opening: a along the wall, b up, c outward. Origin on the outer face plane."""

    def __init__(self, origin, eu, en, M=None):
        self.o, self.eu, self.en = origin, eu, en
        self.M = M          # optional extra local transform: f(a,b,c)->(a,b,c)

    def __call__(self, a, b, c):
        if self.M:
            a, b, c = self.M(a, b, c)
        return add(add(add(self.o, self.eu, a), (0, 1, 0), b), self.en, c)

    def dir(self, da, db, dc):
        p0 = self(0, 0, 0)
        p1 = self(da, db, dc)
        return sub(p1, p0)


def lbox(mb, F, a0, a1, b0, b1, c0, c1, mats, skip=()):
    """Box in a local frame. mats: material or dict per side key ('a-','a+','b-','b+','c-','c+')."""
    P = {}
    for ia, a in enumerate((a0, a1)):
        for ib, b in enumerate((b0, b1)):
            for ic, c in enumerate((c0, c1)):
                P[ia, ib, ic] = F(a, b, c)
    sides = {
        'a-': ([(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)], (-1, 0, 0)),
        'a+': ([(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], (1, 0, 0)),
        'b-': ([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], (0, -1, 0)),
        'b+': ([(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], (0, 1, 0)),
        'c-': ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], (0, 0, -1)),
        'c+': ([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], (0, 0, 1)),
    }
    for k, (ids, d) in sides.items():
        if k in skip:
            continue
        m = mats.get(k, mats.get('*')) if isinstance(mats, dict) else mats
        if m is None:
            continue
        mb.face([P[i] for i in ids], m, F.dir(*d))


# ================================================================================================
# materials
# ================================================================================================
def _white_noise(nb, vec):
    nd = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    nb.set(nd.inputs['Vector'], vec)
    return nd.outputs['Value'], nd.outputs['Color']


def render_col(nb, warm=False, grime=0.0, top=None, sill=None):
    """White Canarian render: warm white, trowel mottling, grime near the ground / streaks."""
    p = nb.pos()
    big = nb.noise(p, 0.7, 3, 0.5)
    mid = nb.noise(p, 3.2, 4, 0.6)
    fine = nb.noise(p, 38.0, 2, 0.5)
    c0, c1 = ('#dccfb9', '#e9e0cf') if warm else ('#ddd6c8', '#ece7dd')
    c = nb.mix(nb.maprange(big, 0.3, 0.7), c0, c1)
    c = nb.mix(nb.maprange(mid, 0.5, 0.78, 0.0, 0.16), c, '#d0c6b2')
    c = nb.mix(nb.maprange(fine, 0.3, 0.75, 0.0, 0.09), c, '#c4baa6')
    h = nb.height()
    if grime > 0:
        g = nb.maprange(h, 0.0, 0.6, 1.0, 0.0)
        gn = nb.noise(p, 3.0, 5, 0.65)
        g = nb.math(nb.math(g, g, 'MULTIPLY'), nb.maprange(gn, 0.3, 0.7, 0.35, 1.0), 'MULTIPLY')
        c = nb.mix(nb.math(g, grime, 'MULTIPLY'), c, '#9a8f79')
    streak_v = None
    if top is not None or sill is not None:
        ps = nb.math_v(p, (26.0, 26.0, 1.1), 'MULTIPLY')
        streak_v = nb.maprange(nb.noise(ps, 1.0, 3, 0.55), 0.35, 0.72, 0.0, 1.0)
    if top is not None:
        tf = nb.maprange(h, top - 0.55, top - 0.02, 0.0, 1.0)
        tf = nb.math(tf, tf, 'MULTIPLY')
        c = nb.mix(nb.math(nb.math(tf, streak_v, 'MULTIPLY'), 0.33, 'MULTIPLY'), c, '#8f8676')
    if sill is not None:
        ys, axis, uc, half = sill
        sp = nb.sep(p)
        coord = sp[0] if axis == 'x' else sp[1]
        dd = nb.math(nb.math(coord, uc if axis == 'x' else -uc, 'SUBTRACT'), 0, 'ABSOLUTE')
        lat = nb.maprange(dd, half - 0.08, half + 0.06, 1.0, 0.0)
        vf = nb.maprange(h, ys - 1.0, ys - 0.06, 0.0, 1.0)
        vf = nb.math(vf, vf, 'MULTIPLY')
        f = nb.math(nb.math(nb.math(vf, lat, 'MULTIPLY'), streak_v, 'MULTIPLY'), 0.42, 'MULTIPLY')
        c = nb.mix(f, c, '#7e7666')
    return c


def paint_col(nb, a, b):
    p = nb.pos()
    n = nb.noise(p, 2.5, 3, 0.5)
    f = nb.noise(p, 60.0, 2, 0.5)
    c = nb.mix(nb.maprange(n, 0.3, 0.7), a, b)
    return nb.mix(nb.maprange(f, 0.3, 0.7, 0.0, 0.05), c, '#000000')


def porch_tile_col(nb):
    """Octagonal honey-ochre tiles on a square grid with small diamond inserts (photos 10/14/34)."""
    s = 1.0 / 0.33
    uv = nb.uv(scale=s, offset=(0.5, 0.636, 0))
    sp = nb.sep(uv)
    u, v = sp[0], sp[1]
    fu, fv = nb.math(u, 0, 'FRACT'), nb.math(v, 0, 'FRACT')
    au = nb.math(fu, nb.math(1.0, fu, 'SUBTRACT'), 'MINIMUM')
    av = nb.math(fv, nb.math(1.0, fv, 'SUBTRACT'), 'MINIMUM')
    d = nb.math(au, av, 'ADD')
    k = 0.135
    ins = nb.math(d, k, 'LESS_THAN')
    g_oct = nb.math(nb.math(au, av, 'MINIMUM'), 0.011, 'LESS_THAN')
    g_oct = nb.math(g_oct, nb.math(1.0, ins, 'SUBTRACT'), 'MULTIPLY')
    g_ins = nb.math(nb.math(nb.math(d, k, 'SUBTRACT'), 0, 'ABSOLUTE'), 0.012, 'LESS_THAN')
    grout = nb.math(g_oct, g_ins, 'MAXIMUM')
    tid = nb.comb(nb.math(u, 0, 'FLOOR'), nb.math(v, 0, 'FLOOR'), 0.0)
    r, rc = _white_noise(nb, tid)
    tile = nb.ramp(r, [(0.0, '#c99a60'), (0.35, '#cfa166'), (0.7, '#d3a66b'), (1.0, '#cb9b62')])
    p = nb.pos()
    mott = nb.noise(nb.math_v(p, rc, 'ADD'), 7.0, 4, 0.6)
    tile = nb.mix(nb.maprange(mott, 0.35, 0.75, 0.0, 0.18), tile, '#b5844f')
    tile = nb.mix(nb.maprange(nb.noise(p, 45.0, 2, 0.5), 0.4, 0.8, 0.0, 0.12), tile, '#e3b880')
    # water / wear stains
    st = nb.noise(p, 1.3, 4, 0.6)
    tile = nb.mix(nb.maprange(st, 0.6, 0.72, 0.0, 0.22), tile, '#9c6c42')
    iid = nb.comb(nb.math(u, 0, 'ROUND'), nb.math(v, 0, 'ROUND'), 0.0)
    ri, _ = _white_noise(nb, iid)
    ins_c = nb.ramp(ri, [(0.0, '#8e6446'), (1.0, '#9c7050')])
    dec = nb.math(nb.math(d, 0.075, 'LESS_THAN'), nb.math(d, 0.055, 'GREATER_THAN'), 'MULTIPLY')
    ins_c = nb.mix(nb.math(dec, 0.25, 'MULTIPLY'), ins_c, '#b89a74')
    c = nb.mix(ins, tile, ins_c)
    return nb.mix(grout, c, '#cdb391')


def step_tile_col(nb):
    uv = nb.uv()
    b = nb.brick(uv, '#8a3f22', '#a24f2c', '#6f4a35', w=0.30, h=0.33, offset=0.0, mortar_size=0.006, smooth=0.2)
    p = nb.pos()
    b = nb.mix(nb.maprange(nb.noise(p, 9.0, 4, 0.6), 0.35, 0.75, 0.0, 0.3), b, '#7a3519')
    return nb.mix(nb.maprange(nb.noise(p, 40.0, 2, 0.5), 0.45, 0.8, 0.0, 0.12), b, '#c07a52')


def floor_int_col(nb, c1='#ebe9e4', c2='#dedbd4', mortar='#bab5ac', size=0.45, vein='#cfccc5', off=(0, 0, 0)):
    uv = nb.uv(offset=off)
    br = nb.brick(uv, c1, c2, mortar, w=size, h=size, offset=0.0, mortar_size=0.0028, smooth=0.25)
    fac = br.node.outputs['Fac']
    p = nb.math_v(nb.pos(), nb.math_v(br, 9.0, 'SCALE'), 'ADD')
    m = nb.noise(p, 1.9, 6, 0.62, distort=3.2)
    vn = nb.ramp(m, [(0.0, '#ffffff'), (0.488, '#ffffff'), (0.5, vein), (0.512, '#ffffff'), (1.0, '#ffffff')])
    vn = nb.mix(0.55, '#ffffff', vn)
    cl = nb.noise(p, 3.0, 3, 0.5)
    vn = nb.mix(nb.maprange(cl, 0.4, 0.8, 0.0, 0.35), vn, vein)
    c = nb.mix(nb.math(1.0, fac, 'SUBTRACT'), br, nb.mix(1.0, br, vn, 'MULTIPLY'))
    return c


def bath_wall_col(nb):
    uv = nb.uv()
    br = nb.brick(uv, '#ecebe7', '#e1ded8', '#c7c2b9', w=0.25, h=0.33, offset=0.0, mortar_size=0.002, smooth=0.2)
    fac = br.node.outputs['Fac']
    p = nb.math_v(nb.pos(), nb.math_v(br, 7.0, 'SCALE'), 'ADD')
    m = nb.noise(p, 2.6, 5, 0.6, distort=2.5)
    c = nb.mix(nb.math(nb.maprange(m, 0.45, 0.7, 0.0, 0.35), nb.math(1.0, fac, 'SUBTRACT'), 'MULTIPLY'), br, '#d6d2cb')
    # decorative border bands (listelos) at sill and window-head height (photos 05/06/17)
    h = nb.height()
    sp = nb.sep(uv)
    for (y0, y1) in ((FL + 1.22, FL + 1.29), (FL + 2.07, FL + 2.14)):
        inb = nb.math(nb.math(h, y0, 'GREATER_THAN'), nb.math(h, y1, 'LESS_THAN'), 'MULTIPLY')
        lv = nb.math(nb.math(h, y0, 'SUBTRACT'), 1.0 / (y1 - y0), 'MULTIPLY')       # 0..1 across
        fu = nb.math(nb.math(sp[0], 1 / 0.07, 'MULTIPLY'), 0, 'FRACT')
        dia = nb.math(nb.math(nb.math(fu, 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'),
                      nb.math(nb.math(lv, 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'), 'ADD')
        dmask = nb.math(nb.math(dia, 0.40, 'LESS_THAN'), nb.math(dia, 0.30, 'GREATER_THAN'), 'MULTIPLY')
        edge = nb.math(nb.math(lv, 0.12, 'LESS_THAN'), nb.math(lv, 0.88, 'GREATER_THAN'), 'MAXIMUM')
        dark = nb.math(dmask, edge, 'MAXIMUM')
        bandc = nb.mix(dark, '#cbbd9f', '#34312e')
        c = nb.mix(inb, c, bandc)
    return c


def wallpaper_col(nb):
    """Cream wallpaper with thin grey branches and small pink blossoms (photos 04/24)."""
    uv = nb.uv()
    base = paint_col(nb, '#e6ded5', '#ece6de')
    c = base
    for (sc_, dist, off, lo) in ((2.2, 7.0, 0.0, 0.94), (3.5, 10.0, 0.37, 0.95)):
        wv_ = nb.wave(nb.math_v(nb.math_v(uv, (off, 0.0, 0.0), 'ADD'), (1.0, 0.30, 1.0), 'MULTIPLY'), scale=sc_,
                      distort=dist, detail=4.0, kind='BANDS', direction='X', profile='SIN')
        mask = nb.maprange(nb.noise(nb.math_v(uv, (1.0, 0.5, 1.0), 'MULTIPLY'), 2.2, 2, 0.5), 0.42, 0.6)
        br = nb.math(nb.maprange(wv_, lo, 0.998, 0.0, 0.55), mask, 'MULTIPLY')
        c = nb.mix(br, c, '#b8ada8')
    vd = nb.voronoi(uv, scale=12.0, dims='2D', out='Distance')
    vc = nb.voronoi(uv, scale=12.0, dims='2D', out='Color')
    sel = nb.math(nb.sep(vc)[0], 0.45, 'GREATER_THAN')
    dots = nb.math(nb.math(nb.maprange(vd, 0.09, 0.15, 1.0, 0.0), sel, 'MULTIPLY'), 0.85, 'MULTIPLY')
    c = nb.mix(dots, c, nb.mix(nb.sep(vc)[1], '#d4969d', '#c3818a'))
    return c


def wood_col(nb, c0, c1, c2, scale=38.0):
    uv = nb.uv()
    w = nb.wave(nb.math_v(uv, (1.0, 0.06, 1.0), 'MULTIPLY'), scale=scale, distort=5.0, detail=3.0, kind='BANDS',
                direction='X', profile='SIN')
    c = nb.ramp(w, [(0.0, c0), (0.55, c1), (1.0, c2)])
    n = nb.noise(nb.pos(), 6.0, 3, 0.6)
    return nb.mix(nb.maprange(n, 0.35, 0.7, 0.0, 0.25), c, c0)


def white_wood_col(nb, ext=False):
    p = nb.pos()
    c = nb.mix(nb.maprange(nb.noise(p, 5.0, 3, 0.5), 0.3, 0.7), '#e3dfd6', '#ece9e2')
    if ext:
        h = nb.height()
        c = nb.mix(nb.math(nb.maprange(h, 0.0, 0.5, 0.35, 0.0), nb.maprange(nb.noise(p, 12.0, 3, 0.6), 0.4, 0.7),
                           'MULTIPLY'), c, '#b9b0a0')
    return c


def cornice_col(nb):
    uv = nb.uv()
    sp = nb.sep(uv)
    u, v = sp[0], sp[1]
    c = paint_col(nb, '#e9e5dc', '#efebe4')
    s1 = nb.math(nb.math(nb.math(u, 2 * PI / 0.085, 'MULTIPLY'), 0, 'SINE'), 0, 'ABSOLUTE')
    s1 = nb.math(s1, 3.0, 'POWER')
    band = nb.math(nb.maprange(v, 0.045, 0.065), nb.maprange(v, 0.115, 0.135, 1.0, 0.0), 'MULTIPLY')
    leaf = nb.math(nb.math(s1, band, 'MULTIPLY'), 0.32, 'MULTIPLY')
    s2 = nb.math(nb.math(nb.math(u, 2 * PI / 0.028, 'MULTIPLY'), 0, 'SINE'), 0, 'ABSOLUTE')
    band2 = nb.math(nb.maprange(v, 0.16, 0.168), nb.maprange(v, 0.178, 0.186, 1.0, 0.0), 'MULTIPLY')
    bead = nb.math(nb.math(s2, band2, 'MULTIPLY'), 0.3, 'MULTIPLY')
    c = nb.mix(nb.math(leaf, bead, 'MAXIMUM'), c, '#8e8a82')
    return c


def roof_top_col(nb):
    uv = nb.uv()
    b = nb.brick(uv, '#cfc8ba', '#c5beaf', '#a39b8c', w=0.5, h=0.5, offset=0.0, mortar_size=0.008, smooth=0.3)
    p = nb.pos()
    b = nb.mix(nb.maprange(nb.noise(p, 0.9, 5, 0.65), 0.45, 0.75, 0.0, 0.45), b, '#9d9585')
    b = nb.mix(nb.maprange(nb.noise(p, 14.0, 3, 0.6), 0.55, 0.8, 0.0, 0.2), b, '#8e877a')
    return b


def tile_roof_col(nb):
    p = nb.pos()
    vc = nb.voronoi(p, scale=4.5, out='Color')
    c = nb.ramp(nb.sep(vc)[0], [(0.0, '#9c4a2a'), (0.4, '#b25a33'), (0.75, '#c06b3e'), (1.0, '#a65231')])
    c = nb.mix(nb.maprange(nb.noise(p, 11.0, 4, 0.6), 0.3, 0.75, 0.0, 0.3), c, '#7e3a20')
    lich = nb.maprange(nb.noise(p, 30.0, 3, 0.6), 0.66, 0.74, 0.0, 0.7)
    c = nb.mix(lich, c, '#57524a')
    return nb.mix(nb.maprange(nb.noise(p, 3.0, 3, 0.5), 0.6, 0.75, 0.0, 0.35), c, '#cdb9a2')


def screen_col(nb):
    uv = nb.uv()
    sp = nb.sep(uv)
    a = nb.math(nb.math(nb.math(sp[0], 2 * PI / 0.004, 'MULTIPLY'), 0, 'SINE'), 0, 'ABSOLUTE')
    b = nb.math(nb.math(nb.math(sp[1], 2 * PI / 0.004, 'MULTIPLY'), 0, 'SINE'), 0, 'ABSOLUTE')
    wv_ = nb.math(a, b, 'MULTIPLY')
    c = nb.mix(nb.math(wv_, 0.5, 'MULTIPLY'), '#34383b', '#4a4f52')
    return nb.mix(nb.maprange(nb.noise(nb.pos(), 3.0, 3, 0.5), 0.4, 0.7, 0.0, 0.25), c, '#555a5c')


def make_materials():
    M.clear()
    mt = material
    M['render'] = mt('casa_render', atlas='ext', rough=0.92, base=lambda nb: render_col(nb, grime=0.85))
    M['render_c'] = mt('casa_render_clean', atlas='ext', rough=0.92, base=lambda nb: render_col(nb, grime=0.25))
    M['porch_w'] = mt('casa_render_porche', atlas='ext', rough=0.9, base=lambda nb: render_col(nb, warm=True))
    M['parapet'] = mt('casa_render_pretil', atlas='ext', rough=0.92,
                      base=lambda nb: render_col(nb, top=TOP + RT + 0.42))
    M['porch_ceil'] = mt('casa_techo_porche', atlas='ext', rough=0.9,
                         base=lambda nb: paint_col(nb, '#e7e2d8', '#ede9e1'))
    M['porch_tile'] = mt('casa_porche_suelo', atlas='ext', rough=0.45, base=porch_tile_col)
    M['step_tile'] = mt('casa_peldano', atlas='ext', rough=0.5, base=step_tile_col)
    M['skirt_ext'] = mt('casa_zocalo_ext', atlas='ext', rough=0.5,
                        base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 8.0, 3, 0.5), 0.3, 0.7), '#93452a', '#a85634'))
    M['roof_top'] = mt('casa_azotea', atlas='ext', rough=0.9, base=roof_top_col)
    M['coping'] = mt('casa_albardilla', atlas='ext', rough=0.85,
                     base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 6.0, 4, 0.6), 0.3, 0.75), '#d4cec2', '#b9b2a4'))
    M['tile'] = mt('casa_teja', atlas='ext', rough=0.7, base=tile_roof_col)
    M['mortar'] = mt('casa_mortero', atlas='ext', rough=0.9,
                     base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 9.0, 3, 0.6), 0.3, 0.7), '#c9bfae', '#ab9f8b'))
    M['wood_ext'] = mt('casa_madera_blanca_ext', atlas='ext', rough=0.5, base=lambda nb: white_wood_col(nb, True))
    M['wood_int'] = mt('casa_madera_blanca_int', atlas='int', rough=0.5, base=lambda nb: white_wood_col(nb, False))
    M['iron'] = mt('casa_hierro', '#211f1d', atlas='ext', rough=0.6)
    M['iron_int'] = mt('casa_hierro_int', '#2a2622', atlas='int', rough=0.6)
    M['brass'] = mt('casa_laton', '#a7843f', atlas='ext', rough=0.35)
    M['brass_int'] = mt('casa_laton_int', '#a7843f', atlas='int', rough=0.35)
    M['glass'] = mt('casa_vidrio', '#a9bcc2', atlas='glass', rough=0.05)
    M['glass_frost'] = mt('casa_vidrio_bano', '#ead0c8', atlas='glass', rough=0.3)
    M['glass_sat'] = mt('casa_vidrio_mate', '#d9dfe0', atlas='glass', rough=0.25)
    M['pvc'] = mt('casa_pvc_cristal', '#c2cacb', atlas='glass', rough=0.1)
    M['cap'] = mt('casa_cap', '#4d453f', atlas='cap', rough=0.9)
    M['screen'] = mt('casa_toldo', atlas='ext', rough=0.8, base=screen_col)
    M['alu'] = mt('casa_aluminio', '#9fa2a1', atlas='ext', rough=0.4)
    M['pvc_grey'] = mt('casa_bajante', '#a4a6a3', atlas='ext', rough=0.5)
    M['tank'] = mt('casa_deposito', atlas='ext', rough=0.5,
                   base=lambda nb: nb.mix(nb.maprange(nb.height(), TOP + 0.9, TOP + 1.6, 0.0, 0.35), '#1c1c1e', '#6a675f'))
    M['ac'] = mt('casa_aire', atlas='ext', rough=0.5,
                 base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 5.0, 3, 0.5), 0.3, 0.8, 0.0, 0.3), '#dddbd2', '#b3ada0'))
    M['ac_grille'] = mt('casa_aire_rejilla', atlas='ext', rough=0.6, base=lambda nb: nb.mix(
        nb.math(nb.math(nb.math(nb.math(nb.math_v(nb.uv(), 0.0, 'LENGTH'), 0, 'ABSOLUTE'), 2 * PI / 0.018, 'MULTIPLY'),
                        0, 'SINE'), 0, 'ABSOLUTE'), '#2c2d2e', '#55575a'))
    M['steel'] = mt('casa_acero', '#8c8f91', atlas='ext', rough=0.4)
    M['dish'] = mt('casa_parabolica', '#d9d8d3', atlas='ext', rough=0.5)
    M['lamp_white'] = mt('casa_farol_blanco', '#e2ded4', atlas='ext', rough=0.5)
    M['glow'] = mt('casa_farol_vidrio', '#efe3c6', atlas='ext', rough=0.2, emit='#ffcf8a', emit_strength=9.0,
                   emit_moods=('tarde', 'noche'))
    # interior
    M['white'] = mt('casa_pintura_blanca', atlas='int', rough=0.85, base=lambda nb: paint_col(nb, '#e6e2d9', '#ebe7df'))
    M['orange'] = mt('casa_pintura_teja', atlas='int', rough=0.85, base=lambda nb: paint_col(nb, '#c0603a', '#c66840'))
    M['black'] = mt('casa_pintura_negra', atlas='int', rough=0.85, base=lambda nb: paint_col(nb, '#1d1d1f', '#232325'))
    M['beige'] = mt('casa_pintura_beige', atlas='int', rough=0.85, base=lambda nb: paint_col(nb, '#ddd2c2', '#e2d8ca'))
    M['lilac'] = mt('casa_pintura_lila', atlas='int', rough=0.85, base=lambda nb: paint_col(nb, '#d4cee6', '#d9d4ea'))
    M['paper'] = mt('casa_papel_pintado', atlas='int', rough=0.85, base=wallpaper_col)
    M['bath_wall'] = mt('casa_azulejo_bano', atlas='int', rough=0.2, base=bath_wall_col)
    M['floor'] = mt('casa_suelo', atlas='int', rough=0.15, base=lambda nb: floor_int_col(nb, off=(0.02, 0.06, 0)))
    M['floor_bed'] = mt('casa_suelo_dorm', atlas='int', rough=0.2, base=lambda nb: floor_int_col(
        nb, '#e6e1d9', '#dad4ca', '#b4ada1', 0.40, '#ccc5ba', off=(0.0, 0.0, 0)))
    M['floor_bath'] = mt('casa_suelo_bano', atlas='int', rough=0.15, base=lambda nb: floor_int_col(
        nb, '#e8d9cf', '#ddccc1', '#bfb0a5', 0.33, '#c4aaa0', off=(0.1, 0.0, 0)))
    M['skirt_int'] = mt('casa_rodapie', atlas='int', rough=0.2,
                        base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 6.0, 3, 0.5), 0.3, 0.7), '#e2dfd8', '#d6d2ca'))
    M['ceil'] = mt('casa_techo', atlas='int', rough=0.9, base=lambda nb: paint_col(nb, '#e9e6e0', '#eeebe6'))
    M['cornice'] = mt('casa_moldura', atlas='int', rough=0.8, base=cornice_col)
    M['cornice_b'] = mt('casa_moldura_dorm', atlas='int', rough=0.8, base=lambda nb: paint_col(nb, '#ddd3c2', '#e3dacb'))
    M['marble'] = mt('casa_marmol', atlas='int', rough=0.25, base=lambda nb: nb.mix(nb.maprange(
        nb.noise(nb.pos(), 3.0, 6, 0.6, distort=3.0), 0.47, 0.53, 0.0, 1.0), '#e9e5dd', '#d2cdc3'))
    M['marble_ext'] = mt('casa_marmol_ext', atlas='ext', rough=0.3, base=lambda nb: nb.mix(nb.maprange(
        nb.noise(nb.pos(), 3.0, 6, 0.6, distort=3.0), 0.47, 0.53, 0.0, 1.0), '#e5e0d6', '#cdc7bc'))
    M['wood'] = mt('casa_madera_oscura', atlas='int', rough=0.35,
                   base=lambda nb: wood_col(nb, '#4a2414', '#6b341c', '#7e4324'))
    M['wood_honey'] = mt('casa_madera_miel', atlas='int', rough=0.35,
                         base=lambda nb: wood_col(nb, '#7a4c24', '#9c6534', '#b4783e'))
    M['wood_red'] = mt('casa_madera_sapelli', atlas='int', rough=0.35,
                       base=lambda nb: wood_col(nb, '#5a2615', '#7a3a1d', '#8c4724'))


# ================================================================================================
# walls
# ================================================================================================
def wall_P(axis, w):
    if axis == 'x':
        return lambda u, v: (u, v, w)
    return lambda u, v: (w, v, u)


def wall_n(axis, s):
    return (0, 0, s) if axis == 'x' else (s, 0, 0)


def wall_u(axis):
    return (1, 0, 0) if axis == 'x' else (0, 0, 1)


# exterior walls: axis, centre, outward sign, outer u-range, outer bottom y, outer material key,
# inner segments [(u0,u1,matkey)], openings [(ua,ub,sill_y,head_y, kind, name)]
EXT = [
    dict(n='N', axis='x', c=-6.39, out=-1, ou=(-3.70, 3.70), oy0=-0.03, om='render',
         inner=[(-3.48, -2.31, 'lilac'), (-2.19, 0.24, 'bath_wall'), (0.36, 3.48, 'beige')],
         ops=[(-0.45, 0.05, FL + 1.25, FL + 2.05, 'win', 'W5')]),
    dict(n='W', axis='z', c=-3.59, out=-1, ou=(-6.50, 2.10), oy0=-0.03, om='render',
         inner=[(-6.28, -3.62, 'lilac'), (-3.50, 1.88, 'orange')],
         ops=[(-3.2, -2.4, FL + 1.1, FL + 2.15, 'win', 'W6')]),
    dict(n='S1', axis='x', c=1.99, out=1, ou=(-3.55, 0.42), oy0=PY, om='porch_w',
         inner=[(-3.48, 0.20, 'white')],
         ops=[(-3.3, -2.55, FL + 1.0, FL + 2.15, 'win', 'W1'), (-2.0, -0.8, FL, FL + 2.3, 'door', 'D1')]),
    dict(n='E1', axis='z', c=0.31, out=1, ou=(-1.50, 2.10), oy0=PY, om='porch_w',
         inner=[(-1.72, 1.88, 'white')],
         ops=[(-0.6, 0.6, FL + 0.95, FL + 2.15, 'win', 'W2')]),
    dict(n='S2', axis='x', c=-1.61, out=1, ou=(0.42, 3.55), oy0=PY, om='porch_w',
         inner=[(0.36, 3.48, 'paper')],     # wallpaper faces the foot of the bed (photos 04/24)
         ops=[(1.5, 2.5, FL + 0.95, FL + 2.15, 'win', 'W3')]),
    dict(n='E2', axis='z', c=3.59, out=1, ou=(-6.50, -1.50), oy0=-0.03, om='render',
         inner=[(-6.28, -1.72, 'beige')],
         ops=[(-4.6, -3.4, FL + 0.95, FL + 2.15, 'win', 'W4')]),
]

# interior partitions: axis, centre, u-range, faces [(side, [(u0,u1,matkey)])], openings
PARTS = [
    dict(axis='x', c=-3.56, u=(-3.48, 0.24),
         faces=[(1, [(-3.48, -2.36, 'orange'), (-2.36, 0.24, 'black')]), (-1, [(-3.48, 0.24, 'lilac')])],
         ops=[(-3.35, -2.45, FL, FL + 2.15)]),
    dict(axis='x', c=-4.95, u=(-2.31, 0.24),
         faces=[(1, [(-2.31, 0.24, 'lilac')]), (-1, [(-2.19, 0.24, 'bath_wall')])],
         ops=[(-1.6, -0.85, FL, FL + 2.1)]),
    dict(axis='z', c=-2.25, u=(-6.28, -5.01),
         faces=[(-1, [(-6.28, -4.89, 'lilac')]), (1, [(-6.28, -5.01, 'bath_wall')])], ops=[]),
    dict(axis='z', c=0.30, u=(-6.28, -1.72),
         faces=[(-1, [(-6.28, -5.01, 'bath_wall'), (-4.89, -3.62, 'lilac'), (-3.50, -1.72, 'white')]),
                (1, [(-6.28, -1.72, 'beige')])],
         ops=[(-4.75, -3.95, FL, FL + 2.1)]),
]

STREAK = {'W4', 'W5', 'W6'}


def build_walls():
    mb = MB('casa_muros', dens=1.1)
    mbp = MB('casa_muros_papel', dens=1.6)   # wallpaper: finer texels so branches/buds survive the bake
    for w in EXT:
        ax, c, s = w['axis'], w['c'], w['out']
        wo, wi = c + s * WT / 2, c - s * WT / 2
        wf = wo - s * FR
        nout = wall_n(ax, s)
        holes = []
        for (ua, ub, va, vb, kind, name) in w['ops']:
            holes.append((ua, ub, (w['oy0'] - 0.01) if kind == 'door' else va, vb))
        # ---- outer face (with streak cells under the garden-side windows)
        extra_u, extra_v, smats = [], [], []
        for (ua, ub, va, vb, kind, name) in w['ops']:
            if name in STREAK:
                extra_u += [ua - 0.06, ub + 0.06]
                extra_v += [va - 0.05]
                key = 'streak_' + name
                if key not in M:
                    uc = (ua + ub) / 2
                    M[key] = material('casa_render_' + name, atlas='ext', rough=0.92,
                                      base=lambda nb, va=va, ax=ax, uc=uc, hw=(ub - ua) / 2:
                                      render_col(nb, grime=0.85, sill=(va - 0.05, ax, uc, hw)))
                smats.append((ua - 0.06, ub + 0.06, va - 0.05, M[key]))
        om = M[w['om']]

        def omat(um, vm, smats=smats, om=om):
            for (a, b, top, m) in smats:
                if a < um < b and vm < top:
                    return m
            return om
        P = wall_P(ax, wo)
        grid(mb, P, breaks(*w['ou'], holes, extra_u), breaks(w['oy0'], TOP, holes, extra_v, (2, 3)),
             holes, omat, nout)
        # ---- inner face segments
        Pi = wall_P(ax, wi)
        nin = wall_n(ax, -s)
        ih = [(ua, ub, va, vb) for (ua, ub, va, vb, k, n) in w['ops']]
        for (u0, u1, mk) in w['inner']:
            grid(mbp if mk == 'paper' else mb, Pi, breaks(u0, u1, ih), breaks(FL, TOP, ih, (), (2, 3)), ih,
                 lambda um, vm, m=M[mk]: m, nin)
        # ---- reveals: outer part (ext) and inner part (int)
        ud = wall_u(ax)
        for (ua, ub, va, vb, kind, name) in w['ops']:
            imk = [mk for (u0, u1, mk) in w['inner'] if u0 <= (ua + ub) / 2 <= u1]
            im = M['beige' if imk[0] == 'paper' else imk[0]] if imk else M['white']
            rm = M['porch_w'] if w['om'] == 'porch_w' else M['render_c']
            vlo_o = w['oy0'] if kind == 'door' else va
            vlo_i = FL if kind == 'door' else va
            for (wa, wb, m, vlo) in ((wo, wf, rm, vlo_o), (wf, wi, im, vlo_i)):
                Pa, Pb = wall_P(ax, wa), wall_P(ax, wb)
                mb.quad(Pa(ua, vlo), Pb(ua, vlo), Pb(ua, vb), Pa(ua, vb), m, ud)
                mb.quad(Pa(ub, vlo), Pb(ub, vlo), Pb(ub, vb), Pa(ub, vb), m, tuple(-x for x in ud))
                mb.quad(Pa(ua, vb), Pb(ua, vb), Pb(ub, vb), Pa(ub, vb), m, (0, -1, 0))
    # ---- partitions
    for p in PARTS:
        ax, c = p['axis'], p['c']
        holes = [(ua, ub, FL - 0.01, vb) for (ua, ub, va, vb) in p['ops']]
        for (sg, segs) in p['faces']:
            P = wall_P(ax, c + sg * IT / 2)
            for (u0, u1, mk) in segs:
                grid(mb, P, breaks(u0, u1, holes), breaks(FL, TOP, holes, (), (2, 3)), holes,
                     lambda um, vm, m=M[mk]: m, wall_n(ax, sg))
    mb.done()
    mbp.done()


# ================================================================================================
# floors, skirting, ceilings, cornices
# ================================================================================================
ROOMS = {
    'living': [(-3.48, 1.88), (0.20, 1.88), (0.20, -1.72), (0.24, -1.72), (0.24, -3.50), (-3.48, -3.50)],
    'hall': [(-3.48, -3.62), (0.24, -3.62), (0.24, -4.89), (-2.31, -4.89), (-2.31, -6.28), (-3.48, -6.28)],
    'bath': [(-2.19, -5.01), (0.24, -5.01), (0.24, -6.28), (-2.19, -6.28)],
    'bed': [(0.36, -1.72), (3.48, -1.72), (3.48, -6.28), (0.36, -6.28)],
}
ROOM_RECTS = {
    'living': [(-3.48, 0.20, -3.50, 1.88), (0.20, 0.24, -3.50, -1.72)],
    'hall': [(-3.48, 0.24, -4.89, -3.62), (-3.48, -2.31, -6.28, -4.89)],
    'bath': [(-2.19, 0.24, -6.28, -5.01)],
    'bed': [(0.36, 3.48, -6.28, -1.72)],
}


def rect_faces(mb, rects, y, m, want, xb=(), zb=()):
    for (x0, x1, z0, z1) in rects:
        xs = [x0, x1] + [x for x in xb if x0 < x < x1]
        zs = [z0, z1] + [z for z in zb if z0 < z < z1]
        grid(mb, lambda u, v: (u, y, v), xs, zs, [], lambda a, b: m, want)


def build_floors():
    mb = MB('casa_suelos', dens=1.3)
    up = (0, 1, 0)
    # all rects of living + hall share x/z breaks so the floor is one connected island
    rect_faces(mb, ROOM_RECTS['living'], FL, M['floor'], up, xb=(-3.35, -2.45), zb=())
    rect_faces(mb, [(-3.35, -2.45, -3.62, -3.50)], FL, M['floor'], up)          # glazed door threshold
    rect_faces(mb, ROOM_RECTS['hall'], FL, M['floor'], up, xb=(-3.35, -2.45, -1.6, -0.85), zb=(-4.75, -3.95))
    rect_faces(mb, ROOM_RECTS['bath'], FL, M['floor_bath'], up, xb=(-1.6, -0.85))
    rect_faces(mb, ROOM_RECTS['bed'], FL, M['floor_bed'], up, zb=(-4.75, -3.95))
    rect_faces(mb, [(0.24, 0.36, -4.75, -3.95)], FL, M['floor_bed'], up)          # bedroom door threshold
    mb.done()
    # marble thresholds: bathroom door + entrance door
    th = MB('casa_umbrales', dens=0.8)
    F = Frame((0, 0, 0), (1, 0, 0), (0, 0, 1))
    lbox(th, F, -1.6, -0.85, FL - 0.01, FL + 0.006, -5.01, -4.89, M['marble'], skip=('b-', 'c-', 'c+', 'a-', 'a+'))
    lbox(th, F, -2.0, -0.8, FL - 0.02, FL + 0.012, 1.88, 2.125, {'*': M['marble'], 'c+': M['marble_ext']},
         skip=('b-', 'a-', 'a+', 'c-'))
    th.done()
    # red tile step pad in front of the entrance door (photo 09)
    st = MB('casa_escalon_puerta', dens=1.2)
    lbox(st, F, -2.14, -0.66, PY - 0.01, FL, 2.10, 2.44, M['step_tile'], skip=('b-', 'c-'))
    st.done()


def skirting(mb, path, poly, prof, mat, cap_extra=((0, 0),), caps=(True, True), up=(0, 1, 0), y=FL,
             want_inside=True, closed=False):
    pts = [(x, y, z) for (x, z) in path]
    sd = side_for(pts, poly, want_inside=want_inside)
    sweep(mb, pts, prof, mat, up=up, side=sd, closed=closed, caps=caps, cap_extra=cap_extra)


SK_INT = [(0.0, 0.07), (0.006, 0.069), (0.009, 0.064), (0.009, 0.0)]
SK_EXT = [(0.0, 0.075), (0.007, 0.073), (0.010, 0.066), (0.010, 0.0)]
SK_PIER = [(0.0, 0.10), (0.012, 0.098), (0.015, 0.092), (0.015, 0.0)]


def build_skirting():
    mb = MB('casa_rodapies', dens=0.7)
    L, H, B = ROOMS['living'], ROOMS['hall'], ROOMS['bed']
    for path in ([(-0.73, 1.88), (0.20, 1.88), (0.20, -1.72), (0.24, -1.72), (0.24, -3.50), (-2.38, -3.50)],
                 [(-3.42, -3.50), (-3.48, -3.50), (-3.48, 1.88), (-2.07, 1.88)]):
        skirting(mb, path, L, SK_INT, M['skirt_int'])
    for path in ([(-2.38, -3.62), (0.24, -3.62), (0.24, -3.88)],
                 [(0.24, -4.82), (0.24, -4.89), (-0.78, -4.89)],
                 [(-1.67, -4.89), (-2.31, -4.89), (-2.31, -6.28), (-3.48, -6.28), (-3.48, -3.62), (-3.42, -3.62)]):
        skirting(mb, path, H, SK_INT, M['skirt_int'])
    skirting(mb, [(0.36, -3.88), (0.36, -1.72), (3.48, -1.72), (3.48, -6.28), (0.36, -6.28), (0.36, -4.82)],
             B, SK_INT, M['skirt_int'])
    mb.done()
    # porch: terracotta skirting along the house walls and around the arcade piers
    me = MB('casa_zocalos_porche', dens=0.8)
    porch = [(-3.55, 2.10), (-3.55, 5.15), (3.55, 5.15), (3.55, -1.5), (0.42, -1.5), (0.42, 2.10)]
    for path in ([(-3.55, 2.10), (-2.14, 2.10)], [(-0.66, 2.10), (0.42, 2.10), (0.42, -1.5), (3.55, -1.5)]):
        skirting(me, path, porch, SK_EXT, M['skirt_ext'], y=PY)
    piers = [
        [(-3.9, 4.90), (-3.55, 4.90), (-3.55, 5.15), (-3.45, 5.15), (-3.45, 5.50), (-3.9, 5.50)],
        [(-0.45, 5.15), (0.45, 5.15), (0.45, 5.50), (-0.45, 5.50)],
        [(3.45, 5.15), (3.55, 5.15), (3.55, 4.40), (3.9, 4.40), (3.9, 5.50), (3.45, 5.50)],
        [(3.55, 1.25), (3.9, 1.25), (3.9, 1.80), (3.55, 1.80)],
    ]
    for poly in piers:
        pts = [(x, PY, z) for (x, z) in poly]
        sd = side_for(pts + [pts[0]], poly, want_inside=False)
        sweep(me, pts, SK_PIER, M['skirt_ext'], side=sd, closed=True)
    for path, poly in (([(3.55, -1.5), (3.55, -1.35), (3.9, -1.35), (3.9, -1.5)],
                        [(3.55, -1.5), (3.55, -1.35), (3.9, -1.35), (3.9, -1.5)]),
                       ([(-3.9, 2.10), (-3.9, 2.50), (-3.55, 2.50), (-3.55, 2.10)],
                        [(-3.9, 2.10), (-3.9, 2.50), (-3.55, 2.50), (-3.55, 2.10)])):
        pts = [(x, PY, z) for (x, z) in path]
        sd = side_for(pts, poly, want_inside=False)
        sweep(me, pts, SK_PIER, M['skirt_ext'], side=sd, caps=(True, True), cap_extra=((0, 0),))
    me.done()


CORNICE = [(0.115, 0.0), (0.115, -0.008), (0.104, -0.012), (0.098, -0.022), (0.090, -0.026)] + \
    [(0.088 - 0.068 * (1 - math.cos(a)), -0.028 - 0.072 * math.sin(a))
     for a in [PI / 2 * i / 7 for i in range(1, 8)]] + \
    [(0.016, -0.104), (0.016, -0.112), (0.010, -0.118), (0.007, -0.126), (0.007, -0.134), (0.0, -0.136)]
CORNICE_B = [(0.07, 0.0), (0.07, -0.006), (0.062, -0.01)] + \
    [(0.058 - 0.05 * (1 - math.cos(a)), -0.012 - 0.05 * math.sin(a)) for a in [PI / 2 * i / 5 for i in range(1, 6)]] + \
    [(0.0, -0.07)]


def build_ceilings():
    mb = MB('casa_techos', grp='ceil', dens=0.8)
    down = (0, -1, 0)
    for k, rects in ROOM_RECTS.items():
        rect_faces(mb, rects, TOP, M['ceil'], down)
    mb.done()
    cm = MB('casa_molduras', grp='ceil', dens=0.6)
    for room, prof, mk in (('living', CORNICE, 'cornice'), ('bed', CORNICE_B, 'cornice_b')):
        poly = ROOMS[room]
        pts = [(x, TOP, z) for (x, z) in poly]
        sd = side_for(pts + [pts[0]], poly, want_inside=True)
        sweep(cm, pts, prof, M[mk], side=sd, closed=True)
    cm.done()


# ================================================================================================
# porch slab, arcades, porch ceiling
# ================================================================================================
def build_porch_floor():
    mb = MB('casa_porche', dens=1.5)
    up = (0, 1, 0)
    P = lambda u, v: (u, PY, v)
    xs = [-3.55, 0.42, 3.55]
    zs = [-1.5, 2.10, 5.15]

    def inside(um, vm):
        if vm > 2.10:
            return M['porch_tile']
        return M['porch_tile'] if um > 0.42 else None
    grid(mb, P, xs, zs, [], inside, up)
    # thresholds under the arch openings (dark red step tiles)
    for (x0, x1, z0, z1) in ((-3.45, -0.45, 5.15, 5.50), (0.45, 3.45, 5.15, 5.50),
                             (3.55, 3.90, -1.35, 1.25), (3.55, 3.90, 1.80, 4.40), (-3.90, -3.55, 2.50, 4.90)):
        grid(mb, P, [x0, x1], [z0, z1], [], lambda a, b: M['step_tile'], up)
    # bullnose nosing + riser along the outer edge
    nos = [(0.0, 0.0), (0.0, PY - 0.016), (0.012, PY - 0.002), (0.03, PY)]
    path = [(-3.93, PY * 0, 2.10), (-3.93, 0, 5.53), (3.93, 0, 5.53), (3.93, 0, -1.5)]
    poly = [(-3.93, 2.10), (-3.93, 5.53), (3.93, 5.53), (3.93, -1.5), (0.42, -1.5), (0.42, 2.10)]
    sd = side_for(path, poly, want_inside=True)
    sweep(mb, path, nos, M['step_tile'], side=sd, caps=(True, True), cap_extra=((0.03, 0.0),))
    # end risers at the north ends of the side strips
    mb.quad((-3.90, 0, 2.10), (-3.70, 0, 2.10), (-3.70, PY, 2.10), (-3.90, PY, 2.10), M['step_tile'], (0, 0, -1))
    mb.quad((3.70, 0, -1.5), (3.90, 0, -1.5), (3.90, PY, -1.5), (3.70, PY, -1.5), M['step_tile'], (0, 0, -1))
    mb.done()


def arcade(name, axis, c, u0, u1, arches, out, end0=None, end1=None):
    """Porch arcade wall (thickness .35) with elliptical arches; arrises rounded."""
    t = 0.35
    wo, wi = c + out * t / 2, c - out * t / 2
    mb = MB(name, dens=1.2)
    pts = [(u0, PY)]
    for (uc, hw, sp, ri) in sorted(arches):
        pts += [(uc - hw, PY), (uc - hw, sp)]
        for i in range(1, 28):
            a = PI - PI * i / 28
            pts.append((uc + math.cos(a) * hw, sp + math.sin(a) * ri))
        pts += [(uc + hw, sp), (uc + hw, PY)]
    pts += [(u1, PY), (u1, TOP), (u0, TOP)]
    Po, Pi = wall_P(axis, wo), wall_P(axis, wi)
    mo, mi = M['render'], M['porch_w']
    fo = mb.face([Po(u, v) for (u, v) in pts], mo, wall_n(axis, out))
    fi = mb.face([Pi(u, v) for (u, v) in pts], mi, wall_n(axis, -out))
    ud = wall_u(axis)
    open_faces = []
    n = len(pts)
    for i in range(n):
        (ua, va), (ub, vb) = pts[i], pts[(i + 1) % n]
        if abs(va - PY) < 1e-6 and abs(vb - PY) < 1e-6:
            continue
        if abs(va - TOP) < 1e-6 and abs(vb - TOP) < 1e-6:
            continue
        if abs(ua - u0) < 1e-6 and abs(ub - u0) < 1e-6:
            continue
        if abs(ua - u1) < 1e-6 and abs(ub - u1) < 1e-6:
            continue
        du, dv = ub - ua, vb - va
        want = add(tuple(x * dv for x in ud), (0, 1, 0), -du)
        f = mb.face([Po(ua, va), Po(ub, vb), Pi(ub, vb), Pi(ua, va)], mi, want)
        if f:
            open_faces.append(f)
    for (uu, e, sgn) in ((u0, end0, -1), (u1, end1, 1)):
        if e is None:
            continue
        wa, wb = e
        Pa, Pb = wall_P(axis, wa), wall_P(axis, wb)
        mb.quad(Pa(uu, PY), Pb(uu, PY), Pb(uu, TOP), Pa(uu, TOP), mo, tuple(x * sgn for x in ud))
    # round the arrises of the openings
    of = set(open_faces)
    edges = [e for e in mb.bm.edges if len(e.link_faces) == 2 and
             (e.link_faces[0] in of) != (e.link_faces[1] in of)]
    if edges:
        bmesh.ops.bevel(mb.bm, geom=edges, offset=0.014, segments=2, affect='EDGES', profile=0.5, clamp_overlap=True)
    return mb.done()


def build_arcades():
    arcade('casa_arcada_s', 'x', 5.325, -3.9, 3.9, [(-1.95, 1.5, 1.75, 0.72), (1.95, 1.5, 1.75, 0.72)], 1,
           end0=(5.15, 5.5), end1=(5.15, 5.5))
    arcade('casa_arcada_e', 'z', 3.725, -1.5, 5.15, [(-0.05, 1.3, 1.75, 0.68), (3.1, 1.3, 1.75, 0.68)], 1,
           end0=(3.70, 3.90), end1=None)
    arcade('casa_arcada_o', 'z', -3.725, 2.10, 5.15, [(3.7, 1.2, 1.75, 0.62)], -1,
           end0=(-3.70, -3.90), end1=None)


# ================================================================================================
# windows, shutters, doors
# ================================================================================================
def opening_frame(axis, c_outer, out, uc, base_y):
    if axis == 'x':
        en = (0, 0, out)
        eu = (out, 0, 0)
        o = (uc, base_y, c_outer)
    else:
        en = (out, 0, 0)
        eu = (0, 0, -out)
        o = (c_outer, base_y, uc)
    return Frame(o, eu, en)


def ring_faces(mb, F, a0, a1, b0, b1, w, c0, c1, m_front, m_back, m_in, holes=None, extra_a=(), extra_b=()):
    """Frame ring / plate: rect (a0..a1, b0..b1) at depth c0..c1 minus a centre hole (border w) or
    explicit holes. Front (c1) and back (c0) faces + hole reveals."""
    if holes is None:
        holes = [(a0 + w, a1 - w, b0 + w, b1 - w)]
    As = breaks(a0, a1, holes, extra_a)
    Bs = breaks(b0, b1, holes, extra_b, (2, 3))
    grid(mb, lambda a, b: F(a, b, c1), As, Bs, holes, lambda a, b: m_front, F.dir(0, 0, 1))
    grid(mb, lambda a, b: F(a, b, c0), As, Bs, holes, lambda a, b: m_back, F.dir(0, 0, -1))
    for (ha, hb, hc, hd) in holes:
        mb.quad(F(ha, hc, c0), F(ha, hd, c0), F(ha, hd, c1), F(ha, hc, c1), m_in, F.dir(1, 0, 0))
        mb.quad(F(hb, hc, c0), F(hb, hd, c0), F(hb, hd, c1), F(hb, hc, c1), m_in, F.dir(-1, 0, 0))
        mb.quad(F(ha, hc, c0), F(hb, hc, c0), F(hb, hc, c1), F(ha, hc, c1), m_in, F.dir(0, 1, 0))
        mb.quad(F(ha, hd, c0), F(hb, hd, c0), F(hb, hd, c1), F(ha, hd, c1), m_in, F.dir(0, -1, 0))


def pane_grid(a0, a1, b0, b1, cols, rows, mw):
    out = []
    pw = (a1 - a0 - (cols - 1) * mw) / cols
    ph = (b1 - b0 - (rows - 1) * mw) / rows
    for i in range(cols):
        for j in range(rows):
            x = a0 + i * (pw + mw)
            y = b0 + j * (ph + mw)
            out.append((x, x + pw, y, y + ph))
    return out


def louvre_leaf(mb, F, Lw, H, t0, t1, zones, m, m_iron, hinge_side=True):
    """Louvred shutter leaf in a local frame F(s,b,t): s 0..Lw from the hinge, b 0..H, t0..t1 thick.
    zones: [(b0,b1)] louvre bands between rails. Stiles 5.5 cm."""
    st = 0.055
    holes = [(st, Lw - st, z0, z1) for (z0, z1) in zones]
    ring_faces(mb, F, 0, Lw, 0, H, 0, t0, t1, m, m, m, holes=holes)
    # perimeter
    for (pa, pb, d) in (((0, 0), (0, H), (-1, 0, 0)), ((Lw, 0), (Lw, H), (1, 0, 0))):
        mb.quad(F(pa[0], pa[1], t0), F(pb[0], pb[1], t0), F(pb[0], pb[1], t1), F(pa[0], pa[1], t1), m, F.dir(*d))
    mb.quad(F(0, H, t0), F(Lw, H, t0), F(Lw, H, t1), F(0, H, t1), m, F.dir(0, 1, 0))
    mb.quad(F(0, 0, t0), F(Lw, 0, t0), F(Lw, 0, t1), F(0, 0, t1), m, F.dir(0, -1, 0))
    # slats (tilted 40 deg, outer edge lower)
    tc = (t0 + t1) / 2
    al = math.radians(40)
    L2 = (t1 - t0) * 0.62
    th = 0.0045
    dt, db = math.cos(al), -math.sin(al)
    nt, nb_ = math.sin(al), math.cos(al)          # slat upper-surface normal in (t,b)
    pitch = 0.044
    for (z0, z1) in zones:
        k = max(1, int((z1 - z0) / pitch))
        pz = (z1 - z0) / k
        for i in range(k):
            bc = z0 + pz * (i + 0.5)
            pf = (tc + dt * L2, bc + db * L2)
            pb = (tc - dt * L2, bc - db * L2)
            corners = [(pf[0] + nt * th, pf[1] + nb_ * th), (pb[0] + nt * th, pb[1] + nb_ * th),
                       (pb[0] - nt * th, pb[1] - nb_ * th), (pf[0] - nt * th, pf[1] - nb_ * th)]
            # upper, back edge, lower, front edge
            for q in range(4):
                (ta, ba), (tb, bb) = corners[q], corners[(q + 1) % 4]
                mid = ((ta + tb) / 2 - tc, (ba + bb) / 2 - bc)
                mb.quad(F(st, ba, ta), F(Lw - st, ba, ta), F(Lw - st, bb, tb), F(st, bb, tb), m,
                        F.dir(0, mid[1], mid[0]))
    # iron strap hinges on the outer face (hinge side)
    rails = [0.0] + [z1 for (z0, z1) in zones]
    b_lo = min(zones[0][0], 0.09)
    for (bh, bt) in ((b_lo * 0.3, b_lo * 0.75), (H - 0.06, H - 0.02)):
        lbox(mb, F, 0.0, 0.16, bh, bt, t1, t1 + 0.004, m_iron, skip=('c-',))


class _FnFrame(Frame):
    def __init__(self, f):
        self.f = f

    def __call__(self, a, b, c):
        return self.f(a, b, c)


def window(mbw, mbg, wall, op, phis, ncols=2, nrows=3, glass='glass', closed_shutters=False):
    ax, c, s = wall['axis'], wall['c'], wall['out']
    wo = c + s * WT / 2
    ua, ub, va, vb, kind, name = op
    W, H = ub - ua, vb - va
    F = opening_frame(ax, wo, s, (ua + ub) / 2, va)
    porch = wall['om'] == 'porch_w'
    we, wi = M['wood_ext'], M['wood_int']
    # fixed frame (marco)
    fw = 0.05
    c0, c1 = -FR - 0.065, -FR
    ring_faces(mbw, F, -W / 2, W / 2, 0, H, fw, c0, c1, we, wi, wi)
    # sashes
    a0, a1, b0, b1 = -W / 2 + fw, W / 2 - fw, fw, H - fw
    sw, mw = 0.045, 0.022
    holes = []
    for (l0, l1) in ((a0, 0.0), (0.0, a1)):
        holes += pane_grid(l0 + sw, l1 - sw, b0 + sw, b1 - 0.055, ncols, nrows, mw)
    ring_faces(mbw, F, a0, a1, b0, b1, 0, -FR - 0.055, -FR - 0.012, we, wi, wi, holes=holes, extra_a=(0.0,))
    for (pa, pb, pc, pd) in holes:
        mbg.quad(F(pa, pc, -FR - 0.033), F(pb, pc, -FR - 0.033), F(pb, pd, -FR - 0.033), F(pa, pd, -FR - 0.033),
                 M[glass], F.dir(0, 0, 1))
    # brass espagnolette knob (interior)
    lbox(mbw, F, -0.012, 0.012, H * 0.5, H * 0.5 + 0.09, -FR - 0.07, -FR - 0.055, M['brass_int'], skip=('c+',))
    # exterior sill with drip
    sill_m = M['render_c'] if not porch else M['porch_w']
    mbw.quad(F(-W / 2, 0, -FR), F(W / 2, 0, -FR), F(W / 2, 0, 0), F(-W / 2, 0, 0), sill_m, F.dir(0, 1, 0))
    prof = [(0.0, 0.0), (0.045, -0.007), (0.052, -0.014), (0.052, -0.05), (0.036, -0.05), (0.034, -0.04),
            (0.024, -0.04), (0.022, -0.05), (0.0, -0.05)]
    ex = 0.06
    path = [F(-W / 2 - ex, 0, 0), F(W / 2 + ex, 0, 0)]
    # sweep along the wall: side = outward, up = (0,1,0)
    sd = 1 if dot(norm(cross((0, 1, 0), F.dir(1, 0, 0))), F.dir(0, 0, 1)) > 0 else -1
    sweep(mbw, [(p[0], p[1], p[2]) for p in path], prof, sill_m, side=sd, caps=(True, True))
    # exterior trim (cerco) around the opening on the facade
    cw, cp_ = 0.05, 0.016
    lbox(mbw, F, -W / 2 - cw, -W / 2, 0.0, H + cw, 0, cp_, we, skip=('c-', 'b-'))
    lbox(mbw, F, W / 2, W / 2 + cw, 0.0, H + cw, 0, cp_, we, skip=('c-', 'b-'))
    lbox(mbw, F, -W / 2, W / 2, H, H + cw, 0, cp_, we, skip=('c-', 'a-', 'a+', 'b-'))
    # interior marble sill
    T = WT
    lbox(mbw, F, -W / 2, W / 2, -0.005, 0.02, -T, -FR - 0.065, M['marble'], skip=('a-', 'a+', 'c+', 'b-', 'c-'))
    lbox(mbw, F, -W / 2 - 0.03, W / 2 + 0.03, -0.012, 0.02, -T - 0.03, -T, M['marble'], skip=('c+',))
    # shutters (mallorquinas)
    Lw = W / 2 - 0.003
    zones = [(0.09, H - 0.075)] if H < 1.4 else [(0.09, H * 0.46), (H * 0.46 + 0.06, H - 0.075)]
    for sx, phi in ((1, phis[0]), (-1, phis[1])):
        ha = -sx * W / 2
        LF = _FnFrame(lambda s_, b, t, sx=sx, phi=phi, ha=ha: F(
            ha + sx * (s_ * math.cos(phi) - t * math.sin(phi)), b, 0.02 + s_ * math.sin(phi) + t * math.cos(phi)))
        LF.dir = (lambda da, db, dc, LF=LF: sub(LF(da + 0.3, db + 0.5, dc - 0.03), LF(0.3, 0.5, -0.03)))
        louvre_leaf(mbw, LF, Lw, H - 0.01, -0.055, -0.02, zones, we, M['iron'])


def door_leaf(mb, mbg, F, Lw, H, T, mats, zones, glass='glass', stile=0.09):
    """Panelled / glazed door leaf in frame F(s,b,t): s 0..Lw, b 0..H, t -T/2..T/2.
    mats: (front +t, back -t, edges). zones: ('panel', s0,s1,b0,b1) | ('glass', s0,s1,b0,b1,cols,rows,rise)."""
    mf, mk, me = mats
    t1, t0 = T / 2, -T / 2
    holes = [(z[1], z[2], z[3], z[4]) for z in zones]
    xb = []
    for z in zones:
        if z[0] == 'glass' and z[7] > 0:
            xb.append(z[4] - z[7] - 0.0)
    As = breaks(0, Lw, holes)
    Bs = breaks(0, H, holes, xb, (2, 3))
    grid(mb, lambda a, b: F(a, b, t1), As, Bs, holes, lambda a, b: mf, F.dir(0, 0, 1))
    grid(mb, lambda a, b: F(a, b, t0), As, Bs, holes, lambda a, b: mk, F.dir(0, 0, -1))
    # leaf perimeter
    mb.quad(F(0, 0, t0), F(0, H, t0), F(0, H, t1), F(0, 0, t1), me, F.dir(-1, 0, 0))
    mb.quad(F(Lw, 0, t0), F(Lw, H, t0), F(Lw, H, t1), F(Lw, 0, t1), me, F.dir(1, 0, 0))
    mb.quad(F(0, H, t0), F(Lw, H, t0), F(Lw, H, t1), F(0, H, t1), me, F.dir(0, 1, 0))
    mb.quad(F(0, 0, t0), F(Lw, 0, t0), F(Lw, 0, t1), F(0, 0, t1), me, F.dir(0, -1, 0))
    for z in zones:
        s0, s1, b0, b1 = z[1:5]
        if z[0] == 'panel':
            tb = 0.006
            for sg, m in ((1, mf), (-1, mk)):
                # reveal from the board to the face
                tA, tB = sg * tb, sg * T / 2
                mb.quad(F(s0, b0, tA), F(s0, b1, tA), F(s0, b1, tB), F(s0, b0, tB), me, F.dir(1, 0, 0))
                mb.quad(F(s1, b0, tA), F(s1, b1, tA), F(s1, b1, tB), F(s1, b0, tB), me, F.dir(-1, 0, 0))
                mb.quad(F(s0, b0, tA), F(s1, b0, tA), F(s1, b0, tB), F(s0, b0, tB), me, F.dir(0, 1, 0))
                mb.quad(F(s0, b1, tA), F(s1, b1, tA), F(s1, b1, tB), F(s0, b1, tB), me, F.dir(0, -1, 0))
                e = min(0.04, (s1 - s0) * 0.2, (b1 - b0) * 0.2)
                tr = sg * (tb + 0.008)
                o = [F(s0, b0, tA), F(s1, b0, tA), F(s1, b1, tA), F(s0, b1, tA)]
                i_ = [F(s0 + e, b0 + e, tr), F(s1 - e, b0 + e, tr), F(s1 - e, b1 - e, tr), F(s0 + e, b1 - e, tr)]
                for q in range(4):
                    mb.face([o[q], o[(q + 1) % 4], i_[(q + 1) % 4], i_[q]], m, F.dir(0, 0, sg))
                mb.face(i_, m, F.dir(0, 0, sg))
        else:
            cols, rows, rise = z[5], z[6], z[7]
            bs = b1 - rise if rise > 0 else b1
            tg = T / 2 - 0.008
            # jambs + sill reveal of the glazed hole (below the arch spring)
            mb.quad(F(s0, b0, t0), F(s0, bs, t0), F(s0, bs, t1), F(s0, b0, t1), me, F.dir(1, 0, 0))
            mb.quad(F(s1, b0, t0), F(s1, bs, t0), F(s1, bs, t1), F(s1, b0, t1), me, F.dir(-1, 0, 0))
            mb.quad(F(s0, b0, t0), F(s1, b0, t0), F(s1, b0, t1), F(s0, b0, t1), me, F.dir(0, 1, 0))
            if rise <= 0:
                mb.quad(F(s0, b1, t0), F(s1, b1, t0), F(s1, b1, t1), F(s0, b1, t1), me, F.dir(0, -1, 0))
                arc = []
            else:
                sc, hw = (s0 + s1) / 2, (s1 - s0) / 2
                arc = ellipse_pts(sc, bs, hw, rise - 0.012, 16)
                # spandrel infill: polygon above the arch inside the rect hole
                for i in range(len(arc) - 1):
                    (pa, qa), (pb, qb) = arc[i], arc[i + 1]
                    for (tt, mm, dd) in ((t1, mf, 1), (t0, mk, -1)):
                        mb.face([F(pa, qa, tt), F(pb, qb, tt), F(pb, b1, tt), F(pa, b1, tt)], mm, F.dir(0, 0, dd))
                for i in range(len(arc) - 1):
                    (pa, qa), (pb, qb) = arc[i], arc[i + 1]
                    mid = ((pa + pb) / 2 - sc, (qa + qb) / 2 - bs)
                    mb.quad(F(pa, qa, t0), F(pb, qb, t0), F(pb, qb, t1), F(pa, qa, t1), me,
                            F.dir(-mid[0], -mid[1], 0))
            # glass
            gpoly = [(s0, b0), (s1, b0)] + (list(reversed(arc)) if arc else [(s1, b1), (s0, b1)])
            mbg.face([F(a, b, 0.0) for (a, b) in gpoly], M[glass], F.dir(0, 0, 1))
            # muntins
            mw = 0.022
            gw = (s1 - s0 - (cols - 1) * mw) / cols
            gh = (bs - b0 - (rows - 1) * mw) / rows
            bars = []
            for i in range(1, cols):
                x = s0 + i * gw + (i - 1) * mw
                bars.append(((x + mw / 2, b0), (x + mw / 2, bs)))
            for j in range(1, rows):
                y = b0 + j * gh + (j - 1) * mw
                bars.append(((s0, y + mw / 2), (s1, y + mw / 2)))
            if arc:
                bars.append(((s0, bs - mw / 2 + 0.0), (s1, bs - mw / 2)))
                sc = (s0 + s1) / 2
                rh = (s1 - s0) * 0.17
                hub = ellipse_pts(sc, bs, rh, rh, 6)
                for i in range(6):
                    bars.append((hub[i], hub[i + 1]))
                for k in (1, 2, 3):
                    a = PI - PI * k / 4
                    bars.append(((sc + math.cos(a) * rh, bs + math.sin(a) * rh),
                                 (sc + math.cos(a) * (hw - 0.006), bs + math.sin(a) * (rise - 0.02))))
            for (p0, p1) in bars:
                dx, dy = p1[0] - p0[0], p1[1] - p0[1]
                L = math.hypot(dx, dy) or 1
                nx, ny = -dy / L * mw / 2, dx / L * mw / 2
                q = [(p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny), (p1[0] - nx, p1[1] - ny), (p0[0] - nx, p0[1] - ny)]
                mb.face([F(a, b, tg) for (a, b) in q], mf, F.dir(0, 0, 1))
                mb.face([F(a, b, -tg) for (a, b) in q], mk, F.dir(0, 0, -1))
                for k in range(4):
                    (xa, ya), (xb_, yb) = q[k], q[(k + 1) % 4]
                    mid = ((xa + xb_) / 2 - (p0[0] + p1[0]) / 2, (ya + yb) / 2 - (p0[1] + p1[1]) / 2)
                    mb.quad(F(xa, ya, -tg), F(xb_, yb, -tg), F(xb_, yb, tg), F(xa, ya, tg), me, F.dir(mid[0], mid[1], 0))


def rot_leaf(F, ha, hc, sx, psi, inward=True):
    """Door leaf hinge mapping: leaf local (s,b,t) with t measured from the hinge face."""
    cs, sn = math.cos(psi), math.sin(psi)
    sg = -1 if inward else 1

    def f(s, b, t):
        x = s * cs - sg * t * sn
        tt = sg * s * sn + t * cs
        return F(ha + sx * x, b, hc + tt)
    LF = _FnFrame(f)
    LF.dir = lambda da, db, dc: sub(f(0.3 + da, 0.5 + db, dc), f(0.3, 0.5, 0.0))
    return LF


def architrave(mb, wall_axis, plane_w, nsign, ua, ub, y0, yh, mat, width=0.07):
    """Moulded door architrave on a wall face around an opening (u from ua to ub, up to yh)."""
    P = wall_P(wall_axis, plane_w)
    o = wall_n(wall_axis, nsign)
    prof = [(0.0, 0.0), (0.0, 0.016), (0.008, 0.02), (0.03, 0.021), (0.05, 0.02), (0.062, 0.016),
            (width, 0.012), (width, 0.0)]
    path = [P(ua, y0), P(ua, yh), P(ub, yh), P(ub, y0)]
    # side: away from the opening
    t = norm(sub(path[1], path[0]))
    s = norm(cross(o, t))
    ud = wall_u(wall_axis)
    sd = 1 if dot(s, ud) < 0 else -1
    sweep(mb, path, prof, mat, up=o, side=sd)


def build_windows():
    mbw = MB('casa_ventanas', dens=0.9)
    mbg = MB('casa_vidrios', kind='glass')
    walls = {w['n']: w for w in EXT}
    spec = {
        'W1': (math.radians(112), math.radians(150), 2, 3, 'glass'),
        'W2': (math.radians(125), math.radians(140), 2, 3, 'glass'),
        'W3': (math.radians(165), math.radians(160), 2, 3, 'glass'),
        'W4': (math.radians(105), math.radians(92), 2, 3, 'glass'),
        'W5': (math.radians(62), math.radians(48), 1, 3, 'glass_frost'),
        'W6': (math.radians(140), math.radians(118), 2, 3, 'glass'),
    }
    for w in EXT:
        for op in w['ops']:
            if op[4] != 'win':
                continue
            a, b, cols, rows, g = spec[op[5]]
            window(mbw, mbg, w, op, (a, b), cols, rows, g)
    # bathroom window: wide moulded interior architrave on the tiled wall (photo 17)
    wN = walls['N']
    ua, ub, va, vb = wN['ops'][0][:4]
    P = wall_P('x', -6.28)
    prof = [(0.0, 0.0), (0.0, 0.02), (0.012, 0.024), (0.045, 0.026), (0.06, 0.02), (0.075, 0.014), (0.08, 0.0)]
    pts = [P(ua, va), P(ua, vb), P(ub, vb), P(ub, va)]
    sweep(mbw, pts, prof, M['wood_int'], up=(0, 0, 1), side=1, closed=True)
    mbw.done()
    mbg.done()


def build_doors():
    mbd = MB('casa_puertas', dens=0.9)
    mbg = MB('casa_vidrios_puertas', kind='glass')
    walls = {w['n']: w for w in EXT}
    # ---------------- entrance double door (S1) ----------------
    w = walls['S1']
    ua, ub, va, vb = -2.0, -0.8, FL, FL + 2.3
    W, H = ub - ua, vb - va
    wo = w['c'] + WT / 2
    F = opening_frame('x', wo, 1, (ua + ub) / 2, va)
    we, wi = M['wood_ext'], M['wood_int']
    cf = -0.08                                     # door frame plane
    # door frame (cerco): jambs + head, 7 cm deep
    ring_faces(mbd, F, -W / 2, W / 2, -0.001, H, 0, cf - 0.07, cf, we, wi, wi,
               holes=[(-W / 2 + 0.05, W / 2 - 0.05, -0.002, H - 0.05)])
    # leaves: 0.55 x 2.24, 4.5 cm
    Lw, Hl, T = W / 2 - 0.05, H - 0.06, 0.045
    zones = [('glass', 0.09, Lw - 0.09, 1.19, Hl - 0.10, 3, 3, 0.22),
             ('panel', 0.09, Lw / 2 - 0.012, 0.20, 1.07), ('panel', Lw / 2 + 0.012, Lw - 0.09, 0.20, 1.07)]
    hc = cf - 0.07 + 0.005                         # hinge on the inner face line
    # west leaf open inward ~72 deg (int materials), east leaf closed
    LFw = rot_leaf(F, -W / 2 + 0.05, hc, 1, math.radians(72), inward=True)
    door_leaf(mbd, mbg, _shift(LFw, 0, 0.01, T / 2), Lw, Hl, T, (wi, wi, wi), zones)
    LFe = rot_leaf(F, W / 2 - 0.05, hc, -1, 0.0, inward=True)
    door_leaf(mbd, mbg, _shift(LFe, 0, 0.01, T / 2), Lw, Hl, T, (we, wi, wi), _mirror_zones(zones, Lw))
    # brass lever handles
    for (x, cc) in ((W / 2 - 0.05 - Lw + 0.05, cf + 0.004),):
        lbox(mbd, F, x - 0.015, x + 0.015, 1.10, 1.26, cf - 0.002, cf + 0.012, M['brass'], skip=('c-',))
        lbox(mbd, F, x - 0.07, x + 0.01, 1.12, 1.14, cf + 0.012, cf + 0.03, M['brass'])
    # outer louvred leaves (mallorquinas) hinged at the outer face, opened ~100 deg onto the porch
    zl = [(0.22, 0.98), (1.08, H - 0.09)]
    for sx, phi in ((1, math.radians(100)), (-1, math.radians(96))):
        ha = -sx * W / 2
        LF = _FnFrame(lambda s_, b, t, sx=sx, phi=phi, ha=ha: F(
            ha + sx * (s_ * math.cos(phi) - t * math.sin(phi)), b, 0.02 + s_ * math.sin(phi) + t * math.cos(phi)))
        LF.dir = (lambda da, db, dc, LF=LF: sub(LF(da + 0.3, db + 0.5, dc - 0.03), LF(0.3, 0.5, -0.03)))
        louvre_leaf(mbd, LF, W / 2 - 0.004, H - 0.01, -0.058, -0.02, zl, we, M['iron'])
    # exterior architrave + crown moulding (photo 09)
    aw = 0.085
    lbox(mbd, F, -W / 2 - aw, -W / 2, 0.0, H + aw, 0, 0.02, we, skip=('c-', 'b-'))
    lbox(mbd, F, W / 2, W / 2 + aw, 0.0, H + aw, 0, 0.02, we, skip=('c-', 'b-'))
    lbox(mbd, F, -W / 2, W / 2, H, H + aw, 0, 0.02, we, skip=('c-', 'a-', 'a+', 'b-'))
    crown = [(0.0, 0.0), (0.0, 0.025), (0.018, 0.03), (0.03, 0.045), (0.05, 0.06), (0.06, 0.07), (0.06, 0.085),
             (0.0, 0.09)]
    cpath = [F(-W / 2 - aw - 0.0, H + aw, 0.02), F(W / 2 + aw, H + aw, 0.02)]
    sweep(mbd, cpath, [(d, h) for (d, h) in reversed(crown)], we, side=-1, caps=(True, True))
    # interior architrave (white)
    architrave(mbd, 'x', w['c'] - WT / 2, -1, ua, ub, FL, vb, wi)
    # ---------------- interior doors ----------------
    wd = M['wood_red']
    jambs = [
        # axis, centre, ua, ub, head, hinge side (+1: at ua), leaf mat, open angle, swing side (+1/-1 normal)
        ('z', 0.30, -4.75, -3.95, FL + 2.1, 1, M['wood_red'], 88, 1),      # bedroom: hinge at z -4.75? -> see below
        ('x', -4.95, -1.6, -0.85, FL + 2.1, -1, M['wood_honey'], 95, -1),   # bathroom: hinge at x -0.85, into bath
    ]
    for (axd, cc, a0, a1, yh, hs, lm, ang, swing) in jambs:
        lining(mbd, axd, cc, a0, a1, yh, wd)
        Fd = opening_frame(axd, cc, swing, (a0 + a1) / 2, FL)
        Wd = a1 - a0
        Lw = Wd - 0.04 - 0.006
        zones = [('panel', 0.11, Lw - 0.11, 1.05, 1.92), ('panel', 0.11, Lw - 0.11, 0.2, 0.93)]
        hx = -Wd / 2 + 0.02 if (hs * (1 if axd == 'x' else -1) * swing) > 0 else Wd / 2 - 0.02
        sx = 1 if hx < 0 else -1
        LF = rot_leaf(Fd, hx, IT / 2, sx, math.radians(ang), inward=False)
        door_leaf(mbd, mbg, _shift(LF, 0.003, 0.008, 0.02), Lw, yh - FL - 0.012, 0.04, (lm, lm, lm), zones)
        # handle
        LH = _shift(LF, 0.003, 0.008, 0.02)
        lbox(mbd, LH, Lw - 0.08, Lw - 0.05, 0.98, 1.12, 0.02, 0.028, M['brass_int'], skip=('c-',))
        lbox(mbd, LH, Lw - 0.17, Lw - 0.06, 1.03, 1.05, 0.028, 0.045, M['brass_int'])
        lbox(mbd, LH, Lw - 0.08, Lw - 0.05, 0.98, 1.12, -0.028, -0.02, M['brass_int'], skip=('c+',))
        lbox(mbd, LH, Lw - 0.17, Lw - 0.06, 1.03, 1.05, -0.045, -0.028, M['brass_int'])
    # glazed double door living <-> hall (wall z=-3.56), both leaves open into the hall
    lining(mbd, 'x', -3.56, -3.35, -2.45, FL + 2.15, wd)
    Fd = opening_frame('x', -3.56, -1, (-3.35 - 2.45) / 2, FL)
    Wd = 0.9
    Lw = Wd / 2 - 0.02 - 0.004
    wh = M['wood_honey']      # honey/amber sapele leaves, lighter than the bedroom door (photos 15/21/36)
    zones = [('glass', 0.075, Lw - 0.075, 1.0, 1.95, 3, 3, 0.15), ('panel', 0.075, Lw - 0.075, 0.2, 0.9)]
    for sx, ang in ((1, 82), (-1, 78)):
        hx = -sx * (Wd / 2 - 0.02)
        LF = rot_leaf(Fd, hx, IT / 2, sx, math.radians(ang), inward=False)
        door_leaf(mbd, mbg, _shift(LF, 0.002, 0.008, 0.02), Lw, 2.15 - 0.012, 0.04, (wh, wh, wh), zones,
                  glass='glass_sat', stile=0.075)
        LH = _shift(LF, 0.002, 0.008, 0.02)
        lbox(mbd, LH, Lw - 0.06, Lw - 0.035, 0.98, 1.12, 0.02, 0.028, M['brass_int'], skip=('c-',))
        lbox(mbd, LH, Lw - 0.06, Lw - 0.035, 0.98, 1.12, -0.028, -0.02, M['brass_int'], skip=('c+',))
    mbd.done()
    mbg.done()


def _shift(F, ds, db, dt):
    f = F

    def g(s, b, t):
        return f(s + ds, b + db, t + dt)
    G = _FnFrame(g)
    G.dir = lambda da, db_, dc: sub(g(0.3 + da, 0.5 + db_, dc), g(0.3, 0.5, 0.0))
    return G


def _mirror_zones(zones, Lw):
    out = []
    for z in zones:
        z = list(z)
        z[1], z[2] = Lw - z[2], Lw - z[1]
        out.append(tuple(z))
    return out


def lining(mb, axis, c, ua, ub, yh, m):
    """Wood jamb lining + stop + architraves on both faces of a partition door opening."""
    t = IT / 2
    Pa, Pb = wall_P(axis, c - t), wall_P(axis, c + t)
    ud = wall_u(axis)
    mb.quad(Pa(ua, FL), Pb(ua, FL), Pb(ua, yh), Pa(ua, yh), m, ud)
    mb.quad(Pa(ub, FL), Pb(ub, FL), Pb(ub, yh), Pa(ub, yh), m, tuple(-x for x in ud))
    mb.quad(Pa(ua, yh), Pb(ua, yh), Pb(ub, yh), Pa(ub, yh), m, (0, -1, 0))
    # door stop strip (1.2 x 3 cm) in the middle of the lining
    F = opening_frame(axis, c, 1, (ua + ub) / 2, FL)
    W = ub - ua
    sk = ('c-',)
    lbox(mb, F, -W / 2, -W / 2 + 0.012, 0, yh - FL, -0.015, 0.015, m, skip=('a-', 'b-'))
    lbox(mb, F, W / 2 - 0.012, W / 2, 0, yh - FL, -0.015, 0.015, m, skip=('a+', 'b-'))
    lbox(mb, F, -W / 2 + 0.012, W / 2 - 0.012, yh - FL - 0.012, yh - FL, -0.015, 0.015, m, skip=('b+', 'a-', 'a+'))
    for sg in (1, -1):
        architrave(mb, axis, c + sg * t, sg, ua, ub, FL, yh, m)


# ================================================================================================
# porch screens, lanterns
# ================================================================================================
def screen(mb, mbg, axis, w_plane, nsign, u0, u1, y1):
    """Roll-down mosquito screen: dark mesh with a clear PVC window, alu rails, cassette."""
    P = wall_P(axis, w_plane)
    th = 0.004
    F = opening_frame(axis, w_plane, nsign, (u0 + u1) / 2, PY)
    W = u1 - u0
    Hs = y1 - PY - 0.02
    win = (-W / 2 + 0.16, W / 2 - 0.16, 0.42, Hs - 0.42)
    ring_faces(mb, F, -W / 2, W / 2, 0.035, Hs, 0, -th, th, M['screen'], M['screen'], M['screen'], holes=[win])
    mbg.quad(F(win[0], win[2], 0), F(win[1], win[2], 0), F(win[1], win[3], 0), F(win[0], win[3], 0), M['pvc'],
             F.dir(0, 0, 1))
    # bottom bar, side rails, cassette
    lbox(mb, F, -W / 2, W / 2, 0.0, 0.035, -0.012, 0.012, M['alu'], skip=('a-', 'a+', 'b-'))
    for a in (-W / 2 - 0.03, W / 2):
        lbox(mb, F, a, a + 0.03, -PY + PY, Hs + 0.02, -0.02, 0.02, M['alu'], skip=('b-',))
    lbox(mb, F, -W / 2 - 0.04, W / 2 + 0.04, Hs, Hs + 0.13, -0.065, 0.065, M['alu'])


def lantern_pendant(x, z, name):
    """Hexagonal black iron lantern hanging from the porch ceiling (bottom ~2.05 m)."""
    ir, gl = M['iron'], M['glow']
    yb = TOP - 0.92
    lib.cyl(0.006, 0.006, 0.5, ir, x, TOP - 0.5, z, n=6, name=name + '_cadena', grp='roof', dens=0.2)
    lib.cyl(0.035, 0.035, 0.02, ir, x, TOP - 0.02, z, n=12, name=name + '_florón', grp='roof', dens=0.2,
            caps=(False, True))
    lib.cyl(0.04, 0.17, 0.11, ir, x, yb + 0.30, z, n=6, name=name + '_tapa', dens=0.4, caps=(True, True))
    lib.cyl(0.012, 0.03, 0.08, ir, x, yb + 0.41, z, n=6, name=name + '_anilla', dens=0.2)
    lib.cyl(0.135, 0.105, 0.26, gl, x, yb + 0.04, z, n=6, name=name + '_vidrio', dens=0.5, caps=(False, False))
    lib.cyl(0.11, 0.11, 0.04, ir, x, yb, z, n=6, name=name + '_base', dens=0.3, caps=(True, True))
    lib.cyl(0.02, 0.0, 0.07, ir, x, yb - 0.07, z, n=6, name=name + '_remate', dens=0.2)
    for i in range(6):
        a = i * PI / 3
        lib.box(0.014, 0.27, 0.014, ir, x + math.cos(a) * 0.12, yb + 0.035, z + math.sin(a) * 0.12, ry=-a,
                name=name + '_barra', dens=0.2)
    lamp(x, yb + 0.17, z, '#ffc27a', 28, radius=0.06, moods=('tarde', 'noche'), name=name + '_luz',
         glow=(0.55, '#ffc98a'))


def lantern_wall(x, y, z, face, color='white', name='casa_aplique'):
    """Half-hexagonal wall lantern (photo 14). face: outward unit vector (x or z axis)."""
    m = M['lamp_white'] if color == 'white' else M['iron']
    gl = M['glow']
    mb = MB(name, dens=0.5)
    nx, nz = face
    F = Frame((x, y, z), (nz, 0, -nx) if nx else (nz, 0, 0), (nx, 0, nz))
    if not nx:
        F = Frame((x, y, z), (nz, 0, 0), (0, 0, nz))
    lbox(mb, F, -0.07, 0.07, 0.0, 0.34, 0.0, 0.02, m, skip=('c-',))           # back plate
    hexr = 0.075
    pts = [(math.cos(a) * hexr, math.sin(a) * hexr + 0.0) for a in [0, PI / 3, 2 * PI / 3, PI]]
    for i in range(3):
        (a0, c0), (a1, c1) = pts[i], pts[i + 1]
        mb.face([F(a0, 0.06, c0 + 0.02), F(a1, 0.06, c1 + 0.02), F(a1, 0.26, c1 + 0.02), F(a0, 0.26, c0 + 0.02)], gl,
                F.dir((a0 + a1) / 2, 0, (c0 + c1) / 2))
        # frame posts
        lbox(mb, F, a0 - 0.006, a0 + 0.006, 0.05, 0.27, c0 + 0.014, c0 + 0.028, m)
    # bottom and top caps (half hex)
    top = [F(a, 0.26, c + 0.02) for (a, c) in pts]
    bot = [F(a, 0.06, c + 0.02) for (a, c) in pts]
    mb.face(bot, m, (0, -1, 0))
    roof = [F(a * 1.15, 0.27, c * 1.15 + 0.02) for (a, c) in pts]
    apex = F(0, 0.33, 0.03)
    for i in range(3):
        mb.face([roof[i], roof[i + 1], apex], m, add(F.dir(0, 0.5, 0), F.dir((pts[i][0] + pts[i + 1][0]) / 2, 0,
                                                                                   (pts[i][1] + pts[i + 1][1]) / 2)))
    for i in range(3):
        mb.face([top[i], top[i + 1], roof[i + 1], roof[i]], m, F.dir(0, -1, 0))
    mb.face([F(a * 0.6, 0.06, c * 0.6 + 0.02) for (a, c) in pts] + [F(0, 0.0, 0.03)][0:0], m, (0, -1, 0))
    lbox(mb, F, -0.02, 0.02, 0.0, 0.06, 0.02, 0.06, m)
    mb.done()
    lamp(*add(F(0, 0.16, 0.06), (0, 0, 0)), '#ffc27a', 16, radius=0.04, moods=('tarde', 'noche'), name=name + '_luz',
         glow=(0.4, '#ffc98a'))


def build_porch_extras():
    mb = MB('casa_toldos', dens=0.7)
    mbg = MB('casa_toldos_pvc', kind='glass')
    # south-west arch (inside face of the south arcade) and west arch
    screen(mb, mbg, 'x', 5.15 - 0.045, -1, -3.50, -0.40, 2.62)
    screen(mb, mbg, 'z', -3.55 + 0.045, 1, 2.45, 4.95, 2.52)
    mb.done()
    mbg.done()
    lantern_pendant(-1.0, 4.15, 'casa_farol_mesa')       # over m_estancias TBL
    lantern_pendant(-2.42, 3.50, 'casa_farol_mimbre')     # over m_estancias MIM
    lantern_wall(-0.55, FL + 1.78, 2.10, (0, 1), 'white', 'casa_aplique_puerta')
    lantern_wall(3.72, 2.30, 5.50, (0, 1), 'black', 'casa_aplique_arco')


# ================================================================================================
# roof
# ================================================================================================
def covered(x, z):
    """True if (x,z) is under a wall or inside the house (where the roof underside is not seen)."""
    house = [(-3.70, -6.50), (3.70, -6.50), (3.70, -1.50), (0.42, -1.50), (0.42, 2.10), (-3.70, 2.10)]
    if inside_poly(x, z, house):
        return True
    for (x0, x1, z0, z1) in ((-3.9, 3.9, 5.15, 5.5), (3.55, 3.9, -1.5, 5.15), (-3.9, -3.55, 2.10, 5.15)):
        if x0 < x < x1 and z0 < z < z1:
            return True
    return False


TEJ = dict(n0=-0.20, y0=TOP + RT + 0.50, tan=0.40, front=0.27)   # tile eave section (n outward)


def tej_L(n):
    return TEJ['y0'] - (n - TEJ['n0']) * TEJ['tan']


def build_roof():
    mb = MB('casa_tejado', grp='roof', dens=0.7)
    down = (0, -1, 0)
    xs = [RX0, -3.9, -3.7, -3.55, 0.42, 3.55, 3.7, 3.9, RX1]
    zs = [RZ0, -6.5, -1.5, 2.10, 5.15, 5.5, RZ1]
    porch_ceiling = MB('casa_techo_porche', grp='roof', dens=1.0)

    def cell(um, vm):
        if covered(um, vm):
            return None
        return 'p' if (-3.55 < um < 3.55 and 2.10 < vm < 5.15) or (0.42 < um < 3.55 and -1.5 < vm < 2.10) else 'o'
    for i in range(len(xs) - 1):
        for j in range(len(zs) - 1):
            k = cell((xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2)
            if k is None:
                continue
            tgt = porch_ceiling if k == 'p' else mb
            m = M['porch_ceil'] if k == 'p' else M['render_c']
            tgt.quad((xs[i], TOP, zs[j]), (xs[i + 1], TOP, zs[j]), (xs[i + 1], TOP, zs[j + 1]), (xs[i], TOP, zs[j + 1]),
                     m, down)
    porch_ceiling.done()
    # slab edge (TOP .. TOP+0.17), cornice moulding (.17 .. .26), parapet outer face above
    rect = [(RX0, RZ0), (RX1, RZ0), (RX1, RZ1), (RX0, RZ1)]
    ytop_c = TOP + RT + 0.42           # parapet top with coping
    ytop_t = tej_L(0.0) - 0.15          # parapet outer top under the tile eave
    edges = [  # (p0, p1, outward, tejadillo ranges along the edge [(a,b)])
        ((RX0, RZ0), (RX1, RZ0), (0, 0, -1), []),
        ((RX1, RZ0), (RX1, RZ1), (1, 0, 0), [(-1.5, RZ1)]),
        ((RX1, RZ1), (RX0, RZ1), (0, 0, 1), [(RX0, RX1)]),
        ((RX0, RZ1), (RX0, RZ0), (-1, 0, 0), [(2.10, RZ1)]),
    ]
    yc0, yc1 = TOP + 0.17, TOP + 0.26
    for (p0, p1, o, tj) in edges:
        mb.quad((p0[0], TOP, p0[1]), (p1[0], TOP, p1[1]), (p1[0], yc0, p1[1]), (p0[0], yc0, p0[1]), M['render_c'], o)
    mould = [(0.0, 0.09), (0.05, 0.085), (0.055, 0.075), (0.05, 0.062), (0.038, 0.05), (0.03, 0.03), (0.02, 0.012),
             (0.008, 0.004), (0.0, 0.0)]
    pts = [(x, yc0, z) for (x, z) in rect]
    sweep(mb, pts, mould, M['render_c'], side=side_for(pts + [pts[0]], rect, want_inside=False), closed=True)
    # parapet outer faces, split along each edge into coping part and tile-eave part
    for (p0, p1, o, tj) in edges:
        along = 0 if p0[1] == p1[1] else 1
        a0, a1 = (p0[along], p1[along])
        lo, hi = min(a0, a1), max(a0, a1)
        segs = []
        cur = lo
        for (ta, tb) in sorted(tj):
            if ta > cur:
                segs.append((cur, ta, 'c'))
            segs.append((ta, tb, 't'))
            cur = tb
        if cur < hi:
            segs.append((cur, hi, 'c'))
        for (sa, sb, kind) in segs:
            yt = ytop_c if kind == 'c' else ytop_t
            if along == 0:
                z = p0[1]
                q = [(sa, yc1 + 0.0, z), (sb, yc1, z), (sb, yt, z), (sa, yt, z)]
            else:
                x = p0[0]
                q = [(x, yc1, sa), (x, yc1, sb), (x, yt, sb), (x, yt, sa)]
            mb.face(q, M['parapet'], o)
    # roof terrace surface + parapet inner faces
    ix0, ix1, iz0, iz1 = RX0 + PT, RX1 - PT, RZ0 + PT, RZ1 - PT
    yr = TOP + RT
    grid(mb, lambda u, v: (u, yr, v), [ix0, -1.5, 1.5, ix1], [iz0, -4.0, -1.0, 2.0, iz1], [],
         lambda a, b: M['roof_top'], (0, 1, 0))
    tin = tej_L(-PT) - 0.15
    inner_edges = [((ix0, iz0), (ix1, iz0), (0, 0, 1), []), ((ix1, iz0), (ix1, iz1), (-1, 0, 0), [(-1.5, iz1)]),
                   ((ix1, iz1), (ix0, iz1), (0, 0, -1), [(ix0, ix1)]), ((ix0, iz1), (ix0, iz0), (1, 0, 0), [(2.10, iz1)])]
    for (p0, p1, o, tj) in inner_edges:
        along = 0 if p0[1] == p1[1] else 1
        lo, hi = sorted((p0[along], p1[along]))
        segs, cur = [], lo
        for (ta, tb) in sorted(tj):
            if ta > cur:
                segs.append((cur, ta, 'c'))
            segs.append((ta, tb, 't'))
            cur = tb
        if cur < hi:
            segs.append((cur, hi, 'c'))
        for (sa, sb, kind) in segs:
            yt = ytop_c if kind == 'c' else tin
            if along == 0:
                z = p0[1]
                q = [(sa, yr, z), (sb, yr, z), (sb, yt, z), (sa, yt, z)]
            else:
                x = p0[0]
                q = [(x, yr, sa), (x, yr, sb), (x, yt, sb), (x, yt, sa)]
            mb.face(q, M['parapet'], o)
    # parapet step faces where the coping part meets the tile eave (E at z=-1.5, W at z=2.10)
    for (x0, x1, zz, o) in ((RX1 - PT, RX1, -1.5, (0, 0, 1)), (RX0, RX0 + PT, 2.10, (0, 0, 1))):
        mb.quad((x0, tej_L(-PT) - 0.15, zz), (x1, ytop_t, zz), (x1, ytop_c, zz), (x0, ytop_c, zz), M['parapet'], o)
    mb.done()
    # copings (north, east-north part, west-north part)
    cop = M['coping']
    for (x0, x1, z0, z1) in ((RX0 - 0.03, RX1 + 0.03, RZ0 - 0.03, RZ0 + PT + 0.03),
                             (RX1 - PT - 0.03, RX1 + 0.03, RZ0 + PT + 0.03, -1.5),
                             (RX0 - 0.03, RX0 + PT + 0.03, RZ0 + PT + 0.03, 2.10)):
        lib.box(x1 - x0, 0.05, z1 - z0, cop, (x0 + x1) / 2, ytop_c, (z0 + z1) / 2, name='casa_albardilla', grp='roof',
                dens=0.5, bevel=0.008, bottom=True)
    build_tejadillo()
    build_roof_kit()


def build_tejadillo():
    """Terracotta tile eave (tejadillo) on the parapets along the porch edges (photo 13)."""
    mb = MB('casa_tejadillo', grp='roof', dens=0.45)
    bed = MB('casa_tejadillo_base', grp='roof', dens=0.5)
    n0, front = TEJ['n0'], TEJ['front']
    tanb = TEJ['tan']
    cb, sb = 1 / math.sqrt(1 + tanb * tanb), tanb / math.sqrt(1 + tanb * tanb)
    rc, rv, P = 0.088, 0.075, 0.235
    nseg = 6

    def bed_top(n):
        return tej_L(n) - 0.10
    # edges: origin corner, along unit, outward unit, length, start trim, end trim, hips at (start,end)
    E = [
        ((RX0, RZ1), (1, 0, 0), (0, 0, 1), RX1 - RX0, (True, True)),       # south
        ((RX1, -1.5), (0, 0, 1), (1, 0, 0), RZ1 + 1.5, (False, True)),      # east
        ((RX0, RZ1), (0, 0, -1), (-1, 0, 0), RZ1 - 2.10, (True, False)),    # west (from the SW corner north)
    ]
    tile_m, mort = M['tile'], M['mortar']
    for (org, ea, eo, L, hips) in E:
        O = (org[0], 0.0, org[1])

        def W(s, n, y, O=O, ea=ea, eo=eo):
            return add(add(add(O, ea, s), eo, n), (0, 1, 0), y)
        # bed: mitred at hip ends
        def s_lim(n, end):
            if end == 0:
                return -n if hips[0] else 0.0
            return L + n if hips[1] else L
        ns = [n0, 0.0, front]
        # top surface
        for i in range(2):
            na, nb_ = ns[i], ns[i + 1]
            bed.face([W(s_lim(na, 0), na, bed_top(na)), W(s_lim(na, 1), na, bed_top(na)),
                      W(s_lim(nb_, 1), nb_, bed_top(nb_)), W(s_lim(nb_, 0), nb_, bed_top(nb_))], M['mortar'],
                     add((0, 1, 0), eo, tanb))
        # soffit (under the overhang) and front fascia
        bed.face([W(s_lim(0, 0), 0.0, bed_top(0) - 0.05), W(s_lim(0, 1), 0.0, bed_top(0) - 0.05),
                  W(s_lim(front, 1), front, bed_top(front) - 0.05), W(s_lim(front, 0), front, bed_top(front) - 0.05)],
                 M['render_c'], (0, -1, 0))
        bed.face([W(s_lim(front, 0), front, bed_top(front) - 0.05), W(s_lim(front, 1), front, bed_top(front) - 0.05),
                  W(s_lim(front, 1), front, bed_top(front)), W(s_lim(front, 0), front, bed_top(front))],
                 M['render_c'], eo)
        # inner end
        bed.face([W(s_lim(n0, 0), n0, bed_top(n0) - 0.05), W(s_lim(n0, 1), n0, bed_top(n0) - 0.05),
                  W(s_lim(n0, 1), n0, bed_top(n0)), W(s_lim(n0, 0), n0, bed_top(n0))], M['render_c'],
                 tuple(-x for x in eo))
        # free (gable) ends
        for end, flag in ((0, hips[0]), (1, hips[1])):
            if flag:
                continue
            s = 0.0 if end == 0 else L
            poly = [W(s, 0.0, bed_top(0.0) - 0.05), W(s, front, bed_top(front) - 0.05), W(s, front, bed_top(front)),
                    W(s, n0, bed_top(n0)), W(s, n0, bed_top(n0) - 0.05)][0:4] + [W(s, n0, bed_top(n0))]
            poly = [W(s, 0.0, bed_top(0.0) - 0.05), W(s, front, bed_top(front) - 0.05), W(s, front, bed_top(front)),
                    W(s, n0, bed_top(n0)), W(s, n0, bed_top(n0) - 0.05)]
            bed.face(poly, M['render_c'], tuple(x * (-1 if end == 0 else 1) for x in ea))
            # mortar end bead (gable verge): a small closed wedge
            hgt = 0.175
            sgn = -1 if end == 0 else 1
            s_in = s - sgn * 0.06
            ns_ = (n0, front + 0.06)
            for (ss_, dd) in ((s, sgn), (s_in, -sgn)):
                bed.face([W(ss_, ns_[0], bed_top(ns_[0])), W(ss_, ns_[1], bed_top(ns_[1])),
                          W(ss_, ns_[1], bed_top(ns_[1]) + hgt), W(ss_, ns_[0], bed_top(ns_[0]) + hgt)], mort,
                         tuple(x * dd for x in ea))
            bed.face([W(s, ns_[0], bed_top(ns_[0]) + hgt), W(s, ns_[1], bed_top(ns_[1]) + hgt),
                      W(s_in, ns_[1], bed_top(ns_[1]) + hgt), W(s_in, ns_[0], bed_top(ns_[0]) + hgt)], mort,
                     add((0, 1, 0), eo, tanb))
            bed.face([W(s, ns_[1], bed_top(ns_[1])), W(s, ns_[1], bed_top(ns_[1]) + hgt),
                      W(s_in, ns_[1], bed_top(ns_[1]) + hgt), W(s_in, ns_[1], bed_top(ns_[1]))], mort, eo)
            bed.face([W(s, ns_[0], bed_top(ns_[0])), W(s, ns_[0], bed_top(ns_[0]) + hgt),
                      W(s_in, ns_[0], bed_top(ns_[0]) + hgt), W(s_in, ns_[0], bed_top(ns_[0]))], mort,
                     tuple(-x for x in eo))
        # tiles: two rows, canals (concave) + covers (convex)
        rows = [(0.0, 0.40, 0.0), (0.17, 0.40, 0.0)]
        # tiles run right into the hips, where they are cut along the diagonal (s = -n / s = L + n)
        smin = -front - 0.02 if hips[0] else 0.08
        smax = L + front + 0.02 if hips[1] else L - 0.08
        k = int((smax - smin) / P)
        s0 = smin + ((smax - smin) - k * P) / 2
        for r, (ss, ln, _) in enumerate(rows):
            lift = 0.016 * (1 - r)
            # slope coordinates: start (inner) at n = n0 + 0.03 + ss*cb
            na0 = n0 + 0.03 + ss * cb
            nb2 = na0 + ln * cb

            def axis_pt(sl, n, h, r=r, lift=lift):
                return W(sl, n, bed_top(n) + h + lift)
            for i in range(k + 1):
                sc = s0 + i * P
                # canal
                for (rad, conc, hc) in ((rc, True, rc), (rv, False, rc)):
                    if not conc:
                        sc2 = sc + P / 2
                        if sc2 > smax - 0.02:
                            continue
                    else:
                        sc2 = sc
                    na = na0
                    if hips[0]:
                        na = max(na, -sc2 + 0.02)
                    if hips[1]:
                        na = max(na, sc2 - L + 0.02)
                    if na > nb2 - 0.07:
                        continue
                    ring_a, ring_b = [], []
                    for j in range(nseg + 1):
                        ang = PI * j / nseg
                        ox = math.cos(ang)
                        oy = -math.sin(ang) if conc else math.sin(ang)
                        tq = (na - na0) / (nb2 - na0)
                        taper_a = (1.0 - 0.12 * tq) if conc else (0.88 + 0.12 * tq)
                        taper_b = 0.88 if conc else 1.0
                        ring_a.append((sc2 + ox * rad * taper_a, na, hc + oy * rad * taper_a))
                        ring_b.append((sc2 + ox * rad * taper_b, nb2, hc + oy * rad * taper_b))
                    th = 0.014
                    up_dir = (0, -1, 0) if conc else (0, 1, 0)
                    for j in range(nseg):
                        a0_, a1_ = ring_a[j], ring_a[j + 1]
                        b0_, b1_ = ring_b[j], ring_b[j + 1]
                        mid = ((a0_[0] + a1_[0]) / 2 - sc2, (a0_[2] + a1_[2]) / 2 - hc)
                        out_v = add(tuple(x * mid[0] for x in ea), (0, 1, 0), mid[1])
                        pts = [axis_pt(p[0], p[1], p[2]) for p in (a0_, a1_, b1_, b0_)]
                        if conc:
                            # inner (top, concave) surface faces toward the axis; offset by thickness
                            pin = [axis_pt(p[0], p[1], p[2] + th) for p in (a0_, a1_, b1_, b0_)]
                            mb.face(pin, tile_m, tuple(-x for x in out_v))
                            if r == 1:
                                mb.face(pts, tile_m, out_v)
                        else:
                            mb.face(pts, tile_m, out_v)
                    # front lip (round end) at the lower end
                    for j in range(nseg):
                        p0_, p1_ = ring_b[j], ring_b[j + 1]
                        d0 = th if conc else -th
                        q = [axis_pt(p0_[0], nb2, p0_[2]), axis_pt(p1_[0], nb2, p1_[2]),
                             axis_pt(p1_[0], nb2, p1_[2] + d0), axis_pt(p0_[0], nb2, p0_[2] + d0)]
                        mb.face(q, tile_m, add(eo, (0, -1, 0), tanb))
                    if not conc:
                        # mortar plug in the cover mouth
                        cpts = [axis_pt(p[0], nb2 - 0.012, p[2] - 0.004) for p in ring_b]
                        cpts = [axis_pt(sc2, nb2 - 0.012, hc)] + cpts
                        mb.face(cpts[1:] + [cpts[0]], mort, add(eo, (0, -1, 0), tanb))
        # mortar ridge bead along the inner (upper) edge
        bead = [(0.0, 0.0), (0.02, 0.05), (0.06, 0.075), (0.10, 0.06), (0.13, 0.0)]
        s_a = s_lim(n0, 0) + (0.0 if not hips[0] else 0.0)
        s_b = s_lim(n0, 1)
        for i in range(len(bead) - 1):
            (da, ha), (db_, hb) = bead[i], bead[i + 1]
            q = [W(s_a, n0 - 0.0 + da, bed_top(n0 + da) + rc + ha + 0.02), W(s_b, n0 + da, bed_top(n0 + da) + rc + ha + 0.02),
                 W(s_b, n0 + db_, bed_top(n0 + db_) + rc + hb + 0.02), W(s_a, n0 + db_, bed_top(n0 + db_) + rc + hb + 0.02)]
            mb.face(q, mort, add(tuple(x * -(hb - ha) for x in eo), (0, 1, 0), db_ - da))
        # bead down to the bed at the inner edge
        mb.face([W(s_a, n0, bed_top(n0)), W(s_b, n0, bed_top(n0)), W(s_b, n0, bed_top(n0) + rc + 0.02),
                 W(s_a, n0, bed_top(n0) + rc + 0.02)], mort, tuple(-x for x in eo))
    # hip ridges at the SE and SW corners: cover tiles along the diagonal
    hip_h = rc + rv - 0.005
    for (cx, cz, dx, dz) in ((RX1, RZ1, 1, 1), (RX0, RZ1, -1, 1)):
        a = (cx - dx * (-n0), tej_L(n0) - 0.10 + hip_h, cz - dz * (-n0))
        b = (cx + dx * (front + 0.03), tej_L(front + 0.03) - 0.10 + hip_h, cz + dz * (front + 0.03))
        d = sub(b, a)
        Ld = math.sqrt(dot(d, d))
        t = norm(d)
        side = norm(cross((0, 1, 0), t))
        upv = norm(cross(t, side))
        nk = 4
        for k_ in range(nk):
            s0_, s1_ = k_ * Ld / nk - 0.02, (k_ + 1) * Ld / nk + 0.04
            ra, rb = 0.092, 0.08
            ring0 = [add(add(add(a, t, s0_), side, math.cos(PI * j / nseg) * ra), upv, math.sin(PI * j / nseg) * ra + 0.012 * k_)
                     for j in range(nseg + 1)]
            ring1 = [add(add(add(a, t, s1_), side, math.cos(PI * j / nseg) * rb), upv, math.sin(PI * j / nseg) * rb + 0.012 * k_)
                     for j in range(nseg + 1)]
            for j in range(nseg):
                mid = add(tuple(x * math.cos(PI * (j + 0.5) / nseg) for x in side), upv, math.sin(PI * (j + 0.5) / nseg))
                mb.face([ring0[j], ring0[j + 1], ring1[j + 1], ring1[j]], tile_m, mid)
            mb.face([add(add(a, t, s1_), upv, 0.012 * k_)] + ring1[::-1], mort, t)
            if k_ == 0:
                mb.face([add(add(a, t, s0_), upv, 0.0)] + ring0, tile_m, tuple(-x for x in t))
        # mortar under the hip line

    mb.done()
    bed.done()


def build_roof_kit():
    """Water tank, AC unit, TV aerial + dish, roof drain, downpipe."""
    yr = TOP + RT
    g = dict(grp='roof', dens=0.45)
    # black polyethylene water tank on two blocks
    tx, tz = 2.4, -5.15
    for dz in (-0.25, 0.25):
        lib.box(0.95, 0.12, 0.18, M['coping'], tx, yr, tz + dz, name='casa_tacos', bevel=0.01, **g)
    tk = M['tank']
    lib.lathe([(0.0, 0.0), (0.47, 0.0), (0.49, 0.03), (0.49, 0.18), (0.475, 0.2), (0.49, 0.22), (0.49, 0.48),
               (0.475, 0.5), (0.49, 0.52), (0.49, 0.80), (0.475, 0.82), (0.49, 0.84), (0.49, 1.02), (0.44, 1.10),
               (0.30, 1.14), (0.24, 1.15)], tk, tx, yr + 0.12, tz, n=28, name='casa_deposito', **g)
    lib.cyl(0.24, 0.25, 0.08, tk, tx, yr + 1.27, tz, n=20, name='casa_deposito_tapa', caps=(True, True), **g)
    lib.cyl(0.025, 0.025, 0.55, M['pvc_grey'], tx - 0.45, yr, tz + 0.35, n=8, name='casa_tubo', **g)
    # AC condenser (south-facing) on wall brackets near the north parapet
    ax_, az_ = -2.5, -6.08
    lib.box(0.86, 0.56, 0.32, M['ac'], ax_, yr + 0.08, az_, name='casa_aire', bevel=0.012, **g)
    acm = MB('casa_aire_rejilla', grp='roof', dens=0.45)
    Fg = Frame((ax_ - 0.12, yr + 0.36, az_ + 0.162), (1, 0, 0), (0, 0, 1))
    circ = [(math.cos(2 * PI * i / 24) * 0.21, math.sin(2 * PI * i / 24) * 0.21) for i in range(24)]
    acm.face([Fg(a, b, 0.0) for (a, b) in circ], M['ac_grille'], (0, 0, 1),
             uvs=[(a, b) for (a, b) in circ])
    acm.done()
    for dx in (-0.33, 0.33):
        lib.box(0.05, 0.08, 0.36, M['steel'], ax_ + dx, yr, az_, name='casa_aire_pata', **g)
    lib.cyl(0.03, 0.03, 0.4, M['wood_ext'], ax_ + 0.5, yr, az_ - 0.02, n=8, name='casa_aire_tubo', **g)
    # TV aerial mast with a Yagi + small dish
    mx, mz = -1.1, -6.12
    st = M['steel']
    lib.box(0.2, 0.01, 0.2, st, mx, yr, mz, name='casa_antena_base', **g)
    lib.cyl(0.02, 0.02, 2.1, st, mx, yr, mz, n=8, name='casa_antena_mastil', **g)
    by = yr + 1.95
    lib.cyl(0.008, 0.008, 1.3, st, mx, by, mz + 0.05, n=6, rx=PI / 2, name='casa_antena_boom', **g)
    for i in range(11):
        zz = mz - 0.55 + i * 0.12
        L = 0.42 - i * 0.017
        lib.cyl(0.004, 0.004, L, st, mx - L / 2, by, zz, n=5, rz=-PI / 2, name='casa_antena_el', dens=0.2, grp='roof')
    for dy in (-0.12, 0.0, 0.12):
        lib.cyl(0.004, 0.004, 0.5, st, mx - 0.25, by + dy, mz - 0.62, n=5, rz=-PI / 2, name='casa_antena_refl',
                dens=0.2, grp='roof')
    lib.lathe([(0.0, 0.0), (0.12, 0.01), (0.22, 0.04), (0.30, 0.09), (0.31, 0.1)], M['dish'], mx, yr + 1.25, mz + 0.05,
              n=20, rx=-1.25, name='casa_parabolica', **g)
    lib.cyl(0.015, 0.015, 0.25, st, mx, yr + 1.22, mz + 0.06, n=6, rx=-PI / 2, name='casa_parabolica_brazo', **g)
    # roof drain (grey grate) in the SE corner + gutter outlet + downpipe on the SE corner pier
    lib.cyl(0.07, 0.07, 0.008, M['iron'], RX1 - PT - 0.2, yr, RZ1 - PT - 0.2, n=12, name='casa_sumidero', **g)
    px, pz = 3.80, 5.565
    dp = dict(dens=0.4)
    lib.cyl(0.045, 0.045, 2.84, M['pvc_grey'], px, 0.16, pz, n=12, name='casa_bajante', **dp)
    lib.cyl(0.045, 0.045, 0.18, M['pvc_grey'], px, 3.0, pz - 0.0, n=12, name='casa_bajante_codo', **dp)
    lib.cyl(0.045, 0.045, 0.12, M['pvc_grey'], px, 3.09, pz + 0.1, n=12, rx=PI / 2, name='casa_bajante_entrada',
            grp='roof', dens=0.3)
    lib.cyl(0.045, 0.05, 0.16, M['pvc_grey'], px, 0.16, pz + 0.12, n=12, rx=-PI / 2 + 0.6, name='casa_bajante_zapata',
            **dp)
    for y in (0.6, 1.6, 2.6):
        lib.box(0.11, 0.03, 0.07, M['steel'], px, y, pz - 0.05, name='casa_abrazadera', **dp)


# ================================================================================================
# caps (cutaway poché)
# ================================================================================================
CAPS = [
    (-3.70, 3.70, -6.50, -6.28), (-3.70, -3.48, -6.28, 2.10), (-3.48, 0.42, 1.88, 2.10), (0.20, 0.42, -1.50, 1.88),
    (0.20, 3.48, -1.72, -1.50), (3.48, 3.70, -6.28, -1.50),
    (-3.48, 0.24, -3.62, -3.50), (-2.31, 0.24, -5.01, -4.89), (-2.31, -2.19, -6.28, -5.01), (0.24, 0.36, -6.28, -1.72),
    (-3.9, 3.9, 5.15, 5.5), (3.55, 3.9, -1.5, 5.15), (-3.9, -3.55, 2.10, 5.15),
]


def build_caps():
    for (x0, x1, z0, z1) in CAPS:
        lib.box(x1 - x0, 0.01, z1 - z0, M['cap'], (x0 + x1) / 2, TOP, (z0 + z1) / 2, kind='cap', name='casa_cap')


# ================================================================================================
def build():
    lib.seed(7)
    make_materials()
    build_walls()
    build_floors()
    build_skirting()
    build_ceilings()
    build_porch_floor()
    build_arcades()
    build_windows()
    build_doors()
    build_porch_extras()
    build_roof()
    build_caps()
    lib.NOTES['casa'] = dict(FL=FL, TOP=TOP, porch_y=PY, roof_top=TOP + RT,
                             lanterns=[[-1.0, TOP - 0.75, 4.15], [-2.42, TOP - 0.75, 3.50], [-0.55, FL + 1.94, 2.16],
                                       [3.72, 2.46, 5.56]])
