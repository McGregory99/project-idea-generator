"""m_entorno - everything outside our plot walls (prefix ent_). Follows build/DISENO.md.

* Street (y = 1.2): asphalt road with gutter, patches, cracks, tyre lanes, worn markings (all painted
  in the albedo by world position, no decals), Canarian hydraulic-tile sidewalks, granite curbs, a
  lowered kerb (vado), drain grates, manholes, service covers.
* A generic small hatchback (lofted body, wheel arches, tyres + alloy rims), La Laguna style black
  iron street lanterns (lib.lamp at 'tarde'/'noche' + glow + emissive glass), waste containers, a
  wooden utility pole with overhead cables, a no-parking sign, litter bin.
* Neighbours: detailed houses on the plots next to ours (east, west, north) and across the street
  (raised on basalt retaining walls), simpler houses for the rest of the two blocks, then the town
  out to ~200 m as blocks of boxes with painted window bands, roofs with tanks, parks and fields.
* NOTES: neighbour_gardens (open ground for m_plantas), street_trees, wall_climbers, calle.
Everything is authored in WEB coordinates (x east, y up, z south)."""
import math
import random
import bmesh
import numpy as np
from mathutils import Vector
import lib
from lib import V, PI, material

RNG = random.Random(2718)


def rr(a, b):
    return RNG.uniform(a, b)


def rc(seq):
    return seq[RNG.randrange(len(seq))]


# ---------------------------------------------------------------------------------------------
# street levels / lines (web coords)
# ---------------------------------------------------------------------------------------------
SY = 1.20                      # road surface
SWY = 1.33                     # sidewalk top
CURB_Y = 1.35                  # curb top
SW_Z0, SW_Z1 = 19.70, 21.65    # our sidewalk (runs 6 cm under the street-wall face at 19.76)
CB_Z0, CB_Z1 = 21.65, 21.79    # curb
RD_Z0, RD_Z1 = 21.79, 26.50    # road
FC_Z0, FC_Z1 = 26.50, 26.64    # far curb
FS_Z0, FS_Z1 = 26.64, 28.45    # far sidewalk (fronts of the plots across start at 28.40)
FRONT_N, FRONT_S = 19.76, 28.40
X_W, X_E = -40.0, 38.5         # cross streets (centre lines)
Z_N, Z_M, Z_S = -33.0, 24.15, 64.5
BLK_X0, BLK_X1 = -35.5, 34.0   # our block / the block across: x extent (sidewalk outer edge)
GATE = (2.93, 4.27)            # m_jardin gate sill (x), its street edge at z = 19.79
CAR = (-2.6, SY, 22.85)
LAMP = (6.05, 20.25)


# ---------------------------------------------------------------------------------------------
# colour helpers (sRGB hex)
# ---------------------------------------------------------------------------------------------
def _rgb(h):
    h = h.lstrip('#')
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def _hex(c):
    return '#%02x%02x%02x' % tuple(max(0, min(255, int(round(v * 255)))) for v in c)


def sh(h, f):
    """scale brightness of a hex colour."""
    return _hex([v * f for v in _rgb(h)])


def mixh(a, b, t):
    ca, cb = _rgb(a), _rgb(b)
    return _hex([x + (y - x) * t for x, y in zip(ca, cb)])


# ---------------------------------------------------------------------------------------------
# mesh accumulator: many faces -> one object (fast, explicit UVs in metres)
# ---------------------------------------------------------------------------------------------
class Acc:
    def __init__(s, name, dens=1.0, kind='bake', grp='base', smooth=False, share=False):
        s.name, s.dens, s.kind, s.grp, s.smooth, s.share = name, dens, kind, grp, smooth, share
        s.bm = bmesh.new()
        s.uvl = s.bm.loops.layers.uv.new('UVMap')
        s.mats = []
        s.vm = {}
        s.nf = 0

    def mi(s, m):
        if m not in s.mats:
            s.mats.append(m)
        return s.mats.index(m)

    def _v(s, p):
        if s.share:
            k = (round(p[0], 5), round(p[1], 5), round(p[2], 5))
            v = s.vm.get(k)
            if v is None:
                v = s.vm[k] = s.bm.verts.new(V(*p))
            return v
        return s.bm.verts.new(V(*p))

    def poly(s, pts, mat, uvs=None, n=None, v0=0.0, smooth=None):
        """pts: web points. n: wanted outward normal (web) -> winding fixed. uvs: per point or
        None -> planar metres (horizontal: (x, z); vertical: (along, y - v0))."""
        pts = [tuple(p) for p in pts]
        nn = _newell(pts)
        if n is not None and (nn[0] * n[0] + nn[1] * n[1] + nn[2] * n[2]) < 0:
            pts = pts[::-1]
            if uvs is not None:
                uvs = uvs[::-1]
            nn = (-nn[0], -nn[1], -nn[2])
        if uvs is None:
            uvs = _auto_uv(pts, nn, v0)
        vs = [s._v(p) for p in pts]
        if s.share and len(set(vs)) < len(vs):
            return None
        try:
            f = s.bm.faces.new(vs)
        except ValueError:
            return None
        f.material_index = s.mi(mat)
        f.smooth = s.smooth if smooth is None else smooth
        for l, uv in zip(f.loops, uvs):
            l[s.uvl].uv = uv
        s.nf += 1
        return f

    def box(s, x0, x1, y0, y1, z0, z1, mat, skip=('-y',), mats=None, v0=None):
        """axis box. skip: faces to drop ('+x','-x','+y','-y','+z','-z'). mats: per-face override."""
        mats = mats or {}
        vb = y0 if v0 is None else v0
        F = {
            '+x': ([(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], (1, 0, 0)),
            '-x': ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
            '+z': ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
            '-z': ([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], (0, 0, -1)),
            '+y': ([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], (0, 1, 0)),
            '-y': ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
        }
        for k, (pts, n) in F.items():
            if k in skip:
                continue
            s.poly(pts, mats.get(k, mat), n=n, v0=vb)

    def obox(s, F, u0, u1, y0, y1, d0, d1, mat, skip=('-y',), mats=None, v0=None):
        """box in a facade frame F=(px, pz, dx, dz): u along the facade, d outward (normal)."""
        mats = mats or {}
        vb = y0 if v0 is None else v0
        P = lambda u, y, d: F.p(u, y, d)
        n, dd = F.n3(), F.d3()
        faces = {
            '+n': ([P(u0, y0, d1), P(u1, y0, d1), P(u1, y1, d1), P(u0, y1, d1)], n),
            '-n': ([P(u1, y0, d0), P(u0, y0, d0), P(u0, y1, d0), P(u1, y1, d0)], (-n[0], 0, -n[2])),
            '+u': ([P(u1, y0, d1), P(u1, y0, d0), P(u1, y1, d0), P(u1, y1, d1)], dd),
            '-u': ([P(u0, y0, d0), P(u0, y0, d1), P(u0, y1, d1), P(u0, y1, d0)], (-dd[0], 0, -dd[2])),
            '+y': ([P(u0, y1, d1), P(u1, y1, d1), P(u1, y1, d0), P(u0, y1, d0)], (0, 1, 0)),
            '-y': ([P(u0, y0, d0), P(u1, y0, d0), P(u1, y0, d1), P(u0, y0, d1)], (0, -1, 0)),
        }
        for k, (pts, nv) in faces.items():
            if k in skip:
                continue
            if k in ('+n', '-n'):
                uvs = [(u, y - vb) for (u, y) in ((u0, y0), (u1, y0), (u1, y1), (u0, y1))]
                if k == '-n':
                    uvs = [(u, y - vb) for (u, y) in ((u1, y0), (u0, y0), (u0, y1), (u1, y1))]
                s.poly(pts, mats.get(k, mat), uvs=uvs, n=nv)
            else:
                s.poly(pts, mats.get(k, mat), n=nv, v0=vb)

    def tube(s, pts, r, mat, n=6, caps=False, rr_=None):
        """swept tube along a web polyline (parallel transport frames)."""
        P = [Vector(p) for p in pts]
        m = len(P)
        if m < 2:
            return
        T = []
        for i in range(m):
            a = P[max(i - 1, 0)]
            b = P[min(i + 1, m - 1)]
            t = (b - a)
            T.append(t.normalized() if t.length > 1e-9 else Vector((0, 1, 0)))
        ref = Vector((0, 1, 0)) if abs(T[0].y) < 0.9 else Vector((1, 0, 0))
        N = T[0].cross(ref).normalized()
        rings = []
        L = 0.0
        for i in range(m):
            if i > 0:
                L += (P[i] - P[i - 1]).length
                b = T[i - 1].cross(T[i])
                if b.length > 1e-6:
                    ang = T[i - 1].angle(T[i])
                    from mathutils import Matrix
                    N = (Matrix.Rotation(ang, 3, b.normalized()) @ N)
            B = T[i].cross(N).normalized()
            rad = r if rr_ is None else rr_[i]
            ring = []
            for k in range(n):
                a = 2 * PI * k / n
                ring.append(tuple(P[i] + (N * math.cos(a) + B * math.sin(a)) * rad))
            rings.append((ring, L))
        for i in range(m - 1):
            (ra, la), (rb, lb) = rings[i], rings[i + 1]
            for k in range(n):
                k2 = (k + 1) % n
                c = Vector(ra[k]) - P[i]
                s.poly([ra[k], ra[k2], rb[k2], rb[k]], mat,
                       uvs=[(k / n * 2 * PI * r, la), ((k + 1) / n * 2 * PI * r, la),
                            ((k + 1) / n * 2 * PI * r, lb), (k / n * 2 * PI * r, lb)],
                       n=tuple((Vector(ra[k]) + Vector(rb[k2])) / 2 - (P[i] + P[i + 1]) / 2))
        if caps:
            for idx, sg in ((0, -1), (m - 1, 1)):
                ring = rings[idx][0]
                s.poly(ring, mat, n=tuple(T[idx] * sg))

    def lathe(s, prof, mat, c, axis='y', n=24, ref=None, uvmode='cyl', a0=0.0, flip=False):
        """surface of revolution. prof [(r, h)], axis 'y' (web up) or 'z'/'x' (lying), centre c.
        Normals point away from ref=(r, h) in the profile plane (default: away from the axis).
        uvmode 'cyl' -> (angle*r, arc) ; 'plane' -> (r cos a, r sin a) (discs, rims)."""
        cx, cy, cz = c

        def P(r, h, a):
            ca, sa = math.cos(a), math.sin(a)
            if axis == 'y':
                return (cx + r * ca, cy + h, cz + r * sa)
            if axis == 'z':
                return (cx + r * ca, cy + r * sa, cz + h)
            if axis == '-z':
                return (cx + r * ca, cy + r * sa, cz - h)
            return (cx + h, cy + r * ca, cz + r * sa)

        def Nv(nr, nh, a):
            ca, sa = math.cos(a), math.sin(a)
            if axis == 'y':
                return (nr * ca, nh, nr * sa)
            if axis == 'z':
                return (nr * ca, nr * sa, nh)
            if axis == '-z':
                return (nr * ca, nr * sa, -nh)
            return (nh, nr * ca, nr * sa)
        arc = [0.0]
        for i in range(1, len(prof)):
            arc.append(arc[-1] + math.hypot(prof[i][0] - prof[i - 1][0], prof[i][1] - prof[i - 1][1]))
        for i in range(len(prof) - 1):
            (r0, h0), (r1, h1) = prof[i], prof[i + 1]
            # profile-plane normal of the segment
            dr, dh = r1 - r0, h1 - h0
            nr, nh = dh, -dr
            mr, mh = (r0 + r1) / 2, (h0 + h1) / 2
            if ref is not None:
                if (mr - ref[0]) * nr + (mh - ref[1]) * nh < 0:
                    nr, nh = -nr, -nh
            elif nr < 0 or (abs(nr) < 1e-9 and nh < 0):
                nr, nh = -nr, -nh
            if flip:
                nr, nh = -nr, -nh
            for k in range(n):
                a, b = a0 + 2 * PI * k / n, a0 + 2 * PI * (k + 1) / n
                pts = [P(r0, h0, a), P(r0, h0, b), P(r1, h1, b), P(r1, h1, a)]
                if r0 < 1e-6:
                    pts = [pts[0], pts[2], pts[3]]
                elif r1 < 1e-6:
                    pts = pts[:3]
                if uvmode == 'plane':
                    uv = lambda r, a: (r * math.cos(a), r * math.sin(a))
                    uvs = [uv(r0, a), uv(r0, b), uv(r1, b), uv(r1, a)]
                else:
                    rm = max(0.02, (r0 + r1) / 2)
                    uvs = [(a * rm, arc[i]), (b * rm, arc[i]), (b * rm, arc[i + 1]), (a * rm, arc[i + 1])]
                if r0 < 1e-6:
                    uvs = [uvs[0], uvs[2], uvs[3]]
                elif r1 < 1e-6:
                    uvs = uvs[:3]
                am = (a + b) / 2
                s.poly(pts, mat, uvs=uvs, n=Nv(nr, nh, am))

    def done(s, bevel=0.0, seg=1):
        if s.nf == 0:
            s.bm.free()
            return None
        if s.share:
            bmesh.ops.remove_doubles(s.bm, verts=s.bm.verts, dist=1e-6)
        ob = lib._new_obj(s.name, s.bm, s.mats, 0, 0, 0, 0, s.kind, s.grp, s.dens, 'Escena', smooth=False)
        if bevel > 0:
            lib.bevel_obj(ob, bevel, seg)
        return ob


def _newell(pts):
    nx = ny = nz = 0.0
    m = len(pts)
    for i in range(m):
        x0, y0, z0 = pts[i]
        x1, y1, z1 = pts[(i + 1) % m]
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
    L = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
    return (nx / L, ny / L, nz / L)


def _auto_uv(pts, n, v0=0.0):
    if abs(n[1]) > 0.7:
        return [(p[0], -p[2]) for p in pts]
    hx_, hz_ = n[2], -n[0]
    L = math.hypot(hx_, hz_) or 1.0
    hx_, hz_ = hx_ / L, hz_ / L
    return [(p[0] * hx_ + p[2] * hz_, p[1] - v0) for p in pts]


class Frame:
    """facade frame: origin (px, pz), direction (dx, dz) along the facade; outward n = (-dz, dx)."""

    def __init__(s, px, pz, dx, dz):
        L = math.hypot(dx, dz)
        s.px, s.pz, s.dx, s.dz = px, pz, dx / L, dz / L
        s.nx, s.nz = -s.dz, s.dx

    def p(s, u, y, d=0.0):
        return (s.px + s.dx * u + s.nx * d, y, s.pz + s.dz * u + s.nz * d)

    def n3(s):
        return (s.nx, 0.0, s.nz)

    def d3(s):
        return (s.dx, 0.0, s.dz)


def frame_side(x0, z0, x1, z1, side):
    """facade frame on one side of an axis rectangle ('S','N','E','W'); returns (Frame, length)."""
    if side == 'S':
        return Frame(x0, z1, 1, 0), x1 - x0
    if side == 'N':
        return Frame(x1, z0, -1, 0), x1 - x0
    if side == 'E':
        return Frame(x1, z1, 0, -1), z1 - z0
    return Frame(x0, z0, 0, 1), z1 - z0


# ---------------------------------------------------------------------------------------------
# node helpers
# ---------------------------------------------------------------------------------------------
def band(nb, v, a, b, e=0.01):
    """1 inside [a, b] with soft edges e."""
    return nb.math(nb.maprange(v, a - e, a + e), nb.maprange(v, b + e, b - e), 'MULTIPLY')


def webxyz(nb):
    """world position as web (x, y, z) sockets."""
    s = nb.sep(nb.pos())
    return s[0], s[2], nb.math(s[1], -1.0, 'MULTIPLY')


def nrm_up(nb):
    """normal . up (Blender Z)."""
    return nb.sep(nb.node('ShaderNodeNewGeometry').outputs['Normal'])[2]


def mul(nb, *a):
    r = a[0]
    for b in a[1:]:
        r = nb.math(r, b, 'MULTIPLY')
    return r


def add(nb, *a):
    r = a[0]
    for b in a[1:]:
        r = nb.math(r, b, 'ADD')
    return r


def clamp01(nb, v):
    return nb.math(v, 0.0, 'ADD', clamp=True)


def dashes(nb, v, period, duty, off=0.0, e=0.01):
    f = nb.math(nb.math(nb.math(v, off, 'ADD'), 1.0 / period, 'MULTIPLY'), 0.0, 'FRACT')
    return band(nb, f, e, duty - e, e)


# ---------------------------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------------------------
M = {}


def _render(nb, c, var=0.06, grime=0.35, streak=0.35, base_dirt=0.35, grain=0.5):
    """painted render (enfoscado). UV v = height above the wall base (facade builder writes it)."""
    p = nb.pos()
    big = nb.noise(p, 0.22, 3, 0.55)
    col = nb.mix(nb.maprange(big, 0.32, 0.68), sh(c, 1 - var), sh(c, 1 + var * 0.5))
    mid = nb.noise(p, 1.7, 4, 0.6)
    col = nb.mix(nb.maprange(mid, 0.55, 0.8, 0.0, grime * 0.5), col, mixh(sh(c, 0.8), '#80776a', 0.35))
    fine = nb.noise(p, 22.0, 6, 0.75)
    col = nb.mix(nb.maprange(fine, 0.35, 0.8, 0.0, grain * 0.3), col, sh(c, 0.84))
    ps = nb.math_v(p, (4.5, 4.5, 0.28), 'MULTIPLY')
    st = nb.noise(ps, 1.0, 3, 0.5)
    col = nb.mix(nb.maprange(st, 0.56, 0.74, 0.0, streak), col, mixh(sh(c, 0.74), '#6f675c', 0.4))
    v = nb.sep(nb.uv())[1]
    bd = nb.math(nb.maprange(v, 0.0, 0.6, base_dirt, 0.0),
                 nb.maprange(nb.noise(p, 2.2, 3), 0.3, 0.7, 0.5, 1.25), 'MULTIPLY')
    return nb.mix(bd, col, '#5f574b')


def _asphalt_base(nb, tone=1.0):
    p = nb.pos()
    big = nb.noise(p, 0.12, 3, 0.55)
    c = nb.ramp(big, [(0.0, sh('#3d3e41', tone)), (0.5, sh('#47484b', tone)), (1.0, sh('#525356', tone))])
    mid = nb.noise(p, 1.3, 4, 0.6)
    c = nb.mix(nb.maprange(mid, 0.5, 0.75, 0.0, 0.35), c, '#5d5c5a')
    grit = nb.noise(p, 38.0, 3, 0.6)
    c = nb.mix(nb.maprange(grit, 0.62, 0.72, 0.0, 0.55), c, '#77756f')
    c = nb.mix(nb.maprange(grit, 0.36, 0.28, 0.0, 0.5), c, '#2a2a2c')
    return c


def _asphalt_main(nb):
    """our street: base + gutter strip + dirt + tyre lanes + oil + patches + cracks + markings."""
    X, Y, Z = webxyz(nb)
    p = nb.pos()
    c = _asphalt_base(nb)
    # wheel tracks of the traffic lane (darker, polished) and the parking lane (dusty, oil)
    tr = add(nb, band(nb, Z, 24.75, 25.2, 0.15), band(nb, Z, 25.9, 26.3, 0.15))
    c = nb.mix(nb.math(tr, 0.55, 'MULTIPLY'), c, '#323335')
    park = band(nb, Z, 22.0, 23.7, 0.2)
    c = nb.mix(nb.math(park, 0.18, 'MULTIPLY'), c, '#6a6761')
    oil = nb.maprange(nb.noise(nb.math_v(p, (0.9, 2.4, 1.0), 'MULTIPLY'), 2.0, 3, 0.6), 0.62, 0.7, 0.0, 0.7)
    oil = mul(nb, oil, band(nb, Z, 22.3, 23.4, 0.2))
    c = nb.mix(oil, c, '#232323')
    # patches (fresh darker asphalt with a tar seal border)
    for (x0, x1, z0, z1, tone) in ((-14.2, -9.4, 22.15, 24.35, 0.78), (3.1, 6.7, 24.15, 25.75, 0.74),
                                   (-31.0, 31.0, 25.32, 25.78, 0.85), (9.3, 11.1, 21.95, 22.9, 0.8),
                                   (-24.0, -21.8, 23.9, 26.3, 0.9)):
        mk = mul(nb, band(nb, X, x0, x1, 0.01), band(nb, Z, z0, z1, 0.01))
        mk2 = mul(nb, band(nb, X, x0 - 0.05, x1 + 0.05, 0.01), band(nb, Z, z0 - 0.05, z1 + 0.05, 0.01))
        c = nb.mix(nb.math(mk2, 0.7, 'MULTIPLY'), c, '#252526')
        c = nb.mix(mk, c, _asphalt_base(nb, tone))
    # cracks: voronoi edges where a low-frequency noise says the surface is tired
    cr = nb.voronoi(nb.math_v(p, (1.0, 1.0, 1.0), 'MULTIPLY'), 1.6, 1.0, feature='DISTANCE_TO_EDGE')
    crm = nb.maprange(cr, 0.012, 0.0)
    tired = nb.maprange(nb.noise(p, 0.35, 2), 0.52, 0.62)
    c = nb.mix(mul(nb, crm, tired, 0.85), c, '#1f1f20')
    lc = nb.maprange(nb.noise(nb.math_v(p, (0.15, 6.0, 1.0), 'MULTIPLY'), 3.0, 4, 0.7), 0.495, 0.505)
    lc = mul(nb, nb.math(1.0, nb.math(nb.math(lc, 0.5, 'SUBTRACT'), 2.0, 'MULTIPLY'), 'SUBTRACT'),
             band(nb, Z, 22.1, 22.5, 0.05))
    c = nb.mix(nb.math(nb.maprange(lc, 0.8, 1.0), 0.7, 'MULTIPLY'), c, '#212122')
    # concrete gutter (rigola) along our curb with joints every metre, dirt beside it
    gut = band(nb, Z, RD_Z0 - 0.05, 22.02, 0.004)
    gcol = nb.mix(nb.maprange(nb.noise(p, 3.0, 4), 0.3, 0.75), '#8a867e', '#a29d93')
    gcol = nb.mix(nb.maprange(nb.noise(p, 14.0, 4), 0.55, 0.8, 0.0, 0.5), gcol, '#6c675e')
    gcol = nb.mix(nb.math(dashes(nb, X, 1.0, 0.006, 0.0, 0.001), -1.0, 'MULTIPLY'), gcol, gcol)
    jn = nb.math(1.0, dashes(nb, X, 1.0, 0.988, 0.006, 0.002), 'SUBTRACT')
    gcol = nb.mix(nb.math(jn, 0.8, 'MULTIPLY'), gcol, '#4b4842')
    gdirt = nb.maprange(Z, RD_Z0, 21.84, 0.55, 0.0)
    gcol = nb.mix(gdirt, gcol, '#4a4339')
    c = nb.mix(gut, c, gcol)
    dirt = mul(nb, band(nb, Z, 22.02, 22.35, 0.08), nb.maprange(nb.noise(p, 1.5, 3), 0.35, 0.7, 0.25, 0.7))
    c = nb.mix(dirt, c, '#4c463c')
    # worn markings: dashed line (old page: dashes 1.1 m every 2.2 m centred x = -7.6 + 2.2k, z 24.55)
    wear = nb.maprange(nb.noise(p, 6.0, 5, 0.65), 0.38, 0.62, 0.15, 1.0)
    wear = mul(nb, wear, nb.maprange(nb.noise(p, 0.8, 2), 0.25, 0.6, 0.55, 1.0))
    dl = mul(nb, band(nb, Z, 24.49, 24.61, 0.006), dashes(nb, X, 2.2, 0.5, 8.15, 0.004))
    # zebra crossing near the west corner + stop line near the east corner
    zb = mul(nb, band(nb, X, -35.2, -32.6, 0.006), dashes(nb, Z, 1.0, 0.5, -RD_Z0 - 0.25, 0.004),
             band(nb, Z, RD_Z0 + 0.25, RD_Z1 - 0.25, 0.006))
    stl = mul(nb, band(nb, X, 32.6, 33.0, 0.006), band(nb, Z, 24.6, RD_Z1 - 0.2, 0.006))
    paint = mul(nb, clamp01(nb, add(nb, dl, zb, stl)), wear)
    pc = nb.mix(nb.maprange(nb.noise(p, 9.0, 3), 0.3, 0.7), '#d9d6cc', '#ece9df')
    return nb.mix(paint, c, pc)


def _acera(nb, dirt_wall=True):
    """grey hydraulic tiles 40x40 with 9-button relief, per-tile tone, stains, gum, wall/curb dirt."""
    uv = nb.uv()
    p = nb.pos()
    X, Y, Z = webxyz(nb)
    c1 = nb.mix(nb.maprange(nb.noise(p, 0.6, 2), 0.3, 0.7), '#b7b3a9', '#c2beb4')
    c2 = nb.mix(nb.maprange(nb.noise(p, 0.9, 2), 0.3, 0.7), '#a8a49a', '#b3aea3')
    t = nb.brick(uv, c1, c2, '#6d6961', scale=1.0, mortar_size=0.005, w=0.4, h=0.4, offset=0.0,
                 smooth=0.3, bias=-0.15)
    # replaced tiles (different batch, a bit pinker / darker)
    alt = nb.brick(uv, '#000000', '#ffffff', '#000000', scale=1.0, mortar_size=0.0, w=0.4, h=0.4, offset=0.0,
                   bias=-0.9)
    t = nb.mix(nb.math(nb.sep(alt)[0], 0.55, 'MULTIPLY'), t, '#9f978d')
    but = nb.brick(uv, '#ffffff', '#ffffff', '#000000', scale=1.0, mortar_size=0.012, w=0.4 / 3, h=0.4 / 3,
                   offset=0.0, smooth=0.9, out='Factor')
    t = nb.mix(nb.math(but, 0.18, 'MULTIPLY'), t, '#77736a')
    t = nb.mix(nb.maprange(nb.noise(p, 25.0, 5, 0.7), 0.4, 0.8, 0.0, 0.3), t, '#8a867d')
    st = nb.maprange(nb.noise(p, 0.9, 4, 0.6), 0.58, 0.72, 0.0, 0.45)
    t = nb.mix(st, t, '#7d776c')
    gum = nb.maprange(nb.voronoi(p, 9.0, 1.0), 0.06, 0.04)
    gum = mul(nb, gum, nb.maprange(nb.noise(p, 4.0, 2), 0.62, 0.66))
    t = nb.mix(nb.math(gum, 0.8, 'MULTIPLY'), t, '#47443f')
    if dirt_wall:
        dw = mul(nb, nb.math(band(nb, Z, 19.6, 19.95, 0.12), add(nb, band(nb, Z, 21.45, 21.7, 0.08),
                                                                band(nb, Z, 26.62, 26.85, 0.08),
                                                                band(nb, Z, 28.2, 28.5, 0.1)), 'ADD'),
                 nb.maprange(nb.noise(p, 1.2, 3), 0.3, 0.7, 0.25, 0.6))
        t = nb.mix(clamp01(nb, dw), t, '#6a6255')
    return t


def _granite(nb, c='#a19f99'):
    p = nb.pos()
    col = nb.mix(nb.maprange(nb.noise(p, 1.5, 3), 0.3, 0.7), sh(c, 0.93), sh(c, 1.05))
    sp = nb.noise(p, 55.0, 2, 0.5)
    col = nb.mix(nb.maprange(sp, 0.6, 0.68, 0.0, 0.7), col, '#3c3b39')
    col = nb.mix(nb.maprange(sp, 0.36, 0.3, 0.0, 0.6), col, '#e4e2dd')
    h = nb.height()
    d = nb.maprange(h, SY + 0.02, SY + 0.12, 0.45, 0.0)
    col = nb.mix(nb.math(d, nb.maprange(nb.noise(p, 3.0, 3), 0.3, 0.7, 0.6, 1.2), 'MULTIPLY'), col, '#4e4840')
    return col


def _iron(nb, c='#1f1f20', rust=0.25):
    p = nb.pos()
    col = nb.mix(nb.maprange(nb.noise(p, 6.0, 4), 0.3, 0.7), sh(c, 0.9), sh(c, 1.25))
    col = nb.mix(nb.maprange(nb.noise(p, 3.0, 5, 0.7), 0.62, 0.75, 0.0, rust), col, '#4a3020')
    dust = nb.maprange(nrm_up(nb), 0.3, 0.9, 0.0, 0.35)
    return nb.mix(dust, col, '#5e5a52')


def _plastic(nb, c, dirt=0.4):
    p = nb.pos()
    col = nb.mix(nb.maprange(nb.noise(p, 2.0, 4), 0.3, 0.7), sh(c, 0.92), sh(c, 1.06))
    ps = nb.math_v(p, (6.0, 6.0, 0.5), 'MULTIPLY')
    col = nb.mix(nb.maprange(nb.noise(ps, 1.0, 3), 0.55, 0.75, 0.0, dirt), col, mixh(sh(c, 0.6), '#3c362c', 0.5))
    h = nb.height()
    return nb.mix(nb.maprange(h, SY + 0.05, SY + 0.45, dirt, 0.0), col, '#3f3a31')


# --- car (world masks in the car's local frame) -------------------------------------------------
CAR_COL = '#36557e'


def _car_local(nb):
    X, Y, Z = webxyz(nb)
    lx = nb.math(X, -CAR[0], 'ADD')
    ly = nb.math(Y, -CAR[1], 'ADD')
    lz = nb.math(Z, -CAR[2], 'ADD')
    az = nb.math(lz, 0.0, 'ABSOLUTE')
    return lx, ly, lz, az


def _bm3(nb, lx, ly, az, x0, x1, y0, y1, z0, z1, e=0.004):
    return mul(nb, band(nb, lx, x0, x1, e), band(nb, ly, y0, y1, e), band(nb, az, z0, z1, e))


def _car_paint(nb):
    lx, ly, lz, az = _car_local(nb)
    p = nb.pos()
    up = nrm_up(nb)
    c = nb.mix(nb.maprange(up, 0.0, 0.95), CAR_COL, mixh(CAR_COL, '#aebdcd', 0.42))
    c = nb.mix(nb.maprange(nb.noise(p, 3.0, 3), 0.3, 0.7, 0.0, 0.12), c, sh(CAR_COL, 1.25))
    # dust on the lower body and behind the wheels
    dust = nb.maprange(ly, 0.20, 0.55, 0.55, 0.0)
    dust = nb.math(dust, nb.maprange(nb.noise(nb.math_v(p, (2.0, 2.0, 7.0), 'MULTIPLY'), 1.5, 3), 0.3, 0.7, 0.6, 1.2),
                   'MULTIPLY')
    c = nb.mix(clamp01(nb, dust), c, '#7d7569')
    seam = '#141619'
    sw = 0.0035
    # door seams (vertical in the side band), bonnet + tailgate outlines
    sm = mul(nb, add(nb, band(nb, lx, 0.735 - sw, 0.735 + sw, 0.002), band(nb, lx, -0.345 - sw, -0.345 + sw, 0.002),
                     band(nb, lx, -1.085 - sw, -1.085 + sw, 0.002)), band(nb, ly, 0.27, 0.93, 0.005),
             nb.maprange(az, 0.78, 0.83))
    bon = mul(nb, band(nb, lx, 0.745, 0.752, 0.002), nb.maprange(ly, 0.86, 0.9))
    bons = mul(nb, band(nb, az, 0.792, 0.80, 0.002), nb.maprange(lx, 0.74, 0.76), nb.maprange(ly, 0.75, 0.8))
    tg = mul(nb, band(nb, az, 0.745, 0.753, 0.002), nb.maprange(lx, -1.68, -1.72), nb.maprange(ly, 0.5, 0.53))
    tgb = mul(nb, band(nb, ly, 0.495, 0.502, 0.002), nb.maprange(lx, -1.96, -1.98), nb.maprange(az, 0.76, 0.745))
    # fuel flap (right rear quarter, +z side)
    dfx = nb.math(lx, 1.42, 'ADD')
    dfy = nb.math(ly, -0.80, 'ADD')
    rf = nb.math(nb.math(nb.math(dfx, dfx, 'MULTIPLY'), nb.math(dfy, dfy, 'MULTIPLY'), 'ADD'), 0.5, 'POWER')
    ff = mul(nb, band(nb, rf, 0.082, 0.088, 0.002), nb.maprange(lz, 0.75, 0.8))
    c = nb.mix(clamp01(nb, add(nb, sm, bon, bons, tg, tgb, ff)), c, seam)
    # black lower bumper parts / grille / plate recess
    gr = _bm3(nb, lx, ly, az, 1.93, 2.2, 0.30, 0.50, -0.01, 0.50)
    hc = nb.voronoi(p, 90.0, 0.2)
    gcol = nb.mix(nb.maprange(hc, 0.0, 0.3), '#4a4d51', '#0f1012')
    c = nb.mix(gr, c, gcol)
    low = add(nb, _bm3(nb, lx, ly, az, 1.86, 2.2, 0.0, 0.30, -0.01, 1.0), _bm3(nb, lx, ly, az, -2.2, -1.9, 0.0, 0.37, -0.01, 1.0))
    c = nb.mix(clamp01(nb, low), c, '#1c1d1f')
    # headlights (clear lens, chrome reflector, dark projector ring)
    hl = _bm3(nb, lx, ly, az, 1.70, 2.2, 0.60, 0.74, 0.38, 0.86, 0.006)
    dpx = nb.math(lx, -1.95, 'ADD')
    hcol = nb.mix(nb.maprange(nb.math(ly, 0.67, 'SUBTRACT'), -0.05, 0.05), '#aeb5bb', '#d9dee2')
    proj = mul(nb, band(nb, az, 0.56, 0.68, 0.01), band(nb, ly, 0.625, 0.715, 0.008))
    hcol = nb.mix(nb.math(proj, 0.55, 'MULTIPLY'), hcol, '#4f565c')
    ind = mul(nb, nb.maprange(az, 0.74, 0.78), band(nb, ly, 0.61, 0.70, 0.005))
    hcol = nb.mix(nb.math(ind, 0.8, 'MULTIPLY'), hcol, '#d18a33')
    c = nb.mix(hl, c, hcol)
    # tail lights (red, inner lighter band, white reverse lamp)
    tl = _bm3(nb, lx, ly, az, -2.2, -1.84, 0.80, 1.02, 0.50, 0.90, 0.006)
    tcol = nb.mix(band(nb, ly, 0.87, 0.94, 0.01), '#6e1213', '#b3242a')
    tcol = nb.mix(mul(nb, band(nb, az, 0.52, 0.62, 0.01), band(nb, ly, 0.82, 0.87, 0.006)), tcol, '#c9c6c0')
    c = nb.mix(tl, c, tcol)
    # side repeater
    rep = _bm3(nb, lx, ly, az, 1.30, 1.37, 0.70, 0.73, 0.8, 1.0, 0.003)
    c = nb.mix(rep, c, '#c97a2a')
    return c


def _car_glass(nb):
    up = nrm_up(nb)
    p = nb.pos()
    c = nb.mix(nb.maprange(up, 0.0, 0.75), '#14181d', '#4f5a65')
    c = nb.mix(nb.maprange(nb.noise(nb.math_v(p, (3.0, 3.0, 9.0), 'MULTIPLY'), 1.0, 3), 0.45, 0.7, 0.0, 0.35), c,
               '#6b7580')
    return c


def _tyre(nb):
    uv = nb.uv()
    s = nb.sep(uv)
    p = nb.pos()
    c = nb.mix(nb.maprange(nb.noise(p, 8.0, 4), 0.3, 0.7), '#19191a', '#242425')
    # tread grooves (arc length band ~0.13..0.33 is the tread) + sipes
    gv = add(nb, band(nb, s[1], 0.170, 0.178, 0.002), band(nb, s[1], 0.215, 0.223, 0.002),
             band(nb, s[1], 0.262, 0.270, 0.002))
    si = mul(nb, dashes(nb, s[0], 0.03, 0.18, 0.0, 0.002), band(nb, s[1], 0.135, 0.31, 0.01))
    c = nb.mix(clamp01(nb, add(nb, gv, nb.math(si, 0.6, 'MULTIPLY'))), c, '#0b0b0b')
    dust = nb.maprange(nb.noise(p, 3.0, 3), 0.4, 0.75, 0.1, 0.45)
    side = nb.math(1.0, band(nb, s[1], 0.12, 0.32, 0.02), 'SUBTRACT')
    return nb.mix(nb.math(dust, side, 'MULTIPLY'), c, '#5a554d')


def _rim(nb):
    uv = nb.uv()
    s = nb.sep(uv)
    r = nb.math(nb.math(nb.math(s[0], s[0], 'MULTIPLY'), nb.math(s[1], s[1], 'MULTIPLY'), 'ADD'), 0.5, 'POWER')
    a = nb.math(s[1], s[0], 'ARCTAN2')
    sp = nb.math(nb.math(a, 5.0, 'MULTIPLY'), 0.0, 'COSINE')
    spm = nb.maprange(sp, 0.25, 0.45)
    spm = nb.math(spm, nb.maprange(r, 0.172, 0.165), 'MULTIPLY')
    hub = nb.maprange(r, 0.062, 0.055)
    metal = nb.mix(nb.maprange(r, 0.05, 0.2), '#b3b7ba', '#9a9ea2')
    c = nb.mix(clamp01(nb, add(nb, spm, hub)), '#121314', metal)
    cap = nb.maprange(r, 0.032, 0.028)
    c = nb.mix(cap, c, '#2a2c2e')
    nuts = mul(nb, band(nb, r, 0.040, 0.050, 0.002),
               nb.maprange(nb.math(nb.math(a, 5.0, 'MULTIPLY'), 0.0, 'COSINE'), 0.85, 0.95))
    c = nb.mix(nuts, c, '#6d7174')
    lip = nb.maprange(r, 0.19, 0.198)
    c = nb.mix(lip, c, '#c9cdd0')
    dust = nb.maprange(nb.noise(nb.pos(), 5.0, 3), 0.4, 0.8, 0.05, 0.4)
    return nb.mix(dust, c, '#6a6256')


def _plate(nb):
    s = nb.sep(nb.uv())
    u, v = s[0], s[1]
    c = nb.mix(band(nb, u, -0.26, -0.215, 0.002), '#ecebe6', '#1d3d8f')
    ch = mul(nb, band(nb, u, -0.19, 0.24, 0.002), dashes(nb, u, 0.058, 0.62, 0.0, 0.003),
             band(nb, v, -0.034, 0.034, 0.003))
    gap = band(nb, u, -0.005, 0.03, 0.002)
    ch = nb.math(ch, nb.math(1.0, gap, 'SUBTRACT'), 'MULTIPLY')
    return nb.mix(ch, c, '#1b1b1c')


def _sign(nb):
    """R-308 no parking: blue disc, red ring + diagonal; back face grey."""
    s = nb.sep(nb.uv())
    u, v = s[0], s[1]
    r = nb.math(nb.math(nb.math(u, u, 'MULTIPLY'), nb.math(v, v, 'MULTIPLY'), 'ADD'), 0.5, 'POWER')
    ring = band(nb, r, 0.24, 0.3, 0.004)
    diag = mul(nb, band(nb, nb.math(u, v, 'SUBTRACT'), -0.04, 0.04, 0.004), nb.maprange(r, 0.25, 0.24))
    c = nb.mix(clamp01(nb, add(nb, ring, diag)), '#1f4f9c', '#b52025')
    c = nb.mix(nb.maprange(r, 0.293, 0.3), c, '#d8d8d4')
    return c


def _wood_pole(nb):
    p = nb.pos()
    ps = nb.math_v(p, (14.0, 14.0, 0.25), 'MULTIPLY')
    g = nb.noise(ps, 1.0, 5, 0.6)
    c = nb.mix(nb.maprange(g, 0.3, 0.7), '#4c3d2e', '#6b5a47')
    c = nb.mix(nb.maprange(nb.noise(p, 1.0, 3), 0.4, 0.7, 0.0, 0.5), c, '#7c7568')
    return c


def make_mats():
    M.clear()
    mt = lambda key, name, **kw: M.__setitem__(key, material('ent_' + name, atlas='ext', **kw))
    mt('asf', 'asfalto_calle', base=_asphalt_main, rough=0.9)
    mt('asf2', 'asfalto', base=lambda nb: _asphalt_base(nb, 0.98), rough=0.9)
    mt('acera', 'acera', base=_acera, rough=0.85)
    mt('acera_canto', 'acera_canto', base=lambda nb: _granite(nb, '#a7a39a'), rough=0.85)
    mt('bord', 'bordillo', base=_granite, rough=0.8)
    mt('bord_am', 'bordillo_amarillo', rough=0.8,
       base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 7.0, 5, 0.6), 0.35, 0.6), _granite(nb), '#d9a531'))
    mt('rejilla', 'rejilla', rough=0.6, base=lambda nb: nb.mix(
        mul(nb, dashes(nb, nb.sep(nb.uv())[0], 0.045, 0.55, 0.0, 0.003),
            band(nb, nb.sep(nb.uv())[1], -0.13, 0.13, 0.003)), _iron(nb, '#2a2928', 0.5), '#080808'))
    mt('tapa', 'tapa_registro', rough=0.6, base=_manhole)
    mt('tapa_acera', 'tapa_acera', rough=0.6, base=lambda nb: nb.mix(
        nb.maprange(nb.wave(nb.uv(), 60.0, 0.0, 0.0, 'BANDS', 'X'), 0.3, 0.6, 0.0, 0.5), _iron(nb, '#4a4845', 0.4),
        '#2b2a28'))
    mt('hierro', 'hierro_farola', base=_iron, rough=0.5)
    mt('farol', 'farol_cristal', base='#eee2c6', rough=0.3, emit='#ffcf88', emit_strength=14.0,
       emit_moods=('tarde', 'noche'))
    # car
    mt('car', 'coche_pintura', base=_car_paint, rough=0.25)
    mt('car_gl', 'coche_cristal', base=_car_glass, rough=0.1)
    mt('car_blk', 'coche_negro', base=lambda nb: _plastic(nb, '#1f2022', 0.35), rough=0.6)
    mt('car_under', 'coche_bajos', base='#141414', rough=0.9)
    mt('car_tyre', 'neumatico', base=_tyre, rough=0.8)
    mt('car_rim', 'llanta', base=_rim, rough=0.4)
    mt('car_plate', 'matricula', base=_plate, rough=0.5)
    mt('car_chrome', 'coche_gris', base='#8f9396', rough=0.4)
    # street furniture
    mt('cont_v', 'contenedor_verde', base=lambda nb: _plastic(nb, '#2f5e37'), rough=0.55)
    mt('cont_v2', 'contenedor_verde_tapa', base=lambda nb: _plastic(nb, '#25492b', 0.3), rough=0.55)
    mt('cont_a', 'contenedor_amarillo', base=lambda nb: _plastic(nb, '#d4a427'), rough=0.55)
    mt('cont_a2', 'contenedor_amarillo_tapa', base=lambda nb: _plastic(nb, '#c08f1c', 0.3), rough=0.55)
    mt('negro', 'plastico_negro', base=lambda nb: _plastic(nb, '#1e1e1f', 0.3), rough=0.6)
    mt('galv', 'galvanizado', base=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 4.0, 4), 0.3, 0.7),
                                                     '#8d9092', '#a8abad'), rough=0.5)
    mt('senal', 'senal', base=_sign, rough=0.5)
    mt('poste', 'poste_madera', base=_wood_pole, rough=0.9)
    mt('cable', 'cable', base='#141414', rough=0.6)
    mt('papelera', 'papelera', base=lambda nb: _iron(nb, '#2c3b2f', 0.15), rough=0.5)


def _manhole(nb):
    s = nb.sep(nb.uv())
    u, v = s[0], s[1]
    r = nb.math(nb.math(nb.math(u, u, 'MULTIPLY'), nb.math(v, v, 'MULTIPLY'), 'ADD'), 0.5, 'POWER')
    base = _iron(nb, '#353331', 0.45)
    rings = mul(nb, nb.maprange(nb.math(nb.math(r, 70.0, 'MULTIPLY'), 0.0, 'SINE'), 0.5, 0.9),
                nb.maprange(r, 0.26, 0.25))
    c = nb.mix(nb.math(rings, 0.55, 'MULTIPLY'), base, '#5d5a55')
    edge = band(nb, r, 0.27, 0.30, 0.004)
    c = nb.mix(edge, c, '#4a4745')
    gap = band(nb, r, 0.262, 0.27, 0.002)
    c = nb.mix(gap, c, '#0e0e0e')
    return c


# ---------------------------------------------------------------------------------------------
# STREET
# ---------------------------------------------------------------------------------------------
def street():
    near = Acc('ent_calle', dens=0.75)
    mid = Acc('ent_calle_media', dens=0.22)
    # --- road (our street), split by distance
    xs = [-45.0, -30.0, -16.0, -8.0, 0.0, 8.0, 16.0, 30.0, 45.0]
    for a, b in zip(xs[:-1], xs[1:]):
        acc = near if -16.0 <= a and b <= 16.0 else mid
        acc.poly([(a, SY, RD_Z0), (b, SY, RD_Z0), (b, SY, RD_Z1), (a, SY, RD_Z1)], M['asf'], n=(0, 1, 0))
    # --- our sidewalk (with a lowered kerb = vado in front of the east neighbour's car gate)
    VADO = (14.25, 16.85)
    sidewalk_n(near, mid, VADO)
    # --- far sidewalk (across)
    for a, b in zip(xs[:-1], xs[1:]):
        a2, b2 = max(a, BLK_X0), min(b, BLK_X1)
        acc = near if -16.0 <= a and b <= 16.0 else mid
        acc.poly([(a2, SWY, FS_Z0), (b2, SWY, FS_Z0), (b2, SWY, FS_Z1), (a2, SWY, FS_Z1)], M['acera'], n=(0, 1, 0))
    # sidewalk ends at the block corners (vertical faces down to the road)
    for (x, z0, z1, sx) in ((BLK_X0, SW_Z0, CB_Z0, -1), (BLK_X1, SW_Z0, CB_Z0, 1),
                            (BLK_X0, FS_Z0, FS_Z1, -1), (BLK_X1, FS_Z0, FS_Z1, 1)):
        pass
    near.done()
    mid.done()
    curbs(VADO)
    drains()


def sidewalk_n(near, mid, vado):
    """our sidewalk top: flat 1.33 except the vado ramp; the gate span starts at the sill edge."""
    V0, V1 = vado
    zr = 21.05                                   # ramp starts here (towards the curb)
    yl = SY + 0.035                              # lowered kerb top
    cuts = sorted(set([BLK_X0, -16.0, -8.0, 0.0, GATE[0], GATE[1], 8.0, V0 - 0.6, V0, V1, V1 + 0.6, 16.0, 30.0,
                       BLK_X1]))
    for a, b in zip(cuts[:-1], cuts[1:]):
        acc = near if -16.0 <= a and b <= 16.0 + 1e-6 else mid
        z0 = 19.79 if (a >= GATE[0] - 1e-6 and b <= GATE[1] + 1e-6) else SW_Z0
        if a >= V0 - 1e-6 and b <= V1 + 1e-6:
            acc.poly([(a, SWY, z0), (b, SWY, z0), (b, SWY, zr), (a, SWY, zr)], M['acera'], n=(0, 1, 0))
            acc.poly([(a, SWY, zr), (b, SWY, zr), (b, yl, SW_Z1), (a, yl, SW_Z1)], M['acera'], n=(0, 1, 0))
        elif abs(b - V0) < 1e-6 or abs(a - V1) < 1e-6:
            acc.poly([(a, SWY, z0), (b, SWY, z0), (b, SWY, zr), (a, SWY, zr)], M['acera'], n=(0, 1, 0))
            lo_b = abs(b - V0) < 1e-6
            pa = (a, SWY, SW_Z1) if lo_b else (a, yl, SW_Z1)
            pb = (b, yl, SW_Z1) if lo_b else (b, SWY, SW_Z1)
            acc.poly([(a, SWY, zr), (b, SWY, zr), pb], M['acera'], n=(0, 1, 0))
            acc.poly([(a, SWY, zr), pb, pa], M['acera'], n=(0, 1, 0))
        else:
            acc.poly([(a, SWY, z0), (b, SWY, z0), (b, SWY, SW_Z1), (a, SWY, SW_Z1)], M['acera'], n=(0, 1, 0))
    # step face from the gate sill (1.24) up to the sidewalk
    near.poly([(GATE[0], 1.235, 19.79), (GATE[1], 1.235, 19.79), (GATE[1], SWY, 19.79), (GATE[0], SWY, 19.79)],
              M['acera_canto'], n=(0, 0, -1))
    # sidewalk ends at the block corners
    for x, s in ((BLK_X0, -1), (BLK_X1, 1)):
        mid.poly([(x, SY - 0.02, SW_Z0), (x, SY - 0.02, CB_Z1), (x, SWY, CB_Z1), (x, SWY, SW_Z0)], M['acera_canto'],
                 n=(s, 0, 0))
        mid.poly([(x, SY - 0.02, FS_Z0 - 0.14), (x, SY - 0.02, FS_Z1), (x, SWY, FS_Z1), (x, SWY, FS_Z0 - 0.14)],
                 M['acera_canto'], n=(s, 0, 0))


def curbs(vado):
    """granite curbs: 1 m pieces near the house (bevelled), long runs further away."""
    V0, V1 = vado
    objs = []
    yl = SY + 0.045
    x = -16.0
    while x < 16.0 - 1e-6:
        L = 1.0
        a, b = x + 0.003, x + L - 0.003
        if b <= V0 or a >= V1:
            top = CURB_Y
            mat = M['bord']
        else:
            top = yl
            mat = M['bord']
        for (z0, z1) in ((CB_Z0, CB_Z1), (FC_Z0, FC_Z1)):
            t = top if z0 < 23 else CURB_Y
            objs.append(lib.box(b - a, t - (SY - 0.03), z1 - z0, mat, (a + b) / 2, SY - 0.03, (z0 + z1) / 2,
                                name='ent_bordillo', bevel=0.012, seg=2, dens=0.7))
        x += L
    # vado transition pieces (sloped top) are approximated by the lowered pieces + wedges
    for xe, s in ((V0, -1), (V1, 1)):
        pass
    near = lib.join(objs, 'ent_bordillos')
    mid = Acc('ent_bordillos_lejos', dens=0.2, share=True)
    for (a, b) in ((BLK_X0, -16.0), (16.0, BLK_X1)):
        n = max(1, int(round((b - a) / 6.0)))
        for i in range(n):
            xa = a + (b - a) * i / n + 0.004
            xb = a + (b - a) * (i + 1) / n - 0.004
            for (z0, z1) in ((CB_Z0, CB_Z1), (FC_Z0, FC_Z1)):
                mid.box(xa, xb, SY - 0.03, CURB_Y, z0, z1, M['bord'], skip=('-y',))
    # yellow no-parking paint on the curb by the containers' corner (x 12.9 .. 14.2)
    mid.done(bevel=0.01, seg=1)
    return near


def drains():
    """drain grates in the gutter, manholes, square service covers in the sidewalks."""
    acc = Acc('ent_tapas', dens=0.6)
    for x in (0.9, -12.6, 13.0):
        x0, x1 = x - 0.25, x + 0.25
        z0, z1 = RD_Z0 + 0.005, RD_Z0 + 0.32
        acc.box(x0, x1, SY - 0.01, SY + 0.006, z0, z1, M['rejilla'], skip=('-y',),
                mats={'+x': M['bord'], '-x': M['bord'], '+z': M['bord'], '-z': M['bord']})
    for (x, z) in ((4.9, 24.95), (-17.5, 24.15), (22.0, 23.3)):
        acc.lathe([(0.0, 0.006), (0.30, 0.006), (0.305, 0.0)], M['tapa'], (x, SY, z), axis='y', n=28, uvmode='plane')
    for (x, z, w) in ((-5.2, 20.25, 0.4), (9.4, 20.3, 0.35), (-1.2, 27.6, 0.4), (12.6, 27.9, 0.6)):
        acc.box(x - w / 2, x + w / 2, SWY - 0.01, SWY + 0.004, z - w / 2, z + w / 2, M['tapa_acera'], skip=('-y',))
    acc.done()


# ---------------------------------------------------------------------------------------------
# CAR  (generic small hatchback, ~4.0 x 1.75 x 1.5 m)
# ---------------------------------------------------------------------------------------------
CAR_KEYS = [  # x, ytop, belt, yedge, ybot, ws
    (2.000, .640, .620, .620, .310, .800),
    (1.990, .705, .685, .685, .275, .885),
    (1.960, .752, .726, .726, .255, .935),
    (1.900, .784, .755, .755, .245, .965),
    (1.750, .826, .795, .795, .235, .990),
    (1.450, .876, .840, .840, .220, 1.000),
    (1.100, .921, .872, .872, .205, 1.000),
    (0.800, .958, .895, .898, .200, 1.000),
    (0.720, 1.000, .900, .945, .200, 1.000),
    (0.400, 1.170, .912, 1.115, .200, 1.000),
    (0.100, 1.335, .922, 1.285, .200, 1.000),
    (-0.120, 1.430, .928, 1.375, .200, 1.000),
    (-0.400, 1.472, .934, 1.412, .200, 1.000),
    (-0.900, 1.478, .944, 1.414, .200, 1.000),
    (-1.350, 1.462, .953, 1.392, .200, 1.000),
    (-1.600, 1.440, .958, 1.355, .205, .995),
    (-1.660, 1.430, .958, 1.340, .210, .990),
    (-1.700, 1.370, .956, 1.300, .215, .990),
    (-1.860, 1.120, .950, 1.080, .230, .985),
    (-1.920, 1.030, .935, .980, .250, .975),
    (-1.960, .970, .905, .910, .270, .955),
    (-1.990, .905, .865, .865, .300, .910),
    (-2.000, .850, .815, .815, .330, .830),
]
AXLES = (1.18, -1.32)
WR = 0.31


def _car_params():
    k = np.array(CAR_KEYS)
    xs = k[::-1, 0]
    fine = np.linspace(-2.0, 2.0, 801)
    out = {}
    for j, name in enumerate(('ytop', 'belt', 'edge', 'ybot', 'ws')):
        v = np.interp(fine, xs, k[::-1, j + 1])
        sig = 6 if name != 'ws' else 3
        ker = np.exp(-0.5 * (np.arange(-3 * sig, 3 * sig + 1) / sig) ** 2)
        ker /= ker.sum()
        pad = np.pad(v, 3 * sig, mode='edge')
        out[name] = np.convolve(pad, ker, mode='valid')
    return fine, out


def car():
    cx, cy, cz = CAR
    fine, P = _car_params()

    def par(name, x):
        return float(np.interp(x, fine, P[name]))

    def yarch(x, yb):
        for xa in AXLES:
            d = abs(x - xa)
            if d < 0.40:
                return max(yb + 0.004, yb + (0.68 - yb) * math.sqrt(max(0.0, 1 - (d / 0.40) ** 2)))
        return yb + 0.004
    # stations
    st = set()
    for x in np.linspace(-2.0, 2.0, 34):
        st.add(round(float(x), 4))
    for x in (2.0, 1.995, 1.99, 1.975, 1.96, 1.93, 1.9, 1.85, 0.80, 0.745, 0.73, 0.70, -0.10, -0.12, -0.30, -0.40,
              -1.06, -1.10, -1.33, -1.66, -1.69, -1.70, -1.80, -1.885, -1.90, -1.93, -1.96, -1.975, -1.99, -1.995,
              -2.0):
        st.add(x)
    for xa in AXLES:
        for i in range(-9, 10):
            st.add(round(xa + 0.405 * i / 9, 4))
    S = sorted(st, reverse=True)
    S2 = [S[0]]
    for x in S[1:]:
        if S2[-1] - x > 0.004:
            S2.append(x)
    S = S2

    def ring(x):
        ws = par('ws', x)
        yb = par('ybot', x)
        belt = par('belt', x)
        edge = par('edge', x)
        ytop = par('ytop', x)
        ya = yarch(x, yb)
        g = min(1.0, max(0.0, (edge - belt - 0.03) / 0.25))
        we = (0.79 - 0.12 * g)
        R = []
        R.append((0.0, yb))
        R.append((0.58 * ws, yb))
        R.append((0.58 * ws, ya))
        R.append((0.84 * ws - 0.02, ya))
        R.append((0.84 * ws, ya + 0.035))
        R.append((0.875 * ws, ya + 0.40 * (belt - ya)))
        R.append((0.870 * ws, ya + 0.80 * (belt - ya)))
        R.append((0.860 * ws, belt - 0.010))
        R.append((0.853 * ws, belt + 0.004))
        y9 = belt + 0.014
        R.append((0.800 * ws, y9))
        y11 = max(edge - 0.03 * g, y9 + 0.002)
        z11 = (we + 0.02 * g) * ws
        R.append(((0.8 * ws + z11) / 2, (y9 + y11) / 2))
        R.append((z11, y11))
        y12 = max(edge, y11 + 0.002)
        R.append((we * ws, y12))
        R.append((we * ws * 0.74, y12 + 0.72 * (ytop - y12)))
        R.append((we * ws * 0.40, y12 + 0.94 * (ytop - y12)))
        R.append((0.0, ytop))
        return R, g

    def seg_mat(s, xm, g):
        if s == 0:
            return 'car_under'
        if s in (1, 2):
            return 'car_under'
        if s == 3:
            return 'car_blk'
        if s in (4, 5, 6, 7):
            return 'car'
        if s == 8:
            return 'car_blk' if (g > 0.3 and -1.70 < xm < 0.73) else 'car'
        if s in (9, 10):
            if g > 0.3:
                if 0.70 > xm > -0.30 or -0.40 > xm > -1.06 or -1.10 > xm > -1.33:
                    return 'car_gl'
                if -0.30 >= xm >= -0.40 or -1.06 >= xm >= -1.10:
                    return 'car_blk'
            return 'car'
        if s == 11:
            return 'car'
        if 0.73 > xm > -0.11 or -1.69 > xm > -1.885:
            return 'car_gl'
        return 'car'
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new('UVMap')
    mats = ['car', 'car_gl', 'car_blk', 'car_under']
    rings = []
    for x in S:
        R, g = ring(x)
        full = R + [(-z, y) for (z, y) in reversed(R[1:-1])]
        vs = [bm.verts.new(V(cx + x, cy + y, cz + z)) for (z, y) in full]
        arc = [0.0]
        for i in range(1, len(full)):
            arc.append(arc[-1] + math.hypot(full[i][0] - full[i - 1][0], full[i][1] - full[i - 1][1]))
        rings.append((x, vs, g, arc))
    nseg = len(rings[0][1])
    for i in range(len(rings) - 1):
        xa, va, ga, aa = rings[i]
        xb, vb, gb, ab = rings[i + 1]
        xm = (xa + xb) / 2
        gm = (ga + gb) / 2
        for k in range(nseg):
            k2 = (k + 1) % nseg
            s = k if k < 15 else 29 - k
            try:
                f = bm.faces.new((va[k], va[k2], vb[k2], vb[k]))
            except ValueError:
                continue
            f.material_index = mats.index(seg_mat(s, xm, gm))
            f.smooth = True
            for l, uv in zip(f.loops, ((xa, aa[k]), (xa, aa[k2] if k2 else aa[-1] + 0.05), (xb, ab[k2] if k2 else ab[-1] + 0.05), (xb, ab[k]))):
                l[uvl].uv = uv
    # rounded end caps: one inset ring then an n-gon
    for idx, sgn in ((0, 1), (len(rings) - 1, -1)):
        x, vs, g, arc = rings[idx]
        co = [v.co.copy() for v in vs]
        c = sum(co, Vector()) / len(co)
        inner = [bm.verts.new(c + (p - c) * 0.84 + Vector((sgn * 0.014, 0, 0))) for p in co]
        for k in range(nseg):
            k2 = (k + 1) % nseg
            f = bm.faces.new((vs[k], vs[k2], inner[k2], inner[k]))
            f.material_index = 0
            f.smooth = True
        f = bm.faces.new(inner)
        f.material_index = 0
        f.smooth = True
        for ff in [f] + list(inner[0].link_faces):
            for l in ff.loops:
                l[uvl].uv = (l.vert.co.y, l.vert.co.z)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    body = lib._new_obj('ent_coche', bm, [M[m] for m in mats], 0, 0, 0, 0, 'bake', 'base', 1.0, 'Escena')
    # ---- wheels: tyre (lathe, axis across the car) + alloy rim
    w = Acc('ent_coche_ruedas', dens=0.8, smooth=True, share=True)
    TY = [(0.200, 0.084), (0.222, 0.097), (0.262, 0.100), (0.292, 0.094), (0.305, 0.078), (0.310, 0.050),
          (0.311, 0.0), (0.310, -0.050), (0.305, -0.078), (0.292, -0.094), (0.262, -0.100), (0.222, -0.097),
          (0.200, -0.084)]
    RIM = [(0.0, 0.058), (0.030, 0.060), (0.058, 0.056), (0.160, 0.040), (0.180, 0.048), (0.196, 0.072),
           (0.203, 0.082), (0.203, 0.040)]
    for xa in AXLES:
        for side in (1, -1):
            zc = cz + side * 0.752
            c = (cx + xa, cy + WR - 0.006, zc)
            ax = 'z' if side > 0 else '-z'
            w.lathe(TY, M['car_tyre'], c, axis=ax, n=32, ref=(0.255, 0.0))
            w.lathe(RIM, M['car_rim'], c, axis=ax, n=32, ref=(0.1, -1.0), uvmode='plane')
            # brake disc / hub seen through the spokes
            w.lathe([(0.0, 0.0), (0.17, 0.0)], M['car_under'], c, axis=ax, n=16, ref=(0.1, -1.0))
    w.done()
    # ---- details: mirrors, handles, plates, wipers, antenna, side trims
    d = Acc('ent_coche_detalles', dens=0.8, share=True)
    for side in (1, -1):
        zo = cz + side * 0.86
        # mirror: arm + housing (body colour) + black base
        d.box(cx + 0.58, cx + 0.70, cy + 0.93, cy + 0.98, min(zo, zo + side * 0.06), max(zo, zo + side * 0.06),
              M['car_blk'], skip=())
        z0, z1 = sorted((zo + side * 0.05, zo + side * 0.22))
        d.box(cx + 0.55, cx + 0.71, cy + 0.94, cy + 1.07, z0, z1, M['car'], skip=(),
              mats={'-x': M['car_blk']})
        # door handles
        for hx in (0.10, -0.92):
            z0, z1 = sorted((cz + side * 0.861, cz + side * 0.885))
            d.box(cx + hx - 0.075, cx + hx + 0.075, cy + 0.865, cy + 0.895, z0, z1, M['car_blk'], skip=())
    # number plates
    for (x0, x1, yc) in ((2.0 + 0.012, 2.0 + 0.022, 0.40), (-2.0 - 0.022, -2.0 - 0.012, 0.60)):
        d.box(cx + x0, cx + x1, cy + yc - 0.056, cy + yc + 0.056, cz - 0.26, cz + 0.26, M['car_plate'], skip=(),
              mats={'+x': M['car_plate'] if x0 > 0 else M['car_blk'], '-x': M['car_plate'] if x0 < 0 else M['car_blk']})
    # wipers (lying on the windscreen base)
    for zz in (-0.05, 0.45):
        d.tube([(cx + 0.74, cy + 0.975, cz + zz - 0.38), (cx + 0.62, cy + 1.04, cz + zz + 0.12)], 0.008,
               M['car_blk'], n=5)
    # roof antenna
    d.tube([(cx - 1.45, cy + 1.46, cz), (cx - 1.62, cy + 1.62, cz)], 0.007, M['car_blk'], n=5)
    d.done()
    return body


# ---------------------------------------------------------------------------------------------
# STREET LAMP (black iron lantern on a cast post, La Laguna style)
# ---------------------------------------------------------------------------------------------
LAMP_ARM = 0.45      # lantern hangs this far (-x) from the post


def farola(x, z, light=True, watts=110.0, glow=True, name='ent_farola', arm=-1):
    y0 = SWY
    a = Acc(name, dens=0.6, smooth=True, share=True)
    POST = [(0.17, 0.0), (0.17, 0.05), (0.155, 0.065), (0.15, 0.09), (0.128, 0.11), (0.122, 0.30),
            (0.136, 0.36), (0.142, 0.42), (0.118, 0.50), (0.092, 0.56), (0.086, 0.62), (0.102, 0.64),
            (0.102, 0.68), (0.078, 0.70), (0.068, 0.74), (0.060, 1.60), (0.052, 3.00), (0.066, 3.02),
            (0.066, 3.06), (0.052, 3.08), (0.050, 3.48), (0.068, 3.50), (0.068, 3.55), (0.042, 3.58),
            (0.050, 3.64), (0.030, 3.71), (0.0, 3.74)]
    a.lathe(POST, M['hierro'], (x, y0, z), axis='y', n=16)
    lx = x + arm * LAMP_ARM
    # swan-neck arm with a scroll underneath
    pts = [(x, y0 + 3.36, z), (x + arm * 0.12, y0 + 3.38, z), (x + arm * 0.24, y0 + 3.44, z),
           (x + arm * 0.33, y0 + 3.52, z), (x + arm * 0.40, y0 + 3.60, z), (lx, y0 + 3.64, z),
           (lx + arm * 0.06, y0 + 3.62, z), (lx + arm * 0.075, y0 + 3.57, z)]
    a.tube(pts, 0.016, M['hierro'], n=8, caps=True)
    sc = []
    for i in range(22):
        t = i / 21
        ang = PI * 0.15 + t * PI * 1.65
        r = 0.11 * (1 - 0.55 * t)
        sc.append((x + arm * (0.17 + math.cos(ang) * r * 0.9), y0 + 3.30 + math.sin(ang) * r, z))
    a.tube([(x, y0 + 3.18, z)] + sc, 0.009, M['hierro'], n=6, caps=True)
    a.tube([(lx, y0 + 3.64, z), (lx, y0 + 3.56, z)], 0.012, M['hierro'], n=6)
    # lantern: hexagonal, wider at the top
    yb = y0 + 3.02
    a.lathe([(0.0, -0.10), (0.025, -0.085), (0.032, -0.06), (0.02, -0.035), (0.045, -0.02), (0.11, 0.0),
             (0.115, 0.03), (0.0, 0.03)], M['hierro'], (lx, yb, z), axis='y', n=6, a0=PI / 6, ref=(0.0, 0.0))
    a.lathe([(0.105, 0.03), (0.158, 0.40)], M['farol'], (lx, yb, z), axis='y', n=6, a0=PI / 6)
    for k in range(6):
        ang = PI / 6 + 2 * PI * k / 6
        a.tube([(lx + math.cos(ang) * 0.110, yb + 0.03, z + math.sin(ang) * 0.110),
                (lx + math.cos(ang) * 0.163, yb + 0.40, z + math.sin(ang) * 0.163)], 0.009, M['hierro'], n=4)
    a.lathe([(0.0, 0.40), (0.175, 0.40), (0.18, 0.43), (0.195, 0.445), (0.12, 0.50), (0.07, 0.53),
             (0.05, 0.545), (0.035, 0.56), (0.03, 0.59), (0.045, 0.61), (0.03, 0.63), (0.0, 0.645)],
            M['hierro'], (lx, yb, z), axis='y', n=6, a0=PI / 6, ref=(0.0, 0.2))
    ob = a.done()
    if light:
        lib.lamp(lx, yb - 0.04, z, '#ffc98a', watts, radius=0.06, moods=('tarde', 'noche'), name=name + '_luz')
    if glow:
        lib.add_glow(lx, yb + 0.22, z, '#ffc27a', 1.1, ('tarde', 'noche'))
    return ob


# ---------------------------------------------------------------------------------------------
# containers, pole + cables, sign, litter bin
# ---------------------------------------------------------------------------------------------
def _rrect(w, d, r, seg=4):
    pts = []
    for (cx_, cz_, a0) in ((w / 2 - r, d / 2 - r, 0.0), (-w / 2 + r, d / 2 - r, PI / 2), (-w / 2 + r, -d / 2 + r, PI),
                           (w / 2 - r, -d / 2 + r, 1.5 * PI)):
        for i in range(seg + 1):
            a = a0 + (PI / 2) * i / seg
            pts.append((cx_ + math.cos(a) * r, cz_ + math.sin(a) * r))
    return pts


def contenedor(acc, x, z, body, lid, ry=0.0):
    """1100 l wheeled waste container: tapered rounded body, rim, domed lid, handles, wheels."""
    c, s = math.cos(ry), math.sin(ry)

    def T(px, y, pz):
        return (x + px * c + pz * s, y, z - px * s + pz * c)
    y0 = SY + 0.20
    lv = [(0.0, 1.24, 0.92, 0.10), (1.02, 1.36, 1.04, 0.13), (1.07, 1.40, 1.09, 0.14)]
    rings = []
    for (h, w, d, r) in lv:
        rings.append([T(px, y0 + h, pz) for (px, pz) in _rrect(w, d, r, 3)])
    for j in range(len(rings) - 1):
        A, B = rings[j], rings[j + 1]
        n = len(A)
        for k in range(n):
            k2 = (k + 1) % n
            mid = ((A[k][0] + B[k2][0]) / 2 - x, (A[k][2] + B[k2][2]) / 2 - z)
            acc.poly([A[k], A[k2], B[k2], B[k]], body, n=(mid[0], 0, mid[1]), v0=y0)
    acc.poly(list(reversed(rings[0])), M['negro'], n=(0, -1, 0))
    # domed lid (arc across z), slightly overhanging
    ny = 8
    L = 1.44
    D = 1.12
    prof = [(-D / 2 + D * i / ny, 0.10 * math.sin(PI * i / ny)) for i in range(ny + 1)]
    yl = y0 + 1.07
    for i in range(ny):
        (za, ha), (zb, hb) = prof[i], prof[i + 1]
        acc.poly([T(-L / 2, yl + ha + 0.03, za), T(L / 2, yl + ha + 0.03, za), T(L / 2, yl + hb + 0.03, zb),
                  T(-L / 2, yl + hb + 0.03, zb)], lid, n=(0, 1, 0))
    for sx in (-1, 1):
        pts = [T(sx * L / 2, yl, prof[0][0])] + [T(sx * L / 2, yl + h + 0.03, zz) for zz, h in prof] + \
              [T(sx * L / 2, yl, prof[-1][0])]
        acc.poly(pts, lid, n=(sx * c, 0, -sx * s))
    for sz in (-1, 1):
        acc.poly([T(-L / 2, yl, sz * D / 2), T(L / 2, yl, sz * D / 2), T(L / 2, yl + 0.03, sz * D / 2),
                  T(-L / 2, yl + 0.03, sz * D / 2)], lid, n=(sz * s, 0, sz * c))
    # side handles + front grips
    for sx in (-1, 1):
        acc.tube([T(sx * 0.70, y0 + 0.80, -0.25), T(sx * 0.76, y0 + 0.80, -0.25), T(sx * 0.76, y0 + 0.80, 0.25),
                  T(sx * 0.70, y0 + 0.80, 0.25)], 0.017, M['negro'], n=5)
    acc.tube([T(-0.5, y0 + 0.98, 0.58), T(0.5, y0 + 0.98, 0.58)], 0.018, M['negro'], n=5)
    # wheels
    for (px, pz) in ((-0.5, -0.36), (0.5, -0.36), (-0.5, 0.36), (0.5, 0.36)):
        wx, wy, wz = T(px, 0, pz)
        acc.lathe([(0.0, -0.025), (0.10, -0.025), (0.10, 0.025), (0.0, 0.025)], M['negro'], (wx, SY + 0.10, wz),
                  axis='z', n=10, ref=(0.0, 0.0))
        acc.box(wx - 0.05, wx + 0.05, SY + 0.10, y0 + 0.01, wz - 0.04, wz + 0.04, M['negro'], skip=('-y',))


def furniture():
    acc = Acc('ent_mobiliario', dens=0.55, share=True)
    contenedor(acc, 10.35, 22.62, M['cont_v'], M['cont_v2'])
    contenedor(acc, 11.92, 22.64, M['cont_a'], M['cont_a2'], ry=0.03)
    # litter bin on its own post near the west neighbour
    px, pz = -7.8, 21.3
    acc.lathe([(0.03, 0.0), (0.03, 1.15), (0.0, 1.17)], M['galv'], (px, SWY, pz), axis='y', n=8)
    acc.lathe([(0.0, 0.0), (0.16, 0.0), (0.175, 0.03), (0.175, 0.45), (0.185, 0.46), (0.185, 0.48)],
              M['papelera'], (px, SWY + 0.55, pz - 0.2), axis='y', n=14, ref=(0.0, 0.2))
    acc.lathe([(0.17, 0.48), (0.0, 0.48)], M['negro'], (px, SWY + 0.55, pz - 0.2), axis='y', n=14, ref=(0.0, 0.0))
    acc.box(px - 0.02, px + 0.02, SWY + 0.75, SWY + 0.95, pz - 0.035, pz - 0.0, M['galv'], skip=())
    # no-parking sign (R-308) facing oncoming traffic (west)
    sx, sz = -9.3, 21.42
    acc.lathe([(0.032, 0.0), (0.032, 2.45), (0.0, 2.46)], M['galv'], (sx, SWY, sz), axis='y', n=8)
    acc.lathe([(0.0, 0.0), (0.30, 0.0), (0.30, -0.012), (0.0, -0.012)], M['senal'], (sx - 0.045, SWY + 2.12, sz),
              axis='x', n=28, uvmode='plane', ref=(0.0, 0.5))
    acc.done()
    # wooden utility pole on the far sidewalk + cables (photo 03: wires above the street wall)
    pole = Acc('ent_poste', dens=0.35, share=True)
    PX, PZ = 7.6, 28.05
    top = SWY + 7.2
    pole.lathe([(0.12, 0.0), (0.095, 7.2), (0.0, 7.26)], M['poste'], (PX, SWY, PZ), axis='y', n=10)
    pole.box(PX - 0.03, PX + 0.03, top - 0.55, top - 0.30, PZ - 0.16, PZ + 0.16, M['galv'], skip=())
    for (zz, yy) in ((-0.14, top - 0.35), (0.14, top - 0.35), (0.0, top - 0.5)):
        pole.lathe([(0.025, 0.0), (0.025, 0.07), (0.0, 0.075)], M['negro'], (PX + 0.04, yy, PZ + zz), axis='y', n=6)
    pole.done()
    cab = Acc('ent_cables', dens=0.1, share=True)

    def catenary(p0, p1, sag, n=14):
        pts = []
        for i in range(n + 1):
            t = i / n
            pts.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t - sag * 4 * t * (1 - t),
                        p0[2] + (p1[2] - p0[2]) * t))
        cab.tube(pts, 0.008, M['cable'], n=4)
    a = (PX + 0.04, top - 0.33, PZ - 0.14)
    b = (PX + 0.04, top - 0.33, PZ + 0.14)
    cc = (PX + 0.04, top - 0.48, PZ)
    catenary(a, (13.2, SWY + 4.9, FRONT_N + 0.02), 0.45)          # across the street to the east neighbour
    catenary(b, (-12.0, SWY + 5.3, FRONT_S - 0.02), 0.65)         # along the far side to the west
    catenary(cc, (31.0, SWY + 6.6, FRONT_S + 0.2), 0.9)           # along the far side to the east
    catenary(a, (-0.2, SWY + 5.6, FRONT_S - 0.02), 0.25)          # to the house across
    cab.done()


# ---------------------------------------------------------------------------------------------
def build():
    lib.seed(91)
    RNG.seed(2718)
    make_mats()
    street()
    car()
    farola(LAMP[0], LAMP[1], light=True, watts=110.0, name='ent_farola')
    farola(-22.0, 27.05, light=True, watts=90.0, name='ent_farola_b')
    farola(30.4, 20.25, light=True, watts=90.0, name='ent_farola_c')
    furniture()
    lib.NOTES['calle'] = {'road_y': SY, 'sidewalk_y': SWY, 'road_z': [RD_Z0, RD_Z1],
                          'sidewalk_z': [SW_Z0, SW_Z1], 'far_sidewalk_z': [FS_Z0, FS_Z1]}
