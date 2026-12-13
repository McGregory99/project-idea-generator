"""m_entorno - everything outside our plot walls (prefix ent_). Follows build/DISENO.md.

* Street (y = 1.2): asphalt road with gutter, patches, cracks, tyre lanes, worn markings (all painted
  in the albedo by world position, no decals), Canarian hydraulic-tile sidewalks, granite curbs, a
  lowered kerb (vado), drain grates, manholes, service covers.
* Two generic small hatchbacks (lofted body, wheel arches, tyres + alloy rims; the blue one at the
  agreed spot, a lighter silver one in the far lane further west), La Laguna style black
  iron street lanterns (lib.lamp at 'tarde'/'noche' + glow + emissive glass), waste containers, a
  wooden utility pole with overhead cables, a no-parking sign, litter bin.
* Neighbours: detailed houses on the plots next to ours (east, west, north) and across the street
  (raised on basalt retaining walls), simpler houses for the rest of the two blocks, then the town
  out to ~200 m as blocks of boxes with painted window bands, roofs with tanks, parks and fields.
* NOTES: neighbour_gardens [[x0, z0, x1, z1, y]] (open ground for m_plantas), street_trees [[x, y, z]]
  (plaza tree pits), wall_climbers [[x0, y_top, z0, x1, z1]] (walls for bougainvillea), calle (levels).
Everything is authored in WEB coordinates (x east, y up, z south)."""
import math
import random
import bmesh
import numpy as np
from mathutils import Vector
import lib
from lib import V, PI, material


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
    n1 = nb.math(nb.noise(p, 2.5, 3), 0.2, 'MULTIPLY')
    n2 = nb.math(nb.noise(nb.math_v(p, (1.37, 1.37, 1.37), 'MULTIPLY'), 2.5, 3), 0.2, 'MULTIPLY')
    pd = nb.math_v(p, nb.comb(n1, n2, 0.0), 'ADD')        # wobble the cells: irregular crack lines
    cr = nb.voronoi(pd, 2.2, 1.0, feature='DISTANCE_TO_EDGE')
    crm = nb.maprange(cr, 0.008, 0.0)
    tired = nb.maprange(nb.noise(p, 0.3, 2), 0.6, 0.68)
    c = nb.mix(mul(nb, crm, tired, 0.8), c, '#1f1f20')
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


def _car_local(nb, pos=None, sgn=1.0):
    pos = pos or CAR
    X, Y, Z = webxyz(nb)
    lx = nb.math(nb.math(X, -pos[0], 'ADD'), sgn, 'MULTIPLY')
    ly = nb.math(Y, -pos[1], 'ADD')
    lz = nb.math(nb.math(Z, -pos[2], 'ADD'), sgn, 'MULTIPLY')
    az = nb.math(lz, 0.0, 'ABSOLUTE')
    return lx, ly, lz, az


def _bm3(nb, lx, ly, az, x0, x1, y0, y1, z0, z1, e=0.004):
    return mul(nb, band(nb, lx, x0, x1, e), band(nb, ly, y0, y1, e), band(nb, az, z0, z1, e))


def _car_paint(nb, pos=None, col=CAR_COL, sgn=1.0):
    lx, ly, lz, az = _car_local(nb, pos, sgn)
    p = nb.pos()
    up = nrm_up(nb)
    c = nb.mix(nb.maprange(up, 0.0, 0.95), col, mixh(col, '#aebdcd', 0.42))
    c = nb.mix(nb.maprange(nb.noise(p, 3.0, 3), 0.3, 0.7, 0.0, 0.12), c, sh(col, 1.25))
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
    gr = add(nb, _bm3(nb, lx, ly, az, 1.95, 2.2, 0.47, 0.555, -0.01, 0.40),
             _bm3(nb, lx, ly, az, 1.93, 2.2, 0.27, 0.335, -0.01, 0.58))
    hc = nb.voronoi(p, 90.0, 0.2)
    gcol = nb.mix(nb.maprange(hc, 0.0, 0.3), '#4a4d51', '#0f1012')
    c = nb.mix(clamp01(nb, gr), c, gcol)
    low = add(nb, _bm3(nb, lx, ly, az, 1.86, 2.2, 0.0, 0.30, -0.01, 1.0), _bm3(nb, lx, ly, az, -2.2, -1.9, 0.0, 0.37, -0.01, 1.0))
    c = nb.mix(clamp01(nb, low), c, '#1c1d1f')
    # headlights (clear lens, chrome reflector, dark projector ring)
    hl = _bm3(nb, lx, ly, az, 1.82, 2.2, 0.565, 0.705, 0.40, 0.84, 0.006)
    dpx = nb.math(lx, -1.95, 'ADD')
    hcol = nb.mix(nb.maprange(nb.math(ly, 0.67, 'SUBTRACT'), -0.05, 0.05), '#aeb5bb', '#d9dee2')
    proj = mul(nb, band(nb, az, 0.52, 0.64, 0.01), band(nb, ly, 0.60, 0.69, 0.008))
    hcol = nb.mix(nb.math(proj, 0.55, 'MULTIPLY'), hcol, '#4f565c')
    ind = mul(nb, nb.maprange(az, 0.75, 0.79), band(nb, ly, 0.575, 0.625, 0.005))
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
    near = Acc('ent_calle', dens=0.45)
    mid = Acc('ent_calle_media', dens=0.15)
    # --- road (our street, between the cross streets incl. both intersections), split by distance
    xs = [X_W - 3.0, -30.0, -16.0, -8.0, 0.0, 8.0, 16.0, 30.0, X_E + 3.0]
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
                                name='ent_bordillo', bevel=0.012, seg=1, dens=0.5))
        x += L
    near = lib.join(objs, 'ent_bordillos')
    mid = Acc('ent_bordillos_lejos', dens=0.2, share=True)
    for (a, b) in ((BLK_X0, -16.0), (16.0, BLK_X1)):
        n = max(1, int(round((b - a) / 6.0)))
        for i in range(n):
            xa = a + (b - a) * i / n + 0.004
            xb = a + (b - a) * (i + 1) / n - 0.004
            for (z0, z1) in ((CB_Z0, CB_Z1), (FC_Z0, FC_Z1)):
                mid.box(xa, xb, SY - 0.03, CURB_Y, z0, z1, M['bord'], skip=('-y',))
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
    (2.000, .600, .585, .585, .300, .780),
    (1.985, .672, .652, .652, .272, .870),
    (1.950, .722, .698, .698, .254, .925),
    (1.870, .763, .737, .737, .243, .960),
    (1.700, .805, .777, .777, .234, .990),
    (1.400, .858, .825, .825, .220, 1.000),
    (1.100, .903, .860, .860, .205, 1.000),
    (0.800, .948, .890, .893, .200, 1.000),
    (0.720, .992, .898, .940, .200, 1.000),
    (0.400, 1.160, .910, 1.105, .200, 1.000),
    (0.100, 1.318, .920, 1.268, .200, 1.000),
    (-0.120, 1.410, .926, 1.356, .200, 1.000),
    (-0.400, 1.450, .932, 1.392, .200, 1.000),
    (-0.900, 1.456, .942, 1.394, .200, 1.000),
    (-1.350, 1.441, .951, 1.373, .200, 1.000),
    (-1.600, 1.420, .956, 1.337, .205, .995),
    (-1.660, 1.410, .957, 1.322, .210, .990),
    (-1.700, 1.352, .956, 1.284, .215, .990),
    (-1.860, 1.110, .950, 1.070, .230, .985),
    (-1.920, 1.025, .935, .975, .250, .975),
    (-1.960, .968, .905, .908, .270, .955),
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


def car(pos=CAR, col=CAR_COL, tag='', lod=1):
    """generic hatchback at pos facing +x. lod 2 = fewer rings / wheel segments (background cars)."""
    cx, cy, cz = pos
    fine, P = _car_params()
    kp = 'car' + tag
    if kp not in M:
        M[kp] = material('ent_coche_pintura' + tag, atlas='ext', rough=0.25,
                         base=lambda nb: _car_paint(nb, pos, col))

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
    for x in np.linspace(-2.0, 2.0, 34 if lod == 1 else 16):
        st.add(round(float(x), 4))
    for x in (2.0, 1.995, 1.99, 1.975, 1.96, 1.93, 1.9, 1.85, 0.80, 0.745, 0.73, 0.70, -0.10, -0.12, -0.30, -0.40,
              -1.06, -1.10, -1.33, -1.66, -1.69, -1.70, -1.80, -1.885, -1.90, -1.93, -1.96, -1.975, -1.99, -1.995,
              -2.0):
        st.add(x)
    for xa in AXLES:
        for i in range(-9, 10, lod):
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
    body = lib._new_obj('ent_coche' + tag, bm, [M[kp] if m == 'car' else M[m] for m in mats], 0, 0, 0, 0, 'bake',
                        'base', 0.8 if lod == 1 else 0.5, 'Escena')
    # ---- wheels: tyre (lathe, axis across the car) + alloy rim
    w = Acc('ent_coche_ruedas' + tag, dens=0.8 if lod == 1 else 0.5, smooth=True, share=True)
    nw = 24 if lod == 1 else 16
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
            w.lathe(TY, M['car_tyre'], c, axis=ax, n=nw, ref=(0.255, 0.0))
            w.lathe(RIM, M['car_rim'], c, axis=ax, n=nw, ref=(0.1, -1.0), uvmode='plane')
            # brake disc / hub seen through the spokes
            w.lathe([(0.0, 0.0), (0.17, 0.0)], M['car_under'], c, axis=ax, n=16, ref=(0.1, -1.0))
    wob = w.done()
    # ---- details: mirrors, handles, plates, wipers, antenna, side trims
    d = Acc('ent_coche_detalles' + tag, dens=0.8 if lod == 1 else 0.5, share=True)
    for side in (1, -1):
        zo = cz + side * 0.86
        # mirror: black arm + glass on the back of the rounded housing (housing: lib.box below)
        z0, z1 = sorted((cz + side * 0.835, cz + side * 0.915))
        d.box(cx + 0.60, cx + 0.68, cy + 0.95, cy + 0.99, z0, z1, M['car_blk'], skip=())
        z0, z1 = sorted((cz + side * 0.915, cz + side * 1.065))
        d.box(cx + 0.553, cx + 0.562, cy + 0.957, cy + 1.04, z0, z1, M['car_chrome'], skip=('+x',))
        # door handles
        for hx in (0.10, -0.92):
            z0, z1 = sorted((cz + side * 0.861, cz + side * 0.885))
            d.box(cx + hx - 0.075, cx + hx + 0.075, cy + 0.865, cy + 0.895, z0, z1, M['car_blk'], skip=())
    # number plates
    puv = [(-0.26, -0.056), (0.26, -0.056), (0.26, 0.056), (-0.26, 0.056)]
    for (x0, x1, yc) in ((2.0 + 0.012, 2.0 + 0.022, 0.40), (-2.0 - 0.022, -2.0 - 0.012, 0.60)):
        a, b, y0, y1, z0, z1 = cx + x0, cx + x1, cy + yc - 0.056, cy + yc + 0.056, cz - 0.26, cz + 0.26
        d.box(a, b, y0, y1, z0, z1, M['car_blk'], skip=('+x', '-y') if x0 > 0 else ('-x', '-y'))
        if x0 > 0:
            d.poly([(b, y0, z1), (b, y0, z0), (b, y1, z0), (b, y1, z1)], M['car_plate'], uvs=puv, n=(1, 0, 0))
        else:
            d.poly([(a, y0, z0), (a, y0, z1), (a, y1, z1), (a, y1, z0)], M['car_plate'], uvs=puv, n=(-1, 0, 0))
    # wipers (lying on the windscreen base)
    for zz in (-0.05, 0.45):
        d.tube([(cx + 0.745, cy + 0.987, cz + zz - 0.38), (cx + 0.63, cy + 1.05, cz + zz + 0.12)], 0.008,
               M['car_blk'], n=5)
    # roof antenna
    d.tube([(cx - 1.45, cy + 1.44, cz), (cx - 1.62, cy + 1.60, cz)], 0.007, M['car_blk'], n=5)
    det = d.done()
    mir = [lib.box(0.115, 0.125, 0.19, M[kp], cx + 0.62, cy + 0.94, cz + side * 0.99, name='ent_coche_espejo',
                   bevel=0.04, seg=2, bottom=True, dens=0.8) for side in (1, -1)]
    det = lib.join([det] + mir, 'ent_coche_detalles' + tag)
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


# =============================================================================================
# NEIGHBOURS - materials
# =============================================================================================
PAL = {'blanco': '#e5e0d4', 'crema': '#e6d8b8', 'ocre': '#d3a96f', 'verde': '#c3ceaa', 'terracota': '#b9694a',
       'amarillo': '#e3c98a', 'rosa': '#dfbfae', 'melocoton': '#e4c4a0', 'gris': '#aaa79f', 'azul': '#b8c6cd',
       'salmon': '#d99b7e', 'hueso': '#ddd5c2'}


def rev(name):
    k = 'rev_' + name
    if k not in M:
        c = PAL[name]
        M[k] = material('ent_rev_' + name, atlas='ext', rough=0.92,
                        base=lambda nb, c=c: _render(nb, c, var=0.06, grime=0.4, streak=0.4, base_dirt=0.4))
    return M[k]


def _tiles(nb, c='#a8552f'):
    """canal tiles: UV u along the eave, v up the slope."""
    s = nb.sep(nb.uv())
    u, v = s[0], s[1]
    p = nb.pos()
    col = nb.math(nb.math(u, 2 * PI / 0.16, 'MULTIPLY'), 0.0, 'SINE')
    tone = nb.mix(nb.maprange(nb.noise(p, 2.5, 3), 0.3, 0.7), sh(c, 0.82), sh(c, 1.12))
    c1 = nb.mix(nb.maprange(col, -1.0, 1.0), sh(c, 0.62), tone)
    row = nb.math(nb.math(v, 1 / 0.36, 'MULTIPLY'), 0.0, 'FRACT')
    c1 = nb.mix(nb.maprange(row, 0.9, 1.0, 0.0, 0.55), c1, '#3c2418')
    c1 = nb.mix(nb.maprange(nb.noise(p, 0.9, 4, 0.6), 0.55, 0.75, 0.0, 0.55), c1, '#5d5a4b')
    lich = nb.maprange(nb.noise(p, 12.0, 3), 0.68, 0.74, 0.0, 0.45)
    return nb.mix(lich, c1, '#cfc6ad')


def _glass(nb, curtain=0.5):
    p = nb.pos()
    up = nrm_up(nb)
    c = nb.mix(nb.maprange(nb.height(), 0.0, 9.0), '#262b31', '#3a434c')
    cur = nb.maprange(nb.noise(p, 0.55, 2), 0.5 - curtain * 0.2, 0.62 - curtain * 0.2, 0.0, 0.85)
    fold = nb.wave(p, 9.0, 1.0, 1.0, 'BANDS', 'X')
    ccol = nb.mix(nb.maprange(fold, 0.2, 0.8), '#a79f90', '#d8d0c0')
    c = nb.mix(cur, c, ccol)
    refl = nb.maprange(nb.noise(nb.math_v(p, (2.0, 2.0, 0.6), 'MULTIPLY'), 1.0, 3), 0.45, 0.7, 0.0, 0.35)
    return nb.mix(refl, c, '#8a96a1')


def _louver(nb, c):
    s = nb.sep(nb.uv())
    v = s[1]
    sl = nb.math(nb.math(v, 1 / 0.055, 'MULTIPLY'), 0.0, 'FRACT')
    col = nb.mix(nb.maprange(sl, 0.0, 0.75), sh(c, 1.12), sh(c, 0.72))
    col = nb.mix(nb.maprange(sl, 0.85, 1.0, 0.0, 0.8), col, sh(c, 0.42))
    p = nb.pos()
    return nb.mix(nb.maprange(nb.noise(p, 5.0, 4), 0.55, 0.8, 0.0, 0.4), col, mixh(c, '#8d8577', 0.6))


def _blind(nb, c):
    s = nb.sep(nb.uv())
    sl = nb.math(nb.math(s[1], 1 / 0.045, 'MULTIPLY'), 0.0, 'FRACT')
    col = nb.mix(nb.maprange(sl, 0.75, 0.95, 0.0, 0.7), c, sh(c, 0.6))
    return nb.mix(nb.maprange(nb.noise(nb.pos(), 3.0, 3), 0.5, 0.8, 0.0, 0.3), col, sh(c, 0.8))


def _garage(nb, c, period=0.12):
    s = nb.sep(nb.uv())
    sl = nb.math(nb.math(s[1], 1 / period, 'MULTIPLY'), 0.0, 'FRACT')
    col = nb.mix(nb.maprange(sl, 0.0, 0.12, 0.6, 0.0), c, sh(c, 0.7))
    col = nb.mix(nb.maprange(sl, 0.88, 1.0, 0.0, 0.5), col, sh(c, 1.15))
    p = nb.pos()
    col = nb.mix(nb.maprange(nb.height(), SY + 0.1, SY + 0.6, 0.35, 0.0), col, '#6b6255')
    return nb.mix(nb.maprange(nb.noise(nb.math_v(p, (5, 5, 0.4), 'MULTIPLY'), 1.0, 3), 0.55, 0.8, 0.0, 0.35), col,
                  sh(c, 0.75))


def _door_wood(nb, c):
    s = nb.sep(nb.uv())
    p = nb.pos()
    gr = nb.noise(nb.math_v(p, (30.0, 30.0, 1.5), 'MULTIPLY'), 1.0, 5, 0.6)
    col = nb.mix(nb.maprange(gr, 0.3, 0.7), sh(c, 0.8), sh(c, 1.15))
    pl = nb.math(nb.math(s[0], 1 / 0.12, 'MULTIPLY'), 0.0, 'FRACT')
    return nb.mix(nb.maprange(pl, 0.92, 1.0, 0.0, 0.6), col, sh(c, 0.45))


def _block(nb):
    """raw concrete block party wall (bloque visto), 50 x 25."""
    uv = nb.uv()
    p = nb.pos()
    c1 = nb.mix(nb.maprange(nb.noise(p, 1.0, 2), 0.3, 0.7), '#8c8a84', '#9d9a92')
    t = nb.brick(uv, c1, '#85827b', '#b5b1a7', scale=1.0, mortar_size=0.012, w=0.5, h=0.25, offset=0.5, bias=0.0)
    t = nb.mix(nb.maprange(nb.noise(p, 20.0, 4), 0.4, 0.8, 0.0, 0.35), t, '#5e5c57')
    ps = nb.math_v(p, (5.0, 5.0, 0.3), 'MULTIPLY')
    return nb.mix(nb.maprange(nb.noise(ps, 1.0, 3), 0.55, 0.75, 0.0, 0.5), t, '#4f4a42')


def _basalt(nb):
    """basalt masonry retaining wall (piedra seca / mamposteria)."""
    p = nb.pos()
    vo = nb.voronoi(nb.math_v(p, (1.0, 1.0, 1.6), 'MULTIPLY'), 3.2, 0.9, feature='DISTANCE_TO_EDGE')
    stone = nb.mix(nb.maprange(nb.voronoi(nb.math_v(p, (1.0, 1.0, 1.6), 'MULTIPLY'), 3.2, 0.9, out='Color',
                                          feature='F1'), 0.0, 1.0), '#3b3936', '#5d5a55')
    stone = nb.mix(nb.maprange(nb.noise(p, 14.0, 4), 0.4, 0.8, 0.0, 0.5), stone, '#77736c')
    return nb.mix(nb.maprange(vo, 0.035, 0.015), stone, '#9c968b')


def _canteria(nb):
    """dressed basalt (quoins, plinths, door surrounds)."""
    uv = nb.uv()
    p = nb.pos()
    t = nb.brick(uv, '#545250', '#615e5a', '#3e3c3a', scale=1.0, mortar_size=0.006, w=0.45, h=0.32, offset=0.5)
    t = nb.mix(nb.maprange(nb.noise(p, 30.0, 4), 0.4, 0.8, 0.0, 0.5), t, '#7a7671')
    return nb.mix(nb.maprange(nb.noise(p, 2.0, 3), 0.55, 0.75, 0.0, 0.35), t, '#3a3631')


def _roof_flat(nb, c, tiles=False):
    p = nb.pos()
    col = nb.mix(nb.maprange(nb.noise(p, 0.6, 3), 0.3, 0.7), sh(c, 0.88), sh(c, 1.08))
    if tiles:
        col = nb.brick(nb.uv(), col, sh(c, 0.92), '#9a8c7d', scale=1.0, mortar_size=0.006, w=0.28, h=0.14, offset=0.0,
                       bias=0.0)
    col = nb.mix(nb.maprange(nb.noise(p, 1.8, 4, 0.6), 0.55, 0.78, 0.0, 0.5), col, '#5e5850')
    return nb.mix(nb.maprange(nb.noise(p, 9.0, 3), 0.6, 0.75, 0.0, 0.3), col, sh(c, 0.7))


def _lawn(nb, c0='#4d6b2c', c1='#7e9a46', dry=0.3):
    p = nb.pos()
    c = nb.ramp(nb.noise(p, 0.9, 4, 0.6), [(0.0, c0), (1.0, c1)])
    c = nb.mix(nb.maprange(nb.noise(p, 25.0, 3), 0.3, 0.7, 0.0, 0.5), c, sh(c0, 0.75))
    return nb.mix(nb.maprange(nb.noise(p, 0.35, 3), 0.55, 0.7, 0.0, dry), c, '#a59660')


def _soil(nb, c='#74604b'):
    """garden soil: reddish-brown with drier light patches, darker damp spots and grit."""
    p = nb.pos()
    c1 = nb.mix(nb.maprange(nb.noise(p, 2.0, 4), 0.3, 0.7), sh(c, 0.8), sh(c, 1.12))
    c1 = nb.mix(nb.maprange(nb.noise(p, 0.45, 3), 0.55, 0.72, 0.0, 0.55), c1, '#9b8a6f')
    c1 = nb.mix(nb.maprange(nb.noise(p, 0.8, 3, 0.6), 0.62, 0.75, 0.0, 0.45), c1, sh(c, 0.62))
    return nb.mix(nb.maprange(nb.noise(p, 30.0, 3), 0.6, 0.7, 0.0, 0.5), c1, '#8d8170')


def _picon(nb):
    p = nb.pos()
    c = nb.mix(nb.maprange(nb.noise(p, 40.0, 3), 0.3, 0.7), '#221d1b', '#3d3532')
    return nb.mix(nb.maprange(nb.voronoi(p, 60.0, 1.0), 0.0, 0.3, 0.6, 0.0), c, '#5a4a43')


def _paving(nb, c, w=0.33, h=0.33, mortar='#9a8f80', off=0.0):
    p = nb.pos()
    c2 = nb.mix(nb.maprange(nb.noise(p, 0.8, 2), 0.3, 0.7), sh(c, 0.9), sh(c, 1.06))
    t = nb.brick(nb.uv(), c2, sh(c, 0.93), mortar, scale=1.0, mortar_size=0.006, w=w, h=h, offset=off, bias=0.0)
    t = nb.mix(nb.maprange(nb.noise(p, 1.2, 4, 0.6), 0.55, 0.75, 0.0, 0.45), t, sh(c, 0.62))
    return t


def _far_facade(nb, c, shop=False):
    """distant houses: render colour + painted window grid (storeys of 3 m, UV v from the house base)."""
    s = nb.sep(nb.uv())
    u, v = s[0], s[1]
    p = nb.pos()
    col = nb.mix(nb.maprange(nb.noise(p, 0.3, 3), 0.3, 0.7), sh(c, 0.92), sh(c, 1.04))
    col = nb.mix(nb.maprange(nb.noise(nb.math_v(p, (4, 4, 0.3), 'MULTIPLY'), 1.0, 3), 0.55, 0.75, 0.0, 0.3), col,
                 sh(c, 0.72))
    fv = nb.math(nb.math(v, 1 / 3.0, 'MULTIPLY'), 0.0, 'FRACT')
    fu = nb.math(nb.math(u, 1 / 3.1, 'MULTIPLY'), 0.0, 'FRACT')
    win = mul(nb, band(nb, fv, 0.32, 0.71, 0.006), band(nb, fu, 0.30, 0.68, 0.006))
    cell = nb.comb(nb.math(nb.math(u, 1 / 3.1, 'MULTIPLY'), 0.0, 'FLOOR'),
                   nb.math(nb.math(v, 1 / 3.0, 'MULTIPLY'), 0.0, 'FLOOR'), 0.0)
    wn = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    nb.set(wn.inputs['Vector'], cell)
    r = wn.outputs['Value']
    wc = nb.mix(nb.maprange(r, 0.55, 0.56), '#2d3237', '#4a3a2e')
    wc = nb.mix(nb.maprange(r, 0.8, 0.81), wc, '#d8d2c4')
    frame = mul(nb, band(nb, fv, 0.30, 0.73, 0.004), band(nb, fu, 0.28, 0.70, 0.004))
    col = nb.mix(frame, col, sh(c, 1.08))
    col = nb.mix(win, col, wc)
    # ground floor: doors / garage doors (period 4.6 m)
    gu = nb.math(nb.math(u, 1 / 4.6, 'MULTIPLY'), 0.0, 'FRACT')
    gd = mul(nb, band(nb, v, 0.05, 2.25, 0.01), band(nb, gu, 0.62, 0.92, 0.004))
    col = nb.mix(gd, col, '#bdb7ab' if not shop else '#7d8084')
    dirt = nb.maprange(v, 0.0, 0.7, 0.35, 0.0)
    return nb.mix(dirt, col, '#6a6254')


def make_nb_mats():
    mt = lambda key, name, **kw: M.__setitem__(key, material('ent_' + name, atlas='ext', **kw))
    mt('bloque', 'bloque', base=_block, rough=0.95)
    mt('basalto', 'basalto', base=_basalt, rough=0.95)
    mt('canteria', 'canteria', base=_canteria, rough=0.9)
    mt('zocalo', 'zocalo', base=lambda nb: _render(nb, '#8c877d', 0.05, 0.3, 0.2, 0.5), rough=0.9)
    mt('zocalo_os', 'zocalo_oscuro', base=lambda nb: _render(nb, '#5d5a55', 0.05, 0.3, 0.2, 0.4), rough=0.9)
    mt('alb', 'albardilla', base=lambda nb: _granite(nb, '#c9c4b8'), rough=0.85)
    mt('alb_w', 'albardilla_blanca', base=lambda nb: _render(nb, '#e2ddd2', 0.04, 0.5, 0.3, 0.0), rough=0.9)
    mt('teja', 'teja', base=_tiles, rough=0.8)
    mt('teja2', 'teja_vieja', base=lambda nb: _tiles(nb, '#9a5a3c'), rough=0.85)
    mt('azotea_g', 'azotea_gris', base=lambda nb: _roof_flat(nb, '#a19d95'), rough=0.9)
    mt('azotea_r', 'azotea_roja', base=lambda nb: _roof_flat(nb, '#8c4c3b'), rough=0.9)
    mt('azotea_t', 'azotea_rasilla', base=lambda nb: _roof_flat(nb, '#b5785a', True), rough=0.9)
    mt('azotea_b', 'azotea_blanca', base=lambda nb: _roof_flat(nb, '#c9c6be'), rough=0.9)
    mt('vidrio', 'vidrio', base=_glass, rough=0.1)
    mt('vidrio_luz', 'vidrio_luz', base=lambda nb: _glass(nb, 0.9), rough=0.2, emit='#ffc98f', emit_strength=2.2,
       emit_moods=('noche',))
    mt('vidrio_luz2', 'vidrio_luz_tarde', base=lambda nb: _glass(nb, 0.9), rough=0.2, emit='#ffd7a6',
       emit_strength=1.6, emit_moods=('tarde', 'noche'))
    mt('marco_b', 'marco_blanco', base=lambda nb: _plastic(nb, '#dedcd5', 0.15), rough=0.5)
    mt('marco_m', 'marco_marron', base=lambda nb: _plastic(nb, '#4f3829', 0.1), rough=0.5)
    mt('madera_v', 'madera_verde', base=lambda nb: _door_wood(nb, '#2e5a3e'), rough=0.6)
    mt('madera_m', 'madera_balcon', base=lambda nb: _door_wood(nb, '#4a2f1f'), rough=0.6)
    mt('contra_v', 'contraventana_verde', base=lambda nb: _louver(nb, '#2f5d40'), rough=0.6)
    mt('contra_b', 'contraventana_blanca', base=lambda nb: _louver(nb, '#e4e2db'), rough=0.6)
    mt('contra_m', 'contraventana_marron', base=lambda nb: _louver(nb, '#6a4429'), rough=0.6)
    mt('persiana', 'persiana', base=lambda nb: _blind(nb, '#cbbfa5'), rough=0.6)
    mt('persiana_b', 'persiana_blanca', base=lambda nb: _blind(nb, '#e3e0d8'), rough=0.6)
    mt('persiana_m', 'persiana_marron', base=lambda nb: _blind(nb, '#6d4c34'), rough=0.6)
    mt('puerta', 'puerta_madera', base=lambda nb: _door_wood(nb, '#5b3a23'), rough=0.6)
    mt('puerta_v', 'puerta_verde', base=lambda nb: _garage(nb, '#2f4f38', 0.5), rough=0.5)
    mt('puerta_n', 'puerta_negra', base=lambda nb: _garage(nb, '#262626', 0.5), rough=0.5)
    mt('garaje_b', 'garaje_blanco', base=lambda nb: _garage(nb, '#dcdad3', 0.12), rough=0.5)
    mt('garaje_m', 'garaje_marron', base=lambda nb: _garage(nb, '#6a4a32', 0.1), rough=0.5)
    mt('garaje_v', 'garaje_verde', base=lambda nb: _garage(nb, '#335a3d', 0.09), rough=0.5)
    mt('cierre', 'cierre_metalico', base=lambda nb: _garage(nb, '#8d9093', 0.07), rough=0.5)
    mt('dep_n', 'deposito_negro', base=lambda nb: _plastic(nb, '#202020', 0.3), rough=0.5)
    mt('dep_b', 'deposito_blanco', base=lambda nb: _plastic(nb, '#d7d4cb', 0.4), rough=0.5)
    mt('dep_a', 'deposito_azul', base=lambda nb: _plastic(nb, '#3a5a86', 0.3), rough=0.5)
    mt('solar', 'panel_solar', rough=0.3, base=lambda nb: nb.mix(
        nb.brick(nb.uv(), '#ffffff', '#ffffff', '#000000', scale=1.0, mortar_size=0.01, w=0.16, h=0.16, offset=0.0,
                 out='Factor'), '#1b2a45', '#7f8790'))
    mt('cesped', 'cesped_vecino', base=lambda nb: _lawn(nb, '#56702f', '#8d9a55', 0.45), rough=0.95)
    mt('cesped_seco', 'cesped_seco', base=lambda nb: _lawn(nb, '#6c7334', '#a69a5c', 0.6), rough=0.95)
    mt('tierra', 'tierra', base=_soil, rough=0.95)
    mt('picon', 'picon', base=_picon, rough=0.95)
    mt('barro', 'baldosa_barro', base=lambda nb: _paving(nb, '#b26a45', 0.33, 0.33, '#8a7562'), rough=0.85)
    mt('losa_g', 'baldosa_gris', base=lambda nb: _paving(nb, '#a9a499', 0.4, 0.4, '#7c776d'), rough=0.85)
    mt('adoquin', 'adoquin', base=lambda nb: _paving(nb, '#8f8a82', 0.2, 0.1, '#5f5b54', 0.5), rough=0.85)
    mt('hormigon', 'hormigon', base=lambda nb: _render(nb, '#9e9a90', 0.05, 0.5, 0.2, 0.3), rough=0.9)
    mt('plaza', 'plaza', base=lambda nb: nb.mix(dashes(nb, nb.sep(nb.uv())[0], 3.0, 0.1, 0.0, 0.01),
                                                _paving(nb, '#bab4a7', 0.5, 0.5, '#8e887c'), _canteria(nb)), rough=0.85)
    mt('banco', 'banco_madera', base=lambda nb: _door_wood(nb, '#7d5a3c'), rough=0.7)
    mt('lamp_porch', 'aplique_vecino', base='#f0e6d0', rough=0.4, emit='#ffcf8f', emit_strength=8.0,
       emit_moods=('tarde', 'noche'))


# =============================================================================================
# facade builder
# =============================================================================================
def facade(acc, F, L, yb, yt, ops, mat, plinth=None, trim=None, sw=0.10, det=2, corner=None):
    """grid facade with openings (cells inside an opening are skipped and get reveals + content).
    ops: dicts u0 u1 y0 y1 k (+ options). UV v = height above yb. corner=(mat, w): quoins."""
    ub = {0.0, L}
    vb = {yb, yt}
    if plinth:
        vb.add(plinth[1])
    if corner:
        ub |= {corner[1], L - corner[1]}
    for o in ops:
        ub |= {o['u0'], o['u1']}
        vb |= {o['y0'], o['y1']}
        if trim and o.get('trim', True):
            ub |= {o['u0'] - sw, o['u1'] + sw}
            vb |= {o['y1'] + sw}
            if o['k'] == 'win':
                vb.add(o['y0'] - sw * 0.6)
    U = _uniq(sorted(u for u in ub if -1e-6 <= u <= L + 1e-6))
    Y = _uniq(sorted(y for y in vb if yb - 1e-6 <= y <= yt + 1e-6))
    for i in range(len(U) - 1):
        for j in range(len(Y) - 1):
            uc, yc = (U[i] + U[i + 1]) / 2, (Y[j] + Y[j + 1]) / 2
            if any(o['u0'] < uc < o['u1'] and o['y0'] < yc < o['y1'] for o in ops):
                continue
            m = mat
            if plinth and yc < plinth[1]:
                m = plinth[0]
            if corner and (uc < corner[1] or uc > L - corner[1]):
                m = corner[0]
            if trim:
                for o in ops:
                    if not o.get('trim', True):
                        continue
                    lo = o['y0'] - sw * 0.6 if o['k'] == 'win' else o['y0']
                    if o['u0'] - sw < uc < o['u1'] + sw and lo < yc < o['y1'] + sw:
                        m = o.get('trim_mat', trim)
                        break
            acc.poly([F.p(U[i], Y[j]), F.p(U[i + 1], Y[j]), F.p(U[i + 1], Y[j + 1]), F.p(U[i], Y[j + 1])], m,
                     uvs=[(U[i], Y[j] - yb), (U[i + 1], Y[j] - yb), (U[i + 1], Y[j + 1] - yb), (U[i], Y[j + 1] - yb)],
                     n=F.n3())
    for o in ops:
        opening(acc, F, o, mat if not trim or not o.get('trim', True) else o.get('trim_mat', trim), yb, det)


def _uniq(a, eps=1e-4):
    out = []
    for v in a:
        if not out or v - out[-1] > eps:
            out.append(v)
    return out


def opening(acc, F, o, rmat, yb, det):
    u0, u1, y0, y1 = o['u0'], o['u1'], o['y0'], o['y1']
    k = o['k']
    d = o.get('dep', 0.16 if k != 'garage' else 0.12)
    n = F.n3()
    dd = F.d3()
    P = F.p
    acc.poly([P(u0, y0, 0), P(u0, y0, -d), P(u0, y1, -d), P(u0, y1, 0)], rmat, n=dd, v0=yb)
    acc.poly([P(u1, y0, -d), P(u1, y0, 0), P(u1, y1, 0), P(u1, y1, -d)], rmat, n=(-dd[0], 0, -dd[2]), v0=yb)
    acc.poly([P(u0, y1, 0), P(u1, y1, 0), P(u1, y1, -d), P(u0, y1, -d)], rmat, n=(0, -1, 0))
    if y0 > yb + 1e-3:
        acc.poly([P(u0, y0, 0), P(u0, y0, -d), P(u1, y0, -d), P(u1, y0, 0)], rmat, n=(0, 1, 0))
    back = [P(u0, y0, -d), P(u1, y0, -d), P(u1, y1, -d), P(u0, y1, -d)]
    buv = [(u0, y0 - yb), (u1, y0 - yb), (u1, y1 - yb), (u0, y1 - yb)]
    fr = M[o.get('frame', 'marco_b')]
    w, h = u1 - u0, y1 - y0
    if k in ('win', 'balc'):
        acc.poly(back, M[o.get('glass', 'vidrio')], uvs=buv, n=n)
        if det >= 2:
            fw = 0.05
            dz0, dz1 = -d + 0.002, -d + 0.05
            acc.obox(F, u0, u1, y0, y0 + fw, dz0, dz1, fr, skip=('-n', '-y'), v0=yb)
            acc.obox(F, u0, u1, y1 - fw, y1, dz0, dz1, fr, skip=('-n', '+y'), v0=yb)
            acc.obox(F, u0, u0 + fw, y0 + fw, y1 - fw, dz0, dz1, fr, skip=('-n', '-y', '+y', '-u'), v0=yb)
            acc.obox(F, u1 - fw, u1, y0 + fw, y1 - fw, dz0, dz1, fr, skip=('-n', '-y', '+y', '+u'), v0=yb)
            if w > 0.75:
                um = (u0 + u1) / 2
                acc.obox(F, um - 0.03, um + 0.03, y0 + fw, y1 - fw, dz0, dz1 - 0.005, fr, skip=('-n', '-y', '+y'),
                         v0=yb)
            if k == 'balc' or h > 1.6:
                yt_ = y0 + (0.9 if k == 'balc' else h * 0.72)
                acc.obox(F, u0 + fw, u1 - fw, yt_ - 0.02, yt_ + 0.02, dz0, dz1 - 0.01, fr, skip=('-n',), v0=yb)
        if o.get('blind'):
            f = o['blind']
            yl = y1 - f * h
            acc.poly([P(u0, yl, -0.07), P(u1, yl, -0.07), P(u1, y1, -0.07), P(u0, y1, -0.07)],
                     M[o.get('blind_mat', 'persiana')], uvs=[(u0, yl), (u1, yl), (u1, y1), (u0, y1)], n=n)
            acc.poly([P(u0, yl, -0.07), P(u0, yl, -0.085), P(u1, yl, -0.085), P(u1, yl, -0.07)],
                     M[o.get('blind_mat', 'persiana')], n=(0, -1, 0))
        if k == 'win' and det >= 1:
            acc.obox(F, u0 - 0.05, u1 + 0.05, y0 - 0.04, y0 + 0.015, -0.03, 0.05, M[o.get('sill', 'alb')],
                     skip=('-n',), v0=yb)
        if o.get('shut') and det >= 2:
            sm = M[o['shut']]
            sw_ = w / 2
            for (a, b, dr) in ((u0 - sw_ - 0.03, u0 - 0.03, 1), (u1 + 0.03, u1 + sw_ + 0.03, -1)):
                acc.obox(F, a, b, y0 + 0.005, y1 - 0.005, 0.012, 0.04, sm, skip=('-n',), v0=y0)
        if o.get('reja') and det >= 2:
            ir = M['hierro']
            nb_ = max(3, int(w / 0.12))
            for i in range(nb_ + 1):
                uu = u0 + 0.04 + (w - 0.08) * i / nb_
                acc.obox(F, uu - 0.008, uu + 0.008, y0 + 0.01, y1 - 0.01, -0.035, -0.019, ir, skip=('-n', '-y', '+y'),
                         v0=yb)
            for yy in (y0 + 0.12, y1 - 0.12):
                acc.obox(F, u0 + 0.01, u1 - 0.01, yy - 0.015, yy + 0.015, -0.04, -0.02, ir, skip=('-n',), v0=yb)
        if k == 'balc' and o.get('bal'):
            balcony(acc, F, o, yb, det)
    elif k == 'door':
        acc.poly(back, M[o.get('door', 'puerta')], uvs=buv, n=n)
        if det >= 2:
            fw = 0.06
            acc.obox(F, u0, u0 + fw, y0, y1, -d, -d + 0.05, fr if o.get('frame') else M['marco_m'],
                     skip=('-n', '-y', '-u'), v0=yb)
            acc.obox(F, u1 - fw, u1, y0, y1, -d, -d + 0.05, fr if o.get('frame') else M['marco_m'],
                     skip=('-n', '-y', '+u'), v0=yb)
            acc.obox(F, u0 + fw, u1 - fw, y1 - fw, y1, -d, -d + 0.05, fr if o.get('frame') else M['marco_m'],
                     skip=('-n', '+y'), v0=yb)
            # handle
            hu = u1 - 0.14 if not o.get('left') else u0 + 0.14
            acc.obox(F, hu - 0.06, hu + 0.06, y0 + 1.0, y0 + 1.03, -d + 0.02, -d + 0.06, M['galv'], skip=('-n',),
                     v0=yb)
        for (i, (sy0, sy1, sd)) in enumerate(o.get('steps', [])):
            acc.obox(F, u0 - 0.15, u1 + 0.15, sy0, sy1, -0.02, sd, M[o.get('step_mat', 'alb')], skip=('-n', '-y'),
                     v0=sy0)
        if o.get('lamp') and det >= 2:
            lu = u1 + 0.25
            acc.obox(F, lu - 0.07, lu + 0.07, y1 + 0.1, y1 + 0.32, 0.0, 0.12, M['hierro'], skip=('-n',), v0=yb)
            acc.obox(F, lu - 0.05, lu + 0.05, y1 + 0.12, y1 + 0.28, 0.12, 0.125, M['lamp_porch'], skip=('-n',), v0=yb)
            p = F.p(lu, y1 + 0.2, 0.2)
            lib.add_glow(p[0], p[1], p[2], '#ffc98a', 0.45, ('tarde', 'noche'))
    elif k in ('garage', 'shop'):
        acc.poly(back, M[o.get('door', 'garaje_b' if k == 'garage' else 'cierre')], uvs=buv, n=n)
        if k == 'shop':
            acc.obox(F, u0, u1, y1 - 0.38, y1, -d, -d + 0.22, M[o.get('door', 'cierre')], skip=('-n', '+y'), v0=yb)


def balcony(acc, F, o, yb, det):
    b = o['bal']
    u0, u1 = o['u0'] - b.get('ext', 0.4), o['u1'] + b.get('ext', 0.4)
    y0 = o['y0']
    dep = b.get('dep', 0.85)
    slab = M[b.get('slab', 'alb_w')]
    acc.obox(F, u0, u1, y0 - 0.14, y0 + 0.02, 0.0, dep, slab, skip=('-n',), v0=y0 - 0.14)
    kind = b.get('kind', 'iron')
    rh = 1.0
    if kind == 'solid':
        sm = M[b.get('mat', 'rev_blanco')] if b.get('mat') in M else rev(b.get('mat', 'blanco'))
        acc.obox(F, u0, u1, y0 + 0.02, y0 + rh, dep - 0.12, dep, sm, skip=('-y',), v0=y0)
        for (a, c) in ((u0, u0 + 0.12), (u1 - 0.12, u1)):
            acc.obox(F, a, c, y0 + 0.02, y0 + rh, 0.0, dep - 0.12, sm, skip=('-y', '-n', '+n'), v0=y0)
        return
    im = M['hierro'] if kind == 'iron' else M['madera_m']
    t = 0.018 if kind == 'iron' else 0.05
    # top + bottom rails
    for (a, c, ua, ub, da, db) in ((y0 + rh - 0.04, y0 + rh, u0, u1, dep - 0.06, dep - 0.02),
                                   (y0 + 0.1, y0 + 0.13, u0, u1, dep - 0.055, dep - 0.025)):
        acc.obox(F, ua, ub, a, c, da, db, im, skip=(), v0=y0)
        acc.obox(F, u0 - 0.0, u0 + 0.04, a, c, 0.0, dep - 0.06, im, skip=('-n',), v0=y0)
        acc.obox(F, u1 - 0.04, u1, a, c, 0.0, dep - 0.06, im, skip=('-n',), v0=y0)
    if det >= 2:
        sp = 0.12 if kind == 'iron' else 0.16
        nbb = int((u1 - u0) / sp)
        for i in range(nbb + 1):
            uu = u0 + 0.03 + (u1 - u0 - 0.06) * i / nbb
            acc.obox(F, uu - t / 2, uu + t / 2, y0 + 0.02, y0 + rh - 0.04, dep - 0.05 - t / 2, dep - 0.05 + t / 2, im,
                     skip=('-y', '+y'), v0=y0)
        ns = max(1, int(dep / sp))
        for uu in (u0 + 0.02, u1 - 0.02):
            for i in range(1, ns):
                dd_ = dep * i / ns
                acc.obox(F, uu - t / 2, uu + t / 2, y0 + 0.02, y0 + rh - 0.04, dd_ - t / 2, dd_ + t / 2, im,
                         skip=('-y', '+y'), v0=y0)
    if kind == 'wood':
        # Canarian balcony: posts, top beam and a small tile roof
        for uu in (u0 + 0.05, (u0 + u1) / 2, u1 - 0.05):
            acc.obox(F, uu - 0.05, uu + 0.05, y0 + 0.02, y0 + 2.35, dep - 0.1, dep, im, skip=('-y',), v0=y0)
        acc.obox(F, u0, u1, y0 + 2.35, y0 + 2.47, 0.0, dep + 0.02, im, skip=('-n',), v0=y0)
        p0, p1 = y0 + 2.75, y0 + 2.47
        acc.poly([F.p(u0 - 0.1, p1, dep + 0.2), F.p(u1 + 0.1, p1, dep + 0.2), F.p(u1 + 0.1, p0, 0.0),
                  F.p(u0 - 0.1, p0, 0.0)], M['teja2'],
                 uvs=[(u0, 0.0), (u1, 0.0), (u1, 0.85), (u0, 0.85)], n=(F.nx * 0.5, 1.0, F.nz * 0.5))
        acc.poly([F.p(u0 - 0.1, p1, dep + 0.2), F.p(u1 + 0.1, p1, dep + 0.2), F.p(u1 + 0.1, p1 - 0.0, 0.0),
                  F.p(u0 - 0.1, p1, 0.0)], im, n=(0, -1, 0))


# =============================================================================================
# houses
# =============================================================================================
WIN_SILL, WIN_HEAD = 0.95, 2.15


def mk_ops(spec, yf, fl):
    """spec items: (u0, u1, floor, kind, {opts}) -> facade op dicts with absolute heights."""
    out = []
    lv = [yf]
    for h in fl:
        lv.append(lv[-1] + h)
    for it in spec:
        u0, u1, f, k = it[:4]
        o = dict(it[4]) if len(it) > 4 else {}
        fy = lv[f]
        if k == 'win':
            y0, y1 = fy + o.pop('sill', WIN_SILL), fy + o.pop('head', WIN_HEAD)
        elif k == 'garage':
            y0, y1 = fy + o.pop('base', 0.0), fy + o.pop('head', 2.35)
        elif k == 'shop':
            y0, y1 = fy, fy + o.pop('head', 2.6)
        else:
            y0, y1 = fy + o.pop('base', 0.0), fy + o.pop('head', 2.2)
        o.update(u0=u0, u1=u1, y0=y0, y1=y1, k=k)
        out.append(o)
    return out


def house(acc, H, det=2):
    x0, x1, z0, z1 = H['box']
    yf = H['yf']
    fl = H['fl']
    ytop = yf + sum(fl)
    roof = H.get('roof', 'flat')
    par = H.get('par', 0.7) if roof == 'flat' else 0.0
    yt = ytop + par
    mat = H['mat'] if not isinstance(H['mat'], str) else rev(H['mat'])
    yb = H.get('yb', yf - 0.05)
    for side in 'SNEW':
        if side in H.get('skip', ''):
            continue
        F, L = frame_side(x0, z0, x1, z1, side)
        sm = H.get('smat', {}).get(side, mat)
        if isinstance(sm, str):
            sm = M[sm] if sm in M else rev(sm)
        ops = mk_ops(H.get('ops', {}).get(side, []), yf, fl)
        ybs = H.get('ybs', {}).get(side, yb)
        trim = H.get('trim')
        if isinstance(trim, str):
            trim = M[trim] if trim in M else rev(trim)
        pl = H.get('plinth')
        plinth = (M[pl[0]], pl[1]) if pl else None
        corner = (M['canteria'], 0.42) if H.get('quoins') else None
        facade(acc, F, L, ybs, yt, ops, sm, plinth=plinth, trim=trim if sm is mat else None, det=det, corner=corner)
    rm = M[H.get('rmat', 'azotea_g')]
    if roof == 'flat':
        pt = 0.16
        a0, a1, b0, b1 = x0 + pt, x1 - pt, z0 + pt, z1 - pt
        acc.poly([(a0, ytop, b1), (a1, ytop, b1), (a1, ytop, b0), (a0, ytop, b0)], rm, n=(0, 1, 0))
        if par > 0.05:
            for (pa, pb, nn) in ((((a0, b1), (a1, b1)), None, (0, 0, -1)), (((a1, b0), (a0, b0)), None, (0, 0, 1)),
                                 (((a1, b1), (a1, b0)), None, (-1, 0, 0)), (((a0, b0), (a0, b1)), None, (1, 0, 0))):
                (pa_, pb_) = pa
                acc.poly([(pa_[0], ytop, pa_[1]), (pb_[0], ytop, pb_[1]), (pb_[0], yt, pb_[1]), (pa_[0], yt, pa_[1])],
                         mat, n=nn, v0=ytop)
            cop = M[H.get('cop', 'alb')]
            al = H.get('alero', '')
            o = 0.03
            for side in 'SNEW':
                if side in al:
                    continue
                if side == 'S':
                    acc.box(x0 - o, x1 + o, yt, yt + 0.05, b1 - 0.01, z1 + o, cop)
                elif side == 'N':
                    acc.box(x0 - o, x1 + o, yt, yt + 0.05, z0 - o, b0 + 0.01, cop)
                elif side == 'E':
                    acc.box(a1 - 0.01, x1 + o, yt, yt + 0.05, b0 + 0.01, b1 - 0.01, cop, skip=('-y', '+z', '-z'))
                else:
                    acc.box(x0 - o, a0 + 0.01, yt, yt + 0.05, b0 + 0.01, b1 - 0.01, cop, skip=('-y', '+z', '-z'))
            for side in al:
                alero(acc, x0, x1, z0, z1, yt, side, mat, al)
    elif roof == 'hip':
        hip_roof(acc, x0, x1, z0, z1, ytop, H.get('ov', 0.4), H.get('pitch', 0.5), M[H.get('rmat', 'teja')], mat)
    for t in H.get('tanks', []):
        tank(acc, t[0], ytop, t[1], *(t[2:] if len(t) > 2 else ()))
    for s_ in H.get('solar', []):
        solar(acc, s_[0], ytop, s_[1], *(s_[2:]))
    for a in H.get('antenna', []):
        antenna(acc, a[0], yt, a[1])
    for (px, pz) in H.get('pipes', []):
        acc.tube([(px, yt - 0.1, pz), (px, yb + 0.05, pz)], 0.045, M['galv'] if det < 2 else M['tubo'], n=6)
    if H.get('room'):
        R = dict(H['room'])
        R.setdefault('mat', H['mat'])
        R.setdefault('yf', ytop)
        R.setdefault('yb', ytop - 0.02)
        house(acc, R, det)


ALERO_ACC = {}   # parent accumulator name -> own accumulator for the tile eaves (denser atlas), set in build()


def _half_cyl(acc, pa, pb, X, Y, ra, rb, nseg, conc, mat, uu, va, vb, th=0.014, lip=True, under=None):
    """one canal tile as geometry: half-cylinder from axis point pa (upper end) to pb (lower end).
    X lateral, Y 'up' (unit Vectors, normal to the axis). conc: canal (opens up, its top face drawn),
    else cover (convex). uu: constant UV u (tile tone, see _tiles); v runs va -> vb. lip: rounded end
    at pb. under: fraction t0 -> also the convex underside of a canal from t0 to pb (overhang)."""
    sg = -1.0 if conc else 1.0
    cs = [(math.cos(PI * j / nseg), sg * math.sin(PI * j / nseg)) for j in range(nseg + 1)]

    def ring(c, r):
        return [c + X * (cx * r) + Y * (cy * r) for (cx, cy) in cs]

    A, B = ring(pa, ra), ring(pb, rb)
    ax = (pb - pa).normalized()
    for j in range(nseg):
        am = PI * (j + 0.5) / nseg
        rd = X * math.cos(am) + Y * (sg * math.sin(am))
        acc.poly([tuple(A[j]), tuple(A[j + 1]), tuple(B[j + 1]), tuple(B[j])], mat,
                 uvs=[(uu, va), (uu, va), (uu, vb), (uu, vb)], n=tuple(-rd if conc else rd))
    if lip:
        B2 = ring(pb, rb + th if conc else rb - th)
        for j in range(nseg):
            acc.poly([tuple(B[j]), tuple(B[j + 1]), tuple(B2[j + 1]), tuple(B2[j])], mat,
                     uvs=[(uu, vb)] * 4, n=tuple(ax))
    if conc and under is not None:
        pm = pa + (pb - pa) * under
        rm = ra + (rb - ra) * under + th
        U0, U1 = ring(pm, rm), ring(pb, rb + th)
        for j in range(nseg):
            am = PI * (j + 0.5) / nseg
            rd = X * math.cos(am) + Y * (sg * math.sin(am))
            acc.poly([tuple(U0[j]), tuple(U0[j + 1]), tuple(U1[j + 1]), tuple(U1[j])], mat,
                     uvs=[(uu, vb)] * 4, n=tuple(rd))


def alero(acc, x0, x1, z0, z1, yt, side, mat, al=''):
    """terracotta canal-tile eave on top of a parapet (photo 01: neighbour wall with tiles). Tiles are real
    geometry (canals + covers, like m_casa.build_tejadillo()) on a mortar bed; an end shared with another
    eave side of the same house is mitred (hip) and gets a ridge tile."""
    acc = ALERO_ACC.get(acc.name, acc)
    hi = acc.dens >= 0.5
    F, L = frame_side(x0, z0, x1, z1, side)
    corners = {'S': ('SW', 'SE'), 'N': ('NE', 'NW'), 'E': ('SE', 'NE'), 'W': ('NW', 'SW')}
    hips = tuple(any(c in corners[o] for o in al if o != side) for c in corners[side])
    yi, yo = yt + 0.20, yt - 0.02          # bed: inner (top) and outer (eave) edge
    di, do = -0.16, 0.36
    tm = M['teja2']

    def ua(d):
        return -d if hips[0] else -0.06

    def ub(d):
        return L + d if hips[1] else L + 0.06
    # mortar bed (dark tile tone: it only shows as the gaps under the covers)
    acc.poly([F.p(ua(do), yo, do), F.p(ub(do), yo, do), F.p(ub(di), yi, di), F.p(ua(di), yi, di)], tm,
             uvs=[(0.12, 0.1)] * 4, n=(F.nx * 0.4, 1.0, F.nz * 0.4))
    acc.poly([F.p(ua(do), yo, do), F.p(ua(do), yo - 0.07, do), F.p(ub(do), yo - 0.07, do), F.p(ub(do), yo, do)],
             mat, n=F.n3())
    acc.poly([F.p(ua(do), yo - 0.07, do), F.p(ua(0.0), yt - 0.05, 0.0), F.p(ub(0.0), yt - 0.05, 0.0),
              F.p(ub(do), yo - 0.07, do)], mat, n=(F.nx * 0.2, -1.0, F.nz * 0.2))
    for (u, s, h) in ((-0.06, -1, hips[0]), (L + 0.06, 1, hips[1])):
        if not h:
            acc.poly([F.p(u, yt - 0.05, 0.0), F.p(u, yo - 0.07, do), F.p(u, yo, do), F.p(u, yi, di), F.p(u, yt, di)],
                     mat, n=(F.dx * s, 0, F.dz * s))
    # inner face (towards the roof terrace) between the parapet top and the bed
    acc.poly([F.p(ua(di), yt, di), F.p(ub(di), yt, di), F.p(ub(di), yi, di), F.p(ua(di), yi, di)], mat,
             n=(-F.nx, 0.0, -F.nz), v0=yt - 0.6)
    # --- tiles: slope coordinates s (down the bed from its inner edge) and h (above the bed)
    Ls = math.hypot(do - di, yo - yi)
    sd, sy = (do - di) / Ls, (yo - yi) / Ls
    nd, ny = -sy, sd
    Xv = Vector((F.dx, 0.0, F.dz))
    Yv = Vector((F.nx * nd, ny, F.nz * nd))

    def T(u, s, h):
        return Vector(F.p(u, yi + s * sy + h * ny, di + s * sd + h * nd))
    rc, rv, P = 0.085, 0.072, 0.23
    nseg = 5 if hi else 4
    ov = 0.07                               # tiles overhang the bed
    send = Ls + ov
    rows = [(0.02, 0.40, 0.016), (send - 0.38, send, 0.0)] if hi else [(0.02, send, 0.0)]
    u0 = -(do + ov) if hips[0] else -0.06 + rc + 0.01
    u1 = L + do + ov if hips[1] else L + 0.06 - rc - 0.01
    k = int((u1 - u0) / P)
    c0 = u0 + ((u1 - u0) - k * P) / 2
    salt = {'S': 1, 'N': 2, 'E': 3, 'W': 4}[side]
    for r, (sa, sb, lift) in enumerate(rows):
        low = r == len(rows) - 1
        for i in range(k + 1):
            for conc in (True, False):
                uc = c0 + i * P + (0.0 if conc else P / 2)
                if not conc and uc > u1 - 0.02:
                    continue
                s0 = sa
                if hips[0]:
                    s0 = max(s0, (-uc + 0.02 - di) / sd)
                if hips[1]:
                    s0 = max(s0, (uc - L + 0.02 - di) / sd)
                if s0 > sb - 0.08:
                    continue
                rad = rc if conc else rv
                tq = (s0 - sa) / (sb - sa)
                ra = rad * ((1.0 - 0.12 * tq) if conc else (0.88 + 0.12 * tq))
                rb = rad * (0.88 if conc else 1.0)
                hc = rc + lift
                jit = ((i * 7919 + r * 104729 + salt * 31 + (0 if conc else 17)) % 23) / 22.0
                uu = 0.04 + 0.03 * (2 * jit - 1) - (0.012 if not conc else 0.0)
                vb = 0.30 * (sb - s0) / (sb - sa)
                under = max(0.0, (Ls - 0.02 - s0) / (sb - s0)) if (conc and low and hi) else None
                _half_cyl(acc, T(uc, s0, hc), T(uc, sb, hc + (rb - ra if conc else 0.0)), Xv, Yv, ra, rb, nseg,
                          conc, tm, uu, 0.0, vb, lip=(not conc) or (low and hi), under=under)
    # ridge tile over a mitred (hip) corner, drawn once per corner (at the end hip of the side)
    if hips[1]:
        def R(s, h):
            d = di + s * sd + h * nd
            return Vector(F.p(L + d, yi + s * sy + h * ny, d))
        pa, pb = R(0.0, rc + 0.02), R(send, rc + 0.02)
        ax = (pb - pa).normalized()
        Xr = ax.cross(Vector((0, 1, 0))).normalized()
        Yr = Xr.cross(ax).normalized()
        if Yr.y < 0:
            Yr = -Yr
        _half_cyl(acc, pa, pb, Xr, Yr, rv * 1.15, rv * 1.15, nseg, False, tm, 0.03, 0.0, 0.3)


def hip_roof(acc, x0, x1, z0, z1, ye, ov, pitch, tm, wall):
    a0, a1, b0, b1 = x0 - ov, x1 + ov, z0 - ov, z1 + ov
    w, d = a1 - a0, b1 - b0
    if w >= d:
        h = d / 2
        r0, r1 = (a0 + h, (b0 + b1) / 2), (a1 - h, (b0 + b1) / 2)
    else:
        h = w / 2
        r0, r1 = ((a0 + a1) / 2, b0 + h), ((a0 + a1) / 2, b1 - h)
    yr = ye + h * pitch
    sl = math.sqrt(1 + pitch * pitch)
    E = {'S': ((a0, b1), (a1, b1)), 'N': ((a1, b0), (a0, b0)), 'E': ((a1, b1), (a1, b0)), 'W': ((a0, b0), (a0, b1))}

    def face(e, top):
        (p0, p1) = E[e]
        ex, ez = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(ex, ez)
        ex, ez = ex / L, ez / L
        pts = [(p0[0], ye, p0[1]), (p1[0], ye, p1[1])] + [(t[0], yr, t[1]) for t in top]
        uvs = []
        for (x, y, z) in pts:
            u = (x - p0[0]) * ex + (z - p0[1]) * ez
            dist = abs((x - p0[0]) * (-ez) + (z - p0[1]) * ex)
            uvs.append((u, dist * sl))
        nn = (-ez, 1.0 / max(pitch, 0.1), ex)
        acc.poly(pts, tm, uvs=uvs, n=(nn[0], 1.0, nn[2]))
    if w >= d:
        face('S', [r1, r0])
        face('N', [r0, r1])
        face('E', [r1])
        face('W', [r0])
    else:
        face('S', [r1])
        face('N', [r0])
        face('E', [r0, r1])
        face('W', [r1, r0])
    # soffit + fascia
    for (p, q, nn) in (((a0, b1), (a1, b1), (0, 0, 1)), ((a1, b0), (a0, b0), (0, 0, -1)),
                       ((a1, b1), (a1, b0), (1, 0, 0)), ((a0, b0), (a0, b1), (-1, 0, 0))):
        acc.poly([(p[0], ye - 0.12, p[1]), (q[0], ye - 0.12, q[1]), (q[0], ye, q[1]), (p[0], ye, p[1])], M['alb_w'],
                 n=nn)
    ys = ye - 0.12
    for q in (((a0, b1), (a1, b1), (x1, z1), (x0, z1)), ((a1, b0), (a0, b0), (x0, z0), (x1, z0)),
              ((a1, b1), (a1, b0), (x1, z0), (x1, z1)), ((a0, b0), (a0, b1), (x0, z1), (x0, z0))):
        acc.poly([(p[0], ys, p[1]) for p in q], wall, n=(0, -1, 0))


def tank(acc, x, y, z, r=0.55, h=1.15, mat='dep_n'):
    m = M[mat]
    acc.box(x - r * 0.8, x + r * 0.8, y, y + 0.12, z - 0.1, z + 0.1, M['bloque'], skip=('-y',))
    acc.box(x - 0.1, x + 0.1, y, y + 0.12, z - r * 0.8, z + r * 0.8, M['bloque'], skip=('-y',))
    acc.lathe([(r - 0.03, 0.0), (r, 0.06), (r, h - 0.08), (r * 0.8, h), (r * 0.38, h + 0.04), (r * 0.36, h + 0.1),
               (0.0, h + 0.1)], m, (x, y + 0.12, z), axis='y', n=14)


def solar(acc, x, y, z, w=2.0, kind='termo', ry=0.0):
    """south-facing tilted panel (+ horizontal tank for thermal)."""
    c, s = math.cos(ry), math.sin(ry)
    T = lambda px, py, pz: (x + px * c + pz * s, y + py, z - px * s + pz * c)
    d, tilt = 1.05, 0.55
    hb, ht = 0.25, 0.25 + d * math.sin(tilt)
    zf, zb = 0.5, 0.5 - d * math.cos(tilt)
    acc.poly([T(-w / 2, hb, zf), T(w / 2, hb, zf), T(w / 2, ht, zb), T(-w / 2, ht, zb)], M['solar'],
             uvs=[(-w / 2, 0), (w / 2, 0), (w / 2, d), (-w / 2, d)], n=(s * 0, 1.0, c * 0.8))
    acc.poly([T(-w / 2, hb - 0.04, zf), T(-w / 2, hb, zf), T(w / 2, hb, zf), T(w / 2, hb - 0.04, zf)], M['galv'],
             n=(s, 0, c))
    for px in (-w / 2 + 0.05, w / 2 - 0.05):
        acc.tube([T(px, 0.0, zf), T(px, hb, zf)], 0.02, M['galv'], n=4)
        acc.tube([T(px, 0.0, zb), T(px, ht, zb)], 0.02, M['galv'], n=4)
    if kind == 'termo':
        acc.lathe([(0.0, -w / 2), (0.24, -w / 2 + 0.02), (0.25, -w / 2 + 0.05), (0.25, w / 2 - 0.05),
                   (0.24, w / 2 - 0.02), (0.0, w / 2)], M['dep_b'], (x, y + ht + 0.2, z + zb - 0.1), axis='x', n=12)


def antenna(acc, x, y, z):
    acc.tube([(x, y - 0.3, z), (x, y + 2.2, z)], 0.02, M['galv'], n=5)
    for (h, L) in ((1.6, 0.9), (1.9, 0.7), (2.15, 0.5)):
        acc.tube([(x - L / 2, y + h, z), (x + L / 2, y + h, z)], 0.008, M['galv'], n=4)
    acc.lathe([(0.0, 0.0), (0.28, 0.07), (0.3, 0.09)], M['dep_b'], (x + 0.35, y + 0.9, z + 0.05), axis='z', n=12)


def wall(acc, x0, z0, x1, z1, yb, yt, mat, cop='alb', ends=(True, True), cap=True):
    """garden wall: axis-aligned box from (x0, z0) to (x1, z1) with a coping."""
    along_x = (x1 - x0) >= (z1 - z0)
    skip = ['-y']
    if along_x:
        if not ends[0]:
            skip.append('-x')
        if not ends[1]:
            skip.append('+x')
    else:
        if not ends[0]:
            skip.append('-z')
        if not ends[1]:
            skip.append('+z')
    acc.box(x0, x1, yb, yt, z0, z1, mat, skip=tuple(skip) + (('+y',) if cap else ()), v0=yb)
    if cap:
        o = 0.025
        acc.box(x0 - (o if along_x is False or ends[0] else 0), x1 + (o if along_x is False or ends[1] else 0),
                yt, yt + 0.05, z0 - (o if along_x or ends[0] else 0), z1 + (o if along_x or ends[1] else 0), M[cop],
                skip=('-y',))


def fence(acc, x0, x1, z, yb, ywall, ytop, mat, posts=2.2, det=2, gate=None, side=1):
    """front fence along x at z (wall face at z): masonry base to ywall + iron railing to ytop with
    pillars every `posts` m. gate=(xa, xb): opening with a sheet+bar iron gate."""
    t = 0.24
    za, zb = z - t, z
    segs = [(x0, x1)]
    if gate:
        segs = [(x0, gate[0] - 0.15), (gate[1] + 0.15, x1)]
    for (a, b) in segs:
        if b - a < 0.05:
            continue
        acc.box(a, b, yb, ywall, za, zb, mat, skip=('-y', '+y'), v0=yb)
        acc.box(a - 0.02, b + 0.02, ywall, ywall + 0.05, za - 0.025, zb + 0.025, M['alb'], skip=('-y',))
        n = max(1, int(round((b - a) / posts)))
        px = [a + (b - a) * i / n for i in range(n + 1)]
        for xx in px:
            acc.box(xx - 0.15, xx + 0.15, yb, ytop, za - 0.03, zb + 0.03, mat, skip=('-y', '+y'), v0=yb)
            acc.box(xx - 0.17, xx + 0.17, ytop, ytop + 0.06, za - 0.05, zb + 0.05, M['alb'], skip=('-y',))
        ir = M['hierro']
        for i in range(n):
            ra, rb = px[i] + 0.15, px[i + 1] - 0.15
            zc = (za + zb) / 2
            acc.box(ra, rb, ytop - 0.1, ytop - 0.06, zc - 0.02, zc + 0.02, ir, skip=())
            acc.box(ra, rb, ywall + 0.12, ywall + 0.15, zc - 0.015, zc + 0.015, ir, skip=())
            if det >= 2:
                nb_ = int((rb - ra) / 0.11)
                for k in range(1, nb_):
                    xx = ra + (rb - ra) * k / nb_
                    acc.box(xx - 0.008, xx + 0.008, ywall + 0.05, ytop - 0.06, zc - 0.008, zc + 0.008, ir,
                            skip=('-y', '+y'))
    if gate:
        a, b = gate
        for xx in (a - 0.15, b + 0.15):
            acc.box(xx - 0.15, xx + 0.15, yb, ytop + 0.1, za - 0.03, zb + 0.03, mat, skip=('-y', '+y'), v0=yb)
            acc.box(xx - 0.17, xx + 0.17, ytop + 0.1, ytop + 0.16, za - 0.05, zb + 0.05, M['alb'], skip=('-y',))
        zc = (za + zb) / 2
        acc.box(a, b, SWY, SWY + 1.1, zc - 0.015, zc + 0.015, M['puerta_n'], skip=('-y',))
        acc.box(a, b, SWY + 1.1, ytop, zc - 0.012, zc + 0.012, M['hierro'], skip=('-y',),
                mats={'+z': M['hierro'], '-z': M['hierro']})


def ground(acc, x0, z0, x1, z1, y, mat, holes=()):
    xs = {x0, x1}
    zs = {z0, z1}
    for (a, b, c, d) in holes:
        xs |= {min(max(a, x0), x1), min(max(c, x0), x1)}
        zs |= {min(max(b, z0), z1), min(max(d, z0), z1)}
    X = _uniq(sorted(xs))
    Z = _uniq(sorted(zs))
    for i in range(len(X) - 1):
        for j in range(len(Z) - 1):
            xc, zc = (X[i] + X[i + 1]) / 2, (Z[j] + Z[j + 1]) / 2
            if any(a < xc < c and b < zc < d for (a, b, c, d) in holes):
                continue
            acc.poly([(X[i], y, Z[j + 1]), (X[i + 1], y, Z[j + 1]), (X[i + 1], y, Z[j]), (X[i], y, Z[j])], mat,
                     n=(0, 1, 0))


GARDENS = []
CLIMB = []
# =============================================================================================
# near neighbours (Tier A: detailed) - our block and the block across
# =============================================================================================
def garden(acc, x0, z0, x1, z1, y, mat, note=True, holes=()):
    ground(acc, x0, z0, x1, z1, y, M[mat], holes)
    if note and mat in ('cesped', 'cesped_seco', 'tierra', 'picon') and min(x1 - x0, z1 - z0) >= 1.4:
        GARDENS.append([round(x0, 2), round(z0, 2), round(x1, 2), round(z1, 2), round(y, 3)])


def nb_east1(A, D):
    """E1: cream single-storey house + white attic, against our east wall (photo 01: wall with tile
    eave and a downpipe seen from the gate), front yard with car gate (vado) and pedestrian gate."""
    yg = 0.25
    H = dict(box=(6.78, 15.8, 4.0, 15.0), yf=0.45, yb=yg - 0.05, fl=[3.0], mat='crema', par=0.55,
             alero='WS', rmat='azotea_r', plinth=('zocalo', yg + 0.45), trim='blanco',
             ops={'S': [(1.0, 2.2, 0, 'win', dict(blind=0.35, blind_mat='persiana_m', frame='marco_m')),
                        (2.8, 4.0, 0, 'win', dict(blind=0.5, blind_mat='persiana_m', frame='marco_m')),
                        (5.05, 6.05, 0, 'door', dict(steps=[(yg, yg + 0.2, 0.75), (yg + 0.2, 0.45, 0.4)],
                                                     lamp=True)),
                        (7.0, 8.2, 0, 'win', dict(blind=0.3, blind_mat='persiana_m', frame='marco_m', reja=True))],
                  'W': [(6.2, 6.8, 0, 'win', dict(sill=1.65, head=2.15, glass='vidrio_luz', frame='marco_m'))],
                  'N': [(1.2, 2.4, 0, 'win', dict(blind=0.4, blind_mat='persiana_m', frame='marco_m')),
                        (3.6, 4.6, 0, 'door', dict(steps=[(yg, 0.45, 0.5)])),
                        (5.6, 6.8, 0, 'win', dict(frame='marco_m', glass='vidrio_luz')),
                        (7.6, 8.4, 0, 'win', dict(sill=1.3, frame='marco_m'))],
                  'E': [(3.0, 4.2, 0, 'win', dict(blind=0.6, blind_mat='persiana_m', frame='marco_m')),
                        (7.0, 8.2, 0, 'win', dict(frame='marco_m'))]},
             tanks=[(7.9, 5.0, 0.55, 1.15), (9.1, 5.0, 0.55, 1.15)],
             pipes=[(6.93, 15.07), (15.87, 4.12)],
             room=dict(box=(11.2, 15.4, 6.0, 11.8), fl=[2.6], par=0.45, mat='blanco', rmat='azotea_g',
                       ops={'S': [(0.6, 1.8, 0, 'balc', dict(frame='marco_b')),
                                  (2.6, 3.6, 0, 'win', dict(frame='marco_b', blind=0.4, blind_mat='persiana_b'))],
                            'W': [(2.0, 3.0, 0, 'win', dict(frame='marco_b'))]},
                       solar=[(13.3, 8.6, 2.0, 'termo')], antenna=[(14.9, 6.4)]))
    house(A, H, 2)
    # front wall on the street (continues m_jardin's wall at x = 8.6) with car + pedestrian gates
    zf0, zf1 = 19.45, FRONT_N
    yw = 2.80
    ms = rev('crema')
    for (a, b) in ((8.6, 12.1), (13.6, 14.0), (17.1, 17.5)):
        A.box(a, b, yg - 0.05, yw, zf0, zf1, ms, skip=('-y', '+y', '-x') if a == 8.6 else ('-y', '+y'), v0=SWY)
        A.box(a - (0 if a == 8.6 else 0.02), b + 0.02, yw, yw + 0.05, zf0 - 0.025, zf1 + 0.025, M['alb'])
    A.poly([(8.6, 2.66, zf0), (8.6, 2.66, zf1), (8.6, yw, zf1), (8.6, yw, zf0)], ms, n=(-1, 0, 0))
    for (a, b) in ((12.1, 12.35), (13.35, 13.6), (14.0, 14.25), (16.85, 17.1)):
        A.box(a, b, yg - 0.05, 3.15, zf0 - 0.03, zf1 + 0.03, ms, skip=('-y', '+y'), v0=SWY)
        A.box(a - 0.03, b + 0.03, 3.15, 3.21, zf0 - 0.06, zf1 + 0.06, M['alb'])
    # sliding car gate (green sheet) + pedestrian gate (black iron) + lintel strip
    A.box(14.25, 16.85, SWY + 0.03, 3.05, 19.60, 19.64, M['garaje_v'], skip=(), v0=SWY)
    A.box(12.35, 13.35, SWY + 0.03, 2.62, 19.60, 19.63, M['puerta_n'], skip=(), v0=SWY)
    A.box(12.35, 13.35, 2.62, 3.15, 19.605, 19.625, M['hierro'], skip=())
    A.box(12.35, 13.35, yg - 0.05, SWY + 0.03, 19.45, FRONT_N, M['alb'], skip=('-y',))
    A.box(14.25, 16.85, yg - 0.05, SWY + 0.0, 19.45, FRONT_N, M['hormigon'], skip=('-y',))
    # wall lamp on the pedestrian-gate pillar + letter box
    A.box(13.4, 13.55, 2.55, 2.8, FRONT_N + 0.0, FRONT_N + 0.12, M['hierro'], skip=('-z',))
    A.box(13.42, 13.53, 2.58, 2.76, FRONT_N + 0.12, FRONT_N + 0.125, M['lamp_porch'], skip=('-z',))
    lib.add_glow(13.47, 2.68, FRONT_N + 0.2, '#ffc98a', 0.5, ('tarde', 'noche'))
    A.box(11.6, 11.95, 2.0, 2.3, FRONT_N, FRONT_N + 0.09, M['galv'], skip=('-z',))
    # grounds
    garden(D, 6.75, -7.1, 17.4, 0.6, yg, 'cesped')
    garden(D, 6.75, 0.6, 17.4, 4.0, yg + 0.02, 'barro', note=False)
    garden(D, 15.8, 4.0, 17.4, 15.0, yg, 'hormigon', note=False)
    garden(D, 13.6, 15.0, 17.4, 19.45, yg, 'adoquin', note=False)
    garden(D, 6.75, 15.0, 11.2, 19.45, yg, 'tierra')
    garden(D, 11.2, 15.0, 12.6, 19.45, yg + 0.01, 'losa_g', note=False)
    garden(D, 12.6, 15.0, 13.6, 19.45, yg, 'picon')
    CLIMB.append([8.6, 2.85, 19.6, 12.1, 19.6])
    # pergola over the back patio (wood posts + slats)
    for (px, pz) in ((8.0, 0.8), (12.0, 0.8)):
        A.box(px - 0.06, px + 0.06, yg + 0.02, yg + 2.45, pz - 0.06, pz + 0.06, M['madera_m'], skip=('-y',))
    for zz in (0.8, 3.95):
        A.box(7.85, 12.15, yg + 2.45, yg + 2.6, zz - 0.05, zz + 0.05, M['madera_m'], skip=())
    for k in range(9):
        xx = 8.0 + 4.0 * k / 8
        A.box(xx - 0.03, xx + 0.03, yg + 2.6, yg + 2.68, 0.6, 3.99, M['madera_m'], skip=('+z',))
    # garden shed against the north wall
    house(A, dict(box=(14.6, 17.2, -6.9, -4.9), yf=yg + 0.05, yb=yg - 0.05, fl=[2.1], mat='blanco', par=0.12,
                  rmat='azotea_g', ops={'S': [(0.4, 1.2, 0, 'door', dict(door='puerta_v'))]}), 1)
    # boundary walls: E1/E2 (x = 17.5) and E1/N1 (z = -7.1)
    wall(D, 17.4, -7.1, 17.6, 19.45, -0.05, 2.15, rev('blanco'))
    wall(D, 6.80, -7.2, 17.4, -7.0, -0.05, 1.95, rev('gris'), ends=(True, False))


def nb_west1(A, D):
    """W1: two-storey white house with ochre window surrounds, green shutters, street balcony, front
    garden behind a masonry + iron fence."""
    yg = 0.0
    H = dict(box=(-16.3, -8.3, 2.0, 12.5), yf=0.15, yb=-0.05, fl=[3.0, 2.85], mat='blanco', par=0.75,
             trim='ocre', plinth=('zocalo', 0.55), rmat='azotea_t',
             ops={'S': [(0.8, 2.0, 0, 'win', dict(shut='contra_v', frame='madera_v')),
                        (3.3, 4.3, 0, 'door', dict(steps=[(-0.05, 0.15, 0.45)], lamp=True)),
                        (5.4, 6.6, 0, 'win', dict(shut='contra_v', frame='madera_v')),
                        (1.3, 3.5, 1, 'balc', dict(frame='madera_v', bal=dict(ext=0.5, dep=0.9))),
                        (5.4, 6.6, 1, 'win', dict(shut='contra_v', frame='madera_v', glass='vidrio_luz2'))],
                  'E': [(1.6, 2.4, 0, 'win', dict(sill=1.4, reja=True, frame='madera_v')),
                        (6.4, 7.6, 0, 'win', dict(shut='contra_v', frame='madera_v')),
                        (2.0, 3.0, 1, 'win', dict(shut='contra_v', frame='madera_v')),
                        (6.4, 7.6, 1, 'win', dict(shut='contra_v', frame='madera_v'))],
                  'N': [(1.0, 2.2, 0, 'win', dict(frame='madera_v')),
                        (3.0, 3.9, 0, 'door', dict(door='puerta_v', steps=[(-0.05, 0.15, 0.45)])),
                        (5.2, 6.4, 0, 'win', dict(frame='madera_v', glass='vidrio_luz')),
                        (1.5, 2.7, 1, 'win', dict(shut='contra_v', frame='madera_v')),
                        (5.2, 6.4, 1, 'win', dict(shut='contra_v', frame='madera_v'))],
                  'W': [(4.6, 5.4, 1, 'win', dict(frame='madera_v'))]},
             tanks=[(-15.3, 3.2, 0.55, 1.15), (-14.1, 3.2, 0.55, 1.15, 'dep_b')],
             solar=[(-11.5, 6.9, 2.0, 'termo')], antenna=[(-9.2, 3.0)],
             pipes=[(-8.24, 12.3), (-16.36, 2.2)])
    house(A, H, 2)
    fence(A, -17.0, -8.6, FRONT_N, yg - 0.05, 2.25, 3.0, rev('blanco'), posts=2.1, det=2, gate=(-12.65, -11.55))
    A.box(-12.65, -11.55, yg - 0.05, SWY, 19.52, FRONT_N, M['alb'], skip=('-y',))
    A.poly([(-8.6, 2.66, 19.52), (-8.6, 2.66, FRONT_N), (-8.6, 3.06, FRONT_N), (-8.6, 3.06, 19.52)], rev('blanco'),
           n=(1, 0, 0))
    garden(D, -17.0, 12.5, -8.6, 19.52, yg, 'cesped')
    garden(D, -8.6, 12.5, -6.75, 19.45, yg, 'picon')
    garden(D, -17.0, -7.1, -6.75, -1.2, yg, 'cesped')
    garden(D, -17.0, -1.2, -6.75, 2.0, yg + 0.02, 'losa_g', note=False)
    garden(D, -8.3, 2.0, -6.75, 12.5, yg, 'picon')
    garden(D, -17.0, 2.0, -16.3, 12.5, yg, 'hormigon', note=False)
    CLIMB.append([-17.0, 2.3, 19.6, -12.8, 19.6])
    house(A, dict(box=(-16.85, -14.6, -6.95, -4.6), yf=0.05, yb=-0.05, fl=[2.05], mat='hueso', par=0.12,
                  rmat='azotea_r', ops={'E': [(0.5, 1.3, 0, 'door', dict(door='puerta'))]}), 1)
    wall(D, -17.1, -7.1, -16.9, 19.52, -0.05, 2.0, rev('crema'))
    wall(D, -16.9, -7.2, -6.80, -7.0, -0.05, 1.75, rev('gris'), ends=(False, True))


def nb_north(A, D):
    """N1..N3: houses on the north street; we see their back facades and roofs over our house."""
    # N2 - pale ochre, hip roof of old tiles (dark 2-storey roof behind the house in photo 01)
    H2 = dict(box=(-3.7, 5.3, -27.8, -17.0), yf=0.1, yb=-0.5, ybs={'S': -0.05}, fl=[2.9, 2.75], mat='amarillo',
              roof='hip', ov=0.45, pitch=0.48, rmat='teja2', plinth=('zocalo_os', 0.5),
              ops={'S': [(1.2, 2.4, 0, 'win', dict(blind=0.5, frame='marco_m', blind_mat='persiana')),
                         (3.4, 4.3, 0, 'door', dict(frame='marco_m', steps=[(-0.05, 0.1, 0.4)])),
                         (5.6, 6.8, 0, 'win', dict(blind=0.25, frame='marco_m', glass='vidrio_luz')),
                         (1.2, 2.4, 1, 'win', dict(blind=0.7, frame='marco_m')),
                         (4.2, 5.6, 1, 'balc', dict(frame='marco_m', bal=dict(ext=0.3, dep=0.7))),
                         (6.6, 7.8, 1, 'win', dict(blind=0.4, frame='marco_m'))],
                   'N': [(0.8, 3.4, 0, 'garage', dict(door='garaje_m')), (4.2, 5.2, 0, 'door', dict(steps=[(-0.45, -0.2, 0.4), (-0.2, 0.1, 0.2)])),
                         (6.2, 7.4, 0, 'win', dict(reja=True)), (1.4, 2.6, 1, 'win', dict(blind=0.5)),
                         (4.0, 5.2, 1, 'win', dict(blind=0.3)), (6.4, 7.6, 1, 'win', dict(blind=0.6))],
                   'E': [(4.0, 5.0, 1, 'win', dict())], 'W': [(5.0, 6.0, 1, 'win', dict())]},
              pipes=[(5.36, -17.1), (-3.76, -17.1)])
    house(A, H2, 2)
    # N1 - pale yellow two storeys, flat roof with tanks + PV
    H1 = dict(box=(6.3, 15.4, -27.8, -16.2), yf=0.1, yb=-0.5, ybs={'S': -0.05}, fl=[2.95, 2.85], mat='crema',
              par=0.85, rmat='azotea_g', trim='blanco', plinth=('zocalo', 0.5),
              ops={'S': [(0.8, 2.0, 0, 'win', dict(frame='marco_b', blind=0.4, blind_mat='persiana_b')),
                         (2.8, 4.6, 0, 'balc', dict(frame='marco_b')),
                         (5.6, 6.8, 0, 'win', dict(frame='marco_b')),
                         (2.2, 6.4, 1, 'balc', dict(frame='marco_b', bal=dict(ext=0.4, dep=1.0))),
                         (7.2, 8.4, 1, 'win', dict(frame='marco_b', blind=0.5, blind_mat='persiana_b'))],
                   'N': [(0.6, 3.2, 0, 'garage', dict(door='garaje_b')), (4.0, 5.0, 0, 'door', dict(steps=[(-0.45, -0.17, 0.4), (-0.17, 0.1, 0.2)])),
                         (6.0, 7.2, 0, 'win', dict(reja=True)), (1.2, 2.4, 1, 'win', dict(blind=0.4)),
                         (3.8, 5.0, 1, 'win', dict()), (6.2, 7.4, 1, 'win', dict(blind=0.5))],
                   'W': [(3.0, 4.0, 1, 'win', dict())]},
              tanks=[(7.4, -25.5, 0.55, 1.15), (8.6, -25.5, 0.55, 1.15, 'dep_b')],
              solar=[(11.5, -22.2, 3.0, 'pv'), (11.5, -24.0, 3.0, 'pv')], pipes=[(15.46, -16.3)])
    house(A, H1, 2)
    # N3 - white, single storey + roof room, tile eave to the garden
    H3 = dict(box=(-13.8, -4.8, -27.8, -18.6), yf=0.1, yb=-0.5, ybs={'S': -0.05}, fl=[3.0], mat='blanco',
              par=0.5, alero='S', rmat='azotea_t', plinth=('zocalo', 0.45),
              ops={'S': [(1.0, 2.2, 0, 'win', dict(shut='contra_m', frame='marco_m')),
                         (3.5, 4.5, 0, 'door', dict(frame='marco_m', steps=[(-0.05, 0.1, 0.4)])),
                         (6.0, 7.2, 0, 'win', dict(shut='contra_m', frame='marco_m'))],
                   'N': [(1.0, 2.0, 0, 'door', dict(steps=[(-0.45, -0.17, 0.4), (-0.17, 0.1, 0.2)])),
                         (3.0, 4.2, 0, 'win', dict(reja=True)), (5.5, 8.0, 0, 'garage', dict(door='garaje_v'))]},
              tanks=[(-12.6, -26.4, 0.5, 1.0)],
              room=dict(box=(-11.8, -8.2, -26.6, -22.6), fl=[2.5], par=0.35, rmat='azotea_g',
                        ops={'S': [(1.2, 2.1, 0, 'door', dict())]}))
    house(A, H3, 2)
    # back gardens (y = 0) up to our north wall, side walls
    garden(D, -4.2, -17.0, 5.8, -7.15, 0.0, 'cesped_seco')
    house(A, dict(box=(-13.2, -10.6, -11.6, -9.4), yf=0.05, yb=-0.05, fl=[2.1], mat='blanco', par=0.12,
                  rmat='azotea_g', ops={'S': [(0.8, 1.6, 0, 'door', dict(door='puerta_n'))]}), 1)
    garden(D, 5.8, -16.2, 16.0, -7.2, 0.0, 'cesped_seco')
    garden(D, -14.5, -18.6, -4.2, -7.2, 0.0, 'tierra')
    for (x, za) in ((-4.2, -17.0), (5.8, -16.2), (16.0, -16.2), (-14.5, -18.6)):
        wall(D, x - 0.1, za, x + 0.1, -7.2 if abs(x) > 6.8 else -7.15, -0.05, 1.8,
             rev('hueso' if x < 0 else 'blanco'))


def nb_across(A, D):
    """houses across the street, raised on basalt retaining walls (La Laguna is hilly)."""
    # ---- A1: opposite our gate - garage + door at the sidewalk, living floor above, balcony (photo 03:
    #      a cream/peach two-storey house shows above our street wall)
    H = dict(box=(-1.0, 5.6, FRONT_S, 38.0), yf=SWY, yb=SWY - 0.04, fl=[2.8, 2.85], mat='melocoton', par=0.8,
             trim='blanco', plinth=('canteria', SWY + 0.55), rmat='azotea_r',
             ops={'N': [(0.35, 2.85, 0, 'garage', dict(door='garaje_b', head=2.3)),
                        (3.45, 4.45, 0, 'door', dict(door='puerta', steps=[(SWY - 0.03, SWY + 0.03, 0.32)], lamp=True)),
                        (5.15, 6.15, 0, 'win', dict(reja=True, frame='marco_b', sill=1.0, blind=0.5,
                                                    blind_mat='persiana_b')),
                        (0.7, 1.8, 1, 'win', dict(shut='contra_v', frame='madera_v')),
                        (2.75, 4.05, 1, 'balc', dict(frame='madera_v', bal=dict(ext=0.55, dep=0.85))),
                        (5.0, 6.0, 1, 'win', dict(shut='contra_v', frame='madera_v', glass='vidrio_luz'))],
                  'W': [(3.0, 4.0, 1, 'win', dict(frame='marco_b')), (6.0, 7.2, 1, 'win', dict(frame='marco_b'))],
                  'E': [(2.6, 3.6, 1, 'win', dict(frame='marco_b', glass='vidrio_luz2')),
                        (5.6, 6.8, 1, 'win', dict(frame='marco_b'))],
                  'S': [(1.0, 2.2, 1, 'win', dict()), (4.2, 5.4, 1, 'win', dict())]},
             tanks=[(0.0, 36.6, 0.55, 1.15), (1.2, 36.6, 0.55, 1.15)], solar=[(3.3, 34.0, 2.0, 'termo')],
             antenna=[(4.8, 36.8)], pipes=[(5.66, 28.6)])
    house(A, H, 2)
    # ---- A2: ochre single storey + roof room, raised front garden behind a basalt wall
    yg = 2.15
    H = dict(box=(6.6, 15.4, 32.5, 42.0), yf=yg + 0.12, yb=yg - 0.05, fl=[2.95], mat='ocre', par=0.6, trim='blanco',
             plinth=('zocalo', yg + 0.45), rmat='azotea_g',
             ops={'N': [(1.0, 2.3, 0, 'win', dict(blind=0.35, blind_mat='persiana_b', frame='marco_b')),
                        (3.9, 4.9, 0, 'door', dict(steps=[(yg - 0.02, yg + 0.12, 0.35)], lamp=True)),
                        (6.1, 7.4, 0, 'win', dict(blind=0.5, blind_mat='persiana_b', frame='marco_b')),
                        (7.8, 8.4, 0, 'win', dict(sill=1.4, frame='marco_b'))],
                  'W': [(3.0, 4.2, 0, 'win', dict(frame='marco_b'))]},
             tanks=[(14.2, 40.5, 0.5, 1.0, 'dep_a')],
             room=dict(box=(7.2, 10.6, 36.0, 40.6), fl=[2.5], par=0.35, mat='blanco', rmat='azotea_g',
                       ops={'N': [(0.8, 1.7, 0, 'door', dict()), (2.2, 3.0, 0, 'win', dict())]},
                       antenna=[(8.0, 40.0)]))
    house(A, H, 2)
    retaining(A, 5.6, 16.0, yg, gate=(7.0, 8.2), top='wall')
    garden(D, 5.6, FRONT_S + 0.35, 16.0, 32.5, yg, 'cesped')
    garden(D, 6.0, 42.0, 16.0, 44.0, yg, 'tierra')
    garden(D, 5.6, 32.5, 6.6, 42.0, yg, 'picon')
    garden(D, 15.4, 32.5, 16.0, 42.0, yg, 'hormigon', note=False)
    # ---- A3: pale green, set back (the 'calle' camera sits above its front garden)
    yg = 2.0
    H = dict(box=(-13.4, -2.0, 33.0, 42.0), yf=yg + 0.12, yb=yg - 0.05, fl=[3.0], mat='verde', par=0.5, alero='N',
             trim='blanco', plinth=('zocalo', yg + 0.45), rmat='azotea_t',
             ops={'N': [(0.8, 2.0, 0, 'win', dict(blind=0.3, blind_mat='persiana_b')),
                        (2.8, 4.0, 0, 'win', dict(blind=0.6, blind_mat='persiana_b')),
                        (4.8, 5.8, 0, 'door', dict(steps=[(yg - 0.02, yg + 0.12, 0.35)], lamp=True)),
                        (6.6, 7.8, 0, 'win', dict(blind=0.2, blind_mat='persiana_b', glass='vidrio_luz2')),
                        (9.2, 10.4, 0, 'win', dict(blind=0.5, blind_mat='persiana_b'))],
                  'E': [(3.0, 4.2, 0, 'win', dict(blind=0.4, blind_mat='persiana_b'))]},
             tanks=[(-12.4, 40.8, 0.5, 1.0)], solar=[(-7.0, 39.5, 2.0, 'termo')])
    house(A, H, 2)
    retaining(A, -14.0, -1.0, yg, gate=(-7.6, -6.6), top='fence')
    garden(D, -14.0, FRONT_S + 0.35, -1.0, 33.0, yg, 'cesped')
    garden(D, -14.0, 42.0, -1.3, 44.0, yg, 'tierra')
    garden(D, -14.0, 33.0, -13.4, 42.0, yg, 'picon')
    garden(D, -2.0, 33.0, -1.0, 42.0, yg, 'losa_g', note=False)
    # ---- A4: terracotta two storeys, garage at the street
    H = dict(box=(16.0, 25.5, FRONT_S, 37.0), yf=SWY, yb=SWY - 0.04, fl=[2.7, 2.8], mat='terracota', par=0.7,
             trim='blanco', plinth=('zocalo_os', SWY + 0.5), rmat='azotea_g',
             ops={'N': [(0.6, 3.2, 0, 'garage', dict(door='garaje_m')),
                        (4.2, 5.2, 0, 'door', dict(door='puerta', lamp=True)),
                        (6.4, 8.8, 0, 'garage', dict(door='garaje_b')),
                        (1.0, 2.2, 1, 'win', dict(frame='marco_m', blind=0.4, blind_mat='persiana_m')),
                        (3.4, 5.6, 1, 'balc', dict(frame='marco_m', bal=dict(ext=0.3, dep=0.6, kind='solid',
                                                                             mat='terracota'))),
                        (6.8, 8.0, 1, 'win', dict(frame='marco_m', blind=0.6, blind_mat='persiana_m'))],
                  'W': [(4.0, 5.0, 1, 'win', dict())]},
             tanks=[(24.4, 35.8, 0.55, 1.15)], solar=[(20.5, 34.0, 3.0, 'pv')])
    house(A, H, 2)
    # ---- A5: traditional Canarian house: basalt quoins, wooden balcony, green windows, tile roof
    H = dict(box=(-24.0, -14.0, FRONT_S, 37.5), yf=SWY + 0.15, yb=SWY - 0.04, fl=[3.25, 3.05], mat='blanco',
             roof='hip', ov=0.5, pitch=0.55, rmat='teja2', quoins=True, plinth=('canteria', SWY + 0.6),
             ops={'N': [(1.0, 2.1, 0, 'win', dict(frame='madera_v', shut='contra_v', sill=0.9, head=2.3)),
                        (3.6, 5.2, 0, 'door', dict(door='puerta', head=2.6, frame='madera_m',
                                                   steps=[(SWY - 0.03, SWY + 0.15, 0.3)])),
                        (6.4, 7.5, 0, 'win', dict(frame='madera_v', shut='contra_v', sill=0.9, head=2.3,
                                                  glass='vidrio_luz2')),
                        (8.3, 9.2, 0, 'win', dict(frame='madera_v', reja=True, sill=0.9, head=2.2)),
                        (2.6, 3.5, 1, 'balc', dict(frame='madera_v', head=2.3,
                                                   bal=dict(ext=1.0, dep=0.75, kind='wood', slab='madera_m'))),
                        (4.4, 5.3, 1, 'balc', dict(frame='madera_v', head=2.3)),
                        (7.4, 8.5, 1, 'win', dict(frame='madera_v', shut='contra_v', head=2.3))],
                  'E': [(5.6, 6.5, 0, 'win', dict(frame='madera_v', reja=True, sill=0.9, head=2.2)),
                        (2.0, 3.0, 1, 'win', dict(frame='madera_v', shut='contra_v', head=2.3)),
                        (6.0, 7.0, 1, 'win', dict(frame='madera_v', shut='contra_v', head=2.3,
                                                  glass='vidrio_luz'))]},
             pipes=[])
    house(A, H, 2)
    # ---- the corner plaza (west) with benches; trees by m_plantas (street_trees)
    plaza(A, D)
    # back gardens of the A row + walls between A plots
    for (x0, x1, y) in ((-1.3, 6.0, 2.35), (16.0, 25.5, 2.45), (-24.0, -14.0, 2.3)):
        garden(D, x0, 38.0 if x0 == -1.3 else 37.5 if x0 == -24.0 else 37.0, x1, 44.0, y,
               'cesped_seco' if x0 != -1.3 else 'barro')
    for x in (-24.0, -14.0, -1.3, 6.0, 16.0, 25.5):
        wall(D, x - 0.1, 38.0 if x in (-1.3, 6.0) else 37.0 if x > 15 else 37.5, x + 0.1, 43.9, 1.3, 3.6, rev('gris'),
             ends=(False, False))


def retaining(A, x0, x1, yg, gate=None, top='wall'):
    """basalt retaining wall along the far sidewalk (z = 28.4 .. 28.75) + white wall / iron fence."""
    z0, z1 = FRONT_S, FRONT_S + 0.35
    segs = [(x0, x1)] if not gate else [(x0, gate[0]), (gate[1], x1)]
    yw = yg + 0.08
    for (a, b) in segs:
        A.box(a, b, SWY - 0.04, yw, z0, z1, M['basalto'], skip=('-y', '+y', '+z'), v0=SWY)
        A.box(a - 0.02, b + 0.02, yw, yw + 0.06, z0 - 0.03, z1 + 0.02, M['alb'], skip=('-y',))
        if top == 'wall':
            A.box(a, b, yw + 0.06, yw + 0.72, z0 + 0.06, z1 - 0.06, rev('blanco'), skip=('-y', '+y'), v0=yw)
            A.box(a - 0.01, b + 0.01, yw + 0.72, yw + 0.77, z0 + 0.03, z1 - 0.03, M['alb'], skip=('-y',))
        else:
            n = max(1, int((b - a) / 0.11))
            for k in range(n + 1):
                xx = a + 0.05 + (b - a - 0.1) * k / n
                A.box(xx - 0.008, xx + 0.008, yw + 0.06, yw + 1.0, z0 + 0.17, z0 + 0.186, M['hierro'], skip=('-y', '+y'))
            A.box(a, b, yw + 0.98, yw + 1.02, z0 + 0.15, z0 + 0.2, M['hierro'], skip=())
    if gate:
        a, b = gate
        nst = 4
        for i in range(nst):
            y1 = SWY + (yg - SWY) * (i + 1) / nst
            zz = z0 + 0.3 * i
            A.box(a, b, SWY - 0.02, y1, zz, z1 + 1.0 if i == nst - 1 else zz + 0.3 + 0.02, M['alb'], skip=('-y',))
        for (p, q) in ((a - 0.2, a), (b, b + 0.2)):
            A.box(p, q, SWY - 0.04, yg + 1.0, z0 - 0.02, z1, rev('blanco'), skip=('-y', '+y'), v0=SWY)
            A.box(p - 0.02, q + 0.02, yg + 1.0, yg + 1.05, z0 - 0.04, z1 + 0.02, M['alb'], skip=('-y',))
        A.box(a, b, yg, yg + 0.95, z1 + 0.9, z1 + 0.93, M['puerta_v'], skip=())


def plaza(A, D):
    x0, x1, z0, z1 = BLK_X0, -24.0, FS_Z1, 43.9
    yf = lambda z: x_sw('W', z)
    zs = [z0, 32.0, 36.0, 40.0, z1]
    for a, b in zip(zs[:-1], zs[1:]):
        D.poly([(x0, yf(b), b), (x1, yf(b), b), (x1, yf(a), a), (x0, yf(a), a)], M['plaza'], n=(0, 1, 0))
    # tree pits (alcorques) - m_plantas plants the trees (NOTES['street_trees'])
    trees = [(-32.0, 31.5), (-27.0, 31.5), (-32.0, 39.5), (-27.0, 39.5)]
    for (tx, tz) in trees:
        y = yf(tz)
        A.box(tx - 0.6, tx + 0.6, y - 0.03, y + 0.06, tz - 0.6, tz - 0.5, M['canteria'], skip=('-y',))
        A.box(tx - 0.6, tx + 0.6, y - 0.03, y + 0.06, tz + 0.5, tz + 0.6, M['canteria'], skip=('-y',))
        A.box(tx - 0.6, tx - 0.5, y - 0.03, y + 0.06, tz - 0.5, tz + 0.5, M['canteria'], skip=('-y',))
        A.box(tx + 0.5, tx + 0.6, y - 0.03, y + 0.06, tz - 0.5, tz + 0.5, M['canteria'], skip=('-y',))
        A.poly([(tx - 0.5, y + 0.01, tz + 0.5), (tx + 0.5, y + 0.01, tz + 0.5), (tx + 0.5, y + 0.01, tz - 0.5),
                (tx - 0.5, y + 0.01, tz - 0.5)], M['tierra'], n=(0, 1, 0))
        STREET_TREES.append([tx, round(y + 0.01, 3), tz])
    # benches (wood slats on cast feet)
    for (bx, bz, ry) in ((-29.5, 31.5, 0.0), (-29.5, 39.5, PI), (-34.2, 35.5, PI / 2), (-25.0, 35.5, -PI / 2)):
        y = yf(bz) - 0.02
        c, s_ = math.cos(ry), math.sin(ry)
        T = lambda px, pz: (bx + px * c + pz * s_, bz - px * s_ + pz * c)
        for k in range(3):
            pz = -0.2 + k * 0.14
            a, b = T(-0.9, pz - 0.05), T(0.9, pz + 0.05)
            A.box(min(a[0], b[0]), max(a[0], b[0]), y + 0.42, y + 0.46, min(a[1], b[1]), max(a[1], b[1]), M['banco'],
                  skip=())
        for k in range(2):
            pz = 0.12
            a, b = T(-0.9, pz - 0.02), T(0.9, pz + 0.02)
            A.box(min(a[0], b[0]), max(a[0], b[0]), y + 0.55 + k * 0.15, y + 0.65 + k * 0.15, min(a[1], b[1]),
                  max(a[1], b[1]), M['banco'], skip=())
        for px in (-0.75, 0.75):
            a, b = T(px - 0.03, -0.25), T(px + 0.03, 0.15)
            A.box(min(a[0], b[0]), max(a[0], b[0]), y, y + 0.85, min(a[1], b[1]), max(a[1], b[1]), M['hierro'],
                  skip=('-y',))


STREET_TREES = []
# =============================================================================================
# town grid: street levels (streets are flat across intersections, linear between them)
# =============================================================================================
XS = [-105.0, X_W, X_E, 104.0]          # N-S streets (centre x)
ZS = [-98.0, Z_N, Z_M, Z_S, 128.0]      # E-W streets (centre z)
EXT = (-200.0, 200.0, -195.0, 215.0)    # ground extent (x0, x1, z0, z1)
HW = 3.0                                # road half width (generic streets)
SWW = 1.5                               # generic sidewalk width
# fixed intersection levels around our block: north street ~1.8 m lower, south street 1.25 m higher
I_FIX = {(X_W, Z_M): SY, (X_E, Z_M): SY, (X_W, Z_N): -0.58, (X_E, Z_N): -0.58, (X_W, Z_S): 2.45,
         (X_E, Z_S): 2.45}
N_SW = -0.58 + 0.13                     # north-street sidewalk top (flat between the cross streets)
S_SW = 2.45 + 0.13                      # south-street sidewalk top


def Lfun(x, z):
    return SY + 0.03 * (z - Z_M) + 0.006 * x + 0.5 * math.sin(x * 0.021 + 1.0) * math.cos(z * 0.017 - 0.4)


def zedges(j):
    return (RD_Z0, RD_Z1) if ZS[j] == Z_M else (ZS[j] - HW, ZS[j] + HW)


def xedges(i):
    return (XS[i] - HW, XS[i] + HW)


def I(i, j):
    return I_FIX.get((XS[i], ZS[j]), Lfun(XS[i], ZS[j]))


def lv_ew(j, x):
    bp = [(EXT[0], Lfun(EXT[0], ZS[j]))]
    for i in range(len(XS)):
        a, b = xedges(i)
        bp += [(a, I(i, j)), (b, I(i, j))]
    bp.append((EXT[1], Lfun(EXT[1], ZS[j])))
    return float(np.interp(x, [p[0] for p in bp], [p[1] for p in bp]))


def lv_ns(i, z):
    bp = [(EXT[2], Lfun(XS[i], EXT[2]))]
    for j in range(len(ZS)):
        a, b = zedges(j)
        bp += [(a, I(i, j)), (b, I(i, j))]
    bp.append((EXT[3], Lfun(XS[i], EXT[3])))
    return float(np.interp(z, [p[0] for p in bp], [p[1] for p in bp]))


def roads():
    """generic town streets (everything except our street between the cross streets)."""
    acc = Acc('ent_calles_lejos', dens=0.02)
    for j, zc in enumerate(ZS):
        z0, z1 = zedges(j)
        xs = [EXT[0], EXT[1], -150.0, 150.0]
        for i in range(len(XS)):
            xs += list(xedges(i))
        xs = sorted(set(xs))
        for a, b in zip(xs[:-1], xs[1:]):
            if zc == Z_M and a >= X_W - HW - 1e-6 and b <= X_E + HW + 1e-6:
                continue
            ya, yb_ = lv_ew(j, a), lv_ew(j, b)
            acc.poly([(a, ya, z1), (b, yb_, z1), (b, yb_, z0), (a, ya, z0)], M['asf2'], n=(0, 1, 0))
    for i, xc in enumerate(XS):
        x0, x1 = xedges(i)
        zs = [EXT[2]]
        for j in range(len(ZS)):
            zs += list(zedges(j))
        zs.append(EXT[3])
        for k in range(0, len(zs) - 1, 2):
            a, b = zs[k], zs[k + 1]
            ya, yb_ = lv_ns(i, a), lv_ns(i, b)
            acc.poly([(x0, yb_, b), (x1, yb_, b), (x1, ya, a), (x0, ya, a)], M['asf2'], n=(0, 1, 0))
    acc.done()


def strip_x(acc, x0, x1, z0, z1, yfun, mat, step=12.0, curb=None):
    """sidewalk strip along x; yfun(x) = top level. curb=('z0'|'z1', roadfun): vertical kerb face."""
    n = max(1, int(math.ceil((x1 - x0) / step)))
    for k in range(n):
        a, b = x0 + (x1 - x0) * k / n, x0 + (x1 - x0) * (k + 1) / n
        ya, yb_ = yfun(a), yfun(b)
        acc.poly([(a, ya, z1), (b, yb_, z1), (b, yb_, z0), (a, ya, z0)], mat, n=(0, 1, 0))
        if curb:
            side, rf = curb
            zz = z0 if side == 'z0' else z1
            acc.poly([(a, rf(a) - 0.02, zz), (b, rf(b) - 0.02, zz), (b, yb_, zz), (a, ya, zz)], M['bord'],
                     n=(0, 0, -1 if side == 'z0' else 1), v0=0.0)


def strip_z(acc, z0, z1, x0, x1, yfun, mat, curb=None, bps=()):
    zs = sorted(set([z0, z1] + [b for b in bps if z0 < b < z1]))
    for a, b in zip(zs[:-1], zs[1:]):
        ya, yb_ = yfun(a), yfun(b)
        acc.poly([(x0, yb_, b), (x1, yb_, b), (x1, ya, a), (x0, ya, a)], mat, n=(0, 1, 0))
        if curb:
            side, rf = curb
            xx = x0 if side == 'x0' else x1
            acc.poly([(xx, rf(a) - 0.02, a), (xx, rf(b) - 0.02, b), (xx, yb_, b), (xx, ya, a)], M['bord'],
                     n=(-1 if side == 'x0' else 1, 0, 0), v0=0.0)


XSW_BP = (Z_N + HW, Z_N + HW + SWW, SW_Z0, FS_Z1, Z_S - HW - SWW, Z_S - HW)


def x_sw(side, z):
    """cross-street sidewalk top at z (side 'W' = x -37..-35.5, 'E' = x 34..35.5): flat where it meets
    the sidewalks of the north / our / south streets, sloped in between (kerb 6..20 cm)."""
    return float(np.interp(z, XSW_BP, (N_SW, N_SW, SWY, SWY, S_SW, S_SW)))


def near_perimeter():
    """sidewalks around our block and the block across (cross streets + north / south street)."""
    acc = Acc('ent_aceras_manzana', dens=0.06)
    jN, jS = ZS.index(Z_N), ZS.index(Z_S)
    xa, xb = X_W + HW, X_E - HW          # -37, 35.5
    zN = Z_N + HW                        # -30
    zS = Z_S - HW                        # 61.5
    strip_x(acc, xa, xb, zN, zN + SWW, lambda x: lv_ew(jN, x) + 0.13, M['acera2'],
            curb=('z0', lambda x: lv_ew(jN, x)))
    strip_x(acc, xa, xb, zS - SWW, zS, lambda x: lv_ew(jS, x) + 0.13, M['acera2'],
            curb=('z1', lambda x: lv_ew(jS, x)))
    for (x0, x1, sd, side) in ((xa, xa + SWW, 'W', 'x0'), (xb - SWW, xb, 'E', 'x1')):
        ii = XS.index(X_W) if sd == 'W' else XS.index(X_E)
        f = lambda z, sd=sd: x_sw(sd, z)
        r = lambda z, ii=ii: lv_ns(ii, z)
        bp = XSW_BP + (RD_Z0, RD_Z1)
        strip_z(acc, zN + SWW, CB_Z1, x0, x1, f, M['acera2'], curb=(side, r), bps=bp)
        strip_z(acc, FC_Z0, zS - SWW, x0, x1, f, M['acera2'], curb=(side, r), bps=bp)
    # kerb faces of the corner squares towards our street
    for (x0, x1) in ((xa, BLK_X0), (BLK_X1, xb)):
        acc.poly([(x0, SY - 0.02, CB_Z1), (x1, SY - 0.02, CB_Z1), (x1, SWY, CB_Z1), (x0, SWY, CB_Z1)], M['bord'],
                 n=(0, 0, 1), v0=0.0)
        acc.poly([(x1, SY - 0.02, FC_Z0), (x0, SY - 0.02, FC_Z0), (x0, SWY, FC_Z0), (x1, SWY, FC_Z0)], M['bord'],
                 n=(0, 0, -1), v0=0.0)
    acc.done()
    # safety underlay below both near blocks (catches any slit between plot grounds)
    u = Acc('ent_suelo_bajo', dens=0.02)
    u.poly([(xa + SWW, -1.3, CB_Z0), (xb - SWW, -1.3, CB_Z0), (xb - SWW, -1.3, zN + SWW), (xa + SWW, -1.3, zN + SWW)],
           M['tierra'], n=(0, 1, 0))
    u.poly([(xa + SWW, 0.9, zS - SWW), (xb - SWW, 0.9, zS - SWW), (xb - SWW, 0.9, FS_Z1), (xa + SWW, 0.9, FS_Z1)],
           M['tierra'], n=(0, 1, 0))
    u.done()


# ---------------------------------------------------------------------------------------------
# Tier B houses (rest of the two near blocks): generated facades with real openings
# ---------------------------------------------------------------------------------------------
def house_b(A, box, front, yf, yb, ybs, fl, colour, rng, garage=True, shop=False, roof='flat', back_ops=True,
            side_ops=(), det=1, rmat=None, tanks=True, skip=''):
    x0, x1, z0, z1 = box
    F, L = frame_side(x0, z0, x1, z1, front)
    ops = []
    u = 0.6
    items = []
    if shop:
        items.append(('shop', min(3.6, L * 0.45)))
    if garage and L > 7.5 and not shop:
        items.append(('garage', 2.6))
    items.append(('door', 1.0))
    while sum(w for _, w in items) + 0.8 * len(items) + 1.4 < L - 1.2:
        items.append(('win', 1.2))
    rng.shuffle(items)
    gap = (L - 1.2 - sum(w for _, w in items)) / max(1, len(items) - 1) if len(items) > 1 else 0
    u = 0.6
    for (k, w) in items:
        o = {}
        if k == 'win':
            o = dict(blind=rng.choice([0.0, 0.3, 0.5, 0.7]), blind_mat=rng.choice(['persiana', 'persiana_b']))
            if rng.random() < 0.35:
                o['glass'] = 'vidrio_luz'
        if k == 'garage':
            o = dict(door=rng.choice(['garaje_b', 'garaje_m', 'garaje_v']))
        if k == 'door':
            o = dict(door=rng.choice(['puerta', 'puerta_v', 'puerta_n']))
        ops.append((u, u + w, 0, k, o))
        u += w + gap
    for f in range(1, len(fl)):
        nw = max(1, int((L - 1.0) / 2.6))
        for k in range(nw):
            uc = 0.5 + (L - 1.0) * (k + 0.5) / nw
            o = dict(blind=rng.choice([0.0, 0.3, 0.5, 0.8]), blind_mat=rng.choice(['persiana', 'persiana_b']))
            if rng.random() < 0.3:
                o['glass'] = rng.choice(['vidrio_luz', 'vidrio_luz2'])
            if rng.random() < 0.2 and L > 6:
                ops.append((uc - 0.7, uc + 0.7, f, 'balc', dict(bal=dict(ext=0.3, dep=0.6, kind='solid',
                                                                         mat=colour))))
            else:
                ops.append((uc - 0.6, uc + 0.6, f, 'win', o))
    back = {'S': 'N', 'N': 'S', 'E': 'W', 'W': 'E'}[front]
    allops = {front: ops}
    if back_ops:
        Fb, Lb = frame_side(x0, z0, x1, z1, back)
        bo = []
        for f in range(len(fl)):
            for uc in (Lb * 0.28, Lb * 0.72):
                bo.append((uc - 0.6, uc + 0.6, f, 'win', dict(blind=rng.choice([0.0, 0.4, 0.7]))))
        allops[back] = bo
    for s_ in side_ops:
        Fs, Ls = frame_side(x0, z0, x1, z1, s_)
        so = []
        for f in range(len(fl)):
            for k in range(max(1, int(Ls / 4.0))):
                uc = Ls * (k + 0.5) / max(1, int(Ls / 4.0))
                so.append((uc - 0.6, uc + 0.6, f, 'win', dict(blind=rng.choice([0.0, 0.5]))))
        allops[s_] = so
    ytop = yf + sum(fl)
    H = dict(box=box, yf=yf, yb=yb, ybs=ybs, fl=fl, mat=colour, par=rng.uniform(0.45, 0.85), ops=allops,
             rmat=rmat or rng.choice(['azotea_g', 'azotea_r', 'azotea_t', 'azotea_b']),
             plinth=(rng.choice(['zocalo', 'zocalo_os', 'canteria']), yf + rng.uniform(0.35, 0.7))
             if rng.random() < 0.7 else None,
             skip=skip, roof=roof, ov=0.4, pitch=0.5, trim=rng.choice([None, 'blanco']) if colour != 'blanco' else None)
    if tanks and roof == 'flat':
        tx = x0 + 1.0 if rng.random() < 0.5 else x1 - 1.0
        tz = (z0 + z1) / 2 + rng.uniform(-1.5, 1.5)
        H['tanks'] = [(tx, tz, 0.5, 1.05, rng.choice(['dep_n', 'dep_n', 'dep_b', 'dep_a']))]
        if rng.random() < 0.4:
            H['solar'] = [((x0 + x1) / 2, (z0 + z1) / 2, 2.0, rng.choice(['termo', 'pv']))]
    house(A, H, det)




def near_rest(A, D):
    """Tier B plots of our block and of the block across (outside the detailed neighbours)."""
    rng = random.Random(55)
    wc = random.Random(7)
    gw = lambda: rev(wc.choice(['gris', 'gris', 'blanco', 'crema', 'hueso']))
    # ---------------- our block, street row (fronts on our sidewalk, gardens behind) -------------
    house_b(A, (-35.5, -26.8, 8.5, FRONT_N), 'S', SWY + 0.12, -0.05, {'S': SWY - 0.04, 'W': 0.3}, [3.0, 2.8, 2.7],
            'azul', rng, shop=True, side_ops=('W',))
    house_b(A, (-26.2, -17.3, 10.0, FRONT_N), 'S', SWY + 0.12, -0.05, {'S': SWY - 0.04}, [2.9, 2.8], 'rosa', rng)
    house_b(A, (17.8, 25.7, 9.5, FRONT_N), 'S', SWY + 0.1, 0.35, {'S': SWY - 0.04}, [3.1], 'salmon', rng)
    house_b(A, (26.3, 34.0, 7.0, FRONT_N), 'S', SWY + 0.12, 0.45, {'S': SWY - 0.04, 'E': 0.5}, [2.9, 2.8], 'hueso',
            rng, garage=False, side_ops=('E',))
    # front walls in the gaps between the houses
    for (a, b, h) in ((-26.8, -26.2, 2.4), (-17.3, -17.1, 2.6), (17.6, 17.8, 2.6), (25.7, 26.3, 2.4)):
        wall(D, a, 19.45, b, FRONT_N, -0.05, SWY + h - 1.2, rev('crema'), ends=(False, False))
    # grounds
    garden(D, -35.5, -7.1, -26.6, 8.5, 0.0, 'tierra')
    garden(D, -26.8, 8.5, -26.6, 19.45, 0.0, 'hormigon', note=False)
    garden(D, -26.4, -7.1, -17.1, 10.0, 0.0, 'cesped_seco')
    garden(D, -26.4, 10.0, -26.2, 19.45, 0.0, 'hormigon', note=False)
    garden(D, -17.3, 10.0, -17.1, 19.45, 0.0, 'hormigon', note=False)
    garden(D, 17.6, -7.1, 25.9, 9.5, 0.4, 'cesped')
    garden(D, 17.6, 9.5, 17.8, 19.45, 0.4, 'hormigon', note=False)
    garden(D, 25.7, 9.5, 25.9, 19.45, 0.4, 'hormigon', note=False)
    garden(D, 26.1, -7.1, 33.8, 7.0, 0.5, 'tierra')
    garden(D, 26.1, 7.0, 26.3, 19.45, 0.5, 'hormigon', note=False)
    # plot walls
    wall(D, -26.6, -7.1, -26.4, 19.45, -0.05, 2.0, gw(), ends=(False, False))
    wall(D, 25.9, -7.1, 26.1, 19.45, -0.05, 2.2, gw(), ends=(False, False))
    wall(D, -35.3, -7.2, -17.1, -7.0, -0.05, 1.9, gw(), ends=(False, False))
    wall(D, 17.6, -7.2, 33.8, -7.0, -0.05, 2.2, gw(), ends=(False, False))
    # walls on the cross streets (between the corner houses)
    wall(D, -35.5, -17.5, -35.3, 8.5, -0.45, 1.9, gw(), ends=(False, False))
    wall(D, 33.8, -16.5, 34.0, 7.0, -0.45, 2.4, gw(), ends=(False, False))
    # ---------------- our block, north-street row (fronts on the north street) -------------------
    zf = Z_N + HW + SWW            # -28.5
    ys = N_SW
    rows = ((-35.5, -25.0, [3.0, 2.8], 'ocre', 11.0, None, ('W',)),
            (-24.0, -14.5, [3.0], 'blanco', 9.5, (-25.0, -24.0), ()),
            (16.0, 24.0, [2.9, 2.8], 'verde', 10.5, (24.0, 25.0), ()),
            (25.0, 34.0, [3.0, 2.9], 'crema', 12.0, None, ('E',)))
    for (x0, x1, fl, col, d, pas, so) in rows:
        house_b(A, (x0, x1, zf, zf + d), 'N', ys + 0.12, ys - 0.05, {'W': ys - 0.1, 'E': ys - 0.1, 'S': -0.05},
                fl, col, rng, side_ops=so)
        if pas:
            garden(D, pas[0], zf + 0.2, pas[1], zf + d, 0.0, 'hormigon', note=False)
            wall(D, pas[0], zf, pas[1], zf + 0.2, ys - 0.1, 1.9, rev(col), ends=(False, False))
    garden(D, -35.3, -17.5, -25.0, -7.2, 0.0, 'cesped')
    garden(D, -25.0, -19.0, -14.5, -7.2, 0.0, 'tierra')
    garden(D, 16.0, -18.0, 25.0, -7.2, 0.0, 'cesped_seco')
    garden(D, 25.0, -16.5, 33.8, -7.2, 0.0, 'tierra')
    for (x, za) in ((-25.0, -17.5), (25.0, -16.5)):
        wall(D, x - 0.1, za, x + 0.1, -7.2, -0.05, 1.8, gw(), ends=(False, False))
    # detailed north plots (N1..N3, nb_north): front strips + side passages closed by gate walls
    for (x0, x1) in ((-14.5, -4.2), (-4.2, 5.8), (5.8, 16.0)):
        garden(D, x0, zf, x1, -28.0, ys - 0.005, 'losa_g', note=False)
    for (a, b, zb) in ((-14.5, -13.8, -18.6), (-4.8, -4.2, -18.6), (-4.2, -3.7, -17.0), (5.3, 5.8, -17.0),
                       (5.8, 6.3, -16.2), (15.4, 16.0, -16.2)):
        garden(D, a, -27.8, b, zb, 0.0, 'hormigon', note=False)
    for (a, b, c) in ((-14.5, -13.8, 'blanco'), (-4.8, -3.7, 'amarillo'), (5.3, 6.3, 'crema'), (15.4, 16.0, 'crema')):
        wall(D, a, -28.0, b, -27.8, ys - 0.1, 1.85, rev(c), ends=(False, False))
    # ---------------- across: corner shop house + the back row on the south street --------------
    house_b(A, (25.5, 34.0, FRONT_S, 39.0), 'N', SWY + 0.1, SWY - 0.04, {'E': 1.2, 'S': 2.2, 'W': 1.3}, [3.0, 2.9],
            'blanco', rng, shop=True, side_ops=('E',))
    garden(D, 25.5, 39.0, 33.8, 44.0, 2.45, 'tierra')
    zs = Z_S - HW - SWW            # 60
    ys = S_SW
    back = (((-35.5, -24.0), [3.0, 2.8], 'crema', ('W',)), ((-24.0, -13.0), [3.1], 'amarillo', ()),
            ((-13.0, -3.0), [2.9, 2.8], 'blanco', ()), ((-3.0, 7.0), [3.0], 'rosa', ()),
            ((7.0, 17.0), [3.0, 2.8, 2.7], 'gris', ()), ((17.0, 26.0), [2.9, 2.8], 'ocre', ()),
            ((26.0, 34.0), [3.0], 'blanco', ('E',)))
    dd = {}
    for ((x0, x1), fl, col, so) in back:
        d = rng.uniform(10.0, 13.0)
        dd[x0] = d
        hx0 = x0 if x0 < -30 else x0 + 0.3
        hx1 = x1 if x1 > 30 else x1 - 0.3
        house_b(A, (hx0, hx1, zs - d, zs), 'S', ys + 0.12, ys - 0.05, {'N': 2.4, 'W': ys - 0.4, 'E': ys - 0.4}, fl,
                col, rng, side_ops=so)
        garden(D, x0 if x0 > -30 else -35.3, 44.1, x1 if x1 < 30 else 33.8, zs - d, 2.6,
               rng.choice(['cesped', 'tierra', 'cesped_seco']))
        if hx0 > x0:
            garden(D, x0, zs - d, hx0, zs - 0.2, 2.6, 'hormigon', note=False)
            wall(D, x0, zs - 0.2, hx0, zs, ys - 0.1, 3.7, rev(col), ends=(False, False))
        if hx1 < x1:
            garden(D, hx1, zs - d, x1, zs - 0.2, 2.6, 'hormigon', note=False)
            wall(D, hx1, zs - 0.2, x1, zs, ys - 0.1, 3.7, rev(col), ends=(False, False))
        if x1 < 30:
            wall(D, x1 - 0.1, 44.1, x1 + 0.1, zs - 0.2, 2.0, 4.3, gw(), ends=(False, False))
    wall(D, BLK_X0 + 0.2, 43.9, BLK_X1 - 0.2, 44.1, 1.7, 4.2, gw(), ends=(False, False))
    # cross-street walls of the across block
    wall(D, -35.5, 43.9, -35.3, zs - dd[-35.5], 1.6, 4.2, gw(), ends=(False, False))
    wall(D, 33.8, 39.0, 34.0, zs - dd[26.0], 1.4, 4.2, gw(), ends=(False, False))
# ---------------------------------------------------------------------------------------------
# context town: blocks of simple houses with painted window bands, parks, fields
# ---------------------------------------------------------------------------------------------
FAR_COLS = ['blanco', 'crema', 'ocre', 'blanco', 'verde', 'melocoton', 'amarillo', 'hueso', 'rosa', 'terracota']


def far_mat(col):
    k = 'far_' + col
    if k not in M:
        c = PAL[col]
        M[k] = material('ent_lejos_' + col, atlas='ext', rough=0.9, base=lambda nb, c=c: _far_facade(nb, c))
    return M[k]


def block_type(bx0, bx1, bz0, bz1):
    cx, cz = (bx0 + bx1) / 2, (bz0 + bz1) / 2
    if cx < -110 and cz < -100:
        return 'field'
    if cx > 110 and cz < -100:
        return 'field'
    if -100 < cx < -45 and -95 < cz < -37:
        return 'park'
    if cx > 110 and cz > 130:
        return 'mixed'
    if cx < -110 and cz > 130:
        return 'field'
    return 'urban'


def town():
    rng = random.Random(4041)
    gacc = Acc('ent_manzanas', dens=0.02)
    hacc = Acc('ent_casas_lejos', dens=0.03)
    hacc2 = Acc('ent_casas_lejos2', dens=0.02)
    tacc = Acc('ent_arboles_lejos', dens=0.02)
    bx = [EXT[0]] + [v for i in range(len(XS)) for v in xedges(i)] + [EXT[1]]
    bz = [EXT[2]] + [v for j in range(len(ZS)) for v in zedges(j)] + [EXT[3]]
    for i in range(0, len(bx), 2):
        for j in range(0, len(bz), 2):
            x0, x1, z0, z1 = bx[i], bx[i + 1], bz[j], bz[j + 1]
            if x0 == X_W + HW and x1 == X_E - HW and z0 in (Z_N + HW, RD_Z1):
                continue        # our block + the one across: built in detail
            ii, jj = i // 2, j // 2

            def corner(x, z):
                vals = []
                if ii - 1 >= 0 and abs(x - x0) < 1e-6:
                    vals.append(lv_ns(ii - 1, z))
                if ii < len(XS) and abs(x - x1) < 1e-6:
                    vals.append(lv_ns(ii, z))
                if jj - 1 >= 0 and abs(z - z0) < 1e-6:
                    vals.append(lv_ew(jj - 1, x))
                if jj < len(ZS) and abs(z - z1) < 1e-6:
                    vals.append(lv_ew(jj, x))
                return (max(vals) if vals else Lfun(x, z)) + 0.13
            c00, c10, c01, c11 = corner(x0, z0), corner(x1, z0), corner(x0, z1), corner(x1, z1)

            def H(x, z):
                u, v = (x - x0) / (x1 - x0), (z - z0) / (z1 - z0)
                return c00 * (1 - u) * (1 - v) + c10 * u * (1 - v) + c01 * (1 - u) * v + c11 * u * v
            bt = block_type(x0, x1, z0, z1)
            streets = {'N': jj - 1 >= 0, 'S': jj < len(ZS), 'W': ii - 1 >= 0, 'E': ii < len(XS)}
            # plinth top (sidewalk ring + interior)
            ix0, ix1 = x0 + (SWW if streets['W'] else 0), x1 - (SWW if streets['E'] else 0)
            iz0, iz1 = z0 + (SWW if streets['N'] else 0), z1 - (SWW if streets['S'] else 0)
            XL = _uniq(sorted({x0, ix0, ix1, x1}))
            ZL = _uniq(sorted({z0, iz0, iz1, z1}))
            inner = {'urban': 'patios', 'park': 'parque', 'field': 'campo', 'mixed': 'campo'}[bt]
            for a in range(len(XL) - 1):
                for b in range(len(ZL) - 1):
                    xa, xb, za, zb = XL[a], XL[a + 1], ZL[b], ZL[b + 1]
                    isin = ix0 - 1e-6 <= xa and xb <= ix1 + 1e-6 and iz0 - 1e-6 <= za and zb <= iz1 + 1e-6
                    m = M[inner] if isin else M['acera2']
                    gacc.poly([(xa, H(xa, zb), zb), (xb, H(xb, zb), zb), (xb, H(xb, za), za), (xa, H(xa, za), za)], m,
                              n=(0, 1, 0))
            # curb faces / outer skirts
            for (side, p, q) in (('N', (x1, z0), (x0, z0)), ('S', (x0, z1), (x1, z1)), ('W', (x0, z0), (x0, z1)),
                                 ('E', (x1, z1), (x1, z0))):
                nv = {'N': (0, 0, -1), 'S': (0, 0, 1), 'W': (-1, 0, 0), 'E': (1, 0, 0)}[side]
                if streets[side]:
                    if side in 'NS':
                        jr = jj - 1 if side == 'N' else jj
                        ra, rb = lv_ew(jr, p[0]), lv_ew(jr, q[0])
                    else:
                        ir = ii - 1 if side == 'W' else ii
                        ra, rb = lv_ns(ir, p[1]), lv_ns(ir, q[1])
                    gacc.poly([(p[0], ra - 0.02, p[1]), (q[0], rb - 0.02, q[1]), (q[0], H(*q), q[1]), (p[0], H(*p), p[1])],
                              M['bord'], n=nv, v0=0.0)
                else:
                    gacc.poly([(p[0], H(*p) - 8.0, p[1]), (q[0], H(*q) - 8.0, q[1]), (q[0], H(*q), q[1]),
                               (p[0], H(*p), p[1])], M['tierra'], n=nv, v0=0.0)
            # houses
            dist = math.hypot((x0 + x1) / 2, (z0 + z1) / 2 - 10)
            if bt == 'urban':
                rows_houses(hacc if dist < 150 else hacc2, rng, ix0, ix1, iz0, iz1, H, streets, dist)
                trees_in(tacc, rng, ix0 + 14, ix1 - 14, iz0 + 14, iz1 - 14, H, int((ix1 - ix0) * (iz1 - iz0) / 900))
            elif bt == 'park':
                trees_in(tacc, rng, ix0 + 3, ix1 - 3, iz0 + 3, iz1 - 3, H, int((ix1 - ix0) * (iz1 - iz0) / 160),
                         big=True)
                rows_houses(hacc, rng, ix0, ix1, iz0, iz1, H, {'N': False, 'S': streets['S'], 'W': False,
                                                                'E': streets['E']}, dist, depth=(9, 12))
            elif bt == 'mixed':
                rows_houses(hacc2, rng, ix0, ix1, iz0, iz1, H, {k: v and k in 'NW' for k, v in streets.items()}, dist)
                trees_in(tacc, rng, ix0 + 20, ix1 - 20, iz0 + 20, iz1 - 20, H, 14)
            else:
                for k in range(3):
                    fx, fz = rng.uniform(ix0 + 15, ix1 - 15), rng.uniform(iz0 + 15, iz1 - 15)
                    far_house(hacc2, rng, fx - 5, fx + 5, fz - 4, fz + 4, H(fx, fz), rng.choice([1, 2]), 'S',
                              parapet=False)
                trees_in(tacc, rng, ix0 + 5, ix1 - 5, iz0 + 5, iz1 - 5, H, 22, rows=True)
    gacc.done()
    hacc.done()
    hacc2.done()
    tacc.done()


def far_house(acc, rng, x0, x1, z0, z1, yg, floors, front, parapet=True, col=None, nb=None):
    """box house: walls with the window-band material (UV v from the ground floor), roof deck with
    a parapet ring; nb=(h_left, h_right) heights of row neighbours -> only exposed side strips."""
    col = col or rng.choice(FAR_COLS)
    fm = far_mat(col)
    yb = yg - 0.6
    ht = yg + floors * 3.0 + (0.2 if floors > 1 else 0.35)
    par = 0.6 if parapet else 0.0
    yt = ht + par
    F = {}
    for side in 'SNEW':
        Fr, L = frame_side(x0, z0, x1, z1, side)
        F[side] = (Fr, L)
    roof_kind = 'flat'
    if floors <= 2 and rng.random() < 0.22:
        roof_kind = 'hip'
        yt = ht
    for side, (Fr, L) in F.items():
        lo = yb
        if nb is not None and side in nb:
            hn = nb[side]
            if hn is None:
                lo = yb
            elif hn >= yt - 0.05:
                continue
            else:
                lo = max(yb, hn)
        uo = rng.uniform(0, 3.1)
        acc.poly([Fr.p(0, lo), Fr.p(L, lo), Fr.p(L, yt), Fr.p(0, yt)], fm,
                 uvs=[(uo, lo - yg), (uo + L, lo - yg), (uo + L, yt - yg), (uo, yt - yg)], n=Fr.n3())
    if roof_kind == 'hip':
        hip_roof(acc, x0, x1, z0, z1, ht, 0.3, 0.5, M['teja'], fm)
        return yt
    rm = M[rng.choice(['azotea_g', 'azotea_r', 'azotea_t', 'azotea_b', 'azotea_g'])]
    if parapet:
        pt = 0.2
        a0, a1, b0, b1 = x0 + pt, x1 - pt, z0 + pt, z1 - pt
        acc.poly([(a0, ht, b1), (a1, ht, b1), (a1, ht, b0), (a0, ht, b0)], rm, n=(0, 1, 0))
        for (p, q, nn) in (((a0, b1), (a1, b1), (0, 0, -1)), ((a1, b0), (a0, b0), (0, 0, 1)),
                           ((a1, b1), (a1, b0), (-1, 0, 0)), ((a0, b0), (a0, b1), (1, 0, 0))):
            acc.poly([(p[0], ht, p[1]), (q[0], ht, q[1]), (q[0], yt, q[1]), (p[0], yt, p[1])], fm, n=nn,
                     uvs=[(0, 0), (1, 0), (1, 0.1), (0, 0.1)])
        for (p, q, r, s) in (((x0, z1), (x1, z1), (a1, b1), (a0, b1)), ((x1, z0), (x0, z0), (a0, b0), (a1, b0)),
                             ((x1, z1), (x1, z0), (a1, b0), (a1, b1)), ((x0, z0), (x0, z1), (a0, b1), (a0, b0))):
            acc.poly([(p[0], yt, p[1]), (q[0], yt, q[1]), (r[0], yt, r[1]), (s[0], yt, s[1])], M['alb'], n=(0, 1, 0))
    else:
        acc.poly([(x0, yt, z1), (x1, yt, z1), (x1, yt, z0), (x0, yt, z0)], rm, n=(0, 1, 0))
    if rng.random() < 0.45:
        tx, tz = rng.uniform(x0 + 1, x1 - 1), rng.uniform(z0 + 1, z1 - 1)
        r = 0.5
        acc.lathe([(r, 0.0), (r, 1.0), (0.0, 1.08)], M[rng.choice(['dep_n', 'dep_n', 'dep_b'])], (tx, ht, tz),
                  axis='y', n=6)
    return yt


def rows_houses(acc, rng, ix0, ix1, iz0, iz1, H, streets, dist, depth=(9.0, 13.0)):
    par = dist < 125
    W, D_ = ix1 - ix0, iz1 - iz0
    dN = rng.uniform(*depth) if streets['N'] else 0.0
    dS = rng.uniform(*depth) if streets['S'] else 0.0
    dN, dS = min(dN, D_ * 0.45), min(dS, D_ * 0.45)

    def row(axis, a0, a1, c0, c1, front):
        u = a0
        prev = None
        hs = []
        while u < a1 - 3.0:
            w = rng.uniform(6.5, 12.5)
            if a1 - (u + w) < 5.0:
                w = a1 - u
            if rng.random() < 0.07:
                u += w
                prev = None
                continue
            floors = rng.choices([1, 2, 3], [0.3, 0.55, 0.15])[0]
            if axis == 'x':
                bx0_, bx1_, bz0_, bz1_ = u, u + w, c0, c1
            else:
                bx0_, bx1_, bz0_, bz1_ = c0, c1, u, u + w
            yg = min(H(bx0_, bz0_), H(bx1_, bz0_), H(bx0_, bz1_), H(bx1_, bz1_))
            hs.append((bx0_, bx1_, bz0_, bz1_, yg, floors))
            u += w
        # neighbour heights for exposed side strips
        tops = [h[4] + h[5] * 3.0 + (0.2 if h[5] > 1 else 0.35) + (0.6 if par else 0.0) for h in hs]
        for k, (bx0_, bx1_, bz0_, bz1_, yg, floors) in enumerate(hs):
            nbh = {}
            if axis == 'x':
                lk, rk = ('W', 'E')
                touch_l = k > 0 and abs(hs[k - 1][1] - bx0_) < 1e-6
                touch_r = k < len(hs) - 1 and abs(hs[k + 1][0] - bx1_) < 1e-6
            else:
                lk, rk = ('N', 'S')
                touch_l = k > 0 and abs(hs[k - 1][3] - bz0_) < 1e-6
                touch_r = k < len(hs) - 1 and abs(hs[k + 1][2] - bz1_) < 1e-6
            if touch_l:
                nbh[lk] = tops[k - 1]
            if touch_r:
                nbh[rk] = tops[k + 1]
            far_house(acc, rng, bx0_, bx1_, bz0_, bz1_, yg, floors, front, parapet=par, nb=nbh)
    if streets['N']:
        row('x', ix0, ix1, iz0, iz0 + dN, 'N')
    if streets['S']:
        row('x', ix0, ix1, iz1 - dS, iz1, 'S')
    dW = rng.uniform(*depth) if streets['W'] else 0.0
    dE = rng.uniform(*depth) if streets['E'] else 0.0
    if streets['W']:
        row('z', iz0 + dN + 0.5, iz1 - dS - 0.5, ix0, ix0 + dW, 'W')
    if streets['E']:
        row('z', iz0 + dN + 0.5, iz1 - dS - 0.5, ix1 - dE, ix1, 'E')


ICO = None


def _ico():
    t = (1 + 5 ** 0.5) / 2
    vs = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
          (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    L = math.sqrt(1 + t * t)
    vs = [(a / L, b / L, c / L) for a, b, c in vs]
    fs = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
          (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
          (8, 6, 7), (9, 8, 1)]
    return vs, fs


def far_tree(acc, rng, x, y, z, r, h):
    vs, fs = _ico()
    jit = [(rng.uniform(0.85, 1.15)) for _ in vs]
    P = [(x + a * r * j, y + h * 0.55 + b * h * 0.5 * j, z + c * r * j) for (a, b, c), j in zip(vs, jit)]
    m = M['arbol'] if rng.random() < 0.7 else M['arbol2']
    for f in fs:
        pts = [P[i] for i in f]
        cx_ = sum(p[0] for p in pts) / 3 - x
        cy_ = sum(p[1] for p in pts) / 3 - (y + h * 0.55)
        cz_ = sum(p[2] for p in pts) / 3 - z
        acc.poly(pts, m, n=(cx_, cy_, cz_))
    acc.box(x - 0.15, x + 0.15, y - 0.2, y + h * 0.3, z - 0.15, z + 0.15, M['poste'], skip=('-y', '+y'))


def trees_in(acc, rng, x0, x1, z0, z1, H, n, big=False, rows=False):
    if x1 - x0 < 2 or z1 - z0 < 2 or n <= 0:
        return
    for k in range(n):
        if rows:
            zz = z0 + (z1 - z0) * (k % 4 + 0.5) / 4
            x, z = rng.uniform(x0, x1), zz + rng.uniform(-1, 1)
        else:
            x, z = rng.uniform(x0, x1), rng.uniform(z0, z1)
        r = rng.uniform(2.5, 4.5) if big else rng.uniform(1.8, 3.4)
        far_tree(acc, rng, x, H(x, z), z, r, r * rng.uniform(1.6, 2.2))


def make_ctx_mats():
    mt = lambda key, name, **kw: M.__setitem__(key, material('ent_' + name, atlas='ext', **kw))
    mt('acera2', 'acera_lejos', base=lambda nb: _paving(nb, '#aca79d', 0.4, 0.4, '#7c776d'), rough=0.85)
    mt('patios', 'patios', rough=0.95, base=lambda nb: nb.ramp(nb.noise(nb.pos(), 0.08, 4, 0.6),
                                                                [(0.0, '#5b6a3a'), (0.35, '#7d7650'),
                                                                 (0.55, '#9b9583'), (0.75, '#6e7a45'),
                                                                 (1.0, '#8a6f55')]))
    mt('parque', 'parque', rough=0.95, base=lambda nb: _lawn(nb, '#4f6a2f', '#768f45', 0.35))
    mt('campo', 'campo', rough=0.95, base=_fields)
    mt('arbol', 'arbol_lejos', rough=0.9, base=lambda nb: nb.mix(nb.maprange(nrm_up(nb), -0.5, 0.9), '#2c3d1f',
                                                                 '#5c7536'))
    mt('arbol2', 'arbol_lejos2', rough=0.9, base=lambda nb: nb.mix(nb.maprange(nrm_up(nb), -0.5, 0.9), '#34452a',
                                                                   '#6f7c45'))
    mt('tubo', 'bajante', base=lambda nb: _plastic(nb, '#8c8b86', 0.3), rough=0.5)


def _fields(nb):
    """La Vega farmland: parcels of crops / ploughed soil / dry grass with furrows."""
    p = nb.pos()
    uv = nb.uv()
    cell = nb.voronoi(nb.math_v(p, (1.0, 0.6, 1.0), 'MULTIPLY'), 0.028, 0.8, out='Color')
    c = nb.ramp(nb.sep(cell)[0], [(0.0, '#5f7434'), (0.25, '#7b6b4a'), (0.45, '#a29563'), (0.65, '#566d2e'),
                                  (0.82, '#8a7350'), (1.0, '#6f8a3c')], 'CONSTANT')
    fur = nb.wave(p, 0.9, 0.0, 0.0, 'BANDS', 'X')
    c = nb.mix(nb.maprange(fur, 0.3, 0.7, 0.0, 0.18), c, '#3f3a2c')
    edge = nb.voronoi(nb.math_v(p, (1.0, 0.6, 1.0), 'MULTIPLY'), 0.028, 0.8, feature='DISTANCE_TO_EDGE')
    c = nb.mix(nb.maprange(edge, 0.03, 0.0, 0.0, 0.8), c, '#46552b')
    return nb.mix(nb.maprange(nb.noise(p, 0.05, 3), 0.4, 0.7, 0.0, 0.3), c, '#8f8a6a')
# =============================================================================================
# build
# =============================================================================================
def build():
    lib.seed(91)
    M.clear()
    del GARDENS[:], CLIMB[:], STREET_TREES[:]
    make_mats()
    make_nb_mats()
    make_ctx_mats()
    # --- our street
    street()
    car()
    car(pos=(-13.0, SY, 25.42), col='#b9bab6', tag='_2', lod=2)      # silver, far lane
    farola(LAMP[0], LAMP[1], light=True, watts=110.0, name='ent_farola')
    farola(-22.0, 27.05, light=True, watts=90.0, name='ent_farola_b')
    farola(30.4, 20.25, light=True, watts=90.0, name='ent_farola_c')
    furniture()
    # --- neighbours: detailed (Tier A) and generated (Tier B)
    A = Acc('ent_vecinos', dens=0.25)            # E1 / W1, seen over our side walls
    A2 = Acc('ent_vecinos_2', dens=0.13)         # north + across
    D = Acc('ent_vecinos_suelo', dens=0.1)
    # canal-tile eaves (real tile geometry): own accumulators so the ridges get enough texels
    ALERO_ACC.clear()
    ALERO_ACC['ent_vecinos'] = AL = Acc('ent_vecinos_alero', dens=0.8)
    ALERO_ACC['ent_vecinos_2'] = AL2 = Acc('ent_vecinos_alero_2', dens=0.3)
    nb_east1(A, D)
    nb_west1(A, D)
    nb_north(A2, D)
    nb_across(A2, D)
    B = Acc('ent_vecinos_b', dens=0.07)
    DB = Acc('ent_vecinos_b_suelo', dens=0.1)    # >= bake VTX_DENS: into the atlas, not per vertex
    near_rest(B, DB)
    for acc in (A, A2, D, B, DB, AL, AL2):
        acc.done()
    # --- the town around
    near_perimeter()
    roads()
    town()
    lib.NOTES['calle'] = {'road_y': SY, 'sidewalk_y': SWY, 'road_z': [RD_Z0, RD_Z1],
                          'sidewalk_z': [SW_Z0, SW_Z1], 'far_sidewalk_z': [FS_Z0, FS_Z1]}
    lib.NOTES['neighbour_gardens'] = [list(g) for g in GARDENS]
    lib.NOTES['street_trees'] = [list(t) for t in STREET_TREES]
    lib.NOTES['wall_climbers'] = [list(c) for c in CLIMB]
