"""m_jardin - the garden inside the plot walls (prefix jar_). Follows build/DISENO.md.

Ground (lawn with organic edge, terracotta patio, picon beds with curbs, soil beds with lava rocks),
garden walls + street wall with copings, gate pillars + dark board gate, raised deck + wooden steps
with dark railings, LED post caps, warm string bulbs on the railings, spike spots, the yellow Buddha,
cast-iron benches, dark glazed urns, terracotta pots (rims -> lib.NOTES['pots']).
Everything is authored in WEB coordinates (x east, y up, z south)."""
import math
import random
import bmesh
from mathutils import Vector
import lib
from lib import V, PI, material, box, cyl, lamp, add_glow

RNG = random.Random(4242)


def rr(a, b):
    return RNG.uniform(a, b)


# ground levels (web y)
Y_PATIO, Y_LAWN, Y_PICON, Y_SOIL = 0.048, 0.026, 0.038, 0.032
DECK_Y = 1.16                      # deck (tiled landing) top
GW_H, SW_H = 1.70, 2.60            # side / street wall height
SW_Z0, SW_Z1 = 19.45, 19.76        # street wall faces (garden / street); street side buried 1 cm in sidewalk
STREET_Y = 1.30                    # street-side faces start a little below the sidewalk top (1.33)
GATE_X0, GATE_X1 = 2.95, 4.25
POSTS_X = (2.6, 4.6)
RISE = DECK_Y / 5.0                # 5 rises from the lawn to the deck
TREAD_T = 0.035

# soil beds carved out of the lawn (x, z, r): palm by the steps, cycas, lemon tree
SOIL_BEDS = [(1.45, 17.75, 0.62), (1.9, 15.2, 0.72), (-4.95, 18.05, 0.58)]
# picon beds (x0, z0, x1, z1) - exact edges (walls at +-6.45 / -6.8 / 19.45)
PICON = [(-6.45, -6.8, -4.25, 5.6), (-6.45, 5.6, -5.8, 19.45), (5.75, -6.8, 6.45, 8.2), (4.6, 15.85, 6.45, 19.45)]
# house + porch footprint (exact)
HOUSE = [(-3.7, -6.5), (3.7, -6.5), (3.7, -1.5), (3.9, -1.5), (3.9, 5.5), (-3.9, 5.5), (-3.9, 2.1), (-3.7, 2.1)]
# benches (x, z, ry, ground y); local back at +z, the sitter faces -z
BENCHES = [(-1.0, 18.72, 0.0, Y_LAWN), (5.15, 12.4, PI / 2, Y_PATIO), (-3.2, 12.6, 0.28, Y_LAWN)]


# ================================================================================================
# small geometry helpers
# ================================================================================================
def mk(name, bm, mats, kind='bake', dens=1.0, smooth=False, uv=True):
    """bmesh in Blender world coords -> object at the origin."""
    if uv and not bm.loops.layers.uv.get('UVMap'):
        lib.uv_box(bm)
    return lib._new_obj(name, bm, mats, 0, 0, 0, 0, kind, 'base', dens, 'Escena', smooth=smooth)


def area2(pts):
    """signed area of a web (x, z) polygon measured in Blender XY (x, -z)."""
    a = 0.0
    for i in range(len(pts)):
        x0, z0 = pts[i]
        x1, z1 = pts[(i + 1) % len(pts)]
        a += x0 * (-z1) - x1 * (-z0)
    return a / 2


def ccw(pts):
    return list(pts) if area2(pts) > 0 else list(reversed(pts))


def offset_poly(pts, d):
    """miter offset of a (x, z) polygon; d > 0 grows it."""
    P = ccw(pts)
    n = len(P)
    out = []
    for i in range(n):
        ax, az = P[i - 1]
        bx, bz = P[i]
        cx, cz = P[(i + 1) % n]
        # blender 2D: (x, y=-z); for a CCW polygon outward normal of edge (dx, dy) is (dy, -dx)

        def nrm(px, pz, qx, qz):
            dx, dy = qx - px, -(qz - pz)
            L = math.hypot(dx, dy) or 1.0
            return dy / L, -dx / L
        n1 = nrm(ax, az, bx, bz)
        n2 = nrm(bx, bz, cx, cz)
        mx, my = n1[0] + n2[0], n1[1] + n2[1]
        L = math.hypot(mx, my) or 1.0
        mx, my = mx / L, my / L
        c = max(0.35, mx * n1[0] + my * n1[1])
        out.append((bx + mx * d / c, bz - my * d / c))
    return out


def inside(pts, x, z):
    c = False
    n = len(pts)
    for i in range(n):
        x0, z0 = pts[i]
        x1, z1 = pts[i - 1]
        if (z0 > z) != (z1 > z) and x < (x1 - x0) * (z - z0) / (z1 - z0) + x0:
            c = not c
    return c


def seg_dist(px, pz, ax, az, bx, bz):
    dx, dz = bx - ax, bz - az
    L2 = dx * dx + dz * dz
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / L2))
    return math.hypot(px - ax - t * dx, pz - az - t * dz)


def poly_dist(pts, x, z):
    return min(seg_dist(x, z, *pts[i - 1], *pts[i]) for i in range(len(pts)))


def poly_prism(pts, y0, y1, mats, name, top=True, bottom=True, keep_side=None, dens=1.0, kind='bake'):
    """vertical extrusion of a web (x, z) polygon; material 0 = top/bottom, 1 = sides (if 2 given)."""
    P = ccw(pts)
    bm = bmesh.new()
    lo = [bm.verts.new(V(x, y0, z)) for x, z in P]
    hi = [bm.verts.new(V(x, y1, z)) for x, z in P]
    n = len(P)
    ml = mats if isinstance(mats, (list, tuple)) else [mats]
    si = 1 if len(ml) > 1 else 0
    if top:
        bm.faces.new(hi)
    if bottom:
        bm.faces.new(list(reversed(lo)))
    for i in range(n):
        j = (i + 1) % n
        if keep_side and not keep_side(P[i], P[j]):
            continue
        f = bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
        f.material_index = si
    bm.normal_update()
    return mk(name, bm, ml, kind=kind, dens=dens)


def slab_ring(outer, inner, y0, y1, mat, name, dens=1.0, keep_side=None):
    """coping-style slab: top ngon (outer), sides, and underside only between outer and inner
    outlines (same vertex count; inner = the wall it sits on)."""
    O = ccw(outer)
    flip = area2(outer) <= 0
    I = list(reversed(inner)) if flip else list(inner)
    bm = bmesh.new()
    lo = [bm.verts.new(V(x, y0, z)) for x, z in O]
    hi = [bm.verts.new(V(x, y1, z)) for x, z in O]
    il = [bm.verts.new(V(x, y0, z)) for x, z in I]
    n = len(O)
    bm.faces.new(hi)
    for i in range(n):
        j = (i + 1) % n
        if not keep_side or keep_side(O[i], O[j]):
            bm.faces.new((lo[i], lo[j], hi[j], hi[i]))
        a = abs(area2([I[i], I[j], O[j], O[i]]))
        if a > 1e-5:
            bm.faces.new((il[i], il[j], lo[j], lo[i]))
    bm.normal_update()
    for f in bm.faces:
        if abs(f.normal.z) > 0.5 and f.calc_center_median().z < y0 + 1e-4 and f.normal.z > 0:
            f.normal_flip()
    ob = mk(name, bm, [mat], dens=dens)
    lib.bevel_obj(ob, 0.006, 1)
    return ob


def rect_pts(x0, z0, x1, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def quad(bm, pts, want):
    vs = [bm.verts.new(p) for p in pts]
    f = bm.faces.new(vs)
    f.normal_update()
    if f.normal.dot(want) < 0:
        f.normal_flip()
    return f


def sec_rect(w, h, ch=0.0):
    """rectangle section (a across, b up) centred, chamfer ch."""
    a, b = w / 2, h / 2
    if ch <= 0:
        return [(-a, -b), (a, -b), (a, b), (-a, b)]
    return [(-a + ch, -b), (a - ch, -b), (a, -b + ch), (a, b - ch), (a - ch, b), (-a + ch, b), (-a, b - ch),
            (-a, -b + ch)]


def sec_circle(r, n=8):
    return [(math.cos(2 * PI * i / n) * r, math.sin(2 * PI * i / n) * r) for i in range(n)]


def sweep_bm(bm, pts, sec, mat_idx=0, side=None, up=(0, 1, 0), caps=True, smooth=False, miter=False):
    """Extrude section `sec` [(a, b)] along web points `pts`. a runs along the binormal (side), b along
    the normal (up-ish). side: fixed binormal (web) for planar paths. Writes metre UVs (u along path)."""
    P = [Vector(p) for p in pts]
    n = len(P)
    uvl = bm.loops.layers.uv.get('UVMap') or bm.loops.layers.uv.new('UVMap')
    rings = []
    s_len = [0.0]
    for i in range(1, n):
        s_len.append(s_len[-1] + (P[i] - P[i - 1]).length)
    upv = Vector(up)
    for i in range(n):
        if i == 0:
            t = (P[1] - P[0]).normalized()
        elif i == n - 1:
            t = (P[-1] - P[-2]).normalized()
        else:
            t1 = (P[i] - P[i - 1]).normalized()
            t2 = (P[i + 1] - P[i]).normalized()
            t = (t1 + t2)
            t = t.normalized() if t.length > 1e-6 else t2
        sc = 1.0
        if miter and 0 < i < n - 1:
            sc = 1.0 / max(0.4, t.dot((P[i] - P[i - 1]).normalized()))
        if side is not None:
            b = Vector(side).normalized()
            nn = t.cross(b).normalized()
            if nn.dot(upv) < 0:
                nn = -nn
        else:
            nn = upv - t * upv.dot(t)
            if nn.length < 1e-5:
                nn = Vector((1, 0, 0)) - t * t.x
            nn.normalize()
            b = nn.cross(t).normalized()
        ring = [bm.verts.new(V(*(P[i] + b * (a * sc) + nn * bb))) for a, bb in sec]
        rings.append(ring)
    m = len(sec)
    per = [0.0]
    for k in range(1, m + 1):
        a0, b0 = sec[k - 1]
        a1, b1 = sec[k % m]
        per.append(per[-1] + math.hypot(a1 - a0, b1 - b0))
    faces = []
    for i in range(n - 1):
        for k in range(m):
            k2 = (k + 1) % m
            f = bm.faces.new((rings[i][k], rings[i][k2], rings[i + 1][k2], rings[i + 1][k]))
            f.material_index = mat_idx
            f.smooth = smooth
            for l, (u, v) in zip(f.loops, ((s_len[i], per[k]), (s_len[i], per[k + 1]), (s_len[i + 1], per[k + 1]),
                                           (s_len[i + 1], per[k]))):
                l[uvl].uv = (u, v)
            faces.append(f)
    if caps:
        for ring in (rings[0], rings[-1]):
            f = bm.faces.new(ring)
            f.material_index = mat_idx
            for l in f.loops:
                c = l.vert.co
                l[uvl].uv = (c.x + c.z * 0.5, c.y + c.z * 0.5)
            faces.append(f)
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    return faces


def revolve_bm(bm, profile, cx=0.0, cy=0.0, cz=0.0, n=24, seg_mat=None, rmod=None, sx=1.0, sz=1.0,
               close_top=False, top_mat=0, smooth=True):
    """Surface of revolution about web y at (cx, cy, cz). profile [(r, h)] bottom -> top.
    seg_mat[k] = material index of profile segment k. rmod(theta, k) radius multiplier. r = 0 -> pole."""
    uvl = bm.loops.layers.uv.get('UVMap') or bm.loops.layers.uv.new('UVMap')
    rings = []
    for k, (r, h) in enumerate(profile):
        if r < 1e-6:
            v = bm.verts.new(V(cx, cy + h, cz))
            rings.append([v] * n)
            continue
        ring = []
        for i in range(n):
            a = 2 * PI * i / n
            m = rmod(a, k) if rmod else 1.0
            ring.append(bm.verts.new(V(cx + math.cos(a) * r * m * sx, cy + h, cz - math.sin(a) * r * m * sz)))
        rings.append(ring)
    faces = []
    for k in range(len(rings) - 1):
        r0, h0 = profile[k]
        r1, h1 = profile[k + 1]
        rm = max(0.01, (r0 + r1) / 2)
        for i in range(n):
            j = (i + 1) % n
            u0, u1 = 2 * PI * i / n * rm, 2 * PI * (i + 1) / n * rm
            cand = [(rings[k][i], (u0, h0)), (rings[k][j], (u1, h0)), (rings[k + 1][j], (u1, h1)),
                    (rings[k + 1][i], (u0, h1))]
            q = []
            for vv, uv in cand:
                if q and q[-1][0] is vv:
                    continue
                q.append((vv, uv))
            if len(q) > 1 and q[0][0] is q[-1][0]:
                q.pop()
            if len(q) < 3:
                continue
            try:
                f = bm.faces.new([a for a, _ in q])
            except ValueError:
                continue
            f.material_index = seg_mat[k] if seg_mat else 0
            f.smooth = smooth
            for l, (_, uv) in zip(f.loops, q):
                l[uvl].uv = uv
            faces.append(f)
    if close_top and profile[-1][0] > 1e-4:
        f = bm.faces.new(rings[-1])
        f.material_index = top_mat
        for l in f.loops:
            l[uvl].uv = (l.vert.co.x, l.vert.co.y)
        f.normal_update()
        if f.normal.z < 0:
            f.normal_flip()
        faces.append(f)
    return faces


def ellipsoid_bm(bm, c, r, segs=16, rings=10, mat_idx=0, deform=None, ico=0):
    """web centre c, radii r = (rx, ry, rz). deform(local web vec) -> scale factor. ico>0: icosphere."""
    uvl = bm.loops.layers.uv.get('UVMap') or bm.loops.layers.uv.new('UVMap')
    if ico:
        ret = bmesh.ops.create_icosphere(bm, subdivisions=ico, radius=1.0)
    else:
        ret = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
    vs = ret['verts']
    for v in vs:
        lx, ly, lz = v.co.x, v.co.z, -v.co.y          # unit sphere in web axes
        k = deform((lx, ly, lz)) if deform else 1.0
        v.co = V(c[0] + lx * r[0] * k, c[1] + ly * r[1] * k, c[2] + lz * r[2] * k)
    fs = list({f for v in vs for f in v.link_faces})
    for f in fs:
        f.material_index = mat_idx
        f.smooth = True
        for l in f.loops:
            l[uvl].uv = (l.vert.co.x * 1.0 + l.vert.co.y * 0.3, l.vert.co.z)
    return fs


def catenary(p0, p1, sag, n):
    out = []
    for i in range(n + 1):
        t = i / n
        out.append((p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t - sag * 4 * t * (1 - t),
                    p0[2] + (p1[2] - p0[2]) * t))
    return out


# ================================================================================================
# material helpers (node snippets)
# ================================================================================================
def _wn(nb, vec):
    nd = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
    nb.set(nd.inputs['Vector'], vec)
    return nd.outputs['Value']


def _nz(nb):
    return nb.sep(nb.node('ShaderNodeNewGeometry').outputs['Normal'])[2]


def _val(nb, c):
    return nb.math(c, 1.0)


def _tiles(nb, size, joint, off=(0.0, 0.0), vec=None):
    """square tiles in Blender X/Y (horizontal surfaces). Returns masks and per-tile randoms."""
    s = nb.sep(vec if vec is not None else nb.pos())
    u = nb.math(nb.math(s[0], off[0], 'ADD'), 1.0 / size)
    v = nb.math(nb.math(s[1], off[1], 'ADD'), 1.0 / size)
    iu, iv = nb.math(u, 0, 'FLOOR'), nb.math(v, 0, 'FLOOR')
    fu, fv = nb.math(u, iu, 'SUBTRACT'), nb.math(v, iv, 'SUBTRACT')
    du = nb.math(nb.math(fu, nb.math(1.0, fu, 'SUBTRACT'), 'MINIMUM'), size)
    dv = nb.math(nb.math(fv, nb.math(1.0, fv, 'SUBTRACT'), 'MINIMUM'), size)
    d = nb.math(du, dv, 'MINIMUM')
    j = nb.maprange(d, joint * 0.3, joint * 0.75, 1.0, 0.0)
    cell = nb.comb(iu, iv, 0.0)
    return dict(j=j, d=d, r=_wn(nb, cell), r2=_wn(nb, nb.math_v(cell, (3.1, 7.7, 1.3), 'ADD')), cell=cell)


def _wood(nb, stops, scale=55.0, streak=0.35, vec=None):
    """wood grain along UV u (metre UVs, long_u boards). stops = ramp stops dark -> light."""
    uv = vec if vec is not None else nb.uv()
    p = nb.pos()
    vec2 = nb.math_v(uv, nb.math_v(p, (0.61, 1.37, 0.43), 'MULTIPLY'), 'ADD')
    g = nb.wave(vec2, scale, 9.0, 3.0, kind='BANDS', direction='Y')
    fib = nb.noise(nb.math_v(vec2, (2.0, 60.0, 2.0), 'MULTIPLY'), 1.0, 4, 0.6)
    t = nb.math(nb.math(g, 1 - streak), nb.math(fib, streak), 'ADD')
    col = nb.ramp(t, stops)
    big = nb.noise(p, 1.3, 3)
    return nb.hsv(col, 0.5, 1.0, nb.maprange(big, 0.3, 0.7, 0.88, 1.1))


def _render(nb, base, top_y, base_y=0.0, damp=0.5, streak=0.5, blocks=0.0):
    """rough grey render (stipple), tonal variation, streaks below the top, rising damp.
    blocks > 0: faint 40x20 block coursing showing through the thin render."""
    p = nb.pos()
    s = nb.sep(p)
    stip = nb.noise(p, 95.0, 2, 0.6)
    col = nb.ramp(stip, [(0.3, lib_shade(base, 0.88)), (0.5, base), (0.7, lib_shade(base, 1.07))])
    spk = nb.voronoi(p, 36.0, out='Distance')
    col = nb.mix(nb.maprange(spk, 0.0, 0.12, 0.22, 0.0), col, lib_shade(base, 0.68))
    tone = nb.noise(p, 0.45, 3, 0.55)
    col = nb.hsv(col, 0.5, 1.0, nb.maprange(tone, 0.3, 0.7, 0.9, 1.07))
    if blocks:
        nrm = nb.sep(nb.node('ShaderNodeNewGeometry').outputs['Normal'])
        hcoord = nb.math(nb.math(s[0], nb.math(nrm[1], 0, 'ABSOLUTE')),
                         nb.math(s[1], nb.math(nrm[0], 0, 'ABSOLUTE')), 'ADD')
        bv = nb.comb(hcoord, nb.math(s[2], base_y + 0.003, 'SUBTRACT'), 0.0)
        mort = nb.brick(bv, '#000000', '#000000', '#ffffff', scale=1.0, mortar_size=0.008, w=0.4, h=0.2,
                        offset=0.5, smooth=0.6, out='Factor')
        col = nb.mix(nb.math(mort, blocks), col, lib_shade(base, 0.78))
    # vertical streaks below the coping
    st = nb.noise(nb.math_v(p, (26.0, 26.0, 0.8), 'MULTIPLY'), 1.0, 3, 0.6)
    topm = nb.maprange(s[2], top_y - 1.1, top_y - 0.04, 0.0, 1.0)
    sm = nb.math(nb.maprange(st, 0.5, 0.72, 0.0, streak), topm)
    col = nb.mix(sm, col, lib_shade(base, 0.55))
    # rising damp / splash at the foot (with a ragged edge)
    rag = nb.noise(nb.math_v(p, (3.0, 3.0, 1.0), 'MULTIPLY'), 2.0, 3)
    h = nb.math(nb.math(s[2], base_y, 'SUBTRACT'), nb.math(rag, 0.25), 'SUBTRACT')
    dm = nb.maprange(h, 0.05, 0.42, damp, 0.0)
    col = nb.mix(dm, col, '#4a4a3c')
    return col


def lib_shade(h, k):
    h = h.lstrip('#')
    c = [max(0, min(255, int(int(h[i:i + 2], 16) * k))) for i in (0, 2, 4)]
    return '#%02x%02x%02x' % tuple(c)


# ================================================================================================
# materials
# ================================================================================================
def materials():
    M = {}

    def patio(nb):
        p = nb.pos()
        t = _tiles(nb, 0.33, 0.022, off=(0.115, 0.055))         # ~2 cm grout: >=2 texels at bake res
        tile = nb.ramp(t['r'], [(0.0, '#a97055'), (0.35, '#b57a5e'), (0.7, '#bf8465'), (1.0, '#c68a6a')])
        mot = nb.noise(p, 7.0, 4, 0.6)
        tile = nb.mix(nb.maprange(mot, 0.35, 0.72, 0.0, 0.4), tile, '#cf9576')
        fine = nb.noise(p, 45.0, 2)
        tile = nb.hsv(tile, 0.5, 1.0, nb.maprange(fine, 0.3, 0.7, 0.93, 1.06))
        st = nb.noise(p, 0.8, 4, 0.6)
        tile = nb.mix(nb.maprange(st, 0.56, 0.72, 0.0, 0.42), tile, '#7a5444')
        tile = nb.mix(nb.maprange(t['r2'], 0.9, 0.92, 0.0, 0.3), tile, '#8a5c4a')             # stained tiles
        ck = nb.math(nb.math(nb.noise(p, 2.4, 3, 0.5, distort=0.3), 0.5, 'SUBTRACT'), 0, 'ABSOLUTE')
        crack = nb.math(nb.maprange(ck, 0.0, 0.01, 1.0, 0.0), nb.maprange(t['r2'], 0.955, 0.96, 0.0, 1.0))
        tile = nb.mix(crack, tile, '#3a2318')                                                   # cracked tiles
        tile = nb.mix(nb.maprange(t['d'], 0.003, 0.03, 0.3, 0.0), tile, '#7a5644')               # grimy edges
        jc = nb.mix(nb.maprange(nb.noise(p, 1.4, 3), 0.42, 0.66, 0.0, 1.0), '#6e675c', '#4a4636')   # dark grout
        col = nb.mix(t['j'], tile, jc)
        return nb.mix(nb.maprange(_nz(nb), 0.3, 0.7, 1.0, 0.0), col, '#7a5644')
    M['patio'] = material('jar_patio', base=patio, rough=0.75)

    def grass(nb):
        p = nb.pos()
        big = nb.noise(p, 0.3, 3, 0.55)
        col = nb.ramp(big, [(0.25, '#516d2c'), (0.45, '#5f7d35'), (0.62, '#6d8a3d'), (0.8, '#7c9545')])
        clump = nb.noise(p, 2.3, 4, 0.6)
        col = nb.hsv(col, 0.5, 1.0, nb.maprange(clump, 0.3, 0.7, 0.86, 1.1))
        b = _val(nb, nb.voronoi(p, 150.0, out='Color'))
        blade = nb.ramp(b, [(0.0, '#3b5522'), (0.35, '#557530'), (0.7, '#6f8e3b'), (0.9, '#8ea54d'),
                            (1.0, '#b2a866')])
        col = nb.mix(0.45, col, blade)
        st = nb.noise(nb.math_v(p, (260.0, 260.0, 260.0), 'MULTIPLY'), 1.0, 2, 0.5)
        col = nb.hsv(col, 0.5, 1.0, nb.maprange(st, 0.3, 0.7, 0.84, 1.14))
        col = nb.hsv(col, 0.488, 0.86, 1.0)                     # less 'billiard-table' green, a touch olive
        wear = nb.math(nb.attr('jar_wear', 'Factor'), nb.maprange(nb.noise(p, 3.0, 4, 0.6), 0.3, 0.7, 0.35, 1.25))
        dryn = nb.maprange(nb.noise(p, 0.5, 4, 0.62), 0.46, 0.72, 0.0, 0.85)
        dry = nb.math(nb.math(dryn, wear, 'ADD'), 1.0, 'MINIMUM')
        drycol = nb.ramp(b, [(0.0, '#7a7840'), (0.5, '#9d955a'), (1.0, '#bcae72')])
        col = nb.mix(nb.maprange(dry, 0.1, 0.95, 0.0, 0.8), col, drycol)
        bare = nb.math(wear, nb.math(1.0, b, 'SUBTRACT'))
        col = nb.mix(nb.maprange(bare, 0.55, 0.85, 0.0, 0.7), col, '#7a6443')
        return nb.mix(nb.maprange(_nz(nb), 0.3, 0.7, 1.0, 0.0), col, '#4b3c2b')
    M['grass'] = material('jar_cesped', base=grass, rough=0.95)

    def picon(nb):
        p = nb.pos()
        r1 = _val(nb, nb.voronoi(p, 85.0, out='Color'))
        e1 = nb.voronoi(p, 85.0, feature='DISTANCE_TO_EDGE')
        r2 = _val(nb, nb.voronoi(p, 34.0, out='Color'))
        grain = nb.ramp(r1, [(0.0, '#15110e'), (0.35, '#271f1a'), (0.6, '#382720'), (0.8, '#553224'),
                             (0.93, '#6b4534'), (1.0, '#77716b')])
        bigc = nb.ramp(r2, [(0.0, '#1d1814'), (0.6, '#2f241d'), (1.0, '#4a2f23')])
        col = nb.mix(nb.maprange(nb.noise(p, 5.0), 0.4, 0.62, 0.0, 1.0), grain, bigc)
        col = nb.hsv(col, 0.5, 1.0, nb.maprange(e1, 0.0, 0.14, 0.45, 1.05))
        dust = nb.maprange(nb.noise(p, 1.1, 3), 0.5, 0.75, 0.0, 0.28)
        return nb.mix(dust, col, '#5c554d')
    M['picon'] = material('jar_picon', base=picon, rough=1.0)

    def soil(nb):
        p = nb.pos()
        r1 = _val(nb, nb.voronoi(p, 60.0, out='Color'))
        col = nb.ramp(r1, [(0.0, '#2d2219'), (0.5, '#43331f'), (0.85, '#5a4630'), (1.0, '#7d6440')])
        lv = nb.maprange(nb.noise(p, 9.0, 3), 0.62, 0.7, 0.0, 0.7)
        col = nb.mix(lv, col, '#7a5a35')                       # dry leaves / bark bits
        return nb.hsv(col, 0.5, 1.0, nb.maprange(nb.noise(p, 1.0), 0.3, 0.7, 0.85, 1.1))
    M['soil'] = material('jar_tierra', base=soil, rough=1.0)

    def curb(nb):
        p = nb.pos()
        col = nb.ramp(nb.noise(p, 30.0, 3), [(0.3, '#8a857b'), (0.5, '#9d988d'), (0.7, '#aaa497')])
        col = nb.mix(nb.maprange(nb.noise(p, 1.6, 3), 0.55, 0.72, 0.0, 0.5), col, '#5f5d4c')
        return col
    M['curb'] = material('jar_bordillo', base=curb, rough=0.9)

    M['muro'] = material('jar_muro', base=lambda nb: _render(nb, '#a4a49f', GW_H, blocks=0.2), rough=0.95)
    M['muro_calle'] = material('jar_muro_calle', base=lambda nb: _render(nb, '#80817f', SW_H, damp=0.45, blocks=0.15),
                               rough=0.95)
    M['muro_ext'] = material('jar_muro_ext', base=lambda nb: _render(nb, '#b5b2a9', SW_H, base_y=1.33,
                                                                       damp=0.4), rough=0.95)
    M['pilar'] = material('jar_pilar', base=lambda nb: _render(nb, '#c2bfb7', 3.35, damp=0.3, streak=0.4),
                          rough=0.95)

    def coping(nb):
        p = nb.pos()
        uv = nb.uv()
        col = nb.ramp(nb.noise(p, 25.0, 3), [(0.3, '#a29d92'), (0.5, '#b4afa4'), (0.7, '#c0bbb0')])
        lich = nb.maprange(_val(nb, nb.voronoi(p, 9.0, out='Color')), 0.9, 0.93, 0.0, 0.5)
        col = nb.mix(nb.math(lich, nb.maprange(nb.noise(p, 2.0), 0.5, 0.6, 0.0, 1.0)), col, '#4d4c40')
        col = nb.mix(nb.maprange(nb.noise(p, 0.9, 3), 0.55, 0.75, 0.0, 0.45), col, '#6f6c62')
        u = nb.sep(uv)[0]
        fu = nb.math(nb.math(u, 0.5, 'DIVIDE'), 1.0, 'FRACT')
        jm = nb.maprange(nb.math(nb.math(fu, 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'), 0.485, 0.495, 0.0, 1.0)
        return nb.mix(jm, col, '#6a665d')
    M['albardilla'] = material('jar_albardilla', base=coping, rough=0.9)

    def deck_tiles(nb):
        p = nb.pos()
        t = _tiles(nb, 0.30, 0.006, off=(0.08, 0.02))
        tile = nb.ramp(t['r'], [(0.0, '#b88f5c'), (0.4, '#c69c66'), (0.75, '#cfa771'), (1.0, '#b48a5a')])
        tile = nb.mix(nb.maprange(nb.noise(p, 6.0, 4), 0.35, 0.7, 0.0, 0.35), tile, '#d9b986')
        tile = nb.mix(nb.maprange(nb.noise(p, 1.2, 4), 0.58, 0.75, 0.0, 0.4), tile, '#8c6a45')
        tile = nb.mix(nb.maprange(t['d'], 0.002, 0.025, 0.25, 0.0), tile, '#8a6a48')
        col = nb.mix(t['j'], tile, '#9a9282')
        return nb.mix(nb.maprange(_nz(nb), 0.3, 0.7, 1.0, 0.0), col, '#a7865c')
    M['deck_tiles'] = material('jar_baldosa_deck', base=deck_tiles, rough=0.6)

    M['tread'] = material('jar_madera_peldano', rough=0.7, base=lambda nb: nb.mix(
        nb.math(nb.maprange(nb.noise(nb.pos(), 2.2, 4, 0.6), 0.45, 0.7, 0.0, 0.9),
                nb.maprange(_nz(nb), 0.5, 0.9, 0.0, 1.0)),
        _wood(nb, [(0.0, '#33200f'), (0.4, '#462c1b'), (0.7, '#5a3b25'), (1.0, '#6b4a31')], 48.0),
        '#7c7468'))
    M['wood_dark'] = material('jar_madera_oscura', rough=0.7, base=lambda nb: _wood(
        nb, [(0.0, '#4a2e1d'), (0.45, '#5f3d26'), (0.75, '#76502f'), (1.0, '#8a6240')], 50.0))
    M['riser'] = material('jar_contrahuella', rough=0.7, base=lambda nb: _wood(
        nb, [(0.0, '#2b1a10'), (0.45, '#432a1b'), (0.75, '#583824'), (1.0, '#6b4630')], 45.0))
    M['gate'] = material('jar_puerta', rough=0.6, base=lambda nb: nb.mix(
        nb.maprange(nb.noise(nb.math_v(nb.pos(), (14.0, 14.0, 0.7), 'MULTIPLY'), 1.0, 3), 0.55, 0.75, 0.0, 0.35),
        _wood(nb, [(0.0, '#2d1b10'), (0.45, '#432819'), (0.75, '#573522'), (1.0, '#69432c')], 40.0),
        '#2a211c'))
    def bench_wood(nb):
        uv = nb.uv()
        p = nb.pos()
        v2 = nb.math_v(uv, nb.math_v(p, (0.61, 1.37, 0.43), 'MULTIPLY'), 'ADD')
        fib = nb.noise(nb.math_v(v2, (1.2, 55.0, 1.2), 'MULTIPLY'), 1.0, 6, 0.68)
        col = nb.ramp(fib, [(0.25, '#5b544b'), (0.45, '#7a7266'), (0.6, '#948b7d'), (0.75, '#aba292')])
        crack = nb.maprange(nb.noise(nb.math_v(v2, (0.8, 140.0, 0.8), 'MULTIPLY'), 1.0, 3, 0.6), 0.22, 0.27,
                            0.75, 0.0)
        col = nb.mix(crack, col, '#2f2a25')
        col = nb.mix(nb.maprange(nb.noise(p, 1.6, 4), 0.5, 0.72, 0.0, 0.5), col, '#6c5442')
        return nb.mix(nb.maprange(nb.noise(p, 7.0, 3), 0.62, 0.72, 0.0, 0.5), col, '#4a4c3a')
    M['bench'] = material('jar_banco', rough=0.85, base=bench_wood)

    def iron(nb):
        p = nb.pos()
        col = nb.ramp(nb.noise(p, 18.0, 3), [(0.3, '#1b1b1a'), (0.6, '#262523'), (0.8, '#2e2b28')])
        return nb.mix(nb.maprange(nb.noise(p, 6.0, 4), 0.62, 0.72, 0.0, 0.6), col, '#4b3222')
    M['iron'] = material('jar_hierro', base=iron, rough=0.6)
    M['black'] = material('jar_negro', '#1c1c1c', rough=0.5)
    M['alu'] = material('jar_aluminio', '#8e9296', rough=0.4)
    M['frost'] = material('jar_vidrio_mate', '#c9ccc8', rough=0.3)

    def urn(nb):
        p = nb.pos()
        drip = nb.noise(nb.math_v(p, (16.0, 16.0, 1.6), 'MULTIPLY'), 1.0, 4, 0.6)
        col = nb.ramp(drip, [(0.3, '#2c211b'), (0.48, '#45332a'), (0.62, '#5c4637'), (0.78, '#4c4e52'),
                             (0.9, '#625c55')])
        col = nb.hsv(col, 0.5, 1.0, nb.maprange(nb.noise(p, 7.0, 4), 0.3, 0.7, 0.85, 1.15))
        h = nb.sep(nb.uv())[1]
        return nb.mix(nb.maprange(h, 0.0, 0.06, 0.45, 0.0), col, '#5d5349')
    M['urn'] = material('jar_urna', base=urn, rough=0.25)
    M['clay_in'] = material('jar_barro_int', rough=0.95, base=lambda nb: nb.mix(
        nb.maprange(nb.noise(nb.pos(), 9.0, 3), 0.3, 0.7, 0.0, 1.0), '#3a2a20', '#5a4130'))
    M['clay_lip'] = material('jar_barro_boca', rough=0.9, base=lambda nb: nb.mix(
        nb.maprange(nb.noise(nb.pos(), 12.0, 3), 0.3, 0.7, 0.0, 1.0), '#6d5240', '#8a6a52'))

    def terra(nb):
        p = nb.pos()
        col = nb.ramp(nb.noise(p, 4.0, 4, 0.6), [(0.3, '#9c4f2e'), (0.5, '#b05d36'), (0.7, '#bf6c40')])
        col = nb.hsv(col, 0.5, 1.0, nb.maprange(nb.noise(p, 40.0, 2), 0.3, 0.7, 0.92, 1.06))
        h = nb.sep(nb.uv())[1]
        eff = nb.math(nb.maprange(nb.noise(p, 3.5, 4), 0.5, 0.7, 0.0, 0.7), nb.maprange(h, 0.0, 0.16, 1.0, 0.25))
        col = nb.mix(eff, col, '#d3c3a9')                                     # white efflorescence
        return nb.mix(nb.maprange(h, 0.0, 0.05, 0.5, 0.0), col, '#4b3020')    # damp foot
    M['terra'] = material('jar_terracota', base=terra, rough=0.85)

    def talavera(nb):
        uv = nb.uv()
        s = nb.sep(uv)
        band = nb.math(nb.math(nb.math(s[1], 18.0), 0, 'SINE'), 0.5)
        flo = nb.math(nb.math(nb.math(s[0], 40.0), 0, 'SINE'), nb.math(nb.math(s[1], 40.0), 0, 'SINE'))
        m = nb.maprange(nb.math(band, flo, 'ADD'), 0.4, 0.8, 0.0, 1.0)
        return nb.mix(m, '#e4e0d6', '#2c4f9a')
    M['talavera'] = material('jar_talavera', base=talavera, rough=0.2)
    M['soil_pot'] = material('jar_tierra_maceta', rough=1.0, base=lambda nb: nb.ramp(
        _val(nb, nb.voronoi(nb.pos(), 70.0, out='Color')), [(0.0, '#241a12'), (0.6, '#3a2b1d'), (1.0, '#5c4630')]))

    def buddha(nb):
        p = nb.pos()
        col = nb.ramp(nb.noise(p, 60.0, 4, 0.6), [(0.3, '#c47f1c'), (0.5, '#d9952a'), (0.7, '#e5a83a')])
        col = nb.mix(nb.maprange(nb.noise(p, 14.0, 3), 0.6, 0.75, 0.0, 0.35), col, '#8f5c18')
        col = nb.mix(nb.maprange(_val(nb, nb.voronoi(p, 400.0, out='Color')), 0.9, 0.96, 0.0, 0.35), col,
                     '#7a5018')
        return col
    M['buddha'] = material('jar_buda', base=buddha, rough=0.8)

    def lava(nb):
        p = nb.pos()
        r = _val(nb, nb.voronoi(p, 22.0, out='Color'))
        col = nb.ramp(r, [(0.0, '#221b17'), (0.3, '#3a2c24'), (0.55, '#5a3a2b'), (0.8, '#6e5547'),
                          (1.0, '#7d6f66')])
        pit = nb.voronoi(p, 70.0, out='Distance')
        col = nb.hsv(col, 0.5, 1.0, nb.maprange(pit, 0.0, 0.3, 0.45, 1.1))
        return nb.mix(nb.maprange(nb.noise(p, 3.0, 3), 0.55, 0.7, 0.0, 0.35), col, '#5f5a50')
    M['lava'] = material('jar_roca', base=lava, rough=1.0)
    M['pipe'] = material('jar_tubo', rough=0.5, base=lambda nb: nb.mix(
        nb.maprange(nb.noise(nb.math_v(nb.pos(), (1.0, 1.0, 20.0), 'MULTIPLY'), 1.0, 3), 0.5, 0.7, 0.0, 0.4),
        '#a9a8a2', '#7a786f'))
    M['white_cer'] = material('jar_ceramica_blanca', rough=0.3, base=lambda nb: nb.mix(
        nb.maprange(nb.noise(nb.pos(), 6.0, 3), 0.55, 0.75, 0.0, 0.35), '#dcd8cf', '#9c9284'))

    # emitters
    M['bulb'] = material('jar_bombilla', base='#f3ead8', rough=0.1, emit='#ffb050', emit_strength=5.0,
                         emit_moods=('tarde', 'noche'))
    M['led'] = material('jar_led', base='#eef2f6', rough=0.2, emit='#dfe8ff', emit_strength=30.0,
                        emit_moods=('tarde', 'noche'))
    M['lamp_lens'] = material('jar_aplique_luz', base='#e9ecef', rough=0.2, emit='#eef1ff', emit_strength=12.0,
                              emit_moods=('noche',))
    M['spot_lens'] = material('jar_foco_luz', base='#d8dcd8', rough=0.2, emit='#ffe9c8', emit_strength=12.0,
                              emit_moods=('noche',))
    return M


# ================================================================================================
# ground: patio (terracotta tiles), lawn, picon beds, soil beds, curbs, rocks
# ================================================================================================
def bez3(p0, p1, p2, p3, n):
    out = []
    for i in range(1, n + 1):
        t = i / n
        a, b, c, d = (1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return out


def bez2(p0, p1, p2, n):
    out = []
    for i in range(1, n + 1):
        t = i / n
        a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t * t
        out.append((a * p0[0] + b * p1[0] + c * p2[0], a * p0[1] + b * p1[1] + c * p2[1]))
    return out


def lawn_outline():
    """organic lawn edge from the old page (x, z), ends at the street wall face."""
    pts = [(-5.8, 9.9)]
    pts += bez3((-5.8, 9.9), (-3.6, 8.1), (1.1, 7.8), (3.5, 8.5), 22)
    pts += bez2((3.5, 8.5), (4.5, 8.9), (4.5, 10.0), 8)
    pts += [(4.5, 14.3)]
    pts += bez3((4.5, 14.3), (4.5, 15.2), (2.45, 15.1), (2.45, 16.1), 14)
    pts += [(2.45, 19.52), (-5.8, 19.52)]          # runs into the street wall (face at 19.45)
    return pts


def lawn_wear(x, z, outline):
    w = 0.0
    d = poly_dist(outline, x, z)
    w += max(0.0, 1.0 - d / 0.45) * 0.3
    for (bx, bz, ry, gy) in BENCHES:
        if gy != Y_LAWN:
            continue
        # area in front of the seat (feet): local -z
        fx, fz = bx - math.sin(ry) * 0.55, bz - math.cos(ry) * 0.55
        lx = (x - fx) * math.cos(ry) - (z - fz) * math.sin(ry)
        lz = (x - fx) * math.sin(ry) + (z - fz) * math.cos(ry)
        e = (lx / 0.95) ** 2 + (lz / 0.42) ** 2
        w += max(0.0, 1.0 - e) * 0.95
        # under the seat: dry shade
        lx = (x - bx) * math.cos(ry) - (z - bz) * math.sin(ry)
        lz = (x - bx) * math.sin(ry) + (z - bz) * math.cos(ry)
        e = (lx / 0.9) ** 2 + (lz / 0.3) ** 2
        w += max(0.0, 1.0 - e) * 0.55
    for (sx, sz, r) in SOIL_BEDS:
        dd = math.hypot(x - sx, z - sz) - r
        w += max(0.0, 1.0 - dd / 0.9) * 0.4
    # trodden strip along the steps (x 2.45..2.6) and to the bench by the wall
    if x > 1.9 and 16.0 < z < 19.4:
        w += max(0.0, 1.0 - (2.45 - x) / 0.5) * 0.35
    return min(1.0, w)


def ground(M):
    outline = lawn_outline()
    # ---------------- patio slab (boolean cuts) ----------------
    slab = poly_prism(rect_pts(-6.47, -6.82, 6.47, 19.47), 0.0, Y_PATIO, M['patio'], 'jar_patio', dens=1.4)
    cutters = [offset_poly(HOUSE, -0.02), outline]
    cutters += [rect_pts(*_wall_grow(b)) for b in PICON]
    cutters += [rect_pts(2.685, 16.045, 4.515, 17.7), rect_pts(2.62, 17.66, 4.58, 19.6)]
    for c in cutters:
        ct = poly_prism(c, -0.2, 0.3, M['patio'], 'jar_cut')
        lib.boolean(slab, ct)
    _drop_bottom(slab)
    # ---------------- lawn (subdivided grid, wear attribute) ----------------
    big = offset_poly(outline, 0.016)
    lawn = grid_slab(-5.85, 4.56, 7.7, 19.5, 0.25, Y_LAWN, -0.01, M['grass'], 'jar_cesped')
    ct = poly_prism(big, -0.2, 0.3, M['grass'], 'jar_cut')
    lib.boolean(lawn, ct, op='INTERSECT')
    for (sx, sz, r) in SOIL_BEDS:          # lawn tucks 1.6 cm under the (slightly mounded) soil beds
        r -= 0.016
        ct = poly_prism([(sx + math.cos(2 * PI * i / 28) * r, sz + math.sin(2 * PI * i / 28) * r) for i in range(28)],
                        -0.2, 0.3, M['grass'], 'jar_cut')
        lib.boolean(lawn, ct)
    _drop_bottom(lawn)
    me = lawn.data
    at = me.attributes.new('jar_wear', 'FLOAT', 'POINT')
    vals = []
    for v in me.vertices:
        x, y, z = v.co.x, v.co.z, -v.co.y
        vals.append(lawn_wear(x, z, outline))
    at.data.foreach_set('value', vals)
    for v in me.vertices:
        if v.co.z > Y_LAWN - 1e-4:
            x, z = v.co.x, -v.co.y
            d = poly_dist(outline, x, z)
            for (sx, sz, r) in SOIL_BEDS:
                d = min(d, abs(math.hypot(x - sx, z - sz) - r))
            k = min(1.0, max(0.0, (d - 0.05) / 0.4))
            v.co.z += k * (0.006 * math.sin(x * 1.7 + 0.4) * math.cos(z * 1.3) + 0.004 * math.sin(x * 4.1 + z * 3.3))
    # ---------------- soil / mulch beds (a little proud of the lawn) ----------------
    for i, (sx, sz, r) in enumerate(SOIL_BEDS):
        ring = [(sx + math.cos(2 * PI * k / 28) * r, sz + math.sin(2 * PI * k / 28) * r) for k in range(28)]
        poly_prism(ring, 0.0, Y_SOIL, M['soil'], 'jar_tierra', bottom=False, dens=0.8)
    # ---------------- picon beds (grown 1.6 cm: edges tuck under the patio) ----------------
    for (x0, z0, x1, z1) in PICON:
        poly_prism(rect_pts(x0 - 0.016, z0 - 0.016, x1 + 0.016, z1 + 0.016), 0.0, Y_PICON, M['picon'],
                   'jar_picon', bottom=False, dens=0.7)
    # ---------------- curbs along the picon beds ----------------
    bm = bmesh.new()
    sec = [(-0.025, 0.0), (0.025, 0.0), (0.025, 0.058), (0.018, 0.065), (-0.018, 0.065), (-0.025, 0.058)]
    for path in ([(-4.25, -6.82), (-4.25, 5.6), (-5.8, 5.6), (-5.8, 19.47)],
                 [(5.75, -6.82), (5.75, 8.2), (6.47, 8.2)],
                 [(4.58, 15.85), (6.47, 15.85)]):
        sweep_bm(bm, [(x, 0.0, z) for x, z in path], sec, side=None, miter=True)
    mk('jar_bordillo', bm, [M['curb']], dens=0.6)
    # ---------------- lava rocks around the soil beds ----------------
    bm = bmesh.new()
    n_rock = 0
    for (sx, sz, r) in SOIL_BEDS:
        n = int(2 * PI * r / 0.13)
        for k in range(n):
            a = 2 * PI * k / n + rr(-0.08, 0.08)
            rx_, rz_ = sx + math.cos(a) * (r + 0.01), sz + math.sin(a) * (r + 0.01)
            if not inside(outline, rx_, rz_):
                continue
            rock_bm(bm, rx_, Y_SOIL - 0.02, rz_, rr(0.055, 0.085), a)
            n_rock += 1
    for k in range(13):                                  # east bed edge (cycas bed by the steps)
        rock_bm(bm, 4.72 + k * 0.135 + rr(-0.02, 0.02), Y_PICON - 0.02, 15.93 + rr(-0.02, 0.03), rr(0.05, 0.075),
                rr(0, 6.3))
    mk('jar_rocas', bm, [M['lava']], dens=0.5, smooth=True)
    return outline


def _wall_grow(b, g=0.06):
    x0, z0, x1, z1 = b
    return (x0 - g if x0 <= -6.44 else x0, z0 - g if z0 <= -6.79 else z0, x1 + g if x1 >= 6.44 else x1,
            z1 + g if z1 >= 19.44 else z1)


def _drop_bottom(ob):
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    kill = [f for f in bm.faces if f.normal.z < -0.9 and f.calc_center_median().z < 0.0 + 1e-3]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(ob.data)
    bm.free()


def grid_slab(x0, x1, z0, z1, step, ytop, ybot, mat, name):
    nx, nz = int(math.ceil((x1 - x0) / step)), int(math.ceil((z1 - z0) / step))
    bm = bmesh.new()
    vt = [[bm.verts.new(V(x0 + (x1 - x0) * i / nx, ytop, z0 + (z1 - z0) * j / nz)) for j in range(nz + 1)]
          for i in range(nx + 1)]
    for i in range(nx):
        for j in range(nz):
            bm.faces.new((vt[i][j], vt[i][j + 1], vt[i + 1][j + 1], vt[i + 1][j]))
    corners = [V(x0, ybot, z0), V(x1, ybot, z0), V(x1, ybot, z1), V(x0, ybot, z1)]
    vb = [bm.verts.new(c) for c in corners]
    bm.faces.new(vb)
    # sides: boundary loops of the grid to the bottom corners
    edges_s = [vt[i][0] for i in range(nx + 1)]
    edges_e = [vt[nx][j] for j in range(nz + 1)]
    edges_n = [vt[i][nz] for i in range(nx, -1, -1)]
    edges_w = [vt[0][j] for j in range(nz, -1, -1)]
    bm.faces.new([vb[0]] + [vb[1]] + list(reversed(edges_s)))
    bm.faces.new([vb[1], vb[2]] + list(reversed(edges_e)))
    bm.faces.new([vb[2], vb[3]] + list(reversed(edges_n)))
    bm.faces.new([vb[3], vb[0]] + list(reversed(edges_w)))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return mk(name, bm, [mat], dens=0.9)


def rock_bm(bm, x, y, z, s, rot):
    ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    k = RNG.random() * 10
    sx, sy, sz = rr(1.0, 1.5), rr(0.55, 0.8), rr(0.8, 1.1)
    for v in ret['verts']:
        lx, ly, lz = v.co.x, v.co.z, -v.co.y
        f = 1.0 + 0.18 * math.sin(lx * 4.1 + k) * math.cos(lz * 3.7 + k) + rr(-0.1, 0.1)
        ly = max(ly, -0.35)
        lx, ly, lz = lx * sx * f, ly * sy * f, lz * sz * f
        c, sn = math.cos(rot), math.sin(rot)
        lx, lz = lx * c - lz * sn, lx * sn + lz * c
        v.co = V(x + lx * s, y + (ly + 0.35 * sy) * s, z + lz * s)


# ================================================================================================
# walls, copings, gate pillars, gate
# ================================================================================================
def wall_box(bm, x0, x1, z0, z1, y_in0, y_out0, y1, mi_in, mi_out, ends=(True, True)):
    """wall piece along x: garden face at z0 from y_in0, street face at z1 from y_out0, top open."""
    f = quad(bm, [V(x0, y_in0, z0), V(x1, y_in0, z0), V(x1, y1, z0), V(x0, y1, z0)], V(0, 0, -1))
    f.material_index = mi_in
    f = quad(bm, [V(x0, y_out0, z1), V(x1, y_out0, z1), V(x1, y1, z1), V(x0, y1, z1)], V(0, 0, 1))
    f.material_index = mi_out
    for e, x, s in ((ends[0], x0, -1), (ends[1], x1, 1)):
        if e:
            f = quad(bm, [V(x, min(y_in0, y_out0), z0), V(x, min(y_in0, y_out0), z1), V(x, y1, z1), V(x, y1, z0)],
                     V(s, 0, 0))
            f.material_index = mi_in


def walls(M):
    # side + north walls as one U (no top: the coping covers it; ends buried in the street wall)
    U = [(-6.75, 19.47), (-6.75, -7.1), (6.75, -7.1), (6.75, 19.47), (6.45, 19.47), (6.45, -6.8), (-6.45, -6.8),
         (-6.45, 19.47)]
    w = poly_prism(U, 0.0, GW_H, M['muro'], 'jar_muro', top=False, bottom=False,
                   keep_side=lambda a, b: not (a[1] > 19.46 and b[1] > 19.46), dens=0.7)
    lib.bevel_obj(w, 0.012, 1)
    Uc = [(-6.775, 19.47), (-6.775, -7.125), (6.775, -7.125), (6.775, 19.47), (6.425, 19.47), (6.425, -6.775),
          (-6.425, -6.775), (-6.425, 19.47)]
    slab_ring(Uc, U, GW_H - 0.005, GW_H + 0.055, M['albardilla'], 'jar_albardilla', dens=0.6,
              keep_side=lambda a, b: not (a[1] > 19.46 and b[1] > 19.46))
    # street wall: west + east pieces (street face only above the sidewalk)
    bm = bmesh.new()
    wall_box(bm, -8.6, 2.73, SW_Z0, SW_Z1, 0.0, STREET_Y, SW_H, 0, 1, ends=(True, False))
    wall_box(bm, 4.47, 8.6, SW_Z0, SW_Z1, 0.0, STREET_Y, SW_H, 0, 1, ends=(False, True))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    sw = mk('jar_muro_calle', bm, [M['muro_calle'], M['muro_ext']], dens=0.7)
    lib.bevel_obj(sw, 0.012, 1)
    for (x0, x1) in ((-8.6, 2.73), (4.47, 8.6)):
        ins = rect_pts(x0, SW_Z0, x1, SW_Z1)
        out = rect_pts(x0 - (0.025 if x0 < 0 else 0.0), SW_Z0 - 0.025, x1 + (0.025 if x1 > 8 else 0.0), SW_Z1 + 0.025)
        slab_ring(out, ins, SW_H - 0.005, SW_H + 0.055, M['albardilla'], 'jar_albardilla', dens=0.6,
                  keep_side=lambda a, b: not (2.7 < a[0] < 4.5 and 2.7 < b[0] < 4.5))
    # gate pillars + caps
    for xc in (2.83, 4.37):
        box(0.24, 3.35, 0.38, M['pilar'], xc, 0.0, 19.6, name='jar_pilar', bevel=0.012, top=False, dens=0.8)
        box(0.30, 0.065, 0.44, M['albardilla'], xc, 3.345, 19.6, name='jar_pilar_tapa', bevel=0.008,
            bottom=True, dens=0.6)
    # threshold sill in the gate opening
    box(GATE_X1 - GATE_X0 + 0.04, 0.16, 0.36, M['albardilla'], (GATE_X0 + GATE_X1) / 2, 1.08, 19.61,
        name='jar_umbral', bevel=0.008, dens=0.6)
    # grey conduit along the street wall (photo 26) with clips
    cyl(0.022, 0.022, 9.0, M['pipe'], -6.42, 1.93, SW_Z0 - 0.03, n=10, rz=-PI / 2, name='jar_tubo', caps=(True, True),
        dens=0.4)
    for x in [-6.0 + 1.2 * i for i in range(8)]:
        box(0.03, 0.06, 0.05, M['black'], x, 1.90, SW_Z0 - 0.024, name='jar_grapa', dens=0.2)
    # small black wall lamp on the long street wall (photo 03), unlit
    box(0.10, 0.16, 0.08, M['black'], -1.5, 1.55, SW_Z0 - 0.038, name='jar_aplique_muro', bevel=0.006, dens=0.3)
    box(0.07, 0.03, 0.006, M['frost'], -1.5, 1.56, SW_Z0 - 0.08, name='jar_aplique_muro_l', dens=0.1)


def gate(M):
    """dark stained board gate between the pillars (photo 03) with frame, hinges and handle."""
    x0, x1 = GATE_X0 + 0.025, GATE_X1 - 0.025
    y0, y1 = 1.27, 3.18
    nbrd = 13
    bw = (x1 - x0) / nbrd
    objs = []
    for i in range(nbrd):
        cx = x0 + bw * (i + 0.5)
        objs.append(box(bw - 0.004, y1 - y0, 0.026, M['gate'], cx, y0, 19.605, name='jar_puerta', bevel=0.004,
                        bottom=True, dens=1.0))
    for (yy, hh) in ((y0 + 0.06, 0.11), (2.18, 0.10), (y1 - 0.16, 0.11)):
        objs.append(box(x1 - x0 - 0.06, hh, 0.032, M['gate'], (x0 + x1) / 2, yy, 19.576, name='jar_puerta_trav',
                        bevel=0.005, bottom=True, dens=1.0))
    # street side rails too (the gate is seen from the sidewalk)
    for (yy, hh) in ((1.45, 0.09), (y1 - 0.14, 0.09)):
        objs.append(box(x1 - x0 - 0.06, hh, 0.02, M['gate'], (x0 + x1) / 2, yy, 19.626, name='jar_puerta_trav2',
                        bevel=0.004, bottom=True, dens=0.8))
    # strap hinges (garden side, west edge) + handle and lock box (east edge)
    for yy in (y0 + 0.095, y1 - 0.125):
        objs.append(box(0.42, 0.035, 0.006, M['iron'], x0 + 0.21, yy, 19.5575, name='jar_bisagra', bottom=True))
        objs.append(cyl(0.012, 0.012, 0.07, M['iron'], x0 - 0.008, yy - 0.017, 19.57, n=8, name='jar_bisagra_eje'))
    objs.append(box(0.07, 0.16, 0.059, M['iron'], x1 - 0.08, 2.12, 19.5645, name='jar_cerradura', bevel=0.004,
                    bottom=True))
    objs.append(box(0.12, 0.018, 0.018, M['iron'], x1 - 0.12, 2.24, 19.53, name='jar_manilla', bottom=True))
    lib.join(objs, 'jar_puerta')


# ================================================================================================
# deck + steps + railings + lights
# ================================================================================================
def deck_and_steps(M):
    # masonry block under the landing (render), top hidden by the tile slab
    box(2.0, DECK_Y - 0.035, 19.47 - 17.64, M['pilar'], 3.6, 0.0, (17.64 + 19.47) / 2, name='jar_deck_base',
        bevel=0.01, top=False, dens=0.8)
    # tiled landing: slab with nosing over the block and the top riser
    box(2.03, 0.035, 19.47 - 17.6, M['deck_tiles'], 3.6, DECK_Y - 0.035, (17.6 + 19.47) / 2, name='jar_deck_top',
        bevel=0.006, bottom=True, dens=1.3)
    # stair body (sawtooth stringer profile extruded along x)
    g = 0.002
    prof = [(17.66, 0.0)]
    rz = [16.025 + 0.4 * k for k in range(5)]
    tops = [RISE * (k + 1) for k in range(4)]
    prof.append((rz[0], 0.0))
    for k in range(4):
        prof.append((rz[k], tops[k] - TREAD_T - g))
        prof.append((rz[k + 1] if k < 3 else 17.66, tops[k] - TREAD_T - g))
    prof = prof[:-1] + [(17.66, tops[3] - TREAD_T - g)]
    # build: outline in (u=-z, v=y), extruded along x
    xa, xb = 2.665, 4.535
    P = [(-z, y) for z, y in prof]
    if area2([(u, -v) for u, v in P]) < 0:
        P = list(reversed(P))
    bm = bmesh.new()
    L = [bm.verts.new(V(xa, v, -u)) for u, v in P]
    Rr = [bm.verts.new(V(xb, v, -u)) for u, v in P]
    n = len(P)
    f1 = bm.faces.new(L)
    f2 = bm.faces.new(list(reversed(Rr)))
    for f, want in ((f1, V(-1, 0, 0)), (f2, V(1, 0, 0))):
        f.normal_update()
        if f.normal.dot(want) < 0:
            f.normal_flip()
        f.material_index = 0
    zy = [(-u, v) for u, v in P]                         # (z, y) polygon for the inside test
    for i in range(n):
        j = (i + 1) % n
        a, b = P[i], P[j]
        if abs(a[1]) < 1e-6 and abs(b[1]) < 1e-6:
            continue                                     # bottom (on the ground)
        if -a[0] > 17.655 and -b[0] > 17.655:
            continue                                     # back face, buried in the block
        f = bm.faces.new((L[i], L[j], Rr[j], Rr[i]))
        f.material_index = 1
        f.normal_update()
        c = f.calc_center_median()
        tz, ty = -(c.y + f.normal.y * 0.003), c.z + f.normal.z * 0.003
        if inside(zy, tz, ty):
            f.normal_flip()
    ob = mk('jar_escalera', bm, [M['wood_dark'], M['riser']], dens=1.1)
    lib.bevel_obj(ob, 0.004, 1)
    # treads: two planks each with nosing
    for k in range(4):
        za, zb = rz[k] - 0.025, rz[k + 1] - 0.003
        zm = (za + zb) / 2
        for (p0, p1) in ((za, zm - 0.0025), (zm + 0.0025, zb)):
            box(1.89, TREAD_T, p1 - p0, M['tread'], 3.6, tops[k] - TREAD_T, (p0 + p1) / 2, name='jar_peldano',
                bevel=0.005, bottom=True, dens=1.3)
    # top riser fascia board (in front of the block, under the landing nosing)
    box(xb - xa - 0.01, DECK_Y - 0.035 - 0.005 - 0.8, 0.025, M['riser'], 3.6, 0.8, 17.6375, name='jar_tabica',
        bevel=0.003, dens=1.0)


def railings(M):
    """posts (9 cm), sloped + deck rails (top + mid), LED caps, the Buddha post top."""
    posts = []
    tops = {}
    for x in POSTS_X:
        for (z, ytop) in ((16.05, 1.12), (17.65, 2.14), (19.3, 2.14)):
            posts.append(box(0.09, ytop, 0.09, M['wood_dark'], x, 0.0, z, name='jar_poste', bevel=0.006, dens=1.0))
            tops[(x, z)] = ytop
    lib.join(posts, 'jar_postes')
    bm = bmesh.new()
    sec = sec_rect(0.045, 0.085, 0.006)
    for x in POSTS_X:
        # sloped top + mid rails, deck top + mid rails (centre lines)
        a0, a1 = 1.12 - 0.04 - 0.0425, 2.14 - 0.04 - 0.0425
        sweep_bm(bm, [(x, a0, 16.05), (x, a1, 17.65)], sec)
        sweep_bm(bm, [(x, a0 - 0.45, 16.05), (x, a1 - 0.45, 17.65)], sec)
        sweep_bm(bm, [(x, a1, 17.65), (x, a1, 19.3)], sec)
        sweep_bm(bm, [(x, a1 - 0.45, 17.65), (x, a1 - 0.45, 19.3)], sec)
    mk('jar_barandas', bm, [M['wood_dark']], dens=1.0)
    # LED post caps (all but the Buddha post)
    leds = []
    for (x, z), yt in tops.items():
        if (x, z) == (2.6, 16.05):
            continue
        box(0.105, 0.03, 0.105, M['alu'], x, yt, z, name='jar_led_caja', bevel=0.004, dens=0.5)
        box(0.075, 0.012, 0.075, M['led'], x, yt + 0.03, z, name='jar_led', bevel=0.003, dens=0.4)
        leds.append((x, yt + 0.06, z))
    return leds


def lights(M, leds):
    # cold-white LED caps: real lamps at night, glows at dusk and night
    for i, (x, y, z) in enumerate(leds):
        lamp(x, y, z, '#e3ebff', 9.0, radius=0.03, moods=('noche',), name='jar_led_%d' % i)
        add_glow(x, y, z, '#dfe8ff', 0.7, ('tarde', 'noche'))
    lamp(3.6, 1.75, 17.4, '#e3ebff', 3.0, radius=0.3, moods=('tarde',), name='jar_led_tarde')
    # wall light on the west gate pillar (garden side), photo 03
    x, y, z = 2.83, 2.16, 19.41
    cyl(0.038, 0.038, 0.16, M['black'], x, y - 0.08, z - 0.05, n=16, name='jar_aplique', caps=(True, True))
    box(0.03, 0.03, 0.05, M['black'], x, y - 0.015, z - 0.025, name='jar_aplique_brazo')
    cyl(0.03, 0.03, 0.005, M['lamp_lens'], x, y - 0.085, z - 0.05, n=16, name='jar_aplique_l', caps=(False, True))
    cyl(0.03, 0.03, 0.005, M['lamp_lens'], x, y + 0.08, z - 0.05, n=16, name='jar_aplique_l2', caps=(True, False))
    lamp(x, y - 0.12, z - 0.06, '#eef1ff', 6.0, radius=0.03, moods=('noche',), name='jar_aplique_luz',
         glow=(0.5, '#e8eeff'))
    # spike spots aimed at the palm trunks (photos 01/20)
    for (sx, sz, tx, ty, tz) in ((1.85, 17.32, 1.5, 2.2, 17.75), (-5.95, 11.45, -6.05, 2.4, 12.0)):
        gy = Y_LAWN if inside(lawn_outline(), sx, sz) else Y_PICON
        d = Vector((tx - sx, ty - gy - 0.12, tz - sz)).normalized()
        bm = bmesh.new()
        sweep_bm(bm, [(sx, gy - 0.05, sz), (sx, gy + 0.09, sz)], sec_circle(0.006, 6))
        hp = Vector((sx, gy + 0.11, sz))
        sweep_bm(bm, [tuple(hp - d * 0.06), tuple(hp + d * 0.05)], sec_circle(0.03, 12), smooth=True)
        ep = hp + d * 0.051
        sweep_bm(bm, [tuple(ep), tuple(ep + d * 0.004)], sec_circle(0.024, 12), mat_idx=1)
        mk('jar_foco', bm, [M['black'], M['spot_lens']], dens=0.3)
        lp = ep + d * 0.03
        ob = lamp(lp.x, lp.y, lp.z, '#ffe6c4', 25.0, radius=0.02, moods=('noche',), kind='SPOT', spot=math.radians(38),
                  name='jar_foco_luz')
        ob.rotation_euler = V(*d).to_track_quat('-Z', 'Y').to_euler()
        add_glow(ep.x, ep.y, ep.z, '#ffe6c4', 0.25, ('noche',))


def string_lights(M):
    """warm festoon bulbs draped along the railings (photos 01/20)."""
    bm = bmesh.new()
    cable = []
    bulbs = []
    for x in POSTS_X:
        xi = x + (0.027 if x < 3.6 else -0.027)

        def ytop(zz):
            return 1.08 + (2.10 - 1.08) * (zz - 16.05) / 1.6
        runs = [((xi, ytop(16.1) - 0.012, 16.1), (xi, ytop(17.6) - 0.012, 17.6)),
                ((xi, 2.088, 17.7), (xi, 2.088, 19.25))]
        for (p0, p1) in runs:
            L = math.dist(p0, p1)
            nseg = max(2, int(round(L / 0.42)))
            for s in range(nseg):
                t0, t1 = s / nseg, (s + 1) / nseg
                q0 = tuple(p0[i] + (p1[i] - p0[i]) * t0 for i in range(3))
                q1 = tuple(p0[i] + (p1[i] - p0[i]) * t1 for i in range(3))
                cat = catenary(q0, q1, 0.06, 6)
                cable.append(cat)
                bulbs.append(cat[3])
    for c in cable:
        sweep_bm(bm, c, sec_circle(0.0035, 5), caps=False, smooth=True)
    mk('jar_cable', bm, [M['black']], dens=0.15)
    bm = bmesh.new()
    uvl = bm.loops.layers.uv.new('UVMap')
    for (x, y, z) in bulbs:
        # socket
        sweep_bm(bm, [(x, y, z), (x, y - 0.035, z)], sec_circle(0.009, 8), mat_idx=1)
        ellipsoid_bm(bm, (x, y - 0.06, z), (0.024, 0.026, 0.024), segs=10, rings=7, mat_idx=0)
        add_glow(x, y - 0.06, z, '#ffcf86', 0.32, ('tarde', 'noche'))
    mk('jar_bombillas', bm, [M['bulb'], M['black']], dens=0.3)
    return bulbs


# ================================================================================================
# Buddha (photos 02, 12)
# ================================================================================================
def buddha(M, x, y, z, ry):
    """seated meditating Buddha, ~0.30 m, painted cement (photos 02, 12). Local front = +z."""
    bm = bmesh.new()

    rows = {2: (0.0, 0.35), 3: (0.0, 1.0), 4: (0.0, 0.9), 5: (0.0, 0.25), 6: (0.5, 1.0), 7: (0.5, 0.9),
            8: (0.5, 0.45)}

    def petal(a, k):
        if k not in rows:
            return 1.0
        off, amp = rows[k]
        ph = (a * 6 / PI + off) % 1.0                     # 12 petals per row, rows staggered
        return 1.0 + amp * (0.1 * (1.0 - abs(2 * ph - 1)) ** 0.6 - 0.035)
    prof = [(0.072, 0.0), (0.074, 0.006), (0.074, 0.008), (0.081, 0.015), (0.080, 0.022), (0.073, 0.026),
            (0.079, 0.033), (0.077, 0.041), (0.067, 0.048), (0.061, 0.051), (0.03, 0.053), (0.0, 0.053)]
    revolve_bm(bm, prof, 0, 0, 0.004, n=72, sz=0.78, rmod=petal)
    # crossed legs: thigh mass, knees, crossed shins, upturned soles
    ellipsoid_bm(bm, (0, 0.074, 0.012), (0.075, 0.026, 0.05), 24, 12)
    for s_ in (-1, 1):
        ellipsoid_bm(bm, (s_ * 0.063, 0.072, 0.028), (0.026, 0.021, 0.03), 16, 10)
        sweep_bm(bm, [(s_ * 0.066, 0.074, 0.036), (s_ * 0.03, 0.08, 0.05), (-s_ * 0.022, 0.081, 0.046)],
                 sec_circle(0.017, 12), smooth=True)
        ellipsoid_bm(bm, (-s_ * 0.03, 0.093, 0.038 if s_ > 0 else 0.03), (0.021, 0.008, 0.013), 12, 6)
    # torso (elliptic), shoulders, robe sash over the left shoulder
    tprof = [(0.04, 0.08), (0.044, 0.1), (0.045, 0.12), (0.048, 0.145), (0.053, 0.168), (0.054, 0.181),
             (0.046, 0.192), (0.03, 0.2), (0.0, 0.203)]
    revolve_bm(bm, tprof, 0, 0, -0.004, n=32, sz=0.7)
    for s_ in (-1, 1):
        ellipsoid_bm(bm, (s_ * 0.047, 0.181, -0.004), (0.018, 0.016, 0.02), 12, 8)
        sweep_bm(bm, [(s_ * 0.053, 0.179, -0.004), (s_ * 0.059, 0.152, 0.0), (s_ * 0.061, 0.126, 0.004)],
                 sec_circle(0.0125, 12), smooth=True)
        ellipsoid_bm(bm, (s_ * 0.06, 0.124, 0.007), (0.0125, 0.012, 0.013), 10, 6)
        sweep_bm(bm, [(s_ * 0.06, 0.123, 0.009), (s_ * 0.042, 0.106, 0.028), (s_ * 0.016, 0.098, 0.042)],
                 sec_circle(0.0105, 12), smooth=True)
    ellipsoid_bm(bm, (0, 0.097, 0.046), (0.03, 0.009, 0.02), 16, 8)                      # hands in the lap
    sweep_bm(bm, [(-0.044, 0.186, 0.012), (-0.02, 0.165, 0.03), (0.012, 0.135, 0.034), (0.038, 0.1, 0.03)],
             sec_rect(0.012, 0.004, 0.0015), smooth=True)                                # robe edge
    sweep_bm(bm, [(-0.07, 0.074, 0.052), (0.0, 0.085, 0.062), (0.07, 0.074, 0.052)], sec_circle(0.004, 6),
             smooth=True)                                                                 # hem over the shins
    # neck, head with curls, ushnisha, ears, face
    revolve_bm(bm, [(0.018, 0.19), (0.0165, 0.21), (0.019, 0.218)], 0, 0, 0.0, n=16)

    def curls(start):
        def f(v):
            lx, ly, lz = v
            if ly < start - 0.7 * max(0.0, -lz) - 0.25 * abs(lx):
                return 1.0
            bump = math.sin(lx * 30) * math.sin(ly * 30 + 1.3) * math.sin(lz * 30 + 0.7)
            return 1.0 + 0.075 * max(0.0, bump)
        return f
    ellipsoid_bm(bm, (0, 0.245, 0.004), (0.033, 0.039, 0.035), deform=curls(0.3), ico=4)
    ellipsoid_bm(bm, (0, 0.283, -0.002), (0.017, 0.016, 0.017), deform=curls(-0.4), ico=3)
    for s_ in (-1, 1):
        ellipsoid_bm(bm, (s_ * 0.034, 0.236, -0.002), (0.006, 0.026, 0.011), 10, 8)
        ellipsoid_bm(bm, (s_ * 0.012, 0.25, 0.034), (0.01, 0.003, 0.004), 8, 4)          # closed eyelids
    ellipsoid_bm(bm, (0, 0.241, 0.037), (0.005, 0.009, 0.006), 8, 6)                     # nose
    ellipsoid_bm(bm, (0, 0.228, 0.033), (0.009, 0.003, 0.004), 8, 4)                     # lips
    # transform to place
    c, s_ = math.cos(ry), math.sin(ry)
    for v in bm.verts:
        wx, wy, wz = v.co.x, v.co.z, -v.co.y
        nx, nz = wx * c + wz * s_, -wx * s_ + wz * c
        v.co = V(x + nx, y + wy, z + nz)
    bm.normal_update()
    return mk('jar_buda', bm, [M['buddha']], dens=1.5, smooth=True)


# ================================================================================================
# benches, urns, pots, small ceramics
# ================================================================================================
def bench(M, x, gy, z, ry, length=1.62):
    """weathered slatted park bench with cast-iron S sides (photos 26, 03). Local back at +z."""
    bm = bmesh.new()
    half = length / 2 - 0.12
    sec = sec_rect(0.032, 0.036, 0.004)
    for sx in (-half, half):
        def P(pz, py):
            return (sx, py, pz)
        front = [P(-0.30, 0.03), P(-0.25, 0.02), P(-0.215, 0.12), P(-0.205, 0.26), P(-0.215, 0.40)]
        back = [P(0.30, 0.03), P(0.25, 0.02), P(0.205, 0.14), P(0.18, 0.30), P(0.18, 0.40), P(0.215, 0.56),
                P(0.255, 0.70), P(0.29, 0.81)]
        bearer = [P(-0.235, 0.402), P(0.19, 0.392)]
        for path in (front, back, bearer):
            sweep_bm(bm, path, sec, side=(1, 0, 0))
        sweep_bm(bm, [P(-0.33, 0.008), P(-0.21, 0.008)], sec_rect(0.04, 0.016), side=(1, 0, 0))   # feet pads
        sweep_bm(bm, [P(0.21, 0.008), P(0.33, 0.008)], sec_rect(0.04, 0.016), side=(1, 0, 0))
    sweep_bm(bm, [(-half, 0.16, 0.0), (half, 0.16, 0.0)], sec_circle(0.011, 8), smooth=True)      # stretcher
    for f in bm.faces:
        f.material_index = 1
    # seat slats sitting on the (slightly back-tilted) bearers
    for zc in (-0.165, -0.06, 0.045, 0.145):
        yb = 0.402 + (zc + 0.235) / 0.425 * -0.01 + 0.018
        sweep_bm(bm, [(-length / 2, yb + 0.015, zc), (length / 2, yb + 0.015, zc)], sec_rect(0.088, 0.032, 0.004))
    # back slats in front of the back supports
    za, ya, zb, yb_ = 0.18, 0.40, 0.29, 0.81
    L = math.hypot(zb - za, yb_ - ya)
    cs, sn = (yb_ - ya) / L, (zb - za) / L            # d = (y: cs, z: sn) up the backrest
    for t in (0.45, 0.82):
        pz, py = za + (zb - za) * t, ya + (yb_ - ya) * t
        cy_, cz_ = py + sn * 0.034, pz - cs * 0.034   # front normal (y: sn, z: -cs)
        sweep_bm(bm, [(-length / 2, cy_, cz_), (length / 2, cy_, cz_)], sec_rect(0.11, 0.03, 0.004),
                 up=(0, -sn, cs))
    c, s_ = math.cos(ry), math.sin(ry)
    for v in bm.verts:
        wx, wy, wz = v.co.x, v.co.z, -v.co.y
        nx, nz = wx * c + wz * s_, -wx * s_ + wz * c
        v.co = V(x + nx, gy + wy, z + nz)
    bm.normal_update()
    return mk('jar_banco', bm, [M['bench'], M['iron']], dens=1.2)


def urn_bm(bm, s, kind='urn'):
    """amphora / urn profiles (scale s): glaze (0), lip + inside (1). Returns rim (y, r_in)."""
    if kind == 'urn':
        prof = [(0.12, 0.0), (0.15, 0.02), (0.22, 0.09), (0.29, 0.24), (0.315, 0.38), (0.305, 0.5), (0.265, 0.62),
                (0.2, 0.72), (0.15, 0.78), (0.14, 0.8), (0.155, 0.83), (0.162, 0.855), (0.15, 0.87),
                (0.13, 0.865), (0.125, 0.82), (0.13, 0.72)]
        segs = [0] * 10 + [1] * 5
    elif kind == 'jar':      # wide mouth jar (photo 01 on the deck)
        prof = [(0.13, 0.0), (0.17, 0.02), (0.25, 0.12), (0.29, 0.28), (0.285, 0.42), (0.25, 0.53), (0.22, 0.58),
                (0.215, 0.6), (0.225, 0.62), (0.215, 0.635), (0.2, 0.63), (0.195, 0.6), (0.2, 0.45)]
        segs = [0] * 7 + [1] * 5
    prof = [(r * s, h * s) for r, h in prof]
    return prof, segs


def urns(M):
    items = [((4.9, Y_PATIO, 15.25), 1.0, 'urn'), ((4.1, DECK_Y, 19.05), 0.95, 'jar'),
             ((-5.25, Y_PATIO, 9.1), 1.1, 'urn'), ((-3.3, Y_PATIO, 6.05), 0.9, 'jar'), ((4.55, Y_PATIO, 6.05), 0.95, 'urn')]
    bm = bmesh.new()
    for (x, y, z), s, kind in items:
        prof, segs = urn_bm(bm, s, kind)
        revolve_bm(bm, prof, x, y, z, n=32, seg_mat=segs, close_top=True, top_mat=1)
    mk('jar_urnas', bm, [M['urn'], M['clay_in']], dens=1.0)
    # wet ring stains under the urns are left to the bake (contact AO)


def pots(M):
    """terracotta pots (soil 3 cm below the rim; m_plantas fills them)."""
    spec = [  # x, y(ground), z, radius at rim, height, material
        (-0.25, Y_PATIO, 5.95, 0.2, 0.36, 'terra'), (0.55, Y_PATIO, 5.85, 0.2, 0.36, 'terra'),
        (3.35, 0.12, -1.1, 0.2, 0.36, 'terra'), (-2.4, 0.12, 2.45, 0.21, 0.38, 'urn'),
        (5.25, Y_PATIO, 9.45, 0.24, 0.42, 'terra'), (3.62, Y_PATIO, 6.0, 0.17, 0.3, 'talavera'),
    ]
    notes = []
    bm = bmesh.new()
    mats = [M['terra'], M['clay_lip'], M['soil_pot'], M['urn'], M['talavera']]
    for (x, y, z, r, h, mk_) in spec:
        mi = {'terra': 0, 'urn': 3, 'talavera': 4}[mk_]
        lip = 1 if mk_ == 'terra' else mi
        rb = r * 0.66
        prof = [(rb, 0.0), (rb + 0.01, 0.01), (r * 0.9, h * 0.78), (r * 0.93, h * 0.82), (r + 0.012, h * 0.84),
                (r + 0.016, h * 0.92), (r + 0.012, h), (r - 0.008, h + 0.004), (r - 0.016, h - 0.01),
                (r - 0.03, h - 0.035)]
        segs = [mi, mi, mi, mi, mi, mi, lip, lip, 1]
        revolve_bm(bm, prof, x, y, z, n=28, seg_mat=segs, close_top=True, top_mat=2)
        notes.append([round(x, 3), round(y + h, 3), round(z, 3), round(r - 0.02, 3)])
    # shallow glazed bowl by the steps (photo 03) and the terracotta lantern near the palm (photo 20)
    revolve_bm(bm, [(0.1, 0.0), (0.12, 0.01), (0.2, 0.07), (0.235, 0.11), (0.24, 0.125), (0.225, 0.128),
                    (0.2, 0.095), (0.12, 0.04)], 4.95, Y_PICON, 16.3, n=28, seg_mat=[3] * 4 + [1] * 3, close_top=True,
               top_mat=2)
    lprof = [(0.07, 0.0), (0.085, 0.01), (0.09, 0.05), (0.07, 0.06), (0.1, 0.07), (0.1, 0.085), (0.08, 0.09),
             (0.07, 0.15), (0.05, 0.2), (0.03, 0.24), (0.012, 0.27), (0.016, 0.285), (0.0, 0.29)]
    revolve_bm(bm, lprof, 1.2, Y_SOIL, 17.32, n=12, seg_mat=[0] * 12)
    notes.append([4.95, round(Y_PICON + 0.128, 3), 16.3, 0.2])
    mk('jar_macetas', bm, mats, dens=1.0)
    # white ceramic watering can on the landing (photos 01/02)
    bm = bmesh.new()
    cx, cy, cz = 2.95, DECK_Y, 17.92
    revolve_bm(bm, [(0.06, 0.0), (0.075, 0.01), (0.085, 0.06), (0.08, 0.11), (0.06, 0.135), (0.05, 0.14),
                    (0.045, 0.13)], cx, cy, cz, n=18, close_top=True)
    sweep_bm(bm, [(cx + 0.07, cy + 0.04, cz), (cx + 0.13, cy + 0.11, cz), (cx + 0.16, cy + 0.15, cz)],
             sec_circle(0.011, 8), smooth=True)
    sweep_bm(bm, [(cx - 0.07, cy + 0.06, cz), (cx - 0.11, cy + 0.12, cz), (cx - 0.07, cy + 0.17, cz),
                  (cx - 0.01, cy + 0.15, cz)], sec_circle(0.009, 8), smooth=True)
    mk('jar_regadera', bm, [M['white_cer']], dens=0.8)
    return notes


# ================================================================================================
def build():
    lib.seed(77)
    RNG.seed(4242)
    M = materials()
    outline = ground(M)
    walls(M)
    gate(M)
    deck_and_steps(M)
    leds = railings(M)
    lights(M, leds)
    # no festoon bulbs on the railings: photos 01/02/03/20 show the globes only on the palm (m_plantas)
    # Buddha on the bottom west post (a short board under its base)
    box(0.1, 0.02, 0.16, M['wood_dark'], 2.6, 1.12, 16.05, name='jar_buda_tabla', bevel=0.004, bottom=True)
    buddha(M, 2.6, 1.14, 16.05, -2.05)
    for (x, z, ry, gy) in BENCHES:
        bench(M, x, gy, z, ry)
    urns(M)
    pot_notes = pots(M)
    # notes for m_plantas / the web
    lib.NOTES['lawn'] = [[round(x, 3), round(min(z, 19.42), 3)] for x, z in outline]
    lib.NOTES['lawn_y'] = Y_LAWN
    lib.NOTES['lawn_holes'] = [[x, z, r] for x, z, r in SOIL_BEDS]
    lib.NOTES['pots'] = pot_notes
    lib.NOTES['picon'] = [[x0, z0, x1, z1, Y_PICON] for x0, z0, x1, z1 in PICON]
    lib.NOTES['ground_y'] = {'patio': Y_PATIO, 'lawn': Y_LAWN, 'picon': Y_PICON, 'tierra': Y_SOIL, 'deck': DECK_Y}
