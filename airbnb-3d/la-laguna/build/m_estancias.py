"""m_estancias - bedroom + bathroom furniture (atlas 'int') and porch furniture (atlas 'ext').

Photos: 04 24 29 (bedroom), 05 06 17 (bathroom), 09 10 14 16 19 23 34 35 (porch, wicker corner).
Positions follow the old page sections '---- bathroom ----', '---- bedroom ----', 'porch furniture'
(the layout there is a mirror image of the real flat; objects are arranged to fit the walls/openings
of DISENO.md, details/proportions/materials come from the photos).
Everything is prefixed 'est_'.
"""
import math
import bmesh
from mathutils import Vector, Matrix
import lib
from lib import box, cyl, material, lamp, PI, V

FL, PF, TOP = 0.15, 0.12, 2.95
P = 'est_'


# ================================================================================================
# small utils
# ================================================================================================
def hexmul(h, k):
    h = h.lstrip('#')
    c = [min(255, max(0, int(int(h[i:i + 2], 16) * k))) for i in (0, 2, 4)]
    return '#%02x%02x%02x' % tuple(c)


def rot2(lx, lz, ry):
    """local (x, z) offset rotated like three.js rotation.y."""
    c, s = math.cos(ry), math.sin(ry)
    return lx * c + lz * s, -lx * s + lz * c


def mk(name, verts, faces, mat, uvs=None, x=0.0, y=0.0, z=0.0, ry=0.0, rx=0.0, rz=0.0, kind='bake',
       grp='base', dens=1.0, smooth=False, recalc=False, bev=0.0, seg=1, mats=None, midx=None):
    """Mesh from WEB-local verts. uvs: per face list of (u, v) metres, or None -> box projection."""
    bm = bmesh.new()
    vs = [bm.verts.new(V(*p)) for p in verts]
    uvl = bm.loops.layers.uv.new('UVMap')
    for fi, f in enumerate(faces):
        try:
            fc = bm.faces.new([vs[i] for i in f])
        except ValueError:
            continue
        if midx:
            fc.material_index = midx[fi]
        if uvs is not None:
            for lo, q in zip(fc.loops, uvs[fi]):
                lo[uvl].uv = q
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    if recalc:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bev > 0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=seg, affect='EDGES', profile=0.5,
                        clamp_overlap=True)
    bm.normal_update()
    if uvs is None:
        lib.uv_box(bm)
    ob = lib._new_obj(P + name, bm, mats or [mat], x, y, z, ry, kind, grp, dens, 'Escena', smooth=smooth,
                      rx=rx, rz=rz)
    return ob


def merge(parts, name, x=0.0, y=0.0, z=0.0, ry=0.0, kind='bake', grp='base', dens=1.0):
    """Join part objects (each with its own transform) into one object placed at web (x,y,z,ry)."""
    bm = bmesh.new()
    mats = []
    for ob in parts:
        me = ob.data.copy()
        me.transform(ob.matrix_basis)
        remap = []
        for m in me.materials:
            if m not in mats:
                mats.append(m)
            remap.append(mats.index(m))
        if remap:
            for p in me.polygons:
                p.material_index = remap[p.material_index]
        bm.from_mesh(me)
        bpy_data().meshes.remove(me)
        old = ob.data
        bpy_data().objects.remove(ob)
        if old.users == 0:
            bpy_data().meshes.remove(old)
    me = bpy_data().meshes.new(P + name)
    bm.to_mesh(me)
    bm.free()
    for m in mats:
        me.materials.append(m)
    ob = bpy_data().objects.new(P + name, me)
    ob.location = V(x, y, z)
    ob.rotation_euler = (0, 0, ry)
    lib.link(ob)
    lib.tag(ob, kind, grp, dens)
    return ob


def bpy_data():
    import bpy
    return bpy.data


def drop_faces(ob, test):
    """delete faces whose local (Blender) normal/centre satisfy test(n, c)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.normal_update()
    kill = [f for f in bm.faces if test(f.normal, f.calc_center_median())]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def beam(p0, p1, w, t, mat, name='beam', up=(0, 1, 0), bev=0.0, **kw):
    """Square-section stick from web point p0 to p1 (w across 'side', t across 'up')."""
    a = Vector(p1) - Vector(p0)
    L = a.length
    a.normalize()
    s = a.cross(Vector(up))
    if s.length < 1e-6:
        s = a.cross(Vector((1, 0, 0)))
    s.normalize()
    n = s.cross(a).normalized()
    p0 = Vector(p0)
    vs = []
    for e in (0.0, L):
        for (i, j) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            vs.append(tuple(p0 + a * e + s * (i * w / 2) + n * (j * t / 2)))
    f = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    return mk(name, vs, f, mat, recalc=True, bev=bev, **kw)


def tube(pts, r, mat, name='tube', n=8, caps=True, closed=False, **kw):
    """Round tube along a web-local polyline (parallel transport frames). r: float or per-point list."""
    pts = [Vector(p) for p in pts]
    m = len(pts)
    rs = list(r) if isinstance(r, (list, tuple)) else [r] * m
    T = []
    for i in range(m):
        if closed:
            a, b = pts[i - 1], pts[(i + 1) % m]
        else:
            a, b = pts[max(i - 1, 0)], pts[min(i + 1, m - 1)]
        t = b - a
        T.append(t.normalized() if t.length > 1e-9 else Vector((0, 1, 0)))
    up = Vector((0, 1, 0)) if abs(T[0].y) < 0.9 else Vector((1, 0, 0))
    N = T[0].cross(up).normalized()
    verts, L = [], [0.0]
    for i in range(1, m):
        L.append(L[-1] + (pts[i] - pts[i - 1]).length)
    for i in range(m):
        if i > 0:
            N = T[i - 1].rotation_difference(T[i]) @ N
        B = T[i].cross(N).normalized()
        Nn = B.cross(T[i]).normalized()
        for k in range(n):
            a = 2 * PI * k / n
            verts.append(tuple(pts[i] + (Nn * math.cos(a) + B * math.sin(a)) * rs[i]))
    faces, uvs = [], []
    C = 2 * PI * max(rs)
    segs = m if closed else m - 1
    for i in range(segs):
        i2 = (i + 1) % m
        l1, l2 = L[i], (L[i2] if i2 > i else L[-1] + (pts[0] - pts[-1]).length)
        for k in range(n):
            k2 = (k + 1) % n
            faces.append((i * n + k, i * n + k2, i2 * n + k2, i2 * n + k))
            uvs.append([(l1, k / n * C), (l1, (k + 1) / n * C), (l2, (k + 1) / n * C), (l2, k / n * C)])
    if caps and not closed:
        faces.append(tuple(range(n - 1, -1, -1)))
        uvs.append([(0, 0)] * n)
        faces.append(tuple((m - 1) * n + k for k in range(n)))
        uvs.append([(0, 0)] * n)
    return mk(name, verts, faces, mat, uvs=uvs, smooth=True, **kw)


def loft(rings, mat, name='loft', n=24, cap_top=False, cap_bot=False, uv_angle=False, **kw):
    """Surface through elliptic rings [(rx, rz, y, cx, cz), ...] bottom->top (web local).
    Normals point outward when rings go upward (or inward when they go down inside a bowl)."""
    verts = []
    for (rx, rz, y, cx, cz) in rings:
        for k in range(n):
            a = 2 * PI * k / n
            verts.append((cx + rx * math.cos(a), y, cz + rz * math.sin(a)))
    faces, uvs = [], []
    acc = 0.0
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        dl = math.hypot((r1[0] + r1[1]) / 2 - (r0[0] + r0[1]) / 2, r1[2] - r0[2])
        C = PI * (r0[0] + r0[1])
        for k in range(n):
            k2 = (k + 1) % n
            faces.append((j * n + k, (j + 1) * n + k, (j + 1) * n + k2, j * n + k2))
            if uv_angle:
                uvs.append([(k / n, r0[2]), (k / n, r1[2]), ((k + 1) / n, r1[2]), ((k + 1) / n, r0[2])])
            else:
                uvs.append([(k / n * C, acc), (k / n * C, acc + dl), ((k + 1) / n * C, acc + dl), ((k + 1) / n * C, acc)])
        acc += dl
    if cap_bot:
        faces.append(tuple(range(n)))
        r = rings[0]
        uvs.append([(r[3] + r[0] * math.cos(2 * PI * k / n), r[4] + r[1] * math.sin(2 * PI * k / n)) for k in range(n)])
    if cap_top:
        j = len(rings) - 1
        faces.append(tuple(j * n + k for k in range(n - 1, -1, -1)))
        r = rings[-1]
        uvs.append([(r[3] + r[0] * math.cos(2 * PI * k / n), r[4] + r[1] * math.sin(2 * PI * k / n))
                    for k in range(n - 1, -1, -1)])
    return mk(name, verts, faces, mat, uvs=uvs, smooth=True, **kw)


def lathe(profile, mat, name='lathe', n=24, sx=1.0, sz=1.0, cap_top=False, cap_bot=False, **kw):
    """profile [(r, y)] bottom->top, elliptic if sx != sz."""
    return loft([(r * sx, r * sz, y, 0.0, 0.0) for (r, y) in profile], mat, name, n, cap_top, cap_bot, **kw)


def pillow(w, d, t, mat, name='pillow', n=10, flat=0.55, pinch=0.07, lump=0.0, **kw):
    """Soft cushion lying flat: w along x, d along z, thickness t; bottom at y=0, centred in x/z.
    flat < 1 flattens the bottom half. UV = local (x, z) metres, centred on the cushion."""
    idx, verts, uvs, faces = {}, [], [], []
    seam = t / 2 * flat
    rr = lib.rng

    def hgt(u, v):
        return max(0.0, (1 - abs(u) ** 2.6) * (1 - abs(v) ** 2.6)) ** 0.42

    for side in (1, -1):
        for j in range(n + 1):
            for i in range(n + 1):
                border = i in (0, n) or j in (0, n)
                if border and side == -1:
                    idx[(side, i, j)] = idx[(1, i, j)]
                    continue
                u, v = -1 + 2 * i / n, -1 + 2 * j / n
                px = u * w / 2 * (1 - pinch * (1 - v * v))
                pz = v * d / 2 * (1 - pinch * (1 - u * u))
                hh = hgt(u, v) * t / 2 * (1.0 if side > 0 else flat)
                if lump and side > 0 and not border:
                    hh *= 1 + rr.uniform(-lump, lump)
                idx[(side, i, j)] = len(verts)
                verts.append((px, seam + side * hh, pz))
    for side in (1, -1):
        for j in range(n):
            for i in range(n):
                q = [idx[(side, i, j)], idx[(side, i, j + 1)], idx[(side, i + 1, j + 1)], idx[(side, i + 1, j)]]
                if side < 0:
                    q = q[::-1]
                faces.append(tuple(q))
                uvs.append([(verts[k][0], verts[k][2]) for k in q])
    return mk(name, verts, faces, mat, uvs=uvs, smooth=True, **kw)


def panel(w, h, t, mat, name='panel', mat_edge=None, **kw):
    """Flat board in the x/y plane facing +z (thickness t toward -z), UV front = (x+w/2, y) metres.
    Bottom-centre at origin. Back face omitted (hung on a wall)."""
    x0, x1 = -w / 2, w / 2
    vs = [(x0, 0, 0), (x1, 0, 0), (x1, h, 0), (x0, h, 0), (x0, 0, -t), (x1, 0, -t), (x1, h, -t), (x0, h, -t)]
    f = [(0, 1, 2, 3), (1, 5, 6, 2), (3, 2, 6, 7), (4, 0, 3, 7), (4, 5, 1, 0)]
    uv = [[(0, 0), (w, 0), (w, h), (0, h)]] + [[(0, 0), (t, 0), (t, h), (0, h)]] * 4
    mats = [mat, mat_edge or mat]
    return mk(name, vs, f, mat, uvs=uv, mats=mats, midx=[0, 1, 1, 1, 1], **kw)


def chamfer_rect(w, d, c):
    x, z = w / 2, d / 2
    return [(-x + c, -z), (x - c, -z), (x, -z + c), (x, z - c), (x - c, z), (-x + c, z), (-x, z - c), (-x, -z + c)]


def ellipse(cx, cz, rx, rz, n=32):
    return [(cx + rx * math.cos(2 * PI * k / n), cz + rz * math.sin(2 * PI * k / n)) for k in range(n)]


# ================================================================================================
# material recipes (all non metallic; the albedo carries the look)
# ================================================================================================
def M(name, base, atlas, rough=0.6, **kw):
    return material(P + name, base, rough=rough, atlas=atlas, **kw)


def _mottle(nb, c, var=0.05, sc=8.0):
    n = nb.noise(nb.pos(), sc, 5, 0.55)
    return nb.mix(nb.maprange(n, 0.3, 0.7, 0, 1), hexmul(c, 1 - var), hexmul(c, 1 + var))


def paint(c, var=0.035, sc=9.0):
    return lambda nb: _mottle(nb, c, var, sc)


def wood(light, mid, dark, sy=55.0, rings=22.0, big=0.35):
    """fine straight grain along U (box UVs put U on the long edge), subtle figure and board-to-board tone."""
    def f(nb):
        uv = nb.uv()
        streak = nb.noise(nb.math_v(uv, (3.0, sy * 2.2, 1.0), 'MULTIPLY'), 1.0, 7, 0.65)
        fine = nb.noise(nb.math_v(uv, (8.0, sy * 6.0, 1.0), 'MULTIPLY'), 1.0, 3, 0.5)
        fig = nb.wave(uv, rings * 2.5, 2.5, 2.0, 'BANDS', 'Y', 'SAW')
        a = nb.math(nb.math(nb.math(streak, 0.55), nb.math(fine, 0.25), 'ADD'), nb.math(fig, 0.2), 'ADD')
        c = nb.ramp(a, [(0.30, dark), (0.50, mid), (0.70, light)])
        g = nb.noise(nb.pos(), 1.7, 3, 0.5)
        return nb.mix(nb.maprange(g, 0.35, 0.7, 0, big), c, dark)
    return f


def fabric(c, var=0.06, rib=0.0):
    def f(nb):
        p = nb.pos()
        n = nb.noise(p, 14.0, 6, 0.6)
        base = nb.mix(nb.maprange(n, 0.25, 0.75, 0, 1), hexmul(c, 1 - var), hexmul(c, 1 + var))
        if rib:
            w = nb.wave(nb.uv(), rib, 0.0, 0.0, 'BANDS', 'X')
            base = nb.mix(nb.maprange(w, 0, 1, 0, 0.08), base, hexmul(c, 0.7))
        return base
    return f


def ellmask(nb, u, v, cx, cy, rx, ry, ang=0.0, soft=0.12):
    du = nb.math(u, cx, 'SUBTRACT')
    dv = nb.math(v, cy, 'SUBTRACT')
    if ang:
        ca, sa = math.cos(ang), math.sin(ang)
        du, dv = (nb.math(nb.math(du, ca), nb.math(dv, sa), 'ADD'),
                  nb.math(nb.math(dv, ca), nb.math(du, -sa), 'ADD'))
    du = nb.math(du, 1.0 / rx)
    dv = nb.math(dv, 1.0 / ry)
    d = nb.math(nb.math(nb.math(du, du), nb.math(dv, dv), 'ADD'), 0.5, 'POWER')
    return nb.maprange(d, 1 - soft, 1 + soft, 1.0, 0.0)


def vor2(nb, vec, scale, rand=1.0, feature='F1'):
    nd = nb.node('ShaderNodeTexVoronoi', voronoi_dimensions='2D', feature=feature)
    nb._in(nd, 'Vector', vec)
    nb._in(nd, 'Scale', scale)
    nb._in(nd, 'Randomness', rand)
    return nd.outputs['Distance'], nd.outputs['Color'], nd.outputs['Position']


def duvet_tex(nb):
    """navy duvet with turquoise / blue polka dots of many sizes (photo 04)."""
    uv = nb.uv()
    navy = _mottle(nb, '#15244c', 0.08, 6.0)
    # big dots
    S = 3.4
    d, rc, _ = vor2(nb, uv, S, 0.9)
    r, g, b = nb.sep(rc)[0], nb.sep(rc)[1], nb.sep(rc)[2]
    R = nb.math(nb.math(r, 0.075 * S), 0.035 * S, 'ADD')
    big = nb.maprange(nb.math(d, R, 'SUBTRACT'), -0.012, 0.004, 1, 0)
    pal = nb.ramp(g, [(0, '#2f8fc6'), (0.3, '#3db6cf'), (0.55, '#62c9d8'), (0.8, '#2b6fb6')], 'CONSTANT')
    inner = nb.maprange(nb.math(d, nb.math(R, 0.5), 'SUBTRACT'), -0.01, 0.004, 1, 0)
    inner_c = nb.ramp(b, [(0, '#9fe3ec'), (0.45, '#1c3c78'), (0.7, '#7fd6e2')], 'CONSTANT')
    dot = nb.mix(inner, pal, inner_c)
    has = nb.math(r, 0.12, 'GREATER_THAN')
    c = nb.mix(nb.math(big, has), navy, dot)
    # small dots (lime / white / light blue)
    S2 = 11.0
    d2, rc2, _ = vor2(nb, nb.math_v(uv, (0.37, 0.71, 0), 'ADD'), S2, 1.0)
    r2, g2 = nb.sep(rc2)[0], nb.sep(rc2)[1]
    R2 = nb.math(nb.math(r2, 0.006 * S2), 0.008 * S2, 'ADD')
    small = nb.maprange(nb.math(d2, R2, 'SUBTRACT'), -0.03, 0.01, 1, 0)
    show = nb.math(g2, 0.35, 'GREATER_THAN')
    sc = nb.ramp(r2, [(0, '#b9d94c'), (0.45, '#e9eef0'), (0.75, '#8fd3e6')], 'CONSTANT')
    nb_big = nb.math(1.0, nb.math(big, has), 'SUBTRACT')
    return nb.mix(nb.math(nb.math(small, show), nb_big), c, sc)


def star_tex(nb):
    """cream cushion with black 5-point stars."""
    uv = nb.uv()
    base = _mottle(nb, '#e9e1d2', 0.04, 10.0)
    S = 12.0
    d, rc, pos = vor2(nb, uv, S, 0.8)
    sv = nb.sep(nb.math_v(nb.math_v(uv, pos, 'SUBTRACT'), S, 'SCALE'))
    ang = nb.math(nb.math(sv[1], sv[0], 'ARCTAN2'), nb.math(nb.sep(rc)[1], 6.283), 'ADD')
    f = nb.math(nb.math(nb.math(nb.math(ang, 5.0), 0, 'COSINE'), 1.0, 'ADD'), 0.5)
    f = nb.math(f, 3.0, 'POWER')
    Ro = nb.math(nb.math(nb.sep(rc)[0], 0.16), 0.11, 'ADD')
    Rr = nb.math(Ro, nb.math(nb.math(f, 0.62), 0.38, 'ADD'))
    m = nb.maprange(nb.math(d, Rr, 'SUBTRACT'), -0.02, 0.01, 1, 0)
    m = nb.math(m, nb.math(nb.sep(rc)[2], 0.25, 'GREATER_THAN'))
    return nb.mix(m, base, '#1b1a1c')


def mandala_tex(nb):
    uv = nb.uv()
    sv = nb.sep(uv)
    rr = nb.math_v(uv, (0, 0, 0), 'LENGTH')
    ang = nb.math(sv[1], sv[0], 'ARCTAN2')
    petal = nb.math(nb.math(ang, 16.0), 0, 'COSINE')
    ring = nb.math(nb.math(nb.math(rr, 95.0), nb.math(petal, 1.3), 'ADD'), 0, 'SINE')
    m = nb.maprange(ring, 0.35, 0.65, 0, 1)
    base = _mottle(nb, '#ecebe6', 0.03)
    return nb.mix(nb.math(m, 0.85), base, '#7d7f86')


def mirror_tex(nb):
    """bathroom mirror (photo 06): a painted fake reflection of the tiled south wall, darker than the real wall
    (~0.78), at about half scale (it is seen ~2.5 m away): tile grid, the two listelo bands at their projected
    heights for an eye at ~1.6 m, the honey door architrave and, east of it, the dim lilac doorway."""
    p = nb.sep(nb.pos())
    x, h = p[0], p[2]
    br = nb.brick(nb.comb(x, h), '#b9b8b4', '#b0ada8', '#88847e', w=0.125, h=0.165, offset=0.0, mortar_size=0.0015,
                  smooth=0.2)
    c = nb.mix(nb.maprange(h, FL + 1.25, FL + 1.85, 0, 1), br, nb.mix(0.25, br, '#7d7a76'))   # dimmer near the top
    for (y0, y1) in ((FL + 1.38, FL + 1.415), (FL + 1.745, FL + 1.78)):
        inb = nb.math(nb.math(h, y0, 'GREATER_THAN'), nb.math(h, y1, 'LESS_THAN'), 'MULTIPLY')
        lv = nb.math(nb.math(h, y0, 'SUBTRACT'), 1.0 / (y1 - y0), 'MULTIPLY')
        fu = nb.math(nb.math(x, 1 / 0.035, 'MULTIPLY'), 0, 'FRACT')
        dia = nb.math(nb.math(nb.math(fu, 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'),
                      nb.math(nb.math(lv, 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'), 'ADD')
        dmask = nb.math(nb.math(dia, 0.42, 'LESS_THAN'), nb.math(dia, 0.28, 'GREATER_THAN'), 'MULTIPLY')
        edge = nb.math(nb.math(lv, 0.15, 'LESS_THAN'), nb.math(lv, 0.85, 'GREATER_THAN'), 'MAXIMUM')
        c = nb.mix(inb, c, nb.mix(nb.math(dmask, edge, 'MAXIMUM'), '#9c917a', '#2a2724'))
    # reflected door: honey architrave strip, then the open doorway (dim lilac hall) up to the mirror's east edge
    door = nb.math(x, -1.555, 'GREATER_THAN')
    c = nb.mix(door, c, nb.mix(nb.maprange(h, FL + 1.2, FL + 1.85, 0, 1), '#8a7f8e', '#6f6676'))
    strip = nb.math(nb.math(x, -1.675, 'GREATER_THAN'), nb.math(x, -1.555, 'LESS_THAN'), 'MULTIPLY')
    return nb.mix(strip, c, nb.mix(nb.maprange(nb.noise(nb.pos(), 30, 3, 0.5), 0.3, 0.7, 0, 1), '#8e5a2c', '#7a4a22'))


def wicker_tex(c1='#d4b88e', c2='#bf9f74', gap='#8a6e50', p=0.022):
    """basket weave: alternating cells of strands along u / along v."""
    def f(nb):
        uv = nb.uv()
        sv = nb.sep(uv)
        u, v = sv[0], sv[1]
        fu = nb.math(nb.math(u, 1 / p), 0, 'FRACT')
        fv = nb.math(nb.math(v, 1 / p), 0, 'FRACT')
        cell = nb.math(nb.math(nb.math(nb.math(u, 1 / p), 0, 'FLOOR'), nb.math(nb.math(v, 1 / p), 0, 'FLOOR'), 'ADD'), 2.0, 'MODULO')
        cell = nb.math(cell, 0, 'ABSOLUTE')
        pu = nb.math(nb.math(fv, PI), 0, 'SINE')   # strands along u (profile across v)
        pv = nb.math(nb.math(fu, PI), 0, 'SINE')
        prof = nb.mix(cell, (0, 0, 0, 1), (1, 1, 1, 1))
        prof = nb.math(nb.math(pu, nb.math(1, cell, 'SUBTRACT')), nb.math(pv, cell), 'ADD')
        n = nb.noise(nb.pos(), 20.0, 4, 0.6)
        base = nb.mix(nb.maprange(n, 0.3, 0.7, 0, 1), c2, c1)
        return nb.mix(nb.maprange(prof, 0.0, 0.55, 1, 0), base, gap)
    return f


def rush_tex(nb):
    """rush seat: concentric squares with diagonal seams."""
    uv = nb.uv()
    sv = nb.sep(uv)
    au, av = nb.math(sv[0], 0, 'ABSOLUTE'), nb.math(sv[1], 0, 'ABSOLUTE')
    q = nb.math(au, av, 'MAXIMUM')
    s = nb.math(nb.math(nb.math(q, 2 * PI / 0.011), 0, 'SINE'), 0.5)
    seam = nb.maprange(nb.math(nb.math(au, av, 'SUBTRACT'), 0, 'ABSOLUTE'), 0.0, 0.006, 1, 0)
    n = nb.noise(nb.pos(), 30.0, 3, 0.6)
    base = nb.mix(nb.maprange(n, 0.3, 0.7, 0, 1), '#a9844a', '#c9a565')
    c = nb.mix(nb.maprange(s, -0.5, 0.5, 0.45, 0), base, '#6d5228')
    return nb.mix(nb.math(seam, 0.7), c, '#5f4522')


def border_mat_tex(c_in, c_border, bw=0.04, w=0.62, d=0.40):
    def f(nb):
        sv = nb.sep(nb.uv())
        du = nb.math(nb.math(sv[0], 0, 'ABSOLUTE'), w / 2 - bw, 'GREATER_THAN')
        dv = nb.math(nb.math(sv[1], 0, 'ABSOLUTE'), d / 2 - bw, 'GREATER_THAN')
        m = nb.math(du, dv, 'MAXIMUM')
        rib = nb.wave(nb.uv(), 160.0, 0.5, 0.0, 'BANDS', 'X')
        inner = nb.mix(nb.maprange(rib, 0, 1, 0, 0.25), _mottle(nb, c_in, 0.08, 30), '#3b3833')
        return nb.mix(m, inner, _mottle(nb, c_border, 0.05, 20))
    return f


# ================================================================================================
# BEDROOM  (interior x 0.36..3.48, z -6.28..-1.72)
# ================================================================================================
def duvet(mat, cx, top, a, z_head, z_flat_end, r, y_bot, name='duvet'):
    H = (top - r) - y_bot
    arc = r * PI / 2

    def samples(lim, step):
        s = [lim * k / max(1, int(lim / step)) for k in range(int(lim / step) + 1)] if lim > 0 else [0.0]
        s += [lim + arc * k / 6 for k in range(1, 7)]
        nh = 8
        s += [lim + arc + H * k / nh for k in range(1, nh + 1)]
        return s

    Sx = samples(a, 0.075)
    S = [-q for q in reversed(Sx[1:])] + Sx
    Lz = z_flat_end - z_head
    Tz = samples(Lz, 0.06)

    def fold(q, lim):
        if q <= lim:
            return q, 0.0, 0.0
        e = q - lim
        if e <= arc:
            th = e / r
            return lim + r * math.sin(th), r * (1 - math.cos(th)), 0.0
        h = e - arc
        return lim + r, r + h, h

    D = r + H
    verts = []
    for t in Tz:
        for s in S:
            sg = 1 if s >= 0 else -1
            ox, dx, hx = fold(abs(s), a)
            oz, dz, hz = fold(t, Lz)
            drop = dx + dz - dx * dz / D
            kx, kz = hx / H, hz / H
            corner = min(kx, kz)
            wav_s = 0.024 * kx ** 1.3 * math.sin(2 * PI * t / 0.34 + 0.7 + 0.3 * math.sin(t * 7))
            wav_f = 0.024 * kz ** 1.3 * math.sin(2 * PI * s / 0.31 + 1.3)
            X = cx + sg * (ox + 0.07 * kx + wav_s + 0.06 * corner)
            Z = z_head + oz + 0.07 * kz + wav_f + 0.06 * corner
            Y = top - drop
            if drop < 0.03:
                k_ = 1 - drop / 0.03
                Y += k_ * (0.008 * math.sin(s * 6.3 + 1) * math.sin(t * 4.1) + 0.012 * max(0, 1 - t / 0.5)
                           + 0.006 * math.sin(s * 11 + t * 7.3) + 0.004 * math.sin(t * 13 - s * 3))
            Y = max(Y, y_bot - 0.03 + 0.01 * math.sin(s * 9 + t * 7))
            verts.append((X, Y, Z))
    nS = len(S)
    faces, uvs = [], []
    for j in range(len(Tz) - 1):
        for i in range(nS - 1):
            q = (j * nS + i, (j + 1) * nS + i, (j + 1) * nS + i + 1, j * nS + i + 1)
            faces.append(q)
            uvs.append([(S[i], Tz[j]), (S[i], Tz[j + 1]), (S[i + 1], Tz[j + 1]), (S[i + 1], Tz[j])])
    ob = mk(name, verts, faces, mat, uvs=uvs, smooth=True, dens=1.3)
    # thick rolled hem along the head edge + hem along the bottom
    head = [verts[i] for i in range(nS)]
    hem = [(p[0], p[1] - 0.012, p[2] + 0.004) for p in head]
    tube(hem, 0.014, mat, name='duvet_hem', n=6, caps=True)
    return ob


def headboard(m, cx, zb):
    """painted panelled headboard (photo 04/29), back at z=zb, front toward +z. Top at FL+1.20 so ~25 cm of the
    upper panels, the frieze with the carved sun and the roll show above the leaning pillows."""
    parts = []
    W = 1.62
    t = 0.022
    pw = 0.10           # post width/depth
    parts.append(box(W - 0.10, 1.12, t, m, cx, FL + 0.10, zb + t / 2, name=P + 'hb_back'))
    for s in (-1, 1):
        parts.append(box(pw, 1.20, pw, m, cx + s * (W / 2 - pw / 2), FL, zb + pw / 2, bevel=0.010, name=P + 'hb_post'))
        parts.append(box(pw + 0.016, 0.03, pw + 0.016, m, cx + s * (W / 2 - pw / 2), FL + 1.20, zb + pw / 2, bevel=0.01,
                         name=P + 'hb_cap'))
    fz = zb + t + 0.012
    for (y0, h) in ((FL + 0.45, 0.10), (FL + 1.00, 0.08)):
        parts.append(box(W - 0.15, h, 0.024, m, cx, y0, fz, bevel=0.006, name=P + 'hb_rail'))
    for xo in (-(W / 2 - 0.13), 0.0, W / 2 - 0.13):
        parts.append(box(0.065, 0.45, 0.024, m, cx + xo, FL + 0.55, fz, bevel=0.006, name=P + 'hb_stile'))
    # moulded top: board + roll
    parts.append(box(W - 0.06, 0.10, 0.05, m, cx, FL + 1.08, zb + 0.025, bevel=0.008, name=P + 'hb_frieze'))
    parts.append(cyl(0.038, 0.038, W - 0.02, m, cx - (W - 0.02) / 2, FL + 1.205, zb + 0.032, rz=-PI / 2, n=14,
                     caps=(True, True), name=P + 'hb_roll'))
    parts.append(box(W, 0.02, 0.08, m, cx, FL + 1.18, zb + 0.04, bevel=0.006, name=P + 'hb_lip'))
    # carved sun medallion
    parts.append(cyl(0.032, 0.036, 0.012, m, cx, FL + 1.13, zb + 0.05, rx=PI / 2, n=16, name=P + 'hb_sun'))
    for k in range(8):
        a = 2 * PI * k / 8
        parts.append(beam((cx + math.cos(a) * 0.035, FL + 1.13 + math.sin(a) * 0.035, zb + 0.058),
                          (cx + math.cos(a) * 0.058, FL + 1.13 + math.sin(a) * 0.058, zb + 0.058), 0.010, 0.008, m,
                          name='hb_ray', up=(0, 0, 1)))
    return merge(parts, 'cabecero')


def table_lamp(cx, y, cz, m_base, m_shade, m_metal, name, light=True, watts=14):
    parts = [lathe([(0.0, 0.0), (0.045, 0.0), (0.05, 0.01), (0.075, 0.05), (0.08, 0.085), (0.07, 0.12),
                    (0.04, 0.15), (0.02, 0.165), (0.018, 0.18)], m_base, name + '_base', n=20, cap_top=True,
                   x=cx, y=y, z=cz)]
    parts.append(cyl(0.006, 0.006, 0.09, m_metal, cx, y + 0.18, cz, n=6, name=P + name + '_rod'))
    shade = lathe([(0.115, 0.0), (0.118, 0.004), (0.085, 0.16), (0.082, 0.165)], m_shade, name + '_shade', n=24,
                  x=cx, y=y + 0.17, z=cz)
    # inner face of the shade (lit from inside)
    inner = lathe([(0.079, 0.163), (0.082, 0.158), (0.113, 0.006), (0.11, 0.002)], m_shade, name + '_shade_in',
                  n=24, x=cx, y=y + 0.17, z=cz)
    ob = merge(parts, name)
    if light:
        lamp(cx, y + 0.25, cz, '#ffc98a', watts, radius=0.03, moods=('tarde', 'noche'), name=P + name + '_luz',
             glow=(0.45, '#ffcf8f'))
    return ob, shade, inner


def louvres(x0, x1, y0, y1, zf, m, pitch=0.032, depth=0.032, th=0.008, tilt=0.75):
    """horizontal louvre slats (web x from x0..x1 at plane z=zf facing +z), returned as verts/faces lists."""
    verts, faces = [], []
    n = max(1, int((y1 - y0) / pitch))
    for k in range(n):
        yc = y0 + (k + 0.5) * (y1 - y0) / n
        c, s = math.cos(tilt), math.sin(tilt)
        # cross-section in (z, y): rectangle depth x th rotated by tilt (front edge lower)
        pts = []
        for (dz, dy) in ((depth / 2, th / 2), (depth / 2, -th / 2), (-depth / 2, -th / 2), (-depth / 2, th / 2)):
            pts.append((zf + dz * c + dy * s, yc - dz * s + dy * c))
        b = len(verts)
        for (zz, yy) in pts:
            verts.append((x0, yy, zz))
        for (zz, yy) in pts:
            verts.append((x1, yy, zz))
        for i in range(4):
            j = (i + 1) % 4
            faces.append((b + j, b + 4 + j, b + 4 + i, b + i))
    return verts, faces


def wardrobe(m, m_in, m_knob):
    """built-in louvred wardrobe against the west wall (photos 04/24): front at x=0.96, z -3.42..-1.72."""
    x_back, xf = 0.37, 0.955
    z0, z1 = -3.42, -1.722
    H = 2.60
    zc = (z0 + z1) / 2
    W = z1 - z0
    parts = []
    # carcass: north side, top; front frame
    parts.append(box(xf - x_back - 0.02, H, 0.02, m, (x_back + xf - 0.02) / 2, FL, z0 + 0.01, name=P + 'ward_side'))
    parts.append(box(xf - x_back - 0.02, 0.02, W, m, (x_back + xf - 0.02) / 2, FL + H - 0.02, zc, name=P + 'ward_top'))
    parts.append(box(0.02, H - 0.05, W - 0.04, m_in, xf - 0.045, FL + 0.03, zc, name=P + 'ward_inside'))
    # front frame (faces +x). built in local frame: we use boxes rotated: frame along z
    fr = 0.045
    for (y, h) in ((FL, 0.08), (FL + 1.98, 0.05), (FL + H - 0.06, 0.06)):
        parts.append(box(0.03, h, W - 2 * fr, m, xf - 0.015, y, zc, bevel=0.004, name=P + 'ward_rail'))
    for zz in (z0 + fr / 2, z1 - fr / 2):
        parts.append(box(0.03, H, fr, m, xf - 0.015, FL, zz, bevel=0.004, name=P + 'ward_stile'))
    parts.append(box(0.03, 0.04, W + 0.02, m, xf - 0.01, FL + H - 0.02, zc - 0.01, bevel=0.006, name=P + 'ward_cornice'))
    # doors
    nd = 4
    zi0, zi1 = z0 + fr, z1 - fr
    dw = (zi1 - zi0) / nd
    lv, lf = [], []
    for i in range(nd):
        za, zb = zi0 + i * dw + 0.003, zi0 + (i + 1) * dw - 0.003
        for (ya, yb, rails) in ((FL + 0.08, FL + 1.975, (0.07, 0.10)), (FL + 2.03, FL + H - 0.065, (0.05, 0.05))):
            # door frame: stiles + rails, 0.025 thick, front at xf+0.02
            st = 0.05
            xd = xf + 0.006
            parts.append(box(0.026, yb - ya, st, m, xd, ya, za + st / 2, bevel=0.004, name=P + 'door_st'))
            parts.append(box(0.026, yb - ya, st, m, xd, ya, zb - st / 2, bevel=0.004, name=P + 'door_st'))
            parts.append(box(0.026, rails[1], zb - za - 2 * st, m, xd, yb - rails[1], (za + zb) / 2, bevel=0.003, name=P + 'door_rl'))
            parts.append(box(0.026, rails[0], zb - za - 2 * st, m, xd, ya, (za + zb) / 2, bevel=0.003, name=P + 'door_rl'))
            panels = [(ya + rails[0], yb - rails[1])]
            if yb - ya > 1.2:
                ym = ya + 0.62
                parts.append(box(0.026, 0.07, zb - za - 2 * st, m, xd, ym, (za + zb) / 2, bevel=0.003, name=P + 'door_rl'))
                panels = [(ya + rails[0], ym), (ym + 0.07, yb - rails[1])]
            for (pa, pb) in panels:
                v, f = louvres(-(zb - st) , -(za + st), pa, pb, 0.0, m, pitch=0.034, depth=0.024, th=0.007, tilt=0.6)
                b = len(lv)
                # map local (x=-z, y, z=0) -> world: x = xd (plane), z = -lx
                lv += [(xd + zz, yy, -xx) for (xx, yy, zz) in v]
                lf += [tuple(b + k for k in q) for q in f]
        parts.append(lib.cyl(0.011, 0.011, 0.02, m_knob, xf + 0.02, FL + 1.0, (za + zb) / 2 + (0.14 if i % 2 == 0 else -0.14),
                             rz=-PI / 2, n=10, caps=(True, False), name=P + 'ward_knob'))
    parts.append(mk('ward_louvres', lv, lf, m))
    return merge(parts, 'armario')


def red_chair(m_red, m_rush, cx, cz, ry):
    """traditional Canarian rush-seat chair painted red with flowers (photo 24)."""
    parts = []
    sw, sd, sh = 0.40, 0.36, 0.42
    leg_prof = [(0.016, 0.0), (0.018, 0.02), (0.015, 0.08), (0.019, 0.12), (0.014, 0.17), (0.017, 0.30),
                (0.015, sh)]
    for sx in (-1, 1):
        parts.append(lathe(leg_prof, m_red, 'rc_leg', n=8, x=sx * (sw / 2 - 0.02), z=sd / 2 - 0.02))
        back = [(0.016, 0.0), (0.019, 0.02), (0.016, 0.1), (0.018, 0.2), (0.015, 0.45), (0.017, 0.7),
                (0.016, 0.9), (0.02, 0.93), (0.012, 0.96), (0.0, 0.97)]
        parts.append(lathe(back, m_red, 'rc_post', n=8, x=sx * (sw / 2 - 0.025), z=-sd / 2 + 0.02, rx=-0.08))
    # rungs
    for (y, zz, xx) in ((0.12, sd / 2 - 0.02, 0), (0.22, sd / 2 - 0.02, 0), (0.15, -sd / 2 + 0.02, 0)):
        parts.append(tube([(-(sw / 2 - 0.02), y, zz), (sw / 2 - 0.02, y, zz)], 0.009, m_red, 'rc_rung', n=6))
    for sx in (-1, 1):
        for y in (0.10, 0.20):
            parts.append(tube([(sx * (sw / 2 - 0.02), y, sd / 2 - 0.02), (sx * (sw / 2 - 0.025), y, -sd / 2 + 0.02)], 0.008,
                              m_red, 'rc_rung', n=6))
    # seat frame + rush
    parts.append(box(sw - 0.01, 0.035, sd - 0.01, m_rush, 0, sh - 0.035, 0, bevel=0.012, seg=2, name=P + 'rc_seat'))
    # ladder back slats (gently curved)
    for (y, h) in ((0.58, 0.07), (0.70, 0.07), (0.82, 0.08)):
        pts = [(-(sw / 2 - 0.03) + k * (sw - 0.06) / 6, sh + y - 0.42, -sd / 2 + 0.005 - 0.03 * (1 - ((k - 3) / 3) ** 2)
                - 0.04 * (y - 0.58)) for k in range(7)]
        vs, fs = [], []
        for i, p in enumerate(pts):
            vs += [(p[0], p[1], p[2] + 0.008), (p[0], p[1] + h, p[2] + 0.008), (p[0], p[1] + h, p[2] - 0.008), (p[0], p[1], p[2] - 0.008)]
        for i in range(len(pts) - 1):
            b = i * 4
            for k in range(4):
                k2 = (k + 1) % 4
                fs.append((b + k, b + 4 + k, b + 4 + k2, b + k2))
        fs.append((0, 1, 2, 3))
        fs.append((len(vs) - 1, len(vs) - 2, len(vs) - 3, len(vs) - 4))
        parts.append(mk('rc_slat', vs, fs, m_red, recalc=True))
    ob = merge(parts, 'silla_roja', cx, FL, cz, ry)
    return ob


def picture(cx, y0, zw, w, h, m_frame, m_pic, name, fw=0.025, depth=0.022):
    """frame hung on the north wall (front facing +z), bottom at y0."""
    parts = []
    for (px, py, pw, ph) in ((0, 0, w, fw), (0, h - fw, w, fw), (-w / 2 + fw / 2, fw, fw, h - 2 * fw), (w / 2 - fw / 2, fw, fw, h - 2 * fw)):
        parts.append(box(pw, ph, depth, m_frame, cx + px, y0 + py, zw + depth / 2, bevel=0.003, name=P + name + '_fr'))
    pic = panel(w - 2 * fw + 0.004, h - 2 * fw + 0.004, 0.004, m_pic, name + '_img', x=cx, y=y0 + fw - 0.002,
                z=zw + 0.006)
    # uv origin centred for the picture recipes
    fr = merge(parts, name + '_marco')
    return fr, pic


def pic_tex(kind):
    """simple illustration-like prints (cream mat + coloured figure)."""
    def f(nb):
        sv = nb.sep(nb.uv())
        u, v = sv[0], sv[1]
        base = _mottle(nb, '#ece3d1', 0.03)
        if kind == 0:   # bird-ish figure on a branch, warm colours
            body = ellmask(nb, u, v, 0.075, 0.11, 0.035, 0.05)
            head = ellmask(nb, u, v, 0.08, 0.17, 0.022, 0.022)
            wing = ellmask(nb, u, v, 0.07, 0.10, 0.02, 0.035, ang=0.4)
            c = nb.mix(body, base, '#b5452f')
            c = nb.mix(head, c, '#3b4f6b')
            c = nb.mix(wing, c, '#d8b04a')
            br = nb.math(nb.maprange(nb.math(nb.math(v, 0.055, 'SUBTRACT'), 0, 'ABSOLUTE'), 0.003, 0.006, 1, 0), 1)
            return nb.mix(br, c, '#4b3a2a')
        if kind == 1:   # two cats (black/white blobs)
            c = base
            for (cxu, col) in ((0.06, '#222222'), (0.12, '#f3f1ea')):
                c = nb.mix(ellmask(nb, u, v, cxu, 0.05, 0.03, 0.035), c, col)
                c = nb.mix(ellmask(nb, u, v, cxu, 0.10, 0.022, 0.02), c, col)
            return nb.mix(ellmask(nb, u, v, 0.09, 0.02, 0.09, 0.012), c, '#9c8a6a')
        # kind 2: cat portrait
        c = nb.mix(ellmask(nb, u, v, 0.06, 0.06, 0.045, 0.05), base, '#2b2a2c')
        c = nb.mix(ellmask(nb, u, v, 0.06, 0.05, 0.02, 0.03), c, '#f0eee8')
        return nb.mix(ellmask(nb, u, v, 0.06, 0.115, 0.03, 0.03), c, '#2b2a2c')
    return f


def ceiling_light(cx, cz, rad, m_body, m_emit, m_grille, name, fan=True):
    y = TOP
    body = lathe([(rad * 0.985, -0.055), (rad, -0.045), (rad, -0.012), (rad * 0.96, 0.0)], m_body, name + '_aro',
                 n=36, x=cx, y=y - 0.0005, z=cz, grp='ceil')
    ring_in = rad * (0.45 if fan else 0.0)
    emit = loft([(rad * 0.985, rad * 0.985, -0.055, 0, 0), (ring_in + 0.01, ring_in + 0.01, -0.06, 0, 0)], m_emit,
                name + '_difusor', n=36, x=cx, y=y, z=cz, grp='ceil')
    out = [body, emit]
    if fan:
        out.append(cyl(ring_in + 0.012, ring_in + 0.012, 0.03, m_grille, cx, y - 0.068, cz, n=28, caps=(False, True),
                       name=P + name + '_rejilla', grp='ceil'))
    return out


def dormitorio(M_):
    X0, X1, Z0, Z1 = 0.36, 3.48, -6.28, -1.72
    bx = 2.01           # bed centre x: the m_casa bedroom door leaf (open 88 deg) reaches x ~1.12 at z -4.72
    zb = -6.27
    # ---- bed ----
    box(1.48, 0.26, 1.98, M_['base'], bx, FL, -5.21, bevel=0.01, name=P + 'cama_base')
    box(1.52, 0.28, 2.0, M_['sheet'], bx, FL + 0.27, -5.20, bevel=0.06, seg=3, name=P + 'colchon')
    duvet(M_['duvet'], bx, FL + 0.578, 0.70, -5.72, -4.26, 0.085, FL + 0.075)
    headboard(M_['hb'], bx, zb)
    # sleeping pillows (dark) leaning on the headboard + decorative cushions (photo 04)
    for s in (-1, 1):
        pillow(0.72, 0.50, 0.17, M_['pil_dark'], 'almohada', n=10, x=bx + s * 0.37, y=FL + 0.64, z=-6.10,
               rx=1.35, rz=s * 0.04, lump=0.04)
    pillow(0.46, 0.46, 0.14, M_['cush_lime_i'], 'cojin_verde', n=9, x=bx - 0.50, y=FL + 0.66, z=-5.93, rx=1.12,
           rz=0.08, ry=0.1)
    pillow(0.52, 0.52, 0.15, M_['cush_star'], 'cojin_estrellas', n=9, x=bx - 0.11, y=FL + 0.68, z=-5.86, rx=1.08,
           rz=-0.10, ry=0.08)
    pillow(0.48, 0.48, 0.14, M_['cush_mandala'], 'cojin_mandala', n=9, x=bx + 0.36, y=FL + 0.66, z=-5.92, rx=1.12,
           rz=0.05, ry=-0.08)
    # ---- nightstand W: painted drawer unit (photo 29) ----
    nx, nz = 0.83, -6.08
    parts = [box(0.40, 0.50, 0.36, M_['ns'], nx, FL + 0.06, nz, bevel=0.006, name=P + 'mn_caja')]
    parts.append(box(0.45, 0.025, 0.40, M_['ns'], nx, FL + 0.56, nz + 0.005, bevel=0.008, seg=2, name=P + 'mn_tapa'))
    for (lx, lz) in ((-0.17, -0.15), (0.17, -0.15), (-0.17, 0.15), (0.17, 0.15)):
        parts.append(box(0.04, 0.06, 0.04, M_['ns'], nx + lx, FL, nz + lz, name=P + 'mn_pata'))
    for k in range(3):
        y = FL + 0.085 + k * 0.155
        parts.append(box(0.34, 0.13, 0.018, M_['ns_dr'], nx, y, nz + 0.18 + 0.009, bevel=0.004, name=P + 'mn_cajon'))
        parts.append(lib.cyl(0.012, 0.009, 0.02, M_['knob'], nx, y + 0.065, nz + 0.198, rx=PI / 2, n=8, name=P + 'mn_tirador'))
    merge(parts, 'mesita_o')
    table_lamp(nx, FL + 0.585, nz - 0.02, M_['lamp_turq'], M_['shade'], M_['brass_i'], 'lampara_o', watts=16)
    # small framed photo + candle on it
    box(0.11, 0.14, 0.015, M_['frame_dk'], nx + 0.13, FL + 0.585, nz + 0.07, ry=-0.3, rx=-0.15, name=P + 'mn_foto')
    cyl(0.025, 0.025, 0.06, M_['candle_i'], nx - 0.13, FL + 0.585, nz + 0.10, n=12, name=P + 'mn_vela')
    # ---- nightstand E: small open table + lamp (photo 04) ----
    ex, ez = 3.04, -6.07
    parts = [box(0.40, 0.03, 0.38, M_['ns2'], ex, FL + 0.50, ez, bevel=0.008, seg=2, name=P + 'me_tapa')]
    parts.append(box(0.34, 0.02, 0.32, M_['ns2'], ex, FL + 0.14, ez, bevel=0.004, name=P + 'me_balda'))
    for (lx, lz) in ((-0.17, -0.16), (0.17, -0.16), (-0.17, 0.16), (0.17, 0.16)):
        parts.append(box(0.035, 0.50, 0.035, M_['ns2'], ex + lx, FL, ez + lz, bevel=0.004, name=P + 'me_pata'))
    for s in (-1, 1):
        parts.append(box(0.34, 0.05, 0.02, M_['ns2'], ex, FL + 0.44, ez + s * 0.16, name=P + 'me_falda'))
        parts.append(box(0.02, 0.05, 0.30, M_['ns2'], ex + s * 0.17, FL + 0.44, ez, name=P + 'me_falda'))
    merge(parts, 'mesita_e')
    table_lamp(ex, FL + 0.53, ez - 0.02, M_['lamp_turq'], M_['shade'], M_['brass_i'], 'lampara_e', watts=16)
    # ---- tall rice-paper floor lamp (photo 29) - emissive only ----
    fx, fz = 3.355, -6.16
    box(0.20, 0.025, 0.20, M_['iron_i'], fx, FL, fz, bevel=0.004, name=P + 'pie_base')
    box(0.18, 1.20, 0.18, M_['paper'], fx, FL + 0.025, fz, bevel=0.03, seg=3, name=P + 'pie_papel')
    # ---- wardrobe ----
    wardrobe(M_['ward'], M_['ward_in'], M_['knob'])
    # ---- red chair under the south window ----
    red_chair(M_['red'], M_['rush'], 3.08, -2.04, PI - 0.45)
    # ---- framed pictures above the bed ----
    for (px, py, w, h, k) in ((1.89, FL + 1.62, 0.21, 0.28, 0), (1.86, FL + 1.34, 0.24, 0.18, 1), (2.19, FL + 1.47, 0.18, 0.21, 2)):
        picture(px, py, Z0 + 0.002, w, h, M_['frame_wood'], M_['pic%d' % k], 'cuadro%d' % k)
    # ---- ceiling fan light (photos 04/24) ----
    ceiling_light(1.92, -4.0, 0.27, M_['ceil_body'], M_['ceil_emit'], M_['grille'], 'plafon_dorm', fan=True)
    lamp(1.92, TOP - 0.12, -4.0, '#fff1dc', 90, kind='AREA', size=0.4, moods=('noche',), name=P + 'plafon_dorm_luz')
    lamp(1.92, TOP - 0.12, -4.0, '#fff1dc', 30, kind='AREA', size=0.4, moods=('dia',), name=P + 'plafon_dorm_dia')
    # ---- pelmets (dark wood valance) over both windows (photos 24/29) + rolled blind ----
    box(0.15, 0.17, 1.42, M_['pelmet'], X1 - 0.077, FL + 2.20, -4.0, bevel=0.006, name=P + 'cenefa_e')
    box(0.10, 0.035, 1.30, M_['blind'], X1 - 0.06, FL + 2.17, -4.0, bevel=0.01, seg=2, name=P + 'estor_e')
    box(1.22, 0.17, 0.15, M_['pelmet'], 2.0, FL + 2.20, Z1 - 0.081, bevel=0.006, name=P + 'cenefa_s')
    box(1.10, 0.035, 0.10, M_['blind'], 2.0, FL + 2.17, Z1 - 0.066, bevel=0.01, seg=2, name=P + 'estor_s')


# ================================================================================================
# BATHROOM  (interior x -2.19..0.24, z -6.28..-5.01)
# ================================================================================================
def toilet(M_, cx, zw):
    cz = zw + 0.42
    rings = [(0.115, 0.15, 0.0, 0, -0.06), (0.11, 0.145, 0.06, 0, -0.06), (0.10, 0.14, 0.16, 0, -0.05),
             (0.12, 0.17, 0.27, 0, -0.02), (0.165, 0.23, 0.355, 0, 0.0), (0.18, 0.245, 0.385, 0, 0.0),
             (0.17, 0.235, 0.392, 0, 0.0)]
    parts = [loft(rings, M_['ceramic'], 'wc_taza', n=28, cap_top=True, x=cx, y=FL, z=cz)]
    # seat ring + closed lid (white)
    parts.append(loft([(0.18, 0.245, 0.0, 0, 0), (0.185, 0.25, 0.012, 0, 0), (0.183, 0.248, 0.022, 0, 0)], M_['seat'],
                      'wc_aro', n=28, x=cx, y=FL + 0.392, z=cz))
    parts.append(loft([(0.183, 0.248, 0.0, 0, 0.005), (0.185, 0.25, 0.018, 0, 0.005), (0.17, 0.235, 0.032, 0, 0.005),
                       (0.12, 0.17, 0.036, 0, 0.005)], M_['seat'], 'wc_tapa', n=28, cap_top=True, x=cx, y=FL + 0.414, z=cz))
    # cistern
    parts.append(box(0.38, 0.38, 0.17, M_['ceramic'], cx, FL + 0.40, zw + 0.085, bevel=0.03, seg=3, name=P + 'wc_cisterna'))
    parts.append(box(0.40, 0.035, 0.19, M_['ceramic'], cx, FL + 0.78, zw + 0.095, bevel=0.012, seg=2, name=P + 'wc_tapa_cis'))
    parts.append(cyl(0.018, 0.018, 0.012, M_['chrome'], cx, FL + 0.815, zw + 0.10, n=12, caps=(True, False), name=P + 'wc_pulsador'))
    merge(parts, 'inodoro')


def vanity(M_, x0, x1, zw):
    """olive louvred vanity with pink marble top + tan basin (photo 06), back against z=zw."""
    cx = (x0 + x1) / 2
    W, D, H = x1 - x0, 0.48, 0.80
    zc = zw + D / 2
    parts = [box(W - 0.06, 0.08, D - 0.06, M_['olive_dk'], cx, FL, zc - 0.03, name=P + 'lav_zocalo')]
    parts.append(box(W, H - 0.08, D, M_['olive'], cx, FL + 0.08, zc, bevel=0.005, top=False,
                     name=P + 'lav_mueble'))   # no top: it would cut across the basin
    zf = zw + D
    # drawer band + two louvred doors
    parts.append(box(W - 0.05, 0.11, 0.02, M_['olive'], cx, FL + H - 0.14, zf + 0.01, bevel=0.005, name=P + 'lav_cajon'))
    parts.append(cyl(0.016, 0.012, 0.02, M_['knob_b'], cx, FL + H - 0.085, zf + 0.02, rx=PI / 2, n=10, name=P + 'lav_tirador'))
    lv, lf = [], []
    for s in (-1, 1):
        dx = cx + s * (W / 4 - 0.005)
        dw = W / 2 - 0.035
        for (bx_, bw, by, bh) in ((dx - dw / 2 + 0.025, 0.05, FL + 0.11, 0.52), (dx + dw / 2 - 0.025, 0.05, FL + 0.11, 0.52)):
            parts.append(box(bw, bh, 0.022, M_['olive'], bx_, by, zf + 0.011, bevel=0.004, name=P + 'lav_st'))
        for (by, bh) in ((FL + 0.11, 0.05), (FL + 0.58, 0.05)):
            parts.append(box(dw - 0.1, bh, 0.022, M_['olive'], dx, by, zf + 0.011, bevel=0.004, name=P + 'lav_rl'))
        v, f = louvres(dx - dw / 2 + 0.05, dx + dw / 2 - 0.05, FL + 0.16, FL + 0.58, zf + 0.008, M_['olive'],
                       pitch=0.03, depth=0.02, th=0.006, tilt=0.6)
        b = len(lv)
        lv += v
        lf += [tuple(b + k for k in q) for q in f]
        parts.append(cyl(0.012, 0.01, 0.02, M_['knob_b'], dx - s * (dw / 2 - 0.06), FL + 0.45, zf + 0.022, rx=PI / 2, n=10,
                         name=P + 'lav_pomo'))
    parts.append(mk('lav_lamas', lv, lf, M_['olive']))
    merge(parts, 'lavabo_mueble')
    # marble top with convex front + basin hole
    bcz = zw + 0.25
    outline = [(-W / 2 - 0.03, 0.0)]
    for k in range(17):
        t = k / 16
        xx = -W / 2 - 0.03 + t * (W + 0.06)
        outline.append((xx, D + 0.02 + 0.045 * math.sin(PI * t)))
    outline.append((W / 2 + 0.03, 0.0))
    hole = ellipse(0.0, 0.25, 0.215, 0.165, 40)
    lib.prism(outline, 0.03, M_['marble'], cx, FL + H, zw, holes=[hole], vertical=False, name=P + 'lav_encimera')
    # basin (top mount)
    prof = [(1.12, 0.001), (1.11, 0.010), (1.04, 0.017), (0.97, 0.016), (0.93, 0.004), (0.90, -0.03), (0.80, -0.095),
            (0.58, -0.14), (0.3, -0.162), (0.0, -0.168)]
    lathe(prof, M_['ceramic'], 'lav_pila', n=32, sx=0.2, sz=0.152, x=cx, y=FL + H + 0.03, z=bcz)
    cyl(0.022, 0.022, 0.004, M_['chrome'], cx, FL + H + 0.03 - 0.168, bcz, n=12, name=P + 'lav_desague')
    # single lever mixer
    fz = zw + 0.06
    parts = [cyl(0.026, 0.028, 0.03, M_['chrome'], cx, FL + H + 0.03, fz, n=16, name=P + 'grifo_base')]
    parts.append(cyl(0.02, 0.022, 0.10, M_['chrome'], cx, FL + H + 0.06, fz, n=16, name=P + 'grifo_cuerpo'))
    parts.append(tube([(cx, FL + H + 0.15, fz), (cx, FL + H + 0.175, fz + 0.03), (cx, FL + H + 0.17, fz + 0.09),
                       (cx, FL + H + 0.14, fz + 0.12)], 0.011, M_['chrome'], 'grifo_cano', n=10))
    parts.append(beam((cx, FL + H + 0.165, fz - 0.005), (cx, FL + H + 0.205, fz - 0.045), 0.018, 0.008, M_['chrome'], 'grifo_maneta'))
    merge(parts, 'grifo')
    # bottles on the counter
    lathe([(0.0, 0.0), (0.034, 0.0), (0.036, 0.01), (0.036, 0.14), (0.03, 0.16), (0.012, 0.17), (0.012, 0.19), (0.0, 0.19)],
          M_['bottle_w'], 'bote_crema', n=14, x=x0 + 0.08, y=FL + H + 0.03, z=zw + 0.32)
    lathe([(0.0, 0.0), (0.03, 0.0), (0.032, 0.01), (0.032, 0.12), (0.016, 0.14), (0.011, 0.16), (0.011, 0.19), (0.0, 0.19)],
          M_['bottle_k'], 'bote_negro', n=14, x=x1 - 0.07, y=FL + H + 0.03, z=zw + 0.08)


def mirror_cabinet(M_, x0, x1, zw):
    cx = (x0 + x1) / 2
    W, H, D = x1 - x0 + 0.02, 1.05, 0.14
    y0 = FL + 1.12
    parts = [box(W, H, D - 0.02, M_['olive'], cx, y0, zw + (D - 0.02) / 2, bevel=0.006, name=P + 'esp_caja')]
    zf = zw + D - 0.02
    # louvred top doors
    lv, lf = [], []
    for s in (-1, 1):
        dx = cx + s * (W / 4)
        dw = W / 2 - 0.02
        parts.append(box(dw, 0.035, 0.02, M_['olive'], dx, y0 + H - 0.26, zf + 0.01, bevel=0.003, name=P + 'esp_rl'))
        parts.append(box(dw, 0.035, 0.02, M_['olive'], dx, y0 + H - 0.04, zf + 0.01, bevel=0.003, name=P + 'esp_rl'))
        for e in (-1, 1):
            parts.append(box(0.035, 0.26, 0.02, M_['olive'], dx + e * (dw / 2 - 0.0175), y0 + H - 0.265, zf + 0.01, bevel=0.003,
                             name=P + 'esp_st'))
        v, f = louvres(dx - dw / 2 + 0.035, dx + dw / 2 - 0.035, y0 + H - 0.225, y0 + H - 0.04, zf + 0.006, M_['olive'],
                       pitch=0.026, depth=0.018, th=0.005, tilt=0.6)
        b = len(lv)
        lv += v
        lf += [tuple(b + k for k in q) for q in f]
    parts.append(mk('esp_lamas', lv, lf, M_['olive']))
    # gold frame + mirror glass (recessed)
    mw, mh = W - 0.10, H - 0.36
    my0 = y0 + 0.05
    fw = 0.035
    for (px, py, pw, ph) in ((0, 0, mw, fw), (0, mh - fw, mw, fw), (-mw / 2 + fw / 2, fw, fw, mh - 2 * fw),
                             (mw / 2 - fw / 2, fw, fw, mh - 2 * fw)):
        parts.append(box(pw, ph, 0.03, M_['gold'], cx + px, my0 + py, zf + 0.012, bevel=0.006, seg=2, name=P + 'esp_marco'))
    merge(parts, 'espejo_mueble')
    panel(mw - 2 * fw + 0.004, mh - 2 * fw + 0.004, 0.004, M_['mirror'], 'espejo', x=cx, y=my0 + fw - 0.002, z=zf + 0.004)


def shower(M_, x0, x1, z0, z1):
    """raised tiled shower tray + teak duckboard + brass framed screen + black column (photos 05/06/17)."""
    zc = (z0 + z1) / 2
    box(x1 - x0, 0.10, z1 - z0, M_['tray'], (x0 + x1) / 2, FL, zc, bevel=0.006, name=P + 'ducha_plato')
    # duckboard: slats along x
    parts = []
    nsl = 8
    dz = (z1 - z0 - 0.08) / nsl
    for k in range(nsl):
        parts.append(box(x1 - x0 - 0.08, 0.022, dz - 0.012, M_['duck'], (x0 + x1) / 2, FL + 0.12,
                         z0 + 0.04 + (k + 0.5) * dz, bevel=0.004, name=P + 'tarima'))
    for xx in (x0 + 0.1, x1 - 0.1):
        parts.append(box(0.04, 0.02, z1 - z0 - 0.1, M_['duck'], xx, FL + 0.10, zc, name=P + 'tarima_rastrel'))
    merge(parts, 'ducha_tarima')
    # screen (brass frame, sliding panels) at x = x0
    sy0, sy1 = FL + 0.10, FL + 1.98
    fr = []
    fr.append(box(0.035, 0.03, z1 - z0, M_['brass'], x0 + 0.02, sy0, zc, bevel=0.004, name=P + 'mampara'))
    fr.append(box(0.035, 0.035, z1 - z0, M_['brass'], x0 + 0.02, sy1 - 0.035, zc, bevel=0.004, name=P + 'mampara'))
    halves = ((z0, zc + 0.05, x0 + 0.01), (zc - 0.05, z1, x0 + 0.03))
    for (za, zb_, xx) in halves:
        for zz in (za + 0.015, zb_ - 0.015):
            fr.append(box(0.016, sy1 - sy0 - 0.06, 0.03, M_['brass'], xx, sy0 + 0.03, zz, bevel=0.003, name=P + 'mampara'))
        for yy in (sy0 + 0.03, sy1 - 0.065):
            fr.append(box(0.016, 0.035, zb_ - za - 0.06, M_['brass'], xx, yy, (za + zb_) / 2, bevel=0.003, name=P + 'mampara'))
        box(0.006, sy1 - sy0 - 0.13, zb_ - za - 0.06, M_['glass'], xx, sy0 + 0.065, (za + zb_) / 2, kind='glass',
            name=P + 'mampara_vidrio', bottom=True)
    fr.append(box(0.025, 0.06, 0.035, M_['brass'], x0 + 0.035, FL + 1.05, zc + 0.12, bevel=0.005, name=P + 'mampara_tirador'))
    merge(fr, 'mampara_marco')
    # curtain rail + bunched curtain (inside the screen)
    tube([(x0 + 0.08, FL + 2.17, z0), (x0 + 0.08, FL + 2.17, z1)], 0.011, M_['white_i'], 'barra_cortina', n=8, caps=False)
    cv, cf, cu = [], [], []
    nz, ny = 22, 6
    za, zb_ = z0 + 0.04, z0 + 0.37
    for j in range(ny + 1):
        y = FL + 0.30 + (FL + 2.15 - FL - 0.30) * j / ny
        for i in range(nz + 1):
            t = i / nz
            zz = za + (zb_ - za) * t
            xx = x0 + 0.08 + 0.035 * math.sin(t * PI * 8) * (0.7 + 0.3 * j / ny) + 0.01 * math.sin(j * 1.3 + i)
            cv.append((xx, y, zz))
    for j in range(ny):
        for i in range(nz):
            a = j * (nz + 1) + i
            cf.append((a, a + 1, a + nz + 2, a + nz + 1))
            cu.append([(i / nz * 0.9, j / ny * 1.85), ((i + 1) / nz * 0.9, j / ny * 1.85),
                       ((i + 1) / nz * 0.9, (j + 1) / ny * 1.85), (i / nz * 0.9, (j + 1) / ny * 1.85)])
    mk('cortina', cv, cf, M_['curtain'], uvs=cu, smooth=True)
    # shower column on the east wall (photos 05/17)
    px = x1 - 0.026
    pz = z0 + 0.30
    parts = [box(0.05, 1.42, 0.20, M_['black'], px, FL + 0.80, pz, bevel=0.006, seg=2, name=P + 'columna')]
    parts.append(box(0.45, 0.04, 0.21, M_['black'], x1 - 0.225, FL + 2.20, pz, bevel=0.008, seg=2, name=P + 'columna_rociador'))
    for (yy, r) in ((FL + 1.32, 0.03), (FL + 1.18, 0.034)):
        parts.append(cyl(r, r, 0.03, M_['chrome'], px - 0.025, yy, pz + 0.02, rz=PI / 2, n=16, caps=(True, False),
                         name=P + 'col_mando'))
    parts.append(beam((px - 0.05, FL + 1.18, pz + 0.02), (px - 0.06, FL + 1.10, pz + 0.04), 0.02, 0.012, M_['chrome'],
                      'col_maneta'))
    # hand shower in its holder + hose
    parts.append(box(0.035, 0.03, 0.03, M_['chrome'], px - 0.04, FL + 1.38, pz + 0.12, name=P + 'col_soporte'))
    parts.append(tube([(px - 0.05, FL + 1.33, pz + 0.13), (px - 0.05, FL + 1.55, pz + 0.135)], [0.012, 0.016], M_['chrome'],
                      'col_mango', n=10))
    parts.append(box(0.025, 0.11, 0.08, M_['chrome'], px - 0.05, FL + 1.55, pz + 0.135, bevel=0.01, seg=2, name=P + 'col_teleducha'))
    hose = []
    for k in range(13):
        t = k / 12
        hose.append((px - 0.05 - 0.04 * math.sin(PI * t), FL + 1.33 - 0.65 * math.sin(PI * t * 0.9) + 0.0 * t,
                     pz + 0.13 - 0.06 * t))
    hose[-1] = (px - 0.02, FL + 0.82, pz + 0.06)
    parts.append(tube(hose, 0.007, M_['chrome'], 'col_flexo', n=6))
    merge(parts, 'columna_ducha')


def towel_bar(M_, x0, x1, y, zw, m_towel, sg=1):
    tube([(x0, y, zw + sg * 0.06), (x1, y, zw + sg * 0.06)], 0.009, M_['chrome'], 'toallero', n=8)
    for xx in (x0 + 0.02, x1 - 0.02):
        cyl(0.015, 0.015, 0.06, M_['chrome'], xx, y, zw, rx=sg * PI / 2, n=10, name=P + 'toallero_sop')
    # towel draped over the bar: profile in (z, y), extruded along x
    prof = []
    for k in range(9):   # back sheet, bottom -> bar
        prof.append((zw + sg * (0.06 - 0.016 - 0.008 * math.sin(k)), y - 0.42 + 0.42 * k / 8))
    for k in range(1, 8):  # over the bar
        a = PI * k / 8
        prof.append((zw + sg * (0.06 - 0.016 * math.cos(a)), y + 0.016 * math.sin(a)))
    for k in range(9):   # front sheet, bar -> bottom
        prof.append((zw + sg * (0.06 + 0.016 + 0.01 * math.sin(k * 0.9)), y - 0.38 * k / 8))
    nx = 8
    vs, fs, us = [], [], []
    for i in range(nx + 1):
        xx = x0 + 0.03 + (x1 - x0 - 0.06) * i / nx
        for (zz, yy) in prof:
            vs.append((xx, yy, zz + 0.004 * math.sin(i * 1.9 + yy * 9)))
    n = len(prof)
    acc = [0.0]
    for k in range(1, n):
        acc.append(acc[-1] + math.hypot(prof[k][0] - prof[k - 1][0], prof[k][1] - prof[k - 1][1]))
    for i in range(nx):
        for k in range(n - 1):
            a = i * n + k
            fs.append((a, a + 1, a + n + 1, a + n) if sg > 0 else (a + n, a + n + 1, a + 1, a))
            u0, u1 = (x1 - x0) * i / nx, (x1 - x0) * (i + 1) / nx
            q = [(u0, acc[k]), (u0, acc[k + 1]), (u1, acc[k + 1]), (u1, acc[k])]
            us.append(q if sg > 0 else q[::-1])
    mk('toalla', vs, fs, m_towel, uvs=us, smooth=True)


def bano(M_):
    X0, X1, Z0, Z1 = -2.19, 0.24, -6.28, -5.01
    g = 0.002
    # the tiled walls themselves are part of the shell (m_casa 'casa_azulejo_bano'); fixtures sit g off the walls
    zt = Z0 + g      # north wall face
    shower(M_, -0.60, X1 - g, zt, Z1 - g)
    # photo 06 from the door: vanity first (west end), then the toilet, then the shower. The toilet stays west of
    # the door leaf (hinged at x -0.85, it swings open to x ~-0.79).
    vanity(M_, -2.15, -1.33, zt)
    mirror_cabinet(M_, -2.15, -1.33, zt)
    toilet(M_, -1.05, zt)
    # towel bar on the south wall west of the door, teal towel
    towel_bar(M_, -2.13, -1.73, FL + 1.05, Z1 - g, M_['towel_teal'], sg=-1)   # clear of the door architrave
    # toilet roll holder on the north wall between the toilet and the shower screen
    xr = -0.80
    tube([(xr, FL + 0.68, zt), (xr, FL + 0.68, zt + 0.07), (xr + 0.14, FL + 0.68, zt + 0.07)], 0.006,
         M_['chrome'], 'portarrollos', n=6)
    cyl(0.055, 0.055, 0.10, M_['paper_roll'], xr + 0.03, FL + 0.68 - 0.055, zt + 0.07, rz=-PI / 2, n=16,
        caps=(True, True), name=P + 'rollo')
    # iron wall shelf with flowers above the toilet (photo 06)
    shelf(M_, -1.05, FL + 1.45, zt)
    # bath mat (terrazzo look) in front of the vanity, west of the door opening
    box(0.48, 0.008, 0.40, M_['bathmat'], -1.64, FL + 0.002, -5.50, bevel=0.003, name=P + 'alfombrilla')
    # wicker laundry basket (SW corner, under the towel) + pedal bin beside it, both clear of the mat and the door
    prof = [(0.0, 0.0), (0.15, 0.0), (0.16, 0.02), (0.185, 0.30), (0.2, 0.33), (0.195, 0.345), (0.18, 0.34),
            (0.17, 0.31), (0.145, 0.03), (0.0, 0.03)]
    lathe(prof, M_['wicker_i'], 'cesta_ropa', n=24, sx=0.85, sz=0.85, x=-2.01, y=FL, z=-5.19)
    lathe([(0.0, 0.0), (0.10, 0.0), (0.105, 0.01), (0.105, 0.25), (0.1, 0.27), (0.07, 0.29), (0.0, 0.295)],
          M_['bin'], 'papelera', n=20, x=-1.725, y=FL, z=-5.14)
    # ceiling light
    # m_casa keeps the bathroom shutters (W5) closed: the light is on in every mood, as in an inside bathroom
    ceiling_light(-0.98, -5.645, 0.17, M_['ceil_body'], M_['ceil_emit_b'], M_['grille'], 'plafon_bano', fan=False)
    lamp(-0.98, TOP - 0.1, -5.645, '#fff4e2', 45, kind='AREA', size=0.25, moods=('dia', 'tarde', 'noche'),
         name=P + 'plafon_bano_luz')


def shelf(M_, cx, y, zw):
    m = M_['iron_i']
    parts = [box(0.36, 0.012, 0.12, m, cx, y, zw + 0.06, name=P + 'repisa')]
    for s in (-1, 1):
        pts = [(cx + s * 0.16, y - 0.12, zw + 0.005)]
        for k in range(1, 9):
            a = k / 8
            pts.append((cx + s * 0.16, y - 0.12 + 0.12 * a, zw + 0.005 + 0.11 * math.sin(a * PI / 2)))
        parts.append(tube(pts, 0.005, m, 'repisa_mensula', n=5))
    crest = []
    for k in range(21):
        t = k / 20
        crest.append((cx - 0.17 + 0.34 * t, y + 0.18 + 0.06 * math.sin(PI * t) + 0.02 * math.sin(t * PI * 6), zw + 0.008))
    parts.append(tube(crest, 0.005, m, 'repisa_cresta', n=5))
    for xx in (-0.15, 0.0, 0.15):
        parts.append(tube([(cx + xx, y, zw + 0.008), (cx + xx, y + 0.18 + 0.06 * math.sin(PI * (xx + 0.17) / 0.34), zw + 0.008)],
                          0.004, m, 'repisa_barrote', n=5))
    merge(parts, 'repisa_hierro')
    # little flower basket
    lathe([(0.0, 0.0), (0.09, 0.0), (0.11, 0.08), (0.0, 0.08)], M_['wicker_i'], 'repisa_cesta', n=12, sz=0.5,
          x=cx, y=y + 0.012, z=zw + 0.06)
    lib.seed(77)
    for k in range(9):
        a = k * 2.4
        col = M_['flower'] if k % 3 else M_['leaf_i']
        lathe([(0.0, 0.0), (0.03, 0.015), (0.032, 0.035), (0.0, 0.05)], col, 'repisa_flor', n=8,
              x=cx + 0.075 * math.cos(a) * (k / 9), y=y + 0.07 + 0.02 * (k % 3), z=zw + 0.06 + 0.03 * math.sin(a) * (k / 9))


# ================================================================================================
# PORCH  (atlas 'ext'; porch floor top y = 0.12)
# ================================================================================================
def porch_table(M_, cx, cz):
    m = M_['teak']
    H = 0.74
    L, Wd = 1.70, 0.92
    y = PF + H - 0.03
    parts = []
    frame = lib.prism(chamfer_rect(L, Wd, 0.09), 0.03, m, cx, y, cz, vertical=False, name=P + 'mesa_marco',
                      holes=[lib.rect(-0.78, -0.38, -0.055, 0.38), lib.rect(0.055, -0.38, 0.78, 0.38)])
    lib.bevel_obj(frame, 0.005, 1)
    parts.append(frame)
    for (a, b) in ((-0.78, -0.055), (0.055, 0.78)):
        n = 12
        dz = 0.76 / n
        for k in range(n):
            parts.append(box(b - a - 0.002, 0.022, dz - 0.008, m, cx + (a + b) / 2, y + 0.006, cz - 0.38 + (k + 0.5) * dz,
                             bevel=0.003, name=P + 'mesa_lama'))
        parts.append(box(b - a, 0.03, 0.05, m, cx + (a + b) / 2, y - 0.03, cz, name=P + 'mesa_trav'))
    # aprons + legs + stretchers
    for s in (-1, 1):
        parts.append(box(L - 0.30, 0.07, 0.025, m, cx, y - 0.07, cz + s * (Wd / 2 - 0.09), bevel=0.003, name=P + 'mesa_falda'))
        parts.append(box(0.025, 0.07, Wd - 0.22, m, cx + s * (L / 2 - 0.16), y - 0.07, cz, bevel=0.003, name=P + 'mesa_falda'))
    for (lx, lz) in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        parts.append(box(0.055, H - 0.03, 0.055, m, cx + lx * (L / 2 - 0.16), PF, cz + lz * (Wd / 2 - 0.09), bevel=0.006,
                         name=P + 'mesa_pata'))
    for s in (-1, 1):
        parts.append(box(0.035, 0.05, Wd - 0.24, m, cx + s * (L / 2 - 0.16), PF + 0.14, cz, bevel=0.004, name=P + 'mesa_trav2'))
    parts.append(box(L - 0.36, 0.05, 0.035, m, cx, PF + 0.14, cz, bevel=0.004, name=P + 'mesa_trav3'))
    return merge(parts, 'mesa_porche')


def folding_chair(m):
    """teak folding chair (photos 16/19/35), built at origin, front = +z, floor y=0."""
    parts = []
    sw = 0.44
    for s in (-1, 1):
        x = s * (sw / 2 - 0.02)
        parts.append(beam((x, 0.0, -0.20), (x, 0.92, -0.33), 0.038, 0.045, m, 'fc_post', bev=0.006))
        parts.append(beam((x * 0.98, 0.0, 0.26), (x * 0.98, 0.45, -0.13), 0.035, 0.04, m, 'fc_leg', bev=0.006))
        parts.append(beam((x * 1.07, 0.415, 0.23), (x * 1.07, 0.415, -0.28), 0.025, 0.055, m, 'fc_rail', bev=0.005,
                          up=(0, 1, 0)))
    for (zz, yy) in ((0.21, 0.42), (-0.24, 0.42)):
        parts.append(beam((-sw / 2, yy, zz), (sw / 2, yy, zz), 0.035, 0.03, m, 'fc_cross', bev=0.004, up=(0, 0, 1)))
    for k in range(6):
        x = -0.19 + k * 0.076
        parts.append(beam((x, 0.4515, 0.235), (x, 0.4515, -0.255), 0.058, 0.018, m, 'fc_slat', bev=0.004))
    # back: two rails + vertical slats, following the posts' incline
    def post_at(y):
        return -0.20 + (-0.13) * (y / 0.92)
    for (y, h) in ((0.84, 0.07), (0.56, 0.05)):
        zz = post_at(y) + 0.02
        parts.append(beam((-sw / 2 + 0.02, y, zz), (sw / 2 - 0.02, y, zz), h, 0.022, m, 'fc_brail', bev=0.005,
                          up=(0, 0, 1)))
    for k in range(7):
        x = -0.15 + k * 0.05
        y0, y1 = 0.585, 0.815
        parts.append(beam((x, y0, post_at(y0) + 0.025), (x, y1, post_at(y1) + 0.025), 0.034, 0.012, m, 'fc_bslat', bev=0.003))
    for (zz, yy) in ((0.22, 0.12), (-0.22, 0.12)):
        parts.append(beam((-sw / 2 + 0.03, yy, zz), (sw / 2 - 0.03, yy, zz), 0.025, 0.025, m, 'fc_str', up=(0, 0, 1)))
    return merge(parts, 'silla_plegable_tpl')


def lantern(M_, x, y, z, name):
    m = M_['iron']
    parts = [cyl(0.045, 0.05, 0.012, m, x, y, z, n=16, name=P + name + '_pie')]
    parts.append(cyl(0.007, 0.009, 0.05, m, x, y + 0.012, z, n=6, name=P + name + '_v1'))
    for k in range(4):
        pts = []
        for i in range(11):
            t = i / 10
            a = k * PI / 2 + t * PI * 1.2
            rr = 0.004 + 0.022 * math.sin(PI * t)
            pts.append((x + rr * math.cos(a), y + 0.06 + 0.17 * t, z + rr * math.sin(a)))
        parts.append(tube(pts, 0.0035, m, name + '_espiral', n=4, caps=False))
    parts.append(cyl(0.007, 0.007, 0.06, m, x, y + 0.225, z, n=6, name=P + name + '_v2'))
    yb = y + 0.285
    parts.append(cyl(0.042, 0.042, 0.01, m, x, yb, z, n=4, ry=PI / 4, name=P + name + '_base'))
    for k in range(4):
        a = PI / 4 + k * PI / 2
        parts.append(cyl(0.004, 0.004, 0.10, m, x + 0.036 * math.cos(a), yb + 0.01, z + 0.036 * math.sin(a), n=4,
                         name=P + name + '_poste'))
    parts.append(lib.lathe([(0.052, 0.0), (0.05, 0.008), (0.02, 0.035), (0.006, 0.045), (0.0, 0.046)], m, x, yb + 0.11, z,
                           n=4, ry=PI / 4, name=P + name + '_tejado'))
    parts.append(tube([(x + 0.012 * math.cos(a), yb + 0.168 + 0.012 * math.sin(a), z) for a in
                       [2 * PI * i / 10 for i in range(10)]], 0.0035, m, name + '_anilla', n=4, closed=True, caps=False))
    parts.append(cyl(0.004, 0.004, 0.02, m, x, yb + 0.15, z, n=4, name=P + name + '_v3'))
    merge(parts, name)
    cyl(0.014, 0.014, 0.045, M_['candle'], x, yb + 0.01, z, n=10, name=P + name + '_vela')
    lib.lathe([(0.0, 0.0), (0.006, 0.006), (0.005, 0.016), (0.0, 0.026)], M_['flame'], x, yb + 0.058, z, n=8,
              name=P + name + '_llama')
    # glass panes
    g = []
    for k in range(4):
        a0, a1 = PI / 4 + k * PI / 2, PI / 4 + (k + 1) * PI / 2
        p0 = (x + 0.034 * math.cos(a0), z + 0.034 * math.sin(a0))
        p1 = (x + 0.034 * math.cos(a1), z + 0.034 * math.sin(a1))
        b = len(g)
        g += [(p0[0], yb + 0.012, p0[1]), (p1[0], yb + 0.012, p1[1]), (p1[0], yb + 0.108, p1[1]), (p0[0], yb + 0.108, p0[1])]
    mk(name + '_vidrio', g, [(0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15)], M_['glass'], kind='glass')
    lamp(x, yb + 0.075, z, '#ff9a48', 1.3, radius=0.01, moods=('noche',), name=P + name + '_luz', glow=(0.25, '#ffb366'))


def wicker_chair(M_, dens=1.4):
    """rattan armchair (photo 34), origin at seat centre on the floor, front = +z."""
    mw, mp = M_['wicker'], M_['rattan']
    parts = []
    W, D = 0.74, 0.70
    hx, hz = W / 2 - 0.03, D / 2 - 0.03
    # legs
    for (sx, sz) in ((-1, 1), (1, 1), (-1, -1), (1, -1)):
        parts.append(tube([(sx * hx, 0.0, sz * hz), (sx * hx, 0.40, sz * hz)], 0.022, mp, 'mim_pata', n=8))
    # seat deck + apron (woven)
    parts.append(box(W - 0.06, 0.05, D - 0.06, mw, 0, 0.35, 0, bevel=0.018, seg=2, name=P + 'mim_asiento'))
    parts.append(box(W - 0.07, 0.19, 0.025, mw, 0, 0.16, hz - 0.005, bevel=0.008, name=P + 'mim_faldon'))
    for s in (-1, 1):
        parts.append(box(0.025, 0.19, D - 0.08, mw, s * (hx - 0.005), 0.16, 0, bevel=0.008, name=P + 'mim_faldon'))
    # seat edge roll
    parts.append(tube([(-hx, 0.40, hz), (hx, 0.40, hz)], 0.02, mp, 'mim_borde', n=8))
    parts.append(tube([(-hx, 0.16, hz + 0.005), (hx, 0.16, hz + 0.005)], 0.014, mp, 'mim_borde2', n=6))
    # arm + back loop (one rattan pole) and a second inner pole
    def loop(off, yb=0.0):
        # right front scroll -> right arm -> back -> left arm -> left front scroll
        side = []
        sc = [(hz + 0.02, 0.43), (hz + 0.07, 0.50), (hz + 0.075, 0.58), (hz + 0.04, 0.63), (hz - 0.02, 0.645)]
        arm = [(hz - 0.15, 0.645), (hz - 0.35, 0.655), (-hz + 0.10, 0.68), (-hz + 0.02, 0.74), (-hz - 0.01, 0.82)]
        for (zz, yy) in sc + arm:
            side.append((zz, yy + yb))
        right = [(hx + off, yy, zz) for (zz, yy) in side]
        back = []
        for k in range(1, 12):
            t = k / 12
            a = PI * t
            back.append(((hx + off) * math.cos(a), 0.86 + yb + 0.03 * math.sin(a), -hz - 0.01 - 0.06 * math.sin(a) + off * 0.3))
        left = [(-(hx + off), yy, zz) for (zz, yy) in reversed(side)]
        return right + back + left
    parts.append(tube(loop(0.0), 0.022, mp, 'mim_brazo', n=8))
    parts.append(tube(loop(-0.04, -0.035), 0.017, mp, 'mim_brazo2', n=8))
    # spindles under the arms
    for s in (-1, 1):
        for zz in (0.05, -0.12):
            parts.append(tube([(s * hx, 0.40, zz), (s * hx, 0.65, zz)], 0.011, mp, 'mim_huso', n=6))
    # curved woven back (two skins)
    for (off, flip) in ((0.0, True), (-0.018, False)):
        vs, fs, us = [], [], []
        nu, nv = 12, 6
        for j in range(nv + 1):
            yy = 0.40 + 0.45 * j / nv
            for i in range(nu + 1):
                t = i / nu
                a = PI * t
                rx = hx - 0.01
                vs.append((rx * math.cos(a), yy, -hz + 0.01 - 0.06 * math.sin(a) - 0.04 * (j / nv) + off))
        for j in range(nv):
            for i in range(nu):
                a = j * (nu + 1) + i
                q = (a, a + 1, a + nu + 2, a + nu + 1)
                if flip:
                    q = q[::-1]
                fs.append(q)
                L = PI * hx
                cr = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                if flip:
                    cr = cr[::-1]
                us.append([(L * a_ / nu, 0.45 * b_ / nv) for (a_, b_) in cr])
        parts.append(mk('mim_respaldo', vs, fs, mw, uvs=us, smooth=True))
    return merge(parts, 'sillon_mimbre_tpl', dens=dens)


def iron_table(M_, cx, cz):
    m = M_['iron']
    y = PF
    parts = []
    s = 0.29
    top_y = y + 0.43
    sq = [(cx - s, top_y, cz - s), (cx + s, top_y, cz - s), (cx + s, top_y, cz + s), (cx - s, top_y, cz + s)]
    parts.append(tube(sq, 0.008, m, 'mc_marco', n=6, closed=True, caps=False))
    for (sx, sz) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        pts = []
        for k in range(15):
            t = k / 14
            r = 0.30 * math.sqrt(2) * (1 - 0.35 * math.sin(PI * t) + 0.12 * t)
            yy = top_y - 0.43 * t
            pts.append((cx + sx * r / math.sqrt(2), yy, cz + sz * r / math.sqrt(2)))
        # foot curl
        fx, fz = pts[-1][0], pts[-1][2]
        for k in range(1, 8):
            a = PI * k / 7
            pts.append((fx + sx * 0.03 * math.sin(a) / math.sqrt(2) * 1.4, y + 0.035 * (1 - math.cos(a)) + 0.008,
                        fz + sz * 0.03 * math.sin(a) / math.sqrt(2) * 1.4))
        pts[14] = (pts[14][0], y + 0.008, pts[14][2])
        parts.append(tube(pts, 0.012, m, 'mc_pata', n=6))
        # C scroll under the top
        # S scroll from the leg towards the centre, under the glass
        lp = pts[3]
        cs = [lp]
        for k in range(1, 12):
            t = k / 11
            r = math.hypot(lp[0] - cx, lp[2] - cz) * (1 - 0.55 * t)
            yy = lp[1] - 0.02 + 0.06 * math.sin(PI * t) - 0.02 * t
            cs.append((cx + sx * r / math.sqrt(2), yy, cz + sz * r / math.sqrt(2)))
        for k in range(1, 8):
            a = PI * 1.6 * k / 7
            cs.append((cs[-1][0] - sx * 0.018 * math.sin(a) / math.sqrt(2) * 0, cs[11][1] - 0.025 * (1 - math.cos(a)),
                       cs[-1][2]) if False else (cs[11][0] + sx * 0.02 * math.sin(a) / math.sqrt(2),
                                                 cs[11][1] - 0.02 * (1 - math.cos(a)),
                                                 cs[11][2] + sz * 0.02 * math.sin(a) / math.sqrt(2)))
        parts.append(tube(cs, 0.007, m, 'mc_voluta', n=5))
    ring = [(cx + 0.21 * math.cos(2 * PI * k / 16), y + 0.16, cz + 0.21 * math.sin(2 * PI * k / 16)) for k in range(16)]
    parts.append(tube(ring, 0.009, m, 'mc_aro', n=6, closed=True, caps=False))
    merge(parts, 'mesa_centro_hierro')
    box(0.66, 0.012, 0.66, M_['glass'], cx, top_y + 0.008, cz, bevel=0.003, kind='glass', bottom=True, name=P + 'mesa_centro_vidrio')
    # little white lidded ornament (photo 34) standing on the glass
    lathe([(0.0, 0.0), (0.04, 0.0), (0.06, 0.03), (0.065, 0.05), (0.05, 0.065), (0.02, 0.07), (0.02, 0.085), (0.0, 0.09)],
          M_['porcelain'], 'adorno', n=16, x=cx + 0.03, y=top_y + 0.02, z=cz - 0.02)


def butler(M_, cx, cz, ry):
    """waiter figurine holding a tray (photos 23/34)."""
    parts = []
    parts.append(box(0.30, 0.03, 0.24, M_['console'], 0, 0, 0, bevel=0.006, name=P + 'maj_peana'))
    for s in (-1, 1):
        parts.append(lathe([(0.04, 0.0), (0.045, 0.03), (0.05, 0.2), (0.058, 0.42), (0.06, 0.47)], M_['trousers'],
                           'maj_pierna', n=10, x=s * 0.06, y=0.06, z=0.0))
        parts.append(lathe([(0.0, 0.0), (0.045, 0.0), (0.048, 0.03), (0.03, 0.05), (0.0, 0.055)], M_['shoe'], 'maj_zapato',
                           n=10, sz=1.5, x=s * 0.06, y=0.03, z=0.02))
    torso = [(0.12, 0.52), (0.118, 0.58), (0.112, 0.64), (0.125, 0.72), (0.13, 0.78), (0.11, 0.82), (0.05, 0.84),
             (0.035, 0.86)]
    parts.append(lathe(torso, M_['vest'], 'maj_torso', n=16, sz=0.68, uv_angle=True))
    parts.append(lathe([(0.0, 0.84), (0.05, 0.85), (0.075, 0.90), (0.078, 0.95), (0.065, 1.0), (0.035, 1.025), (0.0, 1.03)],
                       M_['skin'], 'maj_cabeza', n=14))
    parts.append(tube([(-0.03, 0.948, 0.06), (0.03, 0.948, 0.06)], 0.005, M_['shoe'], 'maj_gafas', n=4))
    parts.append(box(0.07, 0.03, 0.02, M_['bow'], 0, 0.815, 0.055, bevel=0.008, name=P + 'maj_pajarita'))
    # arms
    parts.append(tube([(0.13, 0.78, 0.0), (0.15, 0.66, 0.02), (0.14, 0.60, 0.10), (0.12, 0.62, 0.20)], [0.035, 0.032, 0.03, 0.028],
                      M_['shirt'], 'maj_brazo_d', n=8))
    parts.append(tube([(-0.13, 0.78, 0.0), (-0.16, 0.64, 0.0), (-0.10, 0.58, 0.07), (-0.03, 0.58, 0.09)],
                      [0.035, 0.032, 0.03, 0.028], M_['shirt'], 'maj_brazo_i', n=8))
    parts.append(lathe([(0.0, 0.0), (0.16, 0.0), (0.165, 0.012), (0.155, 0.015), (0.0, 0.006)], M_['tray_dk'], 'maj_bandeja',
                       n=24, x=0.10, y=0.63, z=0.22))
    parts.append(box(0.12, 0.12, 0.03, M_['napkin'], -0.07, 0.50, 0.09, bevel=0.01, ry=0.3, name=P + 'maj_servilleta'))
    merge(parts, 'mayordomo', cx, PF, cz, ry)


def console(M_, cx, cz):
    """dark wood bench/console by the entrance (photos 09/14), back against z = 2.10."""
    m = M_['console']
    parts = []
    L, D, H = 0.80, 0.34, 0.52
    parts.append(box(L, 0.035, D, m, 0, H - 0.035, 0, bevel=0.008, seg=2, name=P + 'cons_tapa'))
    for (sx, sz) in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        parts.append(beam((sx * (L / 2 - 0.09), H - 0.035, sz * (D / 2 - 0.06)), (sx * (L / 2 - 0.03), 0.0, sz * (D / 2 - 0.03)),
                          0.045, 0.045, m, 'cons_pata', bev=0.006))
    for sz in (-1, 1):
        prof = [(-L / 2 + 0.10, 0.0)]
        for k in range(13):
            t = k / 12
            prof.append((-L / 2 + 0.10 + (L - 0.2) * t, -0.035 - 0.025 * abs(math.sin(PI * t * 2))))
        prof.append((L / 2 - 0.10, 0.0))
        ap = lib.prism([(u, v) for (u, v) in prof], 0.02, m, 0, H - 0.035 - 0.0, sz * (D / 2 - 0.05), name=P + 'cons_falda')
        parts.append(ap)
    # shaped back splash
    out = [(-L / 2, 0.0), (L / 2, 0.0)]
    for k in range(25):
        t = k / 24
        xx = L / 2 - L * t
        yy = 0.06 + 0.07 * math.sin(PI * t) ** 2 + 0.025 * math.cos(PI * t * 4) ** 2
        out.append((xx, yy))
    parts.append(lib.prism(out, 0.025, m, 0, H, -D / 2 + 0.0125, name=P + 'cons_respaldo'))
    ob = merge(parts, 'consola', cx, PF, cz, 0.0)
    # terracotta plate + small box on it
    lathe([(0.0, 0.0), (0.09, 0.0), (0.12, 0.02), (0.13, 0.03), (0.12, 0.032), (0.09, 0.015), (0.0, 0.012)], M_['plate'],
          'cons_plato', n=24, x=cx + 0.14, y=PF + H, z=cz + 0.03)
    box(0.20, 0.04, 0.14, M_['box_wood'], cx - 0.18, PF + H, cz + 0.02, bevel=0.006, seg=2, ry=0.1, name=P + 'cons_caja')
    return ob


# porch layout (photos 14/16/23/34/35): from the west screen eastwards the wicker corner (two armchairs, iron/glass
# table, waiter figure under window W1), then the dining table, then the entrance door. The model's facade is
# shorter than the real one west of the door, so the dining table now stands in front of the door, pushed south
# with its chairs half tucked in to keep a passage in front of the door (louvred leaves reach z 2.72).
TBL = (-1.0, 4.15)        # dining table centre (m_casa hangs 'casa_farol_mesa' over it)
MIM = (-2.42, 3.50)       # wicker corner iron/glass table centre (m_casa hangs 'casa_farol_mimbre' over it)


def porche(M_):
    # ---- dining table + 6 folding chairs inside the south-west screen (photos 16/19/35) ----
    tx, tz = TBL
    porch_table(M_, tx, tz)
    tpl = folding_chair(M_['teak'])
    # half tucked in: north backs at z ~3.27 (door step ends at 2.44), south backs at ~5.03 (screen at 5.09)
    seats = [(-0.40, -0.56, 0.0, 'g'), (0.40, -0.56, 0.0, 'o'), (-0.40, 0.56, PI, 'o'), (0.40, 0.56, PI, 'g'),
             (-1.0, 0.0, PI / 2, 'g'), (1.04, 0.0, -PI / 2, 'o')]
    lib.seed(31)
    for i, (dx, dz, ry, c) in enumerate(seats):
        ry += lib.R(-0.06, 0.06)
        x, z = tx + dx + lib.R(-0.02, 0.02), tz + dz + lib.R(-0.015, 0.015)
        ch = tpl if i == 0 else lib.instance(tpl, 0, 0, 0)
        ch.name = P + 'silla_plegable_%d' % i
        ch.location = V(x, PF, z)
        ch.rotation_euler = (0, 0, ry)
        # cushion leaning on the backrest
        lx, lz = rot2(lib.R(-0.03, 0.03), -0.09, ry)
        pillow(0.40, 0.40, 0.12, M_['cush_' + c], 'cojin_silla%d' % i, n=8, x=x + lx, y=PF + 0.46, z=z + lz,
               ry=ry + lib.R(-0.1, 0.1), rx=1.15, lump=0.04)
    # bowl + lanterns + small pot on the table
    ty = PF + 0.74
    lathe([(0.0, 0.0), (0.06, 0.0), (0.08, 0.004), (0.14, 0.035), (0.185, 0.085), (0.19, 0.095), (0.182, 0.096),
           (0.172, 0.086), (0.13, 0.04), (0.07, 0.018), (0.0, 0.015)], M_['bowl'], 'bol_azul', n=36, x=tx, y=ty, z=tz)
    for dx in (-0.55, 0.55):
        lantern(M_, tx + dx, ty, tz + (0.05 if dx < 0 else -0.05), 'farol_%s' % ('o' if dx < 0 else 'e'))
    lathe([(0.0, 0.0), (0.03, 0.0), (0.04, 0.06), (0.044, 0.065), (0.038, 0.065), (0.0, 0.01)], M_['terracotta'],
          'maceta_mesa', n=14, x=tx + 0.30, y=ty, z=tz + 0.18)
    # ---- wicker corner at the west end, inside the west + south-west screens (photos 14/16/23/34/35) ----
    mx, mz = MIM
    tplw = wicker_chair(M_)
    # south armchair faces east, the north one (in the corner under W1) faces south-east, glass table in front
    for i, (x, z, ry, cs, cb) in enumerate(((-2.95, 2.90, PI / 2 - 0.70, 'turq', 'lime'),
                                             (-3.05, 4.32, PI / 2 + 0.20, 'turq', 'lime'))):
        ch = tplw if i == 0 else lib.instance(tplw, 0, 0, 0)
        ch.name = P + 'sillon_mimbre_%d' % i
        ch.location = V(x, PF, z)
        ch.rotation_euler = (0, 0, ry)
        lx, lz = rot2(0.0, 0.03, ry)
        pillow(0.56, 0.54, 0.11, M_['cush_' + cs], 'mim_cojin_asiento%d' % i, n=9, x=x + lx, y=PF + 0.395, z=z + lz,
               ry=ry, flat=0.4)
        lx, lz = rot2(0.0, -0.20, ry)
        pillow(0.56, 0.46, 0.15, M_['cush_' + cb], 'mim_cojin_resp%d' % i, n=9, x=x + lx, y=PF + 0.52, z=z + lz,
               ry=ry, rx=1.25, lump=0.03)
    iron_table(M_, mx, mz)
    butler(M_, -3.25, 2.33, 0.75)      # against the facade under W1, facing the armchairs (photo 34)
    # ---- entrance: console, doormat, octagonal carved table, painting ----
    console(M_, -0.15, 2.29)
    box(0.62, 0.012, 0.40, M_['doormat'], -1.40, PF + 0.001, 2.67, bevel=0.004, name=P + 'felpudo')   # past the step
    octagonal_table(M_, 0.72, 2.66)
    # photos 09/16 hang it on the facade between window and door, but there m_casa's open W1 shutter (150 deg)
    # covers it; it goes on the east-facing wall E1 (x = 0.42) south of the W2 shutters, seen from the porch
    painting(M_, 0.42, 1.28, 1.52, ry=PI / 2)
    wall_ornament(M_, -0.30, 1.50, 2.10)   # iron scroll under the entrance wall lantern (photo 14)
    # ---- decor by the arcade pillar (photos 10/14/23) ----
    lathe([(0.0, 0.0), (0.09, 0.0), (0.13, 0.05), (0.19, 0.22), (0.2, 0.32), (0.17, 0.48), (0.12, 0.56), (0.11, 0.6),
           (0.125, 0.62), (0.115, 0.63), (0.095, 0.6), (0.09, 0.4), (0.0, 0.38)], M_['amphora'], 'anfora', n=24,
          x=-0.05, y=PF, z=4.88)
    mosaic_table(M_, 0.62, 4.80)
    cyl(0.15, 0.15, 0.018, M_['sunplate'], SUNPLATE_C[0], SUNPLATE_C[1], SUNPLATE_C[2], rx=PI / 2, n=28, caps=(True, False),
        dens=2.0, name=P + 'plato_sol')   # dens 2: cap area must clear SMALL_EXT to stay in the atlas
    # champagne bucket on a wire stand by the door's west louvred leaf (photos 14/35); m_jardin's urn is at
    # (-2.4, 2.45) against the wall, so it stands just south of it
    bucket_stand(M_, -2.24, 2.92)


def octagonal_table(M_, cx, cz):
    m = M_['carved']
    parts = [lib.cyl(0.215, 0.215, 0.035, m, cx, PF + 0.47, cz, n=8, caps=(True, True), name=P + 'oct_tapa')]
    parts.append(lib.cyl(0.19, 0.20, 0.46, M_['lattice'], cx, PF + 0.01, cz, n=8, caps=(False, False), name=P + 'oct_cuerpo'))
    parts.append(lib.cyl(0.205, 0.205, 0.03, m, cx, PF, cz, n=8, caps=(False, False), name=P + 'oct_zocalo'))
    merge(parts, 'mesita_octogonal')


def mosaic_table(M_, cx, cz):
    m = M_['iron']
    s = 0.15
    parts = [box(0.32, 0.025, 0.32, M_['mosaic'], cx, PF + 0.50, cz, bevel=0.004, name=P + 'mos_tapa')]
    for (sx, sz) in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        pts = [(cx + sx * s * 0.95, PF + 0.50, cz + sz * s * 0.95), (cx + sx * s * 0.9, PF + 0.25, cz + sz * s * 0.9),
               (cx + sx * s * 1.0, PF + 0.06, cz + sz * s * 1.0), (cx + sx * s * 1.12, PF + 0.01, cz + sz * s * 1.12)]
        parts.append(tube(pts, 0.008, m, 'mos_pata', n=5))
    ring = [(cx - s * 0.92, PF + 0.12, cz - s * 0.92), (cx + s * 0.92, PF + 0.12, cz - s * 0.92), (cx + s * 0.92, PF + 0.12, cz + s * 0.92),
            (cx - s * 0.92, PF + 0.12, cz + s * 0.92)]
    parts.append(tube(ring, 0.006, m, 'mos_aro', n=5, closed=True, caps=False))
    merge(parts, 'mesita_mosaico')


def bucket_stand(M_, cx, cz):
    m = M_['iron']
    parts = []
    for k in range(3):
        a = 2 * PI * k / 3 + 0.3
        parts.append(tube([(cx + 0.17 * math.cos(a), PF + 0.005, cz + 0.17 * math.sin(a)),
                           (cx + 0.09 * math.cos(a), PF + 0.35, cz + 0.09 * math.sin(a)),
                           (cx + 0.095 * math.cos(a), PF + 0.62, cz + 0.095 * math.sin(a))], 0.006, m, 'cubo_pata', n=5))
    parts.append(tube([(cx + 0.095 * math.cos(2 * PI * k / 14), PF + 0.62, cz + 0.095 * math.sin(2 * PI * k / 14))
                       for k in range(14)], 0.006, m, 'cubo_aro', n=5, closed=True, caps=False))
    merge(parts, 'cubo_soporte')
    lathe([(0.0, 0.0), (0.075, 0.0), (0.08, 0.01), (0.1, 0.2), (0.105, 0.21), (0.098, 0.212), (0.093, 0.2), (0.0, 0.02)],
          M_['steel'], 'cubo_cava', n=20, x=cx, y=PF + 0.45, z=cz)


def wall_ornament(M_, cx, cy, zw):
    """wrought-iron scroll ornament with a blue ceramic diamond, beside the entrance (photo 14); wall at z = zw."""
    m = M_['iron']
    z = zw + 0.010
    parts = []
    for s in (-1, 1):
        big, small = [], []
        for k in range(29):
            t = k / 28
            a = PI - t * 2.3 * PI
            r = 0.11 * (1.0 - 0.80 * t)
            big.append((cx + s * (0.17 + r * math.cos(a)), cy + 0.02 + r * math.sin(a), z))
        for k in range(21):
            t = k / 20
            a = PI / 2 + t * 1.9 * PI
            r = 0.055 * (1.0 - 0.7 * t)
            small.append((cx + s * (0.055 + r * math.cos(a) * -1), cy - 0.115 + r * math.sin(a), z))
        parts.append(tube(big, 0.0055, m, 'orn_voluta', n=6))
        parts.append(tube(small, 0.0045, m, 'orn_voluta', n=6))
    parts.append(tube([(cx, cy - 0.20, z), (cx, cy + 0.17, z)], 0.005, m, 'orn_eje', n=6))
    parts.append(tube([(cx - 0.065, cy + 0.02, z), (cx + 0.065, cy + 0.02, z)], 0.005, m, 'orn_eje', n=6))
    merge(parts, 'ornamento_hierro')

    def diamond(r, t, z0, mat, name):
        vs = [(cx + r, cy + 0.02, z0 + t), (cx, cy + 0.02 + r, z0 + t), (cx - r, cy + 0.02, z0 + t), (cx, cy + 0.02 - r, z0 + t),
              (cx + r, cy + 0.02, z0), (cx, cy + 0.02 + r, z0), (cx - r, cy + 0.02, z0), (cx, cy + 0.02 - r, z0)]
        fs = [(0, 1, 2, 3)] + [(4 + k, 4 + (k + 1) % 4, (k + 1) % 4, k) for k in range(4)]
        return mk(name, vs, fs, mat)
    diamond(0.065, 0.008, zw + 0.004, M_['tile_white'], 'orn_azulejo')
    diamond(0.045, 0.004, zw + 0.0125, M_['tile_blue'], 'orn_azulejo_c')


def painting(M_, x, y0, z, ry=0.0, w=0.42, h=0.72):
    """tulip still life on canvas (photos 09/16); (x, z) = point on the wall face, ry: facing (0 -> +z)."""
    ox, oz = rot2(0.0, 0.027, ry)
    panel(w, h, 0.025, M_['canvas'], 'cuadro_tulipanes', mat_edge=M_['canvas_edge'], x=x + ox, y=y0, z=z + oz, ry=ry,
          dens=1.5)


def tulip_tex(nb):
    sv = nb.sep(nb.uv())
    u, v = sv[0], sv[1]
    n = nb.noise(nb.pos(), 7.0, 6, 0.6, distort=1.5)
    bg = nb.ramp(n, [(0.2, '#7d878c'), (0.45, '#9aa1a3'), (0.65, '#b7b5ac'), (0.85, '#cbc6b8')])
    c = nb.mix(nb.maprange(v, 0.0, 0.25, 0.35, 0), bg, '#59606a')
    # vase
    vase = ellmask(nb, u, v, 0.21, 0.13, 0.045, 0.11, soft=0.08)
    vt = nb.mix(nb.maprange(u, 0.18, 0.24, 0, 1), '#c6d0cc', '#7c8c8a')
    c = nb.mix(nb.math(vase, 0.85), c, vt)
    # stems + leaves
    for (x0, a, L) in ((0.20, -0.35, 0.30), (0.22, 0.25, 0.28), (0.21, -0.1, 0.33), (0.23, 0.45, 0.22), (0.19, -0.55, 0.22)):
        c = nb.mix(ellmask(nb, u, v, x0 + 0.5 * L * math.sin(a) * 0.5, 0.24 + L * 0.5, 0.006, L * 0.5, ang=a * 0.5, soft=0.2), c,
                   '#4d6a3c')
    for (x0, yy, a) in ((0.14, 0.30, 0.6), (0.28, 0.32, -0.7), (0.12, 0.40, 0.9), (0.30, 0.42, -0.5)):
        c = nb.mix(ellmask(nb, u, v, x0, yy, 0.016, 0.07, ang=a, soft=0.2), c, '#5d7d45')
    # tulip heads
    lib.seed(5)
    for _ in range(18):   # burn the draws the old random heads took: the RNG stream after this stays the same
        lib.R(0, 1)
    # 7 heads, 6x8.4 cm (photo 09 shows ~9 heads ~4-5 cm across; larger and fewer so they read in the atlas)
    for (cx, cy, a) in ((0.115, 0.50, 0.35), (0.205, 0.565, 0.05), (0.295, 0.505, -0.35), (0.15, 0.625, 0.2),
                        (0.26, 0.63, -0.2), (0.21, 0.465, 0.0), (0.33, 0.60, -0.45)):
        c = nb.mix(ellmask(nb, u, v, cx, cy, 0.03, 0.042, ang=a, soft=0.2), c, '#f2efe6')
        c = nb.mix(ellmask(nb, u, v, cx + 0.008, cy - 0.008, 0.012, 0.022, ang=a, soft=0.5), c, '#d2cebf')
    return c


def mosaic_tex(nb):
    uv = nb.uv()
    t = nb.brick(uv, '#b5653c', '#e6dcc4', '#d8d0c0', w=0.025, h=0.025, offset=0.0, mortar_size=0.002, bias=-0.3)
    sv = nb.sep(uv)
    d = nb.math_v(nb.math_v(uv, (0.0, 0.0, 0.0), 'ADD'), (0, 0, 0), 'LENGTH')
    flower = nb.maprange(d, 0.05, 0.07, 1, 0)
    c = nb.mix(flower, t, '#3d7a4a')
    return nb.mix(nb.maprange(d, 0.0, 0.025, 1, 0), c, '#d9a33a')


SUNPLATE_C = (0.0, 1.62, 5.502)   # web centre of the plate (cap in the facade plane, Blender XZ)


def sunplate_tex(nb):
    # world-space disc coords in metres (atlas UVs replace the object UVs at bake time)
    d = nb.math_v(nb.pos(), (SUNPLATE_C[0], -SUNPLATE_C[2], SUNPLATE_C[1]), 'SUBTRACT')
    sd = nb.sep(d)
    sv = (sd[0], sd[2])
    rr = nb.math(nb.math(nb.math(sv[0], sv[0]), nb.math(sv[1], sv[1]), 'ADD'), 0.5, 'POWER')
    ang = nb.math(sv[1], sv[0], 'ARCTAN2')
    half = nb.math(sv[0], 0.0, 'GREATER_THAN')
    c = nb.mix(half, '#2a4fa8', '#e8a42a')
    rays = nb.maprange(nb.math(nb.math(ang, 12.0), 0, 'COSINE'), 0.3, 0.6, 0, 1)
    c = nb.mix(nb.math(rays, nb.maprange(rr, 0.08, 0.1, 0, 1)), c, '#c94a2a')
    c = nb.mix(nb.maprange(rr, 0.06, 0.065, 1, 0), c, '#f2c94a')
    return nb.mix(nb.maprange(rr, 0.135, 0.14, 0, 1), c, '#1f3c8a')


def bowl_tex(cx, cz):
    def f(nb):
        p = nb.pos()
        d = nb.math_v(p, (cx, -cz, 0), 'SUBTRACT')
        sv = nb.sep(d)
        rr = nb.math(nb.math(nb.math(sv[0], sv[0]), nb.math(sv[1], sv[1]), 'ADD'), 0.5, 'POWER')
        ang = nb.math(sv[1], sv[0], 'ARCTAN2')
        base = _mottle(nb, '#1c2f8c', 0.1, 20)
        lace = nb.math(nb.math(nb.math(ang, 28.0), 0, 'COSINE'), nb.math(nb.math(rr, 140.0), 0, 'SINE'))
        band = nb.math(nb.maprange(rr, 0.08, 0.09, 0, 1), nb.maprange(rr, 0.15, 0.16, 1, 0))
        m = nb.math(nb.maprange(lace, 0.2, 0.5, 0, 1), band)
        return nb.mix(m, base, '#6f8fd6')
    return f


def vest_tex(nb):
    sv = nb.sep(nb.uv())
    u, y = sv[0], sv[1]
    w = nb.maprange(y, 0.62, 0.84, 0.0, 0.09)
    m = nb.math(nb.math(nb.math(u, 0.25, 'SUBTRACT'), 0, 'ABSOLUTE'), w, 'LESS_THAN')
    return nb.mix(m, '#1d1c1e', '#ece9e1')


def jets_tex(nb):
    p = nb.pos()
    g = nb.math_v(nb.math_v(nb.math_v(p, 40.0, 'SCALE'), (0, 0, 0), 'FRACTION'), (0.5, 0.5, 0.5), 'SUBTRACT')
    gy = nb.sep(g)
    d = nb.math(nb.math(nb.math(gy[1], gy[1]), nb.math(gy[2], gy[2]), 'ADD'), 0.5, 'POWER')
    dots = nb.maprange(d, 0.16, 0.22, 1, 0)
    h = nb.height()
    zone = nb.math(nb.math(nb.maprange(h, FL + 0.92, FL + 0.93, 0, 1), nb.maprange(h, FL + 1.08, FL + 1.09, 1, 0)),
                   nb.math(nb.maprange(h, FL + 1.45, FL + 1.46, 0, 1), nb.maprange(h, FL + 1.72, FL + 1.73, 1, 0)), 'ADD')
    base = _mottle(nb, '#1e1e20', 0.15, 20)
    return nb.mix(nb.math(dots, zone), base, '#8e9094')


def lattice_tex(nb):
    uv = nb.uv()
    sv = nb.sep(uv)
    u, v = sv[0], sv[1]
    a = nb.math(nb.math(nb.math(u, 2 * PI / 0.045), 0, 'SINE'), nb.math(nb.math(v, 2 * PI / 0.045), 0, 'SINE'))
    holes = nb.maprange(a, 0.3, 0.5, 0, 1)
    # carved frame around each of the 8 panels (panel width = 2*pi*0.195/8)
    pw = 2 * PI * 0.195 / 8
    pu = nb.math(nb.math(nb.math(nb.math(u, 1 / pw), 0, 'FRACT'), 0.5, 'SUBTRACT'), 0, 'ABSOLUTE')
    inside = nb.math(nb.math(pu, 0.36, 'LESS_THAN'), nb.math(nb.maprange(v, 0.17, 0.18, 0, 1), nb.maprange(v, 0.40, 0.41, 1, 0)), 'MULTIPLY')
    # arched opening between the legs
    arch = nb.math(nb.math(pu, 0.30, 'LESS_THAN'), nb.math(v, nb.math(0.13, nb.math(nb.math(pu, pu), 0.9), 'SUBTRACT'), 'LESS_THAN'), 'MULTIPLY')
    wd = wood('#c89a62', '#a87a46', '#6e4a28', sy=30)(nb)
    c = nb.mix(nb.math(holes, inside), wd, '#24170e')
    return nb.mix(arch, c, '#1a110a')


# ================================================================================================
# materials
# ================================================================================================
def mats():
    I, E = 'int', 'ext'
    M_ = {}
    # bedroom
    M_['duvet'] = M('duvet', duvet_tex, I, 0.85)
    M_['sheet'] = M('sabana', fabric('#e7e4dc', 0.04), I, 0.8)
    M_['base'] = M('cama_base', fabric('#55575c', 0.08), I, 0.85)
    M_['bwood'] = M('cama_pata', '#3a2a1e', I, 0.5)
    M_['pil_dark'] = M('almohada_osc', fabric('#26282e', 0.12), I, 0.85)
    M_['cush_lime_i'] = M('cojin_lima', fabric('#8db83a', 0.1), I, 0.85)
    M_['cush_star'] = M('cojin_estrellas', star_tex, I, 0.85)
    M_['cush_mandala'] = M('cojin_mandala', mandala_tex, I, 0.85)
    M_['hb'] = M('cabecero', paint('#a9bac8', 0.05, 6), I, 0.5)   # pale blue-grey (photos 04/29)
    M_['ns'] = M('mesita', paint('#d8d3a9', 0.04), I, 0.5)
    M_['ns_dr'] = M('mesita_cajon', paint('#a3b3bf', 0.05), I, 0.5)
    M_['ns2'] = M('mesita2', paint('#d6d4ad', 0.05), I, 0.5)
    M_['knob'] = M('tirador', '#3a2e24', I, 0.4)
    M_['knob_b'] = M('tirador_lav', '#4a3a2a', I, 0.4)
    M_['lamp_turq'] = M('lampara_pie', paint('#1f8fa8', 0.12, 25), I, 0.2)
    M_['shade'] = M('pantalla', fabric('#f1ebdf', 0.03), I, 0.8, emit='#ffd9a6', emit_strength=4.0,
                    emit_moods=('tarde', 'noche'))
    M_['paper'] = M('papel_lampara', lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 25, 6, 0.7), 0.3, 0.7, 0, 1),
                                                        '#efe6d2', '#f8f1e2'), I, 0.9,
                    emit=lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 18, 5, 0.7), 0.3, 0.7, 0, 1), '#ffcf8a', '#ffe2b0'),
                    emit_strength=6.0, emit_moods=('tarde', 'noche'))
    M_['brass_i'] = M('laton_i', '#9c8350', I, 0.35)
    M_['iron_i'] = M('hierro_i', '#262422', I, 0.5)
    M_['frame_dk'] = M('marco_osc', '#2a2622', I, 0.5)
    M_['candle_i'] = M('vela_i', '#efe7d6', I, 0.6)
    M_['ward'] = M('armario', wood('#b5682f', '#8a4620', '#5a2a12', sy=60, rings=30), I, 0.45)
    M_['ward_in'] = M('armario_int', '#2a1a10', I, 0.8)
    M_['red'] = M('silla_roja', lambda nb: nb.mix(nb.math(nb.maprange(nb.noise(nb.pos(), 60, 3, 0.5), 0.62, 0.66, 0, 1), 0.7),
                                                   _mottle(nb, '#a3221c', 0.08, 12), '#e3c35a'), I, 0.45)
    M_['rush'] = M('enea', rush_tex, I, 0.9)
    M_['frame_wood'] = M('marco_madera', wood('#6a4a30', '#4e3422', '#33221a', sy=40), I, 0.5)
    for k in range(3):
        M_['pic%d' % k] = M('lamina%d' % k, pic_tex(k), I, 0.6)
    M_['ceil_body'] = M('plafon', '#e8e6e1', I, 0.4)
    M_['ceil_emit'] = M('plafon_difusor', '#f4f2ee', I, 0.5, emit='#fff3e0', emit_strength=6.0,
                        emit_moods=('dia', 'noche'))     # glows with 'plafon_dorm_dia' / 'plafon_dorm_luz'
    M_['ceil_emit_b'] = M('plafon_difusor_bano', '#f4f2ee', I, 0.5, emit='#fff3e0', emit_strength=6.0,
                          emit_moods=('dia', 'tarde', 'noche'))
    M_['grille'] = M('plafon_rejilla', lambda nb: nb.mix(nb.maprange(nb.math(nb.math(nb.math_v(nb.uv(), (0, 0, 0), 'LENGTH'), 2 * PI / 0.012), 0, 'SINE'), -0.3, 0.3, 0, 1),
                                                           '#4e5256', '#b5b8bb'), I, 0.5)
    M_['pelmet'] = M('cenefa', wood('#7a4224', '#5a2e18', '#3a1c0e', sy=50), I, 0.45)
    M_['blind'] = M('estor', fabric('#e5dccb', 0.04), I, 0.85)
    # bathroom
    M_['tray'] = M('plato_ducha', lambda nb: nb.brick(nb.uv(), '#ecebe7', '#e2e0db', '#c9c6c0', w=0.10, h=0.10, offset=0.0,
                                                       mortar_size=0.002), I, 0.2)
    M_['duck'] = M('tarima_ducha', wood('#a65a2e', '#86441f', '#5a2a12', sy=45, rings=26), I, 0.5)
    M_['black'] = M('negro_ducha', jets_tex, I, 0.35)
    M_['chrome'] = M('cromo', lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 30, 2, 0.5), 0.3, 0.7, 0, 1), '#8f9499', '#d4d7da'),
                     I, 0.15)
    M_['brass'] = M('laton', lambda nb: _mottle(nb, '#b9973f', 0.08, 30), I, 0.3)
    M_['olive'] = M('verde_oliva', paint('#a9a777', 0.05, 7), I, 0.5)
    M_['olive_dk'] = M('verde_oliva_osc', '#6f6d4a', I, 0.6)
    # salmon-pink marble (photo 06): pink base, broad pale veins + fine grey-mauve veins
    M_['marble'] = M('marmol_rosa', lambda nb: nb.mix(
        nb.maprange(nb.math(nb.math(nb.noise(nb.pos(), 2.5, 8, 0.7, distort=4.0), 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'), 0.0, 0.025, 0.8, 0),
        nb.mix(nb.maprange(nb.math(nb.math(nb.noise(nb.pos(), 1.6, 6, 0.65, distort=3.0), 0.5, 'SUBTRACT'), 0, 'ABSOLUTE'), 0.0, 0.07, 0.45, 0),
               nb.mix(nb.maprange(nb.noise(nb.pos(), 4, 4, 0.5), 0.3, 0.7, 0, 1), '#d1a08a', '#c48f78'), '#efe3da'),
        '#9c8a86'), I, 0.15)
    M_['ceramic'] = M('ceramica_vison', lambda nb: _mottle(nb, '#c59871', 0.03, 6), I, 0.15)
    M_['seat'] = M('tapa_wc', '#e6e2d9', I, 0.2)
    M_['mirror'] = M('espejo', mirror_tex, I, 0.05)
    M_['gold'] = M('dorado', lambda nb: _mottle(nb, '#c7a64a', 0.1, 25), I, 0.3)
    M_['towel_teal'] = M('toalla_verde', fabric('#1f6c78', 0.12), I, 0.95)
    M_['bathmat'] = M('alfombrilla', lambda nb: nb.mix(
        nb.maprange(vor2(nb, nb.uv(), 45, 1.0)[0], 0.15, 0.25, 1, 0),
        '#ece9e2', nb.ramp(vor2(nb, nb.uv(), 45, 1.0)[1], [(0, '#3a3a3a'), (0.3, '#6b8f8a'), (0.55, '#b07a5a'), (0.8, '#8e8e8e')], 'CONSTANT')),
        I, 0.9)
    M_['wicker_i'] = M('mimbre_i', wicker_tex('#c49a5c', '#9f7440', '#5a3e22', 0.018), I, 0.8)
    M_['bin'] = M('papelera', '#9b9c9b', I, 0.3)
    M_['curtain'] = M('cortina', lambda nb: nb.mix(nb.maprange(vor2(nb, nb.uv(), 40, 0.3)[0], 0.1, 0.16, 1, 0), '#ecebe6', '#9fa3a8'),
                      I, 0.8)
    M_['white_i'] = M('blanco_i', '#e8e6e0', I, 0.3)
    M_['bottle_w'] = M('bote_blanco', '#ece9e1', I, 0.3)
    M_['bottle_k'] = M('bote_negro', '#1b1b1c', I, 0.3)
    M_['paper_roll'] = M('rollo_papel', '#efede8', I, 0.8)
    M_['flower'] = M('flores', lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 60, 2, 0.5), 0.4, 0.6, 0, 1), '#d98a7a', '#f2c0a0'), I, 0.7)
    M_['leaf_i'] = M('hojas_i', '#4f6e36', I, 0.7)
    M_['glass'] = M('vidrio', '#cfe0e0', 'glass', 0.05)
    # porch
    M_['teak'] = M('teca', wood('#d4a066', '#b27e4a', '#7e5432', sy=50, rings=20, big=0.22), E, 0.6)
    M_['cush_g'] = M('cojin_verde_ext', fabric('#7fc23e', 0.08), E, 0.85)
    M_['cush_o'] = M('cojin_naranja', fabric('#ec8a35', 0.08), E, 0.85)
    M_['cush_turq'] = M('cojin_turquesa', fabric('#2cc3ea', 0.07), E, 0.85)
    M_['cush_lime'] = M('cojin_lima_ext', fabric('#93d03a', 0.08), E, 0.85)
    M_['bowl'] = M('bol', bowl_tex(*TBL), E, 0.15)
    M_['iron'] = M('hierro', lambda nb: _mottle(nb, '#242220', 0.15, 30), E, 0.5)
    M_['tile_blue'] = M('azulejo_azul', lambda nb: _mottle(nb, '#2c5a98', 0.12, 40), E, 0.25)
    M_['tile_white'] = M('azulejo_blanco', '#e2ded6', E, 0.3)
    M_['candle'] = M('vela', '#efe6d0', E, 0.6)
    M_['flame'] = M('llama', '#ffcf80', E, 0.5, emit='#ffb050', emit_strength=25.0, emit_moods=('noche',))
    M_['terracotta'] = M('terracota', lambda nb: _mottle(nb, '#b0603a', 0.1, 15), E, 0.8)
    M_['wicker'] = M('mimbre', wicker_tex(), E, 0.8)
    M_['rattan'] = M('ratan', lambda nb: nb.mix(nb.maprange(nb.math(nb.math(nb.sep(nb.uv())[0], 2 * PI / 0.32), 0, 'SINE'), 0.93, 1.0, 0, 1),
                                                 _mottle(nb, '#d0b086', 0.08, 15), '#a08060'), E, 0.6)   # pale straw rattan (photo 34)
    M_['console'] = M('consola', wood('#9a5a34', '#7e4626', '#552c16', sy=45), E, 0.5)
    M_['doormat'] = M('felpudo', border_mat_tex('#8f877a', '#2b2a28'), E, 0.95)
    M_['carved'] = M('tallado', wood('#c89a62', '#a87a46', '#6e4a28', sy=30), E, 0.6)
    M_['lattice'] = M('celosia', lattice_tex, E, 0.6)
    M_['canvas'] = M('lienzo', tulip_tex, E, 0.8)
    M_['canvas_edge'] = M('lienzo_canto', '#3a3a3a', E, 0.8)
    M_['amphora'] = M('anfora', lambda nb: nb.mix(nb.maprange(nb.math(nb.math(nb.height(), 40), 0, 'SINE'), 0.9, 1.0, 0, 0.7),
                                                   _mottle(nb, '#8c8676', 0.12, 5), '#4a463c'), E, 0.35)
    M_['mosaic'] = M('mosaico', mosaic_tex, E, 0.4)
    M_['sunplate'] = M('plato_sol', sunplate_tex, E, 0.2)
    M_['steel'] = M('acero', lambda nb: nb.mix(nb.maprange(nb.noise(nb.pos(), 20, 2, 0.5), 0.3, 0.7, 0, 1), '#8e9296', '#cfd2d4'), E, 0.2)
    M_['plate'] = M('plato_barro', lambda nb: nb.mix(nb.maprange(nb.math(nb.math(nb.sep(nb.uv())[1], 120), 0, 'SINE'), 0.8, 1, 0, 1),
                                                      _mottle(nb, '#a5532e', 0.08, 15), '#ead9b8'), E, 0.5)
    M_['box_wood'] = M('caja_madera', wood('#b08850', '#8a6638', '#5a4022', sy=40), E, 0.5)
    M_['porcelain'] = M('porcelana', '#ecebe6', E, 0.2)
    M_['trousers'] = M('maj_pantalon', fabric('#d9ceb2', 0.05), E, 0.6)
    M_['shoe'] = M('maj_zapato', '#1a1818', E, 0.3)
    M_['vest'] = M('maj_chaleco', vest_tex, E, 0.5)
    M_['skin'] = M('maj_piel', '#8a5a3c', E, 0.5)
    M_['shirt'] = M('maj_camisa', '#ebe7df', E, 0.6)
    M_['bow'] = M('maj_pajarita', '#9c1f1f', E, 0.5)
    M_['tray_dk'] = M('maj_bandeja', '#2c2a28', E, 0.3)
    M_['napkin'] = M('maj_servilleta', '#b8282a', E, 0.8)
    return M_


# ================================================================================================
def build():
    lib.seed(4242)
    M_ = mats()
    dormitorio(M_)
    bano(M_)
    porche(M_)
    lib.NOTES['estancias'] = {
        'cama': [2.01, FL + 0.58, -5.2],
        'mesa_porche': [TBL[0], PF + 0.74, TBL[1]],
        'mimbre': [MIM[0], PF + 0.45, MIM[1]],
        'lavabo': [-1.74, FL + 0.83, -6.02],
    }
