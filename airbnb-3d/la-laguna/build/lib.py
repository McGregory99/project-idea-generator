"""Shared helpers to build the La Laguna villa in Blender (bpy 5.3) for light baking.

READ build/DISENO.md FIRST. Short version:

* Author everything in WEB coordinates, the same ones the Three.js page uses:
  x = east (right), y = up, z = toward the street (south). Metres.
  Blender is X = x, Y = -z, Z = y. V(x, y, z) converts. A rotation `ry` about the vertical
  axis is the same angle in both worlds (three.js rotation.y == Blender rotation about Z).
* Builders take (x, y, z) = centre in x/z and BOTTOM in y (like the old page's box()).
* Every object is tagged (see tag()). Each face's MATERIAL decides which atlas it is baked into
  (material['atlas'] = 'ext' or 'int'). Objects with kind 'veg', 'glass', 'cap', 'helper' are
  handled separately by the pipeline.
* Materials: Principled BSDF only, non-metallic; Base Color carries the whole look (the bake
  stores diffuse albedo x baked light). Use mat_*() helpers or material().
"""
import bpy, bmesh, math, random
from mathutils import Vector, Matrix, Euler

PI = math.pi
rng = random.Random(1234)


def R(a, b):
    return rng.uniform(a, b)


def seed(s):
    rng.seed(s)


def V(x, y, z):
    """web (x, y-up, z-south) -> Blender Vector."""
    return Vector((x, -z, y))


def W(v):
    """Blender vector -> web tuple."""
    return (v[0], v[2], -v[1])


# ----------------------------------------------------------------------------------------------
# scene & collections
# ----------------------------------------------------------------------------------------------
GLOWS = []      # web glow sprites: dict(p=[x,y,z], c='#rrggbb', s=size_m, m=[moods])
NOTES = {}      # free-form data modules want to hand to the web (written to geo.json 'notes')


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = 'METRIC'
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.render.compositor_device = 'CPU'
    sc.render.compositor_denoise_device = 'CPU'
    GLOWS.clear()
    NOTES.clear()
    _MATS.clear()
    return sc


def coll(name):
    c = bpy.data.collections.get(name)
    if c is None:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def tag(obj, kind='bake', grp='base', dens=1.0, wind=0.0):
    """kind: 'bake'  -> baked into the atlas named by each face's material ('ext'/'int')
             'veg'   -> vegetation: exported with per-vertex baked light, wind sway in the web
             'glass' -> window/door glass: hidden during the bake, realtime glass in the web
             'cap'   -> wall-top section caps (dark poché), only shown in the cutaway view
             'helper'-> takes part in the bake (casts shadows / bounces light) but is not exported
       grp:  'base' | 'roof' (hidden in the cutaway) | 'ceil' (interior ceilings, hidden in cutaway)
       dens: texel-density weight in the atlas (1 = normal; 0.15 far context; 1.5 hero surfaces)
       wind: veg only, 0..1 sway amount (attribute 'wind' per vertex overrides it)"""
    obj['kind'] = kind
    obj['grp'] = grp
    obj['dens'] = float(dens)
    obj['wind'] = float(wind)
    return obj


def link(obj, collection='Escena'):
    coll(collection).objects.link(obj)
    return obj


# ----------------------------------------------------------------------------------------------
# colour helpers
# ----------------------------------------------------------------------------------------------
def srgb2lin(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def col(h, a=1.0):
    """'#rrggbb' (sRGB) -> linear RGBA tuple for Blender sockets."""
    if isinstance(h, (tuple, list)):
        return tuple(h) + ((a,) if len(h) == 3 else ())
    h = h.lstrip('#')
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return (srgb2lin(r), srgb2lin(g), srgb2lin(b), a)


# ----------------------------------------------------------------------------------------------
# materials
# ----------------------------------------------------------------------------------------------
_MATS = {}


class NB:
    """Tiny node-building helper bound to one material's node tree.
    Every method returns an output SOCKET, so calls chain naturally."""

    def __init__(self, nt):
        self.nt = nt
        self.n = 0

    def node(self, t, **props):
        nd = self.nt.nodes.new(t)
        nd.location = (-300 * (self.n % 6) - 300, 220 * (self.n // 6))
        self.n += 1
        for k, v in props.items():
            setattr(nd, k, v)
        return nd

    def _in(self, nd, name, v):
        sock = [s for s in nd.inputs if s.name == name and s.enabled]
        sock = sock[0] if sock else nd.inputs[name]
        self.set(sock, v)

    def set(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        elif isinstance(v, str):
            sock.default_value = col(v)
        else:
            sock.default_value = v

    # --- coordinates (metres) ---
    def uv(self, scale=1.0, rot=0.0, offset=(0, 0, 0), name='UVMap'):
        """UVMap coordinates in metres (builders write metre-scale UVs)."""
        u = self.node('ShaderNodeUVMap', uv_map=name).outputs['UV']
        if scale == 1.0 and rot == 0.0 and offset == (0, 0, 0):
            return u
        m = self.node('ShaderNodeMapping')
        self.nt.links.new(u, m.inputs['Vector'])
        m.inputs['Scale'].default_value = (scale, scale, scale) if not isinstance(scale, tuple) else scale
        m.inputs['Rotation'].default_value = (0, 0, rot)
        m.inputs['Location'].default_value = offset
        return m.outputs['Vector']

    def pos(self, scale=1.0):
        """World position (metres, Blender axes) - seamless 3D noise."""
        p = self.node('ShaderNodeNewGeometry').outputs['Position']
        if scale == 1.0:
            return p
        return self.math_v(p, scale, 'SCALE')

    def height(self):
        """World height in metres (Blender Z == web y)."""
        sep = self.node('ShaderNodeSeparateXYZ')
        self.nt.links.new(self.node('ShaderNodeNewGeometry').outputs['Position'], sep.inputs[0])
        return sep.outputs['Z']

    def attr(self, name='Col', out='Color'):
        return self.node('ShaderNodeAttribute', attribute_name=name).outputs[out]

    # --- textures (return Factor/Color sockets) ---
    def noise(self, vec, scale=5.0, detail=4.0, rough=0.5, distort=0.0, dims='3D', out='Factor'):
        nd = self.node('ShaderNodeTexNoise', noise_dimensions=dims)
        self._in(nd, 'Vector', vec)
        self._in(nd, 'Scale', scale)
        self._in(nd, 'Detail', detail)
        self._in(nd, 'Roughness', rough)
        self._in(nd, 'Distortion', distort)
        return nd.outputs[out]

    def voronoi(self, vec, scale=5.0, rand=1.0, feature='F1', dims='3D', out='Distance', metric='EUCLIDEAN'):
        nd = self.node('ShaderNodeTexVoronoi', voronoi_dimensions=dims, feature=feature, distance=metric)
        self._in(nd, 'Vector', vec)
        self._in(nd, 'Scale', scale)
        self._in(nd, 'Randomness', rand)
        return nd.outputs[out]

    def wave(self, vec, scale=2.0, distort=4.0, detail=3.0, kind='BANDS', direction='X', profile='SIN', out='Factor'):
        nd = self.node('ShaderNodeTexWave', wave_type=kind, bands_direction=direction, wave_profile=profile)
        self._in(nd, 'Vector', vec)
        self._in(nd, 'Scale', scale)
        self._in(nd, 'Distortion', distort)
        self._in(nd, 'Detail', detail)
        return nd.outputs[out]

    def brick(self, vec, c1, c2, mortar, scale=1.0, mortar_size=0.01, bias=0.0, w=0.5, h=0.25, offset=0.5,
              smooth=0.1, out='Color'):
        """Tiles/bricks: brick size w x h in UV units (with scale=1). offset=0 -> grid tiles."""
        nd = self.node('ShaderNodeTexBrick', offset=offset, squash=1.0)
        self._in(nd, 'Vector', vec)
        for k, v in (('Color1', c1), ('Color2', c2), ('Mortar', mortar), ('Scale', scale),
                     ('Mortar Size', mortar_size), ('Bias', bias), ('Brick Width', w), ('Row Height', h),
                     ('Mortar Smooth', smooth)):
            self._in(nd, k, v)
        return nd.outputs[out]

    def checker(self, vec, c1, c2, scale=1.0, out='Color'):
        nd = self.node('ShaderNodeTexChecker')
        self._in(nd, 'Vector', vec)
        self._in(nd, 'Color1', c1)
        self._in(nd, 'Color2', c2)
        self._in(nd, 'Scale', scale)
        return nd.outputs[out]

    def image(self, path, vec=None, out='Color', interp='Linear', extension='REPEAT', colorspace='sRGB'):
        img = bpy.data.images.load(path, check_existing=True)
        img.colorspace_settings.name = colorspace
        nd = self.node('ShaderNodeTexImage', interpolation=interp, extension=extension)
        nd.image = img
        if vec is not None:
            self._in(nd, 'Vector', vec)
        return nd.outputs[out]

    # --- maths ---
    def ramp(self, fac, stops, interp='LINEAR'):
        """stops: [(pos, '#hex' or rgba), ...] -> Color socket."""
        nd = self.node('ShaderNodeValToRGB')
        cr = nd.color_ramp
        cr.interpolation = interp
        while len(cr.elements) > 1:
            cr.elements.remove(cr.elements[-1])
        cr.elements[0].position = stops[0][0]
        cr.elements[0].color = col(stops[0][1])
        for p, c in stops[1:]:
            e = cr.elements.new(p)
            e.color = col(c)
        self._in(nd, 'Fac', fac)
        return nd.outputs['Color']

    def mix(self, fac, a, b, blend='MIX'):
        """Colour mix: returns RGBA socket."""
        nd = self.node('ShaderNodeMix', data_type='RGBA', blend_type=blend)
        ins = [s for s in nd.inputs if s.enabled]
        self.set(ins[0], fac)
        self.set(ins[1], a)
        self.set(ins[2], b)
        return [s for s in nd.outputs if s.enabled][0]

    def math(self, a, b=0.0, op='MULTIPLY', clamp=False):
        nd = self.node('ShaderNodeMath', operation=op, use_clamp=clamp)
        self.set(nd.inputs[0], a)
        self.set(nd.inputs[1], b)
        return nd.outputs[0]

    def math_v(self, a, b, op='MULTIPLY'):
        nd = self.node('ShaderNodeVectorMath', operation=op)
        self.set(nd.inputs[0], a)
        if op == 'SCALE':
            self.set(nd.inputs['Scale'], b)
        else:
            self.set(nd.inputs[1], b if not isinstance(b, (int, float)) else (b, b, b))
        return nd.outputs['Vector'] if op not in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else nd.outputs['Value']

    def maprange(self, v, a0, a1, b0=0.0, b1=1.0, clamp=True, kind='LINEAR'):
        nd = self.node('ShaderNodeMapRange', clamp=clamp, interpolation_type=kind)
        self.set(nd.inputs['Value'], v)
        self.set(nd.inputs['From Min'], a0)
        self.set(nd.inputs['From Max'], a1)
        self.set(nd.inputs['To Min'], b0)
        self.set(nd.inputs['To Max'], b1)
        return nd.outputs['Result']

    def hsv(self, color, h=0.5, s=1.0, v=1.0):
        nd = self.node('ShaderNodeHueSaturation')
        self.set(nd.inputs['Hue'], h)
        self.set(nd.inputs['Saturation'], s)
        self.set(nd.inputs['Value'], v)
        self.set(nd.inputs['Color'], color)
        return nd.outputs['Color']

    def sep(self, vec):
        nd = self.node('ShaderNodeSeparateXYZ')
        self.set(nd.inputs[0], vec)
        return nd.outputs

    def comb(self, x, y, z=0.0):
        nd = self.node('ShaderNodeCombineXYZ')
        self.set(nd.inputs[0], x)
        self.set(nd.inputs[1], y)
        self.set(nd.inputs[2], z)
        return nd.outputs[0]


def material(name, base='#cccccc', rough=0.6, atlas='ext', emit=None, emit_strength=0.0,
             emit_moods=('noche',), alpha=None, build=None, metallic=0.0, two_sided=False):
    """Create (or fetch) a material.

    base:   '#hex' | rgba tuple | callable(nb) -> colour socket   (the albedo; this is what gets baked)
    atlas:  'ext' (outside surfaces: facades, ground, roof, porch...) or 'int' (everything inside)
            or 'veg' / 'glass' / 'cap' for the special kinds.
    emit:   '#hex' or callable(nb)->socket. The emission is multiplied by a per-mood switch: it is on
            only in emit_moods (e.g. ('tarde','noche')) - the pipeline sets node 'mood_emit'.
    alpha:  None | float | callable(nb)->socket (leaf cut-outs; vegetation only).
    build:  optional callable(nb, bsdf) for anything fancier (it may relink bsdf inputs).
    """
    if name in _MATS:
        return _MATS[name]
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    out.location = (400, 0)
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    bsdf.location = (100, 0)
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    nb = NB(nt)
    nb.set(bsdf.inputs['Base Color'], base(nb) if callable(base) else (col(base) if isinstance(base, str) else base))
    nb.set(bsdf.inputs['Roughness'], rough(nb) if callable(rough) else rough)
    bsdf.inputs['Metallic'].default_value = metallic
    if emit is not None:
        sw = nb.node('ShaderNodeValue')
        sw.name = 'mood_emit'
        sw.label = 'mood_emit'
        sw.outputs[0].default_value = 1.0
        nb.set(bsdf.inputs['Emission Color'], emit(nb) if callable(emit) else col(emit))
        nb.set(bsdf.inputs['Emission Strength'], nb.math(sw.outputs[0], emit_strength))
    if alpha is not None:
        nb.set(bsdf.inputs['Alpha'], alpha(nb) if callable(alpha) else alpha)
    if build:
        build(nb, bsdf)
    m['atlas'] = atlas
    m['emit_moods'] = ','.join(emit_moods) if emit is not None else ''
    m['bsdf'] = bsdf.name
    m.diffuse_color = col(base) if isinstance(base, str) else (0.5, 0.5, 0.5, 1)
    _MATS[name] = m
    return m


def get_mat(name):
    return _MATS.get(name) or bpy.data.materials.get(name)


# ----------------------------------------------------------------------------------------------
# mesh builders
# ----------------------------------------------------------------------------------------------
def _new_obj(name, bm, mats, x, y, z, ry, kind, grp, dens, collection, smooth=False, rx=0.0, rz=0.0):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for m in (mats if isinstance(mats, (list, tuple)) else [mats]):
        me.materials.append(m)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    ob.location = V(x, y, z)
    # web rx (about east axis), ry (vertical), rz (about south axis) -> Blender Euler XYZ
    ob.rotation_mode = 'XYZ'
    if rx or rz:
        mw = Matrix.Rotation(ry, 4, 'Z') @ Matrix.Rotation(rx, 4, 'X') @ Matrix.Rotation(-rz, 4, 'Y')
        ob.rotation_euler = mw.to_euler('XYZ')
    else:
        ob.rotation_euler = Euler((0, 0, ry), 'XYZ')
    link(ob, collection)
    tag(ob, kind, grp, dens)
    return ob


def uv_box(bm, scale=1.0, long_u=True):
    """Planar per-face projection in metres using local coords (dominant normal axis).
    long_u: rotate so U follows the face's longer edge (wood grain along planks)."""
    uvl = bm.loops.layers.uv.get('UVMap') or bm.loops.layers.uv.new('UVMap')
    for f in bm.faces:
        n = f.normal
        ax = max(range(3), key=lambda i: abs(n[i]))
        a, b = [(1, 2), (0, 2), (0, 1)][ax]
        pts = [(l.vert.co[a], l.vert.co[b]) for l in f.loops]
        if long_u:
            ua = max(p[0] for p in pts) - min(p[0] for p in pts)
            vb = max(p[1] for p in pts) - min(p[1] for p in pts)
            swap = vb > ua * 1.05
        else:
            swap = False
        for l, (p, q) in zip(f.loops, pts):
            l[uvl].uv = ((q, p) if swap else (p, q))
            l[uvl].uv = (l[uvl].uv[0] * scale, l[uvl].uv[1] * scale)
    return uvl


def uv_cyl(bm, scale=1.0):
    """Cylindrical projection around local Z (metres along the circumference x height)."""
    uvl = bm.loops.layers.uv.get('UVMap') or bm.loops.layers.uv.new('UVMap')
    for f in bm.faces:
        c = f.calc_center_median()
        if abs(f.normal.z) > 0.7:
            for l in f.loops:
                l[uvl].uv = (l.vert.co.x * scale, l.vert.co.y * scale)
            continue
        ac = math.atan2(c.y, c.x)
        for l in f.loops:
            co = l.vert.co
            a = math.atan2(co.y, co.x)
            if a - ac > PI:
                a -= 2 * PI
            if ac - a > PI:
                a += 2 * PI
            r = max(0.02, math.hypot(co.x, co.y))
            l[uvl].uv = (a * r * scale, co.z * scale)
    return uvl


def box(w, h, d, mat, x=0.0, y=0.0, z=0.0, ry=0.0, name='box', kind='bake', grp='base', dens=1.0,
        bevel=0.0, seg=1, bottom=False, top=True, collection='Escena', rx=0.0, rz=0.0, mats=None):
    """Axis box: w along x, h up, d along z (web). (x, z) = centre, y = bottom.
    bevel: edge round-off in metres (0.004-0.02 makes edges catch light). seg: bevel segments.
    bottom=False drops the underside face (saves atlas space - keep it if the box floats).
    mats: optional dict {'top': mat, 'side': mat, 'bottom': mat} per-face materials."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x *= w
        v.co.y *= d
        v.co.z = (v.co.z + 0.5) * h
    if bevel > 0:
        bev = min(bevel, w * 0.45, h * 0.45, d * 0.45)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bev, segments=seg, affect='EDGES', profile=0.5,
                        clamp_overlap=True)
    bm.normal_update()
    kill = [f for f in bm.faces if (not bottom and f.normal.z < -0.99 and f.calc_center_median().z < 1e-4)
            or (not top and f.normal.z > 0.99 and f.calc_center_median().z > h - 1e-4)]
    if kill:
        bmesh.ops.delete(bm, geom=kill, context='FACES')
    uv_box(bm)
    ml = [mat]
    if mats:
        ml = [mat, mats.get('top', mat), mats.get('bottom', mat)]
        for f in bm.faces:
            if f.normal.z > 0.7:
                f.material_index = 1
            elif f.normal.z < -0.7:
                f.material_index = 2
    return _new_obj(name, bm, ml, x, y, z, ry, kind, grp, dens, collection, smooth=seg > 1, rx=rx, rz=rz)


def cyl(rt, rb, h, mat, x=0.0, y=0.0, z=0.0, n=24, name='cyl', kind='bake', grp='base', dens=1.0,
        caps=(True, False), ry=0.0, rx=0.0, rz=0.0, smooth=True, collection='Escena'):
    """Vertical (web y) cylinder/cone: rt top radius, rb bottom radius, y = bottom.
    caps=(top, bottom). Use rx/rz to lay it down (e.g. rz=PI/2 -> axis along web x)."""
    bm = bmesh.new()
    top, bot = [], []
    for i in range(n):
        a = 2 * PI * i / n
        bot.append(bm.verts.new((math.cos(a) * rb, math.sin(a) * rb, 0)))
        top.append(bm.verts.new((math.cos(a) * rt, math.sin(a) * rt, h)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot[i], bot[j], top[j], top[i]))
    if caps[0] and rt > 1e-5:
        bm.faces.new(top)
    if caps[1] and rb > 1e-5:
        bm.faces.new(list(reversed(bot)))
    bm.normal_update()
    uv_cyl(bm)
    ob = _new_obj(name, bm, mat, x, y, z, ry, kind, grp, dens, collection, smooth=False, rx=rx, rz=rz)
    if smooth:
        _smooth_sides(ob)
    return ob


def _smooth_sides(ob, angle=0.6):
    me = ob.data
    for p in me.polygons:
        p.use_smooth = abs(p.normal.z) < 0.7
    return ob


def lathe(profile, mat, x=0.0, y=0.0, z=0.0, n=24, name='lathe', kind='bake', grp='base', dens=1.0,
          ry=0.0, rx=0.0, rz=0.0, collection='Escena', close=True):
    """Surface of revolution around web y. profile: [(radius, height), ...] bottom->top."""
    bm = bmesh.new()
    rings = []
    for (r, hh) in profile:
        ring = []
        for i in range(n):
            a = 2 * PI * i / n
            ring.append(bm.verts.new((math.cos(a) * r, math.sin(a) * r, hh)))
        rings.append(ring)
    for k in range(len(rings) - 1):
        for i in range(n):
            j = (i + 1) % n
            a, b, c, d = rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]
            if (a.co - b.co).length < 1e-6 and (c.co - d.co).length < 1e-6:
                continue
            try:
                bm.faces.new((a, b, c, d))
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    if close and profile[-1][0] > 1e-4:
        try:
            bm.faces.new([v for v in rings[-1] if v.is_valid])
        except ValueError:
            pass
    bm.normal_update()
    uv_cyl(bm)
    ob = _new_obj(name, bm, mat, x, y, z, ry, kind, grp, dens, collection, rx=rx, rz=rz)
    for p in ob.data.polygons:
        p.use_smooth = True
    return ob


def from_pydata(verts, faces, mat, x=0.0, y=0.0, z=0.0, ry=0.0, name='mesh', kind='bake', grp='base',
                dens=1.0, uv='box', smooth=False, web=True, collection='Escena', mats=None, mat_idx=None):
    """Generic mesh. verts in WEB local coords (if web=True) -> converted. uv: 'box'|'cyl'|None|list
    (list = per-loop UVs in metres, same order as faces' corners)."""
    bm = bmesh.new()
    vs = [bm.verts.new(tuple(V(*v)) if web else v) for v in verts]
    fl = []
    for f in faces:
        try:
            fl.append(bm.faces.new([vs[i] for i in f]))
        except ValueError:
            fl.append(None)
    if mat_idx:
        for f, mi in zip(fl, mat_idx):
            if f is not None:
                f.material_index = mi
    bm.normal_update()
    if uv == 'box':
        uv_box(bm)
    elif uv == 'cyl':
        uv_cyl(bm)
    elif isinstance(uv, list):
        uvl = bm.loops.layers.uv.new('UVMap')
        k = 0
        for f in fl:
            if f is None:
                continue
            for l in f.loops:
                l[uvl].uv = uv[k]
                k += 1
    return _new_obj(name, bm, mats or mat, x, y, z, ry, kind, grp, dens, collection, smooth=smooth)


def prism(outline, depth, mat, x=0.0, y=0.0, z=0.0, ry=0.0, holes=(), name='prism', kind='bake',
          grp='base', dens=1.0, vertical=True, collection='Escena', mats=None, res=24):
    """Extrude a 2D outline (list of (u, v) points, metres) with optional holes (list of outlines).
    vertical=True: u -> web x, v -> web y (up), extruded along web z by `depth` (centred).
    vertical=False: u -> web x, v -> web z, extruded upward by `depth` from y.
    Use arch(...) to make arched hole outlines. mats={'face': m, 'edge': m} for different
    material on the two big faces vs the cut edges/reveals."""
    cu = bpy.data.curves.new(name + '_c', 'CURVE')
    cu.dimensions = '2D'
    cu.fill_mode = 'BOTH'
    cu.extrude = depth / 2
    cu.resolution_u = res
    for loop in [outline] + list(holes):
        sp = cu.splines.new('POLY')
        sp.points.add(len(loop) - 1)
        for p, (u, v) in zip(sp.points, loop):
            p.co = (u, v, 0, 1)
        sp.use_cyclic_u = True
    tmp = bpy.data.objects.new('tmp_' + name, cu)
    bpy.context.scene.collection.objects.link(tmp)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    bpy.data.curves.remove(cu)
    bm = bmesh.new()
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    # curve space: (u, v, extrude) ; map to Blender local
    for vv in bm.verts:
        u, v, e = vv.co
        if vertical:
            vv.co = Vector((u, -e, v))        # web: x=u, y=v, z=e
        else:
            vv.co = Vector((u, -v, e + depth / 2))  # web: x=u, z=v, y=e (bottom at 0)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)   # closed solid: make every normal point outward
    bm.normal_update()
    for f in bm.faces:
        if vertical:
            f.material_index = 0 if abs(f.normal.y) > 0.99 else 1
        else:
            f.material_index = 0 if abs(f.normal.z) > 0.99 else 1
    uv_box(bm, long_u=False)
    ml = [mat, mat]
    if mats:
        ml = [mats.get('face', mat), mats.get('edge', mat)]
    return _new_obj(name, bm, ml, x, y, z, ry, kind, grp, dens, collection)


def arch(cx, half_w, spring, rise, bottom=0.0, seg=24):
    """Outline of an arched opening (for prism holes): straight jambs from `bottom` up to `spring`,
    then a half-ellipse of height `rise`."""
    pts = [(cx - half_w, bottom), (cx + half_w, bottom), (cx + half_w, spring)]
    for i in range(1, seg):
        a = PI * i / seg
        pts.append((cx + math.cos(a) * half_w, spring + math.sin(a) * rise))
    pts.append((cx - half_w, spring))
    return pts


def rect(u0, v0, u1, v1):
    return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]


def boolean(target, cutter, op='DIFFERENCE', keep=False):
    """Apply a boolean (EXACT). cutter faces inherit target material slot 0 unless the cutter has
    materials (then they are appended)."""
    mod = target.modifiers.new('bool', 'BOOLEAN')
    mod.operation = op
    mod.solver = 'EXACT'
    mod.object = cutter
    try:
        mod.material_mode = 'TRANSFER'
    except Exception:
        pass
    apply_modifiers(target)
    if not keep:
        bpy.data.objects.remove(cutter, do_unlink=True)
    return target


def apply_modifiers(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = ob.data
    ob.modifiers.clear()
    ob.data = me
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return ob


def bevel_obj(ob, width=0.01, seg=2, angle=0.6):
    """Round off sharp edges of any mesh object (keeps UVs)."""
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    edges = [e for e in bm.edges if e.is_manifold and e.calc_face_angle(0) > angle]
    if edges:
        bmesh.ops.bevel(bm, geom=edges, offset=width, segments=seg, affect='EDGES', profile=0.5,
                        clamp_overlap=True)
    bm.to_mesh(ob.data)
    bm.free()
    return ob


def instance(ob, x, y, z, ry=0.0, name=None, scale=1.0):
    """Linked duplicate (same mesh) at another web position."""
    o2 = ob.copy()
    o2.name = name or ob.name
    o2.location = V(x, y, z)
    o2.rotation_euler = Euler((0, 0, ry), 'XYZ')
    o2.scale = (scale, scale, scale)
    for c in ob.users_collection:
        c.objects.link(o2)
    for k in ('kind', 'grp', 'dens', 'wind'):
        if k in ob:
            o2[k] = ob[k]
    return o2


def group(objs, x=0.0, y=0.0, z=0.0, ry=0.0, name='grp'):
    """Parent several objects (built around the origin) to an empty placed at web (x,y,z,ry)."""
    e = bpy.data.objects.new(name, None)
    e.location = V(x, y, z)
    e.rotation_euler = Euler((0, 0, ry), 'XYZ')
    link(e)
    for o in objs:
        o.parent = e
    return e


def join(objs, name=None):
    """Join objects into the first one (materials are merged, transforms applied)."""
    objs = [o for o in objs if o and o.type == 'MESH']
    if not objs:
        return None
    if len(objs) == 1:
        return objs[0]
    with bpy.context.temp_override(active_object=objs[0], selected_editable_objects=objs,
                                   selected_objects=objs):
        bpy.ops.object.join()
    if name:
        objs[0].name = name
    return objs[0]


# ----------------------------------------------------------------------------------------------
# lights & glows
# ----------------------------------------------------------------------------------------------
def lamp(x, y, z, color='#ffc27a', watts=40.0, radius=0.05, moods=('noche',), kind='POINT', size=0.2,
         size_y=None, rx=0.0, ry=0.0, spot=None, name='lamp', glow=None):
    """A real light for the bake, active only in `moods`. kind: POINT | AREA | SPOT.
    AREA lights face web -y (down) by default; rx/ry tilt them. glow=(size_m, '#hex') also adds
    a web glow sprite at the lamp position for the same moods."""
    ld = bpy.data.lights.new(name, kind)
    ld.color = col(color)[:3]
    ld.energy = watts
    if kind in ('POINT', 'SPOT'):
        ld.shadow_soft_size = radius
    if kind == 'AREA':
        ld.shape = 'RECTANGLE' if size_y else 'SQUARE'
        ld.size = size
        if size_y:
            ld.size_y = size_y
    if kind == 'SPOT' and spot:
        ld.spot_size = spot
        ld.spot_blend = 0.6
    ob = bpy.data.objects.new(name, ld)
    ob.location = V(x, y, z)
    ob.rotation_euler = Euler((rx, 0, ry), 'XYZ')
    link(ob, 'Luces')
    ob['moods'] = ','.join(moods)
    if glow:
        add_glow(x, y, z, glow[1], glow[0], moods)
    return ob


def add_glow(x, y, z, color='#ffc27a', size=0.4, moods=('noche',)):
    GLOWS.append(dict(p=[round(x, 3), round(y, 3), round(z, 3)], c=color, s=size, m=list(moods)))


# ----------------------------------------------------------------------------------------------
# preview render (for module authors to check their work)
# ----------------------------------------------------------------------------------------------
def quick_world(strength=1.0, sun=True):
    """Neutral daylight for previews (the real moods live in m_ambiente)."""
    sc = bpy.context.scene
    w = bpy.data.worlds.new('preview')
    sc.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = False
    sky.sun_elevation = math.radians(45)
    sky.sun_rotation = math.radians(150)
    nt.links.new(sky.outputs[0], bg.inputs[0])
    bg.inputs[1].default_value = strength * 0.25
    nt.links.new(bg.outputs[0], out.inputs[0])
    if sun:
        ld = bpy.data.lights.new('sun_prev', 'SUN')
        ld.energy = 4.0
        ld.angle = math.radians(0.6)
        ob = bpy.data.objects.new('sun_prev', ld)
        ob.rotation_euler = Euler((math.radians(45), 0, math.radians(150 + 90)), 'XYZ')
        link(ob, 'Luces')
    return w


def preview(path, cam_pos, target, lens=24, res=(960, 600), samples=32, exposure=0.0):
    """Render a quick denoised Cycles still from web-coord camera position to target."""
    sc = bpy.context.scene
    cd = bpy.data.cameras.new('prev')
    cd.lens = lens
    cd.clip_end = 3000
    co = bpy.data.objects.new('prev_cam', cd)
    bpy.context.scene.collection.objects.link(co)
    co.location = V(*cam_pos)
    d = V(*target) - co.location
    co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = co
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = 'OPENIMAGEDENOISE'
    except Exception:
        pass
    sc.view_settings.view_transform = 'AgX'
    sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = 'PNG'
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(co)
    return path
