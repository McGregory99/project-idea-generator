"""Build -> unwrap -> bake -> denoise -> composite -> export pipeline for the La Laguna villa.

Run with the bpy venv (Blender 5.3 as a Python module):

  PY=/path/to/bpyenv/bin/python
  $PY -I build/bake.py --q preview            # whole pipeline, small textures (minutes)
  $PY -I build/bake.py --q final              # full quality (long; run in background)
  $PY -I build/bake.py --q preview --steps build,bake   # only some steps (uses cache)

Steps: build (modules -> prepared .blend), bake (atlas EXR/NPY per mood), veg (vertex light),
       export (geo.bin + geo.b64.txt + geo.json), comp (webp atlases), pano (sky panoramas).
Outputs go to ../escena/ ; the cache (blend, npy) to $CACHE (default /tmp/ll3d-cache).
"""
import sys, os, json, math, time, argparse, importlib, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy, bmesh  # noqa: E402
import lib  # noqa: E402
from mathutils import Matrix  # noqa: E402

OUT = os.environ.get('OUT', os.path.join(os.path.dirname(HERE), 'escena'))
CACHE = os.environ.get('CACHE', '/tmp/ll3d-cache')
MODULES = ['m_casa', 'm_salon', 'm_estancias', 'm_jardin', 'm_entorno', 'm_plantas']
AMB = os.environ.get('LL_AMB', 'm_ambiente')          # moods: world, sun, lights, exposure, panoramas
ATLASES = ('ext', 'int')
AUTO_EXP = [a for a in os.environ.get('AUTO_EXP', 'int').split(',') if a]   # atlases with auto exposure
KEY = {'ext': float(os.environ.get('KEY_EXT', 0.55)), 'int': float(os.environ.get('KEY_INT', 0.55))}
AUTO_P = float(os.environ.get('AUTO_P', 90))     # this percentile of lit-surface luminance is exposed to KEY
GLS_K = float(os.environ.get('GLOSSY_K', '1.5'))   # baked sky/lamp sheen (Cycles bakes it along the normal: boost)
WB_K = {'int': {'dia': 0.8, 'tarde': 0.5, 'noche': 0.5}}   # camera white balance strength per atlas/mood
LOG_K = 512.0                                     # light map log curve: 9 stops, 2.4% steps

Q = {
    'preview': dict(res_a=1024, res_l=512, spp_a=2, spp_l={'ext': 32, 'int': 48}, spp_v=16, margin=4,
                    pano=(1024, 512), spp_p=32),
    'mid': dict(res_a=2048, res_l=1024, spp_a=4, spp_l={'ext': 64, 'int': 96}, spp_v=32, margin=8,
                pano=(2048, 1024), spp_p=64),
    # final: ~2 h on 4 CPU cores. Interior at 3072/1536 (its texel density is higher per pixel already)
    'final': dict(res_a={'ext': 4096, 'int': 3072}, res_l={'ext': 2048, 'int': 1536}, spp_a=8,
                  spp_l={'ext': 64, 'int': 128}, spp_v=128, margin=16,
                  pano=(4096, 2048), spp_p=256),
}


def _per(v, atlas):
    return v[atlas] if isinstance(v, dict) else v


def log(*a):
    print('[bake %6.1fs]' % (time.time() - T0), *a, flush=True)


T0 = time.time()


# ================================================================================================
# build + prepare
# ================================================================================================
def build_scene(mods):
    lib.reset_scene()
    for name in mods + [AMB]:
        p = os.path.join(HERE, name + '.py')
        if not os.path.exists(p):
            log('module missing, skipped:', name)
            continue
        t = time.time()
        m = importlib.import_module(name)
        if hasattr(m, 'build'):
            m.build()
        log('built', name, '%.1fs' % (time.time() - t), 'objects:', len(bpy.data.objects))


def _realize(objs):
    """single user data, modifiers applied, transforms applied (parenting cleared)."""
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in objs:
        if ob.type != 'MESH':
            continue
        mw = ob.matrix_world.copy()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        me.transform(mw)
        if mw.determinant() < 0:
            me.flip_normals()
        ob.modifiers.clear()
        ob.parent = None
        ob.data = me
        ob.matrix_world = Matrix.Identity(4)


def _kind(ob):
    return ob.get('kind', 'bake')


def mat_atlas(m):
    if m is None:
        return 'ext'
    a = m.get('atlas', 'ext')
    return a if a in ATLASES else 'ext'


VTX_DENS = float(os.environ.get('VTX_DENS', 0.09))   # 'bake' objects at/below this density -> per-vertex light


def _weld_if_loose(ob):
    """Modules sometimes emit every face unwelded: each face would become its own UV island (tens of
    thousands of islands = a few texels each). Weld those; they looked flat anyway, so keep them flat."""
    me = ob.data
    if len(me.polygons) < 8 or len(me.vertices) < 0.9 * len(me.loops):
        return False
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    for f in bm.faces:
        f.smooth = False
    bm.to_mesh(me)
    bm.free()
    return True


def _grid_cut(ob, step):
    """Cut big faces on a world grid so per-vertex light has enough samples (shadows, falloff)."""
    from mathutils import Vector
    me = ob.data
    if not me.vertices:
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    co = np.array([v.co[:] for v in bm.verts])
    mn, mx = co.min(0), co.max(0)
    for ax in range(3):
        n = int((mx[ax] - mn[ax]) / step)
        if n < 1:
            continue
        n = min(n, 300)
        st = (mx[ax] - mn[ax]) / (n + 1)
        no = Vector((0, 0, 0))
        no[ax] = 1
        for i in range(1, n + 1):
            pc = Vector((0, 0, 0))
            pc[ax] = mn[ax] + i * st
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], dist=1e-5,
                                   plane_co=pc, plane_no=no)
    bm.to_mesh(me)
    bm.free()


def prepare():
    """Join every 'bake' object per visibility group, split by atlas, unwrap 'LM' and pack."""
    sc = bpy.context.scene
    obs = [o for o in sc.objects if o.type == 'MESH']
    _realize(obs)
    welded, vtx = [], []
    for ob in obs:
        if _kind(ob) != 'bake':
            continue
        if _weld_if_loose(ob):
            welded.append(ob.name)
        d = float(ob.get('dens', 1.0))
        emi = any(m and m.get('emit_moods') for m in ob.data.materials)
        if d <= VTX_DENS and ob.get('grp', 'base') == 'base' and not emi:
            # far context: lit per vertex (vegetation path, no wind, no leaf texture) instead of the atlas
            _grid_cut(ob, min(6.0, max(1.0, 0.12 / max(d, 1e-3))))
            ob['kind'] = 'veg'
            ob['wind'] = 0.0
            vtx.append((ob.name, len(ob.data.polygons)))
    log('welded', len(welded), welded[:12], '... per-vertex context:', vtx)
    # per-face density weight
    for ob in obs:
        me = ob.data
        if _kind(ob) != 'bake':
            continue
        a = me.attributes.get('dens') or me.attributes.new('dens', 'FLOAT', 'FACE')
        a.data.foreach_set('value', [float(ob.get('dens', 1.0))] * len(me.polygons))
    joined = {}
    for grp in ('base', 'roof', 'ceil'):
        objs = [o for o in bpy.context.scene.objects if o.type == 'MESH' and _kind(o) == 'bake' and o.get('grp', 'base') == grp]
        if not objs:
            continue
        j = lib.join(objs)
        j.name = 'J_' + grp
        joined[grp] = j
    # split by atlas
    out = {a: [] for a in ATLASES}
    for grp, j in joined.items():
        bm = bmesh.new()
        bm.from_mesh(j.data)
        mats = list(j.data.materials)
        for atlas in ATLASES:
            keep = bm.copy()
            kill = [f for f in keep.faces if mat_atlas(mats[f.material_index] if mats else None) != atlas]
            bmesh.ops.delete(keep, geom=kill, context='FACES')
            if not keep.faces:
                keep.free()
                continue
            me = bpy.data.meshes.new('%s_%s' % (atlas, grp))
            keep.to_mesh(me)
            keep.free()
            for m in mats:
                me.materials.append(m)
            ob = bpy.data.objects.new('%s_%s' % (atlas, grp), me)
            lib.link(ob, 'Atlas')
            lib.tag(ob, 'atlas', grp)
            ob['atlas'] = atlas
            out[atlas].append(ob)
        bm.free()
        bpy.data.objects.remove(j)
    for atlas, objs in out.items():
        if objs:
            unwrap(objs)
            log('unwrapped', atlas, [(o.name, len(o.data.polygons)) for o in objs])
    return out


def _select(objs):
    vl = bpy.context.view_layer
    vl.update()
    for o in bpy.context.scene.objects:
        if o is not None:
            try:
                o.select_set(o in objs)
            except RuntimeError:
                pass
    vl.objects.active = objs[0]


SMALL = {'ext': float(os.environ.get('SMALL_EXT', 0.04)), 'int': float(os.environ.get('SMALL_INT', 0.015))}


def _split_small(objs, bmesh_utils):
    """Every UV island costs a fixed margin in the atlas; thousands of tiny ones (slats, railings, tiles,
    trinkets) would squeeze the big surfaces to a few texels. Islands whose texel-weighted area
    (m2 x dens^2) is below SMALL[atlas] leave the atlas and are lit per vertex (vegetation path)."""
    for ob in objs:
        thr = SMALL.get(ob.get('atlas'), 0.0)
        if thr <= 0:
            continue
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        uvl = bm.loops.layers.uv['LM']
        da = bm.faces.layers.float.get('dens')
        mats = list(ob.data.materials)
        emis = {i for i, m in enumerate(mats) if m and m.get('emit_moods')}   # lamps keep their atlas glow
        small = set()
        for isl in bmesh_utils.bmesh_linked_uv_islands(bm, uvl):
            if any(f.material_index in emis for f in isl):
                continue
            d = isl[0][da] if da else 1.0
            if sum(f.calc_area() for f in isl) * d * d < thr:
                small.update(f.index for f in isl)
        if not small:
            bm.free()
            continue
        bm.faces.ensure_lookup_table()
        sb = bm.copy()
        sb.faces.ensure_lookup_table()
        bmesh.ops.delete(sb, geom=[f for f in sb.faces if f.index not in small], context='FACES')
        me2 = bpy.data.meshes.new('vtx_' + ob.name)
        sb.to_mesh(me2)
        sb.free()
        for m in ob.data.materials:
            me2.materials.append(m)
        o2 = bpy.data.objects.new('vtx_' + ob.name, me2)
        lib.link(o2, 'Atlas')
        lib.tag(o2, 'veg', ob.get('grp', 'base'))
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in small], context='FACES')
        bm.to_mesh(ob.data)
        bm.free()
        log('  %s: %d faces in small islands -> per-vertex light' % (ob.name, len(me2.polygons)))


def unwrap(objs):
    for ob in objs:
        me = ob.data
        lm = me.uv_layers.get('LM') or me.uv_layers.new(name='LM')
        me.uv_layers.active = lm
    vl = bpy.context.view_layer
    with bpy.context.temp_override(active_object=objs[0], object=objs[0], selected_objects=objs,
                                   selected_editable_objects=objs):
        _select(objs)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.0,
                                 scale_to_bounds=False, correct_aspect=True)
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.average_islands_scale()
        bpy.ops.object.mode_set(mode='OBJECT')
    from bpy_extras import bmesh_utils
    _split_small(objs, bmesh_utils)
    # density weights per island
    for ob in objs:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        uvl = bm.loops.layers.uv['LM']
        da = bm.faces.layers.float.get('dens')
        for isl in bmesh_utils.bmesh_linked_uv_islands(bm, uvl):
            w = sum(f[da] for f in isl) / len(isl) if da else 1.0
            w = max(0.02, w if w > 0 else 1.0)
            if abs(w - 1) < 1e-3:
                continue
            us = [l[uvl].uv for f in isl for l in f.loops]
            cx = sum(u.x for u in us) / len(us)
            cy = sum(u.y for u in us) / len(us)
            for f in isl:
                for l in f.loops:
                    u = l[uvl].uv
                    l[uvl].uv = (cx + (u.x - cx) * w, cy + (u.y - cy) * w)
        bm.to_mesh(ob.data)
        bm.free()
    with bpy.context.temp_override(active_object=objs[0], object=objs[0], selected_objects=objs,
                                   selected_editable_objects=objs):
        vl.objects.active = objs[0]
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.pack_islands(rotate=True, rotate_method='CARDINAL', scale=True, margin_method='FRACTION',
                                margin=0.0035, shape_method='AABB')
        bpy.ops.object.mode_set(mode='OBJECT')
    # diagnostics: islands and UV share per unit of world area at density 1
    nisl, uva, wa = 0, 0.0, 0.0
    for ob in objs:
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        uvl = bm.loops.layers.uv['LM']
        da = bm.faces.layers.float.get('dens')
        nisl += len(bmesh_utils.bmesh_linked_uv_islands(bm, uvl))
        for f in bm.faces:
            if da is None or abs(f[da] - 1.0) < 0.05:
                a = f.calc_area()
                if a > 1e-6:
                    uv = [l[uvl].uv for l in f.loops]
                    s = 0.0
                    for i in range(1, len(uv) - 1):
                        s += abs((uv[i].x - uv[0].x) * (uv[i + 1].y - uv[0].y) - (uv[i + 1].x - uv[0].x) * (uv[i].y - uv[0].y)) / 2
                    uva += s
                    wa += a
        bm.free()
    if wa > 0:
        log('  pack %s: %d islands; dens-1 surfaces get %.1f texels/m per 1024 px' % (
            objs[0].get('atlas'), nisl, 1024 * math.sqrt(uva / wa)))
    for ob in objs:
        ob.data.uv_layers.active = ob.data.uv_layers['LM']
        # materials keep reading 'UVMap' explicitly; LM is only for the bake target
        for i, l in enumerate(ob.data.uv_layers):
            l.active_render = (l.name == 'UVMap')


# ================================================================================================
# bake
# ================================================================================================
def atlas_objects():
    return {a: [o for o in bpy.context.scene.objects if o.get('kind') == 'atlas' and o.get('atlas') == a]
            for a in ATLASES}


def set_target(objs, img):
    for ob in objs:
        for m in ob.data.materials:
            if m is None:
                continue
            nt = m.node_tree
            nd = nt.nodes.get('BAKE_TARGET')
            if nd is None:
                nd = nt.nodes.new('ShaderNodeTexImage')
                nd.name = 'BAKE_TARGET'
                nd.location = (400, 300)
            nd.image = img
            nt.nodes.active = nd
            nd.select = True


def run_bake(objs, kind, img, samples, margin, passes=None, target='IMAGE_TEXTURES', normal_space='OBJECT'):
    sc = bpy.context.scene
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
    sc.render.bake.margin = margin
    sc.render.bake.margin_type = 'ADJACENT_FACES'
    sc.render.bake.use_clear = True
    sc.render.bake.target = target
    if img is not None:
        set_target(objs, img)
    _select(objs)
    kw = dict(type=kind, margin=margin, margin_type='ADJACENT_FACES', use_clear=True, target=target)
    if passes is not None:
        kw['pass_filter'] = set(passes)
    if kind == 'NORMAL':
        kw['normal_space'] = normal_space
    if target == 'IMAGE_TEXTURES':
        kw['uv_layer'] = 'LM'
    t = time.time()
    with bpy.context.temp_override(active_object=objs[0], object=objs[0], selected_objects=objs,
                                   selected_editable_objects=objs):
        bpy.ops.object.bake(**kw)
    log('  bake', kind, passes or '', img.name if img else target, '%d spp' % samples, '%.1fs' % (time.time() - t))


def new_img(name, size):
    old = bpy.data.images.get(name)
    if old:
        bpy.data.images.remove(old)
    img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=True)
    img.colorspace_settings.name = 'Non-Color'
    return img


def img2np(img):
    w, h = img.size
    a = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[..., :3]


def np2img(arr, name):
    h, w = arr.shape[:2]
    img = new_img(name, w) if w == h else bpy.data.images.new(name, w, h, float_buffer=True)
    rgba = np.concatenate([arr.astype(np.float32), np.ones((h, w, 1), np.float32)], -1)
    img.pixels.foreach_set(rgba.ravel())
    return img


# Interior lamps are on by day too, as in the listing photos (and window light alone is noisy to bake).
DAY_LIGHTS = os.environ.get('DAY_LIGHTS', '0') == '1'   # 1: night lamps also on by day (off: daylight only, as in the photos)


def in_house_web(x, y, z):
    # the house rectangle minus the open east porch (wicker corner)
    return -3.75 < x < 3.75 and -6.55 < z < 2.05 and y < 3.2 and not (x > 0.36 and z > -1.56)


def add_portals():
    """Cycles light portals in every window / door opening of the house: the sky seen through them is
    sampled directly, so the daylight interiors converge with far less noise (they add no light)."""
    try:
        import m_casa
    except Exception as e:
        log('portals: no m_casa', e)
        return
    from mathutils import Vector
    wt = getattr(m_casa, 'WT', 0.22)
    n = 0
    for w in getattr(m_casa, 'EXT', []):
        for (ua, ub, sill, head, kind, name) in w.get('ops', []):
            u, y = (ua + ub) / 2, (sill + head) / 2
            c = w['c'] + w['out'] * (wt / 2 + 0.02)
            x, z = (u, c) if w['axis'] == 'x' else (c, u)
            out = (0, 0, w['out']) if w['axis'] == 'x' else (w['out'], 0, 0)
            ld = bpy.data.lights.new('portal_' + name, 'AREA')
            ld.shape = 'RECTANGLE'
            ld.size, ld.size_y = (ub - ua) * 1.05, (head - sill) * 1.05
            ld.cycles.is_portal = True
            ob = bpy.data.objects.new('portal_' + name, ld)
            ob.location = (x, -z, y)
            ob.rotation_euler = Vector((out[0], -out[2], out[1])).to_track_quat('Z', 'Y').to_euler()
            lib.link(ob, 'Luces')
            n += 1
    log('portals:', n)


def lamp_moods(moods, inside):
    s = set(m for m in moods.split(',') if m) if isinstance(moods, str) else set(moods)
    if DAY_LIGHTS and inside and s & {'tarde', 'noche'}:
        s.add('dia')
    return s


def set_visibility_for_bake(mood=None):
    """glass/caps invisible; lights per mood; emissive switches per mood."""
    for ob in bpy.context.scene.objects:
        k = ob.get('kind')
        if k in ('glass', 'cap'):
            ob.hide_render = True
        if ob.type == 'LIGHT' and 'moods' in ob and mood is not None:
            p = ob.matrix_world.translation
            ob.hide_render = mood not in lamp_moods(ob['moods'], in_house_web(p.x, p.z, -p.y))
    if mood is not None:
        for m in bpy.data.materials:
            if not m.node_tree:
                continue
            nd = m.node_tree.nodes.get('mood_emit')
            if nd is not None:
                on = mood in lamp_moods(m.get('emit_moods', ''), m.get('atlas') == 'int')
                nd.outputs[0].default_value = 1.0 if on else 0.0


def denoise(color, normal=None, albedo=None, hdr=True):
    """OIDN via the compositor (CPU)."""
    sc = bpy.context.scene
    h, w = color.shape[:2]
    ng = bpy.data.node_groups.new('dn', 'CompositorNodeTree')
    sc.compositing_node_group = ng
    ng.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    dn = ng.nodes.new('CompositorNodeDenoise')
    try:
        dn.inputs['HDR'].default_value = hdr
    except Exception:
        pass
    imgs = []
    for arr, sock in ((color, 'Image'), (albedo, 'Albedo'), (normal, 'Normal')):
        if arr is None:
            continue
        im = np2img(arr, 'dn_' + sock)
        imgs.append(im)
        nd = ng.nodes.new('CompositorNodeImage')
        nd.image = im
        ng.links.new(nd.outputs[0], dn.inputs[sock])
    out = ng.nodes.new('NodeGroupOutput')
    ng.links.new(dn.outputs[0], out.inputs[0])
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.render.use_compositing = True
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    cam_backup = sc.camera
    hidden = []
    for ob in sc.objects:  # render nothing: the compositor only reads the image nodes
        if not ob.hide_render:
            ob.hide_render = True
            hidden.append(ob)
    if sc.camera is None:
        cd = bpy.data.cameras.new('dncam')
        co = bpy.data.objects.new('dncam', cd)
        sc.collection.objects.link(co)
        sc.camera = co
    spp = sc.cycles.samples
    sc.cycles.samples = 1
    path = os.path.join(CACHE, '_dn.exr')
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    sc.cycles.samples = spp
    for ob in hidden:
        ob.hide_render = False
    r = bpy.data.images.load(path)
    r.colorspace_settings.name = 'Non-Color'
    res = img2np(r).copy()
    bpy.data.images.remove(r)
    for im in imgs:
        bpy.data.images.remove(im)
    bpy.data.node_groups.remove(ng)
    sc.camera = cam_backup
    return res


def cycles_settings():
    """Light paths for lightmaps: enough diffuse bounces for interiors, clamp fireflies."""
    c = bpy.context.scene.cycles
    c.max_bounces = 8
    c.diffuse_bounces = 4
    c.glossy_bounces = 1
    c.transmission_bounces = 4
    c.transparent_max_bounces = 16
    c.volume_bounces = 0
    c.sample_clamp_direct = 0.0
    c.sample_clamp_indirect = 8.0
    c.blur_glossy = 1.0
    c.caustics_reflective = False
    c.caustics_refractive = False
    try:
        c.use_light_tree = True
    except Exception:
        pass


def bake_atlases(q, moods, amb):
    AO = atlas_objects()
    sc = bpy.context.scene
    cycles_settings()
    set_visibility_for_bake(None)
    for atlas, objs in AO.items():
        if not objs:
            continue
        log('atlas', atlas)
        img = new_img('alb_' + atlas, _per(q['res_a'], atlas))
        set_visibility_for_bake(moods[0])
        amb.setup(moods[0])
        run_bake(objs, 'DIFFUSE', img, q['spp_a'], q['margin'], passes={'COLOR'})
        alb = img2np(img)
        np.save(os.path.join(CACHE, 'alb_%s.npy' % atlas), alb.astype(np.float16))
        img = new_img('nrm_' + atlas, _per(q['res_l'], atlas))
        run_bake(objs, 'NORMAL', img, 1, q['margin'] // 2 + 2)
        nrm = img2np(img) * 2 - 1
        np.save(os.path.join(CACHE, 'nrm_%s.npy' % atlas), nrm.astype(np.float16))
        alb_l = _resize(alb, _per(q['res_l'], atlas))
        for mood in moods:
            set_visibility_for_bake(mood)
            amb.setup(mood)
            img = new_img('irr_%s_%s' % (atlas, mood), _per(q['res_l'], atlas))
            run_bake(objs, 'DIFFUSE', img, q['spp_l'][atlas], q['margin'] // 2 + 2, passes={'DIRECT', 'INDIRECT'})
            irr = img2np(img)
            np.save(os.path.join(CACHE, 'irr_raw_%s_%s.npy' % (atlas, mood)), irr.astype(np.float16))
            t = time.time()
            irr_d = denoise(irr, nrm, np.clip(alb_l, 0.02, 1.0))
            log('  denoise %.1fs' % (time.time() - t))
            np.save(os.path.join(CACHE, 'irr_%s_%s.npy' % (atlas, mood)), irr_d.astype(np.float16))
            if GLS_K > 0:
                img = new_img('gls_%s_%s' % (atlas, mood), _per(q['res_l'], atlas))
                run_bake(objs, 'GLOSSY', img, max(16, q['spp_l'][atlas] // 2), q['margin'] // 2 + 2,
                         passes={'DIRECT', 'INDIRECT', 'COLOR'})
                gls = denoise(img2np(img), nrm, None)
                np.save(os.path.join(CACHE, 'gls_%s_%s.npy' % (atlas, mood)), gls.astype(np.float16))
            if any(mood in lamp_moods(m.get('emit_moods', '') or '', m.get('atlas') == 'int') for o in objs for m in o.data.materials if m):
                img = new_img('emi_%s_%s' % (atlas, mood), _per(q['res_a'], atlas))
                run_bake(objs, 'EMIT', img, q['spp_a'], q['margin'])
                np.save(os.path.join(CACHE, 'emi_%s_%s.npy' % (atlas, mood)), img2np(img).astype(np.float16))
            else:
                p = os.path.join(CACHE, 'emi_%s_%s.npy' % (atlas, mood))
                if os.path.exists(p):
                    os.remove(p)


def _resize(a, n):
    h = a.shape[0]
    if h == n:
        return a
    if h > n:
        k = h // n
        return a.reshape(n, k, n, k, a.shape[2]).mean((1, 3))
    k = n // h
    return np.repeat(np.repeat(a, k, 0), k, 1)


GRPS = ('base', 'roof', 'ceil')
VEG_K = 2048     # per-vertex light: log curve, ~3-4% steps from 0.01 to 8


def _poly_components(me):
    """Connected-piece id per polygon (pieces joined by shared vertices)."""
    nv = len(me.vertices)
    ev = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get('vertices', ev)
    ev = ev.reshape(-1, 2)
    lab = np.arange(nv)
    while len(ev):
        old = lab.copy()
        m = np.minimum(lab[ev[:, 0]], lab[ev[:, 1]])
        np.minimum.at(lab, ev[:, 0], m)
        np.minimum.at(lab, ev[:, 1], m)
        lab = lab[lab]
        if np.array_equal(lab, old):
            break
    ls = np.empty(len(me.polygons), np.int64)
    me.polygons.foreach_get('loop_start', ls)
    lv = np.empty(len(me.loops), np.int64)
    me.loops.foreach_get('vertex_index', lv)
    _, comp = np.unique(lab[lv[ls]], return_inverse=True)
    return comp.astype(np.int32)


def in_house_np(p):
    """in_house_web on an (n,3) array of Blender coordinates."""
    x, z, y = p[:, 0], -p[:, 1], p[:, 2]
    return (x > -3.75) & (x < 3.75) & (z > -6.55) & (z < 2.05) & (y < 3.2) & ~((x > 0.36) & (z > -1.56))


def _smooth_islands(me, name, co0, h=0.06):
    """Per-corner light of small pieces (isl >= 0) is one noisy sample per corner, and corners buried in
    frames bake 0. Fill zero corners with their piece's mean, then average the light in world space
    (3x3x3 cells of h, same dominant normal, same side of the house shell) so neighbouring slats agree."""
    ia = me.attributes.get('isl')
    if ia is None:
        return
    npoly, nl = len(me.polygons), len(me.loops)
    isl = np.empty(npoly, np.int32)
    ia.data.foreach_get('value', isl)
    if isl.max() < 0:
        return
    ls = np.empty(npoly, np.int64)
    lt = np.empty(npoly, np.int64)
    me.polygons.foreach_get('loop_start', ls)
    me.polygons.foreach_get('loop_total', lt)
    pi = np.empty(nl, np.int64)
    order = np.repeat(ls - np.concatenate([[0], np.cumsum(lt)[:-1]]), lt) + np.arange(nl)
    pi[order] = np.repeat(np.arange(npoly), lt)
    fn = np.empty(npoly * 3, np.float32)
    me.polygons.foreach_get('normal', fn)
    fn = fn.reshape(-1, 3)
    lv = np.empty(nl, np.int64)
    me.loops.foreach_get('vertex_index', lv)
    a = me.color_attributes[name]
    col = np.empty(nl * 4, np.float32)
    a.data.foreach_get('color', col)
    col = col.reshape(-1, 4)
    il = isl[pi]
    m = il >= 0
    c = col[m, :3].astype(np.float64)
    ii = il[m]
    nz = c.sum(1) > 1e-4
    k = int(ii.max()) + 1
    cnt = np.bincount(ii[nz], minlength=k).astype(np.float64)
    mean = np.stack([np.bincount(ii[nz], c[nz, ch], k) for ch in range(3)], 1) / np.maximum(cnt, 1)[:, None]
    zf = ~nz & (cnt[ii] > 0)
    c[zf] = mean[ii[zf]]
    nz = c.sum(1) > 1e-4
    p = co0[lv[m]]
    n = fn[pi[m]]
    ax = np.abs(n).argmax(1)
    nb = ax * 2 + (n[np.arange(len(n)), ax] > 0)
    ins = in_house_np(p).astype(np.int64)
    g = np.floor(p / h).astype(np.int64)
    g -= g.min(0) - 1
    D = g.max(0) + 2
    key = ((g[:, 0] * D[1] + g[:, 1]) * D[2] + g[:, 2]) * 12 + nb * 2 + ins
    uk, inv = np.unique(key[nz], return_inverse=True)
    S = np.zeros((len(uk), 4))
    np.add.at(S, inv, np.concatenate([c[nz], np.ones((int(nz.sum()), 1))], 1))
    acc = np.zeros((len(key), 4))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                kk = key + ((dx * D[1] + dy) * D[2] + dz) * 12
                pos = np.minimum(np.searchsorted(uk, kk), len(uk) - 1)
                ok = uk[pos] == kk
                acc[ok] += S[pos[ok]]
    has = acc[:, 3] > 0
    c[has] = acc[has, :3] / acc[has, 3:]
    out = col.copy()
    out[m, :3] = c
    a.data.foreach_set('color', out.ravel())
    log('veg light clean-up %s: %d corners in %d pieces, %d zero-filled' % (name, int(m.sum()), k, int(zf.sum())))


def bake_veg(q, moods, amb):
    """Vegetation: per-corner albedo + per-corner light (one colour attribute per mood)."""
    sc = bpy.context.scene
    veg = [o for o in sc.objects if o.type == 'MESH' and o.get('kind') == 'veg']
    if not veg:
        return
    for o in veg:
        o['windw'] = float(o.get('wind', 0.0))
        me = o.data
        if 'wind' not in me.attributes:
            a = me.attributes.new('wind', 'FLOAT', 'POINT')
            a.data.foreach_set('value', [float(o.get('wind', 0.0))] * len(me.vertices))
        if me.attributes.get('grp_i') is None:       # (already there when re-running on the joined VEG)
            g = me.attributes.new('grp_i', 'INT', 'FACE')
            g.data.foreach_set('value', [GRPS.index(o.get('grp', 'base')) if o.get('grp', 'base') in GRPS else 0]
                               * len(me.polygons))
    # small per-vertex parts (slats, chair rails...): one island id per connected piece, for light clean-up
    isl_off = 0
    for o in veg:
        me = o.data
        if me.attributes.get('isl') is not None:
            continue
        ids = np.full(len(me.polygons), -1, np.int32)
        if o.name.startswith('vtx_') and len(me.polygons):
            ids = _poly_components(me) + isl_off
            isl_off = int(ids.max()) + 1
        a = me.attributes.new('isl', 'INT', 'FACE')
        a.data.foreach_set('value', ids)
        # interior or exterior exposure by material (by position only for plants), not by a box around the house
        mi = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get('material_index', mi)
        at = [((s.material.get('atlas') if s.material else None) or '') for s in o.material_slots] or ['']
        cen = np.empty(len(me.polygons) * 3, np.float32)
        me.polygons.foreach_get('center', cen)
        cen = cen.reshape(-1, 3) @ np.array(o.matrix_world)[:3, :3].T + np.array(o.matrix_world)[:3, 3]
        pos_in = in_house_np(cen.astype(np.float64)) if len(cen) else np.zeros(0, bool)
        inn = np.array([1.0 if at[min(i, len(at) - 1)] == 'int' else 0.0 if at[min(i, len(at) - 1)] == 'ext' else -1.0
                        for i in mi], np.float32) if len(mi) else np.zeros(0, np.float32)
        inn = np.where(inn < 0, pos_in.astype(np.float32), inn)
        a = me.attributes.new('inn', 'FLOAT', 'FACE')
        a.data.foreach_set('value', inn)
    j = lib.join(veg)
    j.name = 'VEG'
    lib.tag(j, 'veg')
    me = j.data

    def bake_to(name, kind, passes, spp):
        a = me.color_attributes.get(name) or me.color_attributes.new(name, 'FLOAT_COLOR', 'CORNER')
        me.color_attributes.active_color = a
        run_bake([j], kind, None, spp, 0, passes=passes, target='VERTEX_COLORS')

    # alpha cards: corners sit on transparent texels and would bake as 0 light. The baked point itself is
    # made opaque (camera ray) while shadow/bounce rays still see the cut-out.
    # Also: Cycles reads straight-alpha images as colour/alpha, i.e. BLACK where alpha = 0, and the
    # light passes are divided by that colour -> 0. Leaf textures are channel-packed (cut-out in alpha).
    for m in me.materials:
        if not m or not m.node_tree:
            continue
        nt = m.node_tree
        for nd in nt.nodes:
            if nd.bl_idname == 'ShaderNodeTexImage' and nd.image is not None and nd.image.alpha_mode != 'CHANNEL_PACKED':
                nd.image.alpha_mode = 'CHANNEL_PACKED'
        b = nt.nodes.get(m.get('bsdf', 'Principled BSDF'))
        if b is None or 'Alpha' not in b.inputs or nt.nodes.get('bake_opaque'):
            continue
        a = b.inputs['Alpha']
        mx = nt.nodes.new('ShaderNodeMath')
        mx.name = 'bake_opaque'
        mx.operation = 'MAXIMUM'
        lp = nt.nodes.new('ShaderNodeLightPath')
        if a.is_linked:
            nt.links.new(a.links[0].from_socket, mx.inputs[0])
        else:
            mx.inputs[0].default_value = a.default_value
        nt.links.new(lp.outputs['Is Camera Ray'], mx.inputs[1])
        nt.links.new(mx.outputs[0], a)
    # Light is sampled at each corner, and corners are the worst place for it: card corners stick into the
    # foliage core or the ground, wall corners touch the floor -> fully occluded, 0. Bake with every corner
    # pulled a little towards its face centre (faces unshared first), then put the geometry back.
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.split_edges(bm, edges=bm.edges[:])
    bm.verts.ensure_lookup_table()
    co0 = np.array([v.co[:] for v in bm.verts], np.float64)
    for f in bm.faces:
        c = f.calc_center_median()
        for v in f.verts:
            d = (c - v.co).length
            if d > 1e-6:
                v.co = v.co.lerp(c, min(0.35 * d, 0.12) / d)
    bm.to_mesh(me)
    bm.free()
    cycles_settings()
    set_visibility_for_bake(moods[0])
    amb.setup(moods[0])
    bake_to('alb', 'DIFFUSE', {'COLOR'}, 4)
    for mood in moods:
        set_visibility_for_bake(mood)
        amb.setup(mood)
        bake_to('irr_' + mood, 'DIFFUSE', {'DIRECT', 'INDIRECT'}, q['spp_v'])
        _smooth_islands(me, 'irr_' + mood, co0)
        if GLS_K > 0:
            bake_to('gls_' + mood, 'GLOSSY', {'DIRECT', 'INDIRECT', 'COLOR'}, q['spp_v'])
            _smooth_islands(me, 'gls_' + mood, co0)
    me.vertices.foreach_set('co', co0.astype(np.float32).ravel())
    me.update()


# ================================================================================================
# export
# ================================================================================================
class Bin:
    def __init__(self):
        self.parts = []
        self.n = 0

    def add(self, arr):
        b = np.ascontiguousarray(arr).tobytes()
        pad = (-len(b)) % 4
        off = self.n
        self.parts.append(b + b'\0' * pad)
        self.n += len(b) + pad
        return off

    def bytes(self):
        return b''.join(self.parts)


def _tri_loops(ob):
    me = ob.data
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, np.int32)
    me.loop_triangles.foreach_get('loops', tris)
    return me, tris


def _loop_pos(me):
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get('vertex_index', lv)
    p = co[lv]
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)  # Blender -> web


def _dedupe(cols, tris):
    """cols: (nloops, k) per-loop attributes -> unique vertices + index buffer over tris."""
    key = np.ascontiguousarray(cols).view(np.dtype((np.void, cols.dtype.itemsize * cols.shape[1]))).ravel()
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    return first, inv[tris]


def _quant(p):
    mn, mx = p.min(0), p.max(0)
    q = np.round((p - mn) / np.maximum(mx - mn, 1e-6) * 65535).astype(np.uint16)
    return q, mn.tolist(), mx.tolist()


def _idx(B, idx):
    t = np.uint16 if idx.max() < 65535 else np.uint32
    return dict(off=B.add(idx.astype(t)), count=int(len(idx)), type='u16' if t == np.uint16 else 'u32')


def export(moods, amb):
    sc = bpy.context.scene
    B = Bin()
    meshes = []
    for ob in sc.objects:
        if ob.type != 'MESH':
            continue
        k = ob.get('kind')
        if k == 'atlas':
            me, tris = _tri_loops(ob)
            p = _loop_pos(me)
            uv = np.empty(len(me.loops) * 2, np.float32)
            me.uv_layers['LM'].data.foreach_get('uv', uv)
            uv = uv.reshape(-1, 2)
            uvq = np.round(np.clip(uv, 0, 1) * 65535).astype(np.uint16)
            pq, mn, mx = _quant(p)
            attrs = np.concatenate([pq, uvq], 1)
            first, idx = _dedupe(attrs, tris)
            meshes.append(dict(name=ob.name, kind='atlas', atlas=ob['atlas'], grp=ob.get('grp', 'base'),
                               verts=int(len(first)), pos=dict(off=B.add(pq[first]), min=mn, max=mx),
                               uv=dict(off=B.add(uvq[first])), idx=_idx(B, idx)))
    # vegetation
    veg = bpy.context.scene.objects.get('VEG')
    if veg is not None:
        me, tris = _tri_loops(veg)
        p = _loop_pos(me)
        pq, mn, mx = _quant(p)
        nl = len(me.loops)

        def corner(name):
            a = me.color_attributes.get(name)
            arr = np.empty(nl * 4, np.float32)
            a.data.foreach_get('color', arr)
            return arr.reshape(-1, 4)[:, :3]

        def point_attr(name):
            a = me.attributes.get(name)
            if a is None:
                return np.zeros(nl, np.float32)
            v = np.empty(len(a.data), np.float32)
            a.data.foreach_get('value', v)
            if a.domain == 'POINT':
                lv = np.empty(nl, np.int32)
                me.loops.foreach_get('vertex_index', lv)
                return v[lv]
            if a.domain == 'CORNER':
                return v
            if a.domain == 'FACE':
                ls = np.empty(len(me.polygons), np.int64)
                lt = np.empty(len(me.polygons), np.int64)
                me.polygons.foreach_get('loop_start', ls)
                me.polygons.foreach_get('loop_total', lt)
                pl = np.empty(nl, np.int64)
                pl[np.repeat(ls - np.concatenate([[0], np.cumsum(lt)[:-1]]), lt) + np.arange(nl)] = \
                    np.repeat(np.arange(len(me.polygons)), lt)
                return v[pl]
            return np.zeros(nl, np.float32)
        alb = np.clip(corner('alb'), 0, 1)
        alb8 = np.round(np.power(alb, 1 / 2.2) * 255).astype(np.uint8)
        irr8 = []
        for mood in moods:
            irr = np.clip(corner('irr_' + mood), 0, None)
            if GLS_K > 0 and me.color_attributes.get('gls_' + mood) is not None:
                irr = irr + GLS_K * np.clip(corner('gls_' + mood), 0, None) / np.maximum(alb, 0.04)
            irr8.append(np.round(np.log2(1 + np.clip(irr / 8.0, 0, 1) * VEG_K) / np.log2(1 + VEG_K) * 255)
                        .astype(np.uint8))
        wind8 = np.round(np.clip(point_attr('wind'), 0, 1) * 255).astype(np.uint8)[:, None]
        tex8 = np.round(np.clip(point_attr('tex'), 0, 1) * 255).astype(np.uint8)[:, None]
        inn8 = np.round(np.clip(point_attr('inn'), 0, 1) * 255).astype(np.uint8)[:, None]
        uvq = np.zeros((nl, 2), np.uint16)
        if me.uv_layers.get('UVMap'):
            uv = np.empty(nl * 2, np.float32)
            me.uv_layers['UVMap'].data.foreach_get('uv', uv)
            uvq = np.round(np.clip(uv.reshape(-1, 2), 0, 1) * 65535).astype(np.uint16)
        rgb = np.concatenate([alb8] + irr8 + [wind8, tex8, inn8], 1)   # 3 + 3*moods + 3 bytes
        layout = ['alb3'] + ['irr3_' + x for x in moods] + ['wind', 'tex', 'inn']
        pad = (-rgb.shape[1]) % 4
        if pad:
            rgb = np.concatenate([rgb, np.zeros((nl, pad), np.uint8)], 1)
        key = np.concatenate([pq.view(np.uint8).reshape(nl, 6), rgb, uvq.view(np.uint8).reshape(nl, 4)], 1)
        # one mesh per visibility group (roof/ceil parts fade with the cutaway)
        gi = me.attributes.get('grp_i')
        pg = np.zeros(len(me.polygons), np.int32)
        if gi is not None and gi.domain == 'FACE':
            gi.data.foreach_get('value', pg)
        tp = np.empty(len(me.loop_triangles), np.int32)
        me.loop_triangles.foreach_get('polygon_index', tp)
        t3 = tris.reshape(-1, 3)
        for g, gname in enumerate(GRPS):
            tg = t3[pg[tp] == g].ravel()
            if not len(tg):
                continue
            used = np.unique(tg)
            remap = np.full(nl, -1, np.int64)
            remap[used] = np.arange(len(used))
            f0, idx = _dedupe(key[used], remap[tg])
            first = used[f0]
            meshes.append(dict(name='veg' if g == 0 else 'veg_' + gname, kind='veg', grp=gname, verts=int(len(first)),
                               pos=dict(off=B.add(pq[first]), min=mn, max=mx),
                               col=dict(off=B.add(rgb[first]), stride=int(rgb.shape[1]), layout=layout,
                                        enc='alb: sRGB u8; irr = 8*(2^(v/255*log2(1+K))-1)/K linear; wind,tex: v/255',
                                        irr_k=VEG_K),
                               uv=dict(off=B.add(uvq[first])), idx=_idx(B, idx)))
    tex = os.path.join(HERE, 'tex', 'hojas.png')
    if os.path.exists(tex):
        from PIL import Image
        os.makedirs(OUT, exist_ok=True)
        Image.open(tex).save(os.path.join(OUT, 'hojas.webp'), quality=90, method=6)
    # glass & caps
    for k in ('glass', 'cap'):
        objs = [o for o in sc.objects if o.type == 'MESH' and o.get('kind') == k]
        if not objs:
            continue
        for grp in ('base', 'roof', 'ceil'):
            og = [o for o in objs if o.get('grp', 'base') == grp]
            if not og:
                continue
            ps, ts, base = [], [], 0
            for o in og:
                me, tris = _tri_loops(o)
                p = _loop_pos(me)
                ps.append(p)
                ts.append(tris + base)
                base += len(p)
            p = np.concatenate(ps)
            tris = np.concatenate(ts)
            pq, mn, mx = _quant(p)
            first, idx = _dedupe(pq, tris)
            meshes.append(dict(name='%s_%s' % (k, grp), kind=k, grp=grp, verts=int(len(first)),
                               pos=dict(off=B.add(pq[first]), min=mn, max=mx), idx=_idx(B, idx)))
    os.makedirs(OUT, exist_ok=True)
    import gzip
    raw = B.bytes()
    with open(os.path.join(OUT, 'geo.bin'), 'wb') as f:
        f.write(raw)
    import base64
    # what the page downloads: gzip (about half the size), as base64 text because the page host serves
    # only web file types (.txt yes, .bin/.gz no); the viewer decodes *.txt binaries
    with open(os.path.join(OUT, 'geo.b64.txt'), 'wb') as f:
        f.write(base64.b64encode(gzip.compress(raw, 9, mtime=0)))
    glows = [dict(g, m=sorted(lamp_moods(g['m'], in_house_web(*g['p'])))) for g in lib.GLOWS]
    man = dict(version=1, bin='geo.b64.txt', moods=moods, meshes=meshes, glows=glows, notes=lib.NOTES,
               atlas_fmt=dict(v=2, K=LOG_K),
               atlases={a: dict(alb='%s-alb.webp' % a, irr={m: '%s-%s.webp' % (a, m) for m in moods}) for a in ATLASES},
               veg_tex=('hojas.webp' if os.path.exists(os.path.join(OUT, 'hojas.webp')) else None),
               pano={m: 'cielo-%s.webp' % m for m in moods},
               look={m: amb.LOOK.get(m, {}) for m in moods} if hasattr(amb, 'LOOK') else {})
    with open(os.path.join(OUT, 'geo.json'), 'w') as f:
        json.dump(man, f, separators=(',', ':'))
    log('export: geo.bin %.2f MB, %d meshes' % (B.n / 1e6, len(meshes)),
        [(m['name'], m['verts'], m['idx']['count'] // 3) for m in meshes])


# ================================================================================================
# walk grid: floor height per 10 cm cell + clearance, for the first-person walk in the web
# ================================================================================================
WALK_H0, WALK_HS = -2.0, 0.025          # u8 v -> height = H0 + v*HS ; 255 = no floor / blocked


def walkgrid(cell=0.1, clear=0.22):
    from mathutils import Vector
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    obs = [o for o in sc.objects if o.type == 'MESH']
    xs, ys = [], []
    for o in obs:
        if o.get('kind') == 'atlas':
            for c in o.bound_box:
                w = o.matrix_world @ Vector(c)
                xs.append(w.x)
                ys.append(w.y)
    if not xs:
        log('walk: no atlas meshes')
        return None
    # walkable area: our plot and the street in front (web x -16..16, z -10..32 -> Blender Y = -z)
    x0, x1 = max(min(xs), -16.0), min(max(xs), 16.0)
    y0, y1 = max(min(ys), -32.0), min(max(ys), 10.0)
    nx, ny = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1

    def show(pred):
        for o in obs:
            o.hide_viewport = not pred(o)
        vl.update()
    # pass 1: floor height (no roofs, ceilings, vegetation canopies, glass, caps)
    show(lambda o: o.get('kind') == 'atlas' and o.get('grp', 'base') == 'base')
    dg = bpy.context.evaluated_depsgraph_get()
    down = Vector((0, 0, -1))
    H = np.full((ny, nx), np.nan, np.float32)
    for j in range(ny):
        Y = y0 + (j + .5) * cell
        for i in range(nx):
            X = x0 + (i + .5) * cell
            ok, loc, nrm, *_ = sc.ray_cast(dg, Vector((X, Y, 12.0)), down, distance=20.0)
            if ok and nrm.z > 0.6:
                H[j, i] = loc.z
    # pass 2: clearance around the body (walls, furniture sides, trunks, railings, glass)
    show(lambda o: o.get('kind') in ('atlas', 'veg', 'glass') and o.get('grp', 'base') == 'base')
    dg = bpy.context.evaluated_depsgraph_get()
    dirs = [Vector((math.cos(a), math.sin(a), 0)) for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
    blocked = np.zeros((ny, nx), bool)
    for j in range(ny):
        Y = y0 + (j + .5) * cell
        for i in range(nx):
            h = H[j, i]
            if not np.isfinite(h):
                continue
            X = x0 + (i + .5) * cell
            for dz in (0.35, 0.95, 1.55):
                o = Vector((X, Y, h + dz))
                if any(sc.ray_cast(dg, o, d, distance=clear)[0] for d in dirs):
                    blocked[j, i] = True
                    break
    for o in obs:
        o.hide_viewport = False
    vl.update()
    v = np.where(np.isfinite(H) & ~blocked, np.round((np.nan_to_num(H) - WALK_H0) / WALK_HS), 255)
    v = np.clip(v, 0, 255).astype(np.uint8)
    # Blender Y -> web z = -Y : row k of the web grid is z = z0 + (k+.5)*cell with z0 = -y1
    g = v[::-1].copy()
    os.makedirs(OUT, exist_ok=True)
    import base64
    with open(os.path.join(OUT, 'walk.b64.txt'), 'wb') as f:     # base64: see export()
        f.write(base64.b64encode(g.tobytes()))
    meta = dict(file='walk.b64.txt', x0=round(x0, 4), z0=round(-(y0 + ny * cell), 4), cell=cell, nx=nx, nz=ny,
                h0=WALK_H0, hs=WALK_HS)
    mp = os.path.join(OUT, 'geo.json')
    if os.path.exists(mp):
        man = json.load(open(mp))
        man['walk'] = meta
        json.dump(man, open(mp, 'w'), separators=(',', ':'))
    log('walk grid %dx%d, walkable %.1f%%' % (nx, ny, 100 * np.mean(v < 255)))
    return meta


# ================================================================================================
# composite (numpy): final = tonemap(exposure * (albedo * light + emission))
# ================================================================================================
ACES_IN = np.array([[0.59719, 0.07600, 0.02840], [0.35458, 0.90834, 0.13383], [0.04823, 0.01566, 0.83777]],
                   np.float32)
ACES_OUT = np.array([[1.60475, -0.10208, -0.00327], [-0.53108, 1.10813, -0.07276], [-0.07367, -0.00605, 1.07602]],
                    np.float32)


def aces(c, exposure=1.0):
    """Exactly three.js r147 ACESFilmicToneMapping (so realtime parts match the bake)."""
    c = c * (exposure / 0.6)
    c = c @ ACES_IN
    a = c * (c + 0.0245786) - 0.000090537
    b = c * (0.983729 * c + 0.4329510) + 0.238081
    c = a / b
    c = c @ ACES_OUT
    return np.clip(c, 0, 1)


def to_srgb8(c):
    c = np.clip(c, 0, 1)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.round(s * 255).astype(np.uint8)


def composite(moods, amb, q):
    """Web textures (format v2):
       <atlas>-alb.webp          albedo, sRGB 8 bit, res_a (shared by all moods)
       <atlas>-<mood>.webp       light (irradiance + emission/albedo), log-encoded HDR, res_l
       look[mood].irs[atlas]     scale s of the log curve: L = s*(2^(v*log2(1+K))-1)/K
       look[mood].exp[atlas]     exposure in stops (auto for AUTO_EXP atlases)
    The page does albedo*light*exposure -> ACES -> grade -> sRGB per pixel, so exposure can change at runtime.
    *-m.webp are half-resolution versions for phones."""
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    look = getattr(amb, 'LOOK', {})
    used, scales, wbs = {}, {}, {}
    wq = q.get('webp', 86)

    def save(arr8, name):
        img = Image.fromarray(arr8[::-1])  # numpy rows bottom-up -> image top-down
        img.save(os.path.join(OUT, name + '.webp'), quality=wq, method=6)
        h = arr8.shape[0] // 2
        img.resize((h, h), Image.LANCZOS).save(os.path.join(OUT, name + '-m.webp'), quality=wq, method=6)

    rng = np.random.default_rng(7)
    for atlas in ATLASES:
        pa = os.path.join(CACHE, 'alb_%s.npy' % atlas)
        if not os.path.exists(pa):
            continue
        alb = np.clip(np.load(pa).astype(np.float32), 0, 1)
        save(to_srgb8(alb), '%s-alb' % atlas)
        valid_a = alb.sum(-1) > 0.003
        for mood in moods:
            irr = np.clip(np.load(os.path.join(CACHE, 'irr_%s_%s.npy' % (atlas, mood))).astype(np.float32), 0, None)
            nl = irr.shape[0]
            alb_l = _resize(alb, nl)
            valid = _resize(valid_a[..., None].astype(np.float32), nl)[..., 0] > 0.25
            pg = os.path.join(CACHE, 'gls_%s_%s.npy' % (atlas, mood))
            if GLS_K > 0 and os.path.exists(pg):
                irr = irr + GLS_K * np.clip(np.load(pg).astype(np.float32), 0, None) / np.maximum(alb_l, 0.04)
            pe = os.path.join(CACHE, 'emi_%s_%s.npy' % (atlas, mood))
            emis = np.zeros(irr.shape[:2], bool)
            if os.path.exists(pe):
                emi = np.clip(np.load(pe).astype(np.float32), 0, None)
                e = emi / np.maximum(alb, 0.05)                 # emission folded into the light map
                k = e.shape[0] // nl
                if k > 1:
                    e = e.reshape(nl, k, nl, k, 3).max((1, 3))   # max-pool inside the light texel
                irr = irr + e
                emis = e.max(-1) > 1e-3
            # --- white balance (applied in the page): light on bright, non-emissive surfaces -> neutral, partly ---
            kwb = WB_K.get(atlas, {}).get(mood, 0.0)
            ref = valid & ~emis & (alb_l.min(-1) > 0.3)
            wb = [1.0, 1.0, 1.0]
            if kwb and ref.sum() > 100:
                c = irr[ref].astype(np.float64).sum(0)
                c = c / max(c[1], 1e-12)
                w = np.clip(np.maximum(c, 1e-6) ** -kwb, 0.6, 1.6)
                w = w / (w * np.array([0.2126, 0.7152, 0.0722])).sum()
                wb = [round(float(x), 3) for x in w]
            wbs.setdefault(mood, {})[atlas] = wb
            # --- exposure (auto: percentile of lit, non-emissive surfaces -> KEY) ---
            L = look.get(mood, {})
            ev = float(L.get('exp', {}).get(atlas, 0.0))
            if atlas in AUTO_EXP:
                y = ((alb_l * irr) * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1)
                m = valid & ~emis & (y > 1e-7)
                if m.any():
                    la = max(float(np.percentile(y[m], AUTO_P)), 1e-6)
                    ev = float(np.clip(math.log2(KEY[atlas] / la), -6, 9)) + float(L.get('exp_off', {}).get(atlas, 0.0))
            used.setdefault(mood, {})[atlas] = round(ev, 3)
            # --- log encoding ---
            mx = irr.max(-1)
            ms = valid & ~emis
            sc = 4.0 * float(np.percentile(mx[ms], 99.5)) if ms.any() else float(mx.max() or 1)
            sc = max(sc, 1e-4)                                   # 2 stops of headroom; lamps clip (they are white)
            scales.setdefault(mood, {})[atlas] = sc
            v = np.log2(1 + np.clip(irr / sc, 0, 1) * LOG_K) / math.log2(1 + LOG_K)
            v8 = np.clip(np.round(v * 255 + rng.uniform(-.5, .5, v.shape)), 0, 255).astype(np.uint8)
            save(v8, '%s-%s' % (atlas, mood))
            log('comp', atlas, mood, 'EV %.2f' % ev, 'scale %.4g' % sc, 'wb', wb)
    # manifest: atlas files, scales and exposures (the realtime parts use the same exposures)
    mp = os.path.join(OUT, 'geo.json')
    if os.path.exists(mp):
        man = json.load(open(mp))
        man['atlas_fmt'] = dict(v=2, K=LOG_K)
        man['atlases'] = {a: dict(alb='%s-alb.webp' % a, irr={m: '%s-%s.webp' % (a, m) for m in moods})
                          for a in ATLASES if os.path.exists(os.path.join(CACHE, 'alb_%s.npy' % a))}
        for mood in moods:
            lk = man.setdefault('look', {}).setdefault(mood, {})
            lk.setdefault('exp', {}).update(used.get(mood, {}))
            lk['irs'] = scales.get(mood, {})
            lk['wb'] = wbs.get(mood, {})
        json.dump(man, open(mp, 'w'), separators=(',', ':'))


def _upsample(a, n):
    h = a.shape[0]
    if h == n:
        return a
    from PIL import Image
    ch = [np.asarray(Image.fromarray(a[..., i].astype(np.float32), mode='F').resize((n, n), Image.BILINEAR))
          for i in range(a.shape[2])]
    return np.stack(ch, -1)


# ================================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--q', default='preview')
    ap.add_argument('--steps', default='build,bake,veg,export,walk,comp,pano')
    ap.add_argument('--moods', default='dia,tarde,noche')
    ap.add_argument('--modules', default=','.join(MODULES))
    args = ap.parse_args([a for a in sys.argv[1:] if a != '--'])
    q = dict(Q[args.q])
    q['webp'] = 86 if args.q == 'final' else 80
    if os.environ.get('PANO_SPP'):          # the sky panorama is denoised: 64 spp is plenty at 4096x2048
        q['spp_p'] = int(os.environ['PANO_SPP'])
    moods = args.moods.split(',')
    steps = args.steps.split(',')
    os.makedirs(CACHE, exist_ok=True)
    blend = os.path.join(CACHE, 'scene_%s.blend' % args.q)
    amb = None
    if 'build' in steps:
        build_scene(args.modules.split(','))
        prepare()
        if os.environ.get('PORTALS', '0') == '1':   # measured: no noise gain with the light tree, -3% light
            add_portals()
        bpy.context.scene['ll_glows'] = json.dumps(lib.GLOWS)      # so later steps can run from the .blend
        bpy.context.scene['ll_notes'] = json.dumps(lib.NOTES)
        bpy.ops.wm.save_as_mainfile(filepath=blend)
        log('saved', blend)
    else:
        bpy.ops.wm.open_mainfile(filepath=blend)
        sc = bpy.context.scene
        if 'll_glows' in sc and not lib.GLOWS:
            lib.GLOWS[:] = json.loads(sc['ll_glows'])
        if 'll_notes' in sc and not lib.NOTES:
            lib.NOTES.update(json.loads(sc['ll_notes']))
    amb = importlib.import_module(AMB)
    if 'bake' in steps:
        bake_atlases(q, moods, amb)
    if 'veg' in steps:
        bake_veg(q, moods, amb)
        bpy.ops.wm.save_as_mainfile(filepath=blend)
    if 'export' in steps:
        export(moods, amb)
    if 'walk' in steps:
        walkgrid()
    if 'comp' in steps:
        composite(moods, amb, q)
    if 'pano' in steps and hasattr(amb, 'panorama'):
        for mood in moods:
            amb.panorama(mood, os.path.join(OUT, 'cielo-%s.webp' % mood), q)
            log('pano', mood)
    log('done')


if __name__ == '__main__':
    main()
