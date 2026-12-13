"""Quick path-traced previews of the scene (what the bake will roughly look like).

  PY=/tmp/claude-0/s/200574996147/scratchpad/bpyenv/bin/python
  $PY -I build/preview.py --modules m_casa,m_jardin --cams aerea,porche --out /tmp/x --spp 24
  $PY -I build/preview.py --modules m_casa --cam "1.5,1.6,4.6:-1.4,1.2,2.0:20" --out /tmp/x   # custom x,y,z:tx,ty,tz:lens_mm
  options: --mood dia|tarde|noche  --res 960x600  --cut (hide roof + ceilings, cutaway)  --exp 0 (extra stops)

Writes <out>/<cam>_<mood>.png (tone mapped exactly like the final atlases: ACES + LOOK exposure).
"""
import sys, os, time, argparse, importlib, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy  # noqa
import lib  # noqa
from bake import aces, to_srgb8, AMB  # noqa

CAMS = {
    # name: (camera web xyz, target web xyz, lens mm)
    'aerea': ((21, 20, 30), (0, 0, 6.5), 30),
    'aerea_n': ((-22, 21, -19), (0, 0, 4), 30),
    'calle': ((-11, 8.5, 31.5), (-1.8, 1.4, 21.6), 26),
    'entrada': ((3.6, 2.95, 19.2), (1.0, 0.6, 9.0), 18),       # photo 03/33: from the gate down the steps
    'jardin': ((3.6, 1.6, 15.2), (-2.0, 1.0, 4.5), 18),        # photo 13: lawn towards the porch arches
    'jardin_alto': ((-2.6, 10, 25.5), (-0.6, 0.4, 11.6), 24),
    'porche': ((-0.5, 4.3, 13.6), (-1.8, 1.1, 3.8), 24),
    'porche_in': ((2.2, 1.55, 4.7), (-1.4, 1.1, 2.0), 16),     # photo 14/10: porch towards the entrance door
    'porche_mesa': ((-3.1, 1.5, 5.0), (-1.5, 0.8, 3.0), 16),   # photo 16/19: dining table under the arch
    'mimbre': ((3.2, 1.5, 4.8), (1.8, 0.7, 0.0), 16),          # photo 34: wicker corner
    'salon': ((0.0, 1.55, 1.6), (-2.6, 1.15, -2.4), 16),       # photo 15/27: kitchen + sofa wall
    'salon2': ((-3.1, 1.55, -3.1), (0.0, 1.1, 1.6), 16),       # photo 07/30: back towards the door
    'pasillo': ((-1.9, 1.55, -2.9), (-1.6, 1.2, -6.2), 18),    # photo 08
    'bano': ((-0.4, 1.55, -5.1), (-1.4, 1.0, -6.3), 14),       # photo 06
    'dormitorio': ((3.25, 1.55, -1.95), (1.4, 0.8, -6.0), 15),  # photo 04/29
    'cutaway': ((7, 17.5, 10.5), (0, 0, -2.2), 28),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modules', default='m_casa,m_salon,m_estancias,m_jardin,m_entorno,m_plantas')
    ap.add_argument('--cams', default='aerea')
    ap.add_argument('--cam', default=None)
    ap.add_argument('--mood', default='dia')
    ap.add_argument('--out', default='/tmp/ll3d-prev')
    ap.add_argument('--spp', type=int, default=24)
    ap.add_argument('--res', default='960x600')
    ap.add_argument('--cut', action='store_true')
    ap.add_argument('--exp', type=float, default=0.0)
    ap.add_argument('--atlas_exp', default=None, help="force exposure atlas: ext|int (default: int if camera indoors)")
    a = ap.parse_args([x for x in sys.argv[1:] if x != '--'])
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    lib.reset_scene()
    for name in a.modules.split(',') + [AMB]:
        if not name or not os.path.exists(os.path.join(HERE, name + '.py')):
            print('skip', name)
            continue
        m = importlib.import_module(name)
        if hasattr(m, 'build'):
            m.build()
    amb = importlib.import_module(AMB)
    amb.setup(a.mood)
    sc = bpy.context.scene
    for ob in sc.objects:
        if ob.type == 'LIGHT' and 'moods' in ob:
            ob.hide_render = a.mood not in ob['moods'].split(',')
        if ob.get('kind') in ('glass', 'cap'):
            ob.hide_render = True
        if a.cut and ob.get('grp') in ('roof', 'ceil'):
            ob.hide_render = True
    for m in bpy.data.materials:
        if m.node_tree and m.node_tree.nodes.get('mood_emit'):
            m.node_tree.nodes['mood_emit'].outputs[0].default_value = \
                1.0 if a.mood in m.get('emit_moods', '').split(',') else 0.0
    print('built in %.1fs, %d objects' % (time.time() - t0, len(sc.objects)), flush=True)
    tri = {}
    for ob in sc.objects:
        if ob.type == 'MESH':
            ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
            n = sum(len(p.vertices) - 2 for p in ev.data.polygons)
            k = ob.get('kind', 'bake')
            tri[k] = tri.get(k, 0) + n
    print('triangles by kind:', tri, flush=True)
    if a.cams == 'none' and not a.cam:
        return
    cams = {}
    if a.cam:
        p, t, l = a.cam.split(':')
        cams['custom'] = (tuple(map(float, p.split(','))), tuple(map(float, t.split(','))), float(l))
    else:
        for c in a.cams.split(','):
            cams[c] = CAMS[c]
    w, h = map(int, a.res.split('x'))
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.cycles.samples = a.spp
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = 'Standard'
    sc.render.image_settings.file_format = 'OPEN_EXR'
    sc.render.image_settings.color_depth = '32'
    look = getattr(amb, 'LOOK', {}).get(a.mood, {})
    indoor = {'salon', 'salon2', 'pasillo', 'bano', 'dormitorio'}
    from PIL import Image
    for name, (p, t, lens) in cams.items():
        cd = bpy.data.cameras.new('pc')
        cd.lens = lens
        cd.clip_end = 5000
        co = bpy.data.objects.new('pc', cd)
        sc.collection.objects.link(co)
        co.location = lib.V(*p)
        co.rotation_euler = (lib.V(*t) - co.location).to_track_quat('-Z', 'Y').to_euler()
        sc.camera = co
        path = os.path.join(a.out, '_tmp.exr')
        sc.render.filepath = path
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(path)
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        c = px.reshape(h, w, 4)[::-1, :, :3]
        atlas = a.atlas_exp or ('int' if name in indoor else 'ext')
        ex = 2 ** (look.get('exp', {}).get(atlas, 0.0) + a.exp)
        c = aces(c * np.array(look.get('tint', [1, 1, 1]), np.float32), ex)
        out = os.path.join(a.out, '%s_%s.png' % (name, a.mood))
        Image.fromarray(to_srgb8(c)).save(out)
        print('wrote', out, '%.1fs' % (time.time() - t1), flush=True)
        bpy.data.objects.remove(co)


if __name__ == '__main__':
    main()
