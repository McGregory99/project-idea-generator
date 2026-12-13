"""Moods (PLACEHOLDER - the ambient module agent replaces this).
API used by bake.py:
  build()            create sun/moon lamp + world (called once during the scene build)
  setup(mood)        configure world + sun for 'dia' | 'tarde' | 'noche'
  LOOK[mood]         {'exp': {'ext': stops, 'int': stops}, 'tint': [r,g,b], 'sat': 1.0,
                      'fog': '#hex', 'haze': [near, far], 'sun': [x,y,z] web dir to sun}
  panorama(mood, path_webp, q)   render the sky/distant-landscape panorama (equirect)
"""
import bpy, math
from mathutils import Vector
import lib

MOODS = ('dia', 'tarde', 'noche')
SUN = {'dia': (2.6, 0.85, 4.0, '#fff3e0'), 'tarde': (-1.2, 0.12, 2.5, '#ffb070'), 'noche': (-0.66, 0.6, 0.06, '#9fb7ff')}
LOOK = {
    'dia': {'exp': {'ext': -2.2, 'int': 0.0}, 'tint': [1, 1, 1], 'sat': 1.0, 'fog': '#c4d3dc'},
    'tarde': {'exp': {'ext': -1.6, 'int': 0.0}, 'tint': [1, 0.95, 0.9], 'sat': 1.05, 'fog': '#e0b49a'},
    'noche': {'exp': {'ext': 2.5, 'int': -0.5}, 'tint': [1, 1, 1], 'sat': 1.0, 'fog': '#1c2738'},
}


def _dir(a, e):
    return Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))  # blender (x, -z_web, y)


def build():
    sc = bpy.context.scene
    w = bpy.data.worlds.new('mundo')
    sc.world = w
    nt = w.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new('ShaderNodeOutputWorld')
    bg = nt.nodes.new('ShaderNodeBackground')
    bg.name = 'bg'
    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.name = 'sky'
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = False
    nt.links.new(sky.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    ld = bpy.data.lights.new('sol', 'SUN')
    ld.angle = math.radians(0.6)
    ob = bpy.data.objects.new('sol', ld)
    lib.link(ob, 'Luces')


def setup(mood):
    a, e, s, c = SUN[mood]
    sc = bpy.context.scene
    ob = sc.objects['sol']
    d = _dir(a, e)
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    ob.data.energy = s
    ob.data.color = lib.col(c)[:3]
    sky = sc.world.node_tree.nodes['sky']
    bg = sc.world.node_tree.nodes['bg']
    sky.sun_elevation = max(e, 0.02)
    sky.sun_rotation = math.atan2(d.x, d.y)
    bg.inputs[1].default_value = {'dia': 0.3, 'tarde': 0.25, 'noche': 0.004}[mood]
