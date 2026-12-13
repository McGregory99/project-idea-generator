"""m_ambiente - moods for the La Laguna villa (prefix amb_). Follows build/DISENO.md.

API used by bake.py / preview.py:
  build()            create the world (sky) + the sun/moon lamp 'amb_sol' (called once in the scene build)
  setup(mood)        configure world + sun for 'dia' | 'tarde' | 'noche' (works on a re-opened .blend too:
                     everything is found by name)
  LOOK[mood]         {'exp': {'ext': stops, 'int': stops}, 'exp_off': {'int': stops}, 'tint': [r,g,b],
                      'sat': s, 'fog': '#hex', 'haze': [start_m, end_m], 'sun': [x,y,z], 'amb': '#hex'}
  panorama(mood, path_webp, q)   render the equirectangular sky + distant landscape (q['pano'], q['spp_p'])

Moods
  dia    clear Tenerife day, sun from the SW (az 222, el 50) so the 'aerea' camera (SE) sees the south
         arches lit with crisp modelling shadows and the east arcade in soft shade; Hillaire
         multiple-scattering sky (600 m), sun lamp angle 0.53 deg.
  tarde  golden hour, sun low in the SSW (az 203, el 10.5 - the azimuth that still reaches the porch
         facade over the garden walls), warm raking light, long shadows; the low sky is warmed towards
         the sun (WARM); interior lamps tagged 'tarde' are switched on by the lamps' own 'moods' tags.
  noche  moon (sun lamp #9fb7ff, 0.07 W/m2) high in the SSW, deep-blue gradient sky with a faint warm
         light-pollution glow at the horizon; every artificial light of the other modules is on.
  LOOK exposures were calibrated with preview.py: sunlit white ~85-88 % (no clipping) by day; 'int'
  values are what preview.py uses (the bake computes interiors automatically: KEY + exp_off).
  fog = colour of the panorama just below the horizon (distant land, mixed with the horizon sky),
  measured by panorama() (PANO_STATS) and copied here; haze ends at the 3D context edge (~205 m).

Panorama (sky + distant landscape, built and deleted inside panorama(), ~1.6 M temporary triangles):
  rolling plateau of La Laguna (Vega Lagunera fields NW, town all around, conurbation towards Santa
  Cruz in the SE) with ~9000 white/pastel houses (boxes, some tile roofs and roof clutter, windows that
  light up at night) and trees beyond the 3D context, Anaga ridges in the NE, the Dorsal ridge rising
  to the SW with Mount Teide (snow cap) ~25 km away, the sea horizon in the north (earth curvature).
  Aerial perspective: every distant surface fades to the sky colour of its own view direction.
  The ground under the 3D context (web |x| < 200, |z - 10| < 205) is painted flat in the fog colour,
  so the web-fogged edge of the context melts into the panorama from any camera height.
  Camera-only extras: sun / moon disc + halo, stars, a cloud deck (scattered cumulus by day, stretched
  pink-lit streaks at golden hour).
  Web mapping (index.html eq()): u = atan2(z, x)/2pi + .5 (u .25 = north, .5 = east), v = asin(y)/pi + .5,
  NOTES['pano_yaw'] = 0.
"""
import bpy
import math
import os
import time
import numpy as np
from mathutils import Vector, Euler
import lib

MOODS = ('dia', 'tarde', 'noche')
ALT = 550.0              # garden level above the sea (m)
PANO_CAM = (0.0, 25.0, 5.0)

# sun / moon: compass azimuth (deg, 0 = web north = -z, 90 = east = +x), elevation (deg),
# colour, strength (W/m2, Blender sun units), angular diameter (deg)
SUN = {
    'dia': dict(az=222.0, el=50.0, col='#fff3e3', E=8.0, ang=0.53),
    'tarde': dict(az=203.0, el=10.5, col='#ffaa5e', E=7.5, ang=0.55),
    'noche': dict(az=200.0, el=52.0, col='#9fb7ff', E=0.07, ang=0.55),
}
# sky: multiple scattering model (Hillaire) for day / golden hour, hand-made gradient at night.
# k = world strength (the model is in arbitrary physical-ish units: horizon ~16, zenith ~2-5).
SKY = {
    'dia': dict(k=0.1375, air=1.0, aer=0.9, ozone=1.0, alt=600.0),
    'tarde': dict(k=0.25, air=1.0, aer=1.4, ozone=1.0, alt=600.0),
    'noche': dict(k=1.0),
}
# night sky (linear radiance): (sin(elevation), colour) - light pollution makes the horizon lighter/warmer
NIGHT = [(-0.30, (0.0010, 0.0011, 0.0016)), (-0.02, (0.0030, 0.0032, 0.0042)), (0.0, (0.0105, 0.0105, 0.0135)),
         (0.06, (0.0068, 0.0080, 0.0140)), (0.25, (0.0030, 0.0046, 0.0105)), (1.0, (0.0012, 0.0022, 0.0062))]

LOOK = {
    'dia': {'exp': {'ext': -0.62, 'int': 7.0}, 'exp_off': {'ext': 0.0, 'int': 0.4}, 'tint': [1.0, 1.0, 1.0],
            'sat': 1.0, 'fog': '#d0d1cf', 'haze': [150, 205], 'sun': [0.0, 0.0, 0.0], 'amb': '#8eb0d2'},
    'tarde': {'exp': {'ext': -0.42, 'int': 2.0}, 'exp_off': {'ext': 0.0, 'int': 0.4}, 'tint': [1.03, 0.99, 0.94],
              'sat': 1.0, 'fog': '#d5c3b2', 'haze': [145, 205], 'sun': [0.0, 0.0, 0.0], 'amb': '#a3b9d1'},
    'noche': {'exp': {'ext': 2.9, 'int': 0.7}, 'exp_off': {'ext': 0.0, 'int': 0.3}, 'tint': [0.97, 0.985, 1.05],
              'sat': 1.0, 'fog': '#484352', 'haze': [140, 205], 'sun': [0.0, 0.0, 0.0], 'amb': '#0e1b3d'},
}


def sun_dir_web(mood):
    s = SUN[mood]
    a, e = math.radians(s['az']), math.radians(s['el'])
    return (math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e))


for _m in MOODS:
    LOOK[_m]['sun'] = [round(v, 4) for v in sun_dir_web(_m)]


# ================================================================================================
# world + sun
# ================================================================================================
def _ramp(nt, stops):
    nd = nt.nodes.new('ShaderNodeValToRGB')
    cr = nd.color_ramp
    cr.interpolation = 'LINEAR'
    while len(cr.elements) > 1:
        cr.elements.remove(cr.elements[-1])
    cr.elements[0].position = 0.0
    lo, hi = stops[0][0], stops[-1][0]
    cr.elements[0].color = tuple(stops[0][1]) + (1.0,)
    for p, c in stops[1:]:
        e = cr.elements.new((p - lo) / (hi - lo))
        e.color = tuple(c) + (1.0,)
    return nd, lo, hi


def _night_color(nt, zsock):
    """night gradient colour from sin(elevation) socket -> colour socket."""
    nd, lo, hi = _ramp(nt, NIGHT)
    mp = nt.nodes.new('ShaderNodeMapRange')
    mp.inputs['From Min'].default_value = lo
    mp.inputs['From Max'].default_value = hi
    nt.links.new(zsock, mp.inputs['Value'])
    nt.links.new(mp.outputs['Result'], nd.inputs['Fac'])
    return nd.outputs['Color']


# golden hour: low sky warmed towards the sun (dust / aerosols) - multiplier colour and strength per mood
WARM = {'dia': 0.0, 'tarde': 1.0, 'noche': 0.0}
WARM_COL = (1.22, 0.83, 0.56)


def _warm(nt, col, dvec, mood=None, named=False):
    """col * mix(1, WARM_COL, f), f = low-elevation band x sun side x WARM[mood]."""
    L = nt.nodes
    sz = L.new('ShaderNodeSeparateXYZ')
    nt.links.new(dvec, sz.inputs[0])
    fh = L.new('ShaderNodeMapRange')
    fh.interpolation_type = 'SMOOTHSTEP'
    nt.links.new(sz.outputs['Z'], fh.inputs['Value'])
    fh.inputs['From Min'].default_value, fh.inputs['From Max'].default_value = 0.0, 0.45
    fh.inputs['To Min'].default_value, fh.inputs['To Max'].default_value = 1.0, 0.0
    dt = L.new('ShaderNodeVectorMath')
    dt.operation = 'DOT_PRODUCT'
    nt.links.new(dvec, dt.inputs[0])
    g = L.new('ShaderNodeMapRange')
    nt.links.new(dt.outputs['Value'], g.inputs['Value'])
    g.inputs['From Min'].default_value, g.inputs['From Max'].default_value = -1.0, 1.0
    g.inputs['To Min'].default_value, g.inputs['To Max'].default_value = 0.3, 1.0
    f = L.new('ShaderNodeMath')
    f.operation = 'MULTIPLY'
    nt.links.new(fh.outputs['Result'], f.inputs[0])
    nt.links.new(g.outputs['Result'], f.inputs[1])
    k = L.new('ShaderNodeMath')
    k.operation = 'MULTIPLY'
    nt.links.new(f.outputs[0], k.inputs[0])
    mx = L.new('ShaderNodeMix')
    mx.data_type = 'RGBA'
    mx.blend_type = 'MULTIPLY'
    ins = [x for x in mx.inputs if x.enabled]
    nt.links.new(k.outputs[0], ins[0])
    nt.links.new(col, ins[1])
    ins[2].default_value = WARM_COL + (1.0,)
    if named:
        dt.name, k.name = 'amb_warm_dot', 'amb_warm_k'
    if mood is not None:
        dt.inputs[1].default_value = Vector(lib.V(*sun_dir_web(mood)))
        k.inputs[1].default_value = WARM[mood]
    made = [sz, fh, dt, g, f, k, mx]
    return [x for x in mx.outputs if x.enabled][0], made


def build():
    sc = bpy.context.scene
    w = bpy.data.worlds.get('amb_mundo') or bpy.data.worlds.new('amb_mundo')
    sc.world = w
    nt = w.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new('ShaderNodeOutputWorld')
    out.name = 'amb_out'
    bg = nt.nodes.new('ShaderNodeBackground')
    bg.name = 'amb_bg'
    sky = nt.nodes.new('ShaderNodeTexSky')
    sky.name = 'amb_sky'
    sky.sky_type = 'MULTIPLE_SCATTERING'
    sky.sun_disc = False
    tc = nt.nodes.new('ShaderNodeTexCoord')
    sep = nt.nodes.new('ShaderNodeSeparateXYZ')
    nt.links.new(tc.outputs['Generated'], sep.inputs[0])
    night = _night_color(nt, sep.outputs['Z'])
    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.name = 'amb_mix'
    ins = [s for s in mix.inputs if s.enabled]
    nt.links.new(sky.outputs['Color'], ins[1])
    nt.links.new(night, ins[2])
    wc, _ = _warm(nt, [s for s in mix.outputs if s.enabled][0], tc.outputs['Generated'], named=True)
    nt.links.new(wc, bg.inputs['Color'])
    nt.links.new(bg.outputs[0], out.inputs['Surface'])
    out.location = (400, 0)
    if 'amb_sol' not in bpy.data.objects:
        ld = bpy.data.lights.new('amb_sol', 'SUN')
        ob = bpy.data.objects.new('amb_sol', ld)
        lib.link(ob, 'Luces')
    lib.NOTES['pano_yaw'] = 0.0
    setup('dia')


def _sky_params(node, mood):
    s, k = SUN[mood], SKY[mood]
    node.sky_type = 'MULTIPLE_SCATTERING'
    node.sun_elevation = math.radians(max(s['el'], 0.5))
    node.sun_rotation = math.radians(s['az'])
    node.altitude = k.get('alt', 600.0)
    node.air_density = k.get('air', 1.0)
    node.aerosol_density = k.get('aer', 1.0)
    node.ozone_density = k.get('ozone', 1.0)


def setup(mood):
    if mood not in SUN:
        mood = 'dia'
    sc = bpy.context.scene
    w = bpy.data.worlds.get('amb_mundo')
    if w is None or 'amb_warm_k' not in w.node_tree.nodes:
        build()
        w = bpy.data.worlds['amb_mundo']
    sc.world = w
    nt = w.node_tree
    _sky_params(nt.nodes['amb_sky'], mood)
    nt.nodes['amb_sky'].sun_disc = False
    mix = nt.nodes['amb_mix']
    [s for s in mix.inputs if s.enabled][0].default_value = 1.0 if mood == 'noche' else 0.0
    nt.nodes['amb_bg'].inputs['Strength'].default_value = SKY[mood]['k']
    nt.nodes['amb_warm_dot'].inputs[1].default_value = Vector(lib.V(*sun_dir_web(mood)))
    nt.nodes['amb_warm_k'].inputs[1].default_value = WARM[mood]
    s = SUN[mood]
    ob = bpy.data.objects['amb_sol']
    d = Vector(lib.V(*sun_dir_web(mood)))
    ob.rotation_euler = d.to_track_quat('Z', 'Y').to_euler()
    ob.data.energy = s['E']
    ob.data.color = lib.col(s['col'])[:3]
    ob.data.angle = math.radians(s['ang'])
    ob.hide_render = False
    return mood


# ================================================================================================
# panorama: distant landscape
# ================================================================================================
class _Noise:
    """Value-noise fbm on numpy arrays (deterministic)."""

    def __init__(self, seed):
        r = np.random.default_rng(seed)
        self.p = r.permutation(4096).astype(np.int64)
        self.v = r.random(4096)

    def _h(self, i, j):
        p = self.p
        return self.v[p[(p[i & 4095] + j) & 4095]]

    def val(self, x, y):
        xi, yi = np.floor(x), np.floor(y)
        fx, fy = x - xi, y - yi
        xi, yi = xi.astype(np.int64), yi.astype(np.int64)
        ux, uy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        a, b = self._h(xi, yi), self._h(xi + 1, yi)
        c, d = self._h(xi, yi + 1), self._h(xi + 1, yi + 1)
        return (a + (b - a) * ux) * (1 - uy) + (c + (d - c) * ux) * uy

    def fbm(self, x, y, octaves=5, gain=0.5, lac=2.03):
        s, a, n = 0.0, 1.0, 0.0
        for o in range(octaves):
            s = s + a * self.val(x * lac ** o + 17.1 * o, y * lac ** o - 9.3 * o)
            n += a
            a *= gain
        return s / n

    def ridged(self, x, y, octaves=5, gain=0.55, lac=2.1):
        s, a, n = 0.0, 1.0, 0.0
        for o in range(octaves):
            v = 1.0 - np.abs(2.0 * self.val(x * lac ** o + 3.7 * o, y * lac ** o + 5.1 * o) - 1.0)
            s = s + a * v * v
            n += a
            a *= gain
        return s / n


def _sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _angd(a, b):
    """signed smallest difference of compass angles in degrees."""
    return (a - b + 180.0) % 360.0 - 180.0


def _bump(a, c, w):
    return np.exp(-(_angd(a, c) / w) ** 2)


R_EARTH = 6.371e6 * 7.0 / 6.0       # effective radius with standard refraction
TEIDE = dict(az=236.0, r=25500.0)  # summit 3715 m a.s.l.
VIEJO = dict(az=242.5, r=27000.0)  # Pico Viejo 3135 m
TEIDE_H = 3290.0                    # summit above the garden (slightly exaggerated, real 3165)


def _polar_xy(az, r):
    a = np.radians(az)
    return np.sin(a) * r, -np.cos(a) * r


def terrain_height(x, z, N):
    """height above the garden level (m) at web (x, z) - without earth curvature."""
    cx, cz = PANO_CAM[0], PANO_CAM[2]
    dx, dz = x - cx, z - cz
    r = np.hypot(dx, dz)
    az = np.degrees(np.arctan2(dx, -dz)) % 360.0
    # --- plateau: gently rolling vega
    h = 14.0 * (N.fbm(x / 900.0, z / 900.0, 4) - 0.5) + 4.0 * (N.fbm(x / 180.0, z / 180.0, 3) - 0.5)
    # --- coast: the land falls to the sea to the N / NW (Tejina, Bajamar) and to the SE (Santa Cruz).
    # Concave profile (steepest near the town) so the sea horizon is visible from the garden.
    wn = _bump(az, 350.0, 62.0)
    wse = _bump(az, 122.0, 30.0)
    rc_n = 7600.0 + 1600.0 * N.fbm(az / 25.0, 3.3, 3)
    rc_se = 7400.0 + 1200.0 * N.fbm(az / 20.0, 7.7, 3)
    tn = np.clip((r - 650.0) / (rc_n - 650.0), 0.0, None)
    tse = np.clip((r - 900.0) / (rc_se - 900.0), 0.0, None)
    fall_n = (ALT + 40.0) * tn ** 0.82 * (1.0 + 0.08 * (N.fbm(x / 1500.0, z / 1500.0, 3) - 0.5))
    fall_se = (ALT + 40.0) * tse ** 0.85
    h = h - wn * fall_n - wse * (1 - wn) * fall_se
    # --- Anaga massif (NE): jagged ridges 3..14 km, peaks ~ +500 m, then down into the sea
    wa = _sstep(-12.0, 20.0, np.where(az > 300.0, az - 360.0, az)) * (1.0 - _sstep(92.0, 115.0, az))
    prof = _sstep(2400.0, 6000.0, r) * (1.0 - _sstep(10500.0, 15000.0, r))
    rid = N.ridged(x / 2600.0, z / 2600.0, 6)
    anaga = (900.0 * rid ** 1.3 + 160.0 * N.fbm(x / 700.0, z / 700.0, 4)) * prof
    sea_back = (ALT + 80.0) * _sstep(13000.0, 17500.0, r)
    h = h + wa * (anaga - sea_back * (1 - wn))
    # --- Dorsal ridge towards Teide (SW): rises from +40 m at 2 km to ~+1750 m at 22 km
    a0 = math.radians(TEIDE['az'] - 11.0)
    ux, uz = math.sin(a0), -math.cos(a0)
    s = dx * ux + dz * uz                 # along the ridge
    l = -dx * uz + dz * ux                # across
    ridge = 1650.0 * _sstep(1500.0, 21000.0, s) ** 1.2
    width = 2400.0 + 0.2 * np.clip(s, 0, None)
    dor = ridge * np.exp(-(l / width) ** 2) * (0.82 + 0.25 * N.fbm(x / 1800.0, z / 1800.0, 5))
    dor = dor + 60.0 * (N.ridged(x / 900.0, z / 900.0, 4) - 0.4) * _sstep(3000.0, 9000.0, s) * np.exp(-(l / width) ** 2)
    h = np.maximum(h, h * 0.3 + dor * (s > 0))
    # --- Las Canadas plateau + Teide + Pico Viejo
    tx, tz = _polar_xy(TEIDE['az'], TEIDE['r'])
    vx, vz = _polar_xy(VIEJO['az'], VIEJO['r'])
    dt = np.hypot(dx - tx, dz - tz)
    dv = np.hypot(dx - vx, dz - vz)
    canadas = (1600.0 + 160 * (N.fbm(x / 2500.0, z / 2500.0, 4) - 0.5)) * (1 - _sstep(4800.0, 9500.0, dt) ** 1.5)
    h = np.maximum(h, canadas)
    gul = N.ridged(np.arctan2(dz - tz, dx - tx) * 11.0, dt / 500.0, 3)     # radial gullies / lava flows
    cone = TEIDE_H - 0.64 * dt - 1.1e-5 * dt * dt
    cone = cone - 55.0 * gul * _sstep(150.0, 2000.0, dt)
    cone = np.where(dt < 90.0, TEIDE_H - 12.0, cone)                        # summit crater rim
    viejo = 2620.0 - 0.45 * dv - 2.0e-5 * dv * dv
    viejo = np.where(dv < 420.0, 2620.0 - 80.0 * (1 - (dv / 420.0) ** 2), viejo)
    h = np.maximum(h, np.maximum(cone, viejo))
    return h


def _zone_weights(x, z, h, N):
    """vertex colour (forest, fields, rock, town) + snow in alpha... returns Nx4 float."""
    cx, cz = PANO_CAM[0], PANO_CAM[2]
    dx, dz = x - cx, z - cz
    r = np.hypot(dx, dz)
    az = np.degrees(np.arctan2(dx, -dz)) % 360.0
    hasl = h + ALT
    town = (1.0 - _sstep(1600.0, 3600.0, r)) * (0.55 + 0.45 * N.fbm(x / 500.0, z / 500.0, 3))
    town = town * (1.0 - 0.75 * _bump(az, 315.0, 38.0) * _sstep(700.0, 1500.0, r))         # Vega fields NW
    town = np.maximum(town, _bump(az, 128.0, 22.0) * (1 - _sstep(6500.0, 9000.0, r)) * (0.7 + 0.3 * N.fbm(x / 700.0, z / 700.0, 3)))
    town = np.maximum(town, _bump(az, 25.0, 25.0) * (1 - _sstep(5000.0, 7600.0, r)) * 0.55)  # Tegueste / coast villages
    town = town * (1.0 - _sstep(450.0, 900.0, h))
    forest = _sstep(250.0, 700.0, hasl) * (1.0 - _sstep(1900.0, 2250.0, hasl))
    forest = forest * (0.6 + 0.4 * N.fbm(x / 400.0, z / 400.0, 4))
    forest = np.maximum(forest, 0.35 * _sstep(0.55, 0.8, N.fbm(x / 260.0, z / 260.0, 4)) * (r < 9000))
    rock = _sstep(1900.0, 2300.0, hasl)
    fields = (1.0 - town) * (1.0 - forest) * (1.0 - rock) * _sstep(0.0, 120.0, hasl)
    snow = _sstep(3200.0, 3420.0, hasl + 220.0 * (N.fbm(x / 220.0, z / 220.0, 4) - 0.5))
    return np.stack([forest, fields, np.maximum(rock, snow * 0.0), town], -1).astype(np.float32), snow.astype(np.float32)


def _curv(r):
    return r * r / (2.0 * R_EARTH)


def _mesh(name, verts, faces, nverts=4, smooth=True, coll='amb_pano'):
    """numpy -> mesh. verts: (n,3) WEB coords; faces: (m, nverts) int."""
    me = bpy.data.meshes.new(name)
    vb = np.empty_like(verts)
    vb[:, 0], vb[:, 1], vb[:, 2] = verts[:, 0], -verts[:, 2], verts[:, 1]
    me.vertices.add(len(vb))
    me.vertices.foreach_set('co', vb.astype(np.float32).ravel())
    nf = len(faces)
    me.loops.add(nf * nverts)
    me.loops.foreach_set('vertex_index', faces.astype(np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set('loop_start', np.arange(0, nf * nverts, nverts, dtype=np.int32))
    me.update(calc_edges=True)
    if smooth:
        me.polygons.foreach_set('use_smooth', np.ones(nf, bool))
    ob = bpy.data.objects.new(name, me)
    c = bpy.data.collections.get(coll)
    if c is None:
        c = bpy.data.collections.new(coll)
        bpy.context.scene.collection.children.link(c)
    c.objects.link(ob)
    return ob


def _attr(me, name, data, kind='FLOAT_COLOR', domain='POINT'):
    a = me.attributes.new(name, kind, domain)
    a.data.foreach_set('color' if kind in ('FLOAT_COLOR', 'BYTE_COLOR') else 'value',
                       np.ascontiguousarray(data, np.float32).ravel())
    return a


def _ring_radii():
    r, out = 0.5, []
    while r < 62000.0:
        out.append(r)
        dr = 0.03 * r
        if 21000.0 < r < 35000.0:
            dr = min(dr, 140.0)
        elif 3500.0 < r < 15000.0:
            dr = min(dr, 120.0)
        r += max(dr, 6.0 if r > 20 else 2.0)
    out.append(62000.0)
    return np.array(out)


def _build_terrain(N):
    na = 2048
    rad = _ring_radii()
    az = np.arange(na) * 360.0 / na
    A, Rr = np.meshgrid(np.radians(az), rad)
    x = PANO_CAM[0] + np.sin(A) * Rr
    z = PANO_CAM[2] - np.cos(A) * Rr
    h = terrain_height(x, z, N)
    h = h - _curv(Rr)
    nr = len(rad)
    verts = np.stack([x, h, z], -1).reshape(-1, 3)
    i = np.arange(nr - 1)[:, None] * na
    j = np.arange(na)[None, :]
    jn = (j + 1) % na
    f = np.stack([i + j, i + jn, i + na + jn, i + na + j], -1).reshape(-1, 4)
    # drop quads that are completely under the sea
    sea = -ALT - _curv(Rr.ravel())
    under = (verts[:, 1] < sea - 4.0)
    keep = ~under[f].all(1)
    f = f[keep]
    # web normal is +y: winding must be counter-clockwise seen from above (web) -> check & flip
    ob = _mesh('amb_pano_terreno', verts, f)
    zone, snow = _zone_weights(x.ravel(), z.ravel(), h.ravel() + _curv(Rr.ravel()), N)
    _attr(ob.data, 'zona', zone)
    _attr(ob.data, 'nieve', np.stack([snow] * 3 + [np.ones_like(snow)], -1))
    return ob, (x, z, h + _curv(Rr), Rr)


def _build_sea():
    na = 512
    rad = np.concatenate([np.linspace(2500.0, 20000.0, 40), np.geomspace(20500.0, 140000.0, 60)])
    az = np.arange(na) * 360.0 / na
    A, Rr = np.meshgrid(np.radians(az), rad)
    x = PANO_CAM[0] + np.sin(A) * Rr
    z = PANO_CAM[2] - np.cos(A) * Rr
    h = -ALT - _curv(Rr)
    verts = np.stack([x, h, z], -1).reshape(-1, 3)
    nr = len(rad)
    i = np.arange(nr - 1)[:, None] * na
    j = np.arange(na)[None, :]
    jn = (j + 1) % na
    f = np.stack([i + j, i + jn, i + na + jn, i + na + j], -1).reshape(-1, 4)
    return _mesh('amb_pano_mar', verts, f)


# ---- houses ---------------------------------------------------------------------------------
HOUSE_COLS = ['#ece6da', '#f1ede4', '#e8e0d0', '#efe8dc', '#e6dccb', '#f0e9de', '#e9e4dc', '#ddd3c2',
              '#e9d9b8', '#e4cfa6', '#d9b98c', '#e8d2c0', '#d8c6b5', '#c9d2d4', '#e2d6a8', '#d6a88a',
              '#bfae9a', '#f2efe8']


def _scatter_houses(N, rng, n_target=9000):
    """positions (x, z), sizes, heights, rotations for town houses between 230 m and 4.2 km."""
    pts = []
    cx, cz = PANO_CAM[0], PANO_CAM[2]
    tries = 0
    while len(pts) < n_target and tries < 40:
        tries += 1
        m = 40000
        u = rng.random(m)
        r = 230.0 * (4200.0 / 230.0) ** u            # log-uniform in r -> dense near, sparse far
        a = rng.random(m) * 360.0
        x, z = _polar_xy(a, r)
        x, z = x + cx, z + cz
        h = terrain_height(x, z, N)
        zone, _ = _zone_weights(x, z, h, N)
        town = zone[:, 3]
        # density per area ~ town; log-uniform r sampling already gives ~1/r^2 per area -> compensate
        p = town ** 1.3 * (r / 4200.0) ** 1.35 * 2.2 + 0.03 * zone[:, 1] * (r / 4200.0) ** 1.35
        cl = N.fbm(x / 160.0, z / 160.0, 3)
        p = p * _sstep(0.35, 0.6, cl)
        keep = rng.random(m) < p
        keep &= (np.abs(x - cx) > 210.0) | (np.abs(z - (cz + 3.0)) > 210.0)
        for k in np.nonzero(keep)[0]:
            pts.append((x[k], z[k], h[k], r[k]))
            if len(pts) >= n_target:
                break
    P = np.array(pts)
    return P


def _build_houses(N, rng):
    P = _scatter_houses(N, rng)
    n = len(P)
    x, z, hg, r = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    w = rng.uniform(7.0, 15.0, n) * (1 + 0.5 * (r > 1500))
    d = rng.uniform(7.0, 13.0, n) * (1 + 0.5 * (r > 1500))
    floors = rng.choice([1, 1, 2, 2, 2, 3, 3, 4], n)
    floors = np.where(rng.random(n) < 0.04 * (r < 2500), rng.integers(5, 9, n), floors)
    ht = floors * 3.0 + rng.uniform(0.3, 1.2, n)
    grid = N.val(x / 700.0, z / 700.0) * 90.0
    rot = np.radians(grid + rng.normal(0, 4, n))
    # 8 verts per house (bottom buried 2 m so slopes do not show gaps)
    lx = np.array([-.5, .5, .5, -.5, -.5, .5, .5, -.5])
    lz = np.array([-.5, -.5, .5, .5, -.5, -.5, .5, .5])
    ly = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])
    c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
    X = lx[None] * w[:, None]
    Z = lz[None] * d[:, None]
    vx = x[:, None] + X * c + Z * s
    vz = z[:, None] - X * s + Z * c
    vy = (hg - 2.0)[:, None] + ly[None] * (ht + 2.0)[:, None]
    verts = np.stack([vx, vy, vz], -1).reshape(-1, 3)
    base = (np.arange(n) * 8)[:, None, None]
    quad = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 6, 7]])
    faces = (base + quad[None]).reshape(-1, 4)
    ob = _mesh('amb_pano_casas', verts, faces[:, ::-1], smooth=False)
    me = ob.data
    # per-vertex house colour + random
    cols = np.array([lib.col(c)[:3] for c in HOUSE_COLS])
    ci = rng.integers(0, len(cols), n)
    hc = cols[ci] * rng.uniform(0.9, 1.04, (n, 1))
    _attr(me, 'hcol', np.repeat(np.concatenate([hc, np.ones((n, 1))], 1), 8, 0))
    hr = rng.random(n)
    _attr(me, 'hrnd', np.repeat(hr, 8), kind='FLOAT')
    # metre UVs: walls u along the wall, v height above the house ground
    uv = np.zeros((n, 5, 4, 2), np.float32)
    ws = np.stack([w, d, w, d], 1)
    for k in range(4):
        uv[:, k, :, 0] = np.stack([np.zeros(n), ws[:, k], ws[:, k], np.zeros(n)], 1)[:, ::-1]
        uv[:, k, :, 1] = np.stack([np.full(n, -2.0), np.full(n, -2.0), ht, ht], 1)[:, ::-1]
    uv[:, 4, :, :] = -5.0
    ul = me.uv_layers.new(name='UVMap')
    ul.data.foreach_set('uv', uv.ravel())
    # tile roofs on ~30 % (hip roofs as 4-sided pyramids)
    tr = (rng.random(n) < 0.3) & (floors <= 2)
    k = np.nonzero(tr)[0]
    m = len(k)
    rx = np.array([-.5, .5, .5, -.5])
    rz = np.array([-.5, -.5, .5, .5])
    ov = 0.35
    Xr = rx[None] * (w[k, None] + ov)
    Zr = rz[None] * (d[k, None] + ov)
    cc, ss = np.cos(rot[k])[:, None], np.sin(rot[k])[:, None]
    bx = x[k, None] + Xr * cc + Zr * ss
    bz = z[k, None] - Xr * ss + Zr * cc
    by = np.repeat((hg[k] + ht[k] - 0.05)[:, None], 4, 1)
    rh = 0.28 * np.minimum(w[k], d[k])
    # ridge along the longer side: two ridge points
    lng = w[k] >= d[k]
    e = np.abs(w[k] - d[k]) / 2.0
    p1x = np.where(lng, -e, 0.0)
    p1z = np.where(lng, 0.0, -e)
    t1x = x[k] + p1x * cc[:, 0] + p1z * ss[:, 0]
    t1z = z[k] - p1x * ss[:, 0] + p1z * cc[:, 0]
    t2x = x[k] - p1x * cc[:, 0] - p1z * ss[:, 0]
    t2z = z[k] + p1x * ss[:, 0] - p1z * cc[:, 0]
    ty = hg[k] + ht[k] + rh
    rv = np.concatenate([np.stack([bx, by, bz], -1), np.stack([t1x, ty, t1z], -1)[:, None], np.stack([t2x, ty, t2z], -1)[:, None]], 1)
    rverts = rv.reshape(-1, 3)
    # verts per roof: 0..3 eaves, 4 = ridge p1, 5 = ridge p2 ; p1 is on the -long side
    # lng: p1 at -x side -> faces: (0,1,5,4) front (z-), (1,2,5) right, (2,3,4,5) back, (3,0,4) left
    # not lng: p1 at -z side -> (0,1,4) front, (1,2,5,4) right, (2,3,5) back, (3,0,4,5) left
    rb = (np.arange(m) * 6)[:, None]
    fa = []
    for i in range(m):
        b = rb[i, 0]
        if lng[i]:
            fa += [[b, b + 1, b + 5, b + 4], [b + 1, b + 2, b + 5, b + 5], [b + 2, b + 3, b + 4, b + 5], [b + 3, b, b + 4, b + 4]]
        else:
            fa += [[b, b + 1, b + 4, b + 4], [b + 1, b + 2, b + 5, b + 4], [b + 2, b + 3, b + 5, b + 5], [b + 3, b, b + 4, b + 5]]
    fa = np.array(fa)
    # degenerate quads (repeated vertex) -> triangles: build as tris instead
    tris = []
    for q in fa:
        if q[2] == q[3]:
            tris.append([q[0], q[1], q[2]])
        else:
            tris.append([q[0], q[1], q[2]])
            tris.append([q[0], q[2], q[3]])
    tris = np.array(tris)
    rob = _mesh('amb_pano_tejados', rverts, tris[:, ::-1], nverts=3, smooth=False)
    tc = np.array([lib.col(c)[:3] for c in ('#a9573a', '#b8653f', '#9c4f35', '#b5704e', '#8f4a33')])
    rc = tc[rng.integers(0, len(tc), m)] * rng.uniform(0.85, 1.08, (m, 1))
    _attr(rob.data, 'hcol', np.repeat(np.concatenate([rc, np.ones((m, 1))], 1), 6, 0))
    # roof clutter on flat roofs: water tanks / stair boxes
    fl = np.nonzero(~tr & (r < 1800))[0]
    fl = fl[rng.random(len(fl)) < 0.55]
    q = len(fl)
    bw = rng.uniform(1.6, 3.2, q)
    bd = rng.uniform(1.6, 3.0, q)
    bh = rng.uniform(1.0, 2.4, q)
    ox = rng.uniform(-0.3, 0.3, q) * w[fl]
    oz = rng.uniform(-0.3, 0.3, q) * d[fl]
    cc, ss = np.cos(rot[fl])[:, None], np.sin(rot[fl])[:, None]
    X = lx[None] * bw[:, None] + ox[:, None]
    Z = lz[None] * bd[:, None] + oz[:, None]
    vx = x[fl, None] + X * cc + Z * ss
    vz = z[fl, None] - X * ss + Z * cc
    vy = (hg[fl] + ht[fl] - 0.1)[:, None] + ly[None] * (bh + 0.1)[:, None]
    cverts = np.stack([vx, vy, vz], -1).reshape(-1, 3)
    cf = ((np.arange(q) * 8)[:, None, None] + quad[None]).reshape(-1, 4)
    cob = _mesh('amb_pano_azoteas', cverts, cf[:, ::-1], smooth=False)
    ccol = np.where(rng.random((q, 1)) < 0.3, np.array(lib.col('#1f1f22')[:3])[None], hc[fl] * 0.97)
    _attr(cob.data, 'hcol', np.repeat(np.concatenate([ccol, np.ones((q, 1))], 1), 8, 0))
    return ob, rob, cob, P


def _ico():
    t = (1.0 + 5 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return v, f


def _blobs(name, pos, rad, sq, col=None):
    """icosahedron blobs (web coords). pos (n,3) bottom-ish centre, rad (n,), sq vertical squash (n,)."""
    v, f = _ico()
    n = len(pos)
    vv = v[None] * rad[:, None, None]
    vv[:, :, 1] = vv[:, :, 1] * sq[:, None] + (rad * sq)[:, None]
    # swap: ico y is up in web? ico coords used as web (x, y, z)
    verts = (pos[:, None, :] + vv).reshape(-1, 3)
    faces = ((np.arange(n) * 12)[:, None, None] + f[None]).reshape(-1, 3)
    ob = _mesh(name, verts, faces, nverts=3, smooth=True)
    if col is not None:
        _attr(ob.data, 'hcol', np.repeat(np.concatenate([col, np.ones((n, 1))], 1), 12, 0))
    return ob


def _build_trees(N, rng, n=3200):
    cx, cz = PANO_CAM[0], PANO_CAM[2]
    pts = []
    for _ in range(20):
        m = 30000
        r = 230.0 * (3500.0 / 230.0) ** rng.random(m)
        a = rng.random(m) * 360.0
        x, z = _polar_xy(a, r)
        x, z = x + cx, z + cz
        h = terrain_height(x, z, N)
        zone, _ = _zone_weights(x, z, h, N)
        p = (0.35 * zone[:, 3] + 0.5 * zone[:, 1] + 1.4 * zone[:, 0]) * (r / 3500.0) ** 1.3
        p *= _sstep(0.45, 0.65, N.fbm(x / 120.0, z / 120.0, 3) + 0.15 * rng.random(m))
        keep = (rng.random(m) < p) & ((np.abs(x - cx) > 210.0) | (np.abs(z - (cz + 3.0)) > 210.0))
        for k in np.nonzero(keep)[0]:
            pts.append((x[k], h[k], z[k]))
        if len(pts) >= n:
            break
    P = np.array(pts[:n])
    m = len(P)
    rad = rng.uniform(2.2, 5.5, m)
    sq = rng.uniform(0.75, 1.15, m)
    P[:, 1] -= 0.5
    greens = np.array([lib.col(c)[:3] for c in ('#3b5227', '#4a6230', '#56692f', '#2f4524', '#5d7038', '#44582c')])
    col = greens[rng.integers(0, len(greens), m)] * rng.uniform(0.8, 1.1, (m, 1))
    return _blobs('amb_pano_arboles', P, rad, sq, col)


def _build_lights(N, rng, houses, n=2600):
    """street lights / lit windows seen from afar at night: tiny emissive blobs near the houses."""
    P = houses
    k = rng.choice(len(P), min(n, len(P)), replace=False)
    pos = np.stack([P[k, 0] + rng.normal(0, 9, len(k)), P[k, 2] + rng.uniform(4.0, 7.0, len(k)), P[k, 1] + rng.normal(0, 9, len(k))], -1)
    rad = np.full(len(k), 0.45) * (1 + P[k, 3] / 1500.0)
    sq = np.ones(len(k))
    cols = np.array([lib.col(c)[:3] for c in ('#ffb062', '#ffa24a', '#ffd9a0', '#fff1dc', '#ffc27a')])
    col = cols[rng.integers(0, len(cols), len(k))]
    return _blobs('amb_pano_farolas', pos, rad, sq, col)


# ---- materials ------------------------------------------------------------------------------
CTX_BOX = (200.0, 10.0, 205.0)    # web |x| < 200, |z - 10| < 205: covered by the 3D context (m_entorno)


def _fog_nodes(nt, mood, sky_src, ctx=False):
    """returns (fog colour socket, fog factor socket) - aerial perspective for camera rays.
    fog colour = sky radiance of the view direction (elevation clamped >= 0.6 deg)."""
    L = nt.nodes
    geo = L.new('ShaderNodeNewGeometry')
    neg = L.new('ShaderNodeVectorMath')
    neg.operation = 'SCALE'
    nt.links.new(geo.outputs['Incoming'], neg.inputs[0])
    neg.inputs['Scale'].default_value = -1.0
    sep = L.new('ShaderNodeSeparateXYZ')
    nt.links.new(neg.outputs[0], sep.inputs[0])
    mx = L.new('ShaderNodeMath')
    mx.operation = 'MAXIMUM'
    nt.links.new(sep.outputs['Z'], mx.inputs[0])
    mx.inputs[1].default_value = 0.010
    cmb = L.new('ShaderNodeCombineXYZ')
    nt.links.new(sep.outputs['X'], cmb.inputs[0])
    nt.links.new(sep.outputs['Y'], cmb.inputs[1])
    nt.links.new(mx.outputs[0], cmb.inputs[2])
    nrm = L.new('ShaderNodeVectorMath')
    nrm.operation = 'NORMALIZE'
    nt.links.new(cmb.outputs[0], nrm.inputs[0])
    def skycol(vsock):
        if mood == 'noche':
            sz = L.new('ShaderNodeSeparateXYZ')
            nt.links.new(vsock, sz.inputs[0])
            col = _night_color(nt, sz.outputs['Z'])
        else:
            sky = L.new('ShaderNodeTexSky')
            for p in ('sky_type', 'sun_elevation', 'sun_rotation', 'altitude', 'air_density', 'aerosol_density',
                      'ozone_density'):
                setattr(sky, p, getattr(sky_src, p))
            sky.sun_disc = False
            nt.links.new(vsock, sky.inputs['Vector'])
            col = sky.outputs['Color']
            if WARM[mood] > 0:
                col, _ = _warm(nt, col, vsock, mood)
        sc = L.new('ShaderNodeVectorMath')
        sc.operation = 'SCALE'
        nt.links.new(col, sc.inputs[0])
        sc.inputs['Scale'].default_value = SKY[mood]['k']
        return sc.outputs[0]

    fogcol = skycol(nrm.outputs[0])
    # optical depth: d / D * exp(-h_mid / Hs)
    cam = L.new('ShaderNodeCameraData')
    sp = L.new('ShaderNodeSeparateXYZ')
    nt.links.new(geo.outputs['Position'], sp.inputs[0])
    hm = L.new('ShaderNodeMath')
    hm.operation = 'MULTIPLY_ADD'
    nt.links.new(sp.outputs['Z'], hm.inputs[0])
    hm.inputs[1].default_value = 0.5
    hm.inputs[2].default_value = ALT + 0.5 * (PANO_CAM[1])
    dens = L.new('ShaderNodeMath')
    dens.operation = 'MULTIPLY'
    nt.links.new(hm.outputs[0], dens.inputs[0])
    dens.inputs[1].default_value = -1.0 / HAZE[mood]['Hs']
    ex = L.new('ShaderNodeMath')
    ex.operation = 'EXPONENT'
    nt.links.new(dens.outputs[0], ex.inputs[0])
    tau = L.new('ShaderNodeMath')
    tau.operation = 'MULTIPLY'
    nt.links.new(cam.outputs['View Distance'], tau.inputs[0])
    nt.links.new(ex.outputs[0], tau.inputs[1])
    tau2 = L.new('ShaderNodeMath')
    tau2.operation = 'MULTIPLY'
    nt.links.new(tau.outputs[0], tau2.inputs[0])
    tau2.inputs[1].default_value = -1.0 / HAZE[mood]['D']
    tr = L.new('ShaderNodeMath')
    tr.operation = 'EXPONENT'
    nt.links.new(tau2.outputs[0], tr.inputs[0])
    f = L.new('ShaderNodeMath')
    f.operation = 'SUBTRACT'
    f.inputs[0].default_value = 1.0
    nt.links.new(tr.outputs[0], f.inputs[1])
    lp = L.new('ShaderNodeLightPath')
    fc = L.new('ShaderNodeMath')
    fc.operation = 'MULTIPLY'
    nt.links.new(f.outputs[0], fc.inputs[0])
    nt.links.new(lp.outputs['Is Camera Ray'], fc.inputs[1])
    if ctx:
        # ground under the 3D context: fully hazed, so that the (web-fogged) context edge melts into it
        hx, zc, hz = CTX_BOX
        ax = L.new('ShaderNodeMath')
        ax.operation = 'ABSOLUTE'
        nt.links.new(sp.outputs['X'], ax.inputs[0])
        zz = L.new('ShaderNodeMath')
        zz.operation = 'ADD'                      # blender y = -web z  ->  |y + zc|
        nt.links.new(sp.outputs['Y'], zz.inputs[0])
        zz.inputs[1].default_value = zc
        az = L.new('ShaderNodeMath')
        az.operation = 'ABSOLUTE'
        nt.links.new(zz.outputs[0], az.inputs[0])
        ms = []
        for sock, hh in ((ax.outputs[0], hx), (az.outputs[0], hz)):
            mr = L.new('ShaderNodeMapRange')
            mr.interpolation_type = 'SMOOTHSTEP'
            nt.links.new(sock, mr.inputs['Value'])
            mr.inputs['From Min'].default_value = hh - 25.0
            mr.inputs['From Max'].default_value = hh + 8.0
            mr.inputs['To Min'].default_value = 1.0
            mr.inputs['To Max'].default_value = 0.0
            ms.append(mr.outputs['Result'])
        mk = L.new('ShaderNodeMath')
        mk.operation = 'MULTIPLY'
        nt.links.new(ms[0], mk.inputs[0])
        nt.links.new(ms[1], mk.inputs[1])
        mk2 = L.new('ShaderNodeMath')
        mk2.operation = 'MULTIPLY'
        nt.links.new(mk.outputs[0], mk2.inputs[0])
        nt.links.new(lp.outputs['Is Camera Ray'], mk2.inputs[1])
        fm = L.new('ShaderNodeMath')
        fm.operation = 'MAXIMUM'
        nt.links.new(fc.outputs[0], fm.inputs[0])
        nt.links.new(mk2.outputs[0], fm.inputs[1])
        # one constant colour there (horizon sky across the sun azimuth ~ median horizon = LOOK fog)
        az = math.radians(SUN[mood]['az'] + 90.0)
        e = math.radians(0.6)
        cv = L.new('ShaderNodeCombineXYZ')
        for i, v in enumerate(lib.V(math.sin(az) * math.cos(e), math.sin(e), -math.cos(az) * math.cos(e))):
            cv.inputs[i].default_value = v
        cmix = L.new('ShaderNodeMix')
        cmix.data_type = 'RGBA'
        ins = [x for x in cmix.inputs if x.enabled]
        nt.links.new(mk.outputs[0], ins[0])
        nt.links.new(fogcol, ins[1])
        nt.links.new(skycol(cv.outputs[0]), ins[2])
        return [x for x in cmix.outputs if x.enabled][0], fm.outputs[0]
    return fogcol, fc.outputs[0]


# visibility: D = extinction length at sea level (m), Hs = haze scale height (m)
HAZE = {'dia': dict(D=26000.0, Hs=1400.0), 'tarde': dict(D=17000.0, Hs=1300.0), 'noche': dict(D=15000.0, Hs=1300.0)}


def _pano_mat(name, mood, sky_src, base_fn, rough=0.9, emit_fn=None, ctx=False):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for nd in list(nt.nodes):
        nt.nodes.remove(nd)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nb = lib.NB(nt)
    nb.set(bsdf.inputs['Base Color'], base_fn(nb))
    bsdf.inputs['Roughness'].default_value = rough
    if emit_fn is not None:
        es, ec = emit_fn(nb)
        nb.set(bsdf.inputs['Emission Color'], ec)
        nb.set(bsdf.inputs['Emission Strength'], es)
    fogc, fogf = _fog_nodes(nt, mood, sky_src, ctx)
    em = nt.nodes.new('ShaderNodeEmission')
    nt.links.new(fogc, em.inputs['Color'])
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(fogf, mix.inputs['Fac'])
    nt.links.new(bsdf.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs['Surface'])
    return m


def _terrain_base(nb):
    p = nb.pos()
    zone = nb.attr('zona')
    sz = nb.sep(zone)
    # fields: patchwork (voronoi cells ~ 60-120 m)
    cell = nb.voronoi(p, 1 / 90.0, out='Color')
    fields = nb.ramp(nb.sep(cell)[0], [(0.0, '#6f7a3c'), (0.2, '#8b8a4c'), (0.35, '#7d6a48'), (0.5, '#5f7034'),
                                         (0.65, '#9a8a5a'), (0.8, '#6a7d3a'), (1.0, '#86744e')])
    fields = nb.mix(nb.noise(p, 1 / 25.0, 3), fields, '#5b5240', 'MULTIPLY')
    forest = nb.ramp(nb.noise(p, 1 / 60.0, 6, 0.65), [(0.3, '#1f2c18'), (0.5, '#2c3c20'), (0.7, '#3b4d28')])
    rock = nb.ramp(nb.noise(p, 1 / 300.0, 6, 0.6), [(0.25, '#3d322b'), (0.45, '#6b5644'), (0.6, '#8a6c52'), (0.75, '#5a4a3e')])
    # town seen from above: rectangular blocks (brick texture, streets = mortar) filled with flat roofs /
    # terraces of slightly different tones, a few green gardens
    rot = nb.node('ShaderNodeVectorRotate', rotation_type='Z_AXIS')
    nb.set(rot.inputs['Vector'], p)
    nb.set(rot.inputs['Angle'], 0.33)
    q = rot.outputs['Vector']
    blk_c = nb.brick(q, '#c3bcb0', '#aaa397', '#5f5d58', scale=1.0, mortar_size=3.2, bias=0.0, w=46.0, h=29.0,
                     offset=0.37, smooth=0.25)
    street = nb.brick(q, '#000000', '#000000', '#ffffff', scale=1.0, mortar_size=3.2, w=46.0, h=29.0, offset=0.37,
                      smooth=0.25, out='Fac')
    tcell = nb.sep(nb.voronoi(q, 1 / 6.5, out='Color'))[0]
    roofs = nb.ramp(tcell, [(0.0, '#d2ccc1'), (0.3, '#b9b2a6'), (0.55, '#c8c1b5'), (0.7, '#a39d93'), (0.85, '#b48a72'),
                            (1.0, '#cdc6ba')])
    town = nb.mix(0.55, blk_c, roofs, 'MULTIPLY')
    town = nb.math_v(town, 1.45, 'SCALE')
    blk = nb.sep(nb.voronoi(p, 1 / 70.0, out='Color'))[1]
    town = nb.mix(nb.math(blk, 0.86, 'GREATER_THAN'), town, nb.mix(nb.noise(p, 1 / 6.0, 3), '#4b5a32', '#647040'))
    town = nb.mix(street, town, '#625f59')
    soil = nb.ramp(nb.noise(p, 1 / 80.0, 4), [(0.3, '#6e6250'), (0.7, '#857760')])
    c = nb.mix(sz[1], soil, fields)
    c = nb.mix(sz[0], c, forest)
    c = nb.mix(sz[2], c, rock)
    c = nb.mix(nb.attr('zona', 'Alpha'), c, town)
    snow = nb.sep(nb.attr('nieve'))[0]
    c = nb.mix(snow, c, '#eef1f4')
    return c


def _house_base(nb):
    hc = nb.attr('hcol')
    uv = nb.uv()
    s = nb.sep(uv)
    # window grid 3.1 m x 3.0 m, windows 1.1 x 1.3 m
    fu = nb.math(nb.math(s[0], 3.1, 'DIVIDE'), 0.0, 'FRACT')
    fv = nb.math(nb.math(nb.math(s[1], 0.2, 'SUBTRACT'), 3.0, 'DIVIDE'), 0.0, 'FRACT')
    wu = nb.math(nb.math(nb.math(fu, 0.5, 'SUBTRACT'), 0.0, 'ABSOLUTE'), 0.18, 'LESS_THAN')
    wv = nb.math(nb.math(nb.math(fv, 0.55, 'SUBTRACT'), 0.0, 'ABSOLUTE'), 0.22, 'LESS_THAN')
    win = nb.math(wu, wv, 'MULTIPLY')
    above = nb.math(s[1], 0.6, 'GREATER_THAN')
    win = nb.math(win, above, 'MULTIPLY')
    c = nb.mix(win, hc, '#2a2e33')
    dirt = nb.noise(nb.pos(), 1 / 3.0, 3)
    c = nb.mix(nb.math(dirt, 0.25, 'MULTIPLY'), c, '#8a8478', 'MIX')
    return c


def _house_emit(mood):
    def fn(nb):
        if mood != 'noche':
            return 0.0, '#000000'
        uv = nb.uv()
        s = nb.sep(uv)
        fu = nb.math(nb.math(s[0], 3.1, 'DIVIDE'), 0.0, 'FRACT')
        fv = nb.math(nb.math(nb.math(s[1], 0.2, 'SUBTRACT'), 3.0, 'DIVIDE'), 0.0, 'FRACT')
        wu = nb.math(nb.math(nb.math(fu, 0.5, 'SUBTRACT'), 0.0, 'ABSOLUTE'), 0.18, 'LESS_THAN')
        wv = nb.math(nb.math(nb.math(fv, 0.55, 'SUBTRACT'), 0.0, 'ABSOLUTE'), 0.22, 'LESS_THAN')
        win = nb.math(wu, wv, 'MULTIPLY')
        win = nb.math(win, nb.math(s[1], 0.6, 'GREATER_THAN'), 'MULTIPLY')
        cu = nb.math(nb.math(s[0], 3.1, 'DIVIDE'), 0.0, 'FLOOR')
        cv = nb.math(nb.math(s[1], 3.0, 'DIVIDE'), 0.0, 'FLOOR')
        wn = nb.node('ShaderNodeTexWhiteNoise', noise_dimensions='3D')
        nb.set(wn.inputs['Vector'], nb.comb(cu, cv, nb.math(nb.attr('hrnd', 'Fac'), 97.0, 'MULTIPLY')))
        on = nb.math(wn.outputs['Value'], 0.68, 'GREATER_THAN')
        lit = nb.math(win, on, 'MULTIPLY')
        tint = nb.mix(nb.math(wn.outputs['Value'], 0.93, 'GREATER_THAN'), '#ffc77e', '#dfe8ff')
        return nb.math(lit, 0.55, 'MULTIPLY'), tint
    return fn


# ---- world extras for the panorama (camera rays only) --------------------------------------
DISC = {
    'dia': dict(r=0.30, col=(1.0, 0.97, 0.92), L=60.0, halo=(1.0, 0.95, 0.85), h1=0.35, h2=1.1),
    'tarde': dict(r=0.42, col=(1.0, 0.62, 0.30), L=40.0, halo=(1.0, 0.62, 0.32), h1=1.2, h2=1.6),
    'noche': dict(r=0.45, col=(0.92, 0.95, 1.0), L=0.55, halo=(0.55, 0.65, 0.9), h1=0.012, h2=0.02),
}


def _cloud_cfg():
    out = {}
    for md in ('dia', 'tarde'):
        su = SUN[md]
        c = lib.col(su['col'])[:3]
        L = su['E'] / math.pi * 0.72
        lit = tuple(v * L for v in c)
        out[md] = dict(H=1500.0 if md == 'dia' else 1900.0, scale=2600.0 if md == 'dia' else 3400.0,
                       stretch=1.0 if md == 'dia' else 0.45, cov=0.60 if md == 'dia' else 0.585, soft=0.11,
                       D=38000.0 if md == 'dia' else 30000.0, lit=lit,
                       shade=tuple(v * L * f for v, f in zip(c, ((0.40, 0.44, 0.52) if md == 'dia' else (0.30, 0.26, 0.33)))))
    return out


def _world_extras(mood):
    """add camera-only sun/moon disc, halo, stars to the world; returns created nodes (for removal)."""
    w = bpy.context.scene.world
    nt = w.node_tree
    L = nt.nodes
    made = []

    def nn(t, **kw):
        nd = L.new(t)
        for k, v in kw.items():
            setattr(nd, k, v)
        made.append(nd)
        return nd
    bg = L['amb_bg']
    src = bg.inputs['Color'].links[0].from_socket
    tc = nn('ShaderNodeTexCoord')
    nrm = nn('ShaderNodeVectorMath', operation='NORMALIZE')
    nt.links.new(tc.outputs['Generated'], nrm.inputs[0])
    sd = Vector(lib.V(*sun_dir_web(mood))).normalized()
    dot = nn('ShaderNodeVectorMath', operation='DOT_PRODUCT')
    nt.links.new(nrm.outputs[0], dot.inputs[0])
    dot.inputs[1].default_value = tuple(sd)
    D = DISC[mood]
    k = SKY[mood]['k']
    # angle (deg) = acos(dot)
    ac = nn('ShaderNodeMath', operation='ARCCOSINE')
    nt.links.new(dot.outputs['Value'], ac.inputs[0])
    deg = nn('ShaderNodeMath', operation='MULTIPLY')
    nt.links.new(ac.outputs[0], deg.inputs[0])
    deg.inputs[1].default_value = 180.0 / math.pi
    # disc: smooth edge
    disc = nn('ShaderNodeMapRange', clamp=True)
    nt.links.new(deg.outputs[0], disc.inputs['Value'])
    disc.inputs['From Min'].default_value = D['r']
    disc.inputs['From Max'].default_value = D['r'] * 0.8
    # halo: two exponentials exp(-deg/h)
    h1 = nn('ShaderNodeMath', operation='MULTIPLY')
    nt.links.new(deg.outputs[0], h1.inputs[0])
    h1.inputs[1].default_value = -1.0 / 1.6
    e1 = nn('ShaderNodeMath', operation='EXPONENT')
    nt.links.new(h1.outputs[0], e1.inputs[0])
    h2 = nn('ShaderNodeMath', operation='MULTIPLY')
    nt.links.new(deg.outputs[0], h2.inputs[0])
    h2.inputs[1].default_value = -1.0 / 9.0
    e2 = nn('ShaderNodeMath', operation='EXPONENT')
    nt.links.new(h2.outputs[0], e2.inputs[0])
    hal = nn('ShaderNodeMath', operation='MULTIPLY_ADD')
    nt.links.new(e1.outputs[0], hal.inputs[0])
    hal.inputs[1].default_value = D['h1']
    nt.links.new(e2.outputs[0], hal.inputs[2])
    hal2 = nn('ShaderNodeMath', operation='MULTIPLY')
    nt.links.new(hal.outputs[0], hal2.inputs[0])
    hal2.inputs[1].default_value = D['h2'] * 0.25
    # above-horizon mask for the disc (sun below the terrain stays hidden by geometry anyway)
    cdisc = nn('ShaderNodeVectorMath', operation='SCALE')
    cdisc.inputs[0].default_value = tuple(v * D['L'] for v in D['col'])
    nt.links.new(disc.outputs[0], cdisc.inputs['Scale'])
    chalo = nn('ShaderNodeVectorMath', operation='SCALE')
    chalo.inputs[0].default_value = tuple(v for v in D['halo'])
    nt.links.new(hal2.outputs[0], chalo.inputs['Scale'])
    add = nn('ShaderNodeVectorMath', operation='ADD')
    nt.links.new(cdisc.outputs[0], add.inputs[0])
    nt.links.new(chalo.outputs[0], add.inputs[1])
    extra = add.outputs[0]
    if mood == 'noche':
        # stars: voronoi points on the direction sphere, fading towards the horizon
        vs = nn('ShaderNodeTexVoronoi', voronoi_dimensions='3D', feature='F1')
        nt.links.new(nrm.outputs[0], vs.inputs['Vector'])
        vs.inputs['Scale'].default_value = 100.0
        st = nn('ShaderNodeMapRange', clamp=True)
        nt.links.new(vs.outputs['Distance'], st.inputs['Value'])
        st.inputs['From Min'].default_value = 0.13
        st.inputs['From Max'].default_value = 0.05
        sep = nn('ShaderNodeSeparateColor')
        nt.links.new(vs.outputs['Color'], sep.inputs[0])
        br0 = nn('ShaderNodeMapRange', clamp=True)
        nt.links.new(sep.outputs[0], br0.inputs['Value'])
        br0.inputs['From Min'].default_value = 0.93
        br0.inputs['From Max'].default_value = 1.0
        br = nn('ShaderNodeMath', operation='POWER')
        nt.links.new(br0.outputs[0], br.inputs[0])
        br.inputs[1].default_value = 2.5
        sz = nn('ShaderNodeSeparateXYZ')
        nt.links.new(nrm.outputs[0], sz.inputs[0])
        hz = nn('ShaderNodeMapRange', clamp=True)
        nt.links.new(sz.outputs['Z'], hz.inputs['Value'])
        hz.inputs['From Min'].default_value = 0.03
        hz.inputs['From Max'].default_value = 0.35
        m1 = nn('ShaderNodeMath', operation='MULTIPLY')
        nt.links.new(st.outputs[0], m1.inputs[0])
        nt.links.new(br.outputs[0], m1.inputs[1])
        m2 = nn('ShaderNodeMath', operation='MULTIPLY')
        nt.links.new(m1.outputs[0], m2.inputs[0])
        nt.links.new(hz.outputs[0], m2.inputs[1])
        m3 = nn('ShaderNodeMath', operation='MULTIPLY')
        nt.links.new(m2.outputs[0], m3.inputs[0])
        m3.inputs[1].default_value = STAR_L
        cs = nn('ShaderNodeVectorMath', operation='SCALE')
        cs.inputs[0].default_value = (0.95, 0.97, 1.0)
        nt.links.new(m3.outputs[0], cs.inputs['Scale'])
        a2 = nn('ShaderNodeVectorMath', operation='ADD')
        nt.links.new(extra, a2.inputs[0])
        nt.links.new(cs.outputs[0], a2.inputs[1])
        extra = a2.outputs[0]
    # --- cloud layer (camera rays only): a noise deck at CLOUD['H'] m above the camera, fake-lit
    C = CLOUD.get(mood)
    sky_src = src
    if C:
        def m(op, *args):
            nd = nn('ShaderNodeMath', operation=op)
            for i, v in enumerate(args):
                if v is None:
                    continue
                if isinstance(v, (int, float)):
                    nd.inputs[i].default_value = v
                else:
                    nt.links.new(v, nd.inputs[i])
            return nd.outputs[0]
        sp = nn('ShaderNodeSeparateXYZ')
        nt.links.new(nrm.outputs[0], sp.inputs[0])
        dz = m('MAXIMUM', sp.outputs['Z'], 0.02)
        t = m('DIVIDE', C['H'], dz)                        # distance to the deck along the ray
        px = m('MULTIPLY', sp.outputs['X'], t)
        py = m('MULTIPLY', sp.outputs['Y'], t)
        sx, sy = sd.x / max(1e-3, math.hypot(sd.x, sd.y)), sd.y / max(1e-3, math.hypot(sd.x, sd.y))

        def dens(ox, oy):
            cv = nn('ShaderNodeCombineXYZ')
            nt.links.new(m('DIVIDE', m('ADD', px, ox), C['scale']), cv.inputs[0])
            nt.links.new(m('DIVIDE', m('ADD', py, oy), C['scale'] * C['stretch']), cv.inputs[1])
            cv.inputs[2].default_value = 3.7
            nz = nn('ShaderNodeTexNoise', noise_dimensions='3D')
            nt.links.new(cv.outputs[0], nz.inputs['Vector'])
            nz.inputs['Scale'].default_value = 1.0
            nz.inputs['Detail'].default_value = 7.0
            nz.inputs['Roughness'].default_value = 0.58
            nz.inputs['Distortion'].default_value = 0.25
            return nz.outputs['Factor']
        n0 = dens(0.0, 0.0)
        off = 0.12 * C['scale']
        n1 = dens(sx * off, sy * off)
        cov = nn('ShaderNodeMapRange', clamp=True)
        nt.links.new(n0, cov.inputs['Value'])
        cov.inputs['From Min'].default_value = C['cov']
        cov.inputs['From Max'].default_value = C['cov'] + C['soft']
        lit = m('MULTIPLY_ADD', m('SUBTRACT', n0, n1), 6.0, 0.55)
        lit = m('MAXIMUM', m('MINIMUM', lit, 1.0), 0.0)
        thin = m('SUBTRACT', 1.0, cov.outputs[0])          # thin edges catch more light (silver lining)
        lit = m('MINIMUM', m('MULTIPLY_ADD', thin, 0.35, lit), 1.0)
        cm = nn('ShaderNodeMix', data_type='RGBA')
        ins = [x for x in cm.inputs if x.enabled]
        nt.links.new(lit, ins[0])
        ins[1].default_value = tuple(C['shade']) + (1.0,)
        ins[2].default_value = tuple(C['lit']) + (1.0,)
        ccol = [x for x in cm.outputs if x.enabled][0]
        # aerial perspective + horizon fade
        fa = m('EXPONENT', m('DIVIDE', t, -C['D']))
        hz = nn('ShaderNodeMapRange', clamp=True)
        nt.links.new(sp.outputs['Z'], hz.inputs['Value'])
        hz.inputs['From Min'].default_value = 0.012
        hz.inputs['From Max'].default_value = 0.09
        a = m('MULTIPLY', m('MULTIPLY', cov.outputs[0], fa), hz.outputs[0])
        a = m('MULTIPLY', a, nn('ShaderNodeLightPath').outputs['Is Camera Ray'])
        # cloud radiance in world-strength units
        cs = nn('ShaderNodeVectorMath', operation='SCALE')
        nt.links.new(ccol, cs.inputs[0])
        cs.inputs['Scale'].default_value = 1.0 / k
        mixc = nn('ShaderNodeMix', data_type='RGBA')
        ins = [x for x in mixc.inputs if x.enabled]
        nt.links.new(a, ins[0])
        nt.links.new(src, ins[1])
        nt.links.new(cs.outputs[0], ins[2])
        sky_src = [x for x in mixc.outputs if x.enabled][0]
    # only for camera rays, in units of the world strength
    lp = nn('ShaderNodeLightPath')
    gate = nn('ShaderNodeVectorMath', operation='SCALE')
    nt.links.new(extra, gate.inputs[0])
    nt.links.new(lp.outputs['Is Camera Ray'], gate.inputs['Scale'])
    inv = nn('ShaderNodeVectorMath', operation='SCALE')
    nt.links.new(gate.outputs[0], inv.inputs[0])
    inv.inputs['Scale'].default_value = 1.0 / k
    tot = nn('ShaderNodeVectorMath', operation='ADD')
    nt.links.new(sky_src, tot.inputs[0])
    nt.links.new(inv.outputs[0], tot.inputs[1])
    nt.links.new(tot.outputs[0], bg.inputs['Color'])
    return made, src


def _grade(c, look):
    """web grade(): ACES (three.js) with exposure + tint, saturation, -> sRGB 8 bit."""
    try:
        from bake import aces, to_srgb8
    except Exception:
        aces = to_srgb8 = None
    if aces is None:
        IN = np.array([[0.59719, 0.07600, 0.02840], [0.35458, 0.90834, 0.13383], [0.04823, 0.01566, 0.83777]], np.float32)
        OUT = np.array([[1.60475, -0.10208, -0.00327], [-0.53108, 1.10813, -0.07276], [-0.07367, -0.00605, 1.07602]], np.float32)

        def aces(c, exposure=1.0):
            c = c * (exposure / 0.6)
            c = c @ IN
            c = (c * (c + 0.0245786) - 0.000090537) / (c * (0.983729 * c + 0.4329510) + 0.238081)
            return np.clip(c @ OUT, 0, 1)

        def to_srgb8(c):
            c = np.clip(c, 0, 1)
            return np.round(np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055) * 255).astype(np.uint8)
    ex = 2.0 ** look.get('exp', {}).get('ext', 0.0)
    c = aces(c * np.array(look.get('tint', [1, 1, 1]), np.float32), ex)
    y = (c * np.array([0.2126, 0.7152, 0.0722], np.float32)).sum(-1, keepdims=True)
    c = np.clip(y + (c - y) * look.get('sat', 1.0), 0, 1)
    return to_srgb8(c), c


PANO_STATS = {}
FOG_P = {'dia': (50, 0.2), 'tarde': (50, 0.2), 'noche': (22, 0.55)}   # fog = land percentile, sky share
CLOUD = {}
STAR_L = 1.2        # peak star radiance (camera rays only)


def panorama(mood, path, q):
    """Equirectangular sky + distant landscape for the web sky sphere (yaw 0 = index.html eq())."""
    t0 = time.time()
    sc = bpy.context.scene
    mood = setup(mood)
    sun = bpy.data.objects['amb_sol']
    # --- hide everything that exists (restore afterwards)
    vis = {ob.name: ob.hide_render for ob in sc.objects}
    for ob in sc.objects:
        ob.hide_render = ob is not sun
    sun.hide_render = False
    before = dict(objects=set(bpy.data.objects), meshes=set(bpy.data.meshes), mats=set(bpy.data.materials),
                  cams=set(bpy.data.cameras))
    rs = sc.render
    cy = sc.cycles
    keep = dict(cam=sc.camera, rx=rs.resolution_x, ry=rs.resolution_y, rp=rs.resolution_percentage,
                fmt=rs.image_settings.file_format, depth=rs.image_settings.color_depth, fp=rs.filepath,
                spp=cy.samples, dn=cy.use_denoising, mb=cy.max_bounces, db=cy.diffuse_bounces,
                gb=cy.glossy_bounces, tb=cy.transparent_max_bounces, vt=sc.view_settings.view_transform,
                comp=rs.use_compositing, clamp_i=cy.sample_clamp_indirect)
    made = []
    try:
        N = _Noise(11)
        rng = np.random.default_rng(5)
        sky_src = sc.world.node_tree.nodes['amb_sky']
        terr, _ = _build_terrain(N)
        sea = _build_sea()
        casas, tejados, azoteas, P = _build_houses(N, rng)
        arb = _build_trees(N, rng)
        m_terr = _pano_mat('amb_pano_m_terreno', mood, sky_src, _terrain_base, rough=0.95, ctx=True)
        m_sea = _pano_mat('amb_pano_m_mar', mood, sky_src, lambda nb: nb.mix(nb.noise(nb.pos(), 1 / 400.0, 3), '#14324a', '#1d4160'), rough=0.22)
        m_house = _pano_mat('amb_pano_m_casa', mood, sky_src, _house_base, rough=0.9, emit_fn=_house_emit(mood))
        m_roof = _pano_mat('amb_pano_m_tejado', mood, sky_src, lambda nb: nb.attr('hcol'), rough=0.9)
        m_tree = _pano_mat('amb_pano_m_arbol', mood, sky_src, lambda nb: nb.mix(nb.noise(nb.pos(), 1.0, 3), nb.attr('hcol'), '#8f9a7a', 'MULTIPLY'), rough=1.0)
        for ob, m in ((terr, m_terr), (sea, m_sea), (casas, m_house), (tejados, m_roof), (azoteas, m_roof), (arb, m_tree)):
            ob.data.materials.append(m)
        if mood == 'noche':
            lights = _build_lights(N, rng, P)
            lm = bpy.data.materials.new('amb_pano_m_luz')
            nt = lm.node_tree
            for nd in list(nt.nodes):
                nt.nodes.remove(nd)
            o = nt.nodes.new('ShaderNodeOutputMaterial')
            e = nt.nodes.new('ShaderNodeEmission')
            at = nt.nodes.new('ShaderNodeAttribute')
            at.attribute_name = 'hcol'
            nt.links.new(at.outputs['Color'], e.inputs['Color'])
            e.inputs['Strength'].default_value = 2.6
            tr = nt.nodes.new('ShaderNodeBsdfTransparent')
            lp = nt.nodes.new('ShaderNodeLightPath')
            mx = nt.nodes.new('ShaderNodeMixShader')
            nt.links.new(lp.outputs['Is Camera Ray'], mx.inputs['Fac'])
            nt.links.new(tr.outputs[0], mx.inputs[1])
            nt.links.new(e.outputs[0], mx.inputs[2])
            nt.links.new(mx.outputs[0], o.inputs['Surface'])
            lights.data.materials.append(lm)
        ntri = 0
        for ob in bpy.data.objects:
            if ob not in before['objects'] and ob.type == 'MESH':
                lt = np.zeros(len(ob.data.polygons), np.int32)
                ob.data.polygons.foreach_get('loop_total', lt)
                ntri += int((lt - 2).sum())
        print('[amb] pano %s geometry %.1fs, %d triangles (temporary)' % (mood, time.time() - t0, ntri), flush=True)
        CLOUD.clear()
        CLOUD.update(_cloud_cfg())
        made, src = _world_extras(mood)
        # --- camera
        cd = bpy.data.cameras.new('amb_pano_cam')
        cd.type = 'PANO'
        cd.panorama_type = 'EQUIRECTANGULAR'
        cd.latitude_min, cd.latitude_max = -math.pi / 2, math.pi / 2
        cd.longitude_min, cd.longitude_max = -math.pi, math.pi
        cd.clip_start = 0.5
        cd.clip_end = 300000.0
        co = bpy.data.objects.new('amb_pano_cam', cd)
        sc.collection.objects.link(co)
        co.location = lib.V(*PANO_CAM)
        co.rotation_euler = (math.pi / 2, 0.0, -math.pi / 2)     # centre of the image = east (+x)
        sc.camera = co
        w, h = q.get('pano', (1024, 512))
        rs.resolution_x, rs.resolution_y, rs.resolution_percentage = int(w), int(h), 100
        cy.samples = int(q.get('spp_p', 32))
        cy.use_denoising = True
        cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces, cy.transparent_max_bounces = 4, 2, 2, 4
        cy.sample_clamp_indirect = 10.0
        rs.use_compositing = False
        sc.view_settings.view_transform = 'Standard'
        rs.image_settings.file_format = 'OPEN_EXR'
        rs.image_settings.color_depth = '32'
        tmp = os.path.join(os.path.dirname(os.path.abspath(path)), '_amb_pano.exr')
        rs.filepath = tmp
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(tmp)
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        try:
            os.remove(tmp)
        except OSError:
            pass
        c = np.ascontiguousarray(px.reshape(h, w, 4)[::-1, :, :3])
        # ground under the 3D context (hidden in the web except from high up): one flat colour = the median of
        # the distant land just below the horizon, which is also the web fog colour, so the fogged context edge
        # melts into the panorama from any height
        el = (0.5 - (np.arange(h) + 0.5) / h) * math.pi
        ph = ((np.arange(w) + 0.5) / w - 0.5) * 2 * math.pi
        dy = np.sin(el)[:, None] * np.ones((1, w))
        dx = np.cos(el)[:, None] * np.cos(ph)[None, :]
        dz = np.cos(el)[:, None] * np.sin(ph)[None, :]
        h0 = float(terrain_height(np.array([PANO_CAM[0]]), np.array([PANO_CAM[2]]), N)[0])
        t = np.where(dy < -1e-4, (PANO_CAM[1] - h0) / np.maximum(-dy, 1e-4), 1e9)
        gx, gz = PANO_CAM[0] + t * dx, PANO_CAM[2] + t * dz
        hx, zc, hz = CTX_BOX
        mk = (1 - _sstep(hx - 25.0, hx + 8.0, np.abs(gx))) * (1 - _sstep(hz - 25.0, hz + 8.0, np.abs(gz - zc)))
        band = (el < math.radians(-0.3)) & (el > math.radians(-2.5))
        sel = c[band[:, None] & (mk < 0.02)]
        if len(sel):
            sel = sel.reshape(-1, 3)
            yl = sel @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            lo, hi = np.percentile(yl, [FOG_P[mood][0] - 6, FOG_P[mood][0] + 6])
            fogc = sel[(yl >= lo) & (yl <= hi)].mean(0)
        else:
            fogc = c[h // 2 + 1].mean(0)
        d1 = max(1, int(round(h * 1.5 / 180.0)))
        skyh = np.median(c[h // 2 - 2 * d1: h // 2].reshape(-1, 3), 0)        # sky 0-3 deg above the horizon
        fogc = fogc * (1 - FOG_P[mood][1]) + skyh * FOG_P[mood][1]
        c = c * (1 - mk[..., None]) + fogc[None, None, :] * mk[..., None]
        look = LOOK.get(mood, {})
        c8, cl = _grade(c, look)
        from PIL import Image
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        Image.fromarray(c8).save(path, quality=int(q.get('webp_pano', 85)), method=6)
        # stats for calibration: display colour of the horizon band and of the sky hemisphere
        _, hb = _grade(fogc[None, None, :].astype(np.float32), look)
        hb = hb[0, 0]
        _, hs = _grade(skyh[None, None, :].astype(np.float32), look)
        hs = hs[0, 0]
        th = (np.arange(h // 2) + 0.5) / h * math.pi
        wgt = (np.cos(th) * np.sin(th))[:, None, None]
        skyavg = (c[:h // 2] * wgt).sum((0, 1)) / (wgt.sum() * w)
        _, amb = _grade(skyavg[None, None], look)
        PANO_STATS[mood] = dict(fog=_hexc(hb), horizon_sky=_hexc(hs), amb=_hexc(amb[0, 0]), tris=ntri,
                               t=round(time.time() - t0, 1))
        print('[amb] pano %s -> %s  horizon %s  sky %s  %.1fs' % (mood, path, PANO_STATS[mood]['fog'],
              PANO_STATS[mood]['amb'], time.time() - t0), flush=True)
    finally:
        # --- restore & delete everything panorama() created
        w_nt = sc.world.node_tree
        if made:
            bg = w_nt.nodes['amb_bg']
            for nd in made:
                w_nt.nodes.remove(nd)
            w_nt.links.new(src, bg.inputs['Color'])
        for ob in list(bpy.data.objects):
            if ob not in before['objects']:
                bpy.data.objects.remove(ob, do_unlink=True)
        for me in list(bpy.data.meshes):
            if me not in before['meshes']:
                bpy.data.meshes.remove(me)
        for m in list(bpy.data.materials):
            if m not in before['mats']:
                bpy.data.materials.remove(m)
        for c in list(bpy.data.cameras):
            if c not in before['cams']:
                bpy.data.cameras.remove(c)
        col = bpy.data.collections.get('amb_pano')
        if col is not None:
            bpy.data.collections.remove(col)
        for ob in sc.objects:
            if ob.name in vis:
                ob.hide_render = vis[ob.name]
        sc.camera = keep['cam']
        rs.resolution_x, rs.resolution_y, rs.resolution_percentage = keep['rx'], keep['ry'], keep['rp']
        rs.image_settings.file_format = keep['fmt']
        rs.image_settings.color_depth = keep['depth']
        rs.filepath = keep['fp']
        rs.use_compositing = keep['comp']
        cy.samples, cy.use_denoising = keep['spp'], keep['dn']
        cy.max_bounces, cy.diffuse_bounces, cy.glossy_bounces = keep['mb'], keep['db'], keep['gb']
        cy.transparent_max_bounces = keep['tb']
        cy.sample_clamp_indirect = keep['clamp_i']
        sc.view_settings.view_transform = keep['vt']


def _hexc(c):
    c = np.clip(np.asarray(c, np.float32), 0, 1)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return '#%02x%02x%02x' % tuple(int(round(v * 255)) for v in s)
