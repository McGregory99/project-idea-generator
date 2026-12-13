import lib
from lib import box, cyl, material, prism, rect, arch, lamp, tag, PI

def build():
    stucco = material('stucco', atlas='ext', base=lambda nb: nb.mix(nb.noise(nb.pos(), 18, 6), '#e9e2d6', '#f6f1e8'))
    paint = material('paint', '#f3f0ea', atlas='int')
    floor = material('floor', atlas='int', base=lambda nb: nb.brick(nb.uv(), '#e8e4de', '#d9d4cc', '#b9b2a8', w=0.45, h=0.45, offset=0, mortar_size=0.004))
    grass = material('grass', atlas='ext', base=lambda nb: nb.ramp(nb.noise(nb.pos(), 3, 8), [(0, '#4b6b2a'), (1, '#7a9a44')]))
    roof = material('roof', '#d8d2c8', atlas='ext')
    glassm = material('glass', '#223344', atlas='glass')
    capm = material('cap', '#4d453f', atlas='cap')
    shade = material('shade', '#f0e0c0', atlas='int', emit='#ffd9a0', emit_strength=8, emit_moods=('noche',))
    leaf = material('leaf', '#4a7a30', atlas='veg')
    box(40, 0.02, 40, grass, 0, 0, 0, name='suelo', bottom=False)
    box(6, 0.15, 5, floor, 0, 0, 0, name='floor')
    # walls: outer faces stucco (ext) / inner faces paint (int) via prism with mats
    for (w, d, x, z) in [(6, .22, 0, -2.5), (6, .22, 0, 2.5), (.22, 5, -3, 0), (.22, 5, 3, 0)]:
        box(w, 2.95, d, stucco, x, 0, z, name='wall')
    wall = prism(rect(-3, 0, 3, 2.95), .22, paint, 0, 0, 2.5 - .11 - .001, holes=[arch(0, .6, 1.8, .5, bottom=.4)], name='inner', mats={'face': paint, 'edge': stucco})
    box(6.4, .25, 5.4, roof, 0, 2.95, 0, name='roof', grp='roof', bottom=True)
    box(5.6, .01, 4.6, paint, 0, 2.94, 0, name='ceil', grp='ceil', bottom=True, top=False)
    box(1.2, 1.4, .02, glassm, 0, 1.0, 2.6, kind='glass', name='glass')
    box(6, .01, .22, capm, 0, 2.951, 2.5, kind='cap', name='cap')
    cyl(.15, .2, .25, shade, 1, 2.3, 0, name='lampshade')
    lamp(1, 2.2, 0, '#ffc27a', 60, moods=('noche',), glow=(0.5, '#ffc27a'))
    b = lib.lathe([(0, 0), (.5, .2), (.6, .6), (.4, 1.0), (0, 1.15)], leaf, 4.5, 0, 3, n=12, name='bush', kind='veg')
    b['wind'] = 0.4
