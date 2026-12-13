"""Throw-away PROXY of the house shell (plain walls with openings, floors, ceilings, roof, porch arches)
so other modules can be previewed in context before m_casa exists. Not part of the final build.
Use: preview.py --modules _proxy_casa,m_salon ...   (never together with m_casa)."""
import lib
from lib import box, prism, rect, arch, material

FL, TOP, WT, IT = 0.15, 2.95, 0.22, 0.12


def wall_x(z, x0, x1, t, ops, mo, mi):
    """wall along x at z; openings (a, b, sill, head) measured from FL. mo = material z+ side (outside for
    south walls), mi = other side."""
    holes = [rect(a, FL + s if s > 0 else -0.01, b, FL + h) for (a, b, s, h) in ops]
    return prism(rect(x0, 0, x1, TOP), t, mo, 0, 0, z, holes=holes, mats={'face': mo, 'edge': mo}, name='pxy_w')


def build():
    lib.seed(1)
    st = material('pxy_stucco', '#ece6dc', atlas='ext')
    pt = material('pxy_paint', '#eeebe5', atlas='int')
    fl = material('pxy_floor', atlas='int', base=lambda nb: nb.brick(nb.uv(), '#e9e6e0', '#dcd8d1', '#bdb7ae', w=.45, h=.45, offset=0, mortar_size=.004))
    tc = material('pxy_terracotta', atlas='ext', base=lambda nb: nb.brick(nb.uv(), '#b8653a', '#c97a4a', '#d9c6a8', w=.33, h=.33, offset=0, mortar_size=.008))
    rf = material('pxy_roof', '#cfc8bc', atlas='ext')
    cap = material('pxy_cap', '#4d453f', atlas='cap')
    # floors
    box(7.4, FL, 8.6, fl, 0, 0, -2.2, name='pxy_floor')
    box(7.8, .12, 3.4, tc, 0, 0, 3.8, name='pxy_porch')
    box(3.48, .12, 3.6, tc, 2.16, 0, .3, name='pxy_porch2')
    # exterior walls (single material each side is approximated: ext outside via separate skins)
    def wx(z, x0, x1, ops, out_sign):
        holes = [rect(a, FL + s if s > 0 else -0.01, b, FL + h) for (a, b, s, h) in ops]
        prism(rect(x0, 0, x1, TOP), WT - .02, pt, 0, 0, z - out_sign * .01, holes=holes, name='pxy_wi', mats={'face': pt, 'edge': st})
        prism(rect(x0, 0, x1, TOP), .02, st, 0, 0, z + out_sign * (WT / 2 - .01), holes=holes, name='pxy_wo')
        box(x1 - x0, .01, WT, cap, (x0 + x1) / 2, TOP, z, kind='cap', name='pxy_cap')

    def wz(x, z0, z1, ops, out_sign):
        # build along x then rotate: local u = -z
        holes = [rect(-b, FL + s if s > 0 else -0.01, -a, FL + h) for (a, b, s, h) in ops]
        prism(rect(-z1, 0, -z0, TOP), WT - .02, pt, x - out_sign * .01, 0, 0, ry=lib.PI / 2, holes=holes, name='pxy_wi', mats={'face': pt, 'edge': st})
        prism(rect(-z1, 0, -z0, TOP), .02, st, x + out_sign * (WT / 2 - .01), 0, 0, ry=lib.PI / 2, holes=holes, name='pxy_wo')
        box(WT, .01, z1 - z0, cap, x, TOP, (z0 + z1) / 2, kind='cap', name='pxy_cap')
    wx(1.99, -3.7, .42, [(-3.3, -2.55, 1, 2.15), (-2, -.8, 0, 2.3)], +1)
    wz(.31, -1.5, 2.1, [(-.6, .6, .95, 2.15)], +1)
    wx(-1.61, .2, 3.7, [(1.5, 2.5, .95, 2.15)], +1)
    wz(3.59, -6.5, -1.5, [(-4.6, -3.4, .95, 2.15)], +1)
    wx(-6.39, -3.7, 3.7, [(-.45, .05, 1.25, 2.05)], -1)
    wz(-3.59, -6.5, 2.1, [(-3.2, -2.4, 1.1, 2.15)], -1)
    # interior walls

    def ix(z, x0, x1, ops):
        holes = [rect(a, FL + s if s > 0 else -0.01, b, FL + h) for (a, b, s, h) in ops]
        prism(rect(x0, 0, x1, TOP), IT, pt, 0, 0, z, holes=holes, name='pxy_iw')
        box(x1 - x0, .01, IT, cap, (x0 + x1) / 2, TOP, z, kind='cap', name='pxy_cap')

    def iz(x, z0, z1, ops):
        holes = [rect(-b, FL + s if s > 0 else -0.01, -a, FL + h) for (a, b, s, h) in ops]
        prism(rect(-z1, 0, -z0, TOP), IT, pt, x, 0, 0, ry=lib.PI / 2, holes=holes, name='pxy_iw')
        box(IT, .01, z1 - z0, cap, x, TOP, (z0 + z1) / 2, kind='cap', name='pxy_cap')
    ix(-3.56, -3.48, .24, [(-3.35, -2.45, 0, 2.15)])
    ix(-4.95, -2.31, .24, [(-1.6, -.85, 0, 2.1)])
    iz(-2.25, -6.28, -5.01, [])
    iz(.3, -6.28, -1.72, [(-4.75, -3.95, 0, 2.1)])
    # ceilings + roof
    box(7.2, .02, 8.4, pt, 0, TOP - .02, -2.2, name='pxy_ceil', grp='ceil', bottom=True, top=False)
    box(7.9, .25, 12.1, rf, 0, TOP, -.5, name='pxy_roof', grp='roof', bottom=True)
    # porch arcades
    prism(rect(-3.9, 0, 3.9, TOP), .35, st, 0, 0, 5.325, holes=[arch(-1.95, 1.5, 1.75, .72, -.01), arch(1.95, 1.5, 1.75, .72, -.01)], name='pxy_arc_s')
    prism(rect(-5.5, 0, 1.5, TOP), .35, st, 3.725, 0, 0, ry=lib.PI / 2, holes=[arch(-3.1, 1.3, 1.75, .68, -.01), arch(.05, 1.3, 1.75, .68, -.01)], name='pxy_arc_e')
    prism(rect(-5.5, 0, -2.1, TOP), .35, st, -3.725, 0, 0, ry=lib.PI / 2, holes=[arch(-3.7, 1.2, 1.75, .62, -.01)], name='pxy_arc_w')
    # ground
    g = material('pxy_ground', '#7a8a55', atlas='ext')
    box(13.2, .02, 26.4, g, 0, 0, 6.3, name='pxy_ground')
