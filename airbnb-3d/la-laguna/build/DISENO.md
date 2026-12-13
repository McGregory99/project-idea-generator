# La Laguna villa — photoreal baked 3D build

Goal: turn the stylised 3D tour (old page `../index.html`, "v2") into a **photoreal** one, the way
archviz web tours are made: model the property in Blender (Python/bpy), path-trace the lighting with
Cycles and **bake it into textures**, one set per time of day ("mood": `dia`, `tarde`, `noche`). The
web page then shows unlit textured meshes, so it looks like a render and still runs on a phone.

The property: a one-bedroom guest apartment (Airbnb "Apartamento con porche y jardín") in San
Cristóbal de La Laguna, Tenerife. A traditional white Canarian single-storey house with a flat roof
(azotea) and a short terracotta-tile eave, a big L-shaped porch with round arches and white louvred
shutters, a private lawn garden with palms and cycas, picón (black volcanic gravel) beds, a
street-level gate with wooden steps down into the garden. Interiors: white walls with a terracotta
accent wall in the kitchen, a black accent wall behind the sofa with a gold-framed tapestry, white
glossy floor tiles inside, warm terracotta tiles on the porch, dark varnished wood doors.

**The listing photos are the ground truth.** 960 px copies:
`/tmp/claude-0/s/200574996147/scratchpad/villa/img/NN.jpg` (contact sheet: `.../scratchpad/contact.jpg`).

| area | photos |
|---|---|
| gate, steps, garden at night | 01, 02 (Buddha on the post), 03 (steps from the gate), 20, 33 |
| garden by day | 13 (lawn → porch arches), 26 (lawn, benches, back wall, steps) |
| porch | 09 (entrance double door + shutters), 10, 14, 16, 19, 23 (arches), 35 |
| wicker corner (porch) | 34 |
| living room + kitchen | 07, 11, 15, 18, 21, 22, 25, 27, 28, 30, 31, 32 |
| hall | 08, 36 |
| bathroom | 05, 06, 17 |
| bedroom | 04, 24, 29 |
| Buddha close-up | 12 |

The old page `../index.html` (v2, Three.js) holds the agreed **layout** in the same coordinates we use
here: read its sections `exterior walls`, `interior walls`, `windows, doors, shutters`, `porch`,
`roof`, `garden walls, steps, gate`, `street`, `vegetation`. Port positions from it, but model
**real** detail and proportions from the photos (v2 was a toy diorama).

## Tools

```
PY=/tmp/claude-0/s/200574996147/scratchpad/bpyenv/bin/python      # Blender 5.3 as a Python module (bpy)
cd /home/user/project-idea-generator/airbnb-3d/la-laguna
$PY -I build/preview.py --modules m_casa --cams aerea,porche_in --out /tmp/claude-0/s/200574996147/scratchpad/prev/casa --spp 24
$PY -I build/preview.py --modules m_casa --cam "2.2,1.55,4.7:-1.4,1.1,2.0:16" --out ...   # custom camera x,y,z:tx,ty,tz:lens
$PY -I build/preview.py --modules m_casa,m_interior --cams cutaway --cut ...               # roof + ceilings hidden
$PY -I build/preview.py --modules m_casa --cams none                                        # build + triangle stats only
```
Named preview cameras are in `preview.py` (`CAMS`), several match a listing photo. Previews are
path-traced (Cycles + denoise) and tone-mapped exactly like the final textures. Look at them with the
Read tool and compare with the photos. Keep renders small (960×600, 16–32 spp): the machine has 4 CPUs
shared with other agents. Never run `bake.py` (the integrator does) and never run `apt`/`pip`.

`lib.py` has the helpers (read it — it is short). `m_test.py` is a tiny example module.

## Coordinates and conventions

* WEB coordinates, metres: **x = east (right)**, **y = up**, **z = south, toward the street**. The
  house is at the north (z < 6), the garden in the middle, the street at z ≈ 20…27.
* All lib builders take `(x, y, z)` = centre in x/z and **bottom** in y, plus `ry` (rotation about
  the vertical, radians, same sense as three.js `rotation.y`). `rx`/`rz` tilt (applied before `ry`).
* `lib.V(x, y, z)` converts a web point to Blender (X = x, Y = −z, Z = y) if you build raw geometry.
* Floor levels: garden/porch ground y = 0. House floor `FL = 0.15`. Walls go up to `TOP = 2.95`
  (inside height 2.80). Street and sidewalk are **1.2 m higher** than the garden (y = 1.2).

## How the bake works (rules that follow from it)

1. Each face's **material** says which atlas it goes to: `material(..., atlas='ext')` for everything
   seen from outside (facades, porch, ground, roof, garden, street, context) and `atlas='int'` for
   everything inside the house (inner wall faces, floors, ceilings, furniture). Interior and exterior
   textures get separate exposure, so **never** use an `ext` material on an inside surface or vice
   versa. A wall box that has an outside face and an inside face needs two materials: use
   `prism(..., mats={'face': ..., 'edge': ...})`, `box(..., mats={...})` or build the two skins as
   separate thin boxes.
2. **Albedo is everything.** The bake stores diffuse colour × light. Reflections, metalness, bump and
   specular do not survive. So: `metallic=0` always; paint chrome/steel/glass-like things as the grey
   or tinted colour they *appear*; put grout lines, wood grain, fabric pattern, dirt, weathering into
   **Base Color**. Real-world albedos: white paint ≈ #e8e4dc (never pure #ffffff), black paint ≈
   #1e1e1e, grass ≈ #4a6a2c…#7a9a44.
3. Geometry detail that **casts shadow / catches light** is what reads as real: bevel edges
   (`bevel=0.005…0.02`), reveals and window recesses, sills, skirting boards, cornices, door frames,
   louvres as real slats, roof tile rows, wall copings. Prefer this over huge face counts.
4. Texture coordinates: builders write `UVMap` in **metres** (`nb.uv()`), or use world position
   (`nb.pos()`) for seamless 3D noise. Do not rely on object/generated coordinates.
5. Atlas space is finite (≈ 4096² for the whole exterior, 4096² for the interior). Do not create
   faces nobody can see: no box bottoms on the ground (`bottom=False` is the default), no faces
   buried in walls, no backs of furniture flush to a wall (when easy). Small hidden parts can use
   `dens=0.5`; far context `dens=0.1…0.3`; hero surfaces (porch floor, facade, living floor) `dens=1.2…1.5`.
6. Object kinds (`kind=` on every builder, see `lib.tag`): `bake` (default), `veg` (vegetation:
   per-vertex light, wind sway on the web; attributes `wind` 0..1 and `tex` 0/1 per vertex),
   `glass` (window/door glass: invisible during the bake, realtime glass on the web — make glass
   panes their own objects), `cap` (wall-top section caps shown only in the roof-off cutaway: a
   0.01 m slab on top of every wall, material atlas='cap', colour #4d453f), `helper` (affects light
   but is not exported).
7. Visibility groups (`grp=`): `base`, `roof` (roof slab, parapets, eave tiles, roof tank — hidden in
   the cutaway), `ceil` (interior ceilings — hidden in the cutaway). The interior must still look
   good with roof+ceilings removed: walls end cleanly at `TOP`.
8. Lights: `lib.lamp(x, y, z, colour, watts, moods=('tarde','noche'), kind='POINT'|'AREA'|'SPOT',
   glow=(size_m, '#hex'))` — a real light used by the bake only in the given moods, and optionally a
   web glow sprite. Lamp shades / bulbs: `material(..., emit='#ffd9a0', emit_strength=…,
   emit_moods=('tarde','noche'))`. Interior lights are on at `noche` (and dimmer ones at `tarde`).
9. Names: prefix your objects and materials with your module tag (`casa_`, `int_`, `jar_`, `ent_`,
   `veg_`, `amb_`) so they never collide. `lib.material(name)` returns the existing material if the
   name exists — reuse shared ones by name only when it is in your own module.
10. Your module is one file `build/m_<name>.py` exposing `build()`. It must build in < 30 s, be
    deterministic (`lib.seed(n)` at the start) and must not import other `m_*` modules. Do not edit
    `lib.py`, `bake.py`, `preview.py` or other modules; put any helper you need in your own file.
    Extra texture images (only if procedural nodes cannot do it): `build/tex/<module>_*.png`, small.

11. **No overlapping coplanar faces.** Where two solids touch or overlap with coincident faces,
    Cycles renders them black/blotchy and the web z-fights. Trim one solid so they meet without
    overlap, or offset decals/rugs/paint skins by ≥ 2 mm.
12. Other agents write other modules at the same time. To see your work in context use
    `_proxy_casa` (a plain stand-in house shell) or the real `m_casa` once it exists; if another
    module fails to build, just leave it out of `--modules`. `m_ambiente.py` (moods) is a
    placeholder that may be replaced while you work; if it breaks, run with `LL_AMB=m_ambiente_base`.

## Layout (web coordinates)

```
 z=-6.95 ── north garden wall (h 1.7) ─────────────────────────────────────────
 z=-6.5 ┌──────────── house main block x -3.7…3.7, z -6.5…2.1 ───────────┐
        │ store │ bath  │   bedroom  x 0.3…3.7, z -6.5…-1.61                │
 z=-4.95│───────┴─door──┤ door in wall x=.3 at z -4.75…-3.95               │
        │      hall     │                                                   │
 z=-3.56│──glazed door──┤ (x -3.35…-2.45)                                   │
        │ living+kitchen│  x -3.7…0.31, z -3.56…1.99  kitchen along x=-3.48 │
        │ (TV wall x=.3)├────── z=-1.61 bedroom south wall, window ───────── │
 z=1.99 └─door x -2…-0.8┘  wicker corner porch  x 0.42…3.9, z -1.5…2.1      │
        porch (terracotta) x -3.9…3.9, z 2.1…5.5, round arches on south (z 5.15–5.5),
        east (x 3.9) and west (x -3.55) sides; roof slab covers x -3.95…3.95, z -6.55…5.55
 z≈8 … 19.3  lawn (x -5.8…4.5, organic north edge), patio paving elsewhere, picón beds by the walls
 z=16…19.45  wooden steps + deck x 2.6…4.6 up to the gate (deck top y 1.16)
 z=19.6  street wall (h 2.6) with gate x 2.95…4.25; side walls x = ±6.6 (h 1.7)
 z=19.75…21.65 sidewalk (y 1.2+0.13), curb z 21.72, road z 21.8…26.5 (y 1.2), car at (-2.6, 1.2, 22.85)
```
Exact wall runs and openings (from v2): exterior walls thickness 0.22, interior 0.12.
`wallX(z, x0, x1, [(a, b, sill, head)])` = wall along x at z; `wallZ(x, z0, z1, ...)` = along z at x.
Sill/head are measured from the floor FL (0.15):
```
wallX(1.99,  -3.7, .42, [(-3.3,-2.55, 1.0, 2.15) window, (-2.0,-0.8, 0, 2.3) entrance double door])
wallZ(.31,   -1.5, 2.1, [(-.6, .6, .95, 2.15) window])
wallX(-1.61,  .2, 3.7,  [(1.5, 2.5, .95, 2.15) window])
wallZ(3.59,  -6.5, -1.5,[(-4.6,-3.4, .95, 2.15) window])
wallX(-6.39, -3.7, 3.7, [(-.45, .05, 1.25, 2.05) small bathroom window])
wallZ(-3.59, -6.5, 2.1, [(-3.2,-2.4, 1.1, 2.15) window])
interior: wallX(-3.56,-3.48,.24,[(-3.35,-2.45,0,2.15) glazed double door]); wallX(-4.95,-2.31,.24,[(-1.6,-.85,0,2.1)]);
          wallZ(-2.25,-6.28,-5.01); wallZ(.3,-6.28,-1.72,[(-4.75,-3.95,0,2.1)])
porch arcades (thickness .35, height to TOP): south: x -3.9…3.9 at z 5.15…5.5, arches centred
x = -1.95 and 1.95, half-width 1.5, spring 1.75, rise .72; east: x 3.9…(3.55) along z -1.5…5.5,
arches centred z = -0.05 and 3.1, half-width 1.3, rise .68; west: x -3.55 along z 2.1…5.5, one arch
at z 3.7 half-width 1.2, rise .62. Roll-down mosquito screens on the south-west arch and west arch.
```
The camera stops of the web tour (keep these places recognisable): aparcamiento (car, street), entrada
(gate + steps), jardín, porche comedor (table under the south-west arch), rincón de mimbre (wicker
corner, east porch), salón-cocina, pasillo, baño, dormitorio.

## Budgets

Triangles (after bevels): house shell ≤ 120k, interior ≤ 180k, garden + street + context ≤ 120k,
vegetation (kind veg) ≤ 150k (vertex count matters: it is stored per vertex). Lights: ≤ 40.

## Definition of done for a module

* Builds without errors in < 30 s; preview renders from the relevant cameras look like the photos
  (shapes, proportions, colours, materials) at a glance; nothing floating, no z-fighting (offset
  coplanar decals by ≥ 2 mm), no gaps where light leaks between walls/floor/roof.
* You looked at your own renders at least twice and fixed what was wrong.
* Return a short report: what you built, which photos you matched, preview image paths, triangle
  counts, known limitations.
