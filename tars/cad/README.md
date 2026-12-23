# TARS-mini frame CAD (first pass)

Parametric OpenSCAD for the TARS-mini walking robot. One file,
`tars_mini.scad`, exports four parts plus an illustrative assembly. The
frame is derived from `tars/sim/tars.xml`: hip centres at
`(0, +-70, 228) mm`, foot `90 x 50 x 12 mm` centred 206 mm below the hip,
swing `+-57 deg`, lift `+-20 mm` (the sim range is `+-25`), asymmetric
hip roll.

## Render

Headless, one part at a time:

```bash
nix shell nixpkgs#openscad -c openscad -o stl/hip.stl -D 'part="hip"' tars_mini.scad
```

or everything at once (renders the four parts, then checks the STLs):

```bash
nix shell nixpkgs#openscad -c ./render.sh
```

`part` is `hip`, `leg`, `foot`, `torso` or `assembly`. `mirror_side = true`
mirrors the hip for the right leg.

## Parts

| Part | File | Bounding box (mm) | Volume |
|---|---|---|---|
| `hip` | `stl/hip.stl` | 70 x 35 x 124.1 | 60.1 cm3 (~74 g PETG) |
| `leg` | `stl/leg.stl` | 90 x 50 x 217 | 83.4 cm3 (~103 g) |
| `foot` | `stl/foot.stl` | 90 x 50 x 12 | 40.9 cm3 (~50 g solid) |
| `torso` | `stl/torso.stl` | 76 x 140 x 240 | 486 cm3 (~600 g) |
| `assembly` | `stl/assembly.stl` | 90 x 190 x 325.5 | - |

Volumes are solid-envelope numbers; slicer infill brings the printed mass
down (the foot especially - it is a solid block apart from the pad recess).
The placeholder torso is the heaviest part and needs lightening before it
is worth printing.

## What each part is

- **Hip** - vertical three-servo tower: roll at the top (nearest the
  torso), then swing, then lift. Each bay is the servo body plus
  `tol`, open on the inboard face, with a 24 mm horn relief and a cable
  notch. A 608ZZ seat sits on the outboard face at the swing pivot, with
  a 4 mm bearing boss, and a 70 x 30 mm ear plate on top.
- **Leg** - 5 mm monolith slab, 60 mm wide, from the hip pivot down
  200 mm, with three lightening slots, a cable slot, a double 608ZZ pivot
  boss, and a 90 x 50 mm foot plate (4x M3 heat-set inserts).
- **Foot** - 90 x 50 x 12 mm PETG core, rounded front rocker (R8), 2.5 mm
  recess for a rubber/TPU pad, four M3 counterbored holes, toe grooves.
- **Torso** - placeholder shell: front and back slabs (4 mm), bottom
  tray, top rim, corner posts, side rails. Battery bay low (132 x 43 x
  25 pack, strap slots, side lips), electronics bay above it. Chimney
  vents: intake slots low on the front slab, exhaust slots high on the
  back slab, opposite faces. 30 mm fan mount with four M3 inserts on the
  back slab.

## Parameters (top of `tars_mini.scad`)

`tol` (0.2 FDM slip fit), `press_tol` (0.1 bearing press), `panel_t`,
`hip_spacing`, `hip_z`, `leg_len`, `foot_size`, `foot_pad_recess`,
`foot_rocker_r`, `battery_size`, `mg996r` / `ds3218` servo bodies,
`servo_horn_d`, `b608`, hip wall/thickness/flange, `torso_size`,
`torso_wall`, `fan_size` / `fan_screw_spacing`, `vent_slot`.

## Verified

- All four parts and the assembly render headless with OpenSCAD
  (`Simple: yes`, no CGAL warnings).
- Every STL is edge-manifold/watertight and has non-zero volume
  (`check_stl.py`; `admesh` is not packaged in this nixpkgs).
- Foot outline is exactly 90 x 50 x 12, and the assembly reproduces the
  sim's 140 mm hip spacing and 206 mm hip-to-foot-centre drop.

## Needs a printer and real hardware

- Servo fit: pockets use the BOM's nominal MG996R 40 x 20 x 36.5 and
  DS3218 40 x 20 x 38.5 bodies - measure a real servo before printing.
- Bearing press fit (608ZZ nominal 8/22/7).
- Servo orientation: all bays are one envelope with the horn to the
  inboard face; the roll/lift linkages are not modelled yet, and the
  swing servo would need a wider Y bay (~43 mm) to point its shaft at the
  swing axis. This is the biggest open item.
- Hinges/linkages, screw lengths, PETG overhangs and bridging, strength
  under load, thermal behaviour of the vent layout, real battery fit,
  and balance (the pack sits low, but the mass budget is not closed).
