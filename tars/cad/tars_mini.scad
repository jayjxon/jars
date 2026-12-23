// =====================================================================
// TARS-mini  --  first parametric frame CAD
// ---------------------------------------------------------------------
// Units: millimetres.  OpenSCAD 2021.01 or later.
//
// Render one part:
//   openscad -o stl/hip.stl -D 'part="hip"' tars_mini.scad
// or run ./render.sh (renders every part, then checks with admesh).
//
// The frame follows tars/sim/tars.xml: hip centres at (0, +-70, 228),
// foot 90x50x12 centred 206 below the hip, swing +-57 deg, lift +-20 mm
// (the sim range is +-25), asymmetric hip roll.  CAD is a first pass:
// packaging, wall thickness and joint details still need a real servo
// on the bench.
//
// part = "hip" | "leg" | "foot" | "torso" | "assembly"
// =====================================================================

part = "hip";            // [-D 'part="..."']
mirror_side = false;     // true -> right-hand hip (mirrored in Y)

/* ================= parameters ===================================== */

// --- tolerances (FDM) ---
tol       = 0.2;         // slip fit: servo bodies, shafts, pockets
press_tol = 0.1;         // press fit: bearing seats

// --- frame, from tars/sim/tars.xml ---
panel_t   = 5;           // leg panel thickness
hip_spacing = 140;       // hip centre to hip centre (sim: +-0.070)
hip_z     = 228;         // hip centre above ground (sim)
leg_len   = 200;         // hip pivot to foot mount
foot_size = [90, 50, 12]; // X, Y, Z (sim: 9x5x1.2 cm)
foot_pad_recess = 2.5;    // rubber / TPU pad pocket depth (2-3)
foot_rocker_r   = 8;      // rounded front rocker radius
battery_size = [132, 43, 25]; // 3S 5200 mAh pack, X, Y, Z

// --- servos ---
mg996r   = [40, 20, 36.5];  // body L, W, H (horn excluded)
ds3218   = [40, 20, 38.5];
servo_horn_d = 24;         // horn clearance diameter

// --- bearings ---
b608 = [8, 22, 7];          // 608ZZ: bore, OD, width

// --- hip carriage ---
// Vertical three-servo tower: roll at the top (nearest the torso), then
// swing, then lift.  The tower hangs inboard of the leg panel, which
// keeps the 140 mm sim stance.
hip_wall     = 3;
hip_flange_t = 4;
hip_d        = 46;          // X depth
hip_w         = 28;         // Y width: 5 bearing wall + servo + lip
hip_flange   = [70, 30];    // X, Y mounting ears
hip_boss     = 4;           // bearing boss on the outboard face

// --- torso shell (placeholder) ---
torso_size = [76, 140, 240]; // X depth, Y width, Z height
torso_wall = 4;
fan_size   = 30;
fan_screw_spacing = 24;
vent_slot  = [30, 3];       // long, short

/* ================= helpers ======================================== */

module rrect(size, r) {
    offset(r = r)
        square([max(size[0] - 2 * r, 0.01), max(size[1] - 2 * r, 0.01)],
               center = true);
}

module plate(size, r, h) { linear_extrude(h) rrect(size, r); }

module m3_clear(h = 20)  cylinder(d = 3.4, h = h, center = true, $fn = 24);
module m3_insert(h = 8)  cylinder(d = 4.2, h = h, center = true, $fn = 24);
module m3_head(h = 3.2)  cylinder(d = 6.4, h = h, $fn = 32);

// 608ZZ seat: axis +Z, counterbore opens at z=0 and goes down to -depth,
// 8 mm shaft bore through everything.
module b608_pocket(depth = b608[2]) {
    translate([0, 0, -depth])
        cylinder(d = b608[1] + 2 * press_tol, h = depth + 0.01, $fn = 64);
    translate([0, 0, -120])
        cylinder(d = b608[0] + 2 * tol, h = 240, $fn = 48);
}

// =====================================================================
// 1. HIP  --  three-servo tower: roll (top, nearest the torso), swing,
//    lift.  MG996R/DS3218 pockets, horn reliefs, 608ZZ at the swing
//    pivot, mounting ears on top.  Mirrorable for left/right.
// =====================================================================
// Local frame: outboard face at y = 0 (leg side), tower grows to -Y.
// z = 0 is the top of the tower; the swing pivot is at hip_swing_z.

hip_servo_clear = 20 + tol;
hip_servo       = [ds3218, mg996r, mg996r];   // roll, swing, lift (top down)
hip_bay_h       = [for (i = [0:2]) hip_servo[i][2] + tol];
hip_bay_top     = [0,
                   -(hip_bay_h[0] + hip_wall),
                   -(hip_bay_h[0] + hip_bay_h[1] + 2 * hip_wall)];
hip_len         = hip_bay_h[0] + hip_bay_h[1] + hip_bay_h[2] + 3 * hip_wall;
hip_swing_z     = hip_bay_top[1] - hip_bay_h[1] / 2;

module hip() {
    difference() {
        union() {
            // tower
            translate([0, -hip_w / 2, -hip_len / 2])
                cube([hip_d, hip_w, hip_len], center = true);
            // mounting ears on top
            translate([0, -14, 1])
                cube([hip_flange[0], hip_flange[1], hip_flange_t], center = true);
            // bearing boss (outboard face)
            translate([0, hip_boss / 2, hip_swing_z]) rotate([-90, 0, 0])
                cylinder(d = 30, h = hip_boss, $fn = 64);
        }

        // servo bays, open on the inboard face
        for (i = [0:2])
            translate([-(hip_d - 2 * hip_wall) / 2, -hip_w - 1,
                       hip_bay_top[i] - hip_bay_h[i]])
                cube([hip_d - 2 * hip_wall, hip_w - 5 + 1, hip_bay_h[i]]);

        // horn reliefs on the inboard face
        for (i = [0:2])
            translate([0, -hip_w, hip_bay_top[i] - hip_bay_h[i] / 2])
                rotate([-90, 0, 0])
                    cylinder(d = servo_horn_d + 2 * tol, h = 2, $fn = 48);

        // cable notches in the back wall
        for (i = [0:2])
            translate([-hip_d / 2 - 1, -hip_w + 1,
                       hip_bay_top[i] - hip_bay_h[i] + 3])
                cube([hip_wall + 3, 5, 8]);

        // 608ZZ at the swing pivot
        translate([0, hip_boss, hip_swing_z]) rotate([-90, 0, 0]) b608_pocket();

        // mounting holes through the ears
        for (x = [-30, 30], y = [-24, -4])
            translate([x, y, 1]) m3_clear(hip_flange_t + 4);
    }
}

module hip_part() {
    if (mirror_side) mirror([0, 1, 0]) hip();
    else             hip();
}

// =====================================================================
// 2. LEG PANEL  --  5 mm monolith slab, pivot boss, foot plate
// =====================================================================
// Local origin is the hip pivot.  The panel runs down to z = -leg_len and
// ends in a horizontal foot plate (foot top face at z = -leg_len - 6).

leg_w        = 60;
leg_boss_r   = 17;      // 608 boss OD is 34
leg_boss_half = panel_t / 2 + 6;

module leg_profile_2d() {
    hull() {
        translate([-22, 5 - 8])  circle(r = 8);
        translate([ 22, 5 - 8])  circle(r = 8);
        translate([-25, -leg_len + 6]) circle(r = 6);
        translate([ 25, -leg_len + 6]) circle(r = 6);
    }
}

module leg() {
    difference() {
        union() {
            // slab
            translate([0, panel_t / 2, 0]) rotate([90, 0, 0])
                linear_extrude(panel_t) leg_profile_2d();
            // pivot boss (608 bearings, both sides)
            translate([0, leg_boss_half, 0]) rotate([90, 0, 0])
                cylinder(d = 2 * leg_boss_r, h = 2 * leg_boss_half, $fn = 64);
            // foot plate (overlaps the slab bottom, foot top at -leg_len)
            translate([0, 0, -leg_len + 3]) cube([90, 50, 6], center = true);
            // gusset
            hull() {
                translate([0, 0, -leg_len + 8]) cube([56, panel_t, 2], center = true);
                translate([0, 0, -leg_len + 2]) cube([80, 40, 2], center = true);
            }
        }

        // pivot bore + 608 seats from both faces
        translate([0,  leg_boss_half, 0]) rotate([-90, 0, 0]) b608_pocket();
        translate([0, -leg_boss_half, 0]) rotate([ 90, 0, 0]) b608_pocket();
        // servo horn relief on the inboard face
        translate([0, -leg_boss_half - 1, 0]) rotate([-90, 0, 0])
            cylinder(d = servo_horn_d + 2 * tol, h = 2.5, $fn = 48);

        // monolith lightening slots
        for (z = [-45, -95, -145])
            translate([0, 20, z]) rotate([90, 0, 0])
                linear_extrude(40) rrect([26, 30], 5);

        // cable slot near the pivot
        translate([0, 20, -12]) rotate([90, 0, 0])
            linear_extrude(40) rrect([10, 6], 2);

        // M3 heat-set inserts for the foot (from below)
        for (x = [-32, 32], y = [-16, 16])
            translate([x, y, -leg_len]) cylinder(d = 4.2, h = 8, $fn = 24);
    }
}

// =====================================================================
// 3. FOOT  --  90 x 50 x 12 PETG core, pad recess, rounded rocker
// =====================================================================

module foot_profile_2d() {
    l = foot_size[0];
    h = foot_size[2];
    r = foot_rocker_r;
    x0 = l / 2 - r;
    polygon(concat(
        [[-l / 2, 0], [x0, 0]],
        [for (a = [-90:5:0]) [x0 + r * cos(a), r + r * sin(a)]],
        [[l / 2, h], [-l / 2 + 6, h], [-l / 2, h - 6]]
    ));
}

module foot() {
    difference() {
        intersection() {
            linear_extrude(foot_size[2]) rrect([foot_size[0], foot_size[1]], 6);
            translate([0, foot_size[1] / 2 + 1, 0]) rotate([90, 0, 0])
                linear_extrude(foot_size[1] + 2) foot_profile_2d();
        }
        // rubber / TPU pad recess from the bottom
        translate([0, 0, -1])
            linear_extrude(foot_pad_recess + 1)
                rrect([foot_size[0] - 8, foot_size[1] - 8], 4);

        // M3 clearance + head counterbore from the bottom
        for (x = [-32, 32], y = [-16, 16]) {
            translate([x, y, -1]) cylinder(d = 3.4, h = foot_size[2] + 2, $fn = 24);
            translate([x, y, -1]) cylinder(d = 6.4, h = 3.2, $fn = 32);
        }
        // toe grip grooves
        for (x = [-30:15:30])
            translate([x, 0, foot_size[2] - 2])
                cube([3, foot_size[1] - 10, 4], center = true);
    }
}

// =====================================================================
// 4. TORSO SHELL  --  placeholder: front and back slabs, battery bay
//    low, electronics bay above, chimney vents (intake low front,
//    exhaust high back) and a 30 mm fan mount.
// =====================================================================
// X = depth (front is +X), Y = width, Z = height.  The legs mount on the
// side plates at y = +-torso_size[1]/2.

torso_batt_z = -torso_size[2] / 2 + torso_wall + battery_size[2]; // battery top
torso_shelf_z = torso_batt_z + 3;
fan_z = 100;

module torso() {
    W = torso_size[1];
    D = torso_size[0];
    H = torso_size[2];

    difference() {
        union() {
            // the two slabs
            for (s = [-1, 1])
                translate([s * (D / 2 - torso_wall / 2), 0, 0])
                    cube([torso_wall, W, H], center = true);
            // bottom tray and top rim
            translate([0, 0, -H / 2 + torso_wall / 2])
                cube([D, W, torso_wall], center = true);
            translate([0, 0,  H / 2 - torso_wall / 2])
                cube([D, W, torso_wall], center = true);
            // battery shelf (back half) and side rails above it
            translate([-D / 2 + torso_wall + 15, 0, torso_shelf_z])
                cube([30, W - 2 * torso_wall, 3], center = true);
            for (s = [-1, 1])
                translate([0, s * (W / 2 - torso_wall / 2), (torso_shelf_z + H / 2) / 2])
                    cube([D - 8, torso_wall, H / 2 - torso_shelf_z],
                         center = true);
            // four corner posts
            for (x = [-1, 1], y = [-1, 1])
                translate([x * (D / 2 - 6), y * (W / 2 - 6),
                           (torso_shelf_z + H / 2) / 2])
                    cube([8, 8, H / 2 - torso_shelf_z], center = true);
            // hip mounting rails (the hip ears screw down into these)
            for (s = [-1, 1], x = [-1, 1])
                translate([x * 30, s * 52, 58])
                    cube([12, 34, 4], center = true);
            // fan boss on the inside of the back slab
            translate([-D / 2 + torso_wall + 3, 0, fan_z])
                cube([6, fan_size + 4, fan_size + 4], center = true);
            // electronics standoffs on the back slab
            for (y = [-30, 30], z = [-50, -20])
                translate([-D / 2 + torso_wall + 3, y, z]) rotate([0, 90, 0])
                    cylinder(d = 7, h = 6, $fn = 6);
        }

        // --- face window (front, high) ---
        translate([D / 2 - torso_wall / 2, 0, 70]) rotate([90, 0, 0])
            linear_extrude(torso_wall + 2) rrect([70, 36], 6);

        // --- chimney: intake slots low on the FRONT slab ---
        for (i = [0:4])
            translate([D / 2 - torso_wall / 2, 0, -105 + i * 8])
                cube([torso_wall + 2, vent_slot[0], vent_slot[1]], center = true);

        // --- chimney: exhaust slots high on the BACK slab ---
        for (i = [0:4])
            translate([-D / 2 + torso_wall / 2, 0, 55 + i * 8])
                cube([torso_wall + 2, vent_slot[0], vent_slot[1]], center = true);

        // --- 30 mm fan: opening + four M3 inserts, back slab high ---
        translate([-D / 2 + torso_wall / 2 + 1, 0, fan_z]) rotate([0, 90, 0])
            cylinder(d = fan_size - 2, h = torso_wall + 8, center = true);
        for (x = [-1, 1], z = [-1, 1])
            translate([-D / 2 + torso_wall + 2, x * fan_screw_spacing / 2,
                       fan_z + z * fan_screw_spacing / 2]) rotate([0, 90, 0])
                m3_insert(8);

        // --- battery bay: straps through the tray, side lips ---
        for (y = [-30, 30])
            translate([0, y, -H / 2 + torso_wall / 2])
                cube([50, 5, torso_wall + 2], center = true);
        for (s = [-1, 1])
            translate([0, s * (battery_size[0] / 2 + 2),
                       -H / 2 + torso_wall + 4])
                cube([battery_size[1] + 4, 3, 8], center = true);

        // --- top handle slot ---
        translate([0, 0, H / 2 - torso_wall / 2])
            cube([40, 60, torso_wall + 2], center = true);

        // --- slab assembly screws into the corner posts ---
        for (y = [-1, 1], z = [-1, 1])
            translate([D / 2 - torso_wall / 2, y * (W / 2 - 6), z * 100])
                rotate([0, 90, 0]) m3_clear(torso_wall + 4);
        for (y = [-1, 1], z = [-1, 1])
            translate([D / 2 - 9, y * (W / 2 - 6), z * 100])
                rotate([0, 90, 0]) m3_insert(10);

        // --- hip mount inserts (screw down through the hip ears) ---
        for (s = [-1, 1], x = [-30, 30], y = [-10, 10])
            translate([x, s * 52 + y, 58]) m3_insert(10);
    }
}

// =====================================================================
// ASSEMBLY (illustrative; not the final packaging)
// =====================================================================

module assembly() {
    translate([0, 0, hip_z]) {
        torso();
        for (s = [-1, 1]) {
            // hip tower inboard of the leg, swing pivot on the hip point
            translate([0, s * (torso_size[1] / 2 - 4), -hip_swing_z])
                if (s > 0) hip(); else mirror([0, 1, 0]) hip();
            translate([0, s * torso_size[1] / 2, 0]) {
                leg();
                translate([0, 0, -leg_len - foot_size[2] / 2 + 0.5]) foot();
            }
        }
    }
}

// =====================================================================
// dispatch
// =====================================================================

if      (part == "hip")      hip_part();
else if (part == "leg")      leg();
else if (part == "foot")     foot();
else if (part == "torso")    torso();
else if (part == "assembly") assembly();
else                         echo(str("unknown part: ", part));
