"""Layout of the forest test world (pure Python, no bpy, deterministic).

Central-European mixed forest, playable area 200 x 200 m (x, y in [-100, 100]).
Z up, metres. Yaw deg: 0 = +X (east), CCW positive. Pitch deg: positive up.
Every part places things with ground_z(x, y) so nothing floats.

Zones: a clearing around the origin, a forest edge in the south opening onto a
meadow (y < edge_y(x)), a gravel forest track from the meadow through the
clearing to the north edge, a rocky knoll in the north-west, spruce-dominated
slope in the north, beech/oak elsewhere, birch at edges.
"""

import math
import random

EXTENT = 100.0
EYE_HEIGHT = 1.6
HFOV_DEG = 60.0
RESOLUTION = (1920, 1080)
SEED = 11

# ---------------------------------------------------------------- zones
CLEARING = dict(cx=0.0, cy=0.0, rx=32.0, ry=26.0)      # ellipse, open sky
OUTCROP = dict(cx=-40.0, cy=30.0, r=14.0, height=3.5)   # rocky knoll
TRACK = [(40, -125), (38, -70), (31, -45), (21, -20), (12, -5), (4, 12),   # gravel track polyline
         (-2, 26), (-6, 45), (-11, 70), (-16, 100), (-18, 125)]
TRACK_WIDTH = 3.6
TRACK_CLEAR = 3.2          # no trunks within this distance of the centre line
TRACK_GAP = 5.5            # final trees list keeps this distance, so the track has an open canopy strip


def edge_y(x):
    """Forest edge: forest north of this line, meadow south of it."""
    return -66.0 + 4.0 * math.sin(0.07 * x) + 2.5 * math.sin(0.19 * x + 1.0)


def in_clearing(x, y, margin=0.0):
    c = CLEARING
    return ((x - c["cx"]) / (c["rx"] + margin)) ** 2 + ((y - c["cy"]) / (c["ry"] + margin)) ** 2 <= 1.0


def clearing_dist(x, y):
    """Approximate signed distance to the clearing border (negative inside)."""
    c = CLEARING
    k = math.hypot((x - c["cx"]) / c["rx"], (y - c["cy"]) / c["ry"])
    return (k - 1.0) * min(c["rx"], c["ry"])


def track_dist(x, y):
    best = 1e9
    for (x0, y0), (x1, y1) in zip(TRACK, TRACK[1:]):
        dx, dy = x1 - x0, y1 - y0
        t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return best


def ground_z(x, y):
    """Terrain height in m (gentle relief, flatter clearing/meadow, knoll, north slope)."""
    base = (0.9 * math.sin(0.045 * x + 0.3) * math.cos(0.038 * y)
            + 0.6 * math.sin(0.09 * x + 0.11 * y + 1.7)
            + 0.25 * math.sin(0.21 * x - 0.17 * y))
    z = base + max(0.0, y - 35.0) * 0.06
    o = OUTCROP
    z += o["height"] * math.exp(-((x - o["cx"]) ** 2 + (y - o["cy"]) ** 2) / (2 * (o["r"] * 0.8) ** 2))
    # flatten the clearing and the meadow
    cd = clearing_dist(x, y)
    if cd < 6.0:
        w = min(1.0, max(0.0, (6.0 - cd) / 10.0))
        z = z * (1 - 0.7 * w)
    ed = y - edge_y(x)
    if ed < 0:
        z = z * max(0.35, 1.0 + ed / 25.0)
    # the track is slightly cut into the terrain
    td = track_dist(x, y)
    if td < TRACK_WIDTH:
        z -= 0.12 * (1 - td / TRACK_WIDTH)
    return z


# ---------------------------------------------------------------- explicit features
HUNTING_STAND = dict(name="hunting_stand_01", x=27.0, y=15.0, yaw=215.0,   # faces into the clearing
                     platform_z=4.0, cabin=(2.0, 2.0, 2.0))
STAND_GAP_R = 9.0          # no trees within this radius of the stand
HUT = dict(name="hut_01", x=33.5, y=-52.0, yaw=110.0, w=4.0, d=3.0, h=2.4)  # woodcutter hut by the track
TRUNK_CLUSTER = dict(cx=-18.0, cy=-30.0, n=4, spread=1.3, species="beech", height=(24, 28))
OUTCROP_ROCKS = [  # big mossy rocks on the knoll: (dx, dy, scale, yaw) relative to OUTCROP
    (0, 0, 4.5, 10), (4.5, 2.0, 3.2, 80), (-3.5, 3.5, 3.6, 200), (2.0, -4.0, 2.6, 140),
    (-5.0, -2.0, 2.4, 300), (7.0, -1.5, 1.8, 40),
]
SPECIES = ("beech", "oak", "spruce", "pine", "birch", "snag")


def _species_for(rng, x, y):
    if math.hypot(x - OUTCROP["cx"], y - OUTCROP["cy"]) < OUTCROP["r"] + 4:
        table = (("pine", .45), ("birch", .2), ("oak", .3), ("spruce", .05))
    elif y - edge_y(x) < 12 or clearing_dist(x, y) < 8:
        table = (("birch", .3), ("oak", .25), ("beech", .3), ("spruce", .15))
    elif y > 45:
        table = (("spruce", .6), ("beech", .25), ("birch", .08), ("pine", .07))
    else:
        table = (("beech", .45), ("oak", .25), ("spruce", .2), ("birch", .1))
    r, acc = rng.random(), 0.0
    for name, p in table:
        acc += p
        if r <= acc:
            return name
    return table[-1][0]


def _height_for(rng, species, x, y):
    edge = y - edge_y(x) < 8 or clearing_dist(x, y) < 5
    r = rng.random()
    if r < (0.35 if edge else 0.15):
        h = rng.uniform(5, 10)          # young
    elif r < (0.6 if edge else 0.4):
        h = rng.uniform(10, 18)         # mid
    else:
        h = rng.uniform(18, 30)         # canopy
    if species == "birch":
        h = min(h, 22.0)
    if species == "spruce":
        h *= 1.08
    return round(h, 1)


def _blocked(x, y):
    if in_clearing(x, y, margin=1.0):
        return True
    if y < edge_y(x) + 0.5:
        return True
    if track_dist(x, y) < TRACK_CLEAR:
        return True
    for f in (HUNTING_STAND, HUT):
        if math.hypot(x - f["x"], y - f["y"]) < 5.0:
            return True
    if math.hypot(x - TRUNK_CLUSTER["cx"], y - TRUNK_CLUSTER["cy"]) < 4.0:
        return True
    if math.hypot(x - OUTCROP["cx"], y - OUTCROP["cy"]) < 7.5:
        return True
    return False


def trees():
    """Seeded dart-throwing scatter (min spacing 4.2 m) + explicit trunk cluster.

    Returns a list of dicts: name, species, x, y, z, height, yaw, variant (0-3), dead.
    """
    rng = random.Random(SEED)
    cell = 4.2
    grid = {}
    pts = []
    for _ in range(60000):
        x, y = rng.uniform(-EXTENT, EXTENT), rng.uniform(-EXTENT, EXTENT)
        if _blocked(x, y):
            continue
        gx, gy = int(x // cell), int(y // cell)
        if any(math.hypot(x - px, y - py) < cell
               for i in (-1, 0, 1) for j in (-1, 0, 1) for px, py in grid.get((gx + i, gy + j), ())):
            continue
        # thin out a little so the canopy has natural gaps (~ 1 tree per 30-35 m2)
        if rng.random() < 0.18:
            continue
        grid.setdefault((gx, gy), []).append((x, y))
        pts.append((x, y))
    out = []
    for i, (x, y) in enumerate(pts, 1):
        sp = "snag" if rng.random() < 0.04 else _species_for(rng, x, y)
        h = rng.uniform(6, 17) if sp == "snag" else _height_for(rng, sp, x, y)
        out.append(dict(name=f"tree_{i:04d}", species=sp, x=round(x, 2), y=round(y, 2),
                        z=round(ground_z(x, y), 3), height=round(h, 1), yaw=round(rng.uniform(0, 360), 1),
                        variant=rng.randrange(4), dead=sp == "snag"))
    # open the sky behind the hunting stand so its cabin is partly seen against the sky
    # (filter after generation: every other tree keeps its name and properties)
    hs = HUNTING_STAND
    out = [t for t in out if math.hypot(t["x"] - hs["x"], t["y"] - hs["y"]) >= STAND_GAP_R]
    # wider canopy gap over the track (the dart throw only keeps TRACK_CLEAR = trunk clearance)
    out = [t for t in out if track_dist(t["x"], t["y"]) >= TRACK_GAP]
    c = TRUNK_CLUSTER
    for k in range(c["n"]):
        a = 2 * math.pi * k / c["n"] + 0.4
        x, y = c["cx"] + c["spread"] * math.cos(a), c["cy"] + c["spread"] * math.sin(a)
        out.append(dict(name=f"tree_cluster_{k + 1:02d}", species=c["species"], x=round(x, 2), y=round(y, 2),
                        z=round(ground_z(x, y), 3), height=round(rng.uniform(*c["height"]), 1),
                        yaw=round(rng.uniform(0, 360), 1), variant=k % 4, dead=False))
    return out


def fallen_logs():
    rng = random.Random(SEED + 1)
    out = []
    while len(out) < 28:
        x, y = rng.uniform(-95, 95), rng.uniform(-62, 95)
        if in_clearing(x, y, -3) or track_dist(x, y) < 4 or y < edge_y(x) - 4:
            continue
        out.append(dict(name=f"log_{len(out) + 1:02d}", x=round(x, 2), y=round(y, 2), z=round(ground_z(x, y), 3),
                        yaw=round(rng.uniform(0, 180), 1), length=round(rng.uniform(4, 14), 1),
                        diameter=round(rng.uniform(0.25, 0.6), 2)))
    return out


def rocks():
    rng = random.Random(SEED + 2)
    out = []
    o = OUTCROP
    for i, (dx, dy, s, yaw) in enumerate(OUTCROP_ROCKS, 1):
        x, y = o["cx"] + dx, o["cy"] + dy
        out.append(dict(name=f"rock_outcrop_{i:02d}", x=x, y=y, z=round(ground_z(x, y), 3), scale=s, yaw=yaw))
    while len(out) < len(OUTCROP_ROCKS) + 40:
        x, y = rng.uniform(-95, 95), rng.uniform(-70, 95)
        if in_clearing(x, y, -2) or track_dist(x, y) < 3:
            continue
        out.append(dict(name=f"rock_{len(out) - len(OUTCROP_ROCKS) + 1:02d}", x=round(x, 2), y=round(y, 2),
                        z=round(ground_z(x, y), 3), scale=round(rng.uniform(0.4, 1.4), 2),
                        yaw=round(rng.uniform(0, 360), 1)))
    return out


def understory_density(x, y):
    """0..1: bushes/ferns are densest at the forest edge, clearing border and track side."""
    if y < edge_y(x) - 2:
        return 0.15                                  # meadow: a few scattered shrubs
    d = min(abs(y - edge_y(x)), abs(clearing_dist(x, y)), track_dist(x, y))
    if in_clearing(x, y, -4):
        return 0.05
    return max(0.25, 1.0 - d / 14.0)


# ---------------------------------------------------------------- cameras
def _cam(name, x, y, yaw, pitch, description):
    return dict(name=name, x=x, y=y, z=round(ground_z(x, y) + EYE_HEIGHT, 3), yaw=yaw, pitch=pitch,
                description=description)


CAMERAS = [
    _cam("cam_clearing_center", 0.0, -4.0, 90, 37,
         "centre of the clearing, looking up at the northern tree line (crowns against open sky)"),
    _cam("cam_clearing_edge", -27.0, -8.0, 8, 18,
         "west edge of the clearing, looking across to the far tree line and the hunting stand"),
    _cam("cam_path", -5.0, 40.0, 98, 28,
         "on the forest track north of the clearing, looking along the canopy gap"),
    _cam("cam_forest_edge", -20.0, -98.0, 50, 14,
         "on the meadow 27 m south of the forest edge, looking north-east along the edge (crowns against the sky, a strip of meadow)"),
    _cam("cam_under_canopy", 70.0, 32.0, 270, 66,
         "deep in the beech/oak stand, looking up through gaps in the canopy"),
    _cam("cam_hunting_stand", 7.0, 15.0, 0, 16,
         "clearing, 20 m west of the hunting stand, looking east at it (full-hide cabin, sky gap behind it)"),
]
