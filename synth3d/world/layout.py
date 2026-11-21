"""Fixed layout of the village world (pure data, no bpy).

Units m, Z up, origin at the centre, ground z = 0 inside the playable extent.
Yaw deg: 0 = +X (east), counter-clockwise positive (90 = +Y north).
Pitch deg: positive = looking up. Every part module reads its positions here,
so parts never overlap each other.
"""

EXTENT = 125.0            # playable area is [-EXTENT, EXTENT] in x and y
EYE_HEIGHT = 1.6
HFOV_DEG = 60.0
RESOLUTION = (1920, 1080)
SEED = 7

# ---------------------------------------------------------------- streets
# rect = (xmin, ymin, xmax, ymax)
ROADS = {
    "road_main": (-EXTENT, -3.5, EXTENT, 3.5),
    "road_side": (26.5, -EXTENT, 33.5, -3.5),
    "parking_lot": (38.0, -40.0, 60.0, -10.0),
}
SIDEWALKS = {                      # raised 0.12 m, paving stones
    "sidewalk_main_n": (-EXTENT, 3.5, EXTENT, 5.5),
    "sidewalk_main_s_w": (-EXTENT, -5.5, 26.5, -3.5),
    "sidewalk_main_s_e": (33.5, -5.5, EXTENT, -3.5),
    "sidewalk_side_w": (24.5, -EXTENT, 26.5, -5.5),
    "sidewalk_side_e": (33.5, -EXTENT, 35.5, -5.5),
}
CURB_HEIGHT = 0.12
LANE_MARKINGS = [  # dashed centre lines: (x0, y0, x1, y1)
    (-EXTENT, 0.0, EXTENT, 0.0),
    (30.0, -EXTENT, 30.0, -4.0),
]
DRIVEWAYS = [  # gravel, rect
    (-63.5, 5.5, -60.5, 14.0), (8.5, 5.5, 11.5, 12.0), (-58.0, -13.0, -55.0, -5.5),
]
FIELD = (-EXTENT, -EXTENT, -45.0, -37.0)          # meadow, own grass tint
LAWNS = [  # gardens, rect
    (-108, 5.5, -84, 34), (-84, 5.5, -60, 34), (-60, 5.5, -37, 34), (-37, 5.5, -13, 34),
    (-13, 5.5, 22, 34), (40, 5.5, 85, 40),
    (-100, -32, -70, -6.8), (-70, -32, -40, -6.8), (-20, -32, 22, -6.8),
    (-30, -58, -2, -34),  # grove
]

# ---------------------------------------------------------------- buildings
# x, y = footprint centre; w along X, d along Y; floors of 2.8 m (0.5 = attic)
# roof: gable_x (ridge along X), gable_y, hip, flat. wall: material key.
HOUSES = [
    dict(name="house_01", x=-95, y=17, w=10, d=9, floors=1.5, roof="gable_x", wall="plaster_white", chimney=True),
    dict(name="house_02", x=-72, y=18, w=12, d=10, floors=2, roof="hip", wall="brick"),
    dict(name="house_03", x=-48, y=16, w=9, d=9, floors=1, roof="flat", wall="plaster_grey"),
    dict(name="house_04", x=-25, y=18, w=11, d=12, floors=2, roof="gable_y", wall="plaster_ochre", chimney=True),
    dict(name="house_05", x=0, y=17, w=10, d=10, floors=2.5, roof="gable_x", wall="plaster_salmon", chimney=True),
    dict(name="house_06", x=-85, y=-17, w=10, d=9, floors=1.5, roof="gable_x", wall="brick", chimney=True),
    dict(name="house_07", x=-55, y=-17, w=12, d=10, floors=2, roof="flat", wall="plaster_white"),
    dict(name="house_08", x=-5, y=-17, w=10, d=11, floors=2, roof="hip", wall="plaster_ochre"),
]
APARTMENT = dict(name="apartment_01", x=60, y=25, w=24, d=12, floors=4, roof="flat",
                 wall="plaster_grey", balconies="south")
GARAGES = [
    dict(name="garage_01", x=-62, y=17, w=3.6, d=6.0, door="south"),
    dict(name="garage_02", x=10, y=15, w=3.6, d=6.0, door="south"),
]
SHEDS = [
    dict(name="shed_01", x=-80, y=-28, w=3.0, d=2.5),
    dict(name="shed_02", x=6, y=-29, w=2.6, d=2.2),
]
BUS_STOP = dict(name="bus_stop_01", x=70, y=-6.9, w=3.2, d=1.5, yaw=0)  # opens to the street (north)

# ---------------------------------------------------------------- props
CARS = [  # x, y, yaw (deg, car nose direction), colour
    dict(name="car_01", x=42, y=-19, yaw=90, color=(0.55, 0.05, 0.04)),
    dict(name="car_02", x=45, y=-19, yaw=90, color=(0.75, 0.75, 0.78)),
    dict(name="car_03", x=51, y=-19, yaw=-90, color=(0.05, 0.08, 0.18)),
    dict(name="car_04", x=-61, y=10, yaw=-90, color=(0.12, 0.12, 0.12)),  # on a driveway
]
COVERED_CAR = dict(name="car_covered_01", x=42, y=-34, yaw=90)
STREET_LAMPS = (  # Poly Haven street_lamp_01 scaled to ~5.5 m
    [dict(name=f"lamp_n_{i:02d}", x=x, y=5.0, yaw=-90) for i, x in enumerate(range(-110, 121, 30), 1)]
    + [dict(name=f"lamp_s_{i:02d}", x=x, y=-5.0, yaw=90) for i, x in enumerate((-95, -35, 45, 95), 1)]
)
GARDEN_LAMPS = [dict(name="lamp_garden_01", x=-30, y=8.5, yaw=0), dict(name="lamp_garden_02", x=-50, y=-9, yaw=0)]
BENCHES = [dict(name="bench_01", x=-28, y=30, yaw=-90), dict(name="bench_02", x=-60, y=-28, yaw=90)]
BUS_STOP_SEAT = dict(name="bench_bus_stop", x=70, y=-7.2, yaw=0)
TRASH_CANS = [dict(name="trash_can_01", x=67.5, y=-6.0, yaw=0), dict(name="trash_can_02", x=-64, y=6.2, yaw=0)]
UTILITY_BOXES = [dict(name="utility_box_01", x=24.0, y=-6.3, yaw=0), dict(name="utility_box_02", x=-40, y=6.2, yaw=180)]

# Power lines: poles 9 m (crossarm at 8.4 m, 3 conductors), wires between neighbours.
POWER_LINES = {
    "main": [(x, -6.2) for x in (-120, -85, -50, -15, 20, 55, 90, 120)],
    "side": [(36.2, y) for y in (-6.2, -40, -75, -110)],
}
POLE_HEIGHT = 9.0
CROSSARM_Z = 8.4
WIRE_SAG = (0.35, 0.6)
WIRE_RADIUS = 0.012
SERVICE_DROPS = [  # (line, pole index, target house name, attach point x, y, z)
    ("main", 3, "house_08", -5.0, -11.5, 5.0),
    ("main", 2, "house_07", -55.0, -12.0, 5.2),
    ("main", 3, "house_04", -25.0, 12.0, 5.0),
]

# Fences / hedges: polylines [(x, y), ...]
PICKET_FENCES = [  # wooden, 1.1 m, see-through; a 1.2 m gate gap in the middle of each run
    [(-107, 6.2), (-85, 6.2)], [(-83, 6.2), (-65, 6.2)], [(-59, 6.2), (-38, 6.2)],
    [(-36, 6.2), (-14, 6.2)], [(-12, 6.2), (7, 6.2)], [(13, 6.2), (21, 6.2)],
    [(-99, -6.8), (-71, -6.8)], [(-69, -6.8), (-59, -6.8)], [(-19, -6.8), (21, -6.8)],
]
CHAINLINK_FENCES = [[(60.5, -10.0), (60.5, -40.5), (37.5, -40.5)]]
HEDGES = [  # (polyline, height, thickness)
    ([(-84, 8), (-84, 34)], 1.6, 0.8), ([(-37, 8), (-37, 34)], 1.4, 0.8),
    ([(-108, 34.5), (22, 34.5)], 1.8, 1.0), ([(-70, -9), (-70, -32)], 1.5, 0.8),
    ([(-125, -36.2), (-45, -36.2)], 1.7, 1.2),  # field hedgerow
    ([(-45, -36.2), (-45, -125)], 1.7, 1.2),
]

# ---------------------------------------------------------------- vegetation
# species: linden/oak = island_tree_02, birch/fruit = tree_small_02,
# fir_a/b/c = fir_sapling_medium variants, pine = pine_sapling_small_a.
# height = target height in m (template is scaled uniformly).
TREES = [
    # front gardens / street trees
    dict(name="tree_01", species="linden", x=-105, y=9.5, height=11),
    dict(name="tree_02", species="linden", x=-58, y=9.0, height=12),
    dict(name="tree_03", species="birch", x=-34, y=10.0, height=9),
    dict(name="tree_04", species="linden", x=14, y=9.5, height=10),
    dict(name="tree_05", species="linden", x=36, y=12.0, height=13),
    dict(name="tree_06", species="birch", x=82, y=12.0, height=9),
    # back gardens north
    dict(name="tree_07", species="fir_a", x=-90, y=28, height=11),
    dict(name="tree_08", species="birch", x=-68, y=30, height=8),
    dict(name="tree_09", species="linden", x=-46, y=27, height=10),
    dict(name="tree_10", species="fir_b", x=-20, y=31, height=10),
    dict(name="tree_11", species="birch", x=6, y=29, height=8),
    dict(name="tree_12", species="fir_a", x=44, y=33, height=12),
    dict(name="tree_13", species="linden", x=79, y=31, height=11),
    # south gardens
    dict(name="tree_14", species="birch", x=-95, y=-26, height=8),
    dict(name="tree_15", species="fir_c", x=-64, y=-27, height=8),
    dict(name="tree_16", species="linden", x=-40, y=-22, height=11),
    dict(name="tree_17", species="birch", x=10, y=-23, height=9),
    # grove (camera cam_under_trees stands at (-15, -45))
    dict(name="tree_18", species="linden", x=-21, y=-41, height=12),
    dict(name="tree_19", species="linden", x=-10, y=-39.5, height=13),
    dict(name="tree_20", species="birch", x=-8.5, y=-47, height=10),
    dict(name="tree_21", species="linden", x=-17, y=-51, height=12),
    dict(name="tree_22", species="birch", x=-24, y=-48, height=9),
    dict(name="tree_23", species="linden", x=-12, y=-55, height=11),
    # field edge / hedgerow
    dict(name="tree_24", species="linden", x=-110, y=-37, height=12),
    dict(name="tree_25", species="fir_a", x=-76, y=-38, height=10),
    dict(name="tree_26", species="birch", x=-55, y=-37.5, height=9),
    dict(name="tree_27", species="birch", x=57, y=-12.5, height=8),
    # small garden conifers
    dict(name="tree_28", species="pine", x=-100, y=27, height=3.0),
    dict(name="tree_29", species="pine", x=-50, y=-27, height=2.6),
    dict(name="tree_30", species="pine", x=1, y=-27, height=3.2),
]
BUSHES = [  # Poly Haven shrub_02 variants a-d / shrub_04
    (-100, 11), (-90, 11.5), (-77, 12), (-52, 11), (-44, 11), (-30, 12.5), (-18, 11), (5, 11.5),
    (-92, -11), (-78, -12), (-62, -11), (-48, -11.5), (-12, -11), (2, -12), (15, -12),
    (48, 16), (72, 16), (-28, -36), (-6, -36), (60, -38),
]
GRASS_PATCH_RADIUS = 25.0   # dense blade instances within this radius of each camera

# ---------------------------------------------------------------- horizon
HILLS_INNER_R = 220.0
HILLS_OUTER_R = 900.0
FOREST_BAND_R = (240.0, 420.0)

# ---------------------------------------------------------------- cameras
CAMERAS = [
    dict(name="cam_street", x=-70, y=-4.6, yaw=8, pitch=10,
         description="south sidewalk, looking east along the main street: houses, lamps, power line, street trees"),
    dict(name="cam_garden", x=-38, y=40, yaw=-60, pitch=14,
         description="north back garden, looking south-east over house_04 roof: tree, fence, hedge"),
    dict(name="cam_under_trees", x=-15, y=-45, yaw=30, pitch=40,
         description="inside the grove, looking up through the crowns (sky through leaf gaps)"),
    dict(name="cam_field", x=-95, y=-95, yaw=45, pitch=6,
         description="open meadow, looking north-east at the village edge: hedgerow trees, far houses, power line"),
    dict(name="cam_parking", x=48, y=-32, yaw=95, pitch=14,
         description="parking lot, looking north toward the apartment block: cars, chain-link fence, wires"),
    dict(name="cam_junction", x=22, y=-9, yaw=50, pitch=18,
         description="T-junction, looking north-east: apartment block, lamps, wires across the sky"),
]
