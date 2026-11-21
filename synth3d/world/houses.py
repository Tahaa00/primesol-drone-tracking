"""Village buildings, modeled in metres around each footprint centre."""

import math
from dataclasses import dataclass

import bmesh

import common
import layout


PREVIEW_CAMERAS = [
    dict(name="street_north", x=-30, y=-2, yaw=80, pitch=8),
    dict(name="street_south", x=-60, y=2, yaw=-70, pitch=8),
    dict(name="apartment", x=40, y=-8, yaw=60, pitch=12),
    dict(name="north_row", x=-25, y=-40, yaw=90, pitch=4),
    dict(name="garage", x=4, y=-9, yaw=90, pitch=10),
    dict(name="bus_stop", x=65, y=1, yaw=-58, pitch=2),
    dict(name="shed", x=-88, y=-37, yaw=66, pitch=8),
]

PLINTH = 0.4
RECESS = 0.12
FRAME = 0.06
FACING = ("south", "east", "north", "west")


def materials():
    simple = common.simple_material
    return {
        **{key: common.pbr_material(key) for key in (
            "brick", "concrete", "plaster_grey", "plaster_white", "plaster_ochre",
            "plaster_salmon", "wood_siding", "roof_tiles_red", "roof_tiles_dark",
        )},
        "window": simple("M_building_window", (0.05, 0.055, 0.06), roughness=0.05),
        "frame": simple("M_building_frame", (0.81, 0.82, 0.80), roughness=0.34),
        "door": simple("M_building_door", (0.19, 0.085, 0.036), roughness=0.47),
        "membrane": simple("M_building_membrane", (0.053, 0.056, 0.061), roughness=0.92),
        "metal": simple("M_building_metal", (0.095, 0.105, 0.115), roughness=0.38, metallic=0.65),
        "roller": simple("M_building_roller", (0.35, 0.36, 0.35), roughness=0.52, metallic=0.32),
        "band": simple("M_apartment_band", (0.26, 0.27, 0.25), roughness=0.8),
        "railing": simple("M_apartment_railing", (0.37, 0.42, 0.40), roughness=0.75),
        "shelter_glass": simple("M_shelter_glass", (0.61, 0.73, 0.76), roughness=0.10, alpha=0.25),
    }


class Builder:
    def __init__(self, palette):
        self.bm = bmesh.new()
        self.palette = palette
        self.slots = {}
        self.vertices = {}

    def slot(self, key):
        return self.slots.setdefault(key, len(self.slots))

    def face(self, points, material):
        vertices = []
        for point in points:
            key = tuple(round(float(v), 6) for v in point)
            if key not in self.vertices:
                self.vertices[key] = self.bm.verts.new(point)
            vertices.append(self.vertices[key])
        face = self.bm.faces.new(vertices)
        face.material_index = self.slot(material)

    def box(self, center, size, material, yaw=0.0):
        common.add_box(self.bm, center, size, self.slot(material), yaw)

    def register(self, reg, spec, kind, occlusion="opaque"):
        self.bm.normal_update()
        # PBR images sample object coordinates. Planar UVs give the tangent-space
        # normal maps a consistent basis across coplanar faces.
        uv_layer = self.bm.loops.layers.uv.new("UVMap")
        for face in self.bm.faces:
            axis = max(range(3), key=lambda i: abs(face.normal[i]))
            u, v = (axis + 1) % 3, (axis + 2) % 3
            sign = 1 if face.normal[axis] >= 0 else -1
            for loop in face.loops:
                point = loop.vert.co
                loop[uv_layer].uv = (sign * point[u], point[v])
        obj = common.obj_from_bmesh(spec["name"], self.bm, [self.palette[key] for key in self.slots])
        obj.location = (spec["x"], spec["y"], 0.0)
        obj.rotation_euler.z = math.radians(spec.get("yaw", 0))
        common.make_dithered(obj)
        return reg.add(obj, kind, occlusion, source="procedural", collection="Buildings")


@dataclass(frozen=True)
class Facade:
    x: float
    y: float
    width: float
    side: int

    def point(self, u, z, offset=0.0):
        dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[self.side]
        return self.x + dx * u + dy * offset, self.y + dy * u - dx * offset, z

    def panel(self, mesh, u0, u1, z0, z1, material, offset=0.0):
        mesh.face([self.point(u, z, offset) for u, z in (
            (u0, z0), (u1, z0), (u1, z1), (u0, z1),
        )], material)

    def box(self, mesh, u, z, offset, width, depth, height, material):
        mesh.box(self.point(u, z, offset), (width, depth, height), material, self.side * math.pi / 2)


@dataclass(frozen=True)
class Opening:
    u: float
    bottom: float
    width: float
    height: float
    material: str

    @property
    def left(self):
        return self.u - self.width / 2

    @property
    def right(self):
        return self.u + self.width / 2

    @property
    def top(self):
        return round(self.bottom + self.height, 6)


def facades(spec):
    w, d = spec["w"], spec["d"]
    return (Facade(0, -d / 2, w, 0), Facade(w / 2, 0, d, 1),
            Facade(0, d / 2, w, 2), Facade(-w / 2, 0, d, 3))


def columns(width):
    count = max(1, round((width - 1.25) / 2.6))
    return [(i - (count - 1) / 2) * 2.6 for i in range(count)]


def wall_grid(mesh, facade, openings, base, top, wall, bands=()):
    """Build a continuous facade, including jambs and opaque aperture backs."""
    us = sorted({-facade.width / 2, facade.width / 2,
                 *(u for opening in openings for u in (opening.left, opening.right))})
    zs = sorted({base, top, *(z for limits in bands for z in limits[:2]),
                 *(z for opening in openings for z in (opening.bottom, opening.top))})
    for u0, u1 in zip(us, us[1:]):
        for z0, z1 in zip(zs, zs[1:]):
            u, z = (u0 + u1) / 2, (z0 + z1) / 2
            opening = next((o for o in openings if o.left < u < o.right and o.bottom < z < o.top), None)
            if opening is None:
                material = next((key for lo, hi, key in bands if lo <= z < hi), wall)
                facade.panel(mesh, u0, u1, z0, z1, material)
                continue

            facade.panel(mesh, u0, u1, z0, z1, opening.material, -RECESS)
            for edge, on_boundary in (
                (((u0, z1), (u0, z0)), u0 == opening.left),
                (((u1, z0), (u1, z1)), u1 == opening.right),
                (((u0, z0), (u1, z0)), z0 == opening.bottom),
                (((u1, z1), (u0, z1)), z1 == opening.top),
            ):
                if on_boundary:
                    a, b = edge
                    mesh.face([facade.point(*a), facade.point(*b),
                               facade.point(*b, -RECESS), facade.point(*a, -RECESS)], wall)
    return us


def window_trim(mesh, facade, opening, balcony_door=False):
    u, z = opening.u, opening.bottom
    w, h = opening.width, opening.height
    for side in (opening.left + 0.02, opening.right - 0.02):
        facade.box(mesh, side, z + h / 2, -0.04, FRAME, 0.14, h + 0.02, "frame")
    middle = opening.top - 0.7 if balcony_door else z + h / 2
    for rail in (z + 0.03, middle, opening.top - 0.03):
        facade.box(mesh, u, rail, -0.049, w - 0.04, 0.14, FRAME, "frame")
    if balcony_door:
        facade.box(mesh, opening.right - 0.09, z + 1.0, -0.08, 0.025, 0.07, 0.14, "metal")
    else:
        facade.box(mesh, u, z - 0.035, 0.035, w + 0.16, 0.24, 0.07, "concrete")


def entrance(mesh, facade, opening, canopy_width):
    u, z = opening.u, opening.bottom
    w, h = opening.width, opening.height
    for side in (opening.left + 0.024, opening.right - 0.024):
        facade.box(mesh, side, z + h / 2, -0.04, 0.075, 0.15, h, "door")
    facade.box(mesh, u, opening.top - 0.034, -0.046, w - 0.05, 0.15, 0.075, "door")
    facade.box(mesh, u + w * 0.32, z + 1.02, -0.104, 0.035, 0.034, 0.19, "metal")
    facade.box(mesh, u, 0.043, 0.14, w + 0.20, 0.52, 0.086, "concrete")
    facade.box(mesh, u, opening.top + 0.27, 0.41, canopy_width, 0.96, 0.12, "metal")
    for side in (u - w * 0.42, u + w * 0.42):
        facade.box(mesh, side, opening.top + 0.17, 0.145, 0.07, 0.41, 0.10, "metal")


def roof_shell(mesh, points, slopes, perimeter, cover, thickness=0.2):
    upper = [(x, y, z + thickness) for x, y, z in points]
    for slope in slopes:
        mesh.face([upper[i] for i in slope], cover)
        mesh.face([points[i] for i in reversed(slope)], "membrane")
    for a, b in zip(perimeter, (*perimeter[1:], perimeter[0])):
        mesh.face([points[a], points[b], upper[b], upper[a]], "metal")


def flat_roof(mesh, w, d, height):
    mesh.box((0, 0, height + 0.1), (w + 0.02, d + 0.02, 0.2), "membrane")
    for y in (-d / 2 + 0.10, d / 2 - 0.10):
        mesh.box((0, y, height + 0.35), (w, 0.20, 0.30), "concrete")
        mesh.box((0, y, height + 0.52), (w + 0.08, 0.28, 0.04), "metal")
    for x in (-w / 2 + 0.10, w / 2 - 0.10):
        mesh.box((x, 0, height + 0.35), (0.20, d - 0.4, 0.30), "concrete")
        mesh.box((x, 0, height + 0.52), (0.28, d - 0.48, 0.04), "metal")


def attic_wall(mesh, facade, base, rise, wall, divisions):
    half = facade.width / 2
    opening = Opening(0, base + 0.38, 0.9, 1.0, "window")
    sill, head = opening.bottom, opening.top
    lower_half = half * (1 - (sill - base) / rise)
    upper_half = half * (1 - (head - base) / rise)
    left, right = opening.left, opening.right
    mesh.face([facade.point(u, base) for u in divisions]
              + [facade.point(u, sill) for u in (lower_half, right, left, -lower_half)], wall)
    for a, b, c, d in (
        (-lower_half, left, left, -upper_half),
        (right, lower_half, upper_half, right),
    ):
        mesh.face([facade.point(a, sill), facade.point(b, sill),
                   facade.point(c, head), facade.point(d, head)], wall)
    mesh.face([facade.point(u, head) for u in (-upper_half, left, right, upper_half)]
              + [facade.point(0, base + rise)], wall)
    wall_grid(mesh, Facade(facade.x, facade.y, opening.width, facade.side),
              [opening], sill, head, wall)
    window_trim(mesh, facade, opening)


def pitched_roof(mesh, spec, height, tile, sides, divisions):
    style = spec["roof"]
    hip = style == "hip"
    along_x = style == "gable_x" or (hip and spec["w"] >= spec["d"])
    length, span = (spec["w"], spec["d"]) if along_x else (spec["d"], spec["w"])
    pitch = math.tan(math.radians(35 if hip else 41))
    rise = span / 2 * pitch
    eave = height - 0.5 * pitch
    ridge = height + rise
    a, b = length / 2 + 0.5, span / 2 + 0.5
    r = (length - span) / 2 if hip else a
    local = [(-a, -b, eave), (a, -b, eave), (a, b, eave), (-a, b, eave),
             (-r, 0, ridge), (r, 0, ridge)]
    points = local if along_x else [(-y, x, z) for x, y, z in local]
    if hip:
        slopes = ((0, 1, 5, 4), (1, 2, 5), (2, 3, 4, 5), (3, 0, 4))
        perimeter = (0, 1, 2, 3)
    else:
        slopes = ((0, 1, 5, 4), (4, 5, 2, 3))
        perimeter = (0, 1, 5, 2, 3, 4)
        for index in ((1, 3) if along_x else (0, 2)):
            attic_wall(mesh, sides[index], height, rise, spec["wall"], divisions[index])
    roof_shell(mesh, points, slopes, perimeter, tile)
    if spec.get("chimney"):
        u = length * 0.22
        x, y = (u, 0.35) if along_x else (-0.35, u)
        chimney_base = ridge - 0.55
        chimney_top = ridge + 1.20
        mesh.box((x, y, (chimney_base + chimney_top) / 2),
                 (0.6, 0.6, chimney_top - chimney_base), "brick")
        mesh.box((x, y, chimney_top - 0.04), (0.72, 0.72, 0.08), "concrete")


def residential(mesh, spec, apartment=False, tile="roof_tiles_red"):
    w, d = spec["w"], spec["d"]
    storey = 3.0 if apartment else 2.8
    height = spec["floors"] * storey
    front = (0 if spec["y"] > 0 else 2)
    door_width = 1.55 if apartment else 1.0
    door_height = 2.26 if apartment else 2.1
    door = Opening(0, 0.04, door_width, door_height, "door")
    sides = facades(spec)
    divisions = []
    footprint = []
    bands = [(0, PLINTH, "concrete")]
    if apartment:
        bands += [(floor * storey + 0.76, floor * storey + 2.43, "band")
                  for floor in range(spec["floors"])]

    for facade in sides:
        openings = [door] if facade.side == front else []
        for floor in range(int(spec["floors"])):
            for column, u in enumerate(columns(facade.width)):
                if facade.side == front and floor == 0 and abs(u) < (door_width + 1.2) / 2 + 0.09:
                    continue
                has_balcony = (apartment and FACING[facade.side] == spec["balconies"]
                               and floor > 0 and column % 2 == 0)
                sill = 0.06 if has_balcony else 0.9
                window = Opening(u, floor * storey + sill, 1.2, 2.3 - sill, "window")
                openings.append(window)
                window_trim(mesh, facade, window, balcony_door=has_balcony)
                if has_balcony:
                    balcony(mesh, facade, u, floor * storey)
        us = wall_grid(mesh, facade, openings, 0, height, spec["wall"], bands)
        divisions.append(us)
        footprint.extend(facade.point(u, 0) for u in us[:-1])
        if facade.side == front:
            entrance(mesh, facade, door, 2.3 if apartment else 1.65)

    mesh.face(footprint[::-1], "concrete")
    if spec["roof"] == "flat":
        flat_roof(mesh, w, d, height)
    else:
        pitched_roof(mesh, spec, height, tile, sides, divisions)
    if apartment:
        mesh.box((2.1, 1.85, height + 1.50), (4, 4, 2.6), spec["wall"])
        mesh.box((2.1, 1.85, height + 2.86), (4.16, 4.16, 0.12), "membrane")


def balcony(mesh, facade, u, z):
    width, depth = 1.96, 1.4
    facade.box(mesh, u, z - 0.10, 0.69, width, depth + 0.02, 0.20, "concrete")
    facade.box(mesh, u, z + 0.47, 1.36, width, 0.08, 0.94, "railing")
    for side in (u - 0.94, u + 0.94):
        facade.box(mesh, side, z + 0.47, 0.65, 0.08, 1.34, 0.94, "railing")
    facade.box(mesh, u, z + 0.965, 1.36, width + 0.03, 0.11, 0.05, "metal")


def garage(mesh, spec):
    w, d, height = spec["w"], spec["d"], 2.65
    door = Opening(0, 0.025, min(w - 0.6, 2.65), 2.16, "roller")
    footprint = []
    for facade in facades(spec):
        openings = [door] if FACING[facade.side] == spec["door"] else []
        us = wall_grid(mesh, facade, openings, 0, height, "plaster_grey", [(0, 0.22, "concrete")])
        footprint.extend(facade.point(u, 0) for u in us[:-1])
        if openings:
            for i in range(18):
                z = door.bottom + (i + 0.5) * door.height / 18
                facade.box(mesh, 0, z, -0.105, door.width - 0.07, 0.06, 0.086, "roller")
            for u in (door.left + 0.014, door.right - 0.014):
                facade.box(mesh, u, door.bottom + door.height / 2, -0.055,
                           0.075, 0.14, door.height, "metal")
            facade.box(mesh, 0, door.top - 0.02, -0.051, door.width, 0.14, 0.075, "metal")
    mesh.face(footprint[::-1], "concrete")
    flat_roof(mesh, w, d, height)


def shed(mesh, spec):
    w, d = spec["w"], spec["d"]
    slope = 0.16
    height = 2.25
    low, high = height - slope * d / 2, height + slope * d / 2
    footprint = []
    for facade in facades(spec):
        door = Opening(0.22, 0.08, 0.82, 1.78, "door")
        openings = [door] if facade.side == 2 else []
        top = high if facade.side == 2 else low
        us = wall_grid(mesh, facade, openings, 0, top, "wood_siding", [(0, 0.12, "concrete")])
        footprint.extend(facade.point(u, 0) for u in us[:-1])
        if facade.side in (1, 3):
            left, right = -facade.width / 2, facade.width / 2
            upper = right if facade.side == 1 else left
            mesh.face([facade.point(left, low), facade.point(right, low),
                       facade.point(upper, high)], "wood_siding")
        if openings:
            for u in (door.left, door.right):
                facade.box(mesh, u, door.bottom + door.height / 2, -0.043,
                           0.07, 0.14, door.height, "wood_siding")
            facade.box(mesh, door.u, door.top, -0.04, door.width + 0.07, 0.13, 0.07, "wood_siding")
            facade.box(mesh, door.right - 0.13, 1.02, -0.10, 0.03, 0.05, 0.13, "metal")
    mesh.face(footprint[::-1], "concrete")
    a, b = w / 2 + 0.16, d / 2 + 0.16
    points = [(x, y, height + y * slope) for x, y in ((-a, -b), (a, -b), (a, b), (-a, b))]
    roof_shell(mesh, points, ((0, 1, 2, 3),), (0, 1, 2, 3), "membrane", thickness=0.12)


def bus_stop(reg, spec, palette):
    frame, glazing = Builder(palette), Builder(palette)
    w, d = spec["w"], spec["d"]
    x, y, h = w / 2 - 0.07, d / 2 - 0.07, 2.34
    for px in (-x, x):
        for py in (-y, y):
            frame.box((px, py, h / 2), (0.07, 0.07, h), "metal")
            frame.box((px, py, 0.025), (0.15, 0.14, 0.05), "metal")
        for z in (0.31, 1.13, 2.23):
            frame.box((px, 0, z), (0.04, 2 * y, 0.041), "metal")
    for z in (0.31, 1.13, 2.23):
        frame.box((0, -y, z), (2 * x, 0.04, 0.041), "metal")
    frame.box((0, -y, 1.27), (0.046, 0.052, 1.92), "metal")
    frame.box((0, 0.025, h + 0.045), (w + 0.14, d + 0.19, 0.09), "metal")

    sides = facades({"w": 2 * x, "d": 2 * y})
    for i in (0, 1, 3):
        facade = sides[i]
        clear = facade.width / 2 - 0.041
        spans = ((-clear, -0.026), (0.026, clear)) if i == 0 else ((-clear, clear),)
        for lo, hi in spans:
            for bottom, top in ((0.333, 1.107), (1.153, 2.207)):
                facade.panel(glazing, lo, hi, bottom, top, "shelter_glass")
    frame.register(reg, spec, "bus_stop")
    glazing.register(reg, dict(spec, name="bus_stop_01_glass"), "bus_stop", "see_through")


def build(reg):
    palette = materials()
    for i, spec in enumerate(layout.HOUSES):
        mesh = Builder(palette)
        tile = "roof_tiles_red" if i % 2 == 0 else "roof_tiles_dark"
        residential(mesh, spec, tile=tile)
        mesh.register(reg, spec, "house")

    mesh = Builder(palette)
    residential(mesh, layout.APARTMENT, apartment=True)
    mesh.register(reg, layout.APARTMENT, "apartment")

    garage_templates = {}
    for spec in layout.GARAGES:
        key = (spec["w"], spec["d"], spec["door"])
        if key in garage_templates:
            obj = common.linked_copy(garage_templates[key], spec["name"], (spec["x"], spec["y"], 0))
            reg.add(obj, "garage", "opaque", source="procedural", collection="Buildings")
        else:
            mesh = Builder(palette)
            garage(mesh, spec)
            garage_templates[key] = mesh.register(reg, spec, "garage")

    for spec in layout.SHEDS:
        mesh = Builder(palette)
        shed(mesh, spec)
        mesh.register(reg, spec, "shed")
    bus_stop(reg, layout.BUS_STOP, palette)
