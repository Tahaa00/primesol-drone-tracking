"""Seeded, linked forest trees with separate wood and alpha-cutout crowns."""

import math
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector, geometry

import common
import forest_layout as forest


PREVIEW_CAMERAS = [
    *forest.CAMERAS,
    dict(name="tree_lineup", x=32, y=24, yaw=304, pitch=22,
         z=forest.ground_z(32, 24) + forest.EYE_HEIGHT),
    dict(name="tree_bark_close", x=30, y=42, yaw=180, pitch=5,
         z=forest.ground_z(30, 42) + forest.EYE_HEIGHT),
    dict(name="tree_tevy_close", x=-27, y=20, yaw=43, pitch=22,
         z=forest.ground_z(-27, 20) + forest.EYE_HEIGHT),
]

# Trunk sides, limb sides, card retention, card size compensation.
LODS = {"near": (10, 7, 1.0, 1.0), "mid": (6, 5, 0.4, 1.34), "far": (5, 4, 0.15, 1.95)}
TEVY_SPECIES = dict(beech="european_beech", spruce="norway_spruce",
                    pine="scots_pine", birch="silver_birch")
TEVY_SOURCE = "tevy.dev CC0"
# Thin the two broadleaf crowns while preserving the individual cutout cards.
TEVY_CARD_DROP = {"beech": (0.20, 0.44, 0.0), "birch": (0.25, 0.54, 0.0)}
TRIANGLE_BUDGET = 16_000_000
HEIGHT = 20.0
GOLDEN_ANGLE = 2.399963
BASE_RADIUS = dict(beech=0.31, oak=0.44, spruce=0.29, pine=0.32, birch=0.19, snag=0.33)

ISLAND_LEAVES = "ph_tree_island_tree_02/textures/island_tree_02_leaves_diff_1k.jpg"
BIRCH_LEAVES = "ph_tree_tree_small_02/textures/tree_small_02_leaves_diff_1k.jpg"
NEEDLES = "ph_tree_fir_sapling_medium/textures/fir_sapling_medium_twigs_diff_1k.jpg"
BARK_LIGHT = "ph_texture_bark_brown_01/bark_brown_01"
BARK_ROUGH = "ph_texture_bark_brown_02/bark_brown_02"
LEAVES = {
    "beech": (
        ISLAND_LEAVES, (0.96, 1.32, 0.74),
        ((0.008, 0.01, 0.98, 0.99),),
    ),
    "oak": (
        BIRCH_LEAVES, (0.74, 1.02, 0.54),
        ((0.01, 0.47, 0.43, 0.98), (0.37, 0.47, 0.80, 0.88)),
    ),
    "birch": (
        BIRCH_LEAVES, (1.22, 1.43, 0.63),
        ((0.01, 0.47, 0.43, 0.98), (0.38, 0.44, 0.80, 0.88), (0.02, 0.12, 0.32, 0.60)),
    ),
    "spruce": (
        NEEDLES, (0.66, 0.90, 0.65),
        ((0.65, 0.51, 0.96, 0.97), (0.31, 0.20, 0.64, 0.60), (0.63, 0.16, 0.96, 0.53)),
    ),
    "pine": (
        NEEDLES, (0.91, 1.16, 0.83),
        ((0.17, 0.61, 0.40, 0.97), (0.54, 0.73, 0.62, 0.92), (0.31, 0.20, 0.64, 0.60)),
    ),
}


def _texture(nodes, path, non_color=False):
    path = common.ASSETS / path
    if not path.is_file():
        return None
    node = nodes.new("ShaderNodeTexImage")
    node.image = bpy.data.images.load(str(path), check_existing=True)
    if non_color:
        node.image.colorspace_settings.name = "Non-Color"
    return node


def _leaf_material(species):
    path, tint, _ = LEAVES[species]
    mat = common.simple_material(f"forest_{species}_leaf", tint, roughness=0.74)
    mat.surface_render_method = "DITHERED"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes["Principled BSDF"]
    tex = _texture(nodes, path)
    if tex is None:
        # A broken-up elliptical card keeps a cutout when no leaf atlas is available.
        uv = nodes.new("ShaderNodeTexCoord").outputs["UV"]
        distance = nodes.new("ShaderNodeVectorMath")
        distance.operation = "DISTANCE"
        distance.inputs[1].default_value = (0.5, 0.5, 0)
        links.new(uv, distance.inputs[0])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 13.0
        links.new(uv, noise.inputs["Vector"])
        edge = nodes.new("ShaderNodeMath")
        edge.operation = "MULTIPLY_ADD"
        edge.inputs[1].default_value = 0.45
        edge.inputs[2].default_value = 0.10
        links.new(noise.outputs["Fac"], edge.inputs[0])
        cutout = nodes.new("ShaderNodeMath")
        cutout.operation = "LESS_THAN"
        links.new(distance.outputs["Value"], cutout.inputs[0])
        links.new(edge.outputs[0], cutout.inputs[1])
        links.new(cutout.outputs[0], shader.inputs["Alpha"])
        shader.inputs["Base Color"].default_value = (0.08 * tint[0], 0.17 * tint[1], 0.025 * tint[2], 1)
        return mat
    tex.extension = "CLIP"
    color = nodes.new("ShaderNodeMixRGB")
    color.blend_type = "MULTIPLY"
    color.inputs[0].default_value = 1.0
    color.inputs[2].default_value = (*tint, 1)
    links.new(tex.outputs["Color"], color.inputs[1])
    links.new(color.outputs["Color"], shader.inputs["Base Color"])
    # The local 1K downloads are RGB JPEGs. The selected UV islands have black
    # padding, so threshold the green channel above the JPEG background noise.
    channels = nodes.new("ShaderNodeSeparateColor")
    cutout = nodes.new("ShaderNodeMath")
    cutout.operation = "GREATER_THAN"
    cutout.inputs[1].default_value = 0.008
    links.new(tex.outputs["Color"], channels.inputs["Color"])
    links.new(channels.outputs["Green"], cutout.inputs[0])
    links.new(cutout.outputs[0], shader.inputs["Alpha"])
    # Preserve some leaf color in backlit crowns with the preview's simple sun.
    shader.inputs["Emission Strength"].default_value = 0.16
    links.new(color.outputs["Color"], shader.inputs["Emission Color"])
    return mat


def _bark_material(name, bark, base, influence, bump):
    mat = common.simple_material(f"forest_bark_{name}", base, roughness=0.89)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes["Principled BSDF"]
    color = nodes.new("ShaderNodeMixRGB")
    color.inputs[0].default_value = influence
    color.inputs[1].default_value = (*base, 1)
    if name == "birch":
        # Stretch the noise along the wrap direction to make lenticels.
        uv = nodes.new("ShaderNodeTexCoord")
        scale = nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = (7.0, 66.0, 1.0)
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 1.0
        noise.inputs["Detail"].default_value = 2.0
        ramp = nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.59
        ramp.color_ramp.elements[0].color = (*base, 1)
        ramp.color_ramp.elements[1].position = 0.70
        ramp.color_ramp.elements[1].color = (0.034, 0.028, 0.023, 1)
        links.new(uv.outputs["UV"], scale.inputs[0])
        links.new(scale.outputs["Vector"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], ramp.inputs[0])
        links.new(ramp.outputs["Color"], color.inputs[1])
    tex = _texture(nodes, f"{bark}_diff_1k.jpg")
    color.inputs[2].default_value = (*base, 1)
    if tex is not None:
        links.new(tex.outputs["Color"], color.inputs[2])
    links.new(color.outputs["Color"], shader.inputs["Base Color"])
    normal = _texture(nodes, f"{bark}_nor_gl_1k.jpg", non_color=True)
    if normal is not None:
        normal_map = nodes.new("ShaderNodeNormalMap")
        normal_map.inputs["Strength"].default_value = bump
        links.new(normal.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    return mat


def _materials():
    bark_settings = {
        "beech": (BARK_LIGHT, (0.20, 0.21, 0.195), 0.36, 0.19),
        "oak": (BARK_ROUGH, (0.096, 0.073, 0.047), 0.72, 0.88),
        "spruce": (BARK_ROUGH, (0.106, 0.066, 0.041), 0.67, 0.68),
        "pine": (BARK_ROUGH, (0.115, 0.072, 0.044), 0.60, 0.72),
        "pine_upper": (BARK_LIGHT, (0.31, 0.139, 0.056), 0.42, 0.47),
        "birch": (BARK_LIGHT, (0.64, 0.61, 0.54), 0.15, 0.22),
        "snag": (BARK_ROUGH, (0.22, 0.215, 0.19), 0.43, 0.59),
    }
    bark = {name: _bark_material(name, *settings) for name, settings in bark_settings.items()}
    bark["split"] = common.simple_material("forest_snag_split", (0.25, 0.184, 0.111), 0.95)
    return bark, {species: _leaf_material(species) for species in LEAVES}


def _radial(angle):
    return Vector((math.cos(angle), math.sin(angle), 0))


UP = Vector((0, 0, 1))


class _TreeMesh:
    def __init__(self):
        self.bm = bmesh.new()
        self.uv = self.bm.loops.layers.uv.new("UVMap")

    def face(self, verts, uvs, material, smooth=False):
        face = self.bm.faces.new(verts)
        face.material_index = material
        face.smooth = smooth
        for loop, uv in zip(face.loops, uvs):
            loop[self.uv].uv = uv

    def tube(self, points, radii, sides, material=0, rings=None, split=None):
        """Build a continuous tapered limb with a cylindrical bark unwrap."""
        rings = [1.0] * sides if rings is None else rings
        verts, distance = [], 0.0
        axis = (points[-1] - points[0]).normalized()
        ref = Vector((1, 0, 0)) if abs(axis.x) < 0.8 else UP
        width = max(1, round(math.tau * radii[0] / 1.3))
        for i, (point, radius) in enumerate(zip(points, radii)):
            tangent = (points[min(i + 1, len(points) - 1)] - points[max(0, i - 1)]).normalized()
            # A single reference axis avoids sudden twists across bent segments.
            u = (ref - ref.dot(tangent) * tangent).normalized()
            v = tangent.cross(u)
            ring = []
            for j, irregularity in enumerate(rings):
                angle = math.tau * j / sides
                pos = point + radius * irregularity * (u * math.cos(angle) + v * math.sin(angle))
                if split is not None and i == len(points) - 1:
                    pos += tangent * split[j]
                ring.append(self.bm.verts.new(pos))
            if verts:
                lower = distance
                distance += (point - points[i - 1]).length / 1.75
                material_index = material if isinstance(material, int) else material[i - 1]
                for j in range(sides):
                    k = (j + 1) % sides
                    a, b = width * j / sides, width * (j + 1) / sides
                    self.face((verts[j], verts[k], ring[k], ring[j]),
                              ((a, lower), (b, lower), (b, distance), (a, distance)),
                              material_index, smooth=True)
            verts = ring
        cap_material = material if isinstance(material, int) else material[-1]
        if split is None:
            self.face(verts, [(0, 0)] * sides, cap_material)
        else:
            center = self.bm.verts.new(points[-1] - 0.18 * UP)
            for j in range(sides):
                self.face((verts[j], verts[(j + 1) % sides], center), [(0, 0)] * 3, 1)

    def card(self, center, azimuth, tilt, width, length, rect, flip):
        u = _radial(azimuth) * (width / 2)
        v = (_radial(azimuth + math.pi / 2) * math.cos(tilt) + UP * math.sin(tilt)) * (length / 2)
        verts = [self.bm.verts.new(center + offset) for offset in (-u - v, u - v, u + v, v - u)]
        a, b, c, d = rect
        if flip:
            a, c = c, a
        self.face(verts, ((a, b), (c, b), (c, d), (a, d)), 1)


class _Tree:
    def __init__(self, species, variant, lod):
        seed = f"{forest.SEED}:{species}:{variant}"
        self.form = random.Random(seed)
        self.cards = random.Random(f"{seed}:cards")
        self.species = species
        if species in LEAVES:
            path, _, atlas = LEAVES[species]
            self.atlas = atlas if (common.ASSETS / path).is_file() else ((0, 0, 1, 1),)
        self.sides, self.limb_sides, self.keep, self.card_scale = LODS[lod]
        self.wood = _TreeMesh()
        self.crown = _TreeMesh() if species != "snag" else None
        self.radius = BASE_RADIUS[species] * self.form.uniform(0.88, 1.14)
        bend = {"beech": 0.65, "oak": 1.55, "spruce": 0.28, "pine": 1.12, "birch": 0.88, "snag": 0.95}
        self.lean = _radial(self.form.uniform(0, math.tau)) * bend[species] * self.form.uniform(0.6, 1.3)
        self.curve = _radial(self.form.uniform(0, math.tau)) * bend[species] * 0.45
        self.phase = self.form.uniform(0, math.tau)

    def stem(self, z):
        f = z / HEIGHT
        return self.lean * f ** 2 + self.curve * math.sin(math.tau * f) * f + UP * z

    def trunk(self):
        species = self.species
        levels = (-0.55, 0.0, 0.5, 2.5, 5.5, 8.0, 10.5, 13.0, 15.5, 17.5, 19.65)
        taper = (1.42, 1.40, 1.12, 0.98, 0.89, 0.80, 0.70, 0.59, 0.46, 0.32, 0.055)
        mats, split = 0, None
        rings = [1 + 0.09 * math.sin(j * math.tau / self.sides * 3 + self.phase)
                 for j in range(self.sides)]
        if species == "snag":
            taper = (*taper[:-4], 0.69, 0.65, 0.60, 0.53)
            split = [-0.4 + 0.75 * math.sin(j * math.tau / self.sides * 2 + self.phase) ** 3
                     for j in range(self.sides)]
            split = [value - max(split) + 0.35 for value in split]
        if species == "pine":
            mats = [int(z >= 8) for z in levels[:-1]]
        self.wood.tube([self.stem(z) for z in levels], [self.radius * r for r in taper],
                       self.sides, mats, rings, split)

    def spray(self, center, axis, spread, count, size, tilt, aspect):
        rng = self.cards
        side = Vector((-axis.y, axis.x, 0))
        atlas = self.atlas
        for _ in range(count):
            # Keep the same candidate locations and orientations at every LOD.
            offset = (axis * rng.uniform(-spread[0], spread[0])
                      + side * rng.uniform(-spread[1], spread[1]) + UP * rng.uniform(-spread[2], spread[2]))
            azimuth = math.atan2(axis.y, axis.x) + math.pi / 2 + rng.uniform(-1.4, 1.4)
            pitch = tilt + rng.uniform(-0.68, 0.68)
            width = size * rng.uniform(0.65, 1.25)
            rect, flip = rng.choice(atlas), rng.random() < 0.5
            if rng.random() < self.keep:
                point = center + offset
                width *= self.card_scale
                length = width * aspect
                point.z = min(point.z, HEIGHT - abs(length * math.sin(pitch)) / 2)
                self.crown.card(point, azimuth, pitch, width, length, rect, flip)

    def twig(self, start, end, radius):
        if self.keep == 1.0:
            bend = start.lerp(end, 0.56) + 0.10 * UP
            self.crown.tube((start, bend, end), (radius, radius * 0.56, radius * 0.08), 4)
        else:
            self.crown.tube((start, end), (radius, radius * 0.08), 3)

    def broadleaf(self, count, bottom, width, strength):
        rng = self.form
        birch = self.species == "birch"
        oak = self.species == "oak"
        card_size = {"beech": 0.72, "oak": 0.90, "birch": 0.82}[self.species]
        for i in range(count):
            f = i / (count - 1)
            z = bottom + (18.65 - bottom) * f + rng.uniform(-0.34, 0.34)
            angle = self.phase + i * GOLDEN_ANGLE + rng.uniform(-0.34, 0.34)
            axis = _radial(angle)
            envelope = (0.45 + 0.55 * math.sin(math.pi * (0.18 + f * 0.78))) * (1 - 0.72 * f ** 3)
            reach = width * envelope * rng.uniform(0.72, 1.17)
            start = self.stem(z)
            rise = (1.35 if birch else 2.6) * rng.uniform(0.58, 1.25)
            elbow = start + 0.48 * reach * axis + (0.46 if oak else 0.77) * rise * UP
            sweep = 0.63 if oak else 0.32
            end = start + reach * _radial(angle + rng.uniform(-sweep, sweep)) + rise * UP
            end.z = min(end.z, 19.55)
            radius = self.radius * strength * (1 - 0.76 * f) * rng.uniform(0.72, 1.15)
            self.wood.tube((start, elbow, end), (radius, radius * 0.52, radius * 0.08), self.limb_sides)
            for j in range(5):
                fraction = 0.09 + j * 0.20
                branch = elbow.lerp(end, fraction)
                direction = _radial(angle + (-1) ** j * rng.uniform(0.38, 1.28))
                shoot = branch + direction * rng.uniform(0.43, 1.40) * (1 - 0.45 * f)
                shoot += UP * rng.uniform(-1.05, -0.22) if birch else UP * rng.uniform(-0.32, 1.10)
                self.twig(branch, shoot, max(0.012, radius * 0.21))
                self.spray(shoot, direction, (0.81, 0.70, 0.60), 10 if birch else 14,
                           card_size, -0.78 if birch else -0.18, 1.03)
        self.spray(self.stem(19.25), _radial(self.phase), (0.41, 0.41, 0.36), 24, card_size, 0.0, 1.0)

    def spruce(self):
        rng = self.form
        for tier in range(22):
            f = tier / 21
            height = 4.25 + 15.0 * f + rng.uniform(-0.26, 0.26)
            phase = self.phase + tier * GOLDEN_ANGLE
            arms = 5 if tier < 13 else 4
            for arm in range(arms):
                angle = phase + arm * math.tau / arms + rng.uniform(-0.28, 0.28)
                axis = _radial(angle)
                reach = (0.24 + 2.72 * (1 - f) ** 0.84) * rng.uniform(0.72, 1.17)
                start = self.stem(height + rng.uniform(-0.23, 0.23))
                bend = start + 0.49 * reach * axis - 0.14 * reach * UP
                tip = start + reach * axis - 0.18 * reach * UP
                radius = (0.015 + 0.052 * (1 - f)) * rng.uniform(0.7, 1.1)
                mesh = self.wood if radius >= 0.032 else self.crown
                mesh.tube((start, bend, tip), (radius, 0.55 * radius, 0.06 * radius), self.limb_sides)
                for j in range(4):
                    root = bend.lerp(tip, 0.24 * j)
                    axislet = _radial(angle + (-1) ** j * rng.uniform(0.32, 1.18))
                    end = root + (0.22 + 0.21 * reach) * (axislet - rng.uniform(0.15, 0.48) * UP)
                    self.twig(root, end, radius * 0.31)
                    self.spray(end, axislet, (0.11 * reach, 0.09 * reach, 0.10 * reach), 5,
                               0.49 + 0.17 * reach, -0.54, 1.32)
        self.spray(self.stem(19.59), _radial(self.phase), (0.10, 0.10, 0.30), 23, 0.47, 0.82, 1.55)

    def pine(self):
        rng = self.form
        for i in range(13):
            f = i / 12
            angle = self.phase + i * GOLDEN_ANGLE + rng.uniform(-0.35, 0.35)
            start = self.stem(14.0 + f * 4.3)
            reach = (3.25 - f * 1.80) * rng.uniform(0.62, 1.23)
            elbow = start + _radial(angle) * reach * 0.60 + (1.17 - 0.69 * f) * UP
            tip = start + _radial(angle + rng.uniform(-0.50, 0.50)) * reach
            tip.z = rng.uniform(17.35, 19.25)
            radius = self.radius * (0.42 - 0.28 * f)
            self.wood.tube((start, elbow, tip), (radius, radius * 0.48, radius * 0.09),
                           self.limb_sides, material=1)
            for j in range(6):
                root = elbow.lerp(tip, 0.17 * j)
                axis = _radial(angle + (-1) ** j * rng.uniform(0.23, 1.19))
                shoot = root + axis * rng.uniform(0.3, 0.98) + UP * rng.uniform(0, 0.73)
                self.twig(root, shoot, radius * 0.21)
                self.spray(shoot, axis, (0.54, 0.52, 0.32), 13, 0.82, 0.28, 1.18)
        self.spray(self.stem(19.47), _radial(self.phase), (0.45, 0.45, 0.25), 29, 0.74, 0.12, 1.18)

    def stubs(self, heights, min_length, max_length, radius):
        rng = self.form
        for i, height in enumerate(heights):
            start = self.stem(height)
            axis = _radial(self.phase + GOLDEN_ANGLE * i + rng.uniform(-0.35, 0.35))
            end = start + rng.uniform(min_length, max_length) * axis + rng.uniform(-0.18, 0.48) * UP
            self.wood.tube((start, end), (radius * rng.uniform(0.65, 1.30), radius * 0.28), self.limb_sides)


def _template(species, variant, lod, bark, leaves):
    tree = _Tree(species, variant, lod)
    tree.trunk()
    trunk_mats = [bark[species]]
    if species == "snag":
        tree.stubs((4.3, 7.9, 9.7, 12.2, 14.3, 16.4, 18.1), 0.18, 1.32, 0.105)
        trunk_mats.append(bark["split"])
    elif species == "spruce":
        tree.stubs((1.9, 2.6, 3.0, 3.5, 3.9), 0.18, 0.82, 0.037)
        tree.spruce()
    elif species == "pine":
        trunk_mats.append(bark["pine_upper"])
        tree.stubs((5.1, 7.7, 9.3, 11.5, 12.4), 0.18, 0.79, 0.073)
        tree.pine()
    else:
        settings = {"beech": (20, 8.9, 4.0, 0.44), "oak": (19, 7.7, 5.1, 0.61),
                    "birch": (17, 10.0, 2.9, 0.37)}
        tree.broadleaf(*settings[species])
    name = f"_forest_{species}_{variant}_{lod}"
    trunk = common.obj_from_bmesh(f"{name}_trunk", tree.wood.bm, trunk_mats)
    templates = [trunk]
    if tree.crown is not None:
        twig_bark = bark["pine_upper"] if species == "pine" else bark[species]
        crown = common.obj_from_bmesh(f"{name}_crown", tree.crown.bm, [twig_bark, leaves[species]])
        common.make_dithered(crown)
        templates.append(crown)
    return common.to_templates(templates)


def _tevy_path(species, lod):
    return common.ASSETS / f"tevy_tree_{TEVY_SPECIES[species]}" / "blender" / f"lod{lod}.glb"


def _limit_tevy_images(materials, images):
    """Reuse identical GLB payloads across LODs and cap the longest side at 1K."""
    for material in materials:
        for node in material.node_tree.nodes:
            if node.type != "TEX_IMAGE" or node.image is None:
                continue
            image = node.image
            if image in images.values():
                continue
            key = (sha256(image.packed_file.data).digest(), image.colorspace_settings.name)
            if key in images:
                image.user_remap(images[key])
                bpy.data.images.remove(image)
                continue
            width, height = image.size
            longest = max(width, height)
            if longest > 1024:
                image.scale(max(1, round(width * 1024 / longest)),
                            max(1, round(height * 1024 / longest)))
                image.pack()
            images[key] = image


def _vary_leaf_color(shader, material):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    random_value = nodes.new("ShaderNodeObjectInfo").outputs["Random"]
    tint = nodes.new("ShaderNodeHueSaturation")
    base = shader.inputs["Base Color"]
    if base.is_linked:
        links.new(base.links[0].from_socket, tint.inputs["Color"])
    else:
        tint.inputs["Color"].default_value = base.default_value
    for name, low, high in (("Hue", 0.49, 0.51), ("Value", 0.94, 1.06)):
        remap = nodes.new("ShaderNodeMapRange")
        remap.inputs["To Min"].default_value = low
        remap.inputs["To Max"].default_value = high
        links.new(random_value, remap.inputs["Value"])
        links.new(remap.outputs["Result"], tint.inputs[name])
    links.new(tint.outputs["Color"], base)
    material.use_backface_culling = False


def _simplify_branches(obj, ratio):
    # Preserve the trunk and alpha-card geometry. Most of the extra triangles
    # trace small branches and twigs that project to very few pixels in the forest.
    modifier = obj.modifiers.new("Reduce branch geometry", "DECIMATE")
    modifier.ratio = ratio
    with bpy.context.temp_override(object=obj):
        bpy.ops.object.modifier_apply(modifier=modifier.name)


def _thin_tevy_cards(bm, fraction, seed):
    rng = random.Random(seed)
    removed = []
    for vertex in bm.verts:
        if vertex.tag:
            continue
        vertex.tag = True
        card = [vertex]
        for current in card:
            for edge in current.link_edges:
                neighbor = edge.other_vert(current)
                if not neighbor.tag:
                    neighbor.tag = True
                    card.append(neighbor)
        if rng.random() < fraction:
            removed.extend(card)
    bmesh.ops.delete(bm, geom=removed, context="VERTS")


def _tevy_template(species, lod, images):
    imported = common.import_gltf(_tevy_path(species, lod))
    meshes = [obj for obj in imported if obj.type == "MESH"]
    helpers = [obj for obj in imported if obj.type != "MESH"]
    for obj in meshes:
        transform = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
        obj.data.transform(transform)
        if lod < 2 and obj.name.startswith("branches"):
            _simplify_branches(obj, (0.50, 0.25)[lod])

    bpy.ops.object.select_all(action="DESELECT")
    trunk = next((obj for obj in meshes if obj.name.startswith("trunk")), meshes[0])
    other_meshes = {obj.data for obj in meshes if obj != trunk}
    bpy.context.view_layer.objects.active = trunk
    for obj in meshes:
        obj.select_set(True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    for data in other_meshes:
        if data.users == 0:
            bpy.data.meshes.remove(data)
    for obj in helpers:
        bpy.data.objects.remove(obj, do_unlink=True)

    mesh = trunk.data
    materials = list(mesh.materials)
    _limit_tevy_images(materials, images)
    common.make_dithered(trunk)
    foliage = set()
    for index, material in enumerate(materials):
        shader = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
        if shader.inputs["Alpha"].is_linked:
            foliage.add(index)
            _vary_leaf_color(shader, material)

    bottom = min(v.co.z for v in mesh.vertices)
    height = max(v.co.z for v in mesh.vertices) - bottom
    base_indices = {i for face in mesh.polygons if face.material_index not in foliage
                    for i in face.vertices if mesh.vertices[i].co.z <= bottom + 0.02 * height}
    base = [mesh.vertices[i].co for i in base_indices]
    x, y = [(min(v[axis] for v in base) + max(v[axis] for v in base)) / 2 for axis in (0, 1)]
    mesh.transform(Matrix.Translation((-x, -y, -bottom)))

    prefix = f"_tevy_{species}_lod{lod}"
    templates = []
    card_drop = TEVY_CARD_DROP.get(species, (0, 0, 0))[lod]
    for suffix in ("trunk", "crown"):
        keep = [i for i in range(len(materials)) if (i in foliage) == (suffix == "crown")]
        slots = {old: new for new, old in enumerate(keep)}
        split = mesh.copy()
        bm = bmesh.new()
        try:
            bm.from_mesh(split)
            other = [face for face in bm.faces if face.material_index not in slots]
            bmesh.ops.delete(bm, geom=other, context="FACES")
            if suffix == "crown" and card_drop:
                _thin_tevy_cards(bm, card_drop, f"{forest.SEED}:{prefix}")
            for face in bm.faces:
                face.material_index = slots[face.material_index]
            split.materials.clear()
            for index in keep:
                split.materials.append(materials[index])
            bm.to_mesh(split)
        finally:
            bm.free()
        name = f"{prefix}_{suffix}"
        split.name = name
        obj = bpy.data.objects.new(name, split)
        common.templates_collection().objects.link(obj)
        templates.append(obj)
    bpy.data.objects.remove(trunk, do_unlink=True)
    bpy.data.meshes.remove(mesh)
    return templates, height


def crown_sky_fraction(species, distance):
    """Measure white sky within the visible LOD1 foliage hull in an empty test scene."""
    import numpy as np

    scene = bpy.context.scene
    if species == "oak":
        templates = _template(species, 0, "mid", *_materials())
    else:
        templates, _ = _tevy_template(species, 1, {})
    trunk, crown = [common.linked_copy(obj, obj.name.removeprefix("_"))
                    for obj in templates]
    z_values = [vertex.co.z for vertex in crown.data.vertices]
    middle = (min(z_values) + max(z_values)) / 2
    eye = forest.EYE_HEIGHT
    pitch = math.degrees(math.atan2(middle - eye, distance))
    camera = common.make_camera("gap_camera", 0, -distance, 90, pitch, z=eye)
    scene.camera = camera

    def render_sky():
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scene.render.filepath)
        try:
            width, height = image.size
            pixels = np.empty(width * height * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
            return (pixels.reshape(height, width, 4)[..., :3] >= 0.999).all(axis=2)
        finally:
            bpy.data.images.remove(image)

    full_path = scene.render.filepath
    try:
        # Exclude the long bare stem from the silhouette hull. Include wood
        # in the final render so branches inside that hull count as occlusion.
        output = Path(full_path)
        trunk.hide_render = True
        scene.render.filepath = str(output.with_stem(f"{output.stem}_foliage"))
        foliage = ~render_sky()
        if (foliage[[0, -1], :].any() or foliage[:, [0, -1]].any() or not foliage.any()):
            raise ValueError(f"{species} crown is empty or clipped at {distance} m")
        trunk.hide_render = False
        scene.render.filepath = full_path
        sky = render_sky()

        rows = np.flatnonzero(foliage.any(axis=1))
        edges = []
        for y in rows:
            xs = np.flatnonzero(foliage[y])
            edges.extend(((float(xs[0]), float(y)), (float(xs[-1]), float(y))))
        hull = [edges[i] for i in geometry.convex_hull_2d(edges)]
        inside = np.ones_like(sky)
        y, x = np.ogrid[:sky.shape[0], :sky.shape[1]]
        # Blender's 2D hull is counterclockwise. A pixel is inside it if
        # its centre is on the left of every directed hull edge.
        for (ax, ay), (bx, by) in zip(hull, hull[1:] + hull[:1]):
            inside &= (bx - ax) * (y - ay) >= (by - ay) * (x - ax)
        if not inside.any():
            raise ValueError(f"{species} crown has no projected area at {distance} m")
        return float(sky[inside].mean())
    finally:
        scene.render.filepath = full_path
        for obj in (trunk, crown, camera, *templates):
            bpy.data.objects.remove(obj, do_unlink=True)


def _fit_test_ground():
    """Contour the harness's placeholder plane for checking trunk contact."""
    ground = bpy.context.scene.objects.get("test_ground")
    if ground is None or ground.type != "MESH" or len(ground.data.vertices) != 4:
        return
    # Keep the plane's material and extent, and sample the forest at metre spacing.
    coords = [-300, *range(-105, 106), 300]
    sample = [max(-105, min(value, 105)) for value in coords]
    size = len(coords)
    verts = [(x, y, forest.ground_z(sample[i], sample[j]))
             for j, y in enumerate(coords) for i, x in enumerate(coords)]
    faces = [(i, i + 1, i + size + 1, i + size)
             for i in range(size * (size - 1)) if i % size != size - 1]
    mesh = ground.data
    mesh.clear_geometry()
    mesh.from_pydata(verts, [], faces)
    mesh.update()


def build(reg):
    _fit_test_ground()
    bark, leaves = _materials()
    images, tevy, procedural = {}, {}, {}
    for species in TEVY_SPECIES:
        missing = [_tevy_path(species, lod) for lod in range(3) if not _tevy_path(species, lod).is_file()]
        if missing:
            files = ", ".join(path.name for path in missing)
            print(f"WARNING FOREST TREES {species}: missing {files}; using procedural trees", flush=True)
            continue
        for lod in range(3):
            tevy[species, lod] = _tevy_template(species, lod, images)

    counts = Counter()
    triangles = Counter()
    mesh_triangles = {}
    for tree in forest.trees():
        species, x, y = tree["species"], tree["x"], tree["y"]
        distance = min(math.hypot(x - cam["x"], y - cam["y"]) for cam in forest.CAMERAS)
        level = 0 if distance < 35 else 1 if distance <= 90 else 2
        lod = tuple(LODS)[level]
        seed = f"{forest.SEED}:{tree['name']}"
        rng = random.Random(f"{seed}:placement")
        use_tevy = (species, level) in tevy
        if use_tevy and species == "beech" and level > 0:
            use_tevy = random.Random(f"{seed}:beech_source").random() >= 0.25

        yaw = math.radians(tree["yaw"])
        z = forest.ground_z(x, y)
        if use_tevy:
            templates, height = tevy[species, level]
            scale = tree["height"] / height
            width, depth = (rng.uniform(0.85, 1.15) * scale for _ in range(2))
            scale_xyz = (rng.choice((-width, width)), depth, scale)
            lean = math.radians(rng.uniform(0, 3))
            direction = rng.uniform(0, math.tau)
            rotation = (lean * math.cos(direction), lean * math.sin(direction), yaw)
            z -= 0.10  # Tuck the root collar into sloping terrain.
        else:
            key = species, tree["variant"], lod
            if key not in procedural:
                procedural[key] = _template(*key, bark, leaves)
            templates = procedural[key]
            scale = tree["height"] / HEIGHT
            scale_xyz = (scale * rng.uniform(0.9, 1.1), scale * rng.uniform(0.9, 1.1), scale)
            rotation = (0, 0, yaw)

        counts[species, level, use_tevy] += 1
        for template, suffix in zip(templates, ("trunk", "crown")):
            obj = template.copy()
            obj.name = f"{tree['name']}_{suffix}"
            obj.location = (x, y, z)
            obj.rotation_euler = rotation
            obj.scale = scale_xyz
            kind = "snag" if tree["dead"] else f"tree_{suffix}"
            occlusion = "opaque" if suffix == "trunk" else "see_through"
            source = TEVY_SOURCE if use_tevy else "procedural"
            if not use_tevy and suffix == "crown":
                path = LEAVES[species][0]
                if (common.ASSETS / path).is_file():
                    source += f" + {path}"
            reg.add(obj, kind, occlusion, source=source, collection="Trees",
                    species=species, height=tree["height"], lod=lod)
            mesh = obj.data
            if mesh not in mesh_triangles:
                mesh.calc_loop_triangles()
                mesh_triangles[mesh] = len(mesh.loop_triangles)
            triangles[species, level] += mesh_triangles[mesh]

    for species in forest.SPECIES:
        groups = []
        for level in range(3):
            model, recipe = counts[species, level, True], counts[species, level, False]
            groups.append(f"lod{level}={model + recipe} ({model} tevy, {recipe} procedural,"
                          f" {triangles[species, level]} tris)")
        print(f"FOREST TREES {species}: " + " | ".join(groups), flush=True)
    drawn = sum(triangles.values())
    print(f"FOREST TREES total: {sum(counts.values())} trees, {drawn} drawn tris, "
          f"{sum(mesh_triangles.values())} unique tris", flush=True)
    if drawn > TRIANGLE_BUDGET:
        raise RuntimeError(f"forest trees exceed the {TRIANGLE_BUDGET} triangle budget")
