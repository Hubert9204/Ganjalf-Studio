# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf games: a realistic science-fiction pack out of Godot's third person shooter demo
(Juan Linietsky and Fernando Miguel Calabró, CC BY 3.0).

python scifi.py <the demo's files> <output folder>

Writes packs/scifi/*.gltf, whose textures are files the models share, and materials/<name>/ with the
demo's surfaces, for the models an agent makes itself.
"""

import json
import logging
import math
import re
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from PIL import Image

MODELS = "level/geometry/models"
# name: (file, the piece it is, more pieces that stand on the same spot)
PIECES = {
    "container_a": ("props", "prop_container2.", "prop_container2door"),
    "container_b": ("props", "prop_container3", "prop_container3door"),
    "container_open": ("props", "prop_container4topbottom.", ""),
    "container_frame": ("props", "prop_container4bare1.", ""),
    "crate_long_a": ("props", "prop_cargobox1_a.", "prop_cargobox1_alid"),
    "crate_long_b": ("props", "prop_cargobox2.", "prop_cargobox2door"),
    "crate_long_c": ("props", "prop_cargobox3.", "prop_cargobox3lid"),
    "crate_flat": ("props", "prop_cargobox4.", ""),
    "crate_heavy_a": ("props", "prop_cargobox5a.", ""),
    "crate_heavy_b": ("props", "prop_cargobox5b.", ""),
    "box_small_a": ("props", "prop_smallbox1.", ""),
    "box_small_b": ("props", "prop_smallbox2.", ""),
    "box_small_c": ("props", "prop_smallbox4.", ""),
    "barrel_a": ("props", "prop_barrel2.", ""),
    "barrel_b": ("props", "prop_barrel3.", ""),
    "barrel_cart": ("props", "prop_barrelcart.", ""),
    "barrier": ("props", "prop_barrier.", ""),
    "barrier_road": ("props", "prop_transitbarrierdirection", "prop_transitbarrierdirection_lights"),
    "floodlight": ("props", "prop_floodlight.", ""),
    "tripod_light": ("props", "prop_tripodlight.", ""),
    "light_stick": ("props", "prop_lightstick.", ""),
    "gas_tank_a": ("props", "prop_gastank1.", ""),
    "gas_tank_b": ("props", "prop_gastank2.", ""),
    "gas_tanks": ("props", "prop_gastriple.", ""),
    "pipe_large": ("props", "prop_largepipe.", ""),
    "pallet": ("props", "prop_pellet.", ""),
    "pallet_lift": ("props", "prop_cargolift.", ""),
    "steel_beam": ("props", "prop_steelbeam.", ""),
    "reactor_cylinder": ("props", "prop_reactorcylinder.", ""),
    "machine": ("props", "Reactor_greeblemachine.", ""),
    "welder_a": ("props", "prop_solderhose2.", ""),
    "welder_b": ("props", "prop_solderhose3.", ""),
    "fire_extinguisher": ("props", "props_fireextinguisher.", ""),
    "wheel_stop": ("props", "prop_wheelstop.", ""),
    "truck": ("props", "scificar_body", "scificar_|Cube.0"),
    "train_engine": ("props", "Scifitrain_locomotive.", "Scifitrain_locomotive|scifitrainwheel"),
    "train_car": ("props", "Scifitrain_passenger.", "Scifitrain_passenger|scifitrainwheel"),
    "pillar_tower": ("structure", "Circle.008", ""),
    "wall_panels": ("structure", "hall_circ1125_LowerDeckWall_2FlatWithPanels.000", ""),
    "wall_plain": ("structure", "hall_circ1125_LowerDeckWall_0Base.000", ""),
    "wall_pipes": ("structure", "hall_circ1125_LowerDeckWall_0BasePipes1.001", ""),
    "wall_high": ("structure", "hall_circ1125_upperdeckwall_0base.001", ""),
    "wall_tall_door": ("structure", "hall_circ1125_upperdeckwall_1doorinset.001", ""),
    "walkway": ("structure", "FLOORhall_circ1125_upperdeckfloor_0Base.000", ""),
    "road": ("structure", "FLOORhall_circ1125_Road_0Base", ""),
    "platform": ("structure", "hall_circ1125_ElevatorFloor.001", ""),
    "gate": ("structure", "00littledoorimposter.001", ""),
    "gate_reactor": ("structure", "doorreactor_imposter.001", ""),
}  # fmt: skip
# Moving ones: file, folders of their materials, the animations kept and the names the kit knows.
ACTORS = {
    "robot": (
        "player/model/player.glb",
        "player/model",
        {
            "Idle-cycle": "Idle", "walking_nogun-cycle": "Walk", "running_nogun-cycle": "Run",
            "walking_gun-cycle": "Walk_Gun", "running_gun-cycle": "Run_Gun", "Idlecombat-cycle": "Idle_Combat",
            "ARMCANNON-noexp": "Attack", "flinch1": "Hit_A", "flinch2": "Hit_B", "flinch_heavy": "Hit_Heavy",
            "jump_1_up": "Jump_Start", "jump_3_midair-cycle": "Jump_Idle", "jump_5_hardlanding": "Jump_Land",
            "strafe_left-cycle": "Strafe_Left", "strafe_right-cycle": "Strafe_Right", "strafe_back-cycle": "Walk_Back",
        },
    ),
    "war_machine": (
        "enemies/red_robot/model/red_robot.glb",
        "enemies/red_robot/model",
        {
            "Idle-cycle": "Idle", "Walk-cycle": "Walk", "Cannon_Fire_Recoil": "Attack", "Damage_take1": "Hit_A",
            "Damage_take2": "Hit_B", "Damage_heavy": "Hit_Heavy", "TurnLeft-cycle": "Turn_Left",
            "TurnRight-cycle": "Turn_Right",
        },
    ),
}  # fmt: skip
SURFACES = {
    "metal_panels": "tile_tech_panels", "metal_panels_colour": "tile_tech_panels_color",
    "metal_rivets": "tile_rivet_panels", "metal_painted": "tile_painted_gun_metal",
    "metal_plain": "tile_default_metal", "metal_steel": "tile_steel", "metal_silver": "tile_silver_metal",
    "metal_antislip": "tile_anti_slip_metal", "metal_grate": "floor_grate_wholes",
    "metal_floor": "tile_simple_floor", "scifi_floor": "tile_scifi_floor_panel",
    "scifi_pillars": "tile_metal_pillars", "carbon_fibre": "tile_carbon_fiber", "asphalt": "set_asphalt",
    "trim_a": "trim_misc_1", "trim_b": "trim_misc_2", "trim_lights": "trim_emission_lights",
}  # fmt: skip


def shader(path: Path) -> dict:
    """A StandardMaterial3D written as text: what a glTF material needs of it."""
    text = path.read_text(encoding = "utf-8", errors = "replace")
    files = {
        m[1]: m[0]
        for m in re.findall(r'type="Texture2D"[^\]]*?path="res://([^"]+)" id="([^"]+)"', text)
    }
    found: dict = {}
    for key, value in re.findall(r"^(\w+) = (.+)$", text, re.M):
        held = re.match(r'ExtResource\("([^"]+)"\)', value)
        numbers = re.match(r"(?:Color|Vector3)\(([^)]+)\)", value)
        if held:
            found[key] = files.get(held[1])
        elif numbers:
            found[key] = [float(n) for n in numbers[1].split(",")]
        else:
            try:
                found[key] = float(value)
            except ValueError:
                found[key] = value
    return found


class Pack:
    def __init__(self, source: Path, out: Path) -> None:
        self.source, self.out = source, out
        self.folder = out / "packs" / "scifi"
        self.folder.mkdir(parents = True, exist_ok = True)
        self.shaders: dict[str, dict] = {}
        for tres in sorted(source.rglob("*.tres")):
            found = shader(tres)
            if "StandardMaterial3D" in tres.read_text(encoding = "utf-8", errors = "replace")[:200]:
                self.shaders.setdefault(tres.stem, found)
        self.pictures: dict[tuple[str, int], str] = {}

    def picture(self, name: str, largest: int) -> str:
        """A texture as a JPEG next to the models, made once however many use it."""
        key = (name, largest)
        if key not in self.pictures:
            image = Image.open(self.source / name)
            see_through = (
                image.mode in ("RGBA", "LA") and image.getchannel("A").getextrema()[0] < 250
            )
            image = image.convert("RGBA" if see_through else "RGB")
            if max(image.size) > largest:
                image.thumbnail((largest, largest), Image.LANCZOS)
            target = f"{Path(name).stem}.{'png' if see_through else 'jpg'}"
            image.save(
                self.folder / target, **({} if see_through else {"quality": 90, "subsampling": 0})
            )
            self.pictures[key] = target
        return self.pictures[key]

    def material(self, name: str, document: dict) -> dict:
        about = self.shaders.get(re.sub(r"\.\d+$", "", name), {})
        atlas = (
            2048
            if not str(about.get("albedo_texture", "")).startswith("level/textures/structure")
            else 1024
        )

        def texture(kind: str) -> "dict | None":
            file = about.get(kind)
            if not file or not (self.source / file).is_file():
                return None
            uri = self.picture(file, atlas)
            images = document.setdefault("images", [])
            at = next((i for i, one in enumerate(images) if one.get("uri") == uri), None)
            if at is None:
                at = len(images)
                images.append(
                    {"uri": uri, "mimeType": "image/png" if uri.endswith("png") else "image/jpeg"}
                )
                document.setdefault("textures", []).append({"source": at, "sampler": 0})
            used = {"index": at}
            scale = about.get("uv1_scale")
            if scale and scale[:2] != [1.0, 1.0]:
                used["extensions"] = {"KHR_texture_transform": {"scale": scale[:2]}}
                known = document.setdefault("extensionsUsed", [])
                if "KHR_texture_transform" not in known:
                    known.append("KHR_texture_transform")
            return used

        colour = [min(1.0, c) for c in about.get("albedo_color", [1, 1, 1, 1])]
        orm = texture("roughness_texture") or texture("metallic_texture")
        made: dict = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": colour,
                "metallicFactor": 1.0 if orm else float(about.get("metallic", 0.0)),
                "roughnessFactor": 1.0 if orm else float(about.get("roughness", 0.6)),
            },
        }
        if base := texture("albedo_texture"):
            made["pbrMetallicRoughness"]["baseColorTexture"] = base
            if about["albedo_texture"] and self.pictures[(about["albedo_texture"], atlas)].endswith(
                "png"
            ):
                made.update(alphaMode = "MASK", alphaCutoff = 0.5, doubleSided = True)
        if orm:
            made["pbrMetallicRoughness"]["metallicRoughnessTexture"] = orm
            made["occlusionTexture"] = dict(orm)
        if normal := texture("normal_texture"):
            made["normalTexture"] = normal
        if about.get("emission_enabled") == "true":
            glow = texture("emission_texture")
            if glow:
                made["emissiveTexture"] = glow
            made["emissiveFactor"] = [1, 1, 1] if glow else about.get("emission", colour)[:3]
            strength = float(about.get("emission_energy_multiplier", 1.0))
            made["extensions"] = {
                "KHR_materials_emissive_strength": {"emissiveStrength": min(strength, 6.0)}
            }
            known = document.setdefault("extensionsUsed", [])
            if "KHR_materials_emissive_strength" not in known:
                known.append("KHR_materials_emissive_strength")
        if colour[3] < 1.0 or str(about.get("transparency", "0"))[0] == "1" or "glass" in name:
            made["alphaMode"] = "BLEND"
            if "glass" in name and "albedo_texture" not in about:
                made["pbrMetallicRoughness"]["baseColorFactor"] = [
                    *colour[:3],
                    min(colour[3], 0.35),
                ]
        return made

    def write(
        self,
        name: str,
        animations: bool = False,
    ) -> None:
        """Everything selected, as <name>.gltf with materials of our own."""
        target = self.folder / f"{name}.gltf"
        bpy.ops.export_scene.gltf(
            filepath = str(target), export_format = "GLTF_SEPARATE", use_selection = True,
            export_apply = not animations, export_yup = True, export_materials = "EXPORT", export_image_format = "NONE",
            export_animations = animations, export_animation_mode = "NLA_TRACKS",
            export_vertex_color = "NONE", export_tangents = False,
        )  # fmt: skip
        document = json.loads(target.read_text(encoding = "utf-8"))
        for key in ("images", "textures", "samplers"):
            document.pop(key, None)
        document["samplers"] = [
            {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
        ]
        document["materials"] = [
            self.material(m.get("name", ""), document) for m in document.get("materials", [])
        ]
        target.write_text(json.dumps(document, separators = (",", ":")), encoding = "utf-8")
        print(name, flush = True)

    def surfaces(self) -> None:
        for name, tres in SURFACES.items():
            about = self.shaders.get(tres, {})
            folder = self.out / "materials" / name
            for kind, key in (
                ("albedo", "albedo_texture"), ("normal", "normal_texture"),
                ("orm", "roughness_texture"), ("glow", "emission_texture"),
            ):  # fmt: skip
                file = about.get(key) or (about.get("metallic_texture") if kind == "orm" else None)
                if not file or not (self.source / file).is_file():
                    continue
                folder.mkdir(parents = True, exist_ok = True)
                image = Image.open(self.source / file).convert("RGB")
                image.thumbnail((1024, 1024), Image.LANCZOS)
                image.save(folder / f"{kind}.jpg", quality = 90, subsampling = 0)


def load(path: Path) -> list:
    bpy.ops.wm.read_factory_settings(use_empty = True)
    bpy.ops.import_scene.gltf(filepath = str(path))
    return list(bpy.data.objects)


def box(things) -> tuple[Vector, Vector]:
    corners = [o.matrix_world @ Vector(c) for o in things for c in o.bound_box]
    return (
        Vector([min(c[i] for c in corners) for i in range(3)]),
        Vector([max(c[i] for c in corners) for i in range(3)]),
    )


def pieces(pack: Pack) -> None:
    for file in ("props", "structure"):
        objects = [
            o for o in load(pack.source / MODELS / f"{file}.glb")
            if o.type == "MESH" and "col" not in o.name.rsplit("-", 1)[-1]
        ]  # fmt: skip
        for name, (where, start, more) in PIECES.items():
            if where != file:
                continue
            first = next((o for o in objects if o.name == start or o.name.startswith(start)), None)
            if first is None:
                raise SystemExit(f"{file}.glb has no {start}")
            chosen = [first]
            if more:
                low, high = box([first])
                room = Vector((0.6, 0.6, 1.2))
                for other in objects:
                    a, b = box([other])
                    middle = (a + b) / 2
                    if other is not first and re.match(more, other.name) and all(
                        low[i] - room[i] < middle[i] < high[i] + room[i] for i in range(3)
                    ):  # fmt: skip
                        chosen.append(other)
            for other in bpy.data.objects:
                other.select_set(False)
            copies = []
            for one in chosen:
                copy = one.copy()
                copy.data = one.data.copy()
                copy.parent, copy.matrix_world = None, one.matrix_world.copy()
                bpy.context.scene.collection.objects.link(copy)
                copies.append(copy)
            low, high = box(copies)
            wide = high - low
            # Along its longer side it lies east to west, as the kit's own walls do.
            turned = (
                Matrix.Rotation(math.radians(90), 4, "Z")
                if wide.y > wide.x * 1.15 and "wall" in name
                else Matrix()
            )
            shift = Matrix.Translation(-Vector(((low.x + high.x) / 2, (low.y + high.y) / 2, low.z)))
            for copy in copies:
                copy.data.transform(turned @ shift @ copy.matrix_world)
                copy.matrix_world = Matrix()
                while len(copy.data.uv_layers) > 1:
                    copy.data.uv_layers.remove(copy.data.uv_layers[-1])
                copy.select_set(True)
            bpy.context.view_layer.objects.active = copies[0]
            if len(copies) > 1:
                bpy.ops.object.join()
            bpy.context.view_layer.objects.active.name = name
            pack.write(name)
            bpy.data.objects.remove(bpy.context.view_layer.objects.active)


def actors(pack: Pack) -> None:
    for name, (file, _, wanted) in ACTORS.items():
        objects = load(pack.source / file)
        rig = next(o for o in objects if o.type == "ARMATURE")
        for one in objects:
            keep = one is rig or (
                one.type == "MESH" and one.parent is not None and one.data.materials
            )
            one.select_set(bool(keep))
        rig.animation_data.action = None
        for track in list(rig.animation_data.nla_tracks):
            rig.animation_data.nla_tracks.remove(track)
        for old, new in wanted.items():
            action = bpy.data.actions.get(old) or next(
                a for a in bpy.data.actions if a.name.startswith(old)
            )
            track = rig.animation_data.nla_tracks.new()
            track.name = new
            track.strips.new(new, int(action.frame_range[0]), action).name = new
        pack.write(name, animations = True)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    made = Pack(Path(sys.argv[1]), Path(sys.argv[2]))
    made.surfaces()
    pieces(made)
    actors(made)
