"""Episode-level visual domain randomization for ManiSkill PickCube-v1."""

from colorsys import hls_to_rgb
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np
import sapien
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env
from PIL import Image

from ood_protocol import CANONICAL, NEW_SCENES, l1_color_pair


OOD_CONDITIONS = CANONICAL
COLOR_DIAGNOSTICS = ("unseen_cube_color", "unseen_table_color")
DR_DESIGNS = ("legacy", "nested")

TRAIN_COLORS = (
    ("439BD1", "4DAC63", "31A69A"),
    ("7E9CAD", "82AE9A", "7085A6"),
)
OOD_COLORS = (
    ("FFC24A", "ED607E", "F88D56"),
    ("D59B67", "D690A2", "DFBD82"),
)
TRAIN_TEXTURES = ("stripes", "checker")
OOD_TEXTURES = ("dots", "rings")
TRAIN_LIGHT = (0.75, 1.25)
OOD_LIGHT = ((0.15, 0.35), (1.8, 2.2))


def _cube_hue(hue):
    rgb = hls_to_rgb(hue / 360, 0.46, 0.80)
    return "".join(f"{round(channel * 255):02X}" for channel in rgb)


# None uses the exact material imported by PickCube. The original red cube
# anchors the training hues at 0 degrees, between the two held-out hues.
NESTED_TRAIN_COLORS = (
    (None, *(_cube_hue(hue) for hue in (90, 180, 270))),
    (None, "C4BAA8", "858585", "455665"),  # Original wood, beige gray, gray, blue gray.
)
NESTED_OOD_COLORS = (
    tuple(_cube_hue(hue) for hue in (45, 135, 225, 315)),
    ("A08E80", "667584"),  # Taupe and slate gray.
)
ORIGINAL_APPEARANCE_PROBABILITY = 0.25

_PICK_CUBE = "PickCube-v1"
_RANDOMIZED_PICK_CUBE = "VisualRandomizedPickCube-v1"


def make_env(env_id: str, env_kwargs: dict, level: int = 0, ood: str | None = None,
             *, design: str = "legacy") -> gym.Env:
    """Create one CPU-physics training or evaluation environment."""
    if not isinstance(level, Integral) or isinstance(level, bool) or level not in range(4):
        raise ValueError("level must be an integer from 0 to 3")
    if design not in DR_DESIGNS:
        raise ValueError(f"unknown randomization design {design!r}; choose from {DR_DESIGNS}")
    conditions = (*OOD_CONDITIONS, *COLOR_DIAGNOSTICS, *NEW_SCENES)
    if ood is not None and ood not in conditions:
        raise ValueError(f"unknown OOD condition {ood!r}; choose from {conditions}")
    if ood in NEW_SCENES and design != "nested":
        raise ValueError(f"{ood} requires design='nested'")
    kwargs = dict(env_kwargs)
    if kwargs.pop("num_envs", 1) != 1:
        raise ValueError("make_env requires num_envs=1")
    if kwargs.setdefault("sim_backend", "cpu") not in ("cpu", "physx_cpu"):
        raise ValueError("make_env requires CPU physics")
    if level == 0 and ood is None:
        return gym.make(env_id, num_envs=1, **kwargs)
    if env_id != _PICK_CUBE:
        raise ValueError(f"visual randomization supports only {_PICK_CUBE}")
    return gym.make(_RANDOMIZED_PICK_CUBE, num_envs=1, level=int(level), ood=ood, design=design, **kwargs)


def _rgba(hex_color):
    return [int(hex_color[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0]


def _texture_pattern(pattern, repeats):
    y, x = np.indices((128, 128), dtype=np.float32) / 128
    if pattern == "stripes":
        mask = (x + y) * repeats % 1 < 0.5
    elif pattern == "checker":
        mask = (np.floor(x * repeats) + np.floor(y * repeats)) % 2 == 0
    else:
        radius = np.hypot(x * repeats % 1 - 0.5, y * repeats % 1 - 0.5)
        mask = radius < 0.28 if pattern == "dots" else (0.22 < radius) & (radius < 0.40)
    return np.where(mask, 1.25, 0.70)


def _texture_rgb(texture):
    rgb = texture.download()[:, :, :3].astype(np.float32) / 255
    if texture.is_srgb:
        rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return rgb


def _make_texture(directory, name, luminance, color):
    # In SAPIEN's shader the texture supplies the base color. Bake the tint in.
    texels = np.empty((*luminance.shape, 4), dtype=np.uint8)
    texels[:, :, :3] = np.rint(np.clip(luminance[:, :, None] * color, 0, 1) * 255)
    texels[:, :, 3] = 255
    path = Path(directory) / f"{name}.png"
    Image.fromarray(texels).save(path)
    return sapien.render.RenderTexture2D(str(path), mipmap_levels=4, srgb=False)


def _copy_material(original):
    """Copy parameters and texture references without mutating the imported material."""
    material = sapien.render.RenderMaterial(
        emission=original.emission, base_color=original.base_color, specular=original.specular,
        roughness=original.roughness, metallic=original.metallic, transmission=original.transmission,
        ior=original.ior, transmission_roughness=original.transmission_roughness,
    )
    for name in (
        "base_color_texture", "emission_texture", "metallic_texture", "normal_texture",
        "roughness_texture", "transmission_texture",
    ):
        texture = getattr(original, name)
        if texture is not None:
            setattr(material, name, texture)
    return material


def _isolate_tabletop_material(table):
    """Give this scene its own tabletop material while preserving the table mesh."""
    entity = table._objs[0]
    original = entity.find_component_by_type(sapien.render.RenderBodyComponent)
    replacement = sapien.render.RenderBodyComponent()
    tabletop = []
    for shape in original.render_shapes:
        for part in shape.parts:
            material = part.material
            # PickCube's table.glb has a textured top and untextured legs.
            if material.base_color_texture is not None:
                material = _copy_material(material)
                tabletop.append(material)
            mesh = sapien.render.RenderShapeTriangleMesh(
                part.vertices, part.triangles, part.get_vertex_normal(), part.get_vertex_uv(), material,
            )
            mesh.scale = shape.scale
            mesh.local_pose = shape.local_pose
            mesh.front_face = shape.front_face
            replacement.attach(mesh)
    if not tabletop:
        raise RuntimeError("could not find the textured tabletop in PickCube's table.glb")
    entity.remove_component(original)
    entity.add_component(replacement)
    return tabletop


@register_env(_RANDOMIZED_PICK_CUBE, max_episode_steps=gym.spec(_PICK_CUBE).max_episode_steps)
class _RandomizedPickCube(PickCubeEnv):
    def __init__(self, *, level, ood, design="legacy", **kwargs):
        nested_training = design == "nested" and ood is None
        self._refresh_materials = design == "nested"
        self._keep_original_texture = nested_training and level >= 2
        self._keep_original_light = nested_training and level >= 3
        cube_colors, table_colors = NESTED_OOD_COLORS if design == "nested" else OOD_COLORS
        self._colors = {
            "unseen_color": (cube_colors, table_colors),
            "unseen_cube_color": (cube_colors, (None,)),
            "unseen_table_color": ((None,), table_colors),
        }.get(ood)
        self._patterns = OOD_TEXTURES if ood == "unseen_texture" else None
        self._light_ranges = OOD_LIGHT if ood == "extreme_light" else None
        self._use_distractors = ood == "distractors"
        self._eval_scene = NEW_SCENES.get(ood)
        self._visual_seed = None
        self.ood_sample = None
        if self._eval_scene:
            self._colors = NESTED_TRAIN_COLORS if self._eval_scene.colors == "l1" else NESTED_OOD_COLORS
            self._patterns = OOD_TEXTURES if self._eval_scene.texture else None
            self._light_ranges = OOD_LIGHT if self._eval_scene.light else None
            self._use_distractors = self._eval_scene.distractors
        if ood is None:
            if level >= 1:
                self._colors = NESTED_TRAIN_COLORS if nested_training else TRAIN_COLORS
            self._patterns = TRAIN_TEXTURES if level >= 2 else None
            self._light_ranges = (TRAIN_LIGHT,) if level >= 3 else None
        self._visual_rng = np.random.default_rng()
        super().__init__(**kwargs)

    def reset(self, *, seed=None, options=None):
        self._visual_seed = None if seed is None else np.asarray(seed).item()
        if seed is not None:
            # ManiSkill passes a one-element seed list on construction.
            self._visual_rng = np.random.default_rng(self._visual_seed)
        if options is not None and "reset_to_env_states" in options:
            # A cached camera observation predates this reset's appearance.
            state = dict(options["reset_to_env_states"])
            state.pop("obs", None)
            options = dict(options, reset_to_env_states=state)
        return super().reset(seed=seed, options=options)

    def _load_scene(self, options):
        super()._load_scene(options)
        if self._colors or self._patterns:
            cube, table = self.cube._objs[0], self.table_scene.table._objs[0]
            cube_body = cube.find_component_by_type(sapien.render.RenderBodyComponent)
            self._materials = (
                [cube_body.render_shapes[0].material],
                _isolate_tabletop_material(self.table_scene.table),
            )
            self._original_materials = tuple(
                [(material.base_color.copy(), material.base_color_texture) for material in group]
                for group in self._materials
            )
            self._render_bodies = (cube_body, table.find_component_by_type(sapien.render.RenderBodyComponent))
            self._textures = self._build_texture_bank(self._patterns)
            self._unpatterned_textures = (
                self._build_texture_bank(None) if self._keep_original_texture else None
            )
        if self._use_distractors:
            self._distractors = []
            for shape_type, size, color in (
                (sapien.render.RenderShapeBox, [0.018, 0.018, 0.030], "4784BA"),
                (sapien.render.RenderShapeSphere, 0.026, "F5C24F"),
            ):
                shape = shape_type(size, sapien.render.RenderMaterial(base_color=_rgba(color)))
                entity = sapien.Entity()
                entity.add_component(sapien.render.RenderBodyComponent().attach(shape))
                self.scene.sub_scenes[0].add_entity(entity)
                self._distractors.append(entity)

    def _build_texture_bank(self, pattern_names):
        patterns = tuple(
            _texture_pattern(pattern, repeats) for pattern in (pattern_names or ()) for repeats in (2, 4)
        )
        prefix = "pattern_" if patterns and self._keep_original_texture else ""
        bank = []
        with TemporaryDirectory(prefix="pickcube-textures-") as directory:
            for surface, materials in enumerate(self._materials):
                original = materials[0]
                original_texture = original.base_color_texture
                if not patterns and original_texture is None:
                    bank.append(None)
                    continue
                variants = patterns
                palette = self._colors[surface] if self._colors else (None,)
                original_rgb = _texture_rgb(original_texture) if original_texture is not None else None
                native_color = (original.base_color[:3] if original_rgb is None
                                else original_rgb.mean(axis=(0, 1)))
                if not variants:
                    # Keep the tabletop grain when the only shift is color.
                    luminance = original_rgb @ np.array([0.2126, 0.7152, 0.0722])
                    variants = (luminance / luminance.mean(),)
                bank.append(tuple(
                    (original_texture,) if color is None and not patterns else tuple(
                        _make_texture(directory, f"{prefix}{surface}_{c}_{t}", luminance,
                                      native_color if color is None else np.asarray(_rgba(color)[:3]))
                        for t, luminance in enumerate(variants)
                    )
                    for c, color in enumerate(palette)
                ))
        return bank

    def _randomize_materials(self, colors, textures, color_pair=None):
        banks = self._textures
        patterned = bool(self._patterns)
        if self._keep_original_texture and textures.random() < ORIGINAL_APPEARANCE_PROBABILITY:
            banks = self._unpatterned_textures
            patterned = False
        selected_colors, selected_patterns = [], []
        for surface, (materials, bank, originals) in enumerate(zip(self._materials, banks, self._original_materials)):
            color = None
            color_idx = 0
            if self._colors:
                palette = self._colors[surface]
                color_idx = colors.integers(len(palette)) if color_pair is None else color_pair[surface]
                color = palette[color_idx]
            selected_colors.append(color or "original")
            texture = None
            pattern = None
            if bank is not None:
                variants = bank[color_idx]
                texture_idx = textures.integers(len(variants))
                texture = variants[texture_idx]
                if patterned:
                    pattern = f"{self._patterns[texture_idx // 2]}:{(2, 4)[texture_idx % 2]}"
            selected_patterns.append(pattern)
            texture_applied = False
            for material, (original_color, original_texture) in zip(materials, originals):
                if self._colors:
                    material.base_color = original_color if color is None else _rgba(color)
                if self._keep_original_texture or (self._colors and color is None) or bank is not None:
                    target_texture = original_texture if color is None and not patterned else texture
                    material.base_color_texture = target_texture
                    texture_applied = True
            if self._refresh_materials and texture_applied:
                # Refresh the render scene after changing a material's texture.
                # See https://github.com/haosulab/SAPIEN/issues/234
                body = self._render_bodies[surface]
                body.disable()
                body.enable()
        return selected_colors, selected_patterns

    def _load_lighting(self, options):
        super()._load_lighting(options)
        if self._light_ranges:
            self._ambient = np.array(self.scene.ambient_light)
            self._lights = [
                (component, np.array(component.color))
                for entity in self.scene.sub_scenes[0].entities
                for component in entity.components
                if isinstance(component, sapien.render.RenderDirectionalLightComponent)
            ]

    def _clear_sim_state(self):
        super()._clear_sim_state()
        # This reset hook runs after any scene rebuild, and before camera capture.
        # Always draw the same streams so enabling a factor leaves the others paired.
        episode_key = self._visual_rng.integers(2**32)
        colors, textures, light, distractors = (
            np.random.default_rng(key) for key in np.random.SeedSequence(episode_key).spawn(4)
        )
        selected_colors, selected_patterns = None, None
        if self._colors or self._patterns:
            pair = None
            if self._eval_scene and self._eval_scene.colors == "l1" and self._visual_seed is not None:
                pair = l1_color_pair(self._visual_seed)
            selected_colors, selected_patterns = self._randomize_materials(colors, textures, pair)
        scale = 1.0
        if self._light_ranges:
            if self._keep_original_light and light.random() < ORIGINAL_APPEARANCE_PROBABILITY:
                scale = 1.0
            else:
                scale = light.uniform(*self._light_ranges[light.integers(len(self._light_ranges))])
            self.scene.set_ambient_light(self._ambient * scale)
            for component, original_color in self._lights:
                component.color = original_color * scale
        positions = []
        if self._use_distractors:
            center_x, center_y = self.cube_spawn_center
            for entity, side, height in zip(self._distractors, (-1, 1), (0.030, 0.026)):
                x = center_x + distractors.uniform(-0.08, 0.08)
                y = center_y + side * (self.cube_spawn_half_size + distractors.uniform(0.08, 0.16))
                entity.pose = sapien.Pose([x, y, height])
                positions.append([float(x), float(y), height])
        if self._eval_scene:
            self.ood_sample = dict(colors=selected_colors, patterns=selected_patterns,
                                   light=float(scale), distractors=positions)
