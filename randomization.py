"""Episode-level visual domain randomization for ManiSkill PickCube-v1."""

from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np
import sapien
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv
from mani_skill.utils.registration import register_env
from PIL import Image


OOD_CONDITIONS = ("unseen_color", "unseen_texture", "extreme_light", "distractors")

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

_PICK_CUBE = "PickCube-v1"
_RANDOMIZED_PICK_CUBE = "VisualRandomizedPickCube-v1"


def make_env(env_id: str, env_kwargs: dict, level: int = 0, ood: str | None = None) -> gym.Env:
    """Create one CPU-physics env. An OOD condition applies one shift to L0."""
    if not isinstance(level, Integral) or isinstance(level, bool) or level not in range(4):
        raise ValueError("level must be an integer from 0 to 3")
    if ood is not None and ood not in OOD_CONDITIONS:
        raise ValueError(f"unknown OOD condition {ood!r}; choose from {OOD_CONDITIONS}")
    kwargs = dict(env_kwargs)
    if kwargs.pop("num_envs", 1) != 1:
        raise ValueError("make_env requires num_envs=1")
    if kwargs.setdefault("sim_backend", "cpu") not in ("cpu", "physx_cpu"):
        raise ValueError("make_env requires CPU physics")
    if level == 0 and ood is None:
        return gym.make(env_id, num_envs=1, **kwargs)
    if env_id != _PICK_CUBE:
        raise ValueError(f"visual randomization supports only {_PICK_CUBE}")
    return gym.make(_RANDOMIZED_PICK_CUBE, num_envs=1, level=int(level), ood=ood, **kwargs)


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
    def __init__(self, *, level, ood, **kwargs):
        self._colors = OOD_COLORS if ood == "unseen_color" else None
        self._patterns = OOD_TEXTURES if ood == "unseen_texture" else None
        self._light_ranges = OOD_LIGHT if ood == "extreme_light" else None
        self._use_distractors = ood == "distractors"
        if ood is None:
            self._colors = TRAIN_COLORS if level >= 1 else None
            self._patterns = TRAIN_TEXTURES if level >= 2 else None
            self._light_ranges = (TRAIN_LIGHT,) if level >= 3 else None
        self._visual_rng = np.random.default_rng()
        super().__init__(**kwargs)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            # ManiSkill passes a one-element seed list on construction.
            self._visual_rng = np.random.default_rng(np.asarray(seed).item())
        if options is not None and "reset_to_env_states" in options:
            # A cached camera observation predates this reset's appearance.
            state = dict(options["reset_to_env_states"])
            state.pop("obs", None)
            options = dict(options, reset_to_env_states=state)
        return super().reset(seed=seed, options=options)

    def _load_scene(self, options):
        super()._load_scene(options)
        if self._colors or self._patterns:
            cube_body = self.cube._objs[0].find_component_by_type(sapien.render.RenderBodyComponent)
            self._materials = (
                [cube_body.render_shapes[0].material],
                _isolate_tabletop_material(self.table_scene.table),
            )
            self._textures = self._build_texture_bank()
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

    def _build_texture_bank(self):
        patterns = tuple(
            _texture_pattern(pattern, repeats) for pattern in (self._patterns or ()) for repeats in (2, 4)
        )
        bank = []
        with TemporaryDirectory(prefix="pickcube-textures-") as directory:
            for surface, materials in enumerate(self._materials):
                original = materials[0]
                original_texture = original.base_color_texture
                if not patterns and original_texture is None:
                    bank.append(None)
                    continue
                variants = patterns
                if self._colors:
                    palette = [np.asarray(_rgba(color)[:3]) for color in self._colors[surface]]
                elif original_texture is None:
                    palette = [np.asarray(original.base_color[:3])]
                else:
                    palette = [_texture_rgb(original_texture).mean(axis=(0, 1))]
                if not variants:
                    # Keep the tabletop grain when the only shift is color.
                    luminance = _texture_rgb(original_texture) @ np.array([0.2126, 0.7152, 0.0722])
                    variants = (luminance / luminance.mean(),)
                bank.append(tuple(
                    tuple(
                        _make_texture(directory, f"{surface}_{c}_{t}", luminance, color)
                        for t, luminance in enumerate(variants)
                    )
                    for c, color in enumerate(palette)
                ))
        return bank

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
        if self._colors or self._patterns:
            for surface, (materials, bank) in enumerate(zip(self._materials, self._textures)):
                color_idx = 0
                if self._colors:
                    palette = self._colors[surface]
                    color_idx = colors.integers(len(palette))
                    for material in materials:
                        material.base_color = _rgba(palette[color_idx])
                if bank is not None:
                    variants = bank[color_idx]
                    texture = variants[textures.integers(len(variants))]
                    for material in materials:
                        material.base_color_texture = texture
        if self._light_ranges:
            scale = light.uniform(*self._light_ranges[light.integers(len(self._light_ranges))])
            self.scene.set_ambient_light(self._ambient * scale)
            for component, original_color in self._lights:
                component.color = original_color * scale
        if self._use_distractors:
            center_x, center_y = self.cube_spawn_center
            for entity, side, height in zip(self._distractors, (-1, 1), (0.030, 0.026)):
                x = center_x + distractors.uniform(-0.08, 0.08)
                y = center_y + side * (self.cube_spawn_half_size + distractors.uniform(0.08, 0.16))
                entity.pose = sapien.Pose([x, y, height])
