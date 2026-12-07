"""Condition names and shared color sampling for the nested OOD suites."""

from typing import NamedTuple


class Scene(NamedTuple):
    colors: str
    texture: bool = False
    light: bool = False
    distractors: bool = False


CANONICAL = ("unseen_color", "unseen_texture", "extreme_light", "distractors")
L1_REFERENCE = "l1_color_reference"
DIVERSE = ("unseen_color", "diverse_unseen_texture", "diverse_extreme_light", "diverse_distractors")
COMPOSITIONAL = ("comp_color_texture", "comp_color_light", "comp_texture_light",
                 "comp_color_light_texture", "comp_all")
NEW_SCENES = {
    L1_REFERENCE: Scene("l1"),
    "diverse_unseen_texture": Scene("l1", texture=True),
    "diverse_extreme_light": Scene("l1", light=True),
    "diverse_distractors": Scene("l1", distractors=True),
    "comp_color_texture": Scene("unseen", texture=True),
    "comp_color_light": Scene("unseen", light=True),
    "comp_texture_light": Scene("l1", texture=True, light=True),
    "comp_color_light_texture": Scene("unseen", texture=True, light=True),
    "comp_all": Scene("unseen", texture=True, light=True, distractors=True),
}
SEED_BASE = 1_000_000
EPISODES = 100


def l1_color_pair(seed):
    """Assign each consecutive block of 16 seeds all cube/table pairs exactly once."""
    return divmod((5 * (seed - SEED_BASE) + 7) % 16, 4)
