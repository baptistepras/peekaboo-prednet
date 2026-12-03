"""The sprites of one scene, and the geometry that the truth, the rendering, and the validation share (step 4.2).

A v1 scene holds one digit, drawn with one sprite. A v2 scene also holds a second digit (spec.other_digit_index), and
the main digit of an identity swap is drawn with another sprite from spec.switch_frame on. SceneSprites gathers the
sprites a spec needs. The functions that take a scene also take a plain sprite for a spec with one digit, so the v1
code keeps working; given a plain sprite, a spec that needs more raises an error instead of being drawn incomplete.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from peekaboo.data.occluder import column_ink, visible_fraction
from peekaboo.data.spec import SequenceSpec


@dataclass(frozen=True)
class SceneSprites:
    """The tight ink sprites of a scene: the main digit, the one it turns into at the switch, and the second digit."""

    main: np.ndarray
    switch: np.ndarray | None = None
    other: np.ndarray | None = None


def scene_sprites(spec: SequenceSpec, sprite_of: Callable[[int], np.ndarray]) -> SceneSprites:
    """The sprites a spec needs, from a lookup of the digits of a pool (DigitPool.sprite, or a stored set's dict)."""
    return SceneSprites(sprite_of(spec.digit_index),
                        sprite_of(spec.switch_digit_index) if spec.has_switch else None,
                        sprite_of(spec.other_digit_index) if spec.has_other else None)


def as_scene(spec: SequenceSpec, sprites: SceneSprites | np.ndarray) -> SceneSprites:
    """The scene of a spec, from its sprites or from the sprite of its only digit."""
    scene = sprites if isinstance(sprites, SceneSprites) else SceneSprites(np.asarray(sprites))
    if spec.has_switch and scene.switch is None:
        raise ValueError(f"sequence {spec.index} of '{spec.split}' switches digits: pass its SceneSprites")
    if spec.has_other and scene.other is None:
        raise ValueError(f"sequence {spec.index} of '{spec.split}' holds a second digit: pass its SceneSprites")
    return scene


def switched(spec: SequenceSpec) -> np.ndarray:
    """(T,) frames where the main digit is drawn with the switch sprite."""
    frames = np.arange(spec.seq_len)
    return frames >= spec.switch_frame if spec.has_switch else np.zeros(spec.seq_len, dtype=bool)


def main_sprite(scene: SceneSprites, spec: SequenceSpec, t: int) -> np.ndarray:
    """The sprite of the main digit at frame t."""
    return scene.switch if spec.has_switch and t >= spec.switch_frame else scene.main


def main_sizes(spec: SequenceSpec, scene: SceneSprites) -> np.ndarray:
    """(T, 2) ink height and width of the main digit on every frame."""
    sizes = np.tile(np.array(scene.main.shape, dtype=np.int64), (spec.seq_len, 1))
    if spec.has_switch:
        sizes[switched(spec)] = scene.switch.shape
    return sizes


def main_bar_fraction(spec: SequenceSpec, sprites: SceneSprites | np.ndarray) -> np.ndarray:
    """(T,) share of the main digit's ink that the bar leaves visible, with the sprite of each frame."""
    scene = as_scene(spec, sprites)
    fractions = visible_fraction(column_ink(scene.main), spec.positions[:, 1], spec.bar_left, spec.bar_width)
    if spec.has_switch:
        late = visible_fraction(column_ink(scene.switch), spec.positions[:, 1], spec.bar_left, spec.bar_width)
        fractions = np.where(switched(spec), late, fractions)
    return fractions


def other_bar_fraction(spec: SequenceSpec, scene: SceneSprites) -> np.ndarray:
    """(T,) share of the second digit's ink that the bar leaves visible."""
    return visible_fraction(column_ink(scene.other), spec.other_positions[:, 1], spec.bar_left, spec.bar_width)


def box_gaps(first: np.ndarray, first_size: np.ndarray, second: np.ndarray, second_size: np.ndarray,
             axis: int | None = None) -> np.ndarray:
    """(T,) empty pixels between two ink boxes on every frame, given their top left corners (T, 2) and sizes ((2,) or
    (T, 2)): on one axis, or the larger of the two (negative where the boxes overlap)."""
    first_size, second_size = np.broadcast_to(first_size, first.shape), np.broadcast_to(second_size, second.shape)
    gaps = np.maximum(second - (first + first_size), first - (second + second_size))
    return gaps[:, axis] if axis is not None else gaps.max(axis=1)


def digit_gaps(spec: SequenceSpec, sprites: SceneSprites, axis: int | None = None) -> np.ndarray:
    """(T,) empty pixels between the ink boxes of the two digits of a spec, on every frame."""
    scene = as_scene(spec, sprites)
    return box_gaps(spec.positions, main_sizes(spec, scene), spec.other_positions,
                    np.array(scene.other.shape), axis)
