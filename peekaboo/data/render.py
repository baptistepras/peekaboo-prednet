"""Pixel rendering of a SequenceSpec: amodal digit frames, observed RGB frames, and modal masks.

Only the amodal frames (one uint8 channel) need to be stored: the observed frames and the masks are rebuilt exactly
from them and the spec. A v2 scene (step 4.2) has amodal frames for each digit: those of the main digit (`amodal`, as
in v1) and those of the second digit (`other`); the observed frames show both, in the same color.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from peekaboo.data.occluder import VisibilityThresholds
from peekaboo.data.scene import SceneSprites, as_scene, main_sprite
from peekaboo.data.spec import SequenceSpec
from peekaboo.data.truth import FrameTruth, compute_other_truth, compute_truth


@dataclass(frozen=True)
class RenderSettings:
    """Colors: the digit's RGB weights (applied to its intensity) and the bar's gray level on every channel."""

    digit_rgb: tuple[float, float, float] = (1.0, 0.0, 0.0)
    bar_value: int = 128

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "RenderSettings":
        """Build the settings from the render section of a data config."""
        render = config["render"]
        return cls(digit_rgb=tuple(float(c) for c in render["digit_rgb"]),
                   bar_value=int(round(float(render["bar_gray"]) * 255)))


@dataclass(frozen=True)
class RenderedSequence:
    """All pixel arrays of one sequence, with its exact ground truth."""

    spec: SequenceSpec
    observed: np.ndarray    # (T, H, W, 3) uint8, what the models see
    amodal: np.ndarray      # (T, H, W) uint8, digit intensity without occluder or blackout
    modal_mask: np.ndarray  # (T, H, W) bool, ink pixels visible on screen
    truth: FrameTruth
    other_amodal: np.ndarray | None = None  # (T, H, W) uint8, the second digit's intensity (step 4.2)
    other_truth: FrameTruth | None = None

    @property
    def amodal_mask(self) -> np.ndarray:
        """All ink pixels, hidden or not."""
        return self.amodal > 0


def render_amodal(spec: SequenceSpec, sprite: SceneSprites | np.ndarray) -> np.ndarray:
    """Return the main digit's intensity on every frame, ignoring the bar and blackouts, and empty where the digit is
    absent. A scene with a switch draws the switch sprite from the switch frame on."""
    scene = as_scene(spec, sprite)
    frames = np.zeros((spec.seq_len, spec.frame_height, spec.frame_width), dtype=np.uint8)
    for t in np.flatnonzero(spec.digit_present):
        drawn = main_sprite(scene, spec, int(t))
        height, width = drawn.shape
        y, x = spec.positions[t]
        frames[t, y:y + height, x:x + width] = drawn
    return frames


def render_other(spec: SequenceSpec, sprites: SceneSprites | np.ndarray) -> np.ndarray | None:
    """Return the second digit's intensity on every frame, ignoring the bar and blackouts (None without one)."""
    if not spec.has_other:
        return None
    sprite = as_scene(spec, sprites).other
    frames = np.zeros((spec.seq_len, spec.frame_height, spec.frame_width), dtype=np.uint8)
    height, width = sprite.shape
    for t, (y, x) in enumerate(spec.other_positions):
        frames[t, y:y + height, x:x + width] = sprite
    return frames


def bar_columns(spec: SequenceSpec) -> np.ndarray:
    """Return a boolean mask over image columns: True under the bar."""
    columns = np.zeros(spec.frame_width, dtype=bool)
    columns[spec.bar_left:spec.bar_left + spec.bar_width] = True
    return columns


def compose_observed(amodal: np.ndarray, spec: SequenceSpec, settings: RenderSettings,
                     other: np.ndarray | None = None) -> np.ndarray:
    """Build the observed RGB frames: colored digits, bar drawn on top, blackout frames all zero. `other` is the
    second digit's amodal frames, which a spec with a second digit needs; the two digits never touch."""
    if spec.has_other and other is None:
        raise ValueError(f"sequence {spec.index} of '{spec.split}' holds a second digit: pass its frames")
    ink = amodal if other is None else np.maximum(amodal, other)
    observed = np.zeros(amodal.shape + (3,), dtype=np.uint8)
    for channel, weight in enumerate(settings.digit_rgb):
        if weight == 1.0:
            observed[..., channel] = ink
        elif weight > 0.0:
            observed[..., channel] = np.rint(ink * weight).astype(np.uint8)
    observed[:, :, bar_columns(spec), :] = settings.bar_value
    observed[list(spec.blackout_frames)] = 0
    return observed


def modal_mask(amodal: np.ndarray, spec: SequenceSpec) -> np.ndarray:
    """Return the ink pixels of one digit's amodal frames that are visible on screen (not under the bar, not blacked
    out)."""
    mask = amodal > 0
    mask[:, :, bar_columns(spec)] = False
    mask[list(spec.blackout_frames)] = False
    return mask


def render_sequence(spec: SequenceSpec, sprite: SceneSprites | np.ndarray, settings: RenderSettings,
                    thresholds: VisibilityThresholds) -> RenderedSequence:
    """Render every pixel array of a spec and attach its ground truth (the sprites of its scene for a v2 spec)."""
    scene = as_scene(spec, sprite)
    amodal, other = render_amodal(spec, scene), render_other(spec, scene)
    return RenderedSequence(spec=spec, observed=compose_observed(amodal, spec, settings, other), amodal=amodal,
                            modal_mask=modal_mask(amodal, spec), truth=compute_truth(spec, scene, thresholds),
                            other_amodal=other, other_truth=compute_other_truth(spec, scene, thresholds))


def _centroids(weights: np.ndarray) -> np.ndarray:
    """Return the (y, x) centroid of each frame of a (T, H, W) weight array, NaN for empty frames."""
    mass = weights.sum(axis=(1, 2))
    ys = np.arange(weights.shape[1])[None, :, None]
    xs = np.arange(weights.shape[2])[None, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        center = np.stack([(weights * ys).sum(axis=(1, 2)), (weights * xs).sum(axis=(1, 2))], axis=1) / mass[:, None]
    center[mass <= 0] = np.nan
    return center


def measure_from_pixels(rendered: RenderedSequence) -> dict[str, np.ndarray]:
    """Recompute the visible fraction and both centers from the pixels, to check them against the exact truth; for a
    scene with a second digit, its own as well (keys prefixed with other_)."""
    digits = {"": (rendered.amodal, rendered.modal_mask)}
    if rendered.other_amodal is not None:
        digits["other_"] = (rendered.other_amodal, modal_mask(rendered.other_amodal, rendered.spec))
    out = {}
    for prefix, (frames, mask) in digits.items():
        amodal = frames.astype(np.float64)
        visible = amodal * mask
        total = amodal.sum(axis=(1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            fraction = np.where(total > 0, visible.sum(axis=(1, 2)) / total, 0.0)
        out.update({f"{prefix}visible_fraction": fraction, f"{prefix}center": _centroids(amodal),
                    f"{prefix}modal_center": _centroids(visible)})
    return out
