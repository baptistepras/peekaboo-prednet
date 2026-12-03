"""Per frame and per sequence ground truth, computed exactly from a spec and its digit sprite (no pixels needed).

Frame states extend the occluder states with blackout and absent frames. Each frame also says whether the digit is
in contact with the bar as part of the main event (the one the sequence was built around), as part of another
contact outside the analysis window, or not at all. The second digit of a v2 scene (step 4.2) has its own truth
(compute_other_truth), with the same fields.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from peekaboo.data.occluder import FULLY_VISIBLE, STATE_OCCLUDED, VisibilityThresholds, visibility_states
from peekaboo.data.scene import SceneSprites, as_scene, switched
from peekaboo.data.spec import SequenceSpec

STATE_BLACKOUT, STATE_ABSENT = 3, 4
STATE_NAMES = ("visible", "partial", "occluded", "blackout", "absent")
EPISODE_NONE, EPISODE_MAIN, EPISODE_OTHER = 0, 1, 2


@dataclass(frozen=True)
class FrameTruth:
    """Ground truth per frame, in pixels and (y, x) order, with pixel centers at integer coordinates."""

    center: np.ndarray            # (T, 2) intensity weighted centroid of all the ink (amodal), NaN when absent
    modal_center: np.ndarray      # (T, 2) centroid of the visible ink only, NaN when no ink is visible
    velocity: np.ndarray          # (T, 2) velocity leaving each frame, px/frame
    visible_fraction: np.ndarray  # (T,) share of the ink visible on screen (0 when absent or blacked out)
    state: np.ndarray             # (T,) index into STATE_NAMES
    episode: np.ndarray           # (T,) EPISODE_NONE, EPISODE_MAIN, or EPISODE_OTHER
    in_window: np.ndarray         # (T,) inside the analysis window


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the (first, last) indices of each stretch of consecutive True values."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2])]


def main_reference_frame(spec: SequenceSpec) -> int:
    """Return a frame inside the main event: the entry frame, or the last hidden frame if the digit appears from nowhere.

    The reappearance frame itself would not do: a thin, fast digit can be fully visible on it, off the bar.
    """
    if spec.entry_frame >= 0:
        return spec.entry_frame
    return spec.actual_reappear_frame - 1


def ink_geometry(sprite: np.ndarray, positions: np.ndarray, bar_left: int,
                 bar_width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For a sprite at these top left corners (T, 2): the share of its ink that the bar leaves visible (T,), the
    centroid of all its ink (T, 2), and the centroid of its ink off the bar (T, 2), NaN where none is off the bar."""
    height, width = sprite.shape
    ink = sprite.astype(np.float64) / 255.0
    col_ink = ink.sum(axis=0)                               # ink of each sprite column
    col_y = (ink * np.arange(height)[:, None]).sum(axis=0)  # y moment of each column
    col_x = col_ink * np.arange(width)                      # x moment of each column
    total = col_ink.sum()

    # the bar covers whole columns, so visibility is decided column by column
    cols = positions[:, 1][:, None] + np.arange(width)[None, :]
    visible_cols = ~((cols >= bar_left) & (cols < bar_left + bar_width))
    visible_ink = (visible_cols * col_ink).sum(axis=1)

    offset = positions.astype(np.float64)
    center = offset + np.array([col_y.sum(), col_x.sum()]) / total
    with np.errstate(invalid="ignore", divide="ignore"):
        modal = offset + np.stack([(visible_cols * col_y).sum(axis=1), (visible_cols * col_x).sum(axis=1)],
                                  axis=1) / visible_ink[:, None]
    modal[visible_ink <= 0] = np.nan
    return visible_ink / total, center, modal


def blackout_mask(spec: SequenceSpec) -> np.ndarray:
    """(T,) blackout frames."""
    blackout = np.zeros(spec.seq_len, dtype=bool)
    blackout[list(spec.blackout_frames)] = True
    return blackout


def window_mask(spec: SequenceSpec) -> np.ndarray:
    """(T,) frames of the analysis window."""
    in_window = np.zeros(spec.seq_len, dtype=bool)
    if spec.window_start >= 0:
        in_window[spec.window_start:spec.window_end + 1] = True
    return in_window


def compute_truth(spec: SequenceSpec, sprite: SceneSprites | np.ndarray,
                  thresholds: VisibilityThresholds) -> FrameTruth:
    """Compute the ground truth of the main digit on every frame from the spec and its sprite (or the sprites of its
    scene, which a spec with a second digit or a switch needs)."""
    scene = as_scene(spec, sprite)
    bar_fraction, center, modal = ink_geometry(scene.main, spec.positions, spec.bar_left, spec.bar_width)
    if spec.has_switch:  # the switch sprite from the switch frame on
        late = ink_geometry(scene.switch, spec.positions, spec.bar_left, spec.bar_width)
        pick = switched(spec)
        bar_fraction = np.where(pick, late[0], bar_fraction)
        center = np.where(pick[:, None], late[1], center)
        modal = np.where(pick[:, None], late[2], modal)

    present = spec.digit_present.astype(bool)
    blackout = blackout_mask(spec)
    on_screen = present & ~blackout
    center[~present] = np.nan
    modal[~on_screen] = np.nan

    state = visibility_states(bar_fraction, thresholds)
    state[blackout] = STATE_BLACKOUT
    state[~present] = STATE_ABSENT

    # contact episodes: the one containing the main event, and any other
    episode = np.full(spec.seq_len, EPISODE_NONE, dtype=np.int8)
    reference = main_reference_frame(spec)
    for first, last in runs(present & (bar_fraction < FULLY_VISIBLE)):
        episode[first:last + 1] = EPISODE_MAIN if first <= reference <= last else EPISODE_OTHER

    return FrameTruth(center=center, modal_center=modal, velocity=spec.velocities.copy(),
                      visible_fraction=np.where(on_screen, bar_fraction, 0.0), state=state, episode=episode,
                      in_window=window_mask(spec))


def compute_other_truth(spec: SequenceSpec, sprites: SceneSprites,
                        thresholds: VisibilityThresholds) -> FrameTruth | None:
    """The ground truth of the second digit on every frame (None for a scene without one). It is always present;
    its episode is EPISODE_NONE throughout, since the event of the sequence is the main digit's."""
    if not spec.has_other:
        return None
    scene = as_scene(spec, sprites)
    bar_fraction, center, modal = ink_geometry(scene.other, spec.other_positions, spec.bar_left, spec.bar_width)
    blackout = blackout_mask(spec)
    modal[blackout] = np.nan
    state = visibility_states(bar_fraction, thresholds)
    state[blackout] = STATE_BLACKOUT
    return FrameTruth(center=center, modal_center=modal, velocity=spec.other_velocities.copy(),
                      visible_fraction=np.where(blackout, 0.0, bar_fraction), state=state,
                      episode=np.full(spec.seq_len, EPISODE_NONE, dtype=np.int8), in_window=window_mask(spec))


def sequence_summary(truth: FrameTruth) -> dict[str, Any]:
    """Return per sequence counts: measured k of the main event, and the other contacts and occlusions."""
    occluded = truth.state == STATE_OCCLUDED
    main = truth.episode == EPISODE_MAIN
    other = truth.episode == EPISODE_OTHER
    other_runs = runs(other)
    return {
        "measured_k": int((occluded & main).sum()),
        "occluded_frames": int(occluded.sum()),
        "other_contacts": len(other_runs),
        "other_occlusions": sum(1 for first, last in other_runs if occluded[first:last + 1].any()),
        "other_frames_in_window": int((other & truth.in_window).sum()),
    }


def other_summary(truth: FrameTruth, other: FrameTruth) -> dict[str, Any]:
    """Per sequence counts of the second digit: its occluded frames, in the window, and together with the main one."""
    occluded = other.state == STATE_OCCLUDED
    return {"other_occluded_frames": int(occluded.sum()),
            "other_occluded_in_window": int((occluded & other.in_window).sum()),
            "both_occluded_frames": int((occluded & (truth.state == STATE_OCCLUDED)).sum())}
