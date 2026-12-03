"""The second digit of the v2 scenes (step 4.2): another digit of the pool, in the same color, moving on its own.

The main digit is placed first, as in v1: the event of the sequence (its crossing, its surprise) is built around it.
The second digit is then drawn around it by rejection, under one of three rules:
- free (the sequences drawn from the training mix): no rule beyond the ones below, so in training the second digit
  may pass behind the bar at any time, alone or with the main digit;
- visible (the cells of the sets): fully visible, off the bar, from the main digit's onset to `after_reappear` frames
  after its reappearance, so that while the main digit is hidden and comes back, the second digit is in plain view;
- hidden (the both_hidden cells and the count tuples): fully hidden behind the bar on at least one of given frames
  (the main digit's hidden frames, or the splice frame of a count tuple), in one pass behind the bar that starts after
  the first frame and ends before the last, with no bounce on x while it is covered.
Under every rule, the two ink boxes are at least `min_gap` pixels apart on every frame, so the digits never touch and
each one's visible fraction depends on the bar alone; their x ranges are apart on the first frame, so that "the digit
on the left at the start" names one digit for the readouts; and the labels differ, so the digits differ in shape.
A surprise tuple shares one second digit between its four sequences: it must keep the rules with all of them.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from peekaboo.data.mnist_pool import DigitPool
from peekaboo.data.occluder import FULLY_VISIBLE, CrossingSettings, column_ink, find_crossing, visible_fraction
from peekaboo.data.scene import box_gaps
from peekaboo.data.spec import SequenceSpec
from peekaboo.data.trajectory import Bounds, Trajectory, build_trajectory

RULES = ("free", "visible", "hidden")


@dataclass(frozen=True)
class DistractorSettings:
    """The `distractor` section of a data config; without one (v1), the scenes hold one digit."""

    count: int = 0           # second digits per scene: 0 (v1) or 1
    min_gap: int = 2         # empty pixels between the two ink boxes, on every frame
    after_reappear: int = 2  # visible rule: frames after the main digit's reappearance where the second stays in view
    max_attempts: int = 500  # placements tried per second digit
    max_digit_draws: int = 20  # second digits tried before giving up on the main digit's placement

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DistractorSettings":
        """Build the settings from a data config dictionary."""
        section = config.get("distractor") or {}
        if not section:
            return cls()
        if int(section["count"]) not in (0, 1):
            raise ValueError(f"distractor.count must be 0 or 1, got {section['count']}")
        defaults = cls()
        return cls(count=int(section["count"]), min_gap=int(section.get("min_gap", defaults.min_gap)),
                   after_reappear=int(section.get("after_reappear", defaults.after_reappear)),
                   max_attempts=int(section.get("max_attempts", defaults.max_attempts)),
                   max_digit_draws=int(section.get("max_digit_draws", defaults.max_digit_draws)))


@dataclass(frozen=True)
class Track:
    """The main digit of one sequence, as the second digit must avoid it: top left corners and ink size per frame."""

    positions: np.ndarray  # (T, 2)
    sizes: np.ndarray      # (T, 2) or (2,)


def spec_track(spec: SequenceSpec, pool: DigitPool) -> Track:
    """The main digit of a spec, with the larger of its sprites when it switches (so either one is avoided)."""
    sizes = [(pool.heights[spec.digit_index], pool.widths[spec.digit_index])]
    if spec.has_switch:
        sizes.append((pool.heights[spec.switch_digit_index], pool.widths[spec.switch_digit_index]))
    return Track(spec.positions, np.max(np.array(sizes, dtype=np.int64), axis=0))


def protected_frames(specs: list[SequenceSpec], after_reappear: int) -> tuple[int, int]:
    """The frames of the visible rule, over the sequences that share the second digit: from the earliest onset to
    `after_reappear` frames after the latest reappearance (expected or actual)."""
    starts = [s.onset_frame for s in specs if s.onset_frame >= 0]
    ends = [max(s.expected_reappear_frame, s.actual_reappear_frame) for s in specs]
    if not starts or max(ends) < 0:
        raise ValueError("the visible rule needs sequences with an onset and a reappearance")
    return min(starts), min(max(ends) + after_reappear, specs[0].seq_len - 1)


def apart(trajectory: Trajectory, size: tuple[int, int], tracks: list[Track], min_gap: int) -> bool:
    """True if the second digit keeps min_gap empty pixels from the main digit on every frame of every track, and
    their x ranges are apart on the first frame."""
    for track in tracks:
        gaps = box_gaps(track.positions, track.sizes, trajectory.positions, np.array(size))
        if gaps.min() < min_gap:
            return False
        if box_gaps(track.positions[:1], track.sizes if np.ndim(track.sizes) == 1 else track.sizes[:1],
                    trajectory.positions[:1], np.array(size), axis=1)[0] < min_gap:
            return False
    return True


def hidden_pass_ok(trajectory: Trajectory, fractions: np.ndarray, frames: tuple[int, ...],
                   settings: CrossingSettings) -> bool:
    """True if the second digit is fully hidden on one of the frames, in a pass behind the bar that starts after the
    first frame and ends before the last, with no bounce on x while it is covered."""
    hidden = [t for t in frames if fractions[t] <= settings.thresholds.occluded_max]
    if not hidden:
        return False
    event = find_crossing(fractions, settings.thresholds, frame=hidden[0])
    if event is None or event.entry_frame < 1:
        return False
    return not trajectory.bounced[event.entry_frame + 1:event.exit_frame + 1, 1].any()


def _anchor(rng: np.random.Generator, rule: str, bounds: Bounds, width: int, bar_left: int, bar_width: int,
            frames: tuple[int, int] | tuple[int, ...], seq_len: int) -> tuple[int, int] | None:
    """A frame and an x position to build an attempt from: off the bar (visible), under it (hidden), or anywhere."""
    if rule == "hidden":
        t = int(rng.choice(frames))
        lo, hi = max(bar_left, bounds.x_min), min(bar_left + bar_width - width, bounds.x_max)
        return (t, int(rng.integers(lo, hi + 1))) if lo <= hi else None
    if rule == "visible":
        t = int(rng.integers(frames[0], frames[1] + 1))
        xs = np.arange(bounds.x_min, bounds.x_max + 1)
        xs = xs[(xs + width <= bar_left) | (xs >= bar_left + bar_width)]
        return (t, int(rng.choice(xs))) if xs.size else None
    return int(rng.integers(0, seq_len)), int(rng.integers(bounds.x_min, bounds.x_max + 1))


def place_track(rng: np.random.Generator, sprite: np.ndarray, rule: str, tracks: list[Track], bar: tuple[int, int],
                frames: tuple[int, ...], crossing: CrossingSettings, x_speeds: tuple[int, ...],
                settings: DistractorSettings) -> Trajectory | None:
    """Search a trajectory of the second digit that keeps its rule; None after settings.max_attempts attempts.
    `frames` is (first, last) of the visible rule, or the frames of the hidden rule (one must be hidden)."""
    height, width = sprite.shape
    bounds = Bounds.for_sprite(crossing.frame_height, crossing.frame_width, height, width)
    col_ink = column_ink(sprite)
    bar_left, bar_width = bar
    for _ in range(settings.max_attempts):
        anchor = _anchor(rng, rule, bounds, width, bar_left, bar_width, frames, crossing.seq_len)
        if anchor is None:
            return None  # this digit cannot keep the rule at all (wider than the bar, or no room beside it)
        t, x = anchor
        y = int(rng.integers(bounds.y_min, bounds.y_max + 1))
        vx = int(rng.choice(x_speeds)) * int(rng.choice([-1, 1]))
        vy = int(rng.choice(crossing.y_velocities))
        try:
            trajectory = build_trajectory(t, (y, x), (vy, vx), crossing.seq_len, bounds)
        except ValueError:  # on a wall with the velocity pointing outward
            continue
        if not apart(trajectory, (height, width), tracks, settings.min_gap):
            continue
        if rule == "free":
            return trajectory
        fractions = visible_fraction(col_ink, trajectory.positions[:, 1], bar_left, bar_width)
        if rule == "visible" and (fractions[frames[0]:frames[1] + 1] >= FULLY_VISIBLE).all():
            return trajectory
        if rule == "hidden" and hidden_pass_ok(trajectory, fractions, frames, crossing):
            return trajectory
    return None


def place_distractor(rng: np.random.Generator, pool: DigitPool, specs: list[SequenceSpec], rule: str,
                     crossing: CrossingSettings, x_speeds: tuple[int, ...], settings: DistractorSettings,
                     hide_frames: tuple[int, ...] = ()) -> dict[str, Any]:
    """Draw a second digit for sequences that share it (one sequence, or the four of a tuple: same bar) and return
    its spec fields. Raises RuntimeError if no digit keeps the rule after settings.max_digit_draws digits."""
    if rule not in RULES:
        raise ValueError(f"unknown rule '{rule}', expected one of {RULES}")
    if rule == "hidden" and not hide_frames:
        raise ValueError("the hidden rule needs the frames where the second digit may be hidden")
    first = specs[0]
    bar = (first.bar_left, first.bar_width)
    labels = {int(s.label) for s in specs} | {int(s.switch_label) for s in specs if s.has_switch}
    tracks = [spec_track(s, pool) for s in specs]
    frames = protected_frames(specs, settings.after_reappear) if rule == "visible" else tuple(hide_frames)
    for _ in range(settings.max_digit_draws):
        digit = pool.sample(rng)
        if int(pool.labels[digit]) in labels:
            continue
        trajectory = place_track(rng, pool.sprite(digit), rule, tracks, bar, frames, crossing, x_speeds, settings)
        if trajectory is None:
            continue
        return {"other_digit_index": digit, "other_mnist_index": int(pool.mnist_indices[digit]),
                "other_label": int(pool.labels[digit]), "other_ink_height": int(pool.heights[digit]),
                "other_ink_width": int(pool.widths[digit]), "other_positions": trajectory.positions.copy(),
                "other_velocities": trajectory.velocities.copy(), "other_rule": rule}
    raise RuntimeError(f"No second digit keeps the '{rule}' rule after {settings.max_digit_draws} digits.")
