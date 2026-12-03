"""SequenceSpec: the complete, compact description of one sequence. Rendering a spec is fully deterministic.

The main digit is the one the sequence is built around (its crossing, its surprise). From step 4.2 on, a spec may also
hold a second digit (the `other_` fields, see peekaboo/data/distractor.py), and the main digit of an identity swap is
drawn with another digit of the pool from `switch_frame` on. The v1 specs have neither, and their defaults leave them
unchanged.
"""

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import numpy as np

_ARRAY_FIELDS = ("positions", "velocities", "digit_present", "other_positions", "other_velocities")
_PAIR_FIELDS = ("positions", "velocities", "other_positions", "other_velocities")  # (seq_len, 2) arrays


@dataclass(frozen=True)
class SequenceSpec:
    """Everything needed to render one sequence and to interpret its ground truth.

    Positions are the top left corner of the tight ink sprite, in (y, x) pixel order. Unset event frames are -1.
    """

    # identity
    split: str
    index: int
    seed: int
    # scene
    frame_height: int
    frame_width: int
    seq_len: int
    # digit (see peekaboo.data.mnist_pool.DigitPool)
    digit_index: int
    mnist_index: int
    label: int
    ink_height: int
    ink_width: int
    # motion, one row per frame
    positions: np.ndarray       # (seq_len, 2) int64
    velocities: np.ndarray      # (seq_len, 2) int64, velocity leaving each frame
    digit_present: np.ndarray   # (seq_len,) bool, False after a "vanish" event
    # occluder: a full height vertical bar drawn on top of the digit, width 0 means no bar
    bar_left: int = 0
    bar_width: int = 0
    blackout_frames: tuple[int, ...] = ()
    # condition and events
    condition: str = "control"
    k_target: int = 0
    speed: int = 0                     # |vx| at the event
    entry_frame: int = -1              # first frame where the bar covers some ink
    onset_frame: int = -1              # first fully hidden frame (most covered frame for the control)
    expected_reappear_frame: int = -1  # first frame with visible ink if nothing unexpected happens
    actual_reappear_frame: int = -1    # first frame with visible ink in this sequence
    exit_frame: int = -1               # last frame where the bar covers some ink
    window_start: int = -1             # analysis window: context frames before the event ...
    window_end: int = -1               # ... to post frames after it, both inclusive
    surprise_type: str = "none"
    surprise_frame: int = -1           # first frame of the changed trajectory (the splice frame)
    tuple_id: int = -1                 # links the four sequences of one surprise tuple
    tuple_role: str = "none"           # "A", "B" (possible), "AB", "BA" (impossible)
    extra: dict[str, Any] = field(default_factory=dict)  # condition specific parameters
    # second digit (step 4.2), drawn in the same color; other_digit_index -1 means none (the v1 scenes)
    other_digit_index: int = -1
    other_mnist_index: int = -1
    other_label: int = -1
    other_ink_height: int = 0
    other_ink_width: int = 0
    other_positions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    other_velocities: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.int64))
    other_rule: str = "none"           # "free", "visible", or "hidden" (peekaboo/data/distractor.py)
    # identity swap (step 4.2): from switch_frame on, the main digit is drawn with digit switch_digit_index of the pool
    switch_digit_index: int = -1
    switch_mnist_index: int = -1
    switch_label: int = -1
    switch_frame: int = -1

    @property
    def has_other(self) -> bool:
        """True if the scene holds a second digit."""
        return self.other_digit_index >= 0

    @property
    def has_switch(self) -> bool:
        """True if the main digit is drawn with another digit from switch_frame on."""
        return self.switch_frame >= 0

    def metadata(self) -> dict[str, Any]:
        """Return the scalar fields as a flat dictionary, for one row of a metadata table."""
        row = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in _ARRAY_FIELDS}
        row["blackout_frames"] = ",".join(str(t) for t in self.blackout_frames)
        extra = row.pop("extra")
        row.update({f"extra_{key}": value for key, value in extra.items()})
        return row

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON friendly dictionary (arrays become nested lists)."""
        data = asdict(self)
        for name in _ARRAY_FIELDS:
            data[name] = getattr(self, name).tolist()
        data["blackout_frames"] = list(self.blackout_frames)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SequenceSpec":
        """Rebuild a spec from the output of to_dict."""
        data = dict(data)
        for name in _PAIR_FIELDS:  # the second digit's arrays are missing from the v1 files
            data[name] = np.asarray(data.get(name, []), dtype=np.int64).reshape(-1, 2)
        data["digit_present"] = np.asarray(data["digit_present"], dtype=bool)
        data["blackout_frames"] = tuple(int(t) for t in data.get("blackout_frames", ()))
        return cls(**data)

    def __eq__(self, other: object) -> bool:
        """Compare field by field, using array equality for the per frame arrays."""
        if not isinstance(other, SequenceSpec):
            return NotImplemented
        for f in fields(self):
            a, b = getattr(self, f.name), getattr(other, f.name)
            if f.name in _ARRAY_FIELDS:
                if not np.array_equal(a, b):
                    return False
            elif a != b:
                return False
        return True
