"""Tests for the scenes with a second digit (step 4.2): the v1 data stay as they were, the second digit keeps its rule
in every condition and tuple, the swap and count tuples splice exactly, and stored sets of two digit scenes read back
and validate, with their faults caught."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from peekaboo.config import load_config
from peekaboo.data.conditions import GeneratorSettings, sample_spec
from peekaboo.data.dataset import OnTheFlyDataset, prepare_batch
from peekaboo.data.distractor import DistractorSettings, protected_frames
from peekaboo.data.mnist_pool import DigitPool
from peekaboo.data.occluder import FULLY_VISIBLE, STATE_OCCLUDED
from peekaboo.data.render import (RenderedSequence, RenderSettings, bar_columns, compose_observed, measure_from_pixels,
                                  render_amodal, render_sequence)
from peekaboo.data.scene import digit_gaps, other_bar_fraction, scene_sprites
from peekaboo.data.spec import SequenceSpec
from peekaboo.data.splicing import TUPLE_KINDS, sample_surprise_tuple
from peekaboo.data.store import StoredDataset, write_dataset
from peekaboo.data.validate import Validator, validate_stored
from peekaboo.paths import CONFIGS_DIR

CONFIG = load_config(CONFIGS_DIR / "data" / "base_v2.yaml")
RENDER = RenderSettings.from_config(CONFIG)
CELLS = [("control", None, 3), ("occlusion", 4, 3), ("occlusion", 8, 2), ("hidden_bounce", 4, 2), ("blackout", 4, 3),
         ("both_hidden", 6, 3)]
TUPLES = [(kind, 6, 2 if kind == "speed_fast" else 4 if kind == "speed_slow" else 3) for kind in TUPLE_KINDS]


@pytest.fixture(scope="module")
def two() -> GeneratorSettings:
    """Generator settings from configs/data/base_v2.yaml: one second digit per scene."""
    return GeneratorSettings.from_config(CONFIG)


def render(spec: SequenceSpec, pool: DigitPool, settings: GeneratorSettings) -> RenderedSequence:
    """Render a spec with the sprites of its scene."""
    return render_sequence(spec, scene_sprites(spec, pool.sprite), RENDER, settings.crossing.thresholds)


def test_v2_config_is_v1_with_a_second_digit(settings: GeneratorSettings, two: GeneratorSettings) -> None:
    """base_v2.yaml is base.yaml plus the distractor section; without one, a scene holds one digit."""
    v1 = load_config(CONFIGS_DIR / "data" / "base.yaml")
    assert {key: value for key, value in CONFIG.items() if key != "distractor"} == v1
    assert settings.distractor == DistractorSettings() and settings.distractor.count == 0
    assert two.distractor.count == 1 and two.distractor.min_gap == 2


def test_v1_specs_read_as_before(pool: DigitPool, settings: GeneratorSettings) -> None:
    """A v1 spec has no second digit and no switch, and a line written before step 4.2 reads back the same."""
    spec = sample_spec(pool, settings, "test", 0, 0)
    assert not spec.has_other and not spec.has_switch
    old = {key: value for key, value in spec.to_dict().items() if not key.startswith(("other_", "switch_"))}
    assert SequenceSpec.from_dict(json.loads(json.dumps(old))) == spec


def test_two_digit_cells_need_a_second_digit(pool: DigitPool, settings: GeneratorSettings) -> None:
    """both_hidden and count cannot be built from a config without a second digit."""
    with pytest.raises(ValueError):
        sample_spec(pool, settings, "test", 0, 0, condition="both_hidden", k=6, speed=3)
    with pytest.raises(ValueError):
        sample_surprise_tuple(pool, settings, "test", 0, 0, "count", 6, 3)


@pytest.mark.parametrize("condition,k,speed", CELLS)
def test_second_digit_keeps_its_rule(condition: str, k: int | None, speed: int, pool: DigitPool,
                                     two: GeneratorSettings) -> None:
    """In the cells, the second digit has another label, keeps the gap on every frame and starts apart on x, and is
    in view while the main digit is hidden and comes back, or hidden with it (both_hidden)."""
    for i in range(3):
        spec = sample_spec(pool, two, "test", i, 0, condition=condition, k=k, speed=speed)
        assert spec == sample_spec(pool, two, "test", i, 0, condition=condition, k=k, speed=speed)
        scene = scene_sprites(spec, pool.sprite)
        assert spec.has_other and spec.other_label != spec.label
        assert digit_gaps(spec, scene).min() >= two.distractor.min_gap
        assert digit_gaps(spec, scene, axis=1)[0] >= two.distractor.min_gap
        fractions = other_bar_fraction(spec, scene)
        if condition == "both_hidden":
            assert spec.other_rule == "hidden"
            hidden = fractions[spec.onset_frame:spec.onset_frame + spec.k_target]
            assert (hidden <= two.crossing.thresholds.occluded_max).any()
        else:
            assert spec.other_rule == "visible"
            first, last = protected_frames([spec], two.distractor.after_reappear)
            assert first == spec.onset_frame
            assert (fractions[first:last + 1] >= FULLY_VISIBLE).all()


def test_training_mix_second_digit_is_free(pool: DigitPool, two: GeneratorSettings) -> None:
    """The sequences drawn from the training mix get a free second digit, still apart from the main one."""
    for i in range(8):
        spec = sample_spec(pool, two, "train", i, 0)
        assert spec.other_rule == "free"
        assert digit_gaps(spec, scene_sprites(spec, pool.sprite)).min() >= two.distractor.min_gap


def test_rendering_of_two_digits(pool: DigitPool, two: GeneratorSettings) -> None:
    """The observed frames show both digits under the bar, the pixels give the second digit's truth, and a two digit
    spec cannot be drawn with one sprite."""
    spec = sample_spec(pool, two, "test", 1, 0, condition="occlusion", k=4, speed=3)
    r = render(spec, pool, two)
    assert not ((r.amodal > 0) & (r.other_amodal > 0)).any()
    expected = np.maximum(r.amodal, r.other_amodal)
    expected[:, :, bar_columns(spec)] = RENDER.bar_value
    assert np.array_equal(r.observed[..., 0], expected)
    measured = measure_from_pixels(r)
    for key in ("visible_fraction", "center", "modal_center"):
        np.testing.assert_allclose(measured[f"other_{key}"], getattr(r.other_truth, key), atol=1e-9)
        np.testing.assert_allclose(measured[key], getattr(r.truth, key), atol=1e-9)
    with pytest.raises(ValueError):
        compose_observed(r.amodal, spec, RENDER)
    with pytest.raises(ValueError):
        render_amodal(spec, pool.sprite(spec.digit_index))


@pytest.mark.parametrize("kind,k,speed", TUPLES)
def test_tuples_share_the_second_digit(kind: str, k: int, speed: int, pool: DigitPool, two: GeneratorSettings) -> None:
    """The four sequences of a tuple share one second digit, they splice exactly, and it is in view while the main
    digit is hidden and comes back, or for count, hidden at the splice while the main digit vanishes."""
    t = sample_surprise_tuple(pool, two, "test", 0, 0, kind, k, speed)
    a, b, ab, ba = t.specs()
    ts = t.splice_frame
    for spec in t.specs():
        assert spec.other_digit_index == a.other_digit_index and np.array_equal(spec.other_positions,
                                                                                a.other_positions)
    oa, ob, oab, oba = (render(spec, pool, two).observed for spec in t.specs())
    assert np.array_equal(oab[:ts], oa[:ts]) and np.array_equal(oab[ts:], ob[ts:])
    assert np.array_equal(oba[:ts], ob[:ts]) and np.array_equal(oba[ts:], oa[ts:])
    fractions = other_bar_fraction(a, scene_sprites(a, pool.sprite))
    if kind == "count":
        assert a.other_rule == "hidden" and fractions[ts] <= two.crossing.thresholds.occluded_max
        assert ab.digit_present[:ts].all() and not ab.digit_present[ts:].any() and not b.digit_present.any()
        assert (ab.surprise_type, ba.surprise_type) == ("count", "count_appear")
    else:
        first, last = protected_frames(t.specs(), two.distractor.after_reappear)
        assert a.other_rule == "visible" and (fractions[first:last + 1] >= FULLY_VISIBLE).all()


def test_swap_changes_the_digit_behind_the_bar(pool: DigitPool, two: GeneratorSettings) -> None:
    """In a swap, B is drawn with another digit whose centroid follows A's at the splice; AB switches from A's digit
    to B's there, BA the other way round, and the second digit has a third label."""
    t = sample_surprise_tuple(pool, two, "test", 1, 0, "swap", 6, 3)
    a, b, ab, ba = t.specs()
    ts = t.splice_frame
    assert b.label != a.label and ab.other_label not in (a.label, b.label)
    assert (ab.digit_index, ab.switch_digit_index, ab.switch_frame) == (a.digit_index, b.digit_index, ts)
    assert (ba.digit_index, ba.switch_digit_index, ba.switch_frame) == (b.digit_index, a.digit_index, ts)
    assert not a.has_switch and not b.has_switch
    truth_a, truth_b, truth_ab = (render(spec, pool, two).truth for spec in (a, b, ab))
    assert np.abs(truth_a.center[ts] - truth_b.center[ts]).max() <= 0.5 + 1e-9
    assert truth_ab.state[ts - 1] == truth_ab.state[ts] == STATE_OCCLUDED
    np.testing.assert_allclose(truth_ab.center[ts:], truth_b.center[ts:])
    np.testing.assert_allclose(truth_ab.center[:ts], truth_a.center[:ts])


def test_stream_items_hold_the_second_digit(pool: DigitPool, two: GeneratorSettings) -> None:
    """A sample of a two digit stream carries the second digit's truth and amodal frames."""
    item = OnTheFlyDataset(pool, two, RENDER, "train", 0, include_amodal=True)[2]
    assert item["other_center"].shape == item["center"].shape and item["other_state"].dtype == torch.int64
    assert item["other_amodal"].shape == item["amodal"].shape and item["other_amodal"].dtype == torch.uint8
    batch = prepare_batch({key: value[None] for key, value in item.items()}, torch.device("cpu"))
    assert batch["other_amodal"].dtype == torch.float32 and float(batch["other_amodal"].max()) <= 1.0


@pytest.fixture(scope="module")
def specs_v2(pool: DigitPool, two: GeneratorSettings) -> list[SequenceSpec]:
    """A small two digit set: training mix sequences, cells, and a direction, a swap, and a count tuple."""
    out = [sample_spec(pool, two, "test", i, 0) for i in range(6)]
    out += [sample_spec(pool, two, "test", 0, 0, condition=c, k=k, speed=v)
            for c, k, v in (("blackout", 4, 3), ("both_hidden", 6, 3), ("occlusion", 4, 2))]
    for kind in ("direction", "swap", "count"):
        out += sample_surprise_tuple(pool, two, "test", 0, 0, kind, 6, 3).specs()
    return out


def test_two_digit_set_reads_back_and_validates(tmp_path: Path, specs_v2: list[SequenceSpec], pool: DigitPool,
                                                two: GeneratorSettings) -> None:
    """A stored two digit set gives the frames and truth of a direct rendering, and passes every check, the checks of
    the second digit included."""
    folder = write_dataset(tmp_path / "v2", specs_v2, pool, RENDER, two.crossing.thresholds, info={})
    stored = StoredDataset(folder, include_amodal=True)
    assert {"other_center", "other_state"} <= set(stored.truth)
    for i in (0, len(specs_v2) - 1):
        r = render(stored.specs[i], pool, two)
        item = stored[i]
        assert np.array_equal(item["frames"].numpy(), r.observed.transpose(0, 3, 1, 2))
        assert np.array_equal(item["other_amodal"][:, 0].numpy(), r.other_amodal)
        np.testing.assert_allclose(item["other_center"].numpy(), r.other_truth.center, atol=1e-4)
        assert stored.verify(i)
    report = validate_stored(stored, two, forbidden_digits=set())
    summary = report.to_dict()
    assert report.ok, summary["checks"]
    for name in ("digits_apart", "second_digit_rule", "distinct_digits", "splice_identical", "exact_k"):
        assert summary["checks"][name]["checked"] > 0, name


def test_one_and_two_digit_scenes_are_not_mixed(tmp_path: Path, specs_v2: list[SequenceSpec], pool: DigitPool,
                                                settings: GeneratorSettings) -> None:
    """A set holds scenes with one digit or with two."""
    one = sample_spec(pool, settings, "test", 0, 0)
    with pytest.raises(ValueError):
        write_dataset(tmp_path / "mixed", [one, specs_v2[0]], pool, RENDER, settings.crossing.thresholds, info={})


def test_second_digit_faults_are_caught(specs_v2: list[SequenceSpec], pool: DigitPool, two: GeneratorSettings) -> None:
    """A second digit on the main one, one under the bar while the main digit is hidden, and one with the same label
    each fail their check."""
    i = next(i for i, s in enumerate(specs_v2) if s.other_rule == "visible" and s.condition == "occlusion")
    spec = specs_v2[i]
    corner = np.array([spec.frame_height - spec.other_ink_height, spec.frame_width - spec.other_ink_width])
    on_top = dataclasses.replace(spec, other_positions=np.minimum(spec.positions, corner))  # inside the frame
    under = spec.other_positions.copy()
    under[:, 1] = min(spec.bar_left, corner[1])  # the bar covers part of its ink, or all of it
    at_bar = dataclasses.replace(spec, other_positions=under)
    same = dataclasses.replace(spec, other_label=spec.label)
    validator = Validator(two, RENDER)
    for position, bad in enumerate((on_top, at_bar, same)):
        validator.add(position, bad, scene_sprites(bad, pool.sprite))
    checks = validator.finish().to_dict()["checks"]
    assert 0 in checks["digits_apart"]["first_failures"]
    assert 1 in checks["second_digit_rule"]["first_failures"]
    assert checks["distinct_digits"]["first_failures"] == [2]
