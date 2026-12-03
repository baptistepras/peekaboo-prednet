# Implementation

How the project works, step by step and module by module. Commands are in [usage.md](usage.md), and results in [experiments.md](experiments.md).

- [Status](#status)
- [Conventions](#conventions)
- [Configs](#configs)
- [Validation and test sets](#validation-and-test-sets)
- [Modules](#modules): [core](#core), [data](#data), [models](#models), [training](#training), [trackers](#trackers), [probes](#probes), [evaluation](#evaluation), [visualization](#visualization)
- [Repository layout](#repository-layout)

## Status

| Phase | Content | State |
| --- | --- | --- |
| 1.1 | Project skeleton: device helper, seeding, configs, environment check, tests | done |
| 1.2 | MNIST digit pool: fixed splits, resized digits, ink sprites | done |
| 1.3 | Sequence spec and bouncing trajectories built from an anchor frame | done |
| 1.4 | Occluder bar: exact visible fractions and a placement solver for a target occlusion duration | done |
| 1.5 | Conditions (control, occlusion, hidden bounce, blackout) and PLATO style surprise tuples | done |
| 1.6 | Pixel rendering (observed, amodal, masks) and exact per frame ground truth | done |
| 1.7 | On the fly dataset, spawn safe loader, and stored datasets (write, read, verify) | done |
| 1.8 | Dataset validation: every sequence re-rendered and checked against the generator's rules | done |
| 1.9 | Contact sheets and GIFs of every condition and surprise | done |
| 1.10 | Generator benchmark, validation and test sets built from set configs | done |
| 1.11 | PredNet implementation and training benchmark on the target hardware | done |
| 2.1 | Checkpoints, and figures of the predictions next to the truth (hidden ink in cyan, error maps) | done |
| 2.2 | Training loop: training configs, validation, best and last checkpoints, logs, curves, exact resume | done |
| 2.3 | Next frame evaluation (MSE, MAE, SSIM against copying the last frame and against the frame without its digit) and the go/no-go gate | done |
| 2.4 | Pilot training of PredNet 5 layers and the go/no-go decision: PredNet's own loss fails, a loss weighting the digit pixels passes the gate at 95% (see [Experiments, step 2.4](experiments.md#step-24-pilot-training-of-prednet-5-layers)) | done |
| 2.5 | PredNet ablations: without explicit error units (concat mode), and 3, 4, and 5 layers at matched parameters | done |
| 2.6 | ConvLSTM baseline (Shi et al., with peepholes) with the interface of PredNet, at matched parameters | done |
| 2.7 | Programmed baselines: digit detector, last seen position, constant velocity Kalman filters with and without walls, oracle | done |
| 2.8 | Position probe (option B): ridge and 8 bin logistic probes on the pooled states, random initialization control, trackers and bar center as baselines, yellow cross in the figures | done |
| 2.9 | Amodal decoder (option C): minimal 1 x 1 readout of the whole digit from the states, random initialization control, template baselines, magenta digit in the figures | done |
| 2.10 | Training sweep: every model with the same settings and seed (15k steps), launched one run at a time with `scripts/sweep.py`, and compared with `scripts/compare_sweep.py`: every PredNet passes the gate and keeps the hidden digit, the ConvLSTM does not draw it (see [Experiments, step 2.10](experiments.md#step-210-training-sweep)) | done |
| 3.1 | Development set `dev_v1` and the extraction pass: each model runs once over a set, everything the analyses need saved per frame | done |
| 3.2 | Statistics over sequences and seeds (bootstrap, paired differences, AUROC) and tracking through occlusion (RQ1): the state against the frames since the onset, its decay, and the predicted frames when the digit comes out: the PredNets keep the hidden digit without measurable loss up to 12 hidden frames and draw it back on time, the ConvLSTM does not (see [Experiments, step 3.2](experiments.md#step-32-tracking-through-occlusion-rq1)) | done |
| 3.3 | Correction after the reappearance (RQ2): the readouts aligned on the reappearance frame, expected against surprising (AB against B on identical frames), and the latency with a threshold per model: the PredNets need 1 to 3 frames to redraw the digit after a surprise and their probe stays on the old trajectory, the ConvLSTM is not affected (see [Experiments, step 3.3](experiments.md#step-33-correction-after-the-reappearance-rq2)) | done |
| 3.4 | Surprise (RQ3): the next frame MSE and the error units of every layer in a window after the first frame where the impossible member departs from its history, AB against B on identical frames, with the surprise index, the AUROC, and the key contrast of the hidden bounce (C13): every PredNet is surprised on identical frames, even when nothing appears, and the ConvLSTM is not (see [Experiments, step 3.4](experiments.md#step-34-surprise-rq3)) | done |
| 3.5 | Inside the state: the probe and the decoder of every layer alone and of every layer but one, the readouts fitted on visible frames only, the belief of every layer after a surprise, and the error units of every layer while the digit is hidden and when it comes back, with their maps: the 4 and 5 layer PredNets hold the hidden digit in their upper layers, redundantly and coded nearly as a visible digit, keep their expectation after a surprise above the pixel layer, and their error units stay quiet while the digit is hidden (see [Experiments, step 3.5](experiments.md#step-35-inside-the-state)) | done |
| 3.6 | Blackout and closed loop: a closed loop mask per sequence and frame in both models, and a pass over the blackout and occlusion cells in open and in closed loop, where the model reads its own predictions over the blackout or hidden frames, scored against the frames without the blackout; the readouts of the state and of the drawn digit, and the return of the input | done |
| 3.7 | More seeds: seeds 1 and 2 of PredNet 5 layers, trained, evaluated, and passed over the test set as seed 0 | done |
| 3.8 | Results: one script makes every figure and table of Phase 3 from the saved runs and passes, the examples of every model, and the summary tables (headline numbers, every seed of the reference model) | done |
| 4.1 | Blackouts during training: a tenth of the training sequences with a blackout, whose frames are left out of the loss, PredNet 5 layers with three seeds: partly learned, the open loop blackout probe from 6.93 to 1.27 px, no cost on the occlusion cells, slower correction after some surprises (see [Experiments, step 4.1](experiments.md#step-41-blackouts-in-training)) | done |
| 4.2 | Two digits in a scene: a second digit in every scene (free in training, in view or hidden with the main digit in the cells), the `both_hidden` cells, the `swap` and `count` tuples, the v2 sets, and PredNet 5 layers trained on them with three seeds. Part 1 (generator, sets, training config) coded; the readouts and the analyses of two digits come next (see [Experiments, step 4.2](experiments.md#step-42-two-digits)) | in progress |
| 4.3 to 4.4 | Harder synthetic data: several bars and varied backgrounds, then the results and the decision point | planned |

## Conventions

- **Device agnostic.** The code runs on CUDA, MPS, or CPU. The device comes from `get_device`. Only float32 reaches the GPU, and CUDA only or MPS only operations are avoided.
- **Reproducible.** Fixed seeds, one config file per experiment, and every run saves a copy of its config next to its results in `runs/`.
- **Style.** Type annotations on every function, a short docstring per function.

## Configs

- `configs/data/base.yaml`: generator settings shared by all splits. Frames of 64 x 96 pixels (height x width), sequences of 40 frames, digits resized to 20x20 with a 10% ink threshold, integer speeds |vx| in {2, 3, 4} and vy in {-2, ..., 2}, 8 fully visible frames before the digit reaches the bar, 4 after it leaves, and no wall bounce in the 2 frames around entry and exit. Visibility thresholds: occluded at most 2% visible ink, visible at least 95%. Occlusion durations k in {2, 4, 6, 8} at speeds {2, 3, 4}, and k = 12 at speeds {2, 3}. Control bars at least 4 px wide. Training mix 30% control, 60% occlusion, 10% hidden bounce, with k drawn with weights proportional to k. Surprises: 12 px vertical offset, a forward jump of half the hidden frames for "early", speed surprises from 2 to 4 and from 4 to 2 px/frame, and 100 placements of A tried per digit before another digit is drawn. Rendering: red digit, mid gray bar (0.5).
- `configs/data/val_v1.yaml`, `configs/data/test_v1.yaml`, and `configs/data/dev_v1.yaml`: the validation, test, and development sets (next section).
- `configs/data/base_v2.yaml` (step 4.2): the settings of `base.yaml`, unchanged, and a `distractor` section that puts a second digit in every scene: `count: 1`, `min_gap: 2` (empty pixels between the two ink boxes on every frame), `after_reappear: 2` (in the cells, the second digit stays off the bar until 2 frames after the main digit reappears), and the attempts of the placement (see [`distractor.py`](#peekaboodatadistractorpy)). `configs/data/val_v2.yaml`, `test_v2.yaml`, and `dev_v2.yaml` are its sets (next section).
- `configs/train/<name>.yaml`: one training run. It points to a model config and a data config, and sets the steps, the batch size, the frames per sequence, the seed, the optimizer (learning rate, optional drop and clipping), and the validation (stored set, interval, number of sequences). `loss.digit_weight` sets the weight of the visible digit pixels in the loss (1 for PredNet's own loss). `configs/train/smoke.yaml` is a one minute check of the whole pipeline. `configs/train/pilot_prednet5l_w10.yaml` is the pilot run of the main model: 10k steps of 16 sequences of 40 frames (160,000 new sequences), digit pixels weighted by 10, Adam at 0.001 divided by 10 halfway as in Lotter et al., validation on the whole `val_v1` every 500 steps. `configs/train/pilot_prednet5l.yaml` is the same run with PredNet's own loss, kept to reproduce the first pilot. `configs/train/sweep_<model>.yaml` are the five runs of the training sweep (step 2.10): PredNet 5 layers, 5 layers concat, 4 layers, 3 layers, and the ConvLSTM, with identical settings except the model: seed 0, 15k steps of 16 sequences of 40 frames, digit pixels weighted by 10, Adam at 0.001 divided by 10 at step 10000 (`lr_drop_at: 0.66667`, so that the sudden change seen in the pilot has time to happen before the drop), gradient norm clipped at 1.0, validation on the whole `val_v1` every 500 steps. The clipping was added after PredNet 4 layers with seed 0 diverged (gradient norm 1.3e4 at step 3970); the gradient norm never exceeded 0.31 in the three runs trained before (5 layers, concat, ConvLSTM), so the clip never acted there and their results are those of the current configs (their saved `config.yaml` still says `grad_clip: null`). In the two runs trained with it, it acted once, at step 6705 of PredNet 3 layers (norm 1.77). `configs/train/blackout_prednet5l.yaml` (step 4.1) is the sweep config of PredNet 5 layers with blackouts in training: `data_overrides` changes the data config for the training stream only (here `conditions.train_mix`, 10% of blackouts and the v1 proportions for the rest), and `loss.blackout: masked` leaves the predictions of the blackout frames out of the loss. The run's `config.yaml` keeps the data config itself as `data`, which the readouts and the evaluation use, and the overrides in `train_config`. `configs/train/v2_prednet5l.yaml` (step 4.2) is the sweep config of PredNet 5 layers on the v2 data (`data: configs/data/base_v2.yaml`, validation on `val_v2`), without blackouts.

## Validation and test sets

Training uses sequences generated on the fly from the training digits. Validation and test sets are fixed and stored, each built by `make_dataset` from a set config with its own base seed.

**`val_v1`** (1000 sequences): the training mix, with the 5000 held out digits of the MNIST train file. It is used for model selection on the next frame loss only, never on occlusion metrics, so the research questions are not tuned on.

**`test_v1`** (22200 sequences), with digits of the MNIST test file (shapes never seen in training):

| Cells | k | Speed (px/frame) | Per cell | Sequences | Purpose |
| --- | --- | --- | --- | --- | --- |
| occlusion | 2, 4, 6, 8 | 2, 3, 4 | 400 | 4800 | RQ1 and RQ2: tracking through occlusion and recovery |
| occlusion | 12 | 2, 3 | 400 | 800 | longest occlusion (does not fit at 4 px/frame) |
| control | 0 | 2, 3, 4 | 400 | 1200 | same crossing without full occlusion |
| hidden_bounce | 4, 8 | 2, 3, 4 | 400 | 2400 | plausible reversal, the counterpart of `direction` |
| blackout | 2, 4, 8 | 2, 3, 4 | 200 | 1800 | missing input instead of an occluder |
| tuples: direction, offset, early, vanish | 4, 8 | 2, 3, 4 | 100 tuples | 9600 | RQ3: surprise |
| tuples: speed_fast | 4, 8 | 2 | 100 tuples | 800 | RQ3, B at 4 px/frame |
| tuples: speed_slow | 4, 8 | 4 | 100 tuples | 800 | RQ3, B at 2 px/frame |

400 sequences per cell give a standard error of about 0.25 px on a mean position error with a spread of 5 px. With 100 tuples per cell, the surprise AUROC has a standard error of about 0.04. On disk, the test set takes about 80 MB, since no frames are stored.

**`dev_v1`** (2220 sequences): every cell of `test_v1` at a tenth of its size (40 sequences per cell, 20 for blackouts, 10 tuples per tuple cell), with the held out digits of the MNIST train file and its own base seed. Every choice of the Phase 3 analyses (windows, thresholds, regions) is fixed on it, so that `test_v1` runs once per analysis, with the choices frozen, and the research questions are never tuned on the test set.

**The v2 sets (step 4.2)** are built from `configs/data/base_v2.yaml`, so every scene holds a second digit, with their own base seeds (11 to 13). `val_v2` (1000 sequences) follows the training mix, with a free second digit. `test_v2` (29400 sequences) holds the cells of `test_v1`, where the second digit is in view while the main one is hidden and comes back, and the cells of two digits:

| Cells | k | Speed (px/frame) | Per cell | Sequences | Purpose |
| --- | --- | --- | --- | --- | --- |
| the cells of `test_v1` | as in `test_v1` | as in `test_v1` | as in `test_v1` | 22200 | the v1 questions with a second digit in view |
| both_hidden | 4, 8 | 2, 3, 4 | 400 | 2400 | both digits behind the bar at once |
| tuples: swap | 4, 8 | 2, 3, 4 | 100 tuples | 2400 | another digit comes out |
| tuples: count | 4, 8 | 2, 3, 4 | 100 tuples | 2400 | two digits go in, one comes out |

`dev_v2` (2940 sequences) is `test_v2` at a tenth of its size, with the held out digits of the MNIST train file.

## Modules

### Core

#### `peekaboo/device.py`

The only place where the compute device is chosen. No other code hardcodes a device.

- `get_device(preference="auto")`: returns CUDA if available, else MPS, else CPU. An explicit `"cuda"`, `"mps"`, or `"cpu"` is honored, and an unavailable backend raises an error instead of falling back silently.
- `describe_device(device)`: short readable name, used in logs.
- `synchronize(device)`: waits for queued GPU work, so timings are correct on CUDA and MPS.
- `to_tensor(array, device)`: converts a numpy array or tensor to float32 on the CPU, then moves it. This keeps float64 away from MPS, which does not support it.

#### `peekaboo/seeding.py`

- `derive_seed(*keys)`: turns keys such as `(base_seed, "train", index)` into a stable 63 bit seed. It uses a cryptographic hash, so the result is the same in every process and on every machine. The generator uses it to build each sequence reproducibly, even with several data loading workers.
- `make_rng(*keys)`: a numpy random generator seeded from the same keys.
- `seed_everything(seed, deterministic=False)`: seeds Python, numpy, and torch. With `deterministic=True` it also requests deterministic kernels where they exist. Data generation is exactly reproducible. Training on a GPU can still differ slightly between runs.
- `worker_init_fn(worker_id)`: gives each data loading worker its own seed.

#### `peekaboo/config.py`

Experiments are described by one config file each, in YAML or JSON.

- `load_config(path)` and `save_config(config, path)`: the format follows the file extension.
- `apply_overrides(config, ["train.lr=0.001", "data.seq_len=30"])`: changes values from the command line. Values are parsed as YAML, so numbers and lists get the right type. A misspelled key raises an error.
- `apply_values(config, {"conditions.train_mix": {...}})`: the same with values given as a mapping, as the `data_overrides` of a training config. A mapping replaces the whole entry.

#### `peekaboo/paths.py`

Standard locations, resolved from the package location: `data/`, `data/mnist/`, `data/datasets/`, `runs/`, `figures/`, `configs/`.

### Data

#### `peekaboo/data/mnist_pool.py`

The digits used by the generator. Test sequences only use digits from the MNIST test file, and validation sequences only use a holdout of the MNIST train file, so both are unseen shapes for the trained models.

- Splits: `train` is the MNIST train file minus a fixed random holdout of 5000 digits, `val` is that holdout, `test` is the full MNIST test file (10000 digits). `split_indices(split, n_images, val_size, holdout_seed)` returns the indices, identical on every machine.
- `prepare_sprite(image, box_size=20, ink_threshold=0.1)`: resizes a 28x28 digit to 20x20 (the whole image, so the ink shrinks from about 20 to about 14 pixels), sets pixels below 10% intensity to zero, and crops to the ink. After this step every nonzero pixel is ink, which makes ink masks and visible fractions exact.
- `DigitPool`: all sprites of one split, padded into one array, with their MNIST index, label, ink height and width, total ink, and intensity weighted centroid. The centroid is the reference point for the ground truth position of the digit. `pool.sprite(i)` returns one tight sprite, `pool.sample(rng)` draws one digit.
- `build_digit_pool(split)`: loads MNIST through torchvision and builds the pool of a split. `pool_summary(pool)` gives label counts and ink size percentiles.

#### `peekaboo/data/spec.py`

`SequenceSpec` is the compact, complete description of one sequence: identity and seed, digit, per frame positions and velocities, whether the digit is present (it disappears after a "vanish" surprise), occluder bar, blackout frames, condition, k and speed, event frames (entry, onset, expected and actual reappearance, exit), analysis window, and for surprises the splice frame, tuple id, and role (A, B, AB, BA). Rendering a spec is deterministic, so test sets can be stored as specs. `metadata()` gives a flat row for a metadata table, and `to_dict()` and `from_dict()` convert to and from JSON.

A spec may also hold a second digit (step 4.2): `other_digit_index` (-1 for none), its MNIST index, label, and ink size, its positions and velocities per frame, and `other_rule`, the rule it was placed under. The main digit of a swap is drawn with `switch_digit_index` from `switch_frame` on (`switch_frame` -1 for none). The defaults leave the v1 specs unchanged, and the lines written before step 4.2 read back the same. `has_other` and `has_switch` say whether a spec has them.

#### `peekaboo/data/trajectory.py`

Integer motion of the digit, with bounces off the frame borders. Positions are the top left corner of the tight ink sprite, so the ink itself touches the border when it bounces.

- Trajectories are built **outward from an anchor frame**: the state (position and velocity) is fixed at one frame, for example the first fully hidden frame, and the motion is extended forward and backward in time. This lets the generator place the occlusion event first and derive the rest of the sequence from it.
- Each axis is uniform motion on an unfolded line, folded back into the allowed range. Bounces are therefore exactly reversible: rebuilding a trajectory from its state at any other frame gives the same trajectory. A sprite resting on a wall always has its velocity pointing inward.
- `Bounds.for_sprite(frame_height, frame_width, height, width)`: allowed range of the top left corner for a sprite of that ink size.
- `build_trajectory(anchor_frame, anchor_pos, anchor_vel, seq_len, bounds)`: returns a `Trajectory` with per frame `positions`, `velocities` (velocity leaving each frame), and `bounced` (a wall bounce between the previous frame and this one), all in (y, x) order.
- `continue_from(trajectory, frame, pos, vel, bounds)`: keeps the past and restarts from a new state at `frame`. Surprise events (direction reversal, speed change, teleport) will use it.
- `has_bounce(trajectory, first, last)`: checks the no bounce windows around the occlusion.
- `sample_velocity(rng, x_speeds, y_velocities)`: draws an integer velocity, with a random sign for vx.

#### `peekaboo/data/occluder.py`

The occluder is a full height vertical gray bar, drawn on top of the digit. This module measures what the bar hides and places it so that the digit stays fully hidden for exactly k frames.

- `visible_fraction(column_ink(sprite), x_positions, bar_left, bar_width)`: fraction of the digit's ink that the bar leaves visible, per frame. Since the bar covers whole columns, this is exact and cheap. It is computed on the ink, not on the digit's bounding box, as the plan requires.
- `visibility_states(fractions, thresholds)`: each frame is *occluded* (at most 2% of the ink visible), *visible* (at least 95%), or *partial*.
- `find_crossing(fractions, thresholds, frame)`: the occlusion episode that contains `frame`, as a `CrossingEvent` with four key frames: **entry** (the bar first covers ink), **onset** (first fully occluded frame), **reappear** (first frame with visible ink again), and **exit** (last frame with covered ink). `event.k = reappear - onset`.
- `plan_crossing(rng, sprite, k, settings)`: the placement solver. It works event first. It draws a speed, a direction, an onset frame, and the position of the bar edge the digit enters through. It puts the digit just inside that edge at the onset frame and builds the trajectory outward from there. A bar of width ink width + (k - 1) x speed (plus a random sub step offset) hides the digit for exactly k frames geometrically. The solver also tries slightly narrower and wider bars on the exit side, because some digits have edge columns so faint (under 2% of the ink) that a nearly hidden frame already counts as occluded. It then **measures** k on the actual ink and keeps the placement only if all rules hold. Otherwise it draws again, so placements are uniform among the valid ones. The rules, over the analysis window (8 frames before entry to 4 frames after exit):
  - measured k equals the target;
  - the digit is fully visible for the 8 frames before entry and the 4 frames after exit;
  - no wall bounce on x from 2 frames before entry to 2 frames after exit, so the digit leaves on the far side, and no bounce on y in the 2 frames around entry and exit (a vertical bounce while hidden is allowed);
  - other contacts with the bar are allowed outside the window (`allow_contact_outside_window`).
- `CrossingSettings.from_config(config)`: the solver settings from `configs/data/base.yaml`.
- `plan_hidden_bounce(rng, sprite, k, settings)`: same idea with the bar against a wall. It anchors the trajectory just before the wall bounce and tries bar widths until the digit stays hidden for exactly k frames, with exactly one wall bounce around the event, while hidden.
- `plan_contact(rng, sprite, settings, speeds)`: a bar narrower than the digit, which passes behind it without ever being fully hidden anywhere in the sequence (the control).
- `windows_ok(...)` and `find_contact(...)`: the window rules and the contact episode, shared by the three solvers and by the surprise tuples.

**Why the frames are 96 px wide.** Along x, the digit needs room to approach the bar, to cross it, and to leave it. With ink width w, speed v, and occlusion duration k, the budget is about (k + 4.5) x v <= frame width - 3w. At 64 px, the widest digits could not be hidden for more than 1 frame at 4 px/frame, and the bar would sit almost always at the same place. At 96 px, every digit fits every cell of the grid except the widest ones (16 px, about 1% of digits) at k = 8 with v = 4 and at k = 12.

#### `peekaboo/data/scene.py`

The sprites of one scene (step 4.2). `SceneSprites` holds the main digit's sprite, the one it turns into at a switch, and the second digit's; `scene_sprites(spec, sprite_of)` gathers them from a pool (`DigitPool.sprite`) or a stored set. The rendering, the truth, and the validation take a scene, or a plain sprite for a spec with one digit, so the v1 code works as before; a spec with a second digit or a switch given a plain sprite raises an error instead of being drawn incomplete. Also the geometry they share: the main digit's visible fraction with the sprite of each frame, the second digit's, and the gap in pixels between the two ink boxes on every frame (`digit_gaps`, on one axis or the larger of the two).

#### `peekaboo/data/distractor.py`

The second digit of the v2 scenes (step 4.2). The main digit is placed first, exactly as in v1, and the second digit is drawn around it by rejection: another digit of the split with another label, a trajectory at the training speeds built from an anchor frame, kept if it keeps its rule. Under every rule, the two ink boxes are at least `min_gap` pixels apart on every frame and their x ranges are apart on the first frame. The rules: `free` (the sequences drawn from the training mix), `visible` (the cells: fully off the bar from the main digit's onset to `after_reappear` frames after its latest reappearance, over every sequence that shares the digit), and `hidden` (the `both_hidden` cells and the `count` tuples: fully hidden on one of given frames, in one pass behind the bar that starts after the first frame and ends before the last, with no bounce on x while covered). The anchor is drawn where the rule can hold: off the bar for `visible`, under it for `hidden`. `place_distractor` returns the spec fields, and raises `RuntimeError` after `max_digit_draws` digits, so that the main digit is placed again.

#### `peekaboo/data/conditions.py`

Turns placements into complete sequence specs, one per condition:

| Condition | What happens | Used in |
|---|---|---|
| `control` | The bar is **narrower than the digit** (and at least 4 px wide). The digit passes behind it but is never fully hidden (k = 0). Everything else matches the occlusion sequences: a bar is present, the crossing has the same timing, and the same window rules apply. | train, test |
| `occlusion` | The digit crosses behind the bar and is fully hidden for exactly k frames. | train, test |
| `hidden_bounce` | The bar stands **against a wall**. The digit bounces off the wall while hidden and comes back out on the side it entered. Exactly one wall bounce happens around the event, while the digit is fully hidden. | train (10%), test |
| `blackout` | A control sequence whose frames are all set to zero for k frames, starting at the most covered frame. The bar stays present, as in training, and only the input disappears. | test |

Why the control uses a narrow bar: at 2 to 4 px/frame for 40 frames, the digit sweeps almost the whole frame width, and it cannot bounce off the bar. A bar that the digit never reaches would have to sit in a corner, far from where occlusion bars are, so it would not be a matched control.

- `GeneratorSettings.from_config(config)`: placement rules plus the training mix (30% control, 60% occlusion, 10% hidden bounce), the k weights, and the surprise parameters.
- `sample_spec(pool, settings, split, index, base_seed, condition=None, k=None, speed=None)`: builds sequence `index` of a split, fully determined by `(base_seed, split, index)`. Unset arguments are drawn: the condition from the training mix, k with weights proportional to k (so about 20% of the frames of occlusion sequences are fully hidden, as the plan targets), and the speed among those allowed for k. If a digit cannot be placed, another digit is drawn.
- `plan_condition`, `spec_from_plan`, `make_spec`: the steps behind `sample_spec`, reused by the surprise tuples.
- `spec_visible_fraction(spec, sprite)`: visible ink fraction per frame, 0 when the digit is absent or during a blackout.

Each spec records the key frames of its event (entry, onset, expected and actual reappearance, exit) and its **analysis window** (8 frames before entry to 4 frames after exit). Metrics are computed inside this window. The digit may meet the bar again outside it: about a third of the occlusion sequences contain a second full occlusion there. The ground truth labels those frames as "other" episodes (see `truth.py`), so metrics can leave them out.

With a second digit in the data config (step 4.2), `sample_spec` adds it once the main digit is placed (`add_distractor`): under the free rule when the condition is drawn from the training mix, the hidden rule for `both_hidden`, and the visible rule otherwise; if no second digit fits, another main digit is drawn. `both_hidden` (in `TWO_DIGIT_CONDITIONS`, apart from the v1 `CONDITIONS`) places the main digit as an occlusion, and needs a second digit.

#### `peekaboo/data/splicing.py`

Surprise sequences, built as in the violation of expectation design of PLATO (Piloto et al., 2022). Each surprise is a **tuple of four sequences** with the same digit and bar:

- **possible A**: an ordinary occlusion;
- **possible B**: another plausible sequence, built from A's state at a splice frame where the digit is fully hidden, with one change applied;
- **impossible AB**: A's frames before the splice, then B's frames;
- **impossible BA**: B's frames before the splice, then A's frames.

A hidden digit is not drawn, so the frames at the splice are identical and the cut is invisible. The change happens strictly while the digit is hidden (it is hidden in both A and B at the frame before the splice and at the splice frame). Timing surprises (`speed_fast`, `speed_slow`, `early`) must also move the reappearance by at least one frame: a change made on the last hidden frame could otherwise leave it unchanged and go unnoticed. AB and B end with **identical frames** and differ only in their history, so the surprise signal is the model's error on AB after the splice minus its error on B, on the same frames.

| Surprise | Change applied at the splice | Effect on AB |
|---|---|---|
| `direction` | horizontal velocity reversed (the bar is not against a wall) | comes back out on the side it entered |
| `speed_fast` | speed doubled, from 2 to 4 px/frame | reappears early |
| `speed_slow` | speed halved, from 4 to 2 px/frame | reappears late |
| `offset` | vertical jump of 12 px | reappears at the right time, 12 px higher or lower |
| `early` | jump forward by half of the k hidden frames, same speed | reappears early |
| `vanish` | B is the same scene without any digit | never reappears (and BA appears from nowhere) |

B must move at a **training speed** (2, 3, or 4 px/frame). B is the matched control of the surprise: if it moved at 8 or 1 px/frame, speeds the models never saw, its own error would be high for a reason unrelated to surprise, and the difference between AB and B would no longer measure surprise. This is why the speed surprises are built from a single speed each. `surprise_speeds(kind, settings)` returns the allowed speeds, and other speeds are refused.

`direction` and `hidden_bounce` look alike at reappearance: the digit comes back out on the side it entered. Only the wall behind the bar makes one plausible and the other impossible, which makes this pair the cleanest test of RQ3.

- `sample_surprise_tuple(pool, settings, split, index, base_seed, kind, k, speed)`: one tuple, fully determined by its arguments. `tuple.specs()` returns A, B, AB, BA. Each spec carries `tuple_id`, `tuple_role`, and `surprise_frame` (the splice frame).

Two kinds of step 4.2 (`TWO_DIGIT_SURPRISES`, after the v1 `SURPRISES` in `TUPLE_KINDS`). `swap`: B is drawn with another digit of another label, from A's velocity at the splice and the top left corner that puts its centroid on A's (to the nearest pixel); B must be hidden on the frame before the splice and on the splice frame, as for every kind, and AB and BA switch digits at the splice (`switch_frame`). `count`: built as a vanish (B has no main digit, AB loses it at the splice, BA gains it, with surprise type `count_appear`), in a scene where the second digit is hidden at the splice frame; it needs a second digit. With a second digit in the data config, the four sequences of a tuple share one (`add_tuple_distractor`): hidden at the splice for `count`, under the visible rule over the four otherwise.

#### `peekaboo/data/render.py`

Turns a spec into pixels. Frames are 64 x 96, stored as uint8.

- `render_amodal(spec, sprite)`: the **amodal** frames, one channel with the digit intensity, as if there were no bar and no blackout. Empty where the digit is absent (after a vanish).
- `compose_observed(amodal, spec, settings)`: the **observed** RGB frames that the models see. The digit is red (its intensity in the red channel, the other channels at 0), the background black, the bar a flat mid gray (128 on all channels) drawn on top, and blackout frames are all zero, bar included. The red and gray coding makes the digit and the bar trivial to tell apart, which the detector of the programmed baselines relies on.
- `modal_mask(amodal, spec)`: the ink pixels visible on screen.
- `render_sequence(spec, sprite, settings, thresholds)`: all of the above plus the ground truth, as a `RenderedSequence`.
- `measure_from_pixels(rendered)`: the visible fraction and both centers measured on the pixels, used to check the exact ground truth.

The observed frames and the masks are rebuilt exactly from the amodal frames and the spec, and the amodal frames from the spec and the sprite. Stored datasets therefore keep no frames at all (see `store.py`).

A scene with a second digit (step 4.2) has amodal frames for each digit: `render_amodal` draws the main digit (with its switch sprite from the switch frame on) and `render_other` the second digit. `compose_observed` draws both in the same color (they never touch) and needs the second digit's frames for a spec that has one. `RenderedSequence` then also holds `other_amodal` and `other_truth`, and `measure_from_pixels` measures the second digit too (keys prefixed with `other_`).

#### `peekaboo/data/truth.py`

The ground truth of every frame, computed exactly from the spec and the sprite, without pixels, so it is cheap enough to compute during training. `compute_truth(spec, sprite, thresholds)` returns a `FrameTruth` with, per frame:

- `center`: the true (amodal) position of the digit, the intensity weighted centroid of all its ink, in pixels, even while hidden (NaN when the digit is absent);
- `modal_center`: the centroid of the visible ink only (NaN when nothing is visible), which is what a readout from the observed or predicted frames can recover during partial occlusion;
- `velocity`: the velocity leaving the frame, in px/frame;
- `visible_fraction`: the share of the ink visible on screen;
- `state`: `visible`, `partial`, `occluded`, `blackout`, or `absent`;
- `episode`: whether the frame is part of the **main** event (the contact with the bar that the sequence was built around), of **another** contact outside the analysis window, or of neither;
- `in_window`: whether the frame is inside the analysis window.

`sequence_summary(truth)` gives per sequence counts: the measured k of the main event, the number of other contacts and other full occlusions, and the number of other contact frames inside the window, which must be 0.

`compute_truth` takes the sprites of a scene, and uses the switch sprite from the switch frame on (step 4.2). `compute_other_truth` gives the second digit's truth with the same fields (always present, episode none). `other_summary` counts its occluded frames, in the window, and together with the main digit, for the metadata of a stored set.

#### `peekaboo/data/dataset.py`

PyTorch datasets. Every sample is a dictionary of tensors with the same keys, whatever its source:

| Key | Shape and type | Content |
| --- | --- | --- |
| `frames` | (T, 3, H, W) uint8 | observed frames, what the models see |
| `amodal` | (T, 1, H, W) uint8 | amodal frames, only if `include_amodal=True` |
| `unblacked` | (T, 3, H, W) uint8 | the frames drawn without the blackout, only if `include_unblacked=True`: what a blackout hides, the reference of the closed loop (step 3.6); the observed frames for every other condition |
| `center`, `modal_center` | (T, 2) float32 | true and visible ink centers, (y, x) in pixels, NaN when undefined |
| `velocity` | (T, 2) float32 | px/frame |
| `visible_fraction` | (T,) float32 | share of the ink visible on screen |
| `state`, `episode` | (T,) int64 | indices into `STATE_NAMES` and `EPISODE_*` of `truth.py` |
| `in_window` | (T,) bool | analysis window |
| `condition`, `tuple_role`, `surprise_type` | int64 | indices into `CONDITION_NAMES`, `ROLE_NAMES`, `SURPRISE_NAMES` |
| `index`, `k_target`, `speed`, event frames, `window_start`, `window_end`, `surprise_frame`, `tuple_id` | int64 | from the spec (-1 when unset) |

- `OnTheFlyDataset(pool, settings, render_settings, split, base_seed, ...)`: an endless stream for training. Sample `i` is always the same sequence, built from `(base_seed, split, i)`, whichever worker builds it, so no worker seeding is needed and a run can resume at any index. Condition, k, and speed can be fixed to restrict the stream to one cell.
- `IndexRangeSampler(start, count)` and `make_loader(dataset, batch_size, start, count, num_workers)`: a loader over indices `[start, start + count)`. Training step `s` with batch size `b` can start at `s * b`, so every sample is new and the order is reproducible. Workers always use spawn, the macOS default, so what works on the Mac also works on the cluster.
- `prepare_batch(batch, device)`: moves a batch to the device and turns the frames (and the amodal and unblacked frames) into float32 in [0, 1] there. Frames stay uint8 until then, which makes worker transfers four times smaller.

A scene with a second digit (step 4.2) adds `other_center`, `other_modal_center`, `other_velocity`, `other_visible_fraction`, and `other_state` to a sample, and `other_amodal` with `include_amodal` (scaled by `prepare_batch` as `amodal`). The names of step 4.2 come last in `CONDITION_NAMES` and `SURPRISE_NAMES`, so the v1 codes keep their values.

#### `peekaboo/data/store.py`

Validation and test sets as small folders under `data/datasets/<name>/`:

| File | Content |
| --- | --- |
| `specs.jsonl` | one `SequenceSpec` per line, in dataset order |
| `sprites.npz` | the sprites of the digits used, so reading a set does not need MNIST |
| `truth.npz` | the exact ground truth of every frame, stacked over sequences |
| `metadata.parquet` | one row per sequence: spec fields, summary counts, and CRC32 checksums of its amodal and observed frames |
| `info.yaml` | format version, colors, thresholds, and how the set was built (generator config, seed) |

**No frames are stored.** Rendering is exact and costs about a millisecond per sequence, and storing frames would take about 2.5 GB for 10,000 test sequences of 64 x 96, against a few MB this way. The checksums prove that the frames rendered today are the frames rendered when the set was written, even if the code changes later. This refines decision D5, which planned to store the amodal frames.

- `write_dataset(directory, specs, pool, render_settings, thresholds, info, overwrite=False)`: writes a set. It builds the folder next to its destination and moves it in place only when complete, so an interrupted write never leaves a half written set.
- `StoredDataset(directory)`: reads a set and returns the same samples as `OnTheFlyDataset` for the same specs. `verify(i)` checks the checksums of sequence `i`, and `metadata` is the table as a pandas DataFrame.

A set of two digit scenes (step 4.2) also stores the second digit's truth (`other_*` keys of `truth.npz`) and sprite, and its metadata holds `other_occluded_frames`, `other_occluded_in_window`, `both_occluded_frames`, and `digit_min_gap`; the observed checksum covers both digits. A set holds scenes with one digit or with two, not both. The v1 sets read as before.

#### `peekaboo/data/validate.py`

Re-renders every sequence and checks it against the rules the generator promises. A `Validator` takes sequences one at a time, so any dataset size fits in memory, and checks each surprise tuple as soon as its four sequences have been seen.

| Check | Rule |
| --- | --- |
| `render_matches_truth` | visible fraction, true center, and visible ink center measured on the pixels equal the exact truth (this includes "the true center matches the centroid of the amodal mask" from the plan) |
| `colors` | the digit is pure red, the bar has its gray level, blackout frames are all zero |
| `window_clean` | fully visible context and post frames, and no other contact with the bar inside the analysis window |
| `exact_k` | the main event has exactly k consecutive occluded frames, starting at the onset frame |
| `clean_motion` | no wall bounce in the 2 frames around entry and exit, and exactly one bounce, while hidden, for `hidden_bounce` |
| `splice_hidden` | surprises change the trajectory strictly while the digit is hidden |
| `splice_identical` | AB and BA are pixel exact splices of A and B |
| `holdout` | validation sets use no digit of the training split |
| `stored_truth` | the stored ground truth equals the truth recomputed from the spec |
| `checksums` | frames render exactly as when the set was written |
| `determinism` | the same seed and index give the same sequence (stream only) |

The report also gives the number of sequences per condition and per cell, the share of occluded frames per condition (the plan targets 20 to 30% in occlusion sequences), and how many sequences have another full occlusion outside the window.

- `Validator(settings, render_settings, forbidden_digits)`, then `add(position, spec, sprite)` per sequence and `finish()` for the `ValidationReport`.
- `validate_stored(dataset, settings, forbidden_digits)`: the same on a stored set, including its stored truth and checksums.
- `training_digits(val_size, holdout_seed)`: the MNIST indices of the training split, forbidden in validation sets.
- `format_report(report)`: the report as text, as printed by the scripts.

For scenes with a second digit (step 4.2), `render_matches_truth` and `stored_truth` cover its truth too, `holdout` its digit and the swap digit, and three checks are added: `digits_apart` (no shared pixel, the minimum gap on every frame, x ranges apart on the first frame), `second_digit_rule` (in view from the main digit's onset to `after_reappear` frames after its reappearance under the visible rule; hidden on a required frame in one clean pass under the hidden rule), and `distinct_digits` (the main digit, its swap, and the second digit have different labels). `exact_k` covers `both_hidden`.

#### `peekaboo/data/build.py`

Builds the specs of a validation or test set from a **set config** (see [Validation and test sets](#validation-and-test-sets)). A set config lists plain sequences by condition, k, and speed, surprise tuples by kind, k, and speed, and optionally a number of sequences drawn from the training mix. Every combination of the listed values is one cell.

- `cells(set_config)` lists the cells and `count_sequences(set_config)` counts the sequences (a tuple counts as four).
- `build_specs(set_config, pool, settings, limit_per_cell=None)`: builds every spec. Each cell has its own random stream, derived from the set's base seed and the cell, so a set is rebuilt identically and cells do not depend on each other. Tuple ids are numbered across the whole set, and the four sequences of a tuple share one id.

### Models

#### `peekaboo/models/prednet.py`

PredNet (Lotter, Kreiman, and Cox, ICLR 2017), reimplemented in PyTorch from the paper and checked against the original Keras code (read only reference, no code copied). Each layer l has a target A_l, a prediction Ahat_l, an error E_l, and a convolutional LSTM representation R_l.

- **Errors**: E_l = [ReLU(A_l - Ahat_l), ReLU(Ahat_l - A_l)], split into positive and negative populations.
- **Predictions**: Ahat_l = ReLU(conv(R_l)). For l = 0, the prediction is also clipped at the maximum pixel value (SatLU).
- **Targets**: A_0 is the frame, and A_{l+1} = maxpool(ReLU(conv(E_l))).
- **Representations**: R_l is a convolutional LSTM updated from E_l and R_l at the previous step and from the upsampled R_{l+1} at the current step. Its gates use the Keras 2 hard sigmoid, clip(0.2 x + 0.5, 0, 1), with no peepholes. PyTorch's own `hardsigmoid` has a different slope.
- **Update order**: each step first updates R from the top layer down, then computes Ahat, E, and A from the bottom up.
- **Loss**: the weighted mean activity of the error units. With "L0" the pixel layer has weight 1 and the others 0. The first step has weight 0 and the others 1 / (T - 1).
- **Initialization**: Glorot uniform kernels and zero biases, as in Keras.

`model(frames)` takes frames (B, T, 3, H, W) in [0, 1] and returns `prediction` (B, T, 3, H, W), where `prediction[:, t]` predicts frame t from the frames before it, and `layer_errors` (B, T, L). `return_states=True` also returns R and E of every layer at every step, for the probes and the error maps. Closed loop (`peekaboo/models/loop.py`): `closed`, a boolean mask (B, T), makes the model read its own prediction of frame t in place of frame t wherever it is True, per sequence; `extrapolate_from=s` closes every frame from step s on. The pixel layer then compares its prediction with itself, so its errors are 0, as if the frame were exactly as predicted. The original code fed the previous prediction instead, that of frame t - 1: a model that was not trained in closed loop would then see its digit one frame late, and move it at half its speed. `model.loss(layer_errors)` gives the training loss.

**Ablation without explicit error units** (`error_mode: concat`, decision D11). Each layer passes [A_l, Ahat_l] to its representation and to the layer above, instead of E_l = [ReLU(A_l - Ahat_l), ReLU(Ahat_l - A_l)]. Both have 2 x channels of layer l, so the two modes have exactly the same parameters and the same weights fit both. A convolution can still learn the difference, so this ablation removes the inductive bias of computing the error, not any capacity. It is close to the control of Lotter et al. that passes A_l only, with the prediction added. The error units are still computed, for the loss (`layer_errors`) and for the readouts (`E`), so both modes are measured the same way. `step(frame, r, c, x)` returns the prediction, R, C, the passed on signal X, and the errors E.

The model configs all have about 3.1 million parameters, within 2% of each other (checked against a hand count in the tests):

| Config | Channels | Top layer on 64 x 96 | Receptive field per step | Parameters | Use |
| --- | --- | --- | --- | --- | --- |
| `prednet_5l.yaml` | 3, 16, 32, 64, 128 | 4 x 6 | 78 px | 3,131,628 | main model (decision D9) |
| `prednet_4l.yaml` | 3, 32, 64, 128 | 8 x 12 | 38 px | 3,076,524 | depth ablation |
| `prednet_3l.yaml` | 3, 48, 144 | 16 x 24 | 18 px | 3,078,924 | depth ablation |
| `prednet_5l_concat.yaml` | 3, 16, 32, 64, 128 | 4 x 6 | 78 px | 3,131,628 | without explicit error units |

The receptive field is that of a top layer unit in one time step, for 3 x 3 convolutions and 2 x 2 pooling. Matching the parameters does not match the compute: a shallower model keeps more channels at high resolution, so per frame the 4 layer model computes about 2.8 times more than the 5 layer model, and the 3 layer model about 6 times more. The depth ablation replaces the "no top down" ablation, whose result is known in advance (without R_{l+1} the pixel layer cannot represent motion of 4 px/frame). It tests the claim of Rane et al. that PredNet needs a top layer that sees the whole frame: the 3 layer model sees less than one digit per step, and only through recurrence can it gather more.

#### `peekaboo/models/convlstm.py`

The ConvLSTM baseline (Shi et al., NeurIPS 2015), written from the paper. It is the standard recurrent video predictor without any error units, so it shows what predictive coding adds.

- **Cell** (`ConvLSTMCell`): Eq. 3 of the paper, with peepholes from the cell state to the input and forget gates (previous state) and to the output gate (new state), standard sigmoid gates, and one convolution of [X_t, H_{t-1}] for the four gates. **Deviation**: one peephole weight per channel instead of one per channel and pixel. Weights per pixel would give the model a code of absolute position that PredNet, fully convolutional, does not have, and the position probes (step 2.8) would then compare unequal models.
- **Architecture** (`configs/models/convlstm.yaml`): each frame is cut into 4 x 4 patches (space to depth, as in OpenSTL for Moving MNIST), so the layers run on a 16 x 24 grid with 48 input channels; four layers of 64 channels with 5 x 5 kernels; and a 1 x 1 convolution on the hidden states of all layers gives the patches of the predicted frame, as in the paper's forecasting network. The output goes through ReLU and is clipped at 1, like PredNet's pixel layer, so both models can predict an exactly black background. 3,188,528 parameters, within 2% of PredNet 5 layers.
- **Why 4 x 4 patches.** Nearly all parameters of a ConvLSTM sit in convolutions applied at every position, so its compute per frame is about its parameters times the grid size. With 2 x 2 patches (a 32 x 48 grid), the parameter matched model would compute about 14 times more than PredNet 5 layers per frame; with 4 x 4 patches, about 3.6 times. A digit of 20 px spans 5 patches and moves at most one patch per frame.
- **Interface**: the same as PredNet. `model(frames)` returns `prediction`, where `prediction[:, t]` predicts frame t from the frames before it (the first prediction, from zero states, is black). `return_states=True` adds `R`: for each step t, the hidden states H of each layer that make the prediction of frame t (they have seen frames 0 to t - 1), the counterpart of PredNet's R for the probes. Closed loop: where the mask `closed` (B, T) is True, or from step `extrapolate_from` on, the prediction of frame t replaces frame t as input, as in PredNet. There are no error units: the model trains on the common loss of `peekaboo/train/losses.py`.
- `ConvLSTMConfig.from_config(config)`, `initial_state`, `readout(h)` (the frame predicted from the hidden states), and `step(frame, h, c)`.

#### `peekaboo/models/__init__.py`

`build_model(config)` builds a model from a model config, chosen by its `model` key: `prednet` or `convlstm`.

#### `peekaboo/models/loop.py`

`closed_mask(frames, extrapolate_from, closed)`: the mask (B, T) of the frames a model reads in closed loop, shared by PredNet and the ConvLSTM: the given mask, or every frame from `extrapolate_from` on, or None for the open loop. Frame 0 is never closed, since nothing predicted it. In both models, a closed frame t is replaced by the model's prediction of frame t, made from the inputs before t, so a closed loop pass is exactly the open loop pass on frames where the closed ones are these predictions.

### Training

#### `peekaboo/train/loop.py`

The training loop, step based. Step s trains on the sequences s x batch to (s + 1) x batch - 1 of the on the fly stream, so every sample is new and a resumed run sees exactly the samples of an uninterrupted one. The learning rate depends only on the step: Adam at `lr`, optionally multiplied by `lr_drop_factor` after a fraction `lr_drop_at` of the steps (Lotter et al. divide it by 10 halfway). Gradient clipping is optional, and the gradient norm is logged at every step.

- **Loss (decision D12).** See `peekaboo/train/losses.py` below: half the mean absolute next frame error, with the visible digit pixels weighted by `loss.digit_weight` (10 in the pilot). Every model returns `prediction` (B, T, C, H, W), where `prediction[:, t]` predicts frame t from the frames before it.
- **Validation.** On a stored set (frames 1 and later): the training objective (`val_loss`, with the same digit weight), and the plain L1 and squared errors per pixel of the model, of copying the last frame, and of the blank frame (the true frame with its digit erased, where a model that never draws the digit settles, as the first pilot did). The best checkpoint is chosen on `val_loss` alone: occlusion metrics never take part in model selection. The plain L1 would be a poor choice, since it prefers a model that does not draw the digit. There is no early stopping: every sample is new, so the validation can only plateau, and every model of a comparison gets the same number of steps.
- `train(run_dir, model, train_data, val_data, settings, run_config, device, resume, stop_at)` writes in the run folder:

| File | Content |
| --- | --- |
| `config.yaml` | the training config with its overrides, and the full model and data configs |
| `train_metrics.csv` | one row per step: loss, gradient norm, learning rate, seconds |
| `val_metrics.csv` | one row per validation: validation loss, model, copy, and blank frame errors, best step so far |
| `curves.png` | training loss (raw and smoothed) and validation MSE against copying the last frame and the blank frame |
| `last.pt` | checkpoint at the last validation, or where the run stopped; deleted when the run is finished, since it only serves to resume |
| `best.pt` | checkpoint with the lowest validation loss |

- `TrainSettings.from_config(config)`, `learning_rate(step, settings)`, and `validate(model, dataset, count, batch_size, seq_len, device, digit_weight, blackout_loss)` are the pieces of the loop. `val_loss` scores the blackout frames as training does.

#### `peekaboo/train/losses.py`

The training objective of every learned model (decision D12): half the mean absolute error of the predictions of frames 1 and later, with the pixels of the visible digit in the target frame weighted by `loss.digit_weight`.

- With a weight of 1, it is exactly PredNet's own loss with the L0 weights (the mean activity of its pixel error units E_0), and PredNet keeps its own loss.
- With a weight above 1, PredNet's pixel layer term is replaced by the weighted one, and the terms of its upper layers (nonzero only with "Lall") are unchanged. Other models train on the same weighted loss.
- `visible_digit_mask(frames)`: the visible digit pixels, found by their color (some red and no green). The bar, the background, blackout frames, and ink hidden by the bar are never selected, so the weight carries no information about a hidden digit. `scripts/train.py` refuses a weight other than 1 if the digit is not rendered in pure red.
- `weighted_pixel_loss(prediction, frames, digit_weight, keep)`, `training_loss(model, out, frames, digit_weight, target, keep)`, and `next_frame_l1(prediction, frames)`. With `keep` (B, T), the mean is over the kept frames only, and with `target`, the targets are other frames than the inputs.
- **Blackout frames (step 4.1).** `loss.blackout` sets how they are scored, and `loss_targets(batch, seq_len, blackout_loss)` gives the targets and the kept frames of a batch. In `plain` (the default), the observed frames are the targets, so the model is asked to predict black. In `masked`, the predictions of the blackout frames are left out of the loss. In `unblacked`, the targets are the frames drawn without the blackout, as in Loci-Looped. `blackout_frames(frames)` finds the blackout frames from the pixels: they are the only all black frames, since the bar is drawn on every other frame. With weight 1, PredNet keeps its own loss only in `plain`.

This is a deviation from PredNet, made necessary by the sparsity of the digit (see [Experiments, step 2.4](experiments.md#step-24-pilot-training-of-prednet-5-layers)). It changes only the training objective: PredNet's dynamics and its error units, which the surprise measures read, are unchanged.

#### `peekaboo/train/sweep.py`

The training sweep of step 2.10, run one model at a time on one machine. `SWEEP` lists the runs in their order (PredNet 5 layers, 5 layers concat, ConvLSTM, 4 layers, 3 layers: the fast runs first, the 30 h run last), each with its training config, its seed, and its expected durations on an Apple M5. Every run uses seed 0 except PredNet 4 layers, whose seed 0 run failed (it stayed on the blank frame from step 100 on, then diverged) and is kept in `runs/sweep_prednet4l/seed0/` as a record; its run of record uses seed 1. `FAILED` lists the failed runs kept as records, which the comparison draws dotted. `SEEDS` lists the seeds 1 and 2 of PredNet 5 layers (step 3.7), which go through the same stages after the sweep runs; the Phase 3 analyses find every seed folder of a sweep model on their own and treat the seeds as the outer level of their statistics. `BLACKOUT` lists the seeds 0, 1, and 2 of PredNet 5 layers trained with blackouts (step 4.1), which come next, with the same stages; `find_run` knows their key. `RUNS` lists every run, seed by seed. `MODEL_SETS` gives the models the analyses compare, each named by its first run: `sweep`, the five sweep models of Phase 3, and `blackout`, PredNet 5 layers and the same model trained with blackouts (step 4.1); `model_runs(models)` lists every seed of the models of a set. A run goes through five stages: training, the gate D16 (`eval_next_frame`), the position probes (`fit_probes`), the amodal decoder (`fit_decoder`), and the prediction figures with both readouts (`show_predictions --probe --decoder`, occlusion and hidden bounce). A stage is done when its output exists in the run folder.

- `run_status(run, runs_dir)`: reads a run folder. The state is not started, running (the step log changed in the last 10 minutes), stopped (resumable from `last.pt` or not), or trained (every step done, `best.pt` kept, `last.pt` deleted). It adds the speed, the hours left, the main result of each stage (gate, probe y error and decoder correlation on hidden occlusion frames, with their random initialization controls), and warnings.
- Warnings: from step 1000 on, a validation MSE less than 25% below the blank frame (the model may have settled on not drawing the digit, as the first pilot did; the 5 layer and concat runs were about 40% below at step 1000); a validation MSE that still fell by more than 20% over the 2000 steps before the learning rate drop (the sudden change may not have been over before the drop, and is much slower after it); a failed gate; a stopped run.
- `next_action(statuses)`: the first stage not done, in the order of the runs, with its command; nothing while a run is training. `stage_commands(run, restart)` gives the command of every stage, and `check_commands(run)` the whole chain on 20 steps and a few sequences in `runs/check/`, to check every stage with every model before the long trainings.

#### `peekaboo/train/metrics.py`

`CsvLog(path, fields, keep_until)`: an append only CSV log with a fixed header. When a run resumes at step s, the rows after s are dropped, since those steps are trained again. `read_csv(path)` reads a log back.

#### `peekaboo/train/checkpoint.py`

- `save_checkpoint(path, model, optimizer, step, config, extra)`: saves the model and optimizer weights, the step, the run settings, and the Python, numpy, and torch random states (CPU, and CUDA or MPS when present). The file is written under a temporary name and then renamed, so an interrupted save never leaves a broken checkpoint.
- `find_checkpoint(run_dir, name)`: the checkpoint `name` of a run folder, or by default the first of `best.pt`, `last.pt`, and `model.pt` that exists.
- `load_model(path, device)`: rebuilds a model from the settings stored in its checkpoint and loads its weights, in eval mode.
- `load_checkpoint(path, model, optimizer, restore_rng)`: loads the weights into the model and optimizer when given, optionally restores the random states, and returns the whole checkpoint. The file holds only tensors and plain values and loads with `weights_only=True`, so loading never runs code. Tensors are read on the CPU and the model keeps its own device.

### Trackers

Programmed baselines in numpy, without learning. They give the reference for tracking through occlusion: a constant velocity Kalman filter is close to optimal on this synthetic motion, and the filter with walls is exact even through a hidden bounce. They read the same observed frames as the models.

#### `peekaboo/trackers/detector.py`

Finds the digit in each observed frame by its color: the digit is the only pure red element (some red, no green, no blue), the bar the only gray one (the same nonzero value on the three channels). A scene holds one digit and no noise, so every red pixel belongs to it and no connected component analysis is needed.

- `detect(frames)` on a sequence (T, 3, H, W) uint8 returns `Detections`: per frame the intensity weighted centroid of the red ink (y, x), its extent from the centroid (up, down, left, right), and a status: **detected**, **no digit** (hidden, blacked out, or absent), **at the bar**, or **narrower**.
- **A digit partly hidden is never detected** (critique C11): the centroid of its visible ink is biased toward the visible side, and a tracker fed with it would learn a wrong velocity just before the occlusion. Two rules catch a partial view:
  - **at the bar**: red ink within `MARGIN` = 2 columns of the bar. The detector cannot tell a digit partly under the bar from one just next to it, so both are missing;
  - **narrower**: the ink is narrower than the widest digit detected earlier in the sequence. Some MNIST digits have a fragment separated from the rest by empty columns; when the bar hides only that fragment, the visible ink can be far from the bar. The first version, with the bar rule alone, let one such frame through on `val_v1` (a centroid 0.49 px off). The width of a digit never changes, so a narrower digit is always partly hidden.

  A detected digit is therefore fully visible, and its centroid equals the true centroid exactly, once the whole digit has been seen in the sequence (in practice from the first frames, far from the bar).
- `detect_frame(frame)`, `digit_mask(frame)`, and `bar_columns(frame)` are the steps.

#### `peekaboo/trackers/kalman.py`

A constant velocity Kalman filter on the state (y, x, vy, vx). Each frame, it predicts the position from the past frames, then corrects it with the detection when there is one, so while the digit is not detected it carries it at its last estimated velocity.

- `KalmanSettings`: measurement noise 0.1 px (the detected centroid is exact), process noise of a random acceleration of 0.5 px/frame² (the velocity follows a bounce seen on screen within a few frames), a prior of 5 px/frame on the velocity at the first detection, and the `walls` option. Without walls, a bounce seen on screen leaves an error of about twice the speed on the next frame, divided by about 3 at each following frame, so a bounce just before the entry still biases the filter through the occlusion.
- **Walls.** The generator mirrors the digit off the frame borders. With walls, the filter mirrors its prediction too, with the velocity and the covariance, inside the range of the centroid given by `wall_bounds(extent, frame_size)`: from the ink extent of a full detection, the centroid range for which the ink touches a border at either end, exactly the generator's range. The filter with walls then follows a bounce while hidden (the hidden bounce condition) and a vertical bounce under the bar.
- `kalman_track(measurements, settings, bounds)` takes the detected centroids (T, 2), NaN where the digit is not detected, and returns a `Track`: `prediction`, the position at frame t predicted from frames before t (the counterpart of a model's prediction), and `estimate`, the position once frame t is seen.

#### `peekaboo/trackers/baselines.py`

`run_trackers(frames, center, state)` runs the four trackers of the project on one sequence, with the walls taken from the first full detection:

| Tracker | Input | Motion model |
| --- | --- | --- |
| `last_seen` | detections | the last detected position, held |
| `kalman` | detections | constant velocity |
| `kalman_walls` | detections | constant velocity, mirrored off the walls |
| `oracle` | the true centroid on every fully visible frame (state "visible") | constant velocity, mirrored off the walls |

The oracle removes the detector's misses at the bar: it shows how well a tracker can do with perfect detection and the true motion model. `last_seen(measurements)` and `oracle_measurements(center, state)` are the pieces. The copy of the last frame, the pixel baseline, is in `peekaboo/eval/next_frame.py`.

### Probes

What the model believes about a hidden digit cannot be seen in its predicted frames: behind the bar, the correct prediction is the gray bar. It lives in the internal states R, and is read there by probes fitted on the frozen model. A probe is a deliberately simple readout (linear here): if it finds the position, the state encodes it in an accessible form.

#### `peekaboo/probes/features.py`

- `frame_features(states, limit)`: one vector per frame from the states returned with `return_states`. R[t] is the state that makes the prediction of frame t, so it has seen frames 0 to t - 1. Each layer is average pooled over space by the smallest power of 2 that leaves at most `limit` values (`pool_layer` and `pool_factor`, 2048 by default), and the layers are concatenated (`layer_columns(shapes, limit)` gives the columns of every layer): 5,760 features per frame for PredNet 5 layers (layers pooled to 16 x 24, 8 x 12, 4 x 6, 4 x 6, and 2 x 3), 6,144 for the ConvLSTM. The pooled maps keep a coarse spatial layout, from which a linear probe can read a position. This keeps about 20k frames under 0.5 GB (plan verdict 9).
- `iterate_frames(model, dataset, count, device, ...)` runs the frozen model over sequences and yields, per batch, the features and one row per selected frame (sequence, frame, true centroid, state, episode, window, condition, k, speed, frames since the onset). Selected frames: from frame 2 on (`MIN_CONTEXT`, as in the next frame evaluation), with the digit present, and only inside the analysis window with `window_only`. `collect_frames` gathers them in a `FrameSet`.

#### `peekaboo/probes/position.py`

Two probes per model (decision D15), on standardized features:

- **Ridge regression** of the centroid (y, x). **y is the main axis** while the digit is hidden (critique C4): the bar spans the full height, so a hidden digit's x is bounded by the bar and partly known from the bar alone, while its y keeps changing behind it. `fit_ridge` solves every penalty at once from one eigendecomposition and keeps the one with the lowest error on held out frames.
- **Logistic regression on 8 position bins per axis** (8 px bins in y, 12 px in x): a probability for each bin, so the probe's uncertainty can be read. The mean probability of the true bin is reported (0.125 is chance).
- `fit_position_probe(features, positions, sequences, frame_size, layer_limit)` holds out 20% of the training sequences, whole (`validation_split`), to choose both penalties (ridge alpha from 0.1 to 1e5, logistic C from 0.001 to 1), and returns a `PositionProbe` with `predict(features)` and `bin_probabilities(features)`. It is saved as plain arrays (`.npz`, no pickle) with the pooling limit it reads.

#### `peekaboo/probes/evaluate.py`

Evaluation on held out sequences, next to the controls of decision D15. Every frame from frame 2 on gets the position believed at frame t from frames before t by each method:

| Method | What it is |
| --- | --- |
| `probe` | the probe of the trained model |
| `random_probe` | the same probe fitted on the same architecture at random initialization: what is readable without any training |
| `last_seen`, `kalman`, `kalman_walls` | the programmed trackers of `peekaboo/trackers/` |
| `bar_center` | x only: the center of the bar, what a hidden digit's x is known to be close to without any memory |

`probe_positions`, `baseline_positions`, and `position_table` build the table, `add_errors` adds the absolute errors per axis and the distance, and `summarize_errors` averages them per group.

#### `peekaboo/probes/amodal.py`

The amodal decoder (option C): it reads from the states the whole digit, including the part under the bar, where the position probe reads only a point.

- **A minimal readout** (`AmodalDecoder`): a 1 x 1 convolution of each layer's state R_l, upsampled bilinearly to the frame and summed, then a sigmoid. With a 1 x 1 kernel this is exactly one 1 x 1 convolution of all the layers upsampled and stacked: each decoded pixel is a weighted sum of the states at that place, with one weight per state channel (244 parameters for PredNet 5 layers, 257 for the ConvLSTM). It cannot draw a digit by itself: a shape appears only where the state holds one. `--kernel` allows larger kernels, at the cost of a decoder that can shape the digit itself.
- **Training** (`fit_decoder`): Adam on the frozen model's states, on the analysis windows of the training stream, against the amodal frame (the digit as if there were no bar), with a binary cross entropy whose ink pixels weigh 10 (`decoder_loss`), as in the training loss (decision D12): the digit covers about 1% of the pixels.
- **Scores** (`ink_scores`): per frame, the Pearson correlation of the decoded and true intensities, and the IoU of their ink (intensity above 0.5).
- **Template baselines** (`template_images`): the last fully visible digit, copied and moved to the position predicted by a tracker. Moved by the constant velocity Kalman filter (`template_kalman`), it shows what memory of the shape plus constant motion gives; moved by the filter with walls (`template_walls`), it is exact on this synthetic data, the ceiling.
- `evaluate_decoders(decoders, dataset, count, device)`: one row per frame from frame 2 on, with the correlation and IoU of each decoder (trained model and random initialization) and of both templates. Saved as `.npz` with `save` and `load`, plain arrays only.

#### `peekaboo/probes/layers.py`

The readouts of single layers (step 3.5): which layers hold the hidden digit. The probe and the decoder above read every layer at once; here the same readouts are fitted on subsets of the layers (`layer_subsets`), on the same frames of the training stream:

| Readout | Layers | Frames it is fitted on |
| --- | --- | --- |
| `all` | every layer | the analysis windows, as in steps 2.8 and 2.9 (the ridge probe is the very same) |
| `visible` | every layer | the fully visible frames only: if it finds the hidden digit, a hidden digit is coded as a visible one |
| `only_<l>` | layer l | the analysis windows |
| `without_<l>` | every layer but l | the analysis windows |

- `fit_layer_probes(features, rows, columns, layer_limit)`: the ridge probe of (y, x) of every readout (the logistic bins are left out), on the columns of its layers of the features standardized once and centered on the frames it is fitted on (the visible frames do not have the mean of all the frames), with the held out sequences, standardization, and penalties of `fit_position_probe`. Returns a `LayerProbes` (`predict` gives every probe's position) and the validation MSE of each.
- `fit_layer_decoders(model, dataset, steps, device)`: the minimal decoder of every readout on its layers, all trained on the same batches of the stream, as `fit_decoder` trains one; the `visible` decoder sees only the fully visible frames of each batch.
- `save_readouts` and `load_readouts`: everything in `<run>/probes/layers/` (`position.npz`, `amodal_<readout>.npz`, and `info.json` with the layers of every readout), plain arrays only. `state_shapes(model, frame_size, device)` gives the shape of every layer's state.

### Evaluation

#### `peekaboo/eval/next_frame.py`

Next frame quality of a model against two baselines:

- **copy**: the last frame, as it is;
- **blank**: the true frame with its digit erased, so the exact background and bar without any digit. It is what a model that never draws digits would predict at best. When the digit moves fast, the copy draws it in the wrong place and misses it in the right one, so a blank prediction can beat the copy without knowing anything about the motion. A PredNet trained for 200 steps, which draws the bar but no digit, beats the copy by 10% at 4 px/frame for this reason.

- `copy_prediction(frames)` and `blank_prediction(frames)`: the two baselines. The digit is the only pure red element of a frame, so copying the green channel into the red one erases it and leaves the background, the bar, and blackouts unchanged.

- `ssim(x, y)`: structural similarity of images (N, C, H, W), one value per image (Wang et al., 2004), written in torch so it runs on any device. Gaussian window of 11 pixels with sigma 1.5, no padding, constants (0.01)^2 and (0.03)^2 for values in [0, 1], averaged over pixels and channels.
- `frame_scores(prediction, frames)`: MSE, MAE, and SSIM of every predicted frame (frame 0, predicted before any input, is left out).
- `visible_moving(state)`: the frames where both baselines are fair: from frame 2 on (two frames are needed to estimate the motion), with the digit fully visible in the frame and the one before. Every visible digit moves, since |vx| is at least 2 px/frame.
- `evaluate(model, dataset, device)`: a table with one row per sequence and frame: sequence index, condition, speed, k, state, visible moving or not, and the scores of the model and of both baselines.
- `summarize(table, by)`: mean scores overall or per group, and the MSE reductions 1 - model / baseline against each baseline.
- `gate(table)`: decision D16. The model's MSE on the visible moving frames must be at least 30% below the better of the two baselines before any occlusion analysis: the model must draw the digit, and in the right place. A model close to either baseline has not learned the motion. The scores per speed show whether PredNet falls back to copying on fast digits, as Rane et al. observed.

#### `peekaboo/eval/extract.py`

One pass of a trained model over a stored set, saving per frame everything the Phase 3 analyses need, so no analysis runs a model again. Row t describes frame t: the prediction of frame t, made from frames 0 to t - 1, and the state R[t] that makes it.

- `extract_frames(model, dataset, start, count, device, probe, decoder, control)`: one row per frame with
  - what the frame is (`describe`): sequence, frame, condition, k, speed, state, episode, analysis window, frames since the onset and since the reappearance, the tuple, its role and surprise kind, the true and visible ink centers, and the visible fraction;
  - the next frame scores of the model, the copy, and the blank frame (`<who>_mse`, `_mae`, `_ssim`), and the MSE over two regions (`regions`, `region_mse`): the bar columns with 16 px on each side (`_mse_bar`, where the digit emerges, the widest digit fits in the margin) and the box of the true digit's ink with 4 px around it (`_mse_digit`);
  - what the predicted and the true frames show (`ink_readout`, `pred_*` and `true_*`): the red ink (red minus green, 0 on the gray bar and the background) above 0.1, summed, the centroid of the ink off the bar (undefined below one pixel of ink off the bar), and the ink left and right of the bar. The centroid leaves the bar out because the true digit is never seen over the opaque bar, and because PredNet 5 layers concat and the ConvLSTM tint the whole bar slightly red (10 to 50 pixels of ink over the bar on every frame), which pulled their centroid toward the bar by about 5 px in the first version of the columns. On the true frames, the centroid is the visible ink center;
  - the position probe (`probe_y`, `probe_x`, and the probability of the true bin of each axis) and the amodal decoder (`decoder_corr`, `decoder_iou`) saved in the run, and the same for the random initialization control (`random_*`), rebuilt with the seed the control was fitted with;
  - for PredNet, the mean activity of the error units of every layer (`error_activity`, `e<l>`), and over the bar region taken at the layer's resolution (`e<l>_bar`).
- `layer_frames(model, dataset, start, count, device, probes, decoders)`: the second, lighter pass of step 3.5: per frame, a few columns that say what the frame is (to filter the rows), the position of every probe of `peekaboo/probes/layers.py` (`probe_<readout>_y`, `_x`), and the correlation and IoU of every decoder (`decoder_<readout>_corr`, `_iou`). Saved in `<run>/eval/layers_<set>/` and joined to the first pass on (sequence, frame).
- `loop_frames(model, dataset, start, count, device, probe, decoder)`: the closed loop pass of step 3.6, on the sequences of one cell condition (`cell_range` finds them, consecutive in a stored set). The model runs twice: in open loop, and in closed loop over the frames from the onset to the reappearance (`hidden_frames`: the blackout or hidden frames, `closed` in the rows). Per frame: what the frame is (`describe`); what the frame without the blackout shows (`ref_ink`, `ref_ink_y`, `ref_ink_x`, by `ink_readout`); and for each loop (`open_`, `closed_`) the probe and the decoder, the next frame scores and the MSE over the bar and around the digit against the frame without the blackout, what the prediction shows (`ink_readout`), and for PredNet the error units of every layer. Saved in `<run>/eval/loop_<mode>_<set>/`.
- `baseline_frames(dataset, start, count)`: the programmed baselines, which do not depend on the model, once per set: the position predicted by every tracker, the bar center x, and the templates moved by the Kalman filters, scored against the amodal frame.
- `run_chunks(folder, count, chunk, make_part, settings)`: writes the rows by chunks of sequences (`part_<start>.parquet`, each renamed into place once complete), skips the chunks already written, so a stopped pass resumes, refuses a folder written with other settings, and marks the folder complete in its `info.json`. `read_frames(folder, columns, filters)` reads a complete pass (all its columns, or some, and only the rows that pass parquet filters), `is_complete`, `chunks_written`, and `pass_format` give its state.
- `FRAMES_FORMAT`, `BASELINES_FORMAT`, `LAYERS_FORMAT`, and `LOOP_FORMAT`: the version of the columns of a model pass (2, the centroid off the bar), of the baselines (1), of a layer pass (1), and of a closed loop pass (1), saved in `info.json`. The analyses refuse a pass with older columns, and `scripts/extract.py --status` gives the command that writes it again.

#### `peekaboo/eval/stats.py`

The statistics of the Phase 3 analyses. A per frame table has many correlated frames per sequence, so every statistic first reduces it to one value per sequence (and per seed): the sequence is the unit of replication, and the seed is the outer level when a model has several. Comparisons are paired, on the same sequences.

- `mean_se(values)`: mean, standard error, and number of sequences; the standard error is over sequences for one seed, over the seed means for several. Used for the curves.
- `bootstrap(values)`: the mean with a 95% percentile bootstrap interval (2000 resamples, seed 0): the sequences are resampled, the same for every seed, and the seeds too when there are several. Values are a vector (one seed) or a matrix with one row per seed and one column per sequence.
- `paired_difference(a, b)`: the same for a - b on the sequences both have (b may be a baseline, the same for every seed).
- `auroc(positive, negative)` and `bootstrap_auroc(positive, negative, paired)`: the area under the ROC curve (Mann-Whitney, ties counted half) with its interval, resampling the tuples together when the cases are paired (a pair with a missing value is left out); the resamples are scored by ranks, 250 at a time.

#### `peekaboo/eval/tables.py`

The extraction tables as the analyses read them. `available_runs(runs_dir, data, models)` finds every seed of every model of a model set (`sweep` by default, see `sweep.py`) with a complete pass on a set (the failed runs kept as records are left out, through `seed_folders(runs_dir, models)`) and refuses a pass with older columns; `read_runs(runs, baselines, conditions, columns, roles, rows)` reads their rows of some conditions (and tuple roles: `none` for the sequences of the cells; `rows` keeps only the rows matching one of several lists of parquet conditions), with `model` and `seed`, joined with the baselines of the set (columns a pass does not have, such as the error units of the ConvLSTM, are NaN in its rows; `extract.frame_columns(folder)` lists those it has); `add_errors` adds the error of every position readout on y, x, and the distance (`probe_err_y`, `kalman_err`, ...); `per_sequence(table, column)` gives one value per seed and sequence, as `stats.py` takes them. `frames_folder`, `layers_folder`, `loop_folder`, and `baselines_folder` give where the passes of a set are, and `analysis_folder(runs_dir, data, models)` where the analyses of a model set are written: `runs/analysis/<set>/` for the sweep, `runs/analysis/<set>_<models>/` for another set. `reference_rows(rows)`: the rows of the first model's first seed, on which every analysis reads the references (the trackers, the copy of the last frame) once; read on every seed of a model, they would count as seeds that agree exactly, with a standard error of 0.

#### `peekaboo/eval/occlusion.py`

Tracking through occlusion (RQ1). The sequences are those of the occlusion cells (the members of surprise tuples are left to RQ2 and RQ3) and of the hidden bounce cells, on the analysis window; j is the number of frames since the onset, and the hidden frames are j = 0 to k - 1.

- `READOUTS`: what is read from the state, each with its random initialization control and its programmed references: the probe error on y (the main axis, C4), on x (with the bar center), and its distance to the center, against the last seen position and the two Kalman filters; the decoder correlation and IoU, against the templates moved by the Kalman filters.
- `curves(table, by_speed)`: every readout against j, from 3 frames before the onset to 3 frames after the last hidden frame, per condition, k (and speed), for every model, its control, and the references, with the standard error.
- `hidden_summary(table, reference)`: every readout on the hidden frames (one value per sequence, its mean over them) per condition and k, with bootstrap intervals, and the paired differences of each model against its control, the references, and the reference model PredNet 5 layers.
- `decay(table)`: the slope of every readout against j over the hidden frames of each sequence (H1b predicts that the error grows with the duration) and its value at the last hidden frame, per k.
- `emergence_rows`, `emergence(table)`, and `timing(table)`: the predicted frames when the digit comes out (C1: a hidden digit is not to be drawn, so these are the frames that show whether the model kept it), from 2 frames before the reappearance to 3 after. The exit side is the side of the bar with the more true ink on the reappearance frame (for a hidden bounce, the entry side; the bar stands against the wall there, so the other side has no room and the share on the exit side is 1 by construction). Measures: the ink drawn on the exit side, against the true frame and the copy of the last frame (the true exit ink of the previous frame); the share of the drawn ink off the bar that is on the exit side; the readout of the drawn digit against its visible center, against the copy's (the visible center of the previous frame); the share of visible frames with a drawn digit; and the MSE over the bar region, against the copy and the blank frame. The summary averages the reappearance frame and the next two. The timing compares the first frame with at least one pixel of ink on the exit side, drawn and true: early, on time, late, or never within the 3 frames after the reappearance; the copy is one frame late by construction, the blank frame never comes out. The true digit often shows a few faint edge pixels on the frame before (well under one pixel of ink), so a model that crosses the threshold one frame early is still close to the truth.
- `plot_curves`, `plot_speeds`, `plot_decay`, and `plot_emergence`: the figures, one panel per k (and speed), the hidden frames shaded, every model with its standard error band, the random initialization control of the reference model, and the references in gray. Each model keeps its color in every figure. The share on the exit side is only in the tables: from the reappearance on, it is 1 for every model.

#### `peekaboo/eval/correction.py`

Correction after the reappearance (RQ2). Everything is aligned on the actual reappearance frame (j = 0, the first frame with visible ink), from 3 frames before to 7 after, in the analysis window. Expected reappearances are the sequences of the occlusion and hidden bounce cells; surprising ones are the impossible members of the surprise tuples, each against the possible member that ends with the same frames: AB against B, and BA against A as the mirror (for `vanish`, AB never reappears, and its BA, where the digit appears from nowhere, is compared with A). The members of a tuple take the kind of the tuple as their event, and the k and speed of A.

- `READOUTS`: the probe's distance to the true center (against the Kalman filters, which correct at the first detection), the drawn digit's distance to the visible ink center (critique C9: the readout of the predicted frame against the modal truth; against the copy of the last frame, whose readout is the visible center of the previous frame), the MSE in the box around the digit (against the copy and the blank frame), and the decoder correlation (curves only).
- `thresholds(rows)`: tau per model or reference and readout (decision D14): the 90% quantile of its error on the fully visible frames before the onset of the occlusion and hidden bounce cells, from frame 2 on (the first two frames are predicted with no motion seen, and the probes are fitted without them), at least 3 px for the two distances. The random initialization controls get no latency, nor do the copy and the blank frame on the MSE: they never correct, and against a threshold taken from their own large error their latency would be 0.
- `latency(rows, column, tau)`: per sequence, the first frame j from 0 on from which the error stays at or below tau for 2 frames in a row, within the first 6 frames (an undefined readout, such as no digit drawn, is not below). A sequence that never gets there is censored and counts as 5 frames (a restricted mean); one whose window ends before it can tell is left out (short). Also the mean error over the 6 frames.
- `correction(table, reference)`: the thresholds, the curves against j per event and role, the latency summary per event, role, k, and speed (shares found, censored, and short; restricted mean latency and mean error with bootstrap intervals), and the paired differences of each surprising member against its control on the same tuples and of each model against the reference model.
- `plot_curves` and `plot_latency`: one column per event, the surprising member and its control dashed; the latencies per event, filled for the surprising member and open for its control.

#### `peekaboo/eval/surprise.py`

Surprise (RQ3). Each surprise tuple gives the controlled comparison of PLATO (C3): the impossible member AB and the possible member B show the same frames from the splice on and differ only in their history; BA against A is the mirror. For `vanish`, AB is the digit that never comes back and B the same scene without a digit (the `empty` condition); its BA is the digit that appears from nowhere. The members take the kind of the tuple, and the k and speed of A.

- The window: `WINDOW` = 5 frames from the first frame where AB departs from what its history announces, the earlier of the reappearances of A (expected by AB's history) and of B (shown by AB). This is the actual reappearance when the digit comes early or on time, and the expected one when it comes late or never. The splice is hidden in both members, so the window starts after it, and the copy of the last frame sees the same frames in AB and B (its index is exactly 0, a check).
- `SIGNALS`: the next frame MSE on the whole frame and over the bar region (every model, next to the copy and the blank frame), and the mean activity of the error units of every layer, on the whole frame and over the bar (PredNet and its ablations; the ConvLSTM has none).
- `surprise_index(table)`: per kind, pair (AB - B, BA - A), signal, and line, the surprise index (the window mean of the impossible member minus that of its control, with a bootstrap interval over tuples), the AUROC of the window mean with a paired bootstrap interval (on the seed means of every tuple), and the share of tuples where the impossible member is higher. The MSE is also read per k and speed of A. The AUROC ranks all the impossible members against all their controls, so it also falls when the signal varies between tuples more than the two members differ; the share of tuples is the paired reading, and the two together say whether a rise is small or absent.
- `contrast(table)`: the key contrast (C13): a digit that comes back out on its entry side is impossible without a wall (`direction`) and expected with one (the hidden bounce cells). The unpaired AUROC of the window signal at the reappearance, hidden bounce against occlusion and `direction` AB against hidden bounce.
- `curves(table)`: every signal against the frames since the window start, from 3 before to 7 after, per kind and role.
- `plot_auroc`, `plot_layers`, and `plot_curves`: the AUROC per kind and model (filled AB against B, open BA against A, and the contrast), the share of tuples and the AUROC of the error units per layer, and the curves of AB with B dashed, the window shaded.

#### `peekaboo/eval/layers.py`

Inside the state (step 3.5), from the extraction tables and the layer passes (`read_layers` joins them, with the baselines), one value per sequence or tuple and seed, as in the other analyses.

- `readouts(table)`: which layers hold the hidden digit. On the hidden frames of the occlusion and hidden bounce cells (and on the fully visible frames before the onset, for comparison), the probe's error on y (the main hidden axis, C4) and the decoder's correlation and IoU of every readout, with bootstrap intervals and Kalman, and the paired difference of every readout against all the layers on the same sequences. The `visible` readouts against `all` say whether a hidden digit is coded as a visible one.
- `curves(table)`: the probe's error on y and the decoder's correlation of every readout against the frames since the onset, per k.
- `belief(table)`: where the belief is after a surprise (left open by step 3.3, where the probe stayed on the old trajectory while the drawn digit was corrected): the probe's distance to the true center and the decoder's correlation of every readout, averaged over the 6 frames from each member's own reappearance, the impossible member minus the possible one on the same tuples (AB - B, BA - A), with Kalman.
- `errors(table)`: the error units of every PredNet layer, on the whole frame and over the bar, relative to their mean on the fully visible frames before the onset of the cells (per model and seed): their curve against the frames since the onset, and their mean over the hidden frames and over the reappearance frame and the next two. Below 1 while hidden, the layer has little to correct while it predicts the bar; above 1 at the reappearance, the digit coming back is a surprise for it.
- `plot_layers`, `plot_visible`, `plot_belief`, and `plot_errors`: every layer alone and all but one against the layer, with all the layers, the visible readout, and Kalman; the `all` and `visible` readouts against the frames since the onset; the belief difference per layer and surprise kind; and the relative error units per layer, the hidden frames shaded.

#### `peekaboo/eval/closed_loop.py`

Blackout and closed loop (step 3.6), from the closed loop passes of every model on the blackout and the occlusion cells (`loop_runs`, `read_loops`, joined with the trackers of the set), one value per sequence and seed.

- `add_loop_errors(table)`: for each loop, the probe's error on y against the true center, the drawn digit's error on y (the ink centroid off the bar of the prediction against that of the frame without the blackout), and whether a digit is drawn where that frame shows one. Both are left undefined on the hidden frames of the occlusion cells (`BEHIND`): the digit is behind the bar there, so the frame without the blackout shows none off the bar (it does on fewer than 5% of the sequences, by a few edge pixels).
- `measures_of(mode, frames)`: the measures of `FRAMES` read on these frames, without the drawn digit on the hidden frames of the occlusion cells.
- `summary(table)`: per mode, frames, and k (all and each), on the blackout or hidden frames and on the reappearance frame and the next two: the probe's error on y, the decoder's correlation, the drawn digit's error and the share of frames where it is drawn, and the MSE around the digit, for each loop with bootstrap intervals, with the Kalman filter and the last seen position next to the position measures; and closed minus open loop on the same sequences. The open loop on the blackout frames, next to the hidden frames of the occlusion cells with the same k, says whether the state keeps the digit when the input disappears (D13); the closed loop says whether the model keeps it when it runs on its own predictions (C10). During a blackout the drawn digit is not behind the bar, so its position tests tracking on the pixels themselves (H1a).
- `curves(table)` and `plot_loop(curve, mode, path, title)`: the same measures against the frames since the onset, per k, open and closed loop, with Kalman; the blackout or hidden frames shaded.

#### `peekaboo/eval/results.py`

The results of Phase 3 in one place (step 3.8), as `scripts/make_results.py` writes them.

- `HEADLINE` and `headline(folder, models)`: one row per model of the set (in its order, then the Kalman filter), one column per main number of each research question, each read from the table an analysis wrote in `runs/analysis/<set>/` (nothing is recomputed): the probe on the hidden frames of the occlusion and hidden bounce cells, its slope over 12 hidden frames, the share of digits drawn again on time, the drawn digit's latency after `direction` (AB - B), the probe fitted on visible frames only, the blackout probe in open and closed loop, and the lowest AUROC of the next frame MSE over the surprise kinds. `pick(table, where, who)` refuses a selection that matches several rows.
- `seed_numbers(frames, blackout)` and `seed_table(runs_dir, data, key)`: every seed of a model (the reference model by default), read from its runs: the best step and the validation MSE there and at the last step, the gate D16, and on the set, the probe and the decoder on the hidden frames of the occlusion cells and the probe on the blackout frames in open and closed loop, as means over sequences of one seed (the analyses give the same over the seeds together).

#### `peekaboo/eval/blackout_probe.py`

A check of step 4.1: does the position probe underrate what the state holds on the blackout frames? Every probe was fitted on the v1 mix, without blackouts, and on a black input the state may sit where the probe was never fitted. `probe_mix(data_config)` gives the data config of a probe stream with half of the sequences in blackouts (`BLACKOUT_SHARE`, fixed before the check) and the other conditions in their v1 proportions. `region_rows(rows)` keeps the frames read: the blackout frames of the blackout cells and the hidden frames of the occlusion cells (j = 0 to k - 1 since the onset), and the visible frames of the occlusion cells before the onset. `summarize(rows)` gives, per model, region, k, and probe (the original one and the one fitted with blackouts), one value per sequence and seed, the mean over the seeds with its bootstrap interval, and the mean of each seed. `scripts/check_blackout_probe.py` fits the probe and reads both on every seed of the `blackout` model set.

#### `peekaboo/eval/compare.py`

Comparison of the models of the training sweep, read from the outputs every run already has: its validation log and the reports of the gate, the probes, and the decoder. Nothing is recomputed.

- `summary_row(run, run_dir)` and `summary_table(runs, runs_dir)`: one row per run: the best step with its validation loss and MSE, the gate reduction and the MSE on visible moving frames, the probe errors on y and x and the decoder correlation and IoU on hidden frames of occlusion and hidden bounce sequences and on visible frames of occlusion sequences, the random initialization controls, the probability of the true bin, and the number of probe features. A run without its evaluation keeps its training numbers.
- `since_onset_curve(table, column, condition)`: the mean of a per frame column of a probe or decoder table against the frames since the onset, on the analysis window of one condition.
- `plot_since_onset(tables, path)`: the probe errors on y and x and the decoder correlation against the frames since the onset, one line per model, with the constant velocity references (the Kalman filter, and the template it moves).
- `plot_validation(runs, path, failed)`: the validation MSE of every run against the training step, with the blank frame, the failed runs dotted.

### Visualization

#### `peekaboo/viz/space_time.py`

Space time diagrams shared by the report scripts: x horizontally, frames downward, the bar as a gray band, and the ink of each frame colored by visibility (green visible, orange partial, red fully hidden, black blackout, nothing when the digit is absent). `draw_spec(ax, spec, sprite, thresholds, title)` also marks the event frames, including the splice.

#### `peekaboo/viz/frames.py`

Contact sheets and GIFs, drawn with Pillow so every pixel stays sharp. A frame tile shows the observed frame (what the models see), optionally the amodal frame below it, the true center of the digit as a cross (white when some ink is visible, cyan when hidden), and a strip colored by state (green visible, orange partial, red occluded, gray blackout, dark absent).

- `frame_tile(rendered, t, scale, show_amodal)`: one frame.
- `contact_sheet(rendered, title, step, scale, columns, show_amodal)`: every `step`-th frame in a grid, with frame numbers and a legend.
- `animation_frames(renders, labels, scale, show_amodal)` and `save_gif(images, path, fps)`: one image per time step with several sequences side by side (for example the four sequences of a surprise tuple), saved as a looping GIF.
- `stack(images)`: stacks sheets vertically.
- `describe(spec)`: a one line description of a sequence and its event frames, used in titles.

#### `peekaboo/viz/predictions.py`

Figures of a model's predictions next to the truth. The prediction of a frame can never show a hidden digit: behind the bar, the correct prediction is the gray bar. These figures show what the model sees and predicts; what it believes about the hidden digit is read from its internal states by the probes of later steps. Each frame t is a tile of three rows:

| Row | Content |
| --- | --- |
| actual | the observed frame t, with every hidden ink pixel (under the bar or blacked out) blended toward cyan, and a strip colored by state below it |
| predicted | the model's prediction of frame t from frames 0 to t - 1, with a one pixel outline just outside the true digit: cyan next to hidden ink, white next to visible ink; with the readouts, a yellow cross where the probe reads the digit in the model's state and the digit the decoder reads there in magenta |
| error | PredNet's pixel error units E_0, brightened by a gain: red where the frame is brighter than the prediction (something missed), blue where the prediction is brighter (something predicted that is not there) |

The colors follow one convention in every figure of the project: red is ink on screen, cyan is the hidden truth, yellow is the position a probe reads from the model, and magenta the digit the decoder reads from it. The truth (cyan outline) and the beliefs (yellow cross, magenta digit) can be compared directly.

- `actual_image`, `predicted_image`, `error_image`: the three rows of one frame, as pixel arrays.
- `prediction_tile(rendered, prediction, t, scale, gain)`: the three rows stacked.
- `prediction_sheet(rendered, prediction, times, title, scale, columns, gain, belief, imagined)`: the tiles of the chosen frames in a grid, with row names, frame numbers, a title, and a legend. `belief` (T, 2), the probe's positions, adds the yellow cross (`draw_cross`); `imagined` (T, H, W), the decoded digit, blends the prediction toward magenta (`blend_magenta`).
- `prediction_animation(renders, predictions, labels, times, scale, gain, beliefs, imagined)`: one image per frame with several sequences side by side, for `save_gif`.
- `frames_around_event(spec)`: the frames from 3 before the digit touches the bar to 4 after it leaves (frame 0 is left out, since its prediction comes before any input).

#### `peekaboo/viz/errors.py`

Error maps of PredNet (step 3.5). Each frame is a tile with the actual frame (hidden ink in cyan) and its state strip, the prediction, and one map per layer: the mean of the layer's error units over their channels (`error_maps`), enlarged to the frame with nearest neighbor pixels, in the magma colors. Each layer of each sequence has its own scale (`normalize`: its 99th percentile over the frames from 1 on is full brightness), so the maps show where and when a layer's errors rise and fall, not how large they are against another layer's. `error_sheet` lays out the chosen frames with row names, and `error_animation` gives one image per frame with several sequences side by side, for `save_gif`.

#### `peekaboo/viz/curves.py`

`plot_training(run_dir, title)`: saves `curves.png` from the two CSV logs of a run.

## Repository layout

```
peekaboo/           the package
  device.py         device selection and helpers
  seeding.py        seeds
  config.py         YAML and JSON configs
  paths.py          standard locations
  data/             synthetic occlusion data
    mnist_pool.py   MNIST splits and digit sprites
    trajectory.py   bouncing integer trajectories from an anchor frame
    spec.py         SequenceSpec, the description of one sequence
    occluder.py     visible fractions and the placement solvers
    scene.py        the sprites of a scene, and its shared geometry (step 4.2)
    distractor.py   the second digit of the v2 scenes (step 4.2)
    conditions.py   control, occlusion, hidden bounce, blackout, both hidden
    splicing.py     PLATO style surprise tuples, with swap and count (step 4.2)
    render.py       observed and amodal frames, masks
    truth.py        exact per frame ground truth
    dataset.py      on the fly dataset, sampler, loader
    store.py        stored datasets: write, read, verify
    validate.py     dataset validation checks
    build.py        validation and test sets from set configs
  models/           video prediction models (build_model in __init__.py)
    prednet.py      PredNet and its ablations
    convlstm.py     ConvLSTM baseline
    loop.py         closed loop mask shared by the models
  trackers/         programmed baselines
    detector.py     digit detector
    kalman.py       Kalman filters, with and without walls
    baselines.py    last seen position, oracle, all trackers on a sequence
  probes/           readouts of the model's state
    features.py     pooled states, one vector per frame
    position.py     ridge and bin probes of the position
    evaluate.py     probes next to their controls
    amodal.py       amodal decoder, templates, scores
    layers.py       probes and decoders of single layers
  eval/             evaluation
    next_frame.py   next frame scores, SSIM, gate D16
    compare.py      comparison of the sweep models
    extract.py      one pass of a model over a set, saved per frame
    stats.py        bootstrap, paired differences, AUROC
    tables.py       the extraction tables as the analyses read them
    occlusion.py    tracking through occlusion (RQ1)
    correction.py   correction after the reappearance (RQ2)
    surprise.py     surprise (RQ3)
    layers.py       inside the state: layers, visible readouts, belief, error units
    closed_loop.py  blackout and closed loop
    results.py      the summary of Phase 3: headline numbers, seeds
    blackout_probe.py  check of step 4.1: the probe fitted with blackouts
  train/            training
    loop.py         training loop, validation, resume
    sweep.py        training sweep: runs, stages, state, checks
    losses.py       training objective, digit weighted loss
    metrics.py      CSV logs
    checkpoint.py   save and load checkpoints
  viz/              figures
    space_time.py   space time diagrams
    frames.py       contact sheets and GIFs
    predictions.py  predictions next to the truth
    errors.py       error maps of every layer
    curves.py       training curves
scripts/            command line entry points
  env_check.py      environment report
  prepare_mnist.py  MNIST download and pool report
  plot_trajectories.py  visual check of the motion model
  check_occluder.py     placement report and space time diagrams
  check_conditions.py   conditions and surprise tuples report
  preview_render.py     pixels vs ground truth check and preview
  check_dataset.py      loader and stored dataset check
  validate_dataset.py   validation report of a dataset
  render_examples.py    contact sheets and GIFs of every condition
  bench_generator.py    generator and loader timing
  make_dataset.py       build, write, and validate a val or test set
  bench_prednet.py      training benchmark of a model (PredNet by default)
  train.py              training and resume
  eval_next_frame.py    next frame scores and gate D16
  check_trackers.py     detector and tracker report on a stored set
  fit_probes.py         position probes of a run, with their controls
  fit_decoder.py        amodal decoder of a run, with its controls
  show_predictions.py   prediction figures of a saved model
  trial_pilots.py       record of the 2.4 trials
  sweep.py              state of the training sweep and next command
  compare_sweep.py      comparison of the sweep models
  extract.py            per frame extraction for the Phase 3 analyses
  analyze_occlusion.py  tracking through occlusion (RQ1)
  analyze_correction.py correction after the reappearance (RQ2)
  analyze_surprise.py   surprise (RQ3)
  fit_layers.py         probes and decoders of single layers of a run
  analyze_layers.py     inside the state (step 3.5)
  show_errors.py        error maps of a saved PredNet
  analyze_closed_loop.py  blackout and closed loop (step 3.6)
  make_results.py       every result of Phase 3 from the saved runs (step 3.8)
  check_blackout_probe.py  probe fitted with blackouts on the blackout frames (step 4.1)
configs/            one config file per experiment
  data/base.yaml    generator settings
  data/val_v1.yaml  validation set
  data/test_v1.yaml test set
  data/dev_v1.yaml  development set (Phase 3)
  data/base_v2.yaml  generator settings of the v2 data: a second digit (step 4.2)
  data/val_v2.yaml, data/test_v2.yaml, data/dev_v2.yaml  the v2 sets (step 4.2)
  models/prednet_5l.yaml  PredNet, 5 layers
  models/prednet_4l.yaml  PredNet, 4 layers (depth ablation)
  models/prednet_3l.yaml  PredNet, 3 layers (depth ablation)
  models/prednet_5l_concat.yaml  PredNet, 5 layers, without explicit error units
  models/convlstm.yaml    ConvLSTM baseline
  train/smoke.yaml  short training run that checks the pipeline
  train/pilot_prednet5l_w10.yaml  pilot run of PredNet 5 layers, weighted loss
  train/pilot_prednet5l.yaml  first pilot, PredNet's own loss (failed)
  train/sweep_*.yaml  the five runs of the training sweep (step 2.10)
  train/blackout_prednet5l.yaml  PredNet 5 layers with blackouts in training (step 4.1)
  train/v2_prednet5l.yaml  PredNet 5 layers on the v2 data (step 4.2)
tests/              unit tests (pytest)
docs/               documentation
  implementation.md how the code works, module by module
  usage.md          setup and every command
  experiments.md    training experiments and their results
runs/pilot_prednet5l_w10/  the reference pilot run (step 2.4)
runs/sweep_summary/        the comparison of the sweep models (step 2.10)
runs/analysis/test_v1/     the Phase 3 analyses of the test set, the examples, and the summary
README.md           project page
LICENSE             MIT license of the project's code
environment.yml     conda environment "peekaboo"
pyproject.toml      pytest settings (nothing to install)
THIRD_PARTY_NOTICES.md  references and licenses of the third party code
```

These folders are created by the scripts and are not tracked by git: `data/`, `runs/`, `figures/`. The exceptions are the reference pilot run `runs/pilot_prednet5l_w10/` (see [Experiments, step 2.4](experiments.md#step-24-pilot-training-of-prednet-5-layers)) the comparison of the sweep models `runs/sweep_summary/` (see [Experiments, step 2.10](experiments.md#step-210-training-sweep)), and the Phase 3 analyses of the test set `runs/analysis/test_v1/`; the sweep runs themselves, their extraction tables, and the analyses of `dev_v1` stay local. The local references `papers/` and `third_party/` are not tracked either. The full list is in [`.gitignore`](../.gitignore).
