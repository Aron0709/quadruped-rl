# quadruped-rl

**A Unitree Go1 quadruped that teaches itself to walk with reinforcement learning (PPO) in MuJoCo, trained from scratch on a laptop CPU in about half an hour.**
It was then fine-tuned, still blind, for **slopes, rough ground, stairs and pushes**, with a terrain curriculum, an actuator
model and a scripted get-up ([jump to the rough-terrain section](#edge-case-blind-locomotion-on-rough-terrain-pushes-and-falls)).

![Go1 walking with the trained PPO policy](media/go1_walk.gif)

## Results

PPO, **2.0 M environment steps** (the released checkpoint), evaluated with deterministic actions
over **20 episodes of 20 s each**, velocity command sampled from U(0.3, 1.0) m/s
(numbers from [`results/final_eval.json`](results/final_eval.json) and
[`results/baselines.json`](results/baselines.json)):

| policy | mean forward speed | mean command | abs. tracking error | falls | distance / 20 s | episode return | mech. power |
|---|---|---|---|---|---|---|---|
| **PPO (domain-randomized physics)** | **0.60 ± 0.11 m/s** | 0.71 m/s | **0.11 m/s** | **0 / 20** | **12.1 m** | **29.8** | 112 W |
| PPO (nominal physics, no randomization) | 0.55 ± 0.14 m/s | 0.64 m/s | 0.09 m/s | 0 / 20 | 11.0 m | 30.8 | 105 W |
| PPO at 1.0 M steps (mid-training) | 0.42 ± 0.05 m/s | 0.71 m/s | 0.29 m/s | 0 / 20 | 8.4 m | 25.5 | 82 W |
| Random actions | −0.03 m/s | 0.71 m/s | 0.74 m/s | 0 / 20 | −0.6 m | 2.5 | 90 W |
| Stand still (zero action) | −0.00 m/s | 0.71 m/s | 0.71 m/s | 0 / 20 | −0.1 m | 13.8 | 0.2 W |

"Mech. power" is the mean of Σ|τ·q̇| over the 12 joints. The GIF episode (command 0.8 m/s, nominal
physics) averaged 0.66 m/s and covered 5.25 m in 8 s without falling.

![Learning curves](media/learning_curves.png)

Training took **42 minutes of wall-clock time on 4 CPU processes** (Apple M3, 2 torch threads) for 2.37 M
steps in total. The released policy is the 2.0 M checkpoint; the last 0.37 M steps were cut off by the
time budget before the next checkpoint was written (see below). Return and forward speed are still rising
at the end, so this is a compute-limited result, not a converged one.

**Reading the table honestly**
- The policy walks: about 12 m in 20 s, with no falls in 40 evaluation episodes (with and without
  randomization). On average it *under-tracks* the command (0.60 vs 0.71 m/s mean).
- Between 1 M and 2 M steps the policy learns to *use* the command. At 1 M it walks at roughly the
  same ~0.42 m/s whatever it is asked for (std 0.05 m/s across episodes). At 2 M its speed varies with the
  command (std 0.11 m/s) and the tracking error drops from 0.29 to 0.11 m/s.
- The fall rate does **not** separate PPO from the baselines. PD control around a crouched stance is
  passively stable, so even uniformly random joint targets never tip the Go1 over. Forward speed,
  tracking error and distance are the metrics that show the learned behaviour.


## Architecture

```mermaid
flowchart LR
    subgraph Env["Go1WalkEnv (Gymnasium)"]
        CMD["Velocity command<br/>v_x ~ U(0.3, 1.0) m/s"]
        DR["Domain randomization<br/>friction x U(0.5, 1.25)<br/>trunk mass +U(-0.5, 1.5) kg"]
        OBS["Observation (48-d)<br/>base lin/ang vel, gravity vector,<br/>joint pos/vel, previous action, command"]
        PD["PD joint controller<br/>q* = q_default + 0.3 a<br/>kp = 35, kd = 0.5, 250 Hz"]
        SIM["MuJoCo physics<br/>Menagerie Go1 model"]
        REW["Reward terms<br/>velocity tracking, upright,<br/>torque, smoothness, foot slip,<br/>air time, fall penalty"]
    end
    subgraph Agent["PPO (stable-baselines3)"]
        NORM["VecNormalize<br/>(obs + return)"]
        PI["Actor MLP 256-128 ELU<br/>Gaussian policy"]
        V["Critic MLP 256-128"]
    end
    CMD --> OBS
    DR --> SIM
    SIM --> OBS
    OBS --> NORM --> PI
    NORM --> V
    PI -- "action a in [-1,1]^12 @ 50 Hz" --> PD --> SIM
    SIM --> REW -- reward --> Agent
```

## How it works

**Robot model.** The Unitree Go1 (12 actuated joints: hip abduction, hip, knee per leg) is vendored from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) unchanged, with its BSD-3 license,
in [`src/quadruped_rl/assets/unitree_go1`](src/quadruped_rl/assets/unitree_go1). All modifications
(timestep, PD gains, solver settings) are applied in Python at load time so the asset stays pristine.

**Action space: PD position targets, not torques.** The policy outputs 12 numbers in [-1, 1] at 50 Hz.
They are turned into joint targets around a default crouched stance,
`q* = q_default + 0.3 * a`, and MuJoCo's position actuators run a PD law
`tau = 35 (q* - q) - 0.5 qdot` at 250 Hz, clipped to the Go1's real torque limits (23.7 / 35.5 Nm).
This is the standard trick in legged RL: a zero action already means "stand", so exploration starts
from a stable posture rather than from a heap on the floor.

**Observation (48-d).** Base linear velocity and angular velocity in the body frame, the gravity
vector in the body frame (a cheap, singularity-free orientation encoding), joint positions relative to
the default stance, joint velocities, the previous action, and the velocity command. Observations are
standardized online with `VecNormalize`.

**Reward.** A weighted sum of named terms (all in [`env.py`](src/quadruped_rl/env.py), each scaled by
the 0.02 s control period), modelled on ETH's `legged_gym`:

| term | weight | what it does |
|---|---|---|
| `tracking_lin_vel` | +1.5 | `exp(-‖v_xy − cmd‖² / 0.25)` — follow the commanded forward speed |
| `tracking_ang_vel` | +0.5 | `exp(-ω_z² / 0.25)` — don't spin |
| `orientation` | −5.0 | squared tilt of the gravity vector — stay upright |
| `lin_vel_z`, `ang_vel_xy` | −2.0, −0.05 | no bouncing / rolling |
| `torques` | −2e-4 | `‖τ‖²` energy proxy |
| `action_rate` | −0.01 | `‖a_t − a_{t−1}‖²` smoothness |
| `feet_slip` | −0.1 | horizontal speed of feet that are in contact |
| `feet_air_time` | +1.0 | rewards each touchdown by (air time − 0.25 s): encourages real steps instead of shuffling |
| `termination` | −1.0 | once, when the robot falls |

**Termination.** An episode ends when the trunk drops below 0.18 m or tilts more than 60°, or is
truncated after 20 s (1000 control steps). Truncation is bootstrapped by PPO, falls are not.

**Domain randomization.** Each episode samples a ground-friction scale in [0.5, 1.25] and adds
−0.5 to +1.5 kg to the trunk (nominal 5.2 kg), so the policy can't overfit one set of physics.

**Training.** PPO from stable-baselines3, 4 parallel MuJoCo processes, 4096 transitions per update,
5 epochs of minibatch 1024, `lr = 3e-4`, `γ = 0.99`, `λ = 0.95`, initial action std `e^-1`.
Everything runs on CPU with 2 PyTorch threads.

## What failed and how I fixed it

These are things that actually happened while building this project:

1. **The planned 10 M-step run didn't fit the compute.** A 300 k-step smoke run reached **6,400
   steps/s**. The main run then shared the laptop with other heavy jobs (load average > 200) and dropped to
   about 2,000 steps/s, and much lower near the end. Killing an SB3 run loses everything since the last
   checkpoint, so I added a `--max-minutes` wall-clock callback (`WallClockLimit` in
   [`train.py`](src/quadruped_rl/train.py)). It ends training gracefully and still saves the policy and
   normalizer. The main run predates that flag, so it was stopped at the time cap and I released the
   last 1 M-step checkpoint (2.0 M).
2. **A "fall rate vs random" comparison was meaningless here.** I expected random actions to make the
   robot fall. In fact they had a 0 % fall rate, because the PD stance stabilizes itself. I added a
   *stand-still* baseline and report speed, distance and tracking error, which do separate the policies.
3. **The robot first learns to stand still.** For the first ~0.2 M steps the mean forward speed is ≈ 0
   (left side of the velocity curve), while the return already climbs from about 11 to 13. Standing
   upright collects the angular-velocity tracking reward and part of the linear one, a classic local
   optimum. With a low initial action std (e^-1) and the smooth exponential tracking kernel, PPO left
   it on its own: speed rises steadily from about 0.25 M steps. I did not run the ablation that would
   show which reward term matters most for this, so I won't claim one.
4. **The default-stance unit test failed.** With the softer PD gains (kp = 35 instead of Menagerie's
   kp = 100 P-only actuators) and up to +1.5 kg of randomized trunk mass, the knees sag up to 0.21 rad
   under gravity. That is expected physics, not a bug, so the test checks for "stays up and near the
   stance" (0.3 rad tolerance) rather than exact tracking.
5. **Simulation speed.** Menagerie's Go1 uses `impratio=100` with elliptic friction cones, which is
   accurate but slow. For RL throughput the env loads the model, then sets a 4 ms timestep and
   `impratio=1` in Python. Each policy step is 5 physics steps at 250 Hz. One env runs at about 8,000
   steps/s on one core.

## What I did not get to

- **Reward-term ablation.** The code supports it (`--ablate feet_air_time feet_slip ...`), but the
  45-minute training budget went to the main run, so there are **no ablation results** here.
- Only a single seed was trained, so there are no error bars across seeds.

## Edge case: blind locomotion on rough terrain, pushes and falls

### Problem

The flat-ground policy above walks well, but only on the floor it was trained on. On stairs it
face-plants when it steps down, on slopes it stalls or tips over, and a short sideways shove of
50 N already knocks it over in about half of the trials. Real robots meet all three. The robot here stays
**blind**: the policy gets the same 48-d observation as before (no height map, no camera), so it
has to cope with terrain it cannot see, using only its body state.

### Approach

All new code is in [`rough.py`](src/quadruped_rl/rough.py) (environment),
[`recovery.py`](src/quadruped_rl/recovery.py) (get-up) and
[`eval_rough.py`](src/quadruped_rl/eval_rough.py) (evaluation, GIFs, curves).

| piece | what it does |
|---|---|
| **Terrain** | A 24 m × 6 m MuJoCo **heightfield** (5 cm cells) is regenerated every episode as one of: flat; **slopes** that go up a 2 m ramp, cross a 1 m plateau and come down again (3° → 20°); **stairs** with 5 steps up, a landing and 5 steps down (30 cm treads, 3 → 12 cm risers); or **rough** random bumps on a 10 cm grid (1 → 7 cm). The robot spawns on a 1 m flat start zone and meets the feature repeatedly as it walks. |
| **Pushes** | Every 2–4 s, a horizontal force in a random direction is applied to the trunk for 0.2 s (`xfrc_applied`). Its maximum grows with the curriculum, up to 120 N (an impulse of 24 N·s, ≈1.9 m/s of velocity change for the 12.7 kg robot). |
| **Curriculum** | Each terrain type has a level from 0 to 9, and pushes have one too. The level goes up after an episode that covers ≥ 50 % of the commanded distance without falling, and down after a fall (as in `legged_gym`). Levels live inside each env process, so this works with `SubprocVecEnv` without any communication. |
| **Domain randomization** | friction × U(0.5, 1.25), trunk mass +U(−0.5, 1.5) kg (as before), plus per-joint **motor strength** × U(0.85, 1.15) and **actuator latency** U(0, 20) ms. |
| **Actuator model** | The PD law now runs in Python at 250 Hz instead of inside MuJoCo, so it can be made less ideal: the joint target arrives after the sampled latency, the torque follows a **first-order lag** (τ = 5 ms), and a **torque–speed curve** applies: motoring torque drops linearly from the peak (23.7 / 35.5 Nm) at 15 rad/s to 0 at 30 rad/s, while braking torque is not limited. A unit test checks that with zero latency and lag and an infinite speed limit it reproduces MuJoCo's PD servo (observations agree to within 1e-2 after 25 steps). |
| **Fall recovery** | A scripted state machine: *tuck* → *roll* (two leg postures, mirrored for the side the robot lies on) → *stand* (move to the stance over 1 s) → hand back to the walking policy. The roll postures were found by a small random search over 12 fall states caused by 300–500 N pushes ([`scripts/tune_getup.py`](scripts/tune_getup.py)). |
| **Training** | PPO **fine-tuned from the released flat policy** (same network, same normalizer statistics, action noise reset to e^-1.2). Two seeds, each with 2 envs and 2 torch threads, under a wall-clock budget on a shared laptop CPU. |

![Flat policy (left) vs curriculum policy (right) on a slope, rough ground, stairs and a lateral push](media/go1_rough_compare.gif)

*Left: the original flat-ground policy. Right: the curriculum policy (seed 0). Both run the same
terrain, the same randomized physics and the same actuator model, with a 0.6 m/s command. In this
rollout the flat policy falls on the 5 cm stairs and after the 75 N push. The curriculum policy stays
up in all four scenes, but it does not climb the stairs: it stops in front of them (see results).*

### Results

Evaluation: [`results/rough_eval_flat_policy.json`](results/rough_eval_flat_policy.json),
[`results/rough_eval_curriculum_s0.json`](results/rough_eval_curriculum_s0.json),
[`results/rough_eval_curriculum_s1.json`](results/rough_eval_curriculum_s1.json).
Each cell is **50 episodes**: 50 evaluation seeds per condition, the same seeds for every policy. Each episode
is 20 s with command v_x = 0.6 m/s, uses deterministic actions, and has the randomized friction, mass,
motor strength and latency together with the actuator model. Random pushes are off for the terrain
runs. **Success** means 20 s without a fall *and* at least half the commanded distance (≥ 6 m).
"Curriculum s0 / s1" are two independent training seeds of the same recipe.

**Terrain: success rate · falls per minute · mean distance in 20 s**

| terrain | flat policy | curriculum s0 | curriculum s1 |
|---|---|---|---|
| flat | **98 %** · 0.0 · 8.4 m | 30 % · 0.0 · 4.6 m | 84 % · 0.0 · 7.6 m |
| slope 7° | 4 % · 3.4 · 4.6 m | 40 % · 1.6 · 5.4 m | **82 %** · 0.5 · 7.4 m |
| slope 11.5° | 0 % · 4.5 · 1.7 m | 72 % · 0.4 · 6.3 m | **90 %** · 0.1 · 7.1 m |
| slope 20° | 0 % · 1.9 · 1.0 m | 0 % · 0.1 · 1.2 m | 0 % · 0.1 · 1.2 m |
| stairs 5 cm | 0 % · 5.9 · 0.9 m | 6 % · **0.0** · 4.6 m | **24 %** · 1.1 · 4.2 m |
| stairs 7.5 cm | 0 % · 1.8 · 0.8 m | 0 % · **0.0** · 0.8 m | 0 % · **0.0** · 1.1 m |
| stairs 12 cm | 0 % · 0.5 · 0.8 m | 0 % · **0.0** · 0.7 m | 0 % · **0.0** · 0.8 m |
| rough 4 cm | 0 % · 3.4 · 2.7 m | **70 %** · 0.0 · 6.2 m | 18 % · 0.0 · 4.3 m |
| rough 7 cm | 0 % · 3.9 · 1.4 m | 0 % · 0.0 · 3.5 m | 0 % · 0.1 · 1.6 m |

**Push recovery: share of episodes with no fall** after a lateral push held for 0.2 s at t = 3 s, while
walking on flat ground (8 s episodes, 50 per point, half pushed to the left and half to the right).

| push force (impulse) | flat policy | curriculum s0 | curriculum s1 |
|---|---|---|---|
| 25 N (5 N·s) | 96 % | 100 % | 100 % |
| 50 N (10 N·s) | 50 % | **100 %** | 80 % |
| 75 N (15 N·s) | 26 % | **94 %** | 44 % |
| 100 N (20 N·s) | 2 % | **28 %** | 18 % |
| 125 N (25 N·s) | 0 % | 8 % | 2 % |
| 150 / 200 N | 0 % | 4 % / 0 % | 0 % |

![Push recovery vs push force](media/push_recovery.png)

**Fall recovery (scripted get-up).** A 250 N or 400 N lateral push knocks every policy over (50/50 falls
per cell). Then the get-up script runs, and afterwards the walking policy takes over again.
"Walking again" means upright at walking height and no new fall in the following 4 s
(`fall_recovery` in the same JSON files):

| push | flat policy | curriculum s0 | curriculum s1 | mean get-up time |
|---|---|---|---|---|
| 250 N | 72 % | 76 % | 98 % | 3.5–4.0 s |
| 400 N | 80 % | 88 % | 86 % | 3.7–4.1 s |

![Scripted get-up after a 400 N push](media/go1_getup.gif)

The random search that set the roll postures needed 8 trials to get up from all 12 training fall
states. On 36 held-out fall states it succeeded in 94 %, against 11 % for my hand-written first guess
([`results/getup_tuning.json`](results/getup_tuning.json)).

**Actuator model, sim-to-sim gap** ([`results/actuator_gap.json`](results/actuator_gap.json), flat ground, 30
episodes each): the flat policy covers 8.9 m with the ideal MuJoCo PD servo, 8.7 m with the actuator
model, and 8.6 m with 40 ms latency. It never falls. So my actuator model is mild: on flat ground it
barely hurts a policy that never saw it. A model fit to real motor data would very likely be harsher.

**Curriculum training** (2 seeds × 14.0 M steps, 128 min wall clock each, both running at once on the
shared CPU at ~1,800 steps/s per run):

![Curriculum levels during training](media/rough_curriculum.png)

### Reading the results honestly

- **Big wins: falls, slopes, rough ground and pushes.** Averaged over the 8 non-flat terrains, the flat policy
  falls in 65 % of episodes, curriculum s0 in 8 % and s1 in 8 %. On 7–11.5° slopes and on 4 cm rough
  ground, success goes from 0–4 % to 40–90 %. The 50 % push-survival point moves from about 50 N to
  about 90 N (s0) or 70 N (s1).
- **Stairs are not solved.** The curriculum policies almost never *fall* on stairs any more. Instead
  they learned to stop in front of steps of 7.5 cm or more, which costs little reward (still
  upright, still collecting the orientation and angular-velocity terms). A blind policy has no way
  to see a step coming. Beating this probably needs a height scan in the observation, a stronger
  forward-progress term, or far more than 14 M steps. 20° slopes and 7 cm rough ground stay out of reach too.
- **It costs speed on flat ground.** The curriculum policies walk more cautiously: 4.6 m (s0) and 7.6 m (s1) per
  20 s on flat ground, against 8.4 m for the flat policy. That is why s0's "success" on flat ground is only 30 %.
  It never falls there, but it covers less than 6 m.
- **The seeds differ a lot.** s0 is better on rough ground and pushes, s1 on slopes and flat speed. With
  two seeds I can say the *direction* of every effect above holds for both, but not how big it is.
- **The curriculum plateaued early.** The mean terrain level reached about 2.5–3 of 9 after about 2 M steps and
  then hovered there (figure above). The push level kept rising to about 6 (≈ 80 N). More steps would
  probably help pushes more than terrain.
- **Fall recovery works in about 3 out of 4 to 9 out of 10 cases** and does not depend much on the walking policy. It
  is a scripted controller, not a learned one, and it takes about 4 s.

### What failed and how I fixed it (rough terrain)

1. **False "falls" on stairs.** My first termination check measured trunk height against the
   *highest* ground under the trunk footprint. Walking down a 3 cm staircase with the nose tilted
   down then counted as a fall (height 0.17–0.19 m < 0.18 m). This is part of why the first training
   attempt sat at stairs level 0 with about 50 % falls. I switched to the *mean* ground height under
   front hips, centre and rear hips, with a 0.15 m threshold. Rendering the remaining falls showed real
   face-plants, so I restarted training from the flat policy with the fixed check (the first 15 min
   of training were discarded).
2. **The get-up script initially worked 0 % of the time.** My hand-designed roll (abduct the legs on the lower side)
   rolled the robot onto its *back*. Logging the gravity vector after strong pushes showed that most
   falls end on the back anyway, and there my tuck–roll posture formed a stable "turtle". The hip
   joint can turn to 4.5 rad, so I let a random search choose the roll postures. It found hip angles
   near π that swing the legs over the trunk to lever it around.
3. **A heightfield on top of the floor plane.** Both surfaces at z = 0 created duplicate contacts. The
   heightfield now sits 5 mm above the plane, which only catches a robot that leaves the 24 × 6 m
   terrain.
4. **Rendering an updated heightfield.** Changing `hfield_data` changes the physics immediately, but the
   renderer kept the old mesh until I called `mjr_uploadHField` after every terrain change.
5. **Compute.** Two seeds ran in parallel (2 envs each) instead of one 4-env run, to get a second
   seed for the same CPU cost. Throughput was about 1,800 steps/s per run while other jobs shared the
   machine. The `--max-minutes` budget from the flat project ended both runs cleanly at 128 minutes.

### Reproduce

```bash
# fine-tune the flat policy on rough terrain with pushes + curriculum (2 seeds, 2 envs each)
OMP_NUM_THREADS=2 python -m quadruped_rl.train --env rough --init-from models/go1_ppo \
    --n-envs 2 --n-steps 2048 --seed 0 --timesteps 30000000 --max-minutes 128 --out runs/rough_s0
# evaluate (terrain suite, push sweep, fall recovery; 50 seeds per condition)
python -m quadruped_rl.eval_rough --policy flat_policy=models/go1_ppo --out results/rough_eval_flat_policy.json
python -m quadruped_rl.eval_rough --policy curriculum_s0=models/go1_rough_s0 --out results/rough_eval_curriculum_s0.json
# GIF, push plot, actuator gap, get-up tuning
python -m quadruped_rl.eval_rough --policy "flat policy=models/go1_ppo" \
    --policy "curriculum policy=models/go1_rough_s0" --gif media/go1_rough_compare.gif
python scripts/plot_push_recovery.py results/rough_eval_*.json --out media/push_recovery.png
python scripts/actuator_gap.py flat=models/go1_ppo curriculum_s0=models/go1_rough_s0 --seeds 30
python scripts/tune_getup.py --trials 200 --falls 12
```


## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                   # 35 tests, ~20 s

# train (4 envs, 2 torch threads); stop gracefully after 40 min
OMP_NUM_THREADS=2 python -m quadruped_rl.train --timesteps 10000000 --max-minutes 40 --out runs/main

# evaluate the released policy over 20 episodes, compare with baselines, render a GIF
python -m quadruped_rl.evaluate --run models/go1_ppo --episodes 20 --baselines --gif media/go1_walk.gif

# learning curves from the Monitor logs
python -m quadruped_rl.evaluate --run runs/main --plot-only --plot media/learning_curves.png

# ablation example: train without the air-time and foot-slip terms
python -m quadruped_rl.train --timesteps 2000000 --ablate feet_air_time feet_slip --out runs/no_feet
```

On Linux without a display, set `MUJOCO_GL=egl` for rendering (CI does this).

## Repository layout

```
src/quadruped_rl/
  env.py          Go1WalkEnv: observation, PD control, reward terms, termination, domain randomization
  train.py        PPO training (SB3), checkpoints, wall-clock budget, reward ablation flags
  evaluate.py     evaluation metrics, random / stand-still baselines, learning curves, GIF rendering
  rough.py        Go1RoughEnv: heightfield terrains, pushes, curriculum, DR, actuator model
  recovery.py     scripted get-up controller (tuck -> roll -> stand)
  eval_rough.py   terrain suite, push sweep, fall-recovery eval, comparison GIFs, curriculum plot
  assets/unitree_go1/   Menagerie Go1 model (BSD-3, unmodified)
models/go1_ppo/   released policy (2.0 M steps) + observation normalizer (~1 MB)
models/go1_rough_s{0,1}/  rough-terrain curriculum policies (2 seeds, 14 M fine-tuning steps each)
results/          evaluation JSON files behind every number above
scripts/          checkpoint sweep, get-up tuning, actuator-gap eval, push-recovery plot
tests/            pytest suite (Gymnasium API check, determinism, termination, DR, PPO smoke test)
```

## Next steps

- Train longer (the curves have not plateaued) and over several seeds, then run the reward ablation.
- Add a full command space (v_y, yaw rate) and a curriculum over the command range to fix the
  under-tracking at high speeds.
- Bridge sim-to-real: drop the privileged base linear velocity from the observation (or estimate it)
  and add sensor noise. Latency, motor strength and pushes are done (rough-terrain section). A learned
  actuator net needs real motor logs.
- Stairs: add a height scan (or a terrain-estimating history encoder) so the policy can see steps
  instead of stopping in front of them. Also learn the get-up instead of scripting it.
- Port the environment to MJX/JAX to train thousands of envs in parallel on a GPU.

## Credits

- Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_go1`
  (BSD-3-Clause, © Unitree Robotics / Google DeepMind), vendored at commit `79a68d4`.
- Reward design inspired by Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep
  RL* (CoRL 2021, `legged_gym`).
- PPO from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

Code: MIT license (see [LICENSE](LICENSE)).

