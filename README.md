# quadruped-rl

**A Unitree Go1 quadruped that teaches itself to walk with reinforcement learning (PPO) in MuJoCo, trained from scratch on a laptop CPU in about half an hour.**
It was then fine-tuned, still blind, for **slopes, rough ground, stairs and pushes**, with a terrain curriculum, an actuator
model and a scripted get-up ([jump to the rough-terrain section](#edge-case-blind-locomotion-on-rough-terrain-pushes-and-falls)).
Round 2 adds a **height scan** (7.5 cm stairs: 0 % → 60–70 % climbed; 10 cm still unsolved), a **learned
actuator network** and a live viewer ([jump to round 2](#round-2-a-height-scan-for-stairs-a-learned-actuator-net-a-live-viewer)).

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


## Round 2: a height scan for stairs, a learned actuator net, a live viewer

![Blind round-1 policy vs perceptive round-2 policy on 7.5 cm stairs](media/go1_stairs_compare.gif)

*Left: the blind curriculum policy s0 stops in front of 7.5 cm steps. Right: the perceptive policy
climbs them. One episode (seed 50000, 12 s), picked as one where the perceptive policy climbs. Over
20 seeds it climbs in 60 % of episodes, see the table below.*

### Perceptive policy

[`Go1PerceptiveEnv`](src/quadruped_rl/perceptive.py) appends a **13 × 7 height scan** (0.4 m behind
to 0.8 m ahead of the trunk, ±0.3 m sideways, 10 cm spacing, rotated with the heading, ±2 cm noise per point
plus ±2 cm bias per episode) to the 48-d blind observation, so 139 inputs in total. The blind policy s1 is
expanded into a perceptive one: the scan inputs get zero weights, so at the start it acts exactly like
the blind policy (unit-tested). Then it is fine-tuned on a stair-heavy curriculum. The other changes:
a linear forward-progress reward, a swing-foot clearance reward, action scale 0.45 instead of 0.3, and
terrain levels that also go *down* when the robot covers less than 25 % of the goal distance, so stopping
in front of the stairs no longer keeps a level.

Training lineage (all fine-tunes, each from the previous one):

| run | steps | change |
|---|---|---|
| s2 | 1.0 M | expanded from blind s1, pushes up to 120 N |
| s2b | 2.0 M | pushes capped at 80 N (the push level was holding the terrain levels down) |
| s2c | 3.4 M | + feet-clearance reward |
| r2 | 2.0 M | + **leg-collision penalty**, 65 % stairs, start at level 3 |
| r3 (released, `models/go1_perceptive`) | 1.5 M | + 35 % of stair episodes at 6.6–10.2 cm off-curriculum, stair pushes × 0.25 |

**Stairs at fixed step heights** (5 steps up, 1 m landing, 5 steps down, 0.6 m/s command, same
seeds 50000+ for every policy). *Climbed* = the trunk reached the top landing; *success* = 20 s
without a fall and ≥ 6 m, which means up *and* down the whole flight. Sources:
[`results/stairs_eval_s2c.json`](results/stairs_eval_s2c.json) (30 seeds),
[`results/stairs_eval_perceptive.json`](results/stairs_eval_perceptive.json) (20 seeds),
[`results/stairs_eval_r2_2M_r3_1M.json`](results/stairs_eval_r2_2M_r3_1M.json) (20 seeds).

| step height | blind s0 (round 1) climbed · success · falls | perceptive s2c | perceptive r2 @ 2 M | **perceptive r3 @ 1.5 M (released)** |
|---|---|---|---|---|
| 5 cm | 97 % · 13 % · 3 % | 87 % · 57 % · 17 % | 80 % · 45 % · 45 % | **100 % · 75 % · 10 %** |
| 7.5 cm | **0 %** · 0 % · 0 % (stops at 0.9 m) | 70 % · 30 % · 20 % | 40 % · 10 % · 60 % | **60 % · 20 % · 30 %** |
| 10 cm | 0 % · 0 % · 0 % | 0 % · 0 % · 13 % | 0 % · 0 % · 100 % | 0 % · 0 % · 15 % |
| 12.5 cm | 0 % · 0 % · 0 % | 0 % · 0 % · 33 % | 0 % · 0 % · 95 % | 0 % · 0 % · 40 % |

**Flat-ground speed** (20 episodes per command, mean forward speed over the last 8 s of 10 s):
[`results/flat_speed_flat_policy.json`](results/flat_speed_flat_policy.json),
[`results/blind_eval_stairs10_speed.json`](results/blind_eval_stairs10_speed.json),
[`results/flat_speed_perceptive.json`](results/flat_speed_perceptive.json).

| command | flat policy (round 0) | blind curriculum s0 (round 1) | **perceptive r3 (round 2)** |
|---|---|---|---|
| 0.4 m/s | 0.36 m/s | 0.31 m/s | **0.46 m/s** |
| 0.6 m/s | 0.48 m/s | 0.43 m/s | **0.50 m/s** |
| 0.8 m/s | 0.56 m/s | 0.53 m/s | **0.55 m/s** |
| 1.0 m/s | 0.60 m/s (1 fall) | 0.55 m/s | **0.60 m/s** |

### Reading the round-2 results honestly

- **7.5 cm stairs: from 0 % to 60–70 % climbed.** The blind policy never gets past the first 7.5 cm
  step in 30 tries. The perceptive policies climb the full flight in 60 % (r3, 20 seeds) to 70 % (s2c,
  30 seeds) of episodes. Only 20–30 % also get *down* again and finish the 20 s, and 20–30 % fall.
  So 7.5 cm is **partly** solved, not reliably.
- **10 cm and 12.5 cm stairs are still not solved:** 0 % climbed for every policy.
- **My round-2 changes did not measurably beat s2c at 7.5 cm.** r3 is better on 5 cm stairs (75 % vs
  57 % success, 10 % vs 17 % falls), but at 7.5 cm the 60 % vs 70 % difference is within the noise of 20–30
  episodes. Most of the 7.5 cm gain comes from the height scan plus the s2–s2c fine-tune.
- **Compute was the limit.** r3 was stopped after 1.5 M of the planned steps when the machine was needed
  for another project, and while it ran it shared the 8 cores with other jobs (≈ 400–1,000 steps/s).
- **"Slower on flat" is fixed relative to round 1, but under-tracking remains.** The perceptive policy
  is 0.02–0.15 m/s faster than the blind curriculum policy at every command and matches the flat-only
  policy (0.46 / 0.50 / 0.55 / 0.60 vs 0.36 / 0.48 / 0.56 / 0.60 m/s), with no falls in 80 episodes. All three
  policies still saturate around 0.6 m/s when asked for 0.8–1.0 m/s.

### What failed and how I fixed it (round 2)

1. **The perceptive policy still stopped at the stairs.** At 7.5 cm the s2b policy (2 M steps) reached
   1.09 m on average (the first riser is at 1.0 m) with 0 % success, like the blind one
   ([`results/perceptive_s2b_2M_eval.json`](results/perceptive_s2b_2M_eval.json), 50 seeds). Two fixes made "go" cheaper than "stop":
   a forward-progress reward that is linear in speed, and demoting the terrain level when the robot
   covers < 25 % of the goal. With the feet-clearance reward (s2c), 7.5 cm went from 0 % to 70 % climbed.
2. **Knees dragging on the step edges.** Logging contacts on 6.5–7.5 cm stairs showed the rear **thigh
   and knee capsules touching the ground**, and the robot got stuck with its front feet on step 3 and its
   rear feet on step 1. Even on flat ground every policy (including the round-1 flat one) walks so
   crouched that the rear knees touch the ground about once per control step. I added a collision
   penalty (−1 per thigh/knee contact, like `legged_gym`). My first version also counted the lower calf
   capsule, which ends right at the foot sphere and touches in a normal stance, so standing was
   penalised. I caught that with a unit test (2 "collisions" at the reset pose) and excluded that capsule.
3. **The collision penalty first made things worse.** r2 knocked the stair level down from ≈ 6 cm to
   ≈ 4 cm with 25–30 % falls on stairs. Instead of stopping at 7.5 cm the policy now *tried* and fell
   (r2 @ 2 M: 60 % falls at 7.5 cm, 100 % at 10 cm). The curriculum then kept it on easy steps.
   In r3 I let 35 % of stair episodes use 6.6–10.2 cm steps regardless of the level (they don't change
   the level) and cut stair pushes to 25 %. Falls at 7.5 cm went back down to 30 % and 5 cm improved, but
   1.5 M steps were not enough for 10 cm.
4. **A 12.5 cm step was not reachable in evaluation** because `terrain_params` clipped difficulty to 1
   (12 cm). Evaluation can now extrapolate up to difficulty 2.

### Learned actuator network

There are no real Go1 motor logs here, so I followed the *recipe* of Hwangbo et al. (2019) against a
stand-in "real" motor: [`NonIdealActuator`](src/quadruped_rl/actuator_net.py) is the training-time
actuator model plus a fixed 12 ms command latency, Coulomb + viscous joint friction and a soft
(tanh) torque saturation. I logged 40,000 control steps (2.4 M per-joint samples at 250 Hz) of the blind
curriculum policy s1 with action noise on random terrains, and fitted a 2 × 32 softsign MLP that maps
the last 6 position errors and joint velocities (24 ms of history) of one joint to its torque.
The net is evaluated in NumPy inside the simulator (`ActuatorConfig.mode = "net"`).

**Fit** ([`results/actuator_net_fit.json`](results/actuator_net_fit.json), 240,000 held-out samples):
torque RMSE **0.39 N·m**, R² = **0.996** (torque std 6.1 N·m). The ideal PD law that the
policies were trained with has an RMSE of 4.06 N·m against the same data. So the "real" motor is far
from the training model, and the net captures it about 10× better.

**Does it change sim-to-sim transfer?** 30 episodes per cell, 0.6 m/s command, success / mean distance
(falls in brackets). The "non-ideal" columns are the stand-in for the real robot.
Sources: [`results/actuator_net_eval_blind.json`](results/actuator_net_eval_blind.json),
[`results/actuator_net_eval_netft.json`](results/actuator_net_eval_netft.json).

| terrain | s1, train model | s1, non-ideal | s1, net | **s1 + net fine-tune**, train model | **s1 + net fine-tune, non-ideal** | s1 + net fine-tune, net |
|---|---|---|---|---|---|---|
| flat | 83 % · 7.4 m | 30 % · 4.4 m | 27 % · 4.5 m | 100 % · 9.0 m | **77 % · 7.1 m** | 80 % · 7.1 m |
| slope 11.5° | 90 % · 7.0 m (3 %) | 17 % · 4.7 m (10 %) | 10 % · 4.5 m (10 %) | 60 % · 5.9 m (33 %) | **37 % · 5.0 m (40 %)** | 30 % · 4.8 m (33 %) |
| stairs 5.25 cm | 17 % · 3.7 m (33 %) | 0 % · 1.7 m (17 %) | 0 % · 1.5 m (10 %) | 40 % · 5.6 m (10 %) | **17 % · 4.3 m (7 %)** | 10 % · 4.0 m (7 %) |
| stairs 7.5 cm | 0 % · 1.1 m | 0 % · 1.1 m | 0 % · 1.0 m | 0 % · 1.1 m (33 %) | 0 % · 1.1 m (17 %) | 0 % · 1.1 m (7 %) |
| rough 4 cm | 20 % · 4.2 m | 0 % · 2.8 m | 0 % · 2.6 m | 57 % · 5.9 m | **23 % · 5.1 m** | 27 % · 4.9 m |

- **Evaluating with the net predicts the transfer gap.** The policy trained on the simple model loses
  most of its performance on the non-ideal motor (flat success 83 % → 30 %), and the net reproduces
  that drop within a few points on every terrain (27 %, 10 %, 0 %, 0 %). The old first-order model
  ([`results/actuator_gap.json`](results/actuator_gap.json)) had hidden this gap completely.
- **Training with the net closes much of it.** Fine-tuning s1 for 2.2 M steps (55 min, 3 envs) with
  the net in the loop raises success *on the non-ideal motor* from 30 → 77 % on flat ground,
  17 → 37 % on the slope, 0 → 17 % on 5 cm stairs and 0 → 23 % on rough ground.
- **Caveats.** (1) There is no control run: the fine-tune also got 2.2 M more steps of the rough
  curriculum, so part of the gain may just be extra training (it also improved the policy on the
  training model, e.g. rough 20 → 57 %). (2) Slope performance on the training model got *worse*
  (90 → 60 %, falls 3 → 33 %). (3) The "real" motor is itself a model I wrote, so this shows the
  pipeline works, not that it transfers to a physical Go1. With real motor logs only
  `collect()` would change.

### Reproduce (round 2)

```bash
# perceptive fine-tunes (each from the previous run; see models/go1_perceptive/config.json)
OMP_NUM_THREADS=2 python -m quadruped_rl.train --env perceptive --init-from runs/perceptive_s2c \
    --start-level 3 --terrain-probs 0.1 0.1 0.65 0.15 --n-envs 4 --max-minutes 130 --out runs/perceptive_r2
OMP_NUM_THREADS=2 python -m quadruped_rl.train --env perceptive --init-from runs/perceptive_r2_ck2000000 \
    --start-level 2 --terrain-probs 0.1 0.1 0.65 0.15 --hard-stairs-prob 0.35 --stairs-push-scale 0.25 \
    --n-envs 4 --max-minutes 95 --out runs/perceptive_r3
# stairs at 5 / 7.5 / 10 / 12.5 cm and flat speed
python -m quadruped_rl.eval_rough --policy blind_s0=models/go1_rough_s0 \
    --policy perceptive=models/go1_perceptive --seeds 30 --parts stairs speed --out results/stairs.json
python -m quadruped_rl.eval_rough --policy "blind (round 1)=models/go1_rough_s0" \
    --policy "perceptive (round 2)=models/go1_perceptive" --gif media/go1_stairs_compare.gif \
    --stairs-gif --gif-seed 50000
# actuator net: fit, fine-tune a blind policy with it, evaluate under all three motor models
python -m quadruped_rl.actuator_net --policy models/go1_rough_s1 --out models/actuator_net.npz
OMP_NUM_THREADS=2 python -m quadruped_rl.train --env rough --init-from models/go1_rough_s1 \
    --actuator-mode net --start-level 3 --n-envs 3 --max-minutes 55 --out runs/actnet_ft
python scripts/actuator_net_eval.py blind_s1_netft=runs/actnet_ft --seeds 30 \
    --out results/actuator_net_eval_netft.json
```


## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                   # 56 tests, ~25 s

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

### Live viewer

`scripts/view.py` opens the interactive MuJoCo viewer (`mujoco.viewer.launch_passive`), loads a
trained policy and cycles through flat ground, a slope, stairs and rough terrain, one episode
each. The camera follows the trunk. The heightfield is rewritten in place on every reset, so the
script calls `viewer.update_hfield(...)` after each reset to re-upload it.

```bash
# macOS: the passive viewer needs mjpython (installed with the mujoco wheel)
mjpython scripts/view.py --policy models/go1_perceptive
mjpython scripts/view.py --policy models/go1_rough_s0 --terrains stairs --step-height 0.075
# Linux / Windows
python scripts/view.py --policy models/go1_perceptive --terrains flat stairs --command 0.8
```

## Repository layout

```
src/quadruped_rl/
  env.py          Go1WalkEnv: observation, PD control, reward terms, termination, domain randomization
  train.py        PPO training (SB3), checkpoints, wall-clock budget, reward ablation flags
  evaluate.py     evaluation metrics, random / stand-still baselines, learning curves, GIF rendering
  rough.py        Go1RoughEnv: heightfield terrains, pushes, curriculum, DR, actuator model
  recovery.py     scripted get-up controller (tuck -> roll -> stand)
  eval_rough.py   terrain suite, fixed-height stairs eval, speed sweep, push sweep, fall-recovery
                  eval, comparison GIFs, curriculum plot
  perceptive.py   Go1PerceptiveEnv: height scan, progress / clearance / collision rewards
  actuator_net.py non-ideal motor model + learned actuator MLP (Hwangbo et al. 2019 style)
  assets/unitree_go1/   Menagerie Go1 model (BSD-3, unmodified)
models/go1_ppo/   released policy (2.0 M steps) + observation normalizer (~1 MB)
models/go1_rough_s{0,1}/  rough-terrain curriculum policies (2 seeds, 14 M fine-tuning steps each)
models/go1_perceptive/    round-2 perceptive (height-scan) policy, r3 @ 1.5 M steps
results/          evaluation JSON files behind every number above
models/actuator_net.npz   learned actuator network (2 x 32 softsign MLP, NumPy weights)
scripts/          checkpoint sweep, get-up tuning, actuator-gap / actuator-net eval, push-recovery
                  plot, README tables, live viewer (view.py)
tests/            pytest suite (Gymnasium API check, determinism, termination, DR, PPO smoke test)
```

## Next steps

- Train longer (the curves have not plateaued) and over several seeds, then run the reward ablation.
- Add a full command space (v_y, yaw rate) and a curriculum over the command range to fix the
  under-tracking at high speeds.
- Bridge sim-to-real: drop the privileged base linear velocity from the observation (or estimate it)
  and add sensor noise. Latency, motor strength and pushes are done (rough-terrain section). The
  actuator-net pipeline is done (round 2) but fitted to a simulated "real" motor; it needs real motor logs.
- Stairs: the height scan gets 7.5 cm stairs to 60–70 % climbed, but 10 cm needs far more training
  (r3 was stopped at 1.5 M steps), probably a less crouched gait, and a lower fall rate on the way down.
  Also learn the get-up instead of scripting it.
- Port the environment to MJX/JAX to train thousands of envs in parallel on a GPU.

## Credits

- Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_go1`
  (BSD-3-Clause, © Unitree Robotics / Google DeepMind), vendored at commit `79a68d4`.
- Reward design inspired by Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep
  RL* (CoRL 2021, `legged_gym`).
- PPO from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

Code: MIT license (see [LICENSE](LICENSE)).

