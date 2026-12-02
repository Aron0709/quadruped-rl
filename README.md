# quadruped-rl

**A Unitree Go1 quadruped that teaches itself to walk with reinforcement learning (PPO) in MuJoCo, trained from scratch on a laptop CPU in about half an hour.**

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

## How to run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                   # 15 tests, ~20 s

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
  assets/unitree_go1/   Menagerie Go1 model (BSD-3, unmodified)
models/go1_ppo/   released policy (2.0 M steps) + observation normalizer (~1 MB)
results/          evaluation JSON files behind every number above
scripts/          checkpoint-sweep evaluation
tests/            pytest suite (Gymnasium API check, determinism, termination, DR, PPO smoke test)
```

## Next steps

- Train longer (the curves have not plateaued) and over several seeds, then run the reward ablation.
- Add a full command space (v_y, yaw rate) and a curriculum over the command range to fix the
  under-tracking at high speeds.
- Bridge sim-to-real: drop the privileged base linear velocity from the observation (or estimate it),
  add sensor noise, actuator latency, motor-strength randomization and push perturbations.
- Rough terrain (heightfield) with a terrain curriculum.
- Port the environment to MJX/JAX to train thousands of envs in parallel on a GPU.

## Credits

- Robot model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_go1`
  (BSD-3-Clause, © Unitree Robotics / Google DeepMind), vendored at commit `79a68d4`.
- Reward design inspired by Rudin et al., *Learning to Walk in Minutes Using Massively Parallel Deep
  RL* (CoRL 2021, `legged_gym`).
- PPO from [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

Code: MIT license (see [LICENSE](LICENSE)).

