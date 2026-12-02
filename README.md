# quadruped-rl

**A Unitree Go1 quadruped that teaches itself to walk with reinforcement learning (PPO) in MuJoCo, trained from scratch on a laptop CPU in about half an hour.**

![Go1 walking with the trained PPO policy](media/go1_walk.gif)

<!--RESULTS-->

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

<!--DETAILS-->
