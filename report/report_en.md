# Walking to a named target on the Unitree G1
Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract
Can a single velocity-conditioned gait carry a simulated humanoid through a turn, an approach and a stop? I coupled a PPO walking policy to a navigator that knows the target position. Across three seeded MuJoCo scenes the G1 stopped upright at 0.39, 0.41 and 0.54 m from its target. The final policy walked at 0.52 m/s under a straight-ahead command of 0.60 m/s. The distinction matters: straight-line tracking tests the gait, while navigation also tests the coordinate transformations and the transition back to standing. [1, 2]

![Orange cylinder rollout](../media/seed0_go-to-the-orange-cylinder.gif)
Figure 1. Frames from the orange-cylinder episode in simulation. Each frame pairs an external view with the robot's eye view. The ego image was recorded for inspection.

## From an instruction to joint targets
A keyword rule selects among the three object labels in a seeded scene. The navigator reads the object's simulated coordinates and the robot's odometry, turns toward the object and issues a velocity command in the heading frame. It requests a stop inside a planar radius of 0.55 m. Target selection runs once. The walking policy responds every 20 ms, including during turns and stopping. An Eagle visual encoder processed the initial image for logging. Its embedding played no role in target selection or control. [1, 5]

The policy maps a 103-dimensional observation, including proprioception, the velocity command and the preceding action, to 29 joint position targets for PD control. The simulator integrates ten physics steps per policy update. Training followed the MuJoCo Playground G1 Joystick task with Brax PPO, starting from scratch and reaching 154.8 million environment steps. The contribution is the integration and evaluation of these components. The robot model, locomotion recipe and optimizer are upstream resources. [3, 4]

<!-- page -->

## Testing walking outside the training loop
I evaluated 16 checkpoints on CPU by stepping physics directly. Automatic resets in the training wrapper could return a fallen robot to its starting pose during an evaluation. A raw five-second rollout retains the fall and makes torso height interpretable alongside forward speed. At 41.3 million steps the policy first walked without falling in this sweep, averaging 0.32 m/s with a minimum torso height of 0.73 m. The final checkpoint covered 2.59 m with a minimum height of 0.74 m. The fastest swept checkpoint reached 0.58 m/s at 144.5 million steps. Training step alone therefore did not rank forward speed. [2]

## Navigation under closed-loop control
Each instruction named one color and shape. I replayed the three seeded scenes with the same final policy and measured horizontal distance to the target and torso height after stopping. All three runs remained upright. The narrowest margin to the stopping threshold was 0.01 m, in the purple-cylinder scene. [1]

| Seed and object | Final distance | Final torso height |
|---|---|---|
| 0 · orange cylinder | 0.39 m | 0.75 m |
| 1 · red cube | 0.41 m | 0.76 m |
| 2 · purple cylinder | 0.54 m | 0.75 m |

## Deployment errors exposed by turning
Two implementation details mattered outside the training wrapper. The standalone runner had to apply the observation normalizer saved with the policy. It also had to project gravity into the robot frame consistently as heading changed. A straight walk can conceal a frame error that appears during rotation. The engineering log describes both fixes. Their individual contributions were not measured in controlled ablations. [3]

The measured scope is flat terrain, static objects and simulator-provided positions, with one run per scene. A perceptual navigation test would require estimating the target from sensors and evaluating on additional scenes. The published evidence includes the CPU outputs and synchronized views. Training code and checkpoints are available for research consideration by request. [1–3]

<!-- page -->

## References and experimental records

1. [Lee, J. H. CPU navigation replay. Episode-level positions, torso heights and fall flags.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/demo_rerun_cpu/episodes.json)

2. [Lee, J. H. CPU evaluation of sixteen walking checkpoints.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/walk_sweep_cpu/walk_sweep.json)

3. [Lee, J. H. Navigation pipeline, locomotion evaluation and debugging log.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/report/archive/report.md)

4. [Zakka, K. et al. MuJoCo Playground. G1 Joystick environment and training recipe, 2025.](https://github.com/google-deepmind/mujoco_playground)

5. [Lee, J. H. Audit of the target-selection and control inputs.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/docs/claims.md)
