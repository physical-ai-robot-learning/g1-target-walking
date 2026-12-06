# From Velocity Tracking to Upright Arrival: Evaluating a Hierarchical Controller for the Unitree G1

Jeong Hwan Lee · Technical report · 6 December 2026

## Abstract

A gait can acquire positive forward velocity during a fall. I trained a simulated Unitree G1 with MuJoCo Playground’s velocity-conditioned PPO recipe and evaluated sixteen saved policies in raw physics with automatic reset removed. A falling checkpoint averaged 0.412 m/s, faster than the first upright walker at 0.323 m/s. I built a turn-and-approach navigator, reconstructed the training observation in its navigation scene, and identified two inference discrepancies involving normalization and the pelvis-IMU gravity frame. With the final policy, three seeded CPU replays stopped upright 0.39, 0.41 and 0.54 m from their targets within a 0.55 m radius. The navigator used simulator coordinates. These tests distinguish the ability to track and turn from the separate ability to identify a target visually.

**Keywords.** Humanoid locomotion · closed-loop control · proprioception · reinforcement learning

## Introduction

How can a locomotion policy trained to follow a velocity command be evaluated once another controller starts choosing those commands? In straight walking the target speed is known in advance. In navigation the policy changes its own future inputs through its effects on position and heading. A modest sideways drift changes the bearing seen at the next step. A frame error that is invisible at spawn can become decisive during a turn. Evaluating these two settings separately makes the source of failure more identifiable.

![A simulated approach to the orange cylinder](figures/observations.jpg)

**Figure 1.** A simulated approach to the orange cylinder. The external and torso-camera views document the same seeded scene. The walking controller receives proprioception and target velocity. [1, 2]

My contribution is the coupling and the test that exposed its failure (Fig. 1). I used the published G1 joystick training recipe, wrote the geometric navigator and its policy interface, and compared the deployed observations against the training sensors when the robot fell on turns. I then reran the saved checkpoints with a fixed command in raw physics and evaluated the final controller in three scenes. Those comparisons isolate straight-walking behavior from the use of a known goal in a closed loop. [3, 4, 5, 1]

## Architecture and information available to the controller

The G1 model comes from MuJoCo Menagerie through the G1 Joystick environment in MuJoCo Playground. Proximal Policy Optimization (PPO) supplies the training objective. We adopt the published simulator recipe and study the integration of a trained gait with a navigator. The locomotion actor is evaluated from proprioception and command. A privileged critic can exploit additional simulator state during training without making that state available to the deployed actor. [6, 3, 7, 4]

**Table I. Decision signals by subsystem.** Signal flow in the recorded demonstrations. The distinction between displayed, logged and decision-making signals determines which abilities an arrival can exercise. [2, 4]

| Component | Inputs | Output and cadence |
| --- | --- | --- |
| Target selector | Instruction and scene labels | Object identity once per episode |
| Navigator | Known target position and base pose | Heading-frame velocity every 20 ms |
| Locomotion actor | Normalized 103-dimensional observation | 29 joint actions every 20 ms |
| PD and physics | Position targets and robot state | Ten integration steps per action |
| Eagle encoder | Initial torso-camera image | Recorded embedding, once per episode |

Rudin et al. showed that massively parallel simulation can train locomotion policies rapidly for the quadrupedal ANYmal. A large experience count therefore describes how a policy was trained, but provides little evidence about its behavior after deployment into a new control loop. We treat training throughput, raw upright walking and controlled arrival as separate measurements for the G1. [8]

A seed defines a six-metre square arena, the spawn pose and three non-overlapping colored objects in front of the robot. The selector lowercases the instruction and counts overlap with object-label words. Label order resolves ties. The three instructions used here each specify a unique color and shape. The selected object's world position is read from the scene. The initial image also produces a 286-by-2048 Eagle embedding whose shape and norm are logged (Table I). Fig. 2 traces the resulting separation between control and the image log. [2, 4]

![Control and observation paths in the simulated navigation episodes](figures/controller.png)

**Figure 2.** Control and observation paths in the simulated navigation episodes. A keyword rule supplies a known target. The learned gait (shaded in ochre) receives the command and proprioception at 50 Hz. The image branch writes a record once at the start. [2, 4]

This decomposition permits a clean question about control under a supplied goal. A navigation trajectory cannot distinguish a robust visual representation from a poor one when the representation never enters a decision. Conversely, changing the wording while preserving the selected label cannot explain a fall during turning. Target selection would require its own intervention, such as replacing scene coordinates with independently measured locations and scoring identification separately from locomotion.

## Training and reconstructing the policy observation

The actor has hidden widths 512, 256 and 128. Its 58 outputs parameterize 29 action means and scales. The value network has the same hidden widths, a 216-dimensional privileged input and a scalar output. Each action specifies an offset from the environment's default joint configuration. The PD target equals the default angle plus half the action. Physics integrates at 500 Hz while the network updates at 50 Hz. The actor input can be reconstructed from five groups (Table II). [4, 3]

**Table II. Locomotion inputs.** Composition of the deployed actor input. The actor also requires the running observation statistics saved with its parameters. [4]

| Group | Components | Interpretation |
| --- | --- | --- |
| Local linear velocity, gyro, gravity | 9 | Three vectors with training sensor conventions |
| Velocity command | 3 | Forward, lateral and yaw command |
| Joint position offsets and velocities | 58 | Twenty-nine features per quantity |
| Previous action | 29 | Previous policy update, held across substeps |
| Gait phase | 2 | Periodic sine and cosine features |

The final training record uses 8,192 parallel environments with domain randomization and a separate evaluation environment. The first logged evaluation appeared 4.28 minutes after launch. The last entry records 154,828,800 environment steps at 77.12 minutes, including setup and compilation. Sixteen saved evaluations are spaced by 10,321,920 steps. This is one trajectory through training. More parallel environments increase experience per update, while checkpoints from that same run still share training history. [4, 9]

Deployment required reconstructing the input in a second MuJoCo scene. The default joint pose is the one used by the training environment. The solver settings and sensor frame were also matched. In the engineering record, omitting observation normalization impaired straight walking. Restoring it exposed a residual problem on turns. The gravity vector had to be expressed in the pelvis IMU frame using the sensor-site rotation. Equal initial values along a convenient heading do not certify equivalent coordinates after rotation. These intermediate versions have no archived matched sweeps, so the diagnosis describes an implementation finding rather than an effect size. [4]

### Isolating an error that appears during turning

The gait worked in the original walking test but toppled after about 1.6 s in the navigation scene. I compared the observation vector component by component with the training environment (Table III). The checkpoint stored running statistics and the standalone network bypassed that transformation. Restoring it allowed a straight-ahead target to be reached, while turns still exposed a second discrepancy. The earlier versions and symptoms are recorded in the engineering notes. The archived CPU sweep evaluates the corrected system. [4, 5]

Training represented gravity as world down transformed by the transpose of the pelvis-IMU site rotation. The erroneous implementation used the negative pelvis up vector. At an aligned pose these arrays can agree even when they are expressed in different frames. A check performed only on such a pose would pass both implementations. The turn supplied the distinguishing condition. I restored the gravity term from the named sensor-site frame and used the same configuration for the subsequent seeded navigation runs. The record does not contain a randomized ablation attributing a numerical gain to either fix. [4]

**Table III. Observation and evaluation discrepancies.** Deployment discrepancies and the tests that exposed them. Intermediate findings come from the original engineering record. The final endpoints can be checked independently in the CPU replay. [4, 1]

| Observed symptom | Paired quantity to inspect | Implementation decision |
| --- | --- | --- |
| Gait stable in training, unstable in navigation | Raw and normalized actor inputs | Apply saved running statistics |
| Straight motion recovered, turns still fail | Gravity vector in the named IMU frame | Use the training site rotation |
| Apparent motion with little forward progress | Local speed, net travel, minimum height | Keep raw transitions through falls |

## Navigation law and evaluation design

For a known target, the navigator computes ground-plane distance and signed heading error from the current base pose. It commands yaw rate equal to the bearing, clipped to ±0.5 rad/s. With absolute bearing below 40 degrees, the nominal forward speed is 0.45 m/s. During larger turns it falls to one quarter of that value. The commanded speed is also capped at 1.2 times remaining distance, with zero lateral velocity. Per-update changes in forward speed and yaw rate are limited to 0.04 m/s and 0.05 rad/s, respectively. This gives a falling or poorly tracking gait a distinct signature from a navigator that intentionally requests a slow turn. [4]

In plan view, let e be the vector from the current base position to the target and let ψ be the current heading. The wrapped angle and Euclidean distance provide the two geometric signals used throughout the episode.

$$
d=\lVert e\rVert_2,\qquad \beta=\operatorname{wrap}\!\left(\operatorname{atan2}(e_y,e_x)-\psi\right).
$$

Each episode begins with two seconds of standing, ramps the command over the first 25 control updates, and requests a stop inside a planar radius of 0.55 m. When reached, another two seconds of standing precede the recorded endpoint. A drop in torso height below 0.4 m terminates navigation as a fall. The navigation budget is twelve seconds. A controller can therefore enter the stopping region while still moving and settle at a different final distance. The stop flag and endpoint distance are related but separate measurements. [4, 1]

**Table IV. Rollout protocols.** Evaluation protocols and their different counterfactuals. [5, 10, 1]

| Protocol | Intervention | Observable |
| --- | --- | --- |
| Checkpoint sweep | Fixed 0.60 m/s command, five seconds each | Mean local velocity, net travel, minimum height |
| Training-time final rollout | Fixed forward command, four seconds | Independent record of speed and displacement |
| Navigation replay | Target-directed commands, three seeds | Object selected, reached flag, height and endpoint |

In the CPU sweep the raw registry environment runs for 250 control steps without the training wrapper automatically resetting a fallen robot (Table IV). A checkpoint qualifies as walking when its mean local forward velocity exceeds 0.3 m/s and its minimum torso height exceeds 0.4 m. Keeping the entire trajectory prevents an upright reset pose from being counted as a recovery. Distance alone would also be ambiguous: a fallen robot can translate, and net displacement omits intermediate reversals. [5, 4]

### Reproducing the signal used by the reward

Velocity tracking in the training environment uses pelvis velocity expressed in its local heading frame. An evaluator could instead read world displacement along one axis, divide by time and call that forward speed. That quantity can be close to zero even when the robot is moving along its own heading. I therefore retained both mean local forward speed and the norm of net horizontal displacement, together with minimum torso height. In the four-second archive, two negative world-axis components combine to a positive 2.066 m horizontal displacement. That number and the locally measured 0.519 m/s agree on the scale of motion. They are defined differently and need not agree on curved trajectories. [10, 4]

The training recipe used many environments in parallel. For checkpoint evaluation I used one five-second physics trajectory at the same forward command for each saved policy. The policies form a time series, and their proximity in parameter space is a reason to report the full sweep. The fact that later checkpoints pass the walking threshold gives no independent estimate of the variance induced by a new training seed. Replication across seed and replay across checkpoints answer separate experimental questions. [9, 5]

## Checkpoint emergence and competing selection criteria

Four early checkpoints fall in the raw-physics test (Fig. 3). One of them, at 20.6 million steps, averages 0.412 m/s while recording a minimum torso height of −0.76 m. The first qualifying walker occurs at 41.3 million steps, after another fall at 31.0 million, with 0.323 m/s and a minimum height of 0.73 m. Thus ranking these two checkpoints by speed alone selects the fallen policy. The series samples training at discrete times. It places the emergence of measured walking between the last failed and first passed evaluations, without resolving the exact transition. [5]

![Training evaluation return, raw forward speed and minimum torso height for the same sixteen saved policies](figures/progress.png)

**Figure 3.** Training evaluation return, raw forward speed and minimum torso height for the same sixteen saved policies. Dashed lines indicate the commanded forward speed and the minimum-height criterion. Orange crosses identify checkpoints classified as falls in the raw sweep. [9, 5]

All subsequent checkpoints meet the criterion. Among the twelve that walk, the highest logged training evaluation reward is about 10.16 at 134.2 million steps. The fastest walker is later, at 144.5 million steps and 0.580 m/s, with a reward of about 8.75. The final checkpoint reaches 0.520 m/s at a reward of 9.29. Selecting the highest return, the best fixed-command tracking, or the final available state therefore selects three different policies. The reward accounts for additional terms and is measured under a different evaluation protocol, so the differing ranks alone do not diagnose a bad reward. [9, 5]

These comparisons share one training lineage, one fixed forward command and one raw rollout per checkpoint. The twelve passing snapshots do not form twelve independent training seeds. Nor does their straight-line ranking predict their ranking on a generated scene with alternating turns and stops. The latter would require evaluating the same candidate checkpoints on matched navigation scenes.

The role of the height check can be measured over the complete archive. Fourteen of the sixteen checkpoints passed the forward-speed threshold of 0.30 m/s. Only twelve also stayed above the minimum torso height of 0.40 m. The speed-only rule would have admitted the untrained controller and the checkpoint at 20.64 million steps, both logged as falls. This count describes the sixteen fixed-command CPU replays; it does not estimate fall risk across new scenes or random seeds. [5, 11]

## Replication across rollout windows and scene endpoints

The final five-second CPU rollout travels a net 2.59 m at an average local forward speed of 0.52 m/s, about 87% of its command. In the independently archived four-second training-time test, mean speed is 0.519 m/s, net displacement is 2.066 m and minimum torso height is 0.745 m. Its world-axis displacement components are −1.503 and −1.417 m. Their Euclidean magnitude reproduces the reported horizontal travel. The signs reflect the start heading. Interpreting either component alone as forward tracking would reverse the qualitative result. Agreement across windows is a consistency check on this checkpoint. [5, 10]

**Table V. Settled navigation endpoints.** Seeded CPU navigation endpoints measured after the post-arrival stand. Margin is the 0.55 m stopping radius minus recorded final distance. Each row is one trajectory. [1, 4]

| Seed and target | Final distance | Margin | Torso height |
| --- | --- | --- | --- |
| 0, orange cylinder | 0.39 m | 0.16 m | 0.75 m |
| 1, red cube | 0.41 m | 0.14 m | 0.76 m |
| 2, purple cylinder | 0.54 m | 0.01 m | 0.75 m |

![Paired samples from the recorded simulated trajectories, with one row for each seed](figures/scenes.jpg)

**Figure 4.** Paired samples from the recorded simulated trajectories, with one row for each seed. Each row shows the start and a later frame during approach. Both samples contain the external and torso-camera views. The endpoint statistics use telemetry after settling. [1]

All three trajectories reach the instructed object and remain upright in the recorded replay (Table V). Distances and heights agree with the original report at printed precision (Fig. 4). The red-cube replay has 386 frames versus the original 387, while the two other counts agree. Treating these as numerically matched endpoints leaves room for a one-frame discrepancy. It does not establish bitwise identity of the dynamics. The 0.01 m margin in the third scene also makes the rounding precision relevant to tighter acceptance criteria. [1, 4]

### What each checkpoint selection rule would deploy

The saved series permits three deployment choices to be compared on the same training lineage. One selects the checkpoint with the highest evaluation return. A second maximizes measured forward speed among upright walkers. A third simply uses the final checkpoint. The policies are different even though all meet the walking criterion on the fixed-command test. The checkpoint comparison reports the observed absolute speed shortfall from 0.60 m/s and leaves the goal-arrival column open except where a navigation run exists (Table VI). [5, 9, 1]

**Table VI. Checkpoint selection rules.** Checkpoint choices under the fixed forward command and the available navigation evidence. Speeds and shortfall are in m/s. [5, 9, 1]

| Selection rule | Steps (M) | Return | Speed | Shortfall | Navigation |
| --- | --- | --- | --- | --- | --- |
| Highest return | 134.2 | 10.16 | 0.557 | 0.043 | Unmeasured |
| Fastest upright | 144.5 | 8.75 | 0.580 | 0.020 | Unmeasured |
| Last checkpoint | 154.8 | 9.29 | 0.520 | 0.080 | Three scenes |

The fastest walker minimizes the shortfall at this command, but navigation deliberately reduces the requested speed while turning. A policy can be excellent on the sweep and still track low forward speed or yaw poorly. The endpoint results for the final checkpoint place no upper or lower bound on what the two earlier candidates would have achieved. Keeping these missing comparisons visible prevents a reasonable deployment choice from acquiring a stronger empirical justification than the experiment supplied. [4, 5, 1]

## Endpoint sensitivity and failure attribution

To determine how much the reported arrivals depend on tolerance, we rescored the three published, rounded endpoints against four radii. Holding trajectories fixed isolates the reporting rule from the controller. At 0.40 m, only seed 0 qualifies. At 0.45 and 0.50 m, seeds 0 and 1 qualify. At 0.55 m, all three qualify. Because all three remained upright, adding the recorded fall condition leaves these counts unchanged. The interpretation is retrospective. Changing the online stopping radius would also change the command sequence and could shift every endpoint. [1]

**Table VII. Discriminating tests for arrival errors.** Which additional observation would discriminate among causes of a failed arrival? Available quantities come from the original replay and engineering record. [4, 1, 2]

| Candidate cause | Expected signature | Discriminating test |
| --- | --- | --- |
| Wrong goal identity | Stable arrival at a different object | Inspect selector output independently |
| Heading or gravity mismatch | Straight tracking but unstable turns | Compare observations at several yaw angles |
| Command discontinuity | Fall near a turn or speed transition | Pair ramped and abrupt commands |
| Inadequate final settling | Stop flag followed by outward drift | Measure distance at entry and after standing |

The original engineering notes also describe an earlier training configuration in which softening the termination penalty to −3 coincided with high return and an apparent marching behavior under reset. The final recipe restored the default penalty of −100 and retained raw trajectories in the evaluation. Domain randomization and environment handling also changed during development. These joint changes prevent assigning a causal training gain to a single modification. The auditable result is the contrast between initial and final retained trajectories, with explicit height and motion measurements. [4, 5]

A follow-up frame test could replay one recorded simulator state at several global headings, transform commands and velocities accordingly, and compare the actor's normalized input components (Table VII). A gravity-frame discrepancy should appear before a step is taken. A separate dynamic test could then change slew limits with the observation mapping fixed. These interventions would separate sensor-convention errors from sensitivity to aggressive commands. Neither has a paired outcome in the present archive.

## Discussion

The task exposes two closely related measurement problems. The training wrapper may alter what trajectory survives long enough to measure, and a stopping rule determines which part of a trajectory is eligible for an arrival label. In both cases a scalar outcome removes temporal information. Retaining the minimum height alongside speed makes a fast fall visible. Retaining geometry after the post-arrival stand identifies the scene whose endpoint sits close to the chosen tolerance. These extra measurements change which checkpoints or trajectories one would select. [5, 1]

A next experiment could cross three checkpoint choices with new scene seeds stratified by starting bearing and range. The three prespecified choices would be the checkpoint with highest reward, the fastest qualifying walker and the final policy. Each would face the same objects and spawn poses. Report turn completion, falls, arrival, closest approach, settled distance and time to stop for every attempt. This would distinguish poor yaw tracking from a straight-line speed deficit and allow uncertainty to be assessed across scene draws. Independent training seeds would be a separate replication axis.

Adding learned target perception would change the research question. To measure its contribution, freeze the gait and navigator, vary only the source of target coordinates, and score label selection and geometric localization before measuring arrival. The current scenes use ground-truth target positions and cover three seeded layouts in simulation. The study supplies a working control baseline for that comparison. It provides no hardware measurements, visual generalization test or population estimate over unseen instructions. [2, 1]

## Conclusion

A velocity-conditioned policy trained in a joystick environment can be composed with a geometric navigator and reach three specified objects in closed-loop simulation. The most informative observations are a falling checkpoint faster than the first upright walker, distinct checkpoints selected by reward and tracking, and an arrival only one centimetre inside the recorded tolerance. Together they specify the measurements a broader navigation experiment must preserve.

## Data and code availability

The training metrics, final short rollout, full CPU checkpoint sweep and all three seeded navigation result files are linked below. The project also provides scene recordings and archived engineering details. [9, 10, 5, 1, 4] The accompanying script reproduces the quantitative comparisons from those files. [11]

## References

1. [J. H. Lee, “G1 navigation on CPU: seeded episode records,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/demo_rerun_cpu/episodes.json)

2. [J. H. Lee, “Audit of G1 navigation, target selection and observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/docs/claims.md)

3. [K. Zakka et al., “MuJoCo Playground,” arXiv:2502.08844, 2025.](https://arxiv.org/abs/2502.08844)

4. [J. H. Lee, “G1 locomotion and navigation engineering record,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/report/archive/report.md)

5. [J. H. Lee, “Raw-physics CPU re-evaluation of walking checkpoints,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/walk_sweep_cpu/walk_sweep.json)

6. [Google DeepMind and contributors, “MuJoCo Menagerie,” Unitree G1 model.](https://github.com/google-deepmind/mujoco_menagerie)

7. [J. Schulman et al., “Proximal Policy Optimization Algorithms,” arXiv:1707.06347, 2017.](https://arxiv.org/abs/1707.06347)

8. [N. Rudin, D. Hoeller, P. Reist and M. Hutter, “Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning,” CoRL 2021, PMLR 164, 2022.](https://arxiv.org/abs/2109.11978)

9. [J. H. Lee, “Return, training step and elapsed time for the G1 checkpoint series,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/checkpoints/walk_t4_metrics.jsonl)

10. [J. H. Lee, “Four-second raw rollout of the final G1 policy,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/checkpoints/walk_t4_rollout.json)

11. [J. H. Lee, “Python script reproducing numerical comparisons from the public records,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/report/reproduce_tables.py)
