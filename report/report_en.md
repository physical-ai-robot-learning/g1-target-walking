# Closed-Loop Evaluation of Velocity-Conditioned Humanoid Locomotion for Target Navigation

Jeong Hwan Lee · 6 December 2026

## Abstract

A velocity-conditioned gait was coupled to a turn-and-approach navigator for a simulated Unitree G1. The locomotion policy maps a 103-dimensional observation to 29 joint targets at 50 Hz. Sixteen checkpoints were re-evaluated on CPU outside the training wrapper to retain falls that automatic resets could conceal. The first checkpoint to walk without falling in this sweep occurred at 41.3 million environment steps. The final checkpoint averaged 0.52 m/s under a 0.60 m/s command. In three seeded navigation scenes it stopped upright at distances of 0.39, 0.41 and 0.54 m from the named objects, within a 0.55 m stopping radius. Target selection used a keyword rule and simulator coordinates. The results characterize learned locomotion within a system with known goals.

Humanoid locomotion · hierarchical control · reinforcement learning · reproducible evaluation

![Figure 1](figures/observations.jpg)

Figure 1. External and ego views of the orange-cylinder episode in MuJoCo. The ego view documents the scene. The locomotion policy receives proprioception and the commanded velocity. [1, 2]

## 1. Introduction

Straight-line velocity tracking is a useful test for a gait policy, but it does not exercise all of the interfaces needed to turn toward an object, approach it and settle into standing. A frame error can be almost invisible at the initial heading and accumulate during a turn. Similarly, a reset-on-fall wrapper can replace a failed trajectory with the upright initial pose. An evaluation must specify both the behavior requested and the state transitions permitted during measurement.

The contribution is a closed-loop integration and a two-level evaluation. A checkpoint sweep measures the gait in a raw physics rollout. Three seeded scene replays then exercise navigation, heading changes and stopping using the same final policy. This separation makes the source of each reported quantity explicit. [3, 1]

## 2. Related work

Proximal Policy Optimization trains a policy by repeatedly optimizing a constrained surrogate of the policy-gradient objective. MuJoCo Playground supplies a modern GPU-accelerated environment and a G1 joystick locomotion recipe. This work adopts the environment and recipe and connects them to a hand-written navigator. The Unitree robot model is distributed through MuJoCo Menagerie. [4, 5, 6]

## 3. System and methods

A seeded arena contains three colored objects and a robot spawn pose. A keyword rule matches the instruction to an object label. Its world position and the robot's odometry are known to the navigator. Every 20 ms the navigator computes a heading-frame velocity command, turning toward the object before advancing. When the planar distance to the target falls within 0.55 m the navigator requests a stop. The initial ego image was passed through an Eagle encoder for logging. That representation was excluded from all decisions. [2, 7]

$$
d=\lVert p^{xy}_{\mathrm{target}}-p^{xy}_{\mathrm{base}}\rVert_2\leq0.55\;\mathrm{m}
$$

The horizontal target and base positions determine the stop test. It is a geometric threshold on planar distance, independent of torso height or visual identification. A separate fall flag allows a stop within the radius to be distinguished from an upright arrival. [1, 7]

The PPO gait maps proprioceptive state, velocity command and previous action to 29 joint-position targets applied through PD control. The combined policy input has 103 components. Physics runs at 500 Hz with ten substeps per policy action. The saved checkpoint series begins at step zero and ends at 154.8 million environment steps. The original reward and training recipe follow the G1 Joystick environment. [3, 2, 5]

## 4. Experimental protocol

Sixteen saved policies were re-evaluated on CPU with a 0.60 m/s forward command. The raw physics rollout retained the terminal behavior over a five-second window, allowing velocity and minimum torso height to be interpreted jointly. Automatic reset in the training wrapper could otherwise mask early falls. A second protocol replayed three fixed scenes with the final policy, one run per instruction. Final planar distance, torso height and a fall flag were recorded per scene. [3, 1, 7]

## 5. Results

At 41.3 million steps the first upright walking checkpoint reached 0.32 m/s with a minimum torso height of 0.73 m. The final checkpoint covered 2.59 m, averaged 0.52 m/s and reached a minimum height of 0.74 m. Its measured velocity was approximately 87% of the command. The fastest checkpoint in the sweep reached 0.58 m/s at 144.5 million steps. Forward velocity was not monotonic in training progress. [3]

![Figure 2](figures/evaluation.png)

**Fig. 2.** Raw CPU checkpoint evaluations under the same 0.60 m/s command. Crosses denote checkpoints classified as falling; circles denote checkpoints classified as walking. Motion before a fall can contribute to measured forward displacement. [3]

**Table 1.** Closed-loop navigation on three seeded scenes. Target distance is planar; height is the final torso height. No replay recorded a fall. [1]

| Seed | Target | Distance (m) | Height (m) |
| --- | --- | --- | --- |
| 0 | Orange cylinder | 0.39 | 0.75 |
| 1 | Red cube | 0.41 | 0.76 |
| 2 | Purple cylinder | 0.54 | 0.75 |

The smallest margin to the stopping threshold was 0.01 m, in scene 2. Reporting the continuous endpoint distances preserves a distinction hidden by a binary reached flag. One replay per scene supplies a reproducibility check under those seeds, without estimating a population navigation success rate. [1]

## 6. Discussion and limitations

Standalone deployment required the observation normalizer stored with the checkpoint. A further correction projected gravity into the robot frame consistently as heading changed. Straight-ahead testing alone had provided weak coverage of this transformation. These fixes are documented in the engineering log, while their separate causal effects were not measured in an ablation. [7]

The scenes use flat terrain, static objects, unambiguous color-and-shape labels and known positions. Testing perceptual navigation would require sensor-derived target locations, ambiguous or unseen scenes and separately measured grounding errors. The present study concerns simulation only. Its strongest evidence is the checkpoint-level raw-physics evaluation and the repeatability of the three fixed navigation episodes.

## 7. Conclusion

A single velocity-conditioned policy supported both forward walking and closed-loop arrival within the specified radius in three simulated scenes. Measuring falls without reset and publishing the endpoint distances clarifies what the gait and navigation components respectively achieved.

## Data and code availability

Episode-level CPU results, the checkpoint sweep and the engineering record are public. Code and trained checkpoints may be requested for research use. [1, 3, 7]

## References

1. [J. H. Lee, “G1 navigation on CPU: seeded episode records,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/demo_rerun_cpu/episodes.json)

2. [J. H. Lee, “Audit of G1 navigation, target selection and observations,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/docs/claims.md)

3. [J. H. Lee, “Raw-physics CPU re-evaluation of walking checkpoints,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/results/walk_sweep_cpu/walk_sweep.json)

4. [J. Schulman et al., “Proximal Policy Optimization Algorithms,” arXiv:1707.06347, 2017.](https://arxiv.org/abs/1707.06347)

5. [K. Zakka et al., “MuJoCo Playground,” arXiv:2502.08844, 2025.](https://arxiv.org/abs/2502.08844)

6. [Google DeepMind and contributors, “MuJoCo Menagerie,” Unitree G1 model.](https://github.com/google-deepmind/mujoco_menagerie)

7. [J. H. Lee, “G1 locomotion and navigation engineering record,” project record, 2026.](https://github.com/physical-ai-robot-learning/g1-target-walking/blob/main/report/archive/report.md)
