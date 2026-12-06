# Walking to a named object on the Unitree G1

I trained a velocity-conditioned walking policy in MuJoCo/MJX, then coupled it to a navigator that turns, approaches a target and stops. In CPU replays of three seeded scenes, the humanoid stopped upright **0.39, 0.41 and 0.54 m** from the named object. The stopping radius was 0.55 m. [Technical report (PDF)](report/report_en.pdf) · [Per-scene results](results/demo_rerun_cpu/episodes.json)

![Simulated G1 turning and approaching the orange cylinder, with external and ego views](media/seed0_go-to-the-orange-cylinder.gif)

Orange-cylinder episode in simulation. A keyword rule selects the object and the simulator supplies its position. The ego view was recorded alongside the external camera. [All three recordings](media/README.md)

## How the system works

A navigator converts the robot's heading and target position into velocity commands. A PPO policy trained from scratch maps a 103-dimensional observation to 29 joint targets at 50 Hz. I used the MuJoCo Playground G1 locomotion recipe and integrated it with the navigator. A visual encoder processed the first image for logging only. [Control pipeline and attribution](EXPERIMENTS.md#pipeline)

## How I tested it

I replayed 16 checkpoints outside the training wrapper so that an automatic reset could not hide a fall. At 41.3 million training steps the first walking checkpoint averaged 0.32 m/s. At 154.8 million steps, the final policy averaged **0.52 m/s** for a 0.60 m/s command and covered 2.59 m in five seconds. Running the three turns also exposed an error in how gravity was projected into the robot frame. Evaluation used flat simulated terrain and one run per scene. [Checkpoint sweep](results/walk_sweep_cpu/walk_sweep.json) · [Engineering log](report/archive/report.md)

## Code availability

The public release contains the report, media and evaluation outputs. Research access to code and checkpoints can be requested through a repository issue. [Detailed experiments](EXPERIMENTS.md) · [Third-party credits](docs/third_party.md) · [License](LICENSE) · [Citation](CITATION.cff)

<a name="attribution"></a>
<a name="current-vs-superseded"></a>
<a name="design-intuition-optional"></a>
<a name="license-and-citation"></a>
<a name="pipeline"></a>
<a name="result-and-status"></a>
<a name="results"></a>
<a name="what-is-in-this-repository"></a>
[Section-by-section experiment notes](EXPERIMENTS.md)
