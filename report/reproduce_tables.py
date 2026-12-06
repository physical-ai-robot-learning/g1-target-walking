"""Join archived checkpoint evaluations and rescore the three fixed scene endpoints."""
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    sweep = json.loads((RESULTS / "walk_sweep_cpu" / "walk_sweep.json").read_text())
    log = (RESULTS / "checkpoints" / "walk_t4_metrics.jsonl").read_text().splitlines()
    rewards = {r["step"]: r["reward"] for r in map(json.loads, log)}
    print("steps   eval_return   local_speed_m/s   min_height_m   raw_verdict")
    for row in sweep:
        upright_walking = row["fwd_vel"] > 0.3 and row["min_z"] > 0.4
        assert upright_walking == (row["verdict"] == "WALKS")
        print(row["step"], round(rewards[row["step"]], 3), row["fwd_vel"],
              row["min_z"], row["verdict"])
    speed_only = [row for row in sweep if row["fwd_vel"] > 0.3]
    speed_and_height = [row for row in speed_only if row["min_z"] > 0.4]
    print(f"Checkpoints passing speed alone: {len(speed_only)}/{len(sweep)}")
    print(f"Checkpoints also passing minimum height: {len(speed_and_height)}/{len(sweep)}")
    print("Fast falling checkpoints (steps):",
          [row["step"] for row in speed_only if row["verdict"] == "FALLS"])

    walks = [row for row in sweep if row["verdict"] == "WALKS"]
    print("max-return walker:", max(walks, key=lambda r: rewards[r["step"]])["step"])
    print("fastest walker:", max(walks, key=lambda r: r["fwd_vel"])["step"])
    scenes = json.loads((RESULTS / "demo_rerun_cpu" / "episodes.json").read_text())["episodes"]
    print("fixed-endpoint radius (m), qualifying upright seeds")
    for radius in (0.40, 0.45, 0.50, 0.55):
        print(radius, [s["seed"] for s in scenes if not s["fell"] and s["final_dist_m"] <= radius])


if __name__ == "__main__":
    main()
