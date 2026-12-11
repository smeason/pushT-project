"""Create paired PPO-vs-SAC results for the native PushT seed sets."""

from __future__ import annotations

import json
from pathlib import Path


PUSH_T_ROOT = Path(__file__).resolve().parents[1]
PPO = PUSH_T_ROOT / "ppo" / "experiments" / "ppo_state_stack4_staged_native_h900_seed94"
SAC = PUSH_T_ROOT / "sac" / "experiments" / "sac_state_stack4_native_curriculum_h900_seed91"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def wilson(successes: int, total: int, z: float = 1.96):
    rate = successes / total
    denom = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denom
    margin = z * ((rate * (1 - rate) / total + z * z / (4 * total**2)) ** 0.5) / denom
    return [max(0.0, center - margin), min(1.0, center + margin)]


def compare(ppo_file: str, sac_file: str):
    ppo, sac = load(PPO / ppo_file), load(SAC / sac_file)
    ppo_records = {record["seed"]: record for record in ppo["records"]}
    sac_records = {record["seed"]: record for record in sac["records"]}
    common = sorted(ppo_records.keys() & sac_records.keys())
    ppo_success = {seed for seed in common if ppo_records[seed]["success"]}
    sac_success = {seed for seed in common if sac_records[seed]["success"]}
    both = len(ppo_success & sac_success)
    ppo_only = len(ppo_success - sac_success)
    sac_only = len(sac_success - ppo_success)
    neither = len(common) - both - ppo_only - sac_only
    return {
        "ppo_file": ppo_file,
        "sac_file": sac_file,
        "ppo_checkpoint_step": ppo["checkpoint_step"],
        "sac_checkpoint": sac["checkpoint"],
        "seed_start": min(common),
        "episodes": len(common),
        "ppo_successes": len(ppo_success),
        "ppo_success_rate": len(ppo_success) / len(common),
        "ppo_wilson_95_ci": wilson(len(ppo_success), len(common)),
        "ppo_mean_coverage": ppo["mean_coverage"],
        "ppo_median_goal_distance": ppo["median_goal_distance"],
        "sac_successes": len(sac_success),
        "sac_success_rate": len(sac_success) / len(common),
        "sac_wilson_95_ci": wilson(len(sac_success), len(common)),
        "sac_mean_coverage": sac["mean_coverage"],
        "sac_median_goal_distance": sac["median_goal_distance"],
        "paired": {
            "both_succeeded": both,
            "ppo_only": ppo_only,
            "sac_only": sac_only,
            "neither": neither,
        },
    }


def main():
    comparisons = [
        compare("eval_best600_seed600000_300.json", "eval_final150k_native_seed600000_300.json"),
        compare("eval_final600_seed600000_300.json", "eval_final150k_native_seed600000_300.json"),
        compare("eval_best700_seed700000_300.json", "eval_selected_native_seed700000_300.json"),
        compare("eval_final700_seed700000_300.json", "eval_selected_native_seed700000_300.json"),
    ]
    output = PPO / "paired_native_comparison.json"
    output.write_text(json.dumps(comparisons, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
