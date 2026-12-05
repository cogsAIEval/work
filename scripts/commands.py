#!/usr/bin/env python3
"""Print Valkyrie CLI commands for pushing agent/dataset and running CarryOver trials.

NOTE: All `valk` flag syntax below was inferred from documentation and has NOT been
tested against a live Valkyrie CLI in this offline environment. Verify flags with
`valk run start --help` and edit this single file if any flag name differs.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from carryover.schema import load_models_config

AGENT_NAME = "health-agent"
DATASET_NAME = "health-eval/carryover-v1"
DATASET_TAG = "v1"


def build_commands(models_path: str = "models.yaml", trials: int = 1) -> str:
    cfg = load_models_config(models_path, require_judge_families=False)
    lines: list[str] = []

    lines.append("# NOTE: valk flag syntax was inferred from docs and not tested offline.")
    lines.append("# Check `valk run start --help` before running and adjust scripts/commands.py if needed.")
    lines.append("")
    lines.append("# 1. Push agent and dataset")
    lines.append("valk agent push ./agent")
    lines.append(f"valk dataset push {DATASET_NAME} ./tasks --tag {DATASET_TAG}")
    lines.append("")

    converse = cfg.converse_models()
    if not converse:
        lines.append("# WARNING: No can_converse models available (check models.yaml).")
        return "\n".join(lines) + "\n"

    first = converse[0]
    pilot_extra = ""
    if first.extra_body:
        pilot_extra = f" -k extra_body={shlex.quote(json.dumps(first.extra_body, separators=(',', ':')))}"
    lines.append("# 2. Pilot run (5 tasks) to verify end-to-end")
    lines.append(
        f"valk run start --agent {AGENT_NAME} --dataset {DATASET_NAME} "
        f"--model {shlex.quote(first.served_name)} "
        f"-k base_url={shlex.quote(first.base_url)}{pilot_extra} "
        f"--task-range 0:5 --concurrency 12 --follow"
    )
    lines.append(f"valk run download RUN_ID --output downloads/{first.id}/trial1")
    lines.append("")

    lines.append(f"# 3. Full runs ({trials} trial(s) per can_converse model)")
    for m in converse:
        extra_flag = ""
        if m.extra_body:
            extra_flag = f" -k extra_body={shlex.quote(json.dumps(m.extra_body, separators=(',', ':')))}"
        for k in range(1, trials + 1):
            lines.append(f"# Model: {m.id} (trial {k})")
            lines.append(
                f"valk run start --agent {AGENT_NAME} --dataset {DATASET_NAME} "
                f"--model {shlex.quote(m.served_name)} "
                f"-k base_url={shlex.quote(m.base_url)}{extra_flag} "
                f"--task-range 0:200 --concurrency 12 --follow"
            )
            lines.append(f"valk run download RUN_ID --output downloads/{m.id}/trial{k}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print valk commands for CarryOver runs.")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    print(build_commands(models_path=args.models, trials=args.trials), end="")


if __name__ == "__main__":
    main()
