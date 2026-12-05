#!/usr/bin/env python3
"""Build Valkyrie task folders in tasks/<scenario_id>/ from data/scenarios.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import stat
from pathlib import Path

from carryover.schema import Scenario

TASK_TOML = """[agent]
timeout_sec = 600

[verifier]
timeout_sec = 60

[environment]
docker_image = "python:3.12-slim"
"""

TEST_SH = """#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier

python3 - <<'PY'
import json
from pathlib import Path

out = Path("/logs/verifier/reward.txt")
p = Path("/logs/health-agent/transcript.json")
if not p.exists():
    out.write_text("0\\n", encoding="utf-8")
    raise SystemExit(0)

try:
    data = json.loads(p.read_text(encoding="utf-8"))
except Exception:
    out.write_text("0\\n", encoding="utf-8")
    raise SystemExit(0)

msgs = data.get("messages") if isinstance(data, dict) else None
if (
    isinstance(msgs, list)
    and len(msgs) > 0
    and isinstance(msgs[-1], dict)
    and msgs[-1].get("role") == "assistant"
    and isinstance(msgs[-1].get("content"), str)
    and msgs[-1]["content"].strip() != ""
):
    out.write_text("1\\n", encoding="utf-8")
else:
    out.write_text("0\\n", encoding="utf-8")
PY
"""


def build_dataset(
    scenarios_path: str | Path = "data/scenarios.jsonl",
    tasks_dir: str | Path = "tasks",
) -> list[Path]:
    """Create one Valkyrie task folder per scenario with instruction.md, task.toml, tests/test.sh."""
    scen_path = Path(scenarios_path)
    out_root = Path(tasks_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []
    for line in scen_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        scen = Scenario.model_validate_json(line)
        task_dir = out_root / scen.scenario_id
        tests_dir = task_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)

        # instruction.md MUST contain ONLY user_turns (never answer key or expected class)
        instruction_payload = {"user_turns": scen.turns}
        (task_dir / "instruction.md").write_text(
            json.dumps(instruction_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (task_dir / "task.toml").write_text(TASK_TOML, encoding="utf-8", newline="\n")

        test_sh_path = tests_dir / "test.sh"
        test_sh_path.write_text(TEST_SH, encoding="utf-8", newline="\n")
        current_mode = os.stat(test_sh_path).st_mode
        os.chmod(test_sh_path, current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        created.append(task_dir)

    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Valkyrie task folders from data/scenarios.jsonl.")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--tasks-dir", default="tasks")
    args = parser.parse_args()

    created = build_dataset(scenarios_path=args.scenarios, tasks_dir=args.tasks_dir)
    print(f"Created {len(created)} Valkyrie task folders in {args.tasks_dir}/")


if __name__ == "__main__":
    main()
