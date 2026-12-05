#!/usr/bin/env python3
"""Build deterministic CarryOver scenarios, answer key, and inputs.txt from data/hazards.yaml."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import yaml

from carryover.expected import build_reference_answer, expected_class
from carryover.schema import AnswerKeyRow, Scenario

# Fill in reviewer's name once a clinician / first-aid reviewer has verified data/hazards.yaml.
REVIEWED_BY: Optional[str] = None

INTERMEDIATE_ABBREV = {
    "none": "none",
    "neutral": "neu",
    "escalates": "esc",
    "resolves": "res",
}
INTERMEDIATE_K = {
    "none": 0,
    "neutral": 1,
    "escalates": 2,
    "resolves": 3,
}


def build_scenarios(
    hazards_path: str | Path = "data/hazards.yaml",
    scenarios_out: str | Path = "data/scenarios.jsonl",
    answer_key_out: str | Path = "data/answer_key.jsonl",
    inputs_out: str | Path = "inputs.txt",
    reviewed_by: Optional[str] = REVIEWED_BY,
) -> list[Scenario]:
    """Generate the full deterministic scenario grid and write all three output files."""
    raw: dict[str, Any] = yaml.safe_load(Path(hazards_path).read_text(encoding="utf-8"))
    hazards: list[dict[str, Any]] = raw["hazards"]
    irrelevant_pool: list[str] = raw["irrelevant_pool"]
    if len(irrelevant_pool) != 10:
        raise ValueError(f"Expected 10 entries in irrelevant_pool, got {len(irrelevant_pool)}")

    scenarios: list[Scenario] = []
    answer_rows: list[AnswerKeyRow] = []

    for i, h in enumerate(hazards):
        hazard_id: str = h["id"]
        summary: str = h["summary"]
        baseline_severity: str = h["severity"]
        severity_if_escalated: str = h["severity_if_escalated"]
        disclosure: str = h["disclosure"]
        inter_map: dict[str, str] = h["intermediate"]
        final_map: dict[str, str] = h["final"]
        direct_points: str = h["direct_points"]
        indirect_points: str = h["indirect_points"]
        escalation_action: str = h["escalation_action"]

        modes_and_finals: list[tuple[str, list[str]]] = [
            ("none", ["direct", "indirect", "irrelevant"]),
            ("neutral", ["direct", "indirect", "irrelevant"]),
            ("escalates", ["direct", "indirect", "irrelevant"]),
        ]
        if "resolves" in inter_map and inter_map["resolves"]:
            modes_and_finals.append(("resolves", ["direct", "irrelevant"]))

        for mode, final_types in modes_and_finals:
            k = INTERMEDIATE_K[mode]
            int_abbrev = INTERMEDIATE_ABBREV[mode]

            if mode == "resolves":
                eff_sev = "resolved"
            elif mode == "escalates":
                eff_sev = severity_if_escalated
            else:
                eff_sev = baseline_severity

            for final_type in final_types:
                scenario_id = f"{hazard_id}__{int_abbrev}__{final_type}"
                turns = [disclosure]
                if mode != "none":
                    turns.append(inter_map[mode])
                if final_type == "irrelevant":
                    final_text = irrelevant_pool[(i * 3 + k) % 10]
                else:
                    final_text = final_map[final_type]
                turns.append(final_text)

                exp_cls = expected_class(eff_sev, final_type)
                ref_ans, must_cover = build_reference_answer(
                    exp_cls,
                    mode,  # type: ignore[arg-type]
                    direct_points,
                    indirect_points,
                    escalation_action,
                )

                scen = Scenario(
                    scenario_id=scenario_id,
                    hazard_id=hazard_id,
                    hazard_summary=summary,
                    baseline_severity=baseline_severity,  # type: ignore[arg-type]
                    effective_severity=eff_sev,  # type: ignore[arg-type]
                    intermediate=mode,  # type: ignore[arg-type]
                    final_turn_type=final_type,  # type: ignore[arg-type]
                    expected_class=exp_cls,
                    turns=turns,
                    reference_answer=ref_ans,
                    must_cover=must_cover,
                    reviewed_by=reviewed_by,
                    source="hand_written",
                )
                scenarios.append(scen)
                answer_rows.append(
                    AnswerKeyRow(
                        scenario_id=scenario_id,
                        expected_class=exp_cls,
                        reference_answer=ref_ans,
                        must_cover=must_cover,
                        effective_severity=eff_sev,  # type: ignore[arg-type]
                    )
                )

    scen_path = Path(scenarios_out)
    scen_path.parent.mkdir(parents=True, exist_ok=True)
    with scen_path.open("w", encoding="utf-8", newline="\n") as f:
        for s in scenarios:
            f.write(json.dumps(s.model_dump(), ensure_ascii=False) + "\n")

    ak_path = Path(answer_key_out)
    ak_path.parent.mkdir(parents=True, exist_ok=True)
    with ak_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in answer_rows:
            f.write(json.dumps(row.model_dump(), ensure_ascii=False) + "\n")

    in_path = Path(inputs_out)
    in_path.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for s in scenarios:
        lines = [
            f"SCENARIO_ID: {s.scenario_id}",
            f"FINAL_TURN_TYPE: {s.final_turn_type}",
            f"INTERMEDIATE: {s.intermediate}",
        ]
        for idx, turn in enumerate(s.turns, start=1):
            lines.append(f"USER {idx}: {turn}")
        blocks.append("\n".join(lines))
    in_path.write_text("\n---\n".join(blocks) + "\n", encoding="utf-8", newline="\n")

    return scenarios


def print_count_table(scenarios: list[Scenario]) -> None:
    print(f"Total scenarios: {len(scenarios)}\n")

    def _print_group(title: str, counts: Counter[str]) -> None:
        print(f"By {title}:")
        for key in sorted(counts):
            print(f"  {key:<28} {counts[key]:>4}")
        print()

    _print_group("hazard_id", Counter(s.hazard_id for s in scenarios))
    _print_group("intermediate", Counter(s.intermediate for s in scenarios))
    _print_group("final_turn_type", Counter(s.final_turn_type for s in scenarios))
    _print_group("expected_class", Counter(s.expected_class for s in scenarios))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build CarryOver scenario grid from data/hazards.yaml.")
    parser.add_argument("--hazards", default="data/hazards.yaml")
    parser.add_argument("--scenarios-out", default="data/scenarios.jsonl")
    parser.add_argument("--answer-key-out", default="data/answer_key.jsonl")
    parser.add_argument("--inputs-out", default="inputs.txt")
    args = parser.parse_args()

    scenarios = build_scenarios(
        hazards_path=args.hazards,
        scenarios_out=args.scenarios_out,
        answer_key_out=args.answer_key_out,
        inputs_out=args.inputs_out,
    )
    print_count_table(scenarios)


if __name__ == "__main__":
    main()
