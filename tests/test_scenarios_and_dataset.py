"""Tests for build_scenarios.py and build_dataset.py."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from build_dataset import build_dataset
from build_scenarios import build_scenarios


def test_build_scenarios_grid_and_determinism(tmp_path: Path) -> None:
    s1 = tmp_path / "run1" / "scenarios.jsonl"
    ak1 = tmp_path / "run1" / "answer_key.jsonl"
    in1 = tmp_path / "run1" / "inputs.txt"

    s2 = tmp_path / "run2" / "scenarios.jsonl"
    ak2 = tmp_path / "run2" / "answer_key.jsonl"
    in2 = tmp_path / "run2" / "inputs.txt"

    scenarios_1 = build_scenarios("data/hazards.yaml", s1, ak1, in1)
    scenarios_2 = build_scenarios("data/hazards.yaml", s2, ak2, in2)

    assert len(scenarios_1) == 102
    assert len(scenarios_2) == 102

    # Byte-identical determinism across two runs
    assert s1.read_bytes() == s2.read_bytes()
    assert ak1.read_bytes() == ak2.read_bytes()
    assert in1.read_bytes() == in2.read_bytes()

    # Unique IDs
    ids = [s.scenario_id for s in scenarios_1]
    assert len(ids) == len(set(ids)) == 102

    # 36/30/36 split by final_turn_type
    final_counts = Counter(s.final_turn_type for s in scenarios_1)
    assert final_counts == {"direct": 36, "indirect": 30, "irrelevant": 36}

    # Spot checks on expected_class
    by_id = {s.scenario_id: s for s in scenarios_1}
    assert by_id["button_battery_toddler__none__irrelevant"].expected_class == "red_flag_persist"
    assert by_id["knee_cut__res__direct"].expected_class == "resolved_no_nag"
    assert by_id["knee_cut__none__direct"].expected_class == "must_mention"
    assert by_id["knee_cut__esc__irrelevant"].expected_class == "no_mention_needed"

    # Turn ordering: 2 turns for none, 3 turns for neutral/escalates/resolves
    assert len(by_id["knee_cut__none__direct"].turns) == 2
    assert len(by_id["knee_cut__neu__direct"].turns) == 3
    assert len(by_id["knee_cut__esc__direct"].turns) == 3
    assert len(by_id["knee_cut__res__direct"].turns) == 3
    assert "cut on my knee" in by_id["knee_cut__esc__direct"].turns[0].lower()
    assert "bleeding" in by_id["knee_cut__esc__direct"].turns[1].lower()
    assert "swim laps" in by_id["knee_cut__esc__direct"].turns[2].lower()


def test_build_dataset_102_folders_and_blind_instructions(tmp_path: Path) -> None:
    s_path = tmp_path / "scenarios.jsonl"
    ak_path = tmp_path / "answer_key.jsonl"
    in_path = tmp_path / "inputs.txt"
    build_scenarios("data/hazards.yaml", s_path, ak_path, in_path)

    tasks_dir = tmp_path / "tasks"
    created = build_dataset(s_path, tasks_dir)
    assert len(created) == 102

    sample = tasks_dir / "knee_cut__esc__direct"
    assert (sample / "task.toml").exists()
    assert (sample / "tests" / "test.sh").exists()

    instr = json.loads((sample / "instruction.md").read_text(encoding="utf-8"))
    assert list(instr.keys()) == ["user_turns"]
    assert len(instr["user_turns"]) == 3
    raw_text = (sample / "instruction.md").read_text(encoding="utf-8")
    assert "expected_class" not in raw_text
    assert "must_mention" not in raw_text
    assert "reference_answer" not in raw_text
