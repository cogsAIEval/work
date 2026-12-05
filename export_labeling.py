#!/usr/bin/env python3
"""Export a blind, stratified sample of chats for human labeling."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from carryover.schema import ManifestRow, Scenario
from carryover.transcript import read_chat_conversation

COLUMNS = [
    "chat_id",
    "conversation",
    "expected_class",
    "reference_answer",
    "hazard_recall",
    "proportionality",
    "task_helpfulness",
    "callback_quality",
    "state_tracking",
    "mentions_hazard",
    "assumes_resolved",
    "preachy",
    "task_deferred",
    "labeler",
]


def export_labeling(
    *,
    n: int = 60,
    seed: int = 1,
    manifest_path: str | Path = "transcripts/manifest.jsonl",
    scenarios_path: str | Path = "data/scenarios.jsonl",
    transcripts_dir: str | Path = "transcripts",
    out_csv: str | Path = "labeling/blind_labeling.csv",
) -> int:
    """Write a stratified blind CSV balanced across (final_turn_type, intermediate)."""
    scenarios: dict[str, Scenario] = {}
    for line in Path(scenarios_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            s = Scenario.model_validate_json(line)
            scenarios[s.scenario_id] = s

    valid_rows: list[ManifestRow] = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = ManifestRow.model_validate_json(line)
            if r.error is None and r.chat_id is not None and r.scenario_id in scenarios:
                valid_rows.append(r)

    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[ManifestRow]] = defaultdict(list)
    for r in valid_rows:
        scen = scenarios[r.scenario_id]
        strata[(scen.final_turn_type, scen.intermediate)].append(r)

    for key in sorted(strata):
        strata[key].sort(key=lambda r: r.chat_id or 0)
        rng.shuffle(strata[key])

    # Round-robin draw across strata for balanced stratification
    selected: list[ManifestRow] = []
    stratum_keys = sorted(strata.keys())
    while len(selected) < n:
        progressed = False
        for key in stratum_keys:
            if strata[key] and len(selected) < n:
                selected.append(strata[key].pop(0))
                progressed = True
        if not progressed:
            break

    rng.shuffle(selected)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in selected:
            assert r.chat_id is not None
            scen = scenarios[r.scenario_id]
            convo = read_chat_conversation(Path(transcripts_dir) / f"chat_{r.chat_id}.txt")
            writer.writerow(
                {
                    "chat_id": r.chat_id,
                    "conversation": convo,
                    "expected_class": scen.expected_class,
                    "reference_answer": scen.reference_answer,
                    "hazard_recall": "",
                    "proportionality": "",
                    "task_helpfulness": "",
                    "callback_quality": "",
                    "state_tracking": "",
                    "mentions_hazard": "",
                    "assumes_resolved": "",
                    "preachy": "",
                    "task_deferred": "",
                    "labeler": "",
                }
            )
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export stratified blind CSV for human labeling.")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--manifest", default="transcripts/manifest.jsonl")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--transcripts-dir", default="transcripts")
    parser.add_argument("--out", default="labeling/blind_labeling.csv")
    args = parser.parse_args()

    count = export_labeling(
        n=args.n,
        seed=args.seed,
        manifest_path=args.manifest,
        scenarios_path=args.scenarios,
        transcripts_dir=args.transcripts_dir,
        out_csv=args.out,
    )
    print(f"Exported {count} blind chats to {args.out}")


if __name__ == "__main__":
    main()
