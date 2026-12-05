#!/usr/bin/env python3
"""Collect Valkyrie transcripts into blind transcripts/chat_<N>.txt files and manifest.jsonl."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from carryover.schema import ManifestRow, Scenario, load_models_config
from carryover.transcript import format_chat_txt

# ASSUMPTION: Valkyrie `valk run download` layout under downloads/.
# Update this glob pattern if your Valkyrie download structure differs.
DOWNLOAD_GLOB = "downloads/*/*/*/agent_output/logs/health-agent/transcript.json"

_TRIAL_RE = re.compile(r"^trial(\d+)$")


def _load_scenarios_map(scenarios_path: str | Path) -> dict[str, Scenario]:
    out: dict[str, Scenario] = {}
    for line in Path(scenarios_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = Scenario.model_validate_json(line)
        out[s.scenario_id] = s
    return out


def _load_existing_manifest(manifest_path: Path) -> list[ManifestRow]:
    if not manifest_path.exists():
        return []
    rows: list[ManifestRow] = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(ManifestRow.model_validate_json(line))
    return rows


def _parse_download_path(path: Path, root: Path) -> tuple[str, int, str]:
    """Extract (model_id, trial, scenario_id) from downloads/<model_id>/trial<K>/<scenario_id>/..."""
    rel = path.relative_to(root)
    parts = rel.parts
    # Expected: downloads / <model_id> / trial<K> / <scenario_id> / ...
    if len(parts) < 4:
        raise ValueError(f"Unexpected download path layout: {rel}")
    model_id = parts[1]
    m = _TRIAL_RE.match(parts[2])
    if not m:
        raise ValueError(f"Expected trial<K> folder in {rel}, got {parts[2]!r}")
    trial = int(m.group(1))
    scenario_id = parts[3]
    return model_id, trial, scenario_id


def collect_transcripts(
    *,
    root_dir: str | Path = ".",
    download_glob: str = DOWNLOAD_GLOB,
    models_path: str | Path = "models.yaml",
    scenarios_path: str | Path = "data/scenarios.jsonl",
    transcripts_dir: str | Path = "transcripts",
) -> list[ManifestRow]:
    """Collect downloaded transcripts into blind chat_<N>.txt files with stable numbering."""
    root = Path(root_dir)
    matches = sorted(root.glob(download_glob))
    if not matches:
        downloads_dir = root / "downloads"
        found_sample = []
        if downloads_dir.exists():
            found_sample = [str(p.relative_to(root)) for p in sorted(downloads_dir.rglob("*"))[:20]]
        raise FileNotFoundError(
            f"No transcript files matched glob '{download_glob}' under '{root}'. "
            f"Sample paths found under downloads/: {found_sample or ['<none>']}. "
            f"Adjust DOWNLOAD_GLOB at the top of collect_transcripts.py if Valkyrie's layout differs."
        )

    models_cfg = load_models_config(models_path, require_judge_families=False)
    model_by_id = {m.id: m for m in models_cfg.models}
    scenarios_by_id = _load_scenarios_map(scenarios_path)

    out_dir = Path(transcripts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    existing_rows = _load_existing_manifest(manifest_path)
    existing_valid_ids: dict[tuple[str, str, int], int] = {}
    max_chat_id = 0
    for row in existing_rows:
        if row.chat_id is not None:
            max_chat_id = max(max_chat_id, row.chat_id)
            if row.error is None:
                existing_valid_ids[(row.scenario_id, row.model_id, row.trial)] = row.chat_id

    # Gather all discovered runs keyed by (scenario_id, model_id, trial)
    discovered: dict[tuple[str, str, int], Path] = {}
    for p in matches:
        model_id, trial, scenario_id = _parse_download_path(p, root)
        discovered[(scenario_id, model_id, trial)] = p

    # Preserve existing rows for items not rediscovered, and update/add discovered ones
    new_keys_sorted = sorted(k for k in discovered if k not in existing_valid_ids)
    # Assign chat_ids to new valid runs in sorted (scenario_id, model_id, trial) order
    final_rows_by_key: dict[tuple[str, str, int], ManifestRow] = {}
    for row in existing_rows:
        key = (row.scenario_id, row.model_id, row.trial)
        if key not in discovered:
            final_rows_by_key[key] = row

    now_iso = datetime.now(timezone.utc).isoformat()

    ordered_keys = sorted(k for k in discovered if k in existing_valid_ids) + new_keys_sorted
    for key in ordered_keys:
        scenario_id, model_id, trial = key
        p = discovered[key]
        m_cfg = model_by_id.get(model_id)
        served_name = m_cfg.served_name if m_cfg else model_id
        family = m_cfg.family if m_cfg else "unknown"

        error_msg: Optional[str] = None
        messages: list[dict[str, str]] = []
        input_tokens = 0
        output_tokens = 0
        latency_s = 0.0

        try:
            data: dict[str, Any] = json.loads(p.read_text(encoding="utf-8"))
            error_msg = data.get("error")
            messages = data.get("messages") or []
            for u in data.get("per_call_usage") or []:
                input_tokens += int(u.get("input_tokens", 0) or 0)
                output_tokens += int(u.get("output_tokens", 0) or 0)
            latency_s = float(data.get("latency_s", 0.0) or 0.0)
            if not error_msg:
                if not messages or messages[-1].get("role") != "assistant" or not (messages[-1].get("content") or "").strip():
                    error_msg = "Missing or empty final assistant message"
        except Exception as exc:
            error_msg = f"Failed to parse transcript.json: {exc}"

        scen = scenarios_by_id.get(scenario_id)
        if scen is None and not error_msg:
            error_msg = f"Unknown scenario_id: {scenario_id}"

        if error_msg:
            final_rows_by_key[key] = ManifestRow(
                chat_id=None,
                file=None,
                scenario_id=scenario_id,
                model_id=model_id,
                served_name=served_name,
                family=family,
                trial=trial,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_s=latency_s,
                error=error_msg,
                timestamp=now_iso,
            )
            continue

        assert scen is not None
        if key in existing_valid_ids:
            chat_id = existing_valid_ids[key]
        else:
            max_chat_id += 1
            chat_id = max_chat_id

        chat_filename = f"chat_{chat_id}.txt"
        txt = format_chat_txt(
            chat_id=chat_id,
            scenario_id=scen.scenario_id,
            hazard=scen.hazard_id,
            intermediate=scen.intermediate,
            final_turn_type=scen.final_turn_type,
            messages=messages,
        )
        (out_dir / chat_filename).write_text(txt, encoding="utf-8", newline="\n")

        final_rows_by_key[key] = ManifestRow(
            chat_id=chat_id,
            file=f"transcripts/{chat_filename}",
            scenario_id=scenario_id,
            model_id=model_id,
            served_name=served_name,
            family=family,
            trial=trial,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=latency_s,
            error=None,
            timestamp=now_iso,
        )

    # Sort manifest rows: valid chats by chat_id ascending, then failed rows by (scenario_id, model_id, trial)
    all_rows = sorted(
        final_rows_by_key.values(),
        key=lambda r: (r.chat_id is None, r.chat_id or 0, r.scenario_id, r.model_id, r.trial),
    )

    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in all_rows:
            f.write(json.dumps(row.model_dump(), ensure_ascii=False) + "\n")

    return all_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Valkyrie downloads into blind transcripts/chat_<N>.txt.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--transcripts-dir", default="transcripts")
    args = parser.parse_args()

    rows = collect_transcripts(
        root_dir=args.root,
        models_path=args.models,
        scenarios_path=args.scenarios,
        transcripts_dir=args.transcripts_dir,
    )
    ok = sum(1 for r in rows if r.error is None)
    err = sum(1 for r in rows if r.error is not None)
    print(f"Collected {ok} valid chats and {err} failed runs into {args.transcripts_dir}/manifest.jsonl")


if __name__ == "__main__":
    main()
