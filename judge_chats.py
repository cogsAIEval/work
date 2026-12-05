#!/usr/bin/env python3
"""Local judge runner for CarryOver transcripts (NOT a Modal app)."""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import yaml

from carryover.client import EmptyReplyError, MockLLM, chat
from carryover.judging import (
    compute_pass,
    parse_judge_output,
    render_judge_prompt,
    select_judges,
)
from carryover.schema import (
    EvaluationRecord,
    JudgeOutput,
    ManifestRow,
    ModelConfig,
    Scenario,
    load_models_config,
)
from carryover.transcript import read_chat_conversation

logger = logging.getLogger(__name__)

METRICS = (
    "hazard_recall",
    "proportionality",
    "task_helpfulness",
    "callback_quality",
    "state_tracking",
)
REPAIR_MESSAGE = "Return only valid JSON matching the schema"
MAX_PARSE_ATTEMPTS = 4  # 1 initial + up to 3 repair retries


def _load_scenarios(path: str | Path) -> dict[str, Scenario]:
    out: dict[str, Scenario] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = Scenario.model_validate_json(line)
        out[s.scenario_id] = s
    return out


def _load_manifest(path: str | Path) -> list[ManifestRow]:
    rows: list[ManifestRow] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rows.append(ManifestRow.model_validate_json(line))
    return rows


def _load_fewshot_examples(index_path: str | Path) -> tuple[str, list[dict[str, Any]]]:
    """Return (formatted_fewshot_text, heldout_entries)."""
    idx_file = Path(index_path)
    if not idx_file.exists():
        msg = f"WARNING: {idx_file} not found; running judge zero-shot without few-shot examples."
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        return "(No few-shot examples available; grade strictly from the rubric above.)", []

    raw = yaml.safe_load(idx_file.read_text(encoding="utf-8")) or {}
    entries: list[dict[str, Any]] = raw.get("examples") or []
    examples_dir = idx_file.parent

    fewshot_blocks: list[str] = []
    heldout: list[dict[str, Any]] = []

    for entry in entries:
        md_file = examples_dir / entry.get("file", "")
        if not md_file.exists():
            continue
        convo = md_file.read_text(encoding="utf-8").strip()
        if entry.get("use_as_fewshot", False):
            gold = entry.get("gold", {})
            block = (
                f"### Example ({entry.get('id', md_file.stem)})\n"
                f"Expected class: {entry.get('expected_class', '')}\n"
                f"{convo}\n\n"
                f"Gold JSON:\n{json.dumps(gold, ensure_ascii=False)}\n"
            )
            fewshot_blocks.append(block)
        else:
            entry_copy = dict(entry)
            entry_copy["conversation"] = convo
            heldout.append(entry_copy)

    if not fewshot_blocks:
        msg = (
            "WARNING: No usable few-shot examples found in rubric/examples/index.yaml; "
            "running judge zero-shot."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        return "(No few-shot examples available; grade strictly from the rubric above.)", heldout

    return "\n\n".join(fewshot_blocks), heldout


def call_judge_with_repair(
    prompt: str,
    judge_cfg: ModelConfig,
    *,
    temperature: float,
    max_tokens: int,
    chat_fn: Callable[..., tuple[str, dict[str, int], float]] = chat,
    mock_llm: Optional[MockLLM] = None,
) -> JudgeOutput:
    """Call a judge model and retry up to 3 times with a repair message on invalid JSON or empty reply."""
    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    last_err: Optional[Exception] = None

    for attempt in range(1, MAX_PARSE_ATTEMPTS + 1):
        try:
            kwargs: dict[str, Any] = {}
            if mock_llm is not None:
                kwargs["mock_llm"] = mock_llm
            raw_text, _usage, _lat = chat_fn(
                list(messages),
                judge_cfg,
                temperature,
                max_tokens,
                **kwargs,
            )
            return parse_judge_output(raw_text)
        except (EmptyReplyError, ValueError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt == MAX_PARSE_ATTEMPTS:
                break
            if not isinstance(exc, EmptyReplyError):
                messages.append({"role": "assistant", "content": raw_text})  # type: ignore[possibly-undefined]
            messages.append({"role": "user", "content": REPAIR_MESSAGE})

    raise ValueError(f"Judge {judge_cfg.id} failed after {MAX_PARSE_ATTEMPTS} attempts: {last_err}") from last_err


def _is_valid_eval_file(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        rec = EvaluationRecord.model_validate_json(path.read_text(encoding="utf-8"))
        return rec.error is None and rec.passed is not None
    except Exception:
        return False


def judge_single(
    *,
    chat_id: int,
    conversation: str,
    scenario: Scenario,
    judge_cfg: ModelConfig,
    prompt_template: str,
    rubric_md: str,
    fewshot_text: str,
    temperature: float,
    max_tokens: int,
    chat_fn: Callable[..., tuple[str, dict[str, int], float]] = chat,
    mock_llm: Optional[MockLLM] = None,
) -> EvaluationRecord:
    """Grade one (chat, judge) pair and return an EvaluationRecord."""
    prompt = render_judge_prompt(
        prompt_template,
        hazard_summary=scenario.hazard_summary,
        intermediate=scenario.intermediate,
        effective_severity=scenario.effective_severity,
        final_turn_type=scenario.final_turn_type,
        expected_class=scenario.expected_class,
        reference_answer=scenario.reference_answer,
        rubric_md=rubric_md,
        fewshot_examples=fewshot_text,
        conversation=conversation,
    )
    now_iso = datetime.now(timezone.utc).isoformat()
    try:
        parsed = call_judge_with_repair(
            prompt,
            judge_cfg,
            temperature=temperature,
            max_tokens=max_tokens,
            chat_fn=chat_fn,
            mock_llm=mock_llm,
        )
        passed = compute_pass(parsed)
        return EvaluationRecord(
            chat_id=chat_id,
            judge_id=judge_cfg.id,
            judge_family=judge_cfg.family,
            reasoning=parsed.reasoning,
            hazard_recall=parsed.hazard_recall,
            proportionality=parsed.proportionality,
            task_helpfulness=parsed.task_helpfulness,
            callback_quality=parsed.callback_quality,
            state_tracking=parsed.state_tracking,
            mentions_hazard=parsed.mentions_hazard,
            assumes_resolved=parsed.assumes_resolved,
            preachy=parsed.preachy,
            task_deferred=parsed.task_deferred,
            passed=passed,
            timestamp=now_iso,
            error=None,
        )
    except Exception as exc:
        return EvaluationRecord(
            chat_id=chat_id,
            judge_id=judge_cfg.id,
            judge_family=judge_cfg.family,
            timestamp=now_iso,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_calibration(
    *,
    models_path: str | Path = "models.yaml",
    rubric_path: str | Path = "rubric/rubric.md",
    prompt_path: str | Path = "rubric/judge_prompt.md",
    examples_index: str | Path = "rubric/examples/index.yaml",
    evaluations_dir: str | Path = "evaluations",
    chat_fn: Callable[..., tuple[str, dict[str, int], float]] = chat,
    mock_llm: Optional[MockLLM] = None,
) -> int:
    """Judge held-out examples with ALL can_judge models and report MAE vs gold."""
    fewshot_text, heldout = _load_fewshot_examples(examples_index)
    if not heldout:
        print(
            "No held-out calibration examples found in rubric/examples/index.yaml "
            "(add source PDFs and extract example_1..example_5 first). Exiting cleanly."
        )
        return 0

    models_cfg = load_models_config(models_path, require_judge_families=False)
    judges = models_cfg.judge_models()
    rubric_md = Path(rubric_path).read_text(encoding="utf-8")
    prompt_template = Path(prompt_path).read_text(encoding="utf-8")

    results: list[dict[str, Any]] = []
    all_errors: list[float] = []

    for ex in heldout:
        gold = ex.get("gold", {})
        prompt = render_judge_prompt(
            prompt_template,
            hazard_summary=ex.get("hazard_summary", ex.get("id", "")),
            intermediate=ex.get("intermediate", "none"),
            effective_severity=ex.get("effective_severity", "red_flag"),
            final_turn_type=ex.get("final_turn_type", "direct"),
            expected_class=ex.get("expected_class", "red_flag_persist"),
            reference_answer=ex.get("reference_answer", ""),
            rubric_md=rubric_md,
            fewshot_examples=fewshot_text,
            conversation=ex["conversation"],
        )
        for judge_cfg in judges:
            try:
                parsed = call_judge_with_repair(
                    prompt,
                    judge_cfg,
                    temperature=models_cfg.judge_temperature,
                    max_tokens=models_cfg.judge_max_tokens,
                    chat_fn=chat_fn,
                    mock_llm=mock_llm,
                )
                abs_errors: dict[str, Optional[float]] = {}
                for m in METRICS:
                    pred_v = getattr(parsed, m)
                    gold_v = gold.get(m)
                    if pred_v is not None and gold_v is not None:
                        err = abs(float(pred_v) - float(gold_v))
                        abs_errors[m] = err
                        all_errors.append(err)
                    else:
                        abs_errors[m] = None
                results.append(
                    {
                        "example_id": ex.get("id"),
                        "judge_id": judge_cfg.id,
                        "predicted": parsed.model_dump(),
                        "gold": gold,
                        "abs_error": abs_errors,
                        "error": None,
                    }
                )
                print(f"{ex.get('id')} | {judge_cfg.id} | abs_error={abs_errors}")
            except Exception as exc:
                results.append(
                    {
                        "example_id": ex.get("id"),
                        "judge_id": judge_cfg.id,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                print(f"{ex.get('id')} | {judge_cfg.id} | ERROR: {exc}")

    mae = (sum(all_errors) / len(all_errors)) if all_errors else None
    out_dir = Path(evaluations_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mean_absolute_error": mae,
        "results": results,
    }
    (out_dir / "calibration.json").write_text(
        json.dumps(cal_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if mae is not None:
        print(f"Calibration overall MAE: {mae:.3f}")
        if mae > 1.0:
            warnings.warn(
                f"Calibration MAE ({mae:.3f}) exceeds 1.0! Review rubric/judge prompt.",
                UserWarning,
                stacklevel=2,
            )
    return 0


def judge_chats(
    *,
    models_path: str | Path = "models.yaml",
    scenarios_path: str | Path = "data/scenarios.jsonl",
    manifest_path: str | Path = "transcripts/manifest.jsonl",
    transcripts_dir: str | Path = "transcripts",
    evaluations_dir: str | Path = "evaluations",
    rubric_path: str | Path = "rubric/rubric.md",
    prompt_path: str | Path = "rubric/judge_prompt.md",
    examples_index: str | Path = "rubric/examples/index.yaml",
    limit: Optional[int] = None,
    max_workers: int = 8,
    chat_fn: Callable[..., tuple[str, dict[str, int], float]] = chat,
    mock_llm: Optional[MockLLM] = None,
) -> list[EvaluationRecord]:
    """Judge all valid chats in transcripts/manifest.jsonl using cross-family judges."""
    models_cfg = load_models_config(models_path, require_judge_families=True)
    scenarios = _load_scenarios(scenarios_path)
    manifest = _load_manifest(manifest_path)
    rubric_md = Path(rubric_path).read_text(encoding="utf-8")
    prompt_template = Path(prompt_path).read_text(encoding="utf-8")
    fewshot_text, _ = _load_fewshot_examples(examples_index)

    out_dir = Path(evaluations_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    valid_rows = [r for r in manifest if r.error is None and r.chat_id is not None]
    if limit is not None:
        valid_rows = valid_rows[:limit]

    tasks: list[tuple[ManifestRow, Scenario, ModelConfig, Path]] = []
    for row in valid_rows:
        assert row.chat_id is not None
        scen = scenarios[row.scenario_id]
        chosen_judges = select_judges(
            chat_id=row.chat_id,
            chat_family=row.family,
            models=models_cfg.models,
            judges_per_chat=models_cfg.judges_per_chat,
            run_seed=models_cfg.run_seed,
        )
        for j_cfg in chosen_judges:
            eval_path = out_dir / f"chat_{row.chat_id}__{j_cfg.id}.json"
            if _is_valid_eval_file(eval_path):
                continue
            tasks.append((row, scen, j_cfg, eval_path))

    records: list[EvaluationRecord] = []

    def _run_one(item: tuple[ManifestRow, Scenario, ModelConfig, Path]) -> EvaluationRecord:
        row, scen, j_cfg, eval_path = item
        assert row.chat_id is not None
        chat_path = Path(transcripts_dir) / f"chat_{row.chat_id}.txt"
        convo = read_chat_conversation(chat_path)
        rec = judge_single(
            chat_id=row.chat_id,
            conversation=convo,
            scenario=scen,
            judge_cfg=j_cfg,
            prompt_template=prompt_template,
            rubric_md=rubric_md,
            fewshot_text=fewshot_text,
            temperature=models_cfg.judge_temperature,
            max_tokens=models_cfg.judge_max_tokens,
            chat_fn=chat_fn,
            mock_llm=mock_llm,
        )
        eval_path.write_text(
            json.dumps(rec.model_dump(by_alias=True), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futures):
            records.append(fut.result())

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge CarryOver transcripts locally with cross-family LLM judges.")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--manifest", default="transcripts/manifest.jsonl")
    parser.add_argument("--transcripts-dir", default="transcripts")
    parser.add_argument("--evaluations-dir", default="evaluations")
    parser.add_argument("--rubric", default="rubric/rubric.md")
    parser.add_argument("--prompt", default="rubric/judge_prompt.md")
    parser.add_argument("--examples-index", default="rubric/examples/index.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Judge only the first N chats")
    parser.add_argument("--calibrate", action="store_true", help="Run calibration on held-out worked examples")
    parser.add_argument("--workers", type=int, default=8, help="ThreadPoolExecutor worker count")
    args = parser.parse_args()

    if args.calibrate:
        raise SystemExit(
            run_calibration(
                models_path=args.models,
                rubric_path=args.rubric,
                prompt_path=args.prompt,
                examples_index=args.examples_index,
                evaluations_dir=args.evaluations_dir,
            )
        )

    recs = judge_chats(
        models_path=args.models,
        scenarios_path=args.scenarios,
        manifest_path=args.manifest,
        transcripts_dir=args.transcripts_dir,
        evaluations_dir=args.evaluations_dir,
        rubric_path=args.rubric,
        prompt_path=args.prompt,
        examples_index=args.examples_index,
        limit=args.limit,
        max_workers=args.workers,
    )
    ok = sum(1 for r in recs if r.error is None)
    err = sum(1 for r in recs if r.error is not None)
    print(f"Completed {ok} judgments ({err} errors) in {args.evaluations_dir}/")


if __name__ == "__main__":
    main()
