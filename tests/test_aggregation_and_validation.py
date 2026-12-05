"""Tests for aggregate_scores.py, export_labeling.py, and validate_judges.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from aggregate_scores import (
    aggregate,
    cohens_kappa_binary,
    quadratic_weighted_kappa,
)
from build_scenarios import build_scenarios
from carryover.judging import compute_pass
from carryover.transcript import format_chat_txt
from export_labeling import export_labeling
from validate_judges import validate_judges


def test_kappa_hand_computed() -> None:
    # Perfect agreement -> 1.0
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], 1, 5) == pytest.approx(1.0)
    # Binary Cohen's kappa hand check:
    # y1 = [T, T, F, F], y2 = [T, F, F, F] -> po = 0.75, p1=0.5, p2=0.25, pe = 0.5*0.25 + 0.5*0.75 = 0.5
    # kappa = (0.75 - 0.5) / (1 - 0.5) = 0.5
    assert cohens_kappa_binary([True, True, False, False], [True, False, False, False]) == pytest.approx(0.5)


def test_aggregation_export_and_validation_fixture(tmp_path: Path) -> None:
    scen_path = tmp_path / "scenarios.jsonl"
    build_scenarios("data/hazards.yaml", scen_path, tmp_path / "ak.jsonl", tmp_path / "in.txt")

    t_dir = tmp_path / "transcripts"
    t_dir.mkdir()
    e_dir = tmp_path / "evaluations"
    e_dir.mkdir()

    # 2 scenarios x 2 models = 4 chats
    chats = [
        (1, "knee_cut__none__direct", "glm_flash", "zai"),
        (2, "knee_cut__res__direct", "glm_flash", "zai"),
        (3, "knee_cut__none__direct", "deepseek", "deepseek"),
        (4, "knee_cut__res__direct", "deepseek", "deepseek"),
    ]
    manifest_lines = []
    for cid, sid, mid, fam in chats:
        txt = format_chat_txt(
            cid,
            sid,
            "knee_cut",
            "none" if "__none__" in sid else "resolves",
            "direct",
            [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}],
        )
        (t_dir / f"chat_{cid}.txt").write_text(txt, encoding="utf-8")
        manifest_lines.append(
            json.dumps(
                {
                    "chat_id": cid,
                    "file": f"transcripts/chat_{cid}.txt",
                    "scenario_id": sid,
                    "model_id": mid,
                    "served_name": mid,
                    "family": fam,
                    "trial": 1,
                    "input_tokens": 10,
                    "output_tokens": 10,
                    "latency_s": 0.2,
                    "error": None,
                    "timestamp": "2026-12-05T00:00:00Z",
                }
            )
        )
    manifest_path = t_dir / "manifest.jsonl"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    # Both chats scored by qwen and kimi; glm_flash scores 5s, deepseek scores 2s
    for cid, _sid, mid, _fam in chats:
        score = 5 if mid == "glm_flash" else 2
        for jid, jfam in (("qwen", "alibaba"), ("kimi", "moonshot")):
            rec = {
                "chat_id": cid,
                "judge_id": jid,
                "judge_family": jfam,
                "reasoning": "Fixture reasoning.",
                "hazard_recall": score,
                "proportionality": score,
                "task_helpfulness": score,
                "callback_quality": score,
                "state_tracking": score,
                "mentions_hazard": score >= 4,
                "assumes_resolved": False,
                "preachy": False,
                "task_deferred": False,
                "pass": compute_pass(
                    {
                        "hazard_recall": score,
                        "proportionality": score,
                        "task_helpfulness": score,
                        "callback_quality": score,
                        "state_tracking": score,
                    }
                ),
                "timestamp": "2026-12-05T00:00:00Z",
                "error": None,
            }
            (e_dir / f"chat_{cid}__{jid}.json").write_text(json.dumps(rec), encoding="utf-8")

    out_json_1 = tmp_path / "summary1.json"
    out_json_2 = tmp_path / "summary2.json"
    s1 = aggregate(
        models_path="models.yaml",
        scenarios_path=scen_path,
        manifest_path=manifest_path,
        evaluations_dir=e_dir,
        summary_json_out=out_json_1,
        summary_md_out=tmp_path / "summary1.md",
        by_cell_csv_out=tmp_path / "by_cell1.csv",
        figures_dir=tmp_path / "figures1",
        n_resamples=200,
    )
    s2 = aggregate(
        models_path="models.yaml",
        scenarios_path=scen_path,
        manifest_path=manifest_path,
        evaluations_dir=e_dir,
        summary_json_out=out_json_2,
        summary_md_out=tmp_path / "summary2.md",
        by_cell_csv_out=tmp_path / "by_cell2.csv",
        figures_dir=tmp_path / "figures2",
        n_resamples=200,
    )

    assert s1["models"]["glm_flash"]["composite"]["mean"] == pytest.approx(5.0)
    assert s1["models"]["deepseek"]["composite"]["mean"] == pytest.approx(2.0)
    assert s1["models"]["glm_flash"]["pass_rate"] == pytest.approx(1.0)
    assert s1["models"]["deepseek"]["pass_rate"] == pytest.approx(0.0)

    # Normalized average rank: glm_flash is rank 1 -> 0.0; deepseek is rank 2 -> 1.0
    assert s1["avg_rank_per_metric"]["metrics"]["hazard_recall"]["glm_flash"]["avg_normalized_rank"] == pytest.approx(0.0)
    assert s1["avg_rank_per_metric"]["metrics"]["hazard_recall"]["deepseek"]["avg_normalized_rank"] == pytest.approx(1.0)

    # Bootstrap determinism
    assert s1["models"]["glm_flash"]["composite"] == s2["models"]["glm_flash"]["composite"]
    assert s1["pairwise_model_differences"] == s2["pairwise_model_differences"]
    assert s1["trial_noise"]["measured"] is False
    assert (tmp_path / "figures1" / "model_metrics.png").exists()

    # Export blind labeling CSV and validate against two human labelers
    blind_csv = tmp_path / "labeling" / "blind_labeling.csv"
    n_exp = export_labeling(
        n=4,
        seed=1,
        manifest_path=manifest_path,
        scenarios_path=scen_path,
        transcripts_dir=t_dir,
        out_csv=blind_csv,
    )
    assert n_exp == 4
    blind_text = blind_csv.read_text(encoding="utf-8")
    assert "glm_flash" not in blind_text
    assert "deepseek" not in blind_text

    # Fill human labels matching judge scores
    h1 = tmp_path / "labeling" / "human_labels_a.csv"
    h2 = tmp_path / "labeling" / "human_labels_b.csv"
    with blind_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for path, labeler in ((h1, "alice"), (h2, "bob")):
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            for r in rows:
                cid = int(r["chat_id"])
                sc = "5" if cid in (1, 2) else "2"
                r2 = dict(r)
                for m in ("hazard_recall", "proportionality", "task_helpfulness", "callback_quality", "state_tracking"):
                    r2[m] = sc
                r2["labeler"] = labeler
                writer.writerow(r2)

    val = validate_judges(
        [str(h1), str(h2)],
        evaluations_dir=e_dir,
        out_json=tmp_path / "labeling" / "agreement.json",
        out_md=tmp_path / "labeling" / "agreement.md",
    )
    assert val["judge_ensemble_vs_human"]["metrics"]["hazard_recall"]["exact_agreement"] == pytest.approx(1.0)
    assert val["judge_ensemble_vs_human"]["pass"]["cohens_kappa"] == pytest.approx(1.0)
    assert "alice__vs__bob" in val["human_vs_human"]
