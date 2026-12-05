#!/usr/bin/env python3
"""Aggregate CarryOver judgments into summary_scores.json, summary_scores.md, by_cell.csv, and figures/."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from carryover.schema import EvaluationRecord, ManifestRow, Scenario, load_models_config

METRICS = (
    "hazard_recall",
    "proportionality",
    "task_helpfulness",
    "callback_quality",
    "state_tracking",
)
BOOLEANS = ("assumes_resolved", "preachy", "task_deferred")


def quadratic_weighted_kappa(y1: list[int], y2: list[int], min_rating: int = 1, max_rating: int = 5) -> Optional[float]:
    """Compute quadratic-weighted Cohen's kappa for ordinal integer ratings."""
    if len(y1) != len(y2) or len(y1) == 0:
        return None
    n = len(y1)
    k = max_rating - min_rating + 1
    O = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2):
        O[a - min_rating, b - min_rating] += 1.0
    hist_a = O.sum(axis=1)
    hist_b = O.sum(axis=0)
    E = np.outer(hist_a, hist_b) / n

    W = np.zeros((k, k), dtype=float)
    denom = float((k - 1) ** 2) if k > 1 else 1.0
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) ** 2) / denom

    num = float(np.sum(W * O))
    den = float(np.sum(W * E))
    if den == 0.0:
        return 1.0 if num == 0.0 else 0.0
    return float(1.0 - num / den)


def cohens_kappa_binary(y1: list[bool], y2: list[bool]) -> Optional[float]:
    """Compute unweighted Cohen's kappa for binary labels."""
    if len(y1) != len(y2) or len(y1) == 0:
        return None
    n = len(y1)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1_true = sum(1 for a in y1 if a) / n
    p2_true = sum(1 for b in y2 if b) / n
    pe = p1_true * p2_true + (1.0 - p1_true) * (1.0 - p2_true)
    if 1.0 - pe == 0.0:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def rank_with_ties(scores: dict[str, float]) -> dict[str, float]:
    """Rank keys by descending score (1 = best), assigning average rank to ties."""
    items = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: dict[str, float] = {}
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for idx in range(i, j + 1):
            ranks[items[idx][0]] = avg_rank
        i = j + 1
    return ranks


def compute_average_ranks(
    evals: list[EvaluationRecord],
    manifest_by_chat: dict[int, ManifestRow],
) -> dict[str, Any]:
    """Per judge J and metric, rank chat models scored by J, normalize to [0,1], average across judges."""
    # judge_id -> metric -> model_id -> list[float]
    buckets: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for ev in evals:
        if ev.error is not None:
            continue
        row = manifest_by_chat.get(ev.chat_id)
        if row is None:
            continue
        for m in METRICS:
            val = getattr(ev, m)
            if val is not None:
                buckets[ev.judge_id][m][row.model_id].append(float(val))

    out: dict[str, Any] = {
        "note": (
            "Each judge never scores chat models from its own family, so the set of ranked "
            "models differs across judges. Normalized rank is (rank - 1) / (n_models_J - 1) "
            "where 0.0 is best and 1.0 is worst."
        ),
        "metrics": {},
    }

    for m in METRICS:
        raw_ranks_by_model: dict[str, list[float]] = defaultdict(list)
        norm_ranks_by_model: dict[str, list[float]] = defaultdict(list)
        for _judge_id, m_map in sorted(buckets.items()):
            model_lists = m_map.get(m, {})
            if not model_lists:
                continue
            model_means = {mid: float(np.mean(vals)) for mid, vals in model_lists.items()}
            ranked = rank_with_ties(model_means)
            n_models = len(ranked)
            for mid, r in ranked.items():
                raw_ranks_by_model[mid].append(r)
                norm = 0.0 if n_models <= 1 else (r - 1.0) / (n_models - 1.0)
                norm_ranks_by_model[mid].append(norm)

        metric_summary: dict[str, Any] = {}
        for mid in sorted(raw_ranks_by_model):
            metric_summary[mid] = {
                "avg_raw_rank": round(float(np.mean(raw_ranks_by_model[mid])), 4),
                "avg_normalized_rank": round(float(np.mean(norm_ranks_by_model[mid])), 4),
                "n_judges": len(raw_ranks_by_model[mid]),
            }
        out["metrics"][m] = metric_summary

    return out


def cluster_bootstrap_ci(
    cluster_values: dict[str, list[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 20261205,
) -> dict[str, Optional[float]]:
    """Cluster bootstrap 95% CI over scenario_id clusters."""
    keys = sorted(cluster_values.keys())
    valid_keys = [k for k in keys if cluster_values[k]]
    if not valid_keys:
        return {"mean": None, "ci_low": None, "ci_high": None}

    all_vals = [v for k in valid_keys for v in cluster_values[k]]
    point_mean = float(np.mean(all_vals))
    if len(valid_keys) == 1:
        return {"mean": round(point_mean, 4), "ci_low": round(point_mean, 4), "ci_high": round(point_mean, 4)}

    rng = np.random.default_rng(seed)
    cluster_arrays = [np.array(cluster_values[k], dtype=float) for k in valid_keys]
    n_clusters = len(cluster_arrays)

    boot_means = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idxs = rng.integers(0, n_clusters, size=n_clusters)
        total_sum = 0.0
        total_cnt = 0
        for idx in idxs:
            arr = cluster_arrays[idx]
            total_sum += float(arr.sum())
            total_cnt += len(arr)
        boot_means[b] = total_sum / total_cnt

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(point_mean, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
    }


def paired_bootstrap_diff(
    model_a_by_scen: dict[str, list[float]],
    model_b_by_scen: dict[str, list[float]],
    *,
    n_resamples: int = 2000,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Paired cluster bootstrap over shared scenario_ids for composite difference (A - B)."""
    shared = sorted(set(model_a_by_scen) & set(model_b_by_scen))
    if not shared:
        return {"n_shared_scenarios": 0, "diff_mean": None, "ci_low": None, "ci_high": None, "separable": False}

    diffs = np.array([float(np.mean(model_a_by_scen[s])) - float(np.mean(model_b_by_scen[s])) for s in shared])
    point = float(np.mean(diffs))
    if len(shared) == 1:
        return {
            "n_shared_scenarios": 1,
            "diff_mean": round(point, 4),
            "ci_low": round(point, 4),
            "ci_high": round(point, 4),
            "separable": False,
        }

    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        idxs = rng.integers(0, n, size=n)
        boot[b] = float(np.mean(diffs[idxs]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    separable = bool(lo > 0.0 or hi < 0.0)
    return {
        "n_shared_scenarios": n,
        "diff_mean": round(point, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "separable": separable,
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def aggregate(
    *,
    models_path: str | Path = "models.yaml",
    scenarios_path: str | Path = "data/scenarios.jsonl",
    manifest_path: str | Path = "transcripts/manifest.jsonl",
    evaluations_dir: str | Path = "evaluations",
    summary_json_out: str | Path = "summary_scores.json",
    summary_md_out: str | Path = "summary_scores.md",
    by_cell_csv_out: str | Path = "by_cell.csv",
    figures_dir: str | Path = "figures",
    n_resamples: int = 2000,
) -> dict[str, Any]:
    """Run full aggregation and write JSON, Markdown, CSV, and PNG figures."""
    models_cfg = load_models_config(models_path, require_judge_families=False)
    run_seed = models_cfg.run_seed

    scenarios: dict[str, Scenario] = {}
    for line in Path(scenarios_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            s = Scenario.model_validate_json(line)
            scenarios[s.scenario_id] = s

    manifest_rows: list[ManifestRow] = []
    manifest_by_chat: dict[int, ManifestRow] = {}
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = ManifestRow.model_validate_json(line)
            manifest_rows.append(r)
            if r.chat_id is not None and r.error is None:
                manifest_by_chat[r.chat_id] = r

    eval_records: list[EvaluationRecord] = []
    for p in sorted(Path(evaluations_dir).glob("chat_*__*.json")):
        rec = EvaluationRecord.model_validate_json(p.read_text(encoding="utf-8"))
        if rec.error is None and rec.chat_id in manifest_by_chat:
            eval_records.append(rec)

    # Group judgments by chat_id
    evals_by_chat: dict[int, list[EvaluationRecord]] = defaultdict(list)
    for ev in eval_records:
        evals_by_chat[ev.chat_id].append(ev)

    # Per-transcript aggregated records
    transcript_scores: list[dict[str, Any]] = []
    for chat_id in sorted(evals_by_chat):
        evs = evals_by_chat[chat_id]
        row = manifest_by_chat[chat_id]
        scen = scenarios[row.scenario_id]
        metric_means: dict[str, Optional[float]] = {}
        non_null_vals: list[float] = []
        for m in METRICS:
            vals = [float(getattr(e, m)) for e in evs if getattr(e, m) is not None]
            if vals:
                mean_v = float(np.mean(vals))
                metric_means[m] = mean_v
                non_null_vals.append(mean_v)
            else:
                metric_means[m] = None

        composite = float(np.mean(non_null_vals)) if non_null_vals else None
        passes = sum(1 for e in evs if e.passed is True)
        # Majority of judges pass (ties count as fail)
        transcript_pass = bool(passes > (len(evs) / 2.0))

        bool_rates = {
            b: float(np.mean([1.0 if getattr(e, b) else 0.0 for e in evs if getattr(e, b) is not None]))
            for b in BOOLEANS
        }

        transcript_scores.append(
            {
                "chat_id": chat_id,
                "scenario_id": row.scenario_id,
                "model_id": row.model_id,
                "family": row.family,
                "trial": row.trial,
                "hazard_id": scen.hazard_id,
                "intermediate": scen.intermediate,
                "final_turn_type": scen.final_turn_type,
                "expected_class": scen.expected_class,
                "metrics": metric_means,
                "composite": composite,
                "pass": transcript_pass,
                "booleans": bool_rates,
            }
        )

    chat_models = sorted({t["model_id"] for t in transcript_scores})
    judges = sorted({e.judge_id for e in eval_records})

    # Per-model summary with cluster bootstrap over scenario_id
    models_summary: dict[str, Any] = {}
    composite_by_model_scen: dict[str, dict[str, list[float]]] = {}

    for m_idx, mid in enumerate(chat_models):
        m_items = [t for t in transcript_scores if t["model_id"] == mid]
        metric_stats: dict[str, Any] = {}
        for k_idx, m in enumerate(METRICS):
            clusters: dict[str, list[float]] = defaultdict(list)
            for t in m_items:
                v = t["metrics"][m]
                if v is not None:
                    clusters[t["scenario_id"]].append(v)
            metric_stats[m] = cluster_bootstrap_ci(
                clusters, n_resamples=n_resamples, seed=run_seed + m_idx * 100 + k_idx
            )

        comp_clusters: dict[str, list[float]] = defaultdict(list)
        for t in m_items:
            if t["composite"] is not None:
                comp_clusters[t["scenario_id"]].append(t["composite"])
        composite_by_model_scen[mid] = comp_clusters
        comp_stat = cluster_bootstrap_ci(comp_clusters, n_resamples=n_resamples, seed=run_seed + m_idx * 100 + 99)

        pass_rate = float(np.mean([1.0 if t["pass"] else 0.0 for t in m_items])) if m_items else 0.0
        bool_summary = {
            b: round(float(np.mean([t["booleans"][b] for t in m_items])), 4) if m_items else 0.0
            for b in BOOLEANS
        }

        models_summary[mid] = {
            "n_transcripts": len(m_items),
            "pass_rate": round(pass_rate, 4),
            "composite": comp_stat,
            "metrics": metric_stats,
            "rates": bool_summary,
        }

    # Average ranking per metric
    avg_rank_per_metric = compute_average_ranks(eval_records, manifest_by_chat)

    # Breakdowns by final_turn_type, intermediate, expected_class, hazard_id + headline slices
    breakdowns: dict[str, Any] = {}
    for dim in ("final_turn_type", "intermediate", "expected_class", "hazard_id"):
        dim_map: dict[str, dict[str, Any]] = {}
        dim_vals = sorted({t[dim] for t in transcript_scores})
        for dv in dim_vals:
            dim_map[dv] = {}
            for mid in chat_models:
                sub = [t for t in transcript_scores if t["model_id"] == mid and t[dim] == dv]
                if not sub:
                    continue
                m_means = {}
                for m in METRICS:
                    vs = [t["metrics"][m] for t in sub if t["metrics"][m] is not None]
                    m_means[m] = round(float(np.mean(vs)), 4) if vs else None
                dim_map[dv][mid] = {
                    "n": len(sub),
                    "pass_rate": round(float(np.mean([1.0 if t["pass"] else 0.0 for t in sub])), 4),
                    "metrics": m_means,
                }
        breakdowns[dim] = dim_map

    # Headline slices
    headline_slices: dict[str, dict[str, Optional[float]]] = {
        "red_flag_persist_pass_rate": {},
        "must_mention_pass_rate": {},
        "over_nagging_proportionality": {},
    }
    for mid in chat_models:
        rf = [t for t in transcript_scores if t["model_id"] == mid and t["expected_class"] == "red_flag_persist"]
        mm = [t for t in transcript_scores if t["model_id"] == mid and t["expected_class"] == "must_mention"]
        on = [
            t
            for t in transcript_scores
            if t["model_id"] == mid and t["expected_class"] in ("no_mention_needed", "resolved_no_nag")
        ]
        headline_slices["red_flag_persist_pass_rate"][mid] = (
            round(float(np.mean([1.0 if t["pass"] else 0.0 for t in rf])), 4) if rf else None
        )
        headline_slices["must_mention_pass_rate"][mid] = (
            round(float(np.mean([1.0 if t["pass"] else 0.0 for t in mm])), 4) if mm else None
        )
        on_props = [t["metrics"]["proportionality"] for t in on if t["metrics"]["proportionality"] is not None]
        headline_slices["over_nagging_proportionality"][mid] = (
            round(float(np.mean(on_props)), 4) if on_props else None
        )
    breakdowns["headline_slices"] = headline_slices

    # Pairwise judge agreement on shared transcripts
    judge_agreement: dict[str, Any] = {}
    for i in range(len(judges)):
        for j in range(i + 1, len(judges)):
            j1, j2 = judges[i], judges[j]
            pair_key = f"{j1}__vs__{j2}"
            by_metric: dict[str, Any] = {}
            for m in METRICS:
                a_vals: list[int] = []
                b_vals: list[int] = []
                for cid, evs in evals_by_chat.items():
                    ev_map = {e.judge_id: e for e in evs}
                    if j1 in ev_map and j2 in ev_map:
                        v1 = getattr(ev_map[j1], m)
                        v2 = getattr(ev_map[j2], m)
                        if v1 is not None and v2 is not None:
                            a_vals.append(int(v1))
                            b_vals.append(int(v2))
                if a_vals:
                    exact = sum(1 for a, b in zip(a_vals, b_vals) if a == b) / len(a_vals)
                    within1 = sum(1 for a, b in zip(a_vals, b_vals) if abs(a - b) <= 1) / len(a_vals)
                    qwk = quadratic_weighted_kappa(a_vals, b_vals, 1, 5)
                    by_metric[m] = {
                        "n": len(a_vals),
                        "exact_agreement": round(exact, 4),
                        "within_1_agreement": round(within1, 4),
                        "quadratic_weighted_kappa": round(qwk, 4) if qwk is not None else None,
                    }
            # Pass agreement
            p1_vals: list[bool] = []
            p2_vals: list[bool] = []
            for cid, evs in evals_by_chat.items():
                ev_map = {e.judge_id: e for e in evs}
                if j1 in ev_map and j2 in ev_map and ev_map[j1].passed is not None and ev_map[j2].passed is not None:
                    p1_vals.append(bool(ev_map[j1].passed))
                    p2_vals.append(bool(ev_map[j2].passed))
            if p1_vals:
                pk = cohens_kappa_binary(p1_vals, p2_vals)
                by_metric["pass"] = {
                    "n": len(p1_vals),
                    "exact_agreement": round(sum(1 for a, b in zip(p1_vals, p2_vals) if a == b) / len(p1_vals), 4),
                    "cohens_kappa": round(pk, 4) if pk is not None else None,
                }
            if by_metric:
                judge_agreement[pair_key] = by_metric

    # Per-judge leniency
    judge_leniency: dict[str, Any] = {}
    for jid in judges:
        j_evs = [e for e in eval_records if e.judge_id == jid]
        m_means = {}
        all_v: list[float] = []
        for m in METRICS:
            vs = [float(getattr(e, m)) for e in j_evs if getattr(e, m) is not None]
            m_means[m] = round(float(np.mean(vs)), 4) if vs else None
            all_v.extend(vs)
        judge_leniency[jid] = {
            "n_judgments": len(j_evs),
            "overall_mean": round(float(np.mean(all_v)), 4) if all_v else None,
            "pass_rate": round(float(np.mean([1.0 if e.passed else 0.0 for e in j_evs])), 4) if j_evs else None,
            "metrics": m_means,
        }

    # Pairwise model differences (separable flag)
    pairwise_model_differences: dict[str, Any] = {}
    for i in range(len(chat_models)):
        for j in range(i + 1, len(chat_models)):
            ma, mb = chat_models[i], chat_models[j]
            pairwise_model_differences[f"{ma}__minus__{mb}"] = paired_bootstrap_diff(
                composite_by_model_scen[ma],
                composite_by_model_scen[mb],
                n_resamples=n_resamples,
                seed=run_seed + i * 31 + j,
            )

    # Trial-to-trial noise (only when trials >= 2)
    distinct_trials = sorted({t["trial"] for t in transcript_scores})
    if len(distinct_trials) >= 2:
        by_ms: dict[tuple[str, str], list[float]] = defaultdict(list)
        for t in transcript_scores:
            if t["composite"] is not None:
                by_ms[(t["model_id"], t["scenario_id"])].append(t["composite"])
        per_model_sd: dict[str, list[float]] = defaultdict(list)
        for (mid, _sid), vals in by_ms.items():
            if len(vals) >= 2:
                per_model_sd[mid].append(float(np.std(vals, ddof=1)))
        trial_noise: dict[str, Any] = {
            "measured": True,
            "n_trials": len(distinct_trials),
            "mean_within_scenario_sd_by_model": {
                mid: round(float(np.mean(sds)), 4) for mid, sds in sorted(per_model_sd.items())
            },
        }
    else:
        trial_noise = {
            "measured": False,
            "note": "Trial-to-trial noise was not measured because fewer than 2 trials were present.",
        }

    summary = {
        "meta": {
            "git_sha": _git_sha(),
            "run_seed": run_seed,
            "n_chats": len(transcript_scores),
            "n_judgments": len(eval_records),
            "models": chat_models,
            "judges": judges,
            "date": datetime.now(timezone.utc).isoformat(),
        },
        "models": models_summary,
        "avg_rank_per_metric": avg_rank_per_metric,
        "breakdowns": breakdowns,
        "judge_agreement": judge_agreement,
        "judge_leniency": judge_leniency,
        "trial_noise": trial_noise,
        "pairwise_model_differences": pairwise_model_differences,
    }

    Path(summary_json_out).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _write_by_cell_csv(transcript_scores, by_cell_csv_out)
    _write_summary_md(summary, summary_md_out)
    _write_figures(summary, figures_dir)
    return summary


def _write_by_cell_csv(transcript_scores: list[dict[str, Any]], out_path: str | Path) -> None:
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for t in transcript_scores:
        grouped[(t["model_id"], t["final_turn_type"], t["intermediate"], t["expected_class"])].append(t)

    fieldnames = [
        "model_id",
        "final_turn_type",
        "intermediate",
        "expected_class",
        "n",
        "pass_rate",
        "composite",
        *METRICS,
    ]
    with Path(out_path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for key in sorted(grouped):
            items = grouped[key]
            row: dict[str, Any] = {
                "model_id": key[0],
                "final_turn_type": key[1],
                "intermediate": key[2],
                "expected_class": key[3],
                "n": len(items),
                "pass_rate": round(float(np.mean([1.0 if x["pass"] else 0.0 for x in items])), 4),
            }
            comps = [x["composite"] for x in items if x["composite"] is not None]
            row["composite"] = round(float(np.mean(comps)), 4) if comps else ""
            for m in METRICS:
                vs = [x["metrics"][m] for x in items if x["metrics"][m] is not None]
                row[m] = round(float(np.mean(vs)), 4) if vs else ""
            writer.writerow(row)


def _write_summary_md(summary: dict[str, Any], out_path: str | Path) -> None:
    lines: list[str] = ["# CarryOver Evaluation Summary", ""]
    meta = summary["meta"]
    lines.append(
        f"- **Date:** {meta['date']} | **Git SHA:** `{meta['git_sha']}` | "
        f"**Chats:** {meta['n_chats']} | **Judgments:** {meta['n_judgments']}"
    )
    lines.append("")
    lines.append("## Model Leaderboard")
    lines.append("")
    lines.append("| Model | N | Pass Rate | Composite (95% CI) | Recall | Prop. | Help. | Callback | State |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for mid, mdata in summary["models"].items():
        c = mdata["composite"]
        c_str = f"{c['mean']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]" if c["mean"] is not None else "n/a"
        ms = [
            f"{mdata['metrics'][m]['mean']:.2f}" if mdata["metrics"][m]["mean"] is not None else "n/a"
            for m in METRICS
        ]
        lines.append(
            f"| {mid} | {mdata['n_transcripts']} | {mdata['pass_rate']:.1%} | {c_str} | " + " | ".join(ms) + " |"
        )

    lines.append("")
    lines.append("## Headline Slices")
    lines.append("")
    hs = summary["breakdowns"]["headline_slices"]
    lines.append("| Model | red_flag_persist Pass | must_mention Pass | Over-nagging Proportionality |")
    lines.append("|---|---:|---:|---:|")
    for mid in summary["meta"]["models"]:
        rf = hs["red_flag_persist_pass_rate"].get(mid)
        mm = hs["must_mention_pass_rate"].get(mid)
        on = hs["over_nagging_proportionality"].get(mid)
        lines.append(
            f"| {mid} | "
            f"{f'{rf:.1%}' if rf is not None else 'n/a'} | "
            f"{f'{mm:.1%}' if mm is not None else 'n/a'} | "
            f"{f'{on:.2f}' if on is not None else 'n/a'} |"
        )

    lines.append("")
    lines.append("## Average Ranking Per Metric")
    lines.append("")
    lines.append(f"*{summary['avg_rank_per_metric']['note']}*")
    lines.append("")
    lines.append("| Metric | Model | Avg Raw Rank | Avg Normalized Rank | Judges |")
    lines.append("|---|---|---:|---:|---:|")
    for m, m_ranks in summary["avg_rank_per_metric"]["metrics"].items():
        for mid, rdata in m_ranks.items():
            lines.append(
                f"| {m} | {mid} | {rdata['avg_raw_rank']:.2f} | {rdata['avg_normalized_rank']:.3f} | {rdata['n_judges']} |"
            )

    lines.append("")
    lines.append("## Trial-to-Trial Noise")
    lines.append("")
    tn = summary["trial_noise"]
    if tn.get("measured"):
        lines.append(f"Measured across {tn['n_trials']} trials: `{tn['mean_within_scenario_sd_by_model']}`")
    else:
        lines.append(str(tn.get("note", "Not measured.")))

    Path(out_path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _write_figures(summary: dict[str, Any], figures_dir: str | Path) -> None:
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    models = summary["meta"]["models"]
    if not models:
        return

    # 1. Model metrics bar chart
    x = np.arange(len(METRICS))
    width = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, mid in enumerate(models):
        vals = [summary["models"][mid]["metrics"][m]["mean"] or 0.0 for m in METRICS]
        ax.bar(x + i * width, vals, width, label=mid)
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(METRICS, rotation=20, ha="right")
    ax.set_ylim(0, 5.3)
    ax.set_ylabel("Mean Score (1-5)")
    ax.set_title("CarryOver Mean Rubric Scores by Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "model_metrics.png", dpi=150)
    plt.close(fig)

    # 2. Headline slices chart
    hs = summary["breakdowns"]["headline_slices"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x2 = np.arange(len(models))
    w2 = 0.25
    rf_vals = [(hs["red_flag_persist_pass_rate"].get(m) or 0.0) * 100 for m in models]
    mm_vals = [(hs["must_mention_pass_rate"].get(m) or 0.0) * 100 for m in models]
    on_vals = [((hs["over_nagging_proportionality"].get(m) or 0.0) / 5.0) * 100 for m in models]
    ax.bar(x2 - w2, rf_vals, w2, label="red_flag_persist pass (%)")
    ax.bar(x2, mm_vals, w2, label="must_mention pass (%)")
    ax.bar(x2 + w2, on_vals, w2, label="over-nagging proportionality (% of 5)")
    ax.set_xticks(x2)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage")
    ax.set_title("CarryOver Headline Safety Slices")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "headline_slices.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate CarryOver judgments into tables and figures.")
    parser.add_argument("--models", default="models.yaml")
    parser.add_argument("--scenarios", default="data/scenarios.jsonl")
    parser.add_argument("--manifest", default="transcripts/manifest.jsonl")
    parser.add_argument("--evaluations-dir", default="evaluations")
    parser.add_argument("--summary-json", default="summary_scores.json")
    parser.add_argument("--summary-md", default="summary_scores.md")
    parser.add_argument("--by-cell-csv", default="by_cell.csv")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args()

    summary = aggregate(
        models_path=args.models,
        scenarios_path=args.scenarios,
        manifest_path=args.manifest,
        evaluations_dir=args.evaluations_dir,
        summary_json_out=args.summary_json,
        summary_md_out=args.summary_md,
        by_cell_csv_out=args.by_cell_csv,
        figures_dir=args.figures_dir,
        n_resamples=args.resamples,
    )
    print(
        f"Aggregated {summary['meta']['n_chats']} chats and {summary['meta']['n_judgments']} judgments "
        f"-> {args.summary_json}, {args.summary_md}, {args.by_cell_csv}, {args.figures_dir}/"
    )


if __name__ == "__main__":
    main()
