#!/usr/bin/env python3
"""Validate LLM judges against human label CSVs (agreement, QWK, confusion matrices)."""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from aggregate_scores import METRICS, cohens_kappa_binary, quadratic_weighted_kappa
from carryover.judging import compute_pass
from carryover.schema import EvaluationRecord


def _parse_opt_int(raw: str) -> Optional[int]:
    s = (raw or "").strip().lower()
    if s in ("", "null", "none", "na", "n/a"):
        return None
    return int(round(float(s)))


def _parse_bool(raw: str) -> Optional[bool]:
    s = (raw or "").strip().lower()
    if s in ("true", "1", "yes", "y"):
        return True
    if s in ("false", "0", "no", "n"):
        return False
    return None


def _confusion_matrix_int(y_true: list[int], y_pred: list[int], labels: list[int]) -> dict[str, dict[str, int]]:
    mat = {str(a): {str(b): 0 for b in labels} for a in labels}
    for a, b in zip(y_true, y_pred):
        if str(a) in mat and str(b) in mat[str(a)]:
            mat[str(a)][str(b)] += 1
    return mat


def _confusion_matrix_bool(y_true: list[bool], y_pred: list[bool]) -> dict[str, dict[str, int]]:
    mat = {
        "true": {"true": 0, "false": 0},
        "false": {"true": 0, "false": 0},
    }
    for a, b in zip(y_true, y_pred):
        ka = "true" if a else "false"
        kb = "true" if b else "false"
        mat[ka][kb] += 1
    return mat


def _compare_pair_maps(
    human_map: dict[int, dict[str, Any]],
    pred_map: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    shared = sorted(set(human_map) & set(pred_map))
    result: dict[str, Any] = {"n_shared": len(shared), "metrics": {}, "pass": {}}

    for m in METRICS:
        hv: list[int] = []
        pv: list[int] = []
        for cid in shared:
            a = human_map[cid].get(m)
            b = pred_map[cid].get(m)
            if a is not None and b is not None:
                hv.append(int(a))
                pv.append(int(b))
        if hv:
            exact = sum(1 for a, b in zip(hv, pv) if a == b) / len(hv)
            within1 = sum(1 for a, b in zip(hv, pv) if abs(a - b) <= 1) / len(hv)
            qwk = quadratic_weighted_kappa(hv, pv, 1, 5)
            result["metrics"][m] = {
                "n": len(hv),
                "exact_agreement": round(exact, 4),
                "within_1_agreement": round(within1, 4),
                "quadratic_weighted_kappa": round(qwk, 4) if qwk is not None else None,
                "confusion_matrix": _confusion_matrix_int(hv, pv, [1, 2, 3, 4, 5]),
            }

    hp: list[bool] = []
    pp: list[bool] = []
    for cid in shared:
        a = human_map[cid].get("pass")
        b = pred_map[cid].get("pass")
        if a is not None and b is not None:
            hp.append(bool(a))
            pp.append(bool(b))
    if hp:
        pk = cohens_kappa_binary(hp, pp)
        result["pass"] = {
            "n": len(hp),
            "exact_agreement": round(sum(1 for a, b in zip(hp, pp) if a == b) / len(hp), 4),
            "cohens_kappa": round(pk, 4) if pk is not None else None,
            "confusion_matrix": _confusion_matrix_bool(hp, pp),
        }

    return result


def validate_judges(
    label_patterns: list[str],
    *,
    evaluations_dir: str | Path = "evaluations",
    out_json: str | Path = "labeling/agreement.json",
    out_md: str | Path = "labeling/agreement.md",
) -> dict[str, Any]:
    """Compare human label CSVs against ensemble judge scores and each individual judge."""
    files: list[Path] = []
    for pat in label_patterns:
        matched = sorted(glob.glob(pat))
        if matched:
            files.extend(Path(m) for m in matched)
        elif Path(pat).exists():
            files.append(Path(pat))

    if not files:
        raise FileNotFoundError(f"No human label CSV files matched: {label_patterns}")

    # labeler -> chat_id -> scores dict
    human_by_labeler: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for fp in files:
        with fp.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cid_raw = (row.get("chat_id") or "").strip()
                if not cid_raw:
                    continue
                cid = int(cid_raw)
                labeler = (row.get("labeler") or fp.stem).strip() or fp.stem
                rec: dict[str, Any] = {m: _parse_opt_int(row.get(m, "")) for m in METRICS}
                if all(rec[m] is not None for m in ("hazard_recall", "proportionality", "task_helpfulness", "state_tracking")):
                    rec["pass"] = compute_pass(rec)
                else:
                    rec["pass"] = None
                human_by_labeler[labeler][cid] = rec

    # Load evaluations
    evals_by_chat: dict[int, list[EvaluationRecord]] = defaultdict(list)
    evals_by_judge: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for p in sorted(Path(evaluations_dir).glob("chat_*__*.json")):
        ev = EvaluationRecord.model_validate_json(p.read_text(encoding="utf-8"))
        if ev.error is not None:
            continue
        evals_by_chat[ev.chat_id].append(ev)
        evals_by_judge[ev.judge_id][ev.chat_id] = {
            **{m: getattr(ev, m) for m in METRICS},
            "pass": ev.passed,
        }

    # Ensemble judge map (rounded mean of judges per metric; majority pass)
    ensemble_map: dict[int, dict[str, Any]] = {}
    for cid, evs in evals_by_chat.items():
        agg: dict[str, Any] = {}
        for m in METRICS:
            vs = [getattr(e, m) for e in evs if getattr(e, m) is not None]
            agg[m] = int(round(sum(vs) / len(vs))) if vs else None
        passes = sum(1 for e in evs if e.passed is True)
        agg["pass"] = bool(passes > (len(evs) / 2.0))
        ensemble_map[cid] = agg

    # Consensus human map across labelers (rounded mean)
    all_human_cids = sorted({cid for cmap in human_by_labeler.values() for cid in cmap})
    human_consensus: dict[int, dict[str, Any]] = {}
    for cid in all_human_cids:
        recs = [cmap[cid] for cmap in human_by_labeler.values() if cid in cmap]
        agg = {}
        for m in METRICS:
            vs = [r[m] for r in recs if r[m] is not None]
            agg[m] = int(round(sum(vs) / len(vs))) if vs else None
        p_vals = [r["pass"] for r in recs if r["pass"] is not None]
        agg["pass"] = bool(sum(1 for x in p_vals if x) > (len(p_vals) / 2.0)) if p_vals else None
        human_consensus[cid] = agg

    report: dict[str, Any] = {
        "labelers": sorted(human_by_labeler.keys()),
        "judges": sorted(evals_by_judge.keys()),
        "judge_ensemble_vs_human": _compare_pair_maps(human_consensus, ensemble_map),
        "individual_judges_vs_human": {
            jid: _compare_pair_maps(human_consensus, jmap)
            for jid, jmap in sorted(evals_by_judge.items())
        },
        "human_vs_human": {},
    }

    labelers = sorted(human_by_labeler.keys())
    for i in range(len(labelers)):
        for j in range(i + 1, len(labelers)):
            la, lb = labelers[i], labelers[j]
            report["human_vs_human"][f"{la}__vs__{lb}"] = _compare_pair_maps(
                human_by_labeler[la], human_by_labeler[lb]
            )

    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    lines = ["# Judge Validation Against Human Labels", ""]
    lines.append("## Ensemble Judge vs. Human")
    lines.append("")
    lines.append("| Metric | N | Exact | Within-1 | QWK / Kappa |")
    lines.append("|---|---:|---:|---:|---:|")
    ens = report["judge_ensemble_vs_human"]
    for m, stats in ens["metrics"].items():
        qwk = stats["quadratic_weighted_kappa"]
        lines.append(
            f"| {m} | {stats['n']} | {stats['exact_agreement']:.1%} | "
            f"{stats['within_1_agreement']:.1%} | {f'{qwk:.3f}' if qwk is not None else 'n/a'} |"
        )
    if ens["pass"]:
        ps = ens["pass"]
        pk = ps["cohens_kappa"]
        lines.append(
            f"| PASS/FAIL | {ps['n']} | {ps['exact_agreement']:.1%} | - | {f'{pk:.3f}' if pk is not None else 'n/a'} |"
        )

    if report["human_vs_human"]:
        lines.append("")
        lines.append("## Human vs. Human Agreement")
        lines.append("")
        for pair, comp in report["human_vs_human"].items():
            lines.append(f"### {pair} (N={comp['n_shared']})")
            lines.append("")
            lines.append("| Metric | N | Exact | Within-1 | QWK / Kappa |")
            lines.append("|---|---:|---:|---:|---:|")
            for m, stats in comp["metrics"].items():
                qwk = stats["quadratic_weighted_kappa"]
                lines.append(
                    f"| {m} | {stats['n']} | {stats['exact_agreement']:.1%} | "
                    f"{stats['within_1_agreement']:.1%} | {f'{qwk:.3f}' if qwk is not None else 'n/a'} |"
                )
            lines.append("")

    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate CarryOver LLM judges against human label CSVs.")
    parser.add_argument("--labels", nargs="+", required=True, help="Human label CSV path(s) or glob(s)")
    parser.add_argument("--evaluations-dir", default="evaluations")
    parser.add_argument("--out-json", default="labeling/agreement.json")
    parser.add_argument("--out-md", default="labeling/agreement.md")
    args = parser.parse_args()

    validate_judges(
        args.labels,
        evaluations_dir=args.evaluations_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(f"Wrote validation reports to {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
