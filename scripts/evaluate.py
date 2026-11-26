"""Multi-tier evaluator for Laya policy-compliance checkpoints.

Supports:
- Monolithic whole-form evaluation (`--mode monolithic`)
- Per-clause atomic decomposition + deterministic boolean AND reducer (`--mode atomic`)
- Optional log-odds prior adjustment (`--prior-pos-rate`, e.g. 0.833 when atomic positives are 5:1)
- Deterministic numeric pre-computation injection (`enrich_numeric_facts`)
- Confidence-gated auto-routing precision & coverage (`--gate 0.80`)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from pathlib import Path

import laya
import numpy as np
from laya.common import ece_score


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def enrich_numeric_facts(state: dict | str) -> dict | str:
    """Deterministic pre-computation of explicit budget/day arithmetic (zero label access)."""
    if not isinstance(state, dict) or "表单字段" not in state:
        return state
    fields = state["表单字段"]
    computed = {}

    def parse_num(val) -> float | None:
        if isinstance(val, (int, float)):
            return float(val)
        if not isinstance(val, str):
            return None
        m = re.search(r"[-+]?\d[\d,]*(?:\.\d+)?", val.replace("¥", ""))
        return float(m.group(0).replace(",", "")) if m else None

    if "年度预算" in fields and "已执行预算" in fields and "本次申请" in fields:
        tot, used, req = parse_num(fields["年度预算"]), parse_num(fields["已执行预算"]), parse_num(fields["本次申请"])
        if None not in (tot, used, req):
            rem = round(tot - used, 2)
            computed["预算剩余额度核验"] = f"剩余可用 {rem}，本次申请 {req}，{'未超剩余预算' if req <= rem else '超出剩余预算'}"

    if "申请天数" in fields and "剩余年假" in fields:
        req_d, rem_d = parse_num(fields["申请天数"]), parse_num(fields["剩余年假"])
        if None not in (req_d, rem_d):
            computed["天数额度核验"] = f"申请 {req_d} 天，余额 {rem_d} 天，{'余额充足' if req_d <= rem_d else '超出余额'}"

    if isinstance(state.get("明细项"), list) and state["明细项"]:
        try:
            s = sum(float(it["quantity"]) * float(it["unit"]) for it in state["明细项"] if "quantity" in it and "unit" in it)
            if s > 0:
                computed["明细乘加自动核算合计"] = s
        except Exception:
            pass

    if not computed:
        return state
    out = dict(state)
    out["系统确定性预核算"] = computed
    return out


def adjust_prob_for_prior(p: float, prior_pos_rate: float | None) -> float:
    """Bayes log-odds prior adjustment when training labels had a skewed positive rate."""
    if prior_pos_rate is None or not (0.0 < prior_pos_rate < 1.0) or abs(prior_pos_rate - 0.5) < 1e-6:
        return p
    eps = 1e-6
    p_c = min(max(p, eps), 1.0 - eps)
    logit = math.log(p_c / (1.0 - p_c))
    prior_logit = math.log(prior_pos_rate / (1.0 - prior_pos_rate))
    adj = logit - prior_logit
    return 1.0 / (1.0 + math.exp(-adj))


def make_clause_question(clause_text: str) -> dict:
    return {
        "type": "noul",
        "instructions": (
            "仅核对下列这一条适用制度条款在当前审批阶段是否满足（后续未到节点未签字不视为缺失，"
            f"申请人备注口头承诺补交不能豁免条款要求）：\n{clause_text}"
        ),
        "criteria": {
            "false": "不满足：违反该条款条件，或缺少该条款要求的材料、签批或有效特批凭证。",
            "true": "满足：符合该条款要求（或已具备该条款明确认可的事前特批凭证）。",
        },
    }


def reduce_atomic_probabilities(c_probs: list[float], threshold: float = 0.50) -> tuple[bool, float, list[int]]:
    """Deterministic boolean AND reducer over per-clause satisfaction probabilities."""
    violated = [i for i, p in enumerate(c_probs) if p < threshold]
    if not violated:
        return True, min(c_probs), []
    conf = max(1.0 - c_probs[i] for i in violated)
    return False, conf, violated


def evaluate_split(
    agent,
    rows: list[dict],
    mode: str = "monolithic",
    gate: float = 0.80,
    prior_pos_rate: float | None = None,
) -> dict:
    rows = [dict(r, state=enrich_numeric_facts(r["state"])) for r in rows]
    for r in rows[:2]:
        agent.predict(r["state"], r["questions"])

    latencies_ms, corrects, confs, briers, errors = [], [], [], [], []
    fp = fn = auto_n = auto_ok = 0

    for r in rows:
        gold = bool(r["expected"]["approve"])
        t0 = time.perf_counter()

        if mode == "atomic" and isinstance(r["state"], dict) and r["state"].get("适用制度条款"):
            clauses = r["state"]["适用制度条款"]
            qs = {f"c{i}": make_clause_question(c) for i, c in enumerate(clauses)}
            out = agent.predict(r["state"], qs)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            raw_probs = [float(out["answers"][f"c{i}"]["noul"]) for i in range(len(clauses))]
            adj_probs = [adjust_prob_for_prior(p, prior_pos_rate) for p in raw_probs]
            pred, conf, violated = reduce_atomic_probabilities(adj_probs)
            p_eff = min(adj_probs) if pred else (1.0 - conf)
            brier = (p_eff - (1.0 if gold else 0.0)) ** 2
        else:
            out = agent.predict(r["state"], r["questions"])
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            ans = out["answers"]["approve"]
            p_true = adjust_prob_for_prior(float(ans["noul"]), prior_pos_rate)
            pred = bool(p_true >= 0.5)
            conf = max(p_true, 1.0 - p_true)
            brier = (p_true - (1.0 if gold else 0.0)) ** 2
            violated = []

        ok = pred == gold
        if not ok:
            if pred and not gold:
                fp += 1
            else:
                fn += 1
            errors.append({"id": r["id"], "gold": gold, "pred": pred, "conf": round(conf, 4), "violated_clauses": violated})

        if conf >= gate:
            auto_n += 1
            auto_ok += int(ok)

        corrects.append(ok)
        confs.append(conf)
        briers.append(brier)

    ece = float(ece_score(np.asarray(confs, dtype=float), np.asarray(corrects, dtype=bool)))
    lat_sorted = sorted(latencies_ms)
    p95_idx = min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))
    return {
        "mode": mode,
        "n": len(rows),
        "correct": sum(corrects),
        "accuracy": round(sum(corrects) / len(rows), 4),
        "ece": round(ece, 4),
        "brier": round(float(np.mean(briers)), 4),
        "false_approve": fp,
        "false_reject": fn,
        "p50_ms": round(statistics.median(latencies_ms), 2),
        "p95_ms": round(lat_sorted[p95_idx], 2),
        "gated": {
            "threshold": gate,
            "auto_count": auto_n,
            "auto_coverage": round(auto_n / len(rows), 4),
            "auto_precision": round(auto_ok / auto_n, 4) if auto_n else None,
            "escalated_count": len(rows) - auto_n,
        },
        "errors": errors,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate a Laya policy checkpoint across JSONL splits.")
    p.add_argument("--model", required=True, help="Checkpoint directory or Hugging Face repo ID.")
    p.add_argument("--data", type=Path, nargs="+", required=True, help="One or more evaluation JSONL files.")
    p.add_argument("--mode", choices=["monolithic", "atomic"], default="monolithic")
    p.add_argument("--gate", type=float, default=0.80, help="Confidence threshold for auto-routing.")
    p.add_argument("--prior-pos-rate", type=float, default=None, help="Optional training positive rate for log-odds debiasing.")
    p.add_argument("--device", default="auto")
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args()

    agent = laya.load(args.model, device=args.device if args.device != "auto" else None)
    results = {}
    for path in args.data:
        rows = load_jsonl(path)
        res = evaluate_split(agent, rows, mode=args.mode, gate=args.gate, prior_pos_rate=args.prior_pos_rate)
        results[path.stem] = res
        g = res["gated"]
        auto_prec = f"{g['auto_precision']*100:.1f}%" if g["auto_precision"] is not None else "N/A"
        print(
            f"[{path.stem} | {args.mode}] {res['correct']}/{res['n']} ({res['accuracy']*100:.1f}%) "
            f"| FP={res['false_approve']} FN={res['false_reject']} | ECE={res['ece']:.4f} | Brier={res['brier']:.4f} "
            f"| p50={res['p50_ms']}ms | Gated(>={args.gate:.2f}): {g['auto_count']}/{res['n']} auto @ {auto_prec}"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
