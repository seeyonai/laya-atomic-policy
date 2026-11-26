"""Unit tests for deterministic pre-computation, atomic reduction, prior debiasing, and weight key mapping."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from convert_mlx_weights import remap_key_to_mlx, remap_key_to_pytorch
from evaluate import adjust_prob_for_prior, enrich_numeric_facts, reduce_atomic_probabilities


def test_key_remapping_roundtrip():
    pytorch_keys = [
        "encoder.layers.0.attn.Wqkv.weight",
        "head.layers.0.self_attn.in_proj_weight",
        "head.layers.0.self_attn.in_proj_bias",
        "scorer.0.weight",
        "scorer.3.bias",
        "act_head.0.weight",
        "act_head.2.bias",
    ]
    for k in pytorch_keys:
        mlx_k = remap_key_to_mlx(k)
        back_k = remap_key_to_pytorch(mlx_k)
        assert back_k == k, f"Roundtrip mismatch: {k} -> {mlx_k} -> {back_k}"


def test_enrich_numeric_facts():
    state = {
        "表单字段": {
            "年度预算": "¥20,000.00",
            "已执行预算": "¥5,000.00",
            "本次申请": "¥2,000.00",
        },
        "明细项": [{"name": "A4", "quantity": 10, "unit": 150}, {"name": "Pen", "quantity": 25, "unit": 20}],
    }
    enriched = enrich_numeric_facts(state)
    assert "系统确定性预核算" in enriched
    assert "未超剩余预算" in enriched["系统确定性预核算"]["预算剩余额度核验"]
    assert enriched["系统确定性预核算"]["明细乘加自动核算合计"] == 2000.0


def test_atomic_boolean_reducer():
    ok, conf, viol = reduce_atomic_probabilities([0.92, 0.85, 0.88])
    assert ok is True
    assert abs(conf - 0.85) < 1e-6
    assert viol == []

    ok2, conf2, viol2 = reduce_atomic_probabilities([0.91, 0.28, 0.84])
    assert ok2 is False
    assert abs(conf2 - 0.72) < 1e-6
    assert viol2 == [1]


def test_prior_log_odds_adjustment():
    # Under a 5:1 (0.8333) positive training prior, raw p=0.56 corresponds to <0.50 after debiasing
    adj = adjust_prob_for_prior(0.56, 5.0 / 6.0)
    assert adj < 0.30
    assert abs(adjust_prob_for_prior(0.56, None) - 0.56) < 1e-9
