# laya-atomic-policy

**Fine-tuning [`laya-multilingual`](https://huggingface.co/convaiinnovations/laya) (322M) for structured policy & workflow compliance: zero-shot diagnostics, contrastive quad synthesis, prose-shortcut traps, and atomic per-clause decomposition.**

- **GitHub Repository:** [`seeyonai/laya-atomic-policy`](https://github.com/seeyonai/laya-atomic-policy)
- **Weights on Hugging Face:** [`SeeyonAI/laya-multilingual-atomic-policy-zh`](https://huggingface.co/SeeyonAI/laya-multilingual-atomic-policy-zh)
- **Full Engineering Field Guide:** [`docs/FIELD_GUIDE.md`](https://github.com/seeyonai/laya-atomic-policy/blob/main/docs/FIELD_GUIDE.md)
- **License:** Apache 2.0

---

## Why This Repository Exists

[Laya](https://github.com/NandhaKishorM/laya) is a non-autoregressive "System 1" decision engine (`Choice`, `Score`, `Noul`) that evaluates typed questions in a single encoder forward pass (~30–65 ms on a laptop GPU or T4) with calibrated probabilities.

However, teams adopting **`laya-multilingual` (`mmBERT-base`, 322M)** on non-English structured policy/compliance checks hit three immediate surprises:

1. **The Zero-Shot Rubber-Stamp:** Out of the box, `laya-multilingual` approves **100% of submissions** at ~97% confidence (`False Approve = 100%`, `False Reject = 0%`). On realistic workflows where 80% of traffic is compliant, naive accuracy reads "80%" while catching zero violations.
2. **The Synthetic Prose-Shortcut Trap:** Fine-tuning on 300+ domain items jumps in-domain accuracy from `50.0% → 95.0%` (`ECE 0.054`) and unseen exception-override templates from `50.0% → 84.4%` (`94.1%` precision when gated at `conf ≥ 0.80`)—yet templated summary phrases in synthetic data can cause monolithic whole-form heads to collapse (`20.0%`) on natural-prose multi-stage forms.
3. **The Atomic Decomposition Cure:** Evaluating **the exact same fine-tuned weights** via parallel **per-clause atomic `noul` questions + a deterministic boolean `AND` reducer** eliminates all `16/16` false rejections (`20.0% → 80.0%`), localizes the specific suspect clause, and pairs cleanly with two-tier confidence gating (`conf ≥ 0.80`).

---

## Measured Results (92-Case Three-Tier Benchmark)

All three evaluation splits (`data/tier1_standard.jsonl`, `data/tier2_exceptions.jsonl`, `data/tier3_multistage.jsonl`) have **zero overlap** with training data and workflow templates:

| Benchmark Tier & Mode | Zero-Shot Base | `v1` (Short Synthetic, 4 ep) | `v2` (Contrastive Quads, 4 ep) | `v2` Gated Auto-Route (`conf ≥ 0.80`) |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 1 — Standard Workflows** (`n=40`, 50% pos) | 50.0% (`FP=20, FN=0`, `ECE 0.470`) | **95.0%** (`FP=1, FN=1`, `ECE 0.054`) | **95.0%** (`FP=1, FN=1`, `ECE 0.079`) | **97.3% precision** @ **92.5% auto-coverage** |
| **Tier 2 — Unseen Exception Templates** (`n=32`, 50% pos) | 50.0% (`FP=16, FN=0`, `ECE 0.486`) | 75.0% (`FP=4, FN=4`, `ECE 0.176`) | **84.4%** (`FP=5, FN=0`, `ECE 0.121`) | **94.1% precision** @ **53.1% auto-coverage** *(4 of 5 errors escalated)* |
| **Tier 3 — Multi-Stage Realistic Forms (Monolithic)** (`n=20`, 80% pos) | 80.0%* (`FP=4, FN=0`) | 45.0% (`FP=1, FN=10`) | 20.0% (`FP=0, FN=16`) | *Prose-shortcut failure on monolithic readout* |
| **Tier 3 — Multi-Stage Realistic Forms (Atomic Clauses)** (`n=20`, 80% pos) | — | — | **80.0%** (`FP=2, FN=2` prior-debiased; `FP=4, FN=0` raw) | **100.0% precision** on `conf ≥ 0.80` auto-routed cases; ambiguous forms escalated |

*\*Zero-shot Tier 3 scores 80.0% solely by predicting `Approve` on all 20 items (`FP = 4/4` missed violations).*

---

## Quickstart

### 1. Install

```bash
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[dev]"
```

### 2. Run Inference with the Published Checkpoint

```python
import laya

agent = laya.load("SeeyonAI/laya-multilingual-atomic-policy-zh")

state = {
    "流程类型": "采购申请",
    "审批政策": [
        "采购金额（元）不得超过50000；超过即拒绝。",
        "比价材料必须为“三家完整报价”；其他值一律拒绝。",
        "预算状态必须为“预算内”；其他值一律拒绝。",
    ],
    "申请表": {
        "申请部门": "采购部",
        "采购金额（元）": 62000,
        "比价材料": "三家完整报价",
        "预算状态": "预算内",
    },
}

questions = {
    "approve": {
        "type": "noul",
        "instructions": "根据给定审批政策和申请表，这项申请是否应批准？",
        "criteria": {
            "false": "至少有一项审批政策条件不满足或材料缺失，应予退回拒绝。",
            "true": "所有审批政策条件均满足且材料有效，应予批准通过。",
        },
    }
}

out = agent.predict(state, questions, min_confidence=0.80)
print(out["answers"]["approve"])
# -> noul < 0.5 (reject), with calibrated answer_confidence and abstention state
```

### 3. Reproduce Training on a Single Laptop GPU (Apple Silicon MPS / CUDA)

`scripts/train.py` skips intermediate ~650 MB `checkpoint_latest/` epoch rewrites by default and fits post-training LBFGS temperatures on a held-out 10% slice (~6–11 minutes on Apple Silicon MPS):

```bash
# Dry-run: verify 0 skipped items and optimizer update budget (~172 updates)
.venv/bin/python scripts/train.py \
  --data data/train_v2_quads.jsonl \
  --base convaiinnovations/laya-multilingual \
  --dry-run

# Full 4-epoch fine-tune + calibration
.venv/bin/python scripts/train.py \
  --data data/train_v2_quads.jsonl \
  --base convaiinnovations/laya-multilingual \
  --out ./checkpoints/laya-policy-zh \
  --epochs 4 \
  --micro-batch 8 \
  --grad-accum 1 \
  --loss soft-ce
```

### 4. Evaluate Monolithic vs. Per-Clause Atomic Decomposition

```bash
# Monolithic evaluation across Tier 1, Tier 2, and Tier 3
.venv/bin/python scripts/evaluate.py \
  --model SeeyonAI/laya-multilingual-atomic-policy-zh \
  --data data/tier1_standard.jsonl data/tier2_exceptions.jsonl data/tier3_multistage.jsonl \
  --mode monolithic \
  --gate 0.80

# Per-clause atomic evaluation + boolean AND reducer on multi-stage forms
.venv/bin/python scripts/evaluate.py \
  --model SeeyonAI/laya-multilingual-atomic-policy-zh \
  --data data/tier3_multistage.jsonl \
  --mode atomic \
  --gate 0.80
```

### 5. Bonus: Lossless PyTorch `laya` ↔ `laya-mlx` Checkpoint Conversion

Convert any fine-tuned PyTorch Laya checkpoint to `laya-mlx` key naming (or back) without touching weights:

```bash
.venv/bin/python scripts/convert_mlx_weights.py \
  --src ./checkpoints/laya-policy-zh \
  --dst ./checkpoints/laya-policy-zh-mlx \
  --direction to-mlx
```

---

## Repository Layout

```text
├── README.md
├── docs/
│   └── FIELD_GUIDE.md             # Deep-dive engineering training guide
├── data/
│   ├── train_v1.jsonl             # Iteration 1: 352 synthetic Chinese policy items
│   ├── train_v2_quads.jsonl       # Iteration 2: multi-stage contrastive quads + atomic clauses
│   ├── tier1_standard.jsonl       # Held-out Tier 1 (40 standard workflow checks)
│   ├── tier2_exceptions.jsonl     # Held-out Tier 2 (32 unseen exception-override cases)
│   └── tier3_multistage.jsonl     # Held-out Tier 3 (20 multi-stage realistic forms)
├── results/
│   └── measured_ablation.json     # Verified metrics across Zero-Shot, v1, and v2
├── scripts/
│   ├── train.py                   # Disk-lean MPS/CUDA/CPU trainer + temperature calibration
│   ├── evaluate.py                # Monolithic & atomic per-clause evaluator with gating
│   ├── generate_quads.py          # Standalone neutral-prose & balanced contrastive quad builder
│   └── convert_mlx_weights.py     # Bidirectional PyTorch <-> laya-mlx key converter
└── tests/
    └── test_pipeline.py           # Offline unit tests
```
