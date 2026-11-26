# How to Actually Fine-Tune `laya-multilingual` on a Mac: From 0% Rejection Rubber-Stamp to Calibrated Atomic Policy Checks

*An Engineering Field Guide to Training Non-Autoregressive Decision Models for Enterprise Workflows*

- **Code, Benchmark & Scripts (GitHub):** [https://github.com/seeyonai/laya-atomic-policy](https://github.com/seeyonai/laya-atomic-policy)
- **Fine-Tuned Weights (Hugging Face):** [https://huggingface.co/SeeyonAI/laya-multilingual-atomic-policy-zh](https://huggingface.co/SeeyonAI/laya-multilingual-atomic-policy-zh)

---

## 1. Why Use a Decision Model Instead of an LLM?

Most enterprise AI pipelines today use a generative Large Language Model (LLM) as a universal hammer—even when the actual business step is a closed, typed decision:

* *"Which team owns this ticket?"* (`choice`)
* *"How severe is this incident on a 0–3 rubric?"* (`score`)
* *"Does this submitted request satisfy the applicable policy requirements?"* (`noul` — calibrated `P(true)`)

Using a 7B–32B autoregressive LLM to emit `"approve"` or `"reject"` token-by-token has three well-known operational costs:
1. **Latency & compute**: Prefilling a long policy and decoding JSON takes hundreds of milliseconds to seconds on datacenter GPUs.
2. **Uncalibrated probabilities**: Post-RLHF / post-DPO generative models sharpen token logits, making raw token probabilities poor indicators of whether the model is actually right.
3. **Format & prose drift**: Even with constrained decoding, you are paying generative compute for a classification boundary.

**Non-autoregressive "System 1" decision engines** such as [Laya](https://github.com/NandhaKishorM/laya) (`convaiinnovations/laya`, Apache 2.0) invert this design. Built on bidirectional encoders (`ModernBERT-large` at 421M parameters for English; `mmBERT-base` at **322M parameters** for 100+ languages in `laya-multilingual`) topped with a lightweight 2-layer decision transformer and scoring head, Laya evaluates **one or dozens of typed questions in a single forward pass**:

* **0 generated tokens** — logits are read directly at option markers;
* **30–70 ms per decision** on a laptop GPU (Apple Silicon MPS or an entry-level T4);
* **Temperature-calibrated probabilities** designed to drive an explicit `auto` vs. `human/LLM review` gate.

There is just one catch—and if your team evaluates `laya-multilingual` out of the box without knowing it, you will throw the model away on day one.

> **Important:** Shipped Laya checkpoints are fast bases to specialize, not zero-shot domain judges. On structured non-English policy and compliance checks, zero-shot `laya-multilingual` behaves as a **100% rubber-stamp**.

---

## 2. The Zero-Shot Surprise: A 97%-Confident Rubber-Stamp

Before training anything, we built a **92-case, three-tier Chinese enterprise policy benchmark** (zero overlap between tiers) to test whether `laya-multilingual` could verify structured workflow submissions against written rules:

| Benchmark Tier | Cases | Ground-Truth Split | What It Tests |
| :--- | :---: | :---: | :--- |
| **Tier 1 — Standard Workflow Checks** | 40 | 20 Approve / 20 Reject (50%) | 20 workflow families (expense, procurement, leave, vendor onboarding, IT access, etc.), 3 explicit threshold/equality rules per form |
| **Tier 2 — Unseen Exception Templates** | 32 | 16 Approve / 16 Reject (50%) | Held-out workflow templates with **written exception clauses** (e.g., a signed waiver overrides one specific cap, while another violation must still be rejected) |
| **Tier 3 — Multi-Stage Realistic Forms** | 20 | 16 Approve / 4 Reject (80%) | Realistic multi-stage enterprise forms with prior sign-off histories, unsigned future stages, attachment lists, and multi-clause policies |

Here is what **zero-shot `laya-multilingual`** produced out of the box:

| Benchmark Tier | Zero-Shot Accuracy | False Approves (`FP`) | False Rejects (`FN`) | Mean Confidence | ECE *(lower = better)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tier 1 (Standard, 40)** | 50.0% (20/40) | **20 / 20** | 0 / 20 | 0.970 | 0.470 |
| **Tier 2 (Exceptions, 32)** | 50.0% (16/32) | **16 / 16** | 0 / 16 | 0.986 | 0.486 |
| **Tier 3 (Realistic Forms, 20)** | **80.0%** (16/20) | **4 / 4** | 0 / 16 | 0.961 | 0.189 |

Look closely at the **Tier 3** row. If an engineer only checked overall accuracy on realistic business traffic—where 80% of submissions are compliant—zero-shot `laya-multilingual` would appear to score **"80.0% accuracy!"**

In reality, the model **approved 92 out of 92 forms** with ~97% confidence (`FP = 100%` of all violations, `FN = 0`). It caught **zero** bad submissions.

**Training Lesson #1: Never evaluate an approval or guardrail model on accuracy alone.** Always report **False Approves (`FP`), False Rejects (`FN`), Expected Calibration Error (`ECE`), and the majority-class baseline** side by side.

---

## 3. How to Fine-Tune on Apple Silicon (MPS) in ~6 Minutes

Fine-tuning a 322M bidirectional encoder does not require a GPU cluster. An Apple Silicon Mac (M-series with Unified Memory, running PyTorch's `mps` Metal backend) or a single consumer GPU can run full-parameter fine-tuning of `laya-multilingual` in **6 to 10 minutes**.

Four implementation details separate a clean, fast run from a collapsed model or unnecessary disk churn:

### 3.1 Shape Yes/No Decisions as `noul`, Not Boolean `choice` Keys
In Laya, `choice` option keys are rendered verbatim into the sequence. Using `"yes"` / `"no"` or `"true"` / `"false"` as `choice` keys triggers pretrained lexical priors that fight your option descriptions—especially under negation. Always model binary compliance/approval decisions with Laya's native **`noul`** primitive (`criteria: {"false": "...", "true": "..."}`, `expected: true | false`).

### 3.2 Size Your Run in Optimizer Updates, Not Epochs
`laya-train`'s default batch configuration (`micro_batch=8, grad_accum=8`, effective batch `64`) is tuned for 6,000+ training decisions (~350 optimizer updates over 4 epochs).

If you bring a domain dataset of **300–400 examples** and keep `effective_batch=64` for 4 epochs, the optimizer only steps **~20 times**. On a small update budget, the 2-layer decision head frequently gets stuck on the **`ln K` constant-logit plateau** (predicting the class prior for every input).
* **Rule of thumb**: Target **150–250 optimizer updates** by lowering `grad_accum` to `1` or `2` (`micro_batch=8, grad_accum=1` over 4 epochs on ~320 items = **160 updates**).
* **Objective choice**: When training on deterministic `0/1` ground-truth labels rather than soft teacher probability distributions, use `--loss soft-ce` rather than the noisy policy-gradient `rlcd` default—it converges faster and reaches higher argmax accuracy on hard labels.

### 3.3 Precision & Disk Hygiene on macOS
* **FP32 on MPS**: Because PyTorch's `GradScaler` is CUDA-only, `laya.train` automatically runs in **FP32** on `mps` with gradient checkpointing disabled (`checkpointing=False`). For a 322M model, FP32 weights + AdamW states take only ~6 GB of memory and avoid 25% activation-recomputation overhead.
* **Skip intermediate checkpoint bloat**: By default, `laya.train.finetune()` writes a full ~645 MB `checkpoint_latest/` copy after *every* epoch in addition to the final output directory (~1.3 GB total). Calling `laya.train.train_model(..., on_epoch_end=None)` (as `scripts/train.py` in this repository does by default) writes **zero** intermediate checkpoints and saves a single FP16 checkpoint at the end.

---

## 4. Iteration 1: Short Synthetic Rules (`v1`) — Huge In-Domain Gains, OOD Over-Rejection

In our first training run (**`v1`**), we trained for 4 epochs on **317 Chinese policy items** (drawn from short 3-rule workflow forms and synthetic exception/boundary puzzles, holding out 35 items for temperature scaling). Loss fell smoothly (`0.854 → 0.547 → 0.382 → 0.255`).

| Benchmark Tier | Zero-Shot | `v1` (Short Synthetic, 4 ep) | What Happened |
| :--- | :---: | :---: | :--- |
| **Tier 1 — Standard Workflows (40)** | 50.0% (`ECE 0.470`) | **95.0%** (`38/40`, **`ECE 0.054`**) | **+45.0 pts!** False approves dropped `20 → 1`; probabilities became genuinely calibrated (`Brier 0.029`). |
| **Tier 2 — Unseen Exceptions (32)** | 50.0% (`ECE 0.486`) | **75.0%** (`24/32`, `ECE 0.176`) | **+25.0 pts** on unseen workflow templates (`FP=4, FN=4`), but missed 4 valid exception waivers. |
| **Tier 3 — Multi-Stage Forms (20)** | 80.0%* (`FP=4, FN=0`) | **45.0%** (`9/20`, `FP=1, FN=10`) | Intercepted **3 of 4 real violations** (`FP: 4 → 1`), but falsely rejected **10 of 16 valid forms** (`FN=10`)! |

### Why did `v1` falsely reject 10 valid forms in Tier 3?
1. **Structural mismatch**: `v1` only saw compact 3-field synthetic records. When confronted with realistic multi-stage forms—containing `prior_approvals`, **unsigned future stages**, attachment filename arrays, and free-text summaries—the model treated unfamiliar complexity as a violation risk.
2. **Honest uncertainty**: On **8 of those 10 false rejects**, the calibrated model's confidence was only **`0.51 – 0.62`** (compared to **`0.967`** mean confidence on Tier 1!). The model was signaling *"I am out of distribution"*, which a naive `0.50` argmax cutoff turned into hard rejections.

---

## 5. Iteration 2: Contrastive Quads, the "Prose Shortcut" Trap, and Atomic Decomposition

To fix both the missed exception waivers in Tier 2 and the structural gap in Tier 3—**without touching or leaking any domain from Tier 3**—we designed **`v2`** around two structural ideas:

### Idea A: Multi-Stage Contrastive Quads (Data Engineering)
Across 12 independent workflow domains (strictly disjoint from Tier 3's forms), we synthesized multi-stage form skeletons (with prior approvals, unsigned future stages, and attachment lists) in **4-way minimal contrastive quads**:
1. **Standard Pass**: All current-stage rules, fields, and attachments satisfied.
2. **Missing Evidence Reject**: Identical form, minus one required attachment.
3. **Valid Written Waiver Pass**: Exceeds a general cap, but attaches the exact pre-approval waiver document named in the clause.
4. **Verbal Excuse Reject**: Exceeds the cap without a waiver, while the applicant writes *"Urgent project—please approve first, will supplement paperwork next week"* in the summary.

### Idea B: Monolithic vs. Per-Clause Atomic Decomposition (Task Architecture)
Asking a single-pass, zero-CoT encoder *"Should this entire multi-stage form be approved?"* forces two layers of attention to implicitly compute a multi-hop boolean conjunction:
$$\text{Approve} \iff C_1 \land C_2 \land C_3 \land \text{Attachments} \land \text{StageScope}$$
Instead of one monolithic question, Laya's architecture can score **$m$ atomic per-clause `noul` questions in a single batched pass** (`Does this submission satisfy Clause 1?`, `Clause 2?`, `Clause 3?`), leaving the deterministic `AND` reduction to application code.

### What `v2` Revealed: A Breakthrough AND a Textbook Trap

| Benchmark Tier & Readout Mode | Zero-Shot | `v1` | `v2` (4 ep) | `v2` Auto-Route Precision (`conf ≥ 0.80`) |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 1 — Standard Workflows (Monolithic)** | 50.0% | **95.0%** | **95.0%** (38/40) | **97.3% precision** at **92.5% auto-coverage** (37/40) |
| **Tier 2 — Unseen Exceptions (Monolithic)** | 50.0% | 75.0% | **84.4%** (27/32) | **94.1% precision** at **53.1% auto-coverage** (4 of 5 errors escalated!) |
| **Tier 3 — Realistic Forms (Monolithic)** | 80.0%* | 45.0% | **20.0%** (`FP=0, FN=16`) | *Collapsed — rejected 20/20 at ~0.99 conf!* |
| **Tier 3 — Realistic Forms (Atomic Clauses)** | — | — | **80.0%** (`FP=4, FN=0`) | *Eliminated all 16 false rejects on the **same weights**!* |

#### Lesson 1: Contrastive Quads Genuinely Teach Exception Logic (`Tier 2: 50% → 75% → 84.4%`)
On Tier 2's unseen exception templates, all 4 previously missed valid-waiver cases flipped from wrong to right (`FN: 4 → 0`, Brier cut in half from `0.212` to `0.115`). Four of the 5 remaining errors had low confidence (`0.61–0.69`), so gating at `conf ≥ 0.80` yielded **94.1% precision** on auto-decided cases.

#### Lesson 2: Why `v2` Monolithic Dropped to `20%` While Atomic Jumped to `80%` on the Exact Same Weights
Why did `v2` Monolithic reject all 16 valid forms in Tier 3 with `0.99` confidence?
Because the synthetic quad generator placed a **templated summary sentence** (*"All required fields, prior sign-offs, and attachments for the current stage are complete"*) on compliant quads, and *"not yet uploaded / please approve first"* on rejected quads!
* The **monolithic head** latched onto that surface prose shortcut: *"No magic summary phrase ⇒ Reject (`0.99`)"*.
* When evaluated via **Per-Clause Atomic questions** on the **exact same checkpoint**, the shortcut vanished immediately: **all 16 false rejections disappeared (`FN: 16 → 0`)**, and on real violations like a missing hotel invoice (`Tier 3 #3`) or a mismatched legal entity name (`Tier 3 #16`), the specific violated clause's probability visibly dropped to **`0.56` and `0.60`** (versus `0.85+` on satisfied clauses), triggering escalation under the `0.80` confidence gate.

#### Lesson 3: Watch Your Atomic Label Prior (`5:1` Positive Skew Shifts the `0.50` Boundary)
Out of 12 atomic clause labels in each quad, **10 are `True` (83.3%)**, shifting the overall `noul` training split across all 380 items to **62.6% positive** (`+0.52` log-odds shift). Subtracting that exact training log-odds prior $\ln(0.6263 / 0.3737)$ at inference (`--prior-pos-rate 0.6263` in `scripts/evaluate.py`) immediately drops both the missing-invoice and mismatched-entity clauses below `0.50` (**cutting `FP` in half from `4 → 2`, lowering `ECE` from `0.215 → 0.180`, and achieving `100.0%` precision on `conf ≥ 0.80` auto-routed forms**)!

---

## 6. Knowing the 322M Boundary: System 1 + System 2 Escalation

Two cases in Tier 3 remained high-confidence false approves even under atomic decomposition—marking the clean boundary where a 322M encoder should hand off to deterministic code or an LLM:

1. **Derived Ratio Arithmetic**: *"Banquet total ¥1,440 for 12 guests vs. policy cap of ¥80/person."* Pre-compute deterministic ratios, sums, budget remainders, and date intervals in code before calling the model.
2. **Disguised Legal Commitments in Prose**: A "Work Liaison Letter" whose body text quietly promises a contract unit-price adjustment. Escalate gray-zone and prose-heavy cases (`conf < 0.80`) to a second-pass 4B–8B reasoning model or human reviewer.

---

## 7. Seven Takeaways for Your Own Laya Fine-Tunes

| # | Rule | Why It Matters |
| :-: | :--- | :--- |
| **1** | **Never deploy `laya-multilingual` zero-shot on compliance tasks** | Out of the box, it rubber-stamps `true` at ~97% confidence (`FP = 100%`). Even 300 domain examples transform it. |
| **2** | **Use `noul` for binary checks and `--loss soft-ce` for hard labels** | Avoids lexical `"yes"/"no"` choice-key bias and converges cleaner than `rlcd` when you don't have soft teacher distributions. |
| **3** | **Budget 150–250 optimizer updates on small datasets** | Lower `grad_accum` (e.g., `micro_batch=8, grad_accum=1`, 4 epochs) so small datasets don't stall on the `ln K` prior plateau. |
| **4** | **Put long policies in `state`, keep `questions` concise** | `laya-multilingual` caps question/option tokens at `head_max_len=256`; stuffing policy text into `instructions` silently truncates it. |
| **5** | **Audit synthetic prose for templated shortcuts** | Never write *"all materials are complete"* only on positive synthetic rows—vary prose orthogonally to the label, or test on natural-prose OOD forms. |
| **6** | **Decompose multi-clause rules into atomic `noul` questions—and balance `1:1`** | Eliminates multi-hop conjunction bottlenecks and gives clause-level explainability, provided positive and negative clause labels are balanced (or prior-adjusted). |
| **7** | **Pre-compute arithmetic in code; gate on calibrated confidence** | Let deterministic code handle math/dates, let the 322M encoder auto-clear the `conf ≥ 0.80` majority in 50 ms, and escalate the gray zone. |
