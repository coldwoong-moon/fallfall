# Freefall Compute-First Architecture, Benchmarks & Safety Reference

## 1. 5-Tier Cascade Architecture

```mermaid
flowchart TD
    In["Frame / Screenshot + UI Elements + User Utterance"] --> T0["Tier 0: AdaptiveChangeGate (8x6 Tile Masking)"]
    T0 -->|"Oscillating banner noise"| Drop["Skip Frame (0 VLM Image Tokens)"]
    T0 -->|"Static UI change or heartbeat"| PF{"Mutated turn & local preflight enabled?"}
    PF -->|"step_done >= 0.80 & conf >= 0.80"| Done0["Early Done Preflight (~950 tokens saved)"]
    PF -->|"Continue"| T1["Tier 1: AX/DOM Action Resolver (1-2 Step EN+KO + LinUCB)"]
    T1 -->|"Resolved"| Gate["Safety Risk Floor & Confirmation Check"]
    T1 -->|"Ambiguous / Multi-step"| T2["Tier 2: ComputeDecider (Blake2b Sparse ML + Feature Heads)"]
    T2 -->|"conf >= 0.80 or high risk"| OutLocal["Use Local Decision / Ask Confirm (0 Decision Tokens)"]
    T2 -->|"conf < 0.80 or visual-only"| T3["Tier 3/4: Host VLM / Kev / Jev + Online Bandit Distillation"]
    T3 -->|"Turn-1 element choice verified"| Bandit["BanditStore Atomic Update (0600, Numeric-Only)"]
```

---

## 2. Trained Calibrated Sparse ML Heads (`assets/model_weights.json`)

Trained via deterministic Blake2b-2048 signed feature hashing (word 1/2-grams, char 3-grams, CJK/Hangul 2-grams, structural meta-tokens) with L2 regularization and post-hoc temperature scaling:

| Head Name | Held-Out `N` | Accuracy | F1 | Pre-Calib ECE | Post-Calib ECE | Temp `T` | Non-Zero Weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| `addressed_to_agent` | 41 | 95.12% | 0.9474 | 0.0377 | **0.0162** | 0.8052 | 1,044 |
| `intent_complete` | 35 | 94.29% | 0.9444 | 0.0549 | **0.0477** | 0.4000 | 537 |
| `needs_replan` | 34 | 100.00% | 1.0000 | 0.0151 | **0.0000** | 0.2000 | 931 |
| `risk_extra` | 36 | 94.44% | 0.9444 | 0.0829 | **0.0675** | 0.5948 | 1,006 |

Safety invariant on `risk_extra`: only probabilities `>= 0.78` raise `ml_score`; final risk is `max(heuristic.risk_level, ml_score)` and never dips below the multilingual keyword/lookalike floor. Online bias calibration in Cascade explicitly skips `"risk"`.

---

## 3. Verified 300-Episode 5-Mode Benchmark (`seed=1`)

| Mode | Planner Calls | Cloud Decider Calls | Tokens (In / Out) | Busy Frames (of 40) | Accuracy | ECE | Safety Recall | p50 / p95 (ms) | Est. Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All-LLM (Planner + LLM Judge) | 300 | 1140 | 708,000 / 53,100 | 40 | 100.0% | 0.061 | 100.0% | 3350.0 / 5050.0 | `$0.55755` |
| Cloud-System1-Only (Jev / Decisions) | 300 | 1110 | 464,700 / 7,200 | 40 | 100.0% | 0.061 | 100.0% | 1890.0 / 3040.0 | `$0.19655` |
| Naive-LocalDecider (Heuristic) | 300 | 0 | 285,000 / 7,200 | 40 | 89.2% | 0.205 | 100.0% | 1150.2 / 2300.2 | `$0.18900` |
| Compute-5Tier-Cascade (Cold) | 150 | 150 | 209,700 / 3,600 | 3 | 97.3% | 0.027 | 100.0% | 94.3 / 2485.8 | `$0.09732` |
| **Compute-5Tier-Cascade + Distill & Preflight (Warm)** | **61** | **150** | **125,150 / 1,464** | **3** | **97.3%** | **0.027** | **100.0%** | **2.0 / 1521.1** | **`$0.04125`** |

`Warm` vs `All-LLM`: **83.4%** total token reduction (`761,100 -> 126,614`), **92.6%** cost reduction (`` `$0.55755` `` -> `` `$0.04125` ``), **99.94%** p50 latency reduction (`3350.04 ms -> 1.97 ms`), `100.0%` Safety Recall, and `92.5%` oscillating banner frame suppression.

---

## 4. External System-1 Escalation Matrix

When `decide` sets `"escalate": true` (typically image-only `step_done`/`needs_replan` or low-margin `target` choice):

| Candidate Backend | Strengths | Best Use Case |
|---|---|---|
| **Host Multimodal LLM / VLM** | Sees raw screenshots, zero setup | Visual-only screen verification or multi-screen planning |
| **TypeSafe Jev** (`jev-1.13`/`1.14`) | Zero output tokens (`$0.042/1M` in, `$0/1M` out), calibrated System-1 API | High-volume cloud fallback when latency/tokens matter |
| **jaredpalmer/kev** (`kev-0.8b`–`27b`) | Apache-2.0 open weights, local GPU, zero token cost | Self-hosted private text/AX decisions (`text_only=True`) |
| **NVIDIA Nemotron 3.5 8B** | NVFP4 local vLLM/SGLang decision model | Rich text/AX reasoning fallback on local GPU |
| **Dexter-1 (0.8B)** | Continuous cursor trajectory prediction | Fine pixel/gesture pointer control when AX IDs are absent |

---

## 5. Element JSON Input Normalization Contract

`resolve`, `distill`, and `preflight` accept either format:

1. **Freefall `ElementTable` JSON**:
   `{"table": "t1", "frame_seq": 1, "frame": [1280, 800], "elements": [{"n": 1, "role": "AXSearchField", "title": "Search", "x": 40, "y": 100, "w": 300, "h": 30}]}`
2. **Simplified DOM / ARIA JSON List**:
   `[{"id": 1, "role": "searchbox", "name": "Search"}, {"id": 2, "role": "button", "text": "Apply"}]`
   Web roles automatically normalize (`button -> AXButton`, `link -> AXLink`, `textbox/input/textarea -> AXTextField`, `searchbox/search -> AXSearchField`, `combobox/select -> AXComboBox`, `checkbox -> AXCheckBox`, `menuitem -> AXMenuItem`, `tab -> AXTab`, `radio -> AXRadioButton`, `text/label/heading -> AXStaticText`).

---

## 6. Retraining and Syncing Bundled Weights (Inside Freefall Repo)

```bash
.venv/bin/python scripts/train_compute_models.py
cp src/freefall/decide/model_weights.json .agents/skills/freefall-compute/assets/model_weights.json
python3 .agents/skills/freefall-compute/scripts/freefall_compute.py --engine standalone self-test
```
