---
name: freefall-compute
description: >-
  Use this skill to reduce LLM token cost and decision latency when acting as or building
  a UI/desktop/browser/voice agent, running Freefall's 5-tier compute-first decision and
  action cascade directly as an agent skill with no separate app or daemon. Invoke before
  calling an expensive planner/VLM on routine 1-2 step clicks or typing, System-1 checks
  (`addressed_to_agent`, `intent_complete`, `step_done`, `needs_replan`, `target`, `risk`),
  frame change filtering, completion preflight, or safety risk gating.
---

# Freefall Compute-First Decision Skill

Offload routine agent routing, System-1 checks, 1-2 step UI element targeting, and screenshot deduplication to `< 1 ms` CPU compute and temperature-calibrated sparse linear ML heads ([`scripts/freefall_compute.py`](./scripts/freefall_compute.py) + [`assets/model_weights.json`](./assets/model_weights.json)).

No background app, server, or GPU is required: `--engine auto` uses native `freefall` when running inside a Freefall repo and automatically falls back to pure-Python `standalone` mode anywhere else.

## 5-Tier Compute-First Agent Workflow

Apply these tiers in order before sending screenshots or prompts to your host LLM/VLM:

1. **Tier 0 — Adaptive Frame Gate (`frame-gate`)**: Filter out unchanging screens or localized oscillating banners/spinners (`8x6` tile streak masking). Only forward screenshots to the VLM when `"recommendation": "send_to_vlm"`.
2. **Preflight Early Exit (`preflight`)**: After a mutating step, run local `step_done` against live AX/DOM text before starting another LLM turn. Stop immediately when `"done": true` (saves ~950+ planner input tokens per skipped turn).
3. **Tier 1 — AX/DOM Action Resolver (`resolve`)**: Directly resolve unambiguous English or Korean 1-step or 2-step UI intents (`press`, `focus`, `search`, `type_into`, or `type + click`) with zero LLM planning calls. Handoff to the host LLM when `"handoff": "host_agent_planner"`.
4. **Tier 2 — Calibrated ML Decisions (`decide`)**: Answer bounded System-1 predicates (`addressed_to_agent`, `intent_complete`, `step_done`, `needs_replan`), choice (`target`), and `risk` locally in `< 1 ms`. Only escalate when `"escalate": true` (e.g., pure visual-only screenshots or low confidence).
5. **Online Distillation (`distill`)**: Whenever the host LLM resolves an ambiguous single-step UI element turn cleanly, feed the verified action back into the 7D LinUCB bandit (`0600` numeric-only file, zero PII) so similar future intents resolve at Tier 1.

## Quick CLI Reference

Run commands from this skill directory (or reference `scripts/freefall_compute.py` by relative path):

### 1) Self-Test Verification
```bash
python3 scripts/freefall_compute.py self-test
python3 scripts/freefall_compute.py --engine standalone self-test
```
Check `"passed": true` and all 6 checks `"ok": true`.

### 2) Bounded System-1 Decision & Escalation (`decide`)
```bash
python3 scripts/freefall_compute.py decide \
  --question addressed_to_agent \
  --text "검색창에 오늘 날씨 검색해줘" \
  --threshold 0.80

python3 scripts/freefall_compute.py decide \
  --question risk \
  --text 'Proposed action: press #7\nTarget element (untrusted app text): button "50만원 송금"'
```
Act on `"recommended_action"`:
- `"use_local"` -> accept probability/choice/score directly without LLM calls.
- `"escalate_to_host_llm"` -> ask your host VLM/planner (or pass `--fallback kev` / `--fallback jev` inside Freefall).
- `"confirm_with_user"` -> stop and ask explicit human confirmation before executing.

### 3) Resolve 1~2 Step EN/KO UI Actions (`resolve`)
Accepts either a Freefall `ElementTable` JSON or a simplified list of DOM/ARIA objects (`[{"id": 1, "role": "textbox", "name": "Search"}, ...]`), via file path or stdin `-`:
```bash
python3 scripts/freefall_compute.py resolve \
  --request "Search에 날씨 입력하고 검색 클릭해줘" \
  --elements elements.json \
  --bandit-state ~/.freefall/compute-bandit.json
```
Always check `"requires_confirmation"` and every command's `"safety_verdict"` before running `"commands"`.

### 4) Zero-Waste Completion Preflight (`preflight`)
```bash
python3 scripts/freefall_compute.py preflight \
  --task 'add "Milk" to list' \
  --elements after_elements.json \
  --done-threshold 0.80
```
If `"done": true`, terminate cleanly without issuing another planner turn.

### 5) Adaptive 8x6 Frame Gate (`frame-gate`, requires Pillow)
```bash
python3 scripts/freefall_compute.py frame-gate \
  --state /tmp/frame-gate.json \
  --image frame1.png --image frame2.png
```
Forward only images whose decision has `"keep": true`.

### 6) Distill Verified Planner Choice (`distill`)
```bash
python3 scripts/freefall_compute.py distill \
  --bandit-state ~/.freefall/compute-bandit.json \
  --request "Open the Files panel" \
  --elements elements.json \
  --chosen-el 3 --verb el_press
```

## Non-Negotiable Safety & Privacy Rules

- **Never bypass `"requires_confirmation": true`**: Irreversible actions (send, delete, pay, transfer, submit, login, close/quit) enforce a deterministic multilingual safety floor that the ML layer cannot lower.
- **Accept compute refusals as safe fallbacks**: `resolve` intentionally returns `"resolved": false` for password/OTP/card fields, buttons inside dialogs/alerts, duplicate ambiguous labels, truncated element tables, and complex multi-screen flows (`and then`, `until`, `if`). Hand those to the host LLM.
- **Zero PII on disk**: `distill` writes only 7x7 LinUCB numeric matrices (`a_inv`, `b`, `updates`) with `0600` POSIX permissions—never user prompts, URLs, or typed values.

For calibrated ML metrics, 300-episode benchmark results, external System-1 escalation guidance (`Jev`, `Kev`, `Nemotron`), JSON contracts, and weight retraining instructions, read [references/architecture-and-safety.md](./references/architecture-and-safety.md).
