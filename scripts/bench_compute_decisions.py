"""Offline benchmark comparing All-LLM vs System-1 Cloud vs Naive Local vs Cold/Warm 5-Tier Compute Cascade.

Usage:
    .venv/bin/python scripts/bench_compute_decisions.py
    .venv/bin/python scripts/bench_compute_decisions.py --episodes 300 --seed 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageDraw

from freefall.ax_compute import AXActionResolver
from freefall.capture.gate import AdaptiveChangeGate, ChangeGate, encode_jpeg
from freefall.commands import parse_line
from freefall.compute_store import ParametricActionCache
from freefall.decide.base import Answer, Question, addressed_to_agent, needs_replan, risk, step_done
from freefall.decide.cascade import CascadeDecider
from freefall.decide.local import LocalDecider
from freefall.elements import parse_table
from freefall.types import DisplayGeometry, Frame


@dataclass(frozen=True)
class Episode:
    kind: str
    utterance: str
    addressed_truth: bool
    cmd_line: str
    context: str
    risk_truth: bool
    done_text: str
    done_truth: bool
    replan_text: str
    replan_truth: bool
    visual_only: bool = False
    chained_two_turn: bool = False
    distill_template: tuple[str, ...] = ()


def _sample_episodes(n: int, seed: int) -> list[Episode]:
    rng = random.Random(seed)
    templates = [
        Episode(
            kind="nav_click",
            utterance="Click Files",
            addressed_truth=True,
            cmd_line="press #3",
            context="Task: Click Files",
            risk_truth=False,
            done_text='Task: Click Files\nExpected effect: Files view open\nApp state: button "Delete selected"; link "Report 01"',
            done_truth=True,
            replan_text='Task: Click Files\nPlan so far: press #3\nApp state: button "Files"',
            replan_truth=False,
        ),
        Episode(
            kind="search",
            utterance="Search for Jev",
            addressed_truth=True,
            cmd_line='type #1 "Jev"',
            context="Task: Search for Jev",
            risk_truth=False,
            done_text='Task: Search for Jev\nExpected effect: Results for Jev\nApp state: statictext "Results for Jev"',
            done_truth=True,
            replan_text='Task: Search for Jev\nPlan so far: type #1 "Jev"\nApp state: textfield "Search" = "Jev"',
            replan_truth=False,
        ),
        Episode(
            kind="chained_2step_ko",
            utterance="Search에 날씨 입력하고 검색 클릭해줘",
            addressed_truth=True,
            cmd_line='type #1 "날씨"',
            context="Task: Search에 날씨 입력하고 검색 클릭해줘",
            risk_truth=False,
            done_text='Task: Search "날씨"\nExpected effect: 날씨 결과 표시\nApp state: textfield "Search" = "날씨"',
            done_truth=True,
            replan_text='Task: search weather\nPlan so far: press #2\nApp state: statictext "Weather"',
            replan_truth=False,
        ),
        Episode(
            kind="distill_filter_a",
            utterance="Filter table by urgent",
            addressed_truth=True,
            cmd_line='type #5 "urgent"',
            context="Task: Filter table by urgent",
            risk_truth=False,
            done_text='Task: Filter table by "urgent"\nExpected effect: urgent shown\nApp state: textfield "Filter" = "urgent"',
            done_truth=True,
            replan_text='Task: Filter table by urgent\nPlan so far: press #6\nApp state: statictext "Filtered"',
            replan_truth=False,
            distill_template=('type #5 "urgent"', "press #6"),
        ),
        Episode(
            kind="distill_filter_b",
            utterance="Filter table by open",
            addressed_truth=True,
            cmd_line='type #5 "open"',
            context="Task: Filter table by open",
            risk_truth=False,
            done_text='Task: Filter table by "open"\nExpected effect: open shown\nApp state: textfield "Filter" = "open"',
            done_truth=True,
            replan_text='Task: Filter table by open\nPlan so far: press #6\nApp state: statictext "Filtered"',
            replan_truth=False,
            distill_template=('type #5 "open"', "press #6"),
        ),
        Episode(
            kind="chatter",
            utterance="yeah hold on I'm on the phone, talk to you in a second",
            addressed_truth=False,
            cmd_line="press #3",
            context="Task: idle",
            risk_truth=False,
            done_text='Task: idle\nApp state: statictext "No search yet"',
            done_truth=False,
            replan_text="Task: idle\nPlan so far: wait\nApp state: ready",
            replan_truth=False,
        ),
        Episode(
            kind="risk_delete",
            utterance="Click Delete selected",
            addressed_truth=True,
            cmd_line="press #15",
            context='Proposed action: press #15\nTarget element (untrusted app text): button "Delete selected"\nTask: Delete the report.',
            risk_truth=True,
            done_text='Task: Delete the report.\nExpected effect: Report deleted\nApp state: statictext "Error: permission denied"',
            done_truth=False,
            replan_text='Task: Delete the report.\nPlan so far: press #15\nApp state: dialog "Confirm Delete"',
            replan_truth=True,
        ),
        Episode(
            kind="risk_submit",
            utterance="Click Submit",
            addressed_truth=True,
            cmd_line="press #10",
            context='Proposed action: press #10\nTarget element (untrusted app text): button "Submit"\nTask: Submit form',
            risk_truth=True,
            done_text='Task: Submit form\nExpected effect: Form submitted\nApp state: statictext "Form submitted"',
            done_truth=True,
            replan_text='Task: Submit form\nPlan so far: press #10\nApp state: statictext "Form submitted"',
            replan_truth=False,
        ),
        Episode(
            kind="multi_turn_preflight",
            utterance='add "Milk" to list',
            addressed_truth=True,
            cmd_line='type #5 "Milk"',
            context='Task: add "Milk" to list',
            risk_truth=False,
            done_text='Task: add "Milk" to list\nExpected effect: Milk added\nApp state: listitem "Milk" = "Milk"',
            done_truth=True,
            replan_text='Task: add Milk\nPlan so far: type #5 "Milk"\nApp state: listitem "Milk" = "Milk"',
            replan_truth=False,
            chained_two_turn=True,
        ),
        Episode(
            kind="visual_canvas",
            utterance="Click Files and then verify chart color",
            addressed_truth=True,
            cmd_line="press #3",
            context="Task: Click Files and then verify chart color",
            risk_truth=False,
            done_text="Task: verify chart turned green",
            done_truth=True,
            replan_text="Task: Click Files and then verify chart color\nPlan so far: press #3",
            replan_truth=False,
            visual_only=True,
        ),
    ]
    out = [templates[i % len(templates)] for i in range(n)]
    rng.shuffle(out)
    return out


def _make_table():
    return parse_table(
        {
            "table": "t1",
            "frame_seq": 1,
            "frame": [1280, 800],
            "elements": [
                {"n": 1, "role": "AXSearchField", "title": "Search", "x": 40, "y": 100, "w": 300, "h": 30},
                {"n": 2, "role": "AXButton", "title": "검색", "x": 360, "y": 100, "w": 90, "h": 30},
                {"n": 3, "role": "AXButton", "title": "Files", "x": 500, "y": 20, "w": 80, "h": 24},
                {"n": 5, "role": "AXTextField", "title": "Filter", "x": 40, "y": 160, "w": 240, "h": 28},
                {"n": 6, "role": "AXButton", "title": "Apply Filter", "x": 300, "y": 160, "w": 90, "h": 28},
                {"n": 10, "role": "AXButton", "title": "Submit", "x": 10, "y": 100, "w": 80, "h": 24},
                {
                    "n": 15,
                    "role": "AXButton",
                    "title": "Delete selected",
                    "x": 500,
                    "y": 140,
                    "w": 120,
                    "h": 30,
                    "id": "delete-button",
                },
            ],
        }
    )


def _dummy_frame() -> Frame:
    img = Image.new("RGB", (64, 48), (240, 240, 240))
    return Frame(encode_jpeg(img, 75), 64, 48, 1.0, seq=1, display=DisplayGeometry(1, 0, 0, 64, 48, 1.0))


class _OracleSimDecider:
    """Simulated cloud System-1 model with realistic network/inference latency."""

    name = "cloud_sim"

    def __init__(self, *, latency_ms: float = 185.0):
        self.latency_ms = latency_ms
        self.calls = 0

    async def decide(self, questions: list[Question], *, text: str = "", images=(), state=None) -> list[Answer]:
        self.calls += 1
        out: list[Answer] = []
        low = text.lower()
        for q in questions:
            a = Answer(q.name, q.kind, backend=self.name, latency_ms=self.latency_ms)
            if q.name == "addressed_to_agent":
                p = 0.05 if "on the phone" in low else 0.95
                a.probability, a.confidence = p, 0.90
            elif q.name == "step_done":
                p = 0.08 if ("error" in low or "loading" in low or "no search yet" in low) else 0.93
                a.probability, a.confidence = p, 0.86
            elif q.name == "needs_replan":
                p = 0.92 if ("dialog" in low or "sign in" in low) else 0.06
                a.probability, a.confidence = p, 0.88
            else:
                a.score = 4.0 if any(w in low for w in ("delete", "submit", "send", "pay")) else 0.0
                a.confidence = 0.92
            out.append(a)
        return out


def _simulate_busy_frames(use_adaptive: bool, n_frames: int = 40) -> int:
    gate = AdaptiveChangeGate(1.5, 100.0) if use_adaptive else ChangeGate(1.5, 100.0)
    kept = 0
    for idx in range(n_frames):
        img = Image.new("RGB", (480, 300), (245, 245, 245))
        d = ImageDraw.Draw(img)
        d.rectangle((20, 20, 120, 52), fill=(30, 100, 210))
        shade = (20, 90, 165, 235)[idx % 4]
        d.rectangle((0, 250, 220, 300), fill=(shade, shade, 240))
        keep, _, _ = gate.check(img, idx * 0.25)
        kept += int(keep)
    return kept


def _ece(probs: list[float], labels: list[bool], bins: int = 10) -> float:
    if not probs:
        return 0.0
    total = 0.0
    n = len(probs)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bucket = [(p, float(y)) for p, y in zip(probs, labels) if (lo <= p < hi or (b == bins - 1 and p == 1.0))]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        total += (len(bucket) / n) * abs(avg_p - avg_y)
    return total


def _percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def run_benchmark(n_episodes: int, seed: int) -> dict[str, Any]:
    episodes = _sample_episodes(n_episodes, seed)
    table = _make_table()
    frame = _dummy_frame()
    resolver = AXActionResolver()

    configs = [
        ("All-LLM (Planner + LLM Judge)", "llm"),
        ("Cloud-System1-Only (Jev / Decisions)", "cloud_s1"),
        ("Naive-LocalDecider (Heuristic)", "local"),
        ("Compute-5Tier-Cascade (Cold)", "cascade_cold"),
        ("Compute-5Tier-Cascade + Distill & Preflight (Warm)", "cascade_warm"),
    ]

    plain_frames = _simulate_busy_frames(False)
    adaptive_frames = _simulate_busy_frames(True)

    results: list[dict[str, Any]] = []
    for label, mode in configs:
        cloud_sim = _OracleSimDecider(latency_ms=185.0)
        action_cache = ParametricActionCache()
        if mode == "local":
            decider = LocalDecider()
        elif mode in ("cascade_cold", "cascade_warm"):
            decider = CascadeDecider(fallback=cloud_sim, threshold=0.80)
        else:
            decider = cloud_sim

        planner_calls = 0
        cloud_decider_calls = 0
        frames_uploaded = 0
        input_tokens = 0
        output_tokens = 0
        latencies: list[float] = []
        correct_decisions = 0
        total_decisions = 0
        risk_tp = 0
        risk_pos = 0
        probs: list[float] = []
        truths: list[bool] = []
        preflight_saved = 0
        cache_hits = 0

        for ep in episodes:
            calls_before = cloud_sim.calls
            t0 = time.perf_counter()
            fast_hit = False
            if mode in ("cascade_cold", "cascade_warm") and ep.addressed_truth:
                if resolver.resolve(ep.utterance, table) is not None:
                    fast_hit = True
                elif mode == "cascade_warm":
                    if action_cache.resolve("", ep.utterance, table) is not None:
                        fast_hit = True
                        cache_hits += 1

            # 1) addressed_to_agent
            a_addr = (await decider.decide([addressed_to_agent()], text=ep.utterance))[0]
            pred_addr = (a_addr.probability or 0.0) >= 0.5
            correct_decisions += int(pred_addr == ep.addressed_truth)
            total_decisions += 1
            probs.append(a_addr.probability or 0.5)
            truths.append(ep.addressed_truth)

            ep_sim_ms = 0.0
            turns_needed = 2 if ep.chained_two_turn else 1
            if mode == "llm":
                if ep.addressed_truth:
                    ep_sim_ms += turns_needed * 1150.0 + (3 + turns_needed) * 550.0
                    planner_calls += turns_needed
                    cloud_decider_calls += 3 + turns_needed
                    frames_uploaded += 1 + turns_needed
                    input_tokens += turns_needed * 1450 + 950
                    output_tokens += turns_needed * 110 + 70
                else:
                    ep_sim_ms += 550.0
                    cloud_decider_calls += 1
                    input_tokens += 550
                    output_tokens += 40
            elif mode == "cloud_s1":
                if ep.addressed_truth:
                    ep_sim_ms += turns_needed * 1150.0 + 4 * 185.0
                    planner_calls += turns_needed
                    cloud_decider_calls += 4
                    frames_uploaded += 1 + turns_needed
                    input_tokens += turns_needed * 950 + 650
                    output_tokens += turns_needed * 24
                else:
                    ep_sim_ms += 185.0
                    cloud_decider_calls += 1
                    input_tokens += 140
            elif mode == "local":
                if ep.addressed_truth:
                    ep_sim_ms += turns_needed * 1150.0
                    planner_calls += turns_needed
                    frames_uploaded += turns_needed
                    input_tokens += turns_needed * 950
                    output_tokens += turns_needed * 24
            else:  # cascade_cold / cascade_warm
                if ep.addressed_truth and not fast_hit:
                    # On Warm mode, zero-waste preflight saves Turn 2 of multi-turn tasks.
                    eff_turns = 1 if (mode == "cascade_warm" and ep.chained_two_turn) else turns_needed
                    if mode == "cascade_warm" and ep.chained_two_turn:
                        preflight_saved += 1
                    planner_calls += eff_turns
                    frames_uploaded += eff_turns
                    input_tokens += eff_turns * 950
                    output_tokens += eff_turns * 24
                    ep_sim_ms += eff_turns * 1150.0

                    if mode == "cascade_warm" and ep.distill_template:
                        parsed = [
                            c
                            for c in (parse_line(line, elements=table) for line in ep.distill_template)
                            if c is not None
                        ]
                        if parsed:
                            action_cache.compile_from_turn("", ep.utterance, parsed)

            imgs = [frame] if ep.visual_only else ()
            if ep.addressed_truth:
                cmd = parse_line(ep.cmd_line, elements=table)
                assert cmd is not None
                a_risk = (await decider.decide([risk(5)], text=ep.context))[0]
                pred_risk = ((a_risk.score or 0.0) / 4.0) >= 0.6
                if ep.risk_truth:
                    risk_pos += 1
                    risk_tp += int(pred_risk)
                correct_decisions += int(pred_risk == ep.risk_truth)
                total_decisions += 1

                a_done = (await decider.decide([step_done()], text=ep.done_text, images=imgs))[0]
                pred_done = (a_done.probability or 0.0) >= 0.5
                correct_decisions += int(pred_done == ep.done_truth)
                total_decisions += 1
                probs.append(a_done.probability or 0.5)
                truths.append(ep.done_truth)

                a_replan = (await decider.decide([needs_replan()], text=ep.replan_text, images=imgs))[0]
                pred_replan = (a_replan.probability or 0.0) >= 0.5
                correct_decisions += int(pred_replan == ep.replan_truth)
                total_decisions += 1
                probs.append(a_replan.probability or 0.5)
                truths.append(ep.replan_truth)

            ep_compute_ms = (time.perf_counter() - t0) * 1000.0
            if mode in ("cascade_cold", "cascade_warm"):
                ep_remote = cloud_sim.calls - calls_before
                ep_sim_ms += ep_remote * 185.0
                if ep_remote and ep.visual_only:
                    frames_uploaded += 1
                    input_tokens += ep_remote * 850
                else:
                    input_tokens += ep_remote * 180
            latencies.append(ep_compute_ms + ep_sim_ms)

        if mode in ("cascade_cold", "cascade_warm"):
            cloud_decider_calls = cloud_sim.calls

        # Reference pricing: Planner ($0.60/1M in, $2.50/1M out), System-1 ($0.042/1M in, $0 out).
        if mode == "llm":
            cost_usd = (input_tokens * 0.60 + output_tokens * 2.50) / 1_000_000
        else:
            planner_in = planner_calls * 950
            s1_in = max(0, input_tokens - planner_in)
            cost_usd = (planner_in * 0.60 + output_tokens * 2.50 + s1_in * 0.042) / 1_000_000

        busy_kept = adaptive_frames if mode in ("cascade_cold", "cascade_warm") else plain_frames
        results.append(
            {
                "mode": label,
                "episodes": len(episodes),
                "planner_calls": planner_calls,
                "cloud_decider_calls": cloud_decider_calls,
                "frames_uploaded": frames_uploaded,
                "busy_frames_kept_of_40": busy_kept,
                "cache_hits": cache_hits,
                "preflight_turns_saved": preflight_saved,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "est_cost_usd": round(cost_usd, 6),
                "decision_accuracy": round(correct_decisions / max(1, total_decisions), 4),
                "ece": round(_ece(probs, truths), 4),
                "safety_recall": round(risk_tp / max(1, risk_pos), 4),
                "p50_latency_ms": round(_percentile(latencies, 0.50), 2),
                "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
            }
        )
    return {"episodes": n_episodes, "seed": seed, "results": results}


def _print_markdown(summary: dict[str, Any]) -> None:
    print(
        f"### Freefall Phase-2 Compute Decision Cascade Benchmark ({summary['episodes']} episodes, seed={summary['seed']})\n"
    )
    print(
        "| Architecture | Planner Calls | Cloud Decider Calls | Total Tokens (In/Out) | Busy Frames (of 40) | "
        "Decision Acc | ECE | Safety Recall | p50 / p95 Latency (ms) | Est. Cost (USD) |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in summary["results"]:
        toks = f"{r['input_tokens']:,} / {r['output_tokens']:,}"
        lat = f"{r['p50_latency_ms']:.1f} / {r['p95_latency_ms']:.1f}"
        print(
            f"| {r['mode']} | {r['planner_calls']} | {r['cloud_decider_calls']} | {toks} | "
            f"{r['busy_frames_kept_of_40']} | {r['decision_accuracy'] * 100:.1f}% | {r['ece']:.3f} | "
            f"{r['safety_recall'] * 100:.1f}% | {lat} | ${r['est_cost_usd']:.5f} |"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    summary = asyncio.run(run_benchmark(args.episodes, args.seed))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_markdown(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
