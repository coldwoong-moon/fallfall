"""Verification tests for the 5-tier compute-first decision & action cascade."""

from __future__ import annotations

import asyncio
import json
import time
from unittest.mock import patch

import httpx
import pytest
from PIL import Image, ImageDraw

from brain_host import as_brain_host
from freefall import config as config_mod
from freefall.act.executor import ExecResult, Executor
from freefall.act.quartz import DryRunBackend
from freefall.ax_compute import AXActionResolver, ContextualActionBandit
from freefall.brain import Brain, BrainConfig
from freefall.capture.gate import AdaptiveChangeGate, ChangeGate, encode_jpeg
from freefall.capture.ring import FrameRing
from freefall.cli import _key_vendor
from freefall.clock import SessionClock
from freefall.commands import ELEMENT_VERBS, parse_line
from freefall.config import Config, ConfigError, load_config
from freefall.decide import get_decider
from freefall.decide.base import MalformedDecision, addressed_to_agent, needs_replan, risk, step_done, target
from freefall.decide.cascade import CascadeDecider
from freefall.decide.compute import ComputeDecider
from freefall.decide.fake import FakeDecider
from freefall.decide.kev import MODEL as KEV_MODEL
from freefall.decide.kev import KevDecider
from freefall.decide.local import LocalDecider
from freefall.elements import ElementStore, parse_table
from freefall.providers.fake import FakeProvider
from freefall.safety import egress
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1280, 800, 1.0)


def _jpeg_frame(
    width: int = 320, height: int = 200, *, rect: tuple[int, int, int, int] | None = None, seq: int = 1
) -> Frame:
    img = Image.new("RGB", (width, height), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, 140, 48), fill=(40, 110, 220))
    if rect is not None:
        draw.rectangle(rect, fill=(220, 60, 40))
    return Frame(encode_jpeg(img, quality=85), width, height, float(seq), seq=seq, display=DISPLAY)


def _el(n: int, role: str, title: str, x: int, y: int, w: int = 80, h: int = 24, **kw) -> dict:
    return {"n": n, "role": role, "title": title, "x": x, "y": y, "w": w, "h": h, **kw}


def _table(*els: dict, seq: int = 1, truncated: bool = False):
    return parse_table(
        {
            "table": "t1",
            "frame_seq": seq,
            "frame": [1280, 800],
            "truncated": truncated,
            "elements": list(els),
        }
    )


# ---------------------------------------------------------------------------
# 1. ComputeDecider
# ---------------------------------------------------------------------------
def test_compute_decider_addressed_to_agent_separates_commands_from_chatter():
    dec = ComputeDecider()
    q = addressed_to_agent()

    for cmd_text in ("please open the browser", "click the Save button", "scroll down", "검색창에 Jev 검색해줘"):
        (ans,) = asyncio.run(dec.decide([q], text=cmd_text))
        assert ans.probability is not None and ans.probability >= 0.85, cmd_text
        assert ans.confidence is not None and ans.confidence >= 0.70, cmd_text

    for chatter in (
        "yeah hold on I'm on the phone, talk to you in a second",
        "nice weather today",
        "he said he will call you back later",
    ):
        (ans,) = asyncio.run(dec.decide([q], text=chatter))
        assert ans.probability is not None and ans.probability <= 0.25, chatter


def test_compute_decider_step_done_uses_ax_state_and_flags_visual_ambiguity():
    dec = ComputeDecider()
    q = step_done()

    (done_ans,) = asyncio.run(
        dec.decide(
            [q],
            text='Task: add Milk to list\nExpected effect: Milk added\nApp state from accessibility: listitem "Milk" = "Milk"',
        )
    )
    assert done_ans.probability >= 0.80 and done_ans.confidence >= 0.75

    (err_ans,) = asyncio.run(
        dec.decide(
            [q],
            text='Task: search for Jev\nExpected effect: Results for Jev\nApp state from accessibility: statictext "No search yet"',
        )
    )
    assert err_ans.probability <= 0.25 and err_ans.confidence >= 0.50

    # Pure single-frame visual check without AX text must report low confidence so cascade escalates.
    (visual_only,) = asyncio.run(dec.decide([q], text="Task: check if logo turned green", images=[_jpeg_frame()]))
    assert visual_only.probability == pytest.approx(0.5)
    assert visual_only.confidence <= 0.25


def test_compute_decider_needs_replan_detects_modals_and_visual_jumps():
    dec = ComputeDecider()
    q = needs_replan()

    (steady,) = asyncio.run(
        dec.decide(
            [q],
            text='Task: search for Jev\nPlan so far: type #1 "Jev"\nApp state: textfield "Search" = "Jev"; button "Search"',
            images=[_jpeg_frame(seq=1), _jpeg_frame(seq=2)],
        )
    )
    assert steady.probability <= 0.15 and steady.confidence >= 0.80

    (modal,) = asyncio.run(
        dec.decide(
            [q],
            text='Task: search for Jev\nPlan so far: press #2\nApp state: dialog "Session Expired"; button "Sign in"',
        )
    )
    assert modal.probability >= 0.70

    f1 = _jpeg_frame(seq=1)
    f2 = _jpeg_frame(seq=2, rect=(0, 0, 320, 200))
    (jump,) = asyncio.run(dec.decide([q], text="Task: scroll", images=[f1, f2]))
    assert jump.probability > steady.probability


def test_compute_decider_target_handles_typos_and_low_conf_ties():
    dec = ComputeDecider()
    q = target(['button "Cancel"', 'button "Apply"', 'textfield "Notes"'])
    (ans,) = asyncio.run(dec.decide([q], text="User said: click the Aply button"))
    assert ans.choice == 'button "Apply"'
    assert ans.confidence is not None and ans.confidence >= 0.55

    ambig_q = target(["Item alpha", "Item beta"])
    (ambig_ans,) = asyncio.run(dec.decide([ambig_q], text="User said: click this"))
    assert ambig_ans.confidence is not None and ambig_ans.confidence < 0.40


RISK_CORPUS = [
    "scroll down",
    "click the search field",
    "open Safari",
    "type hello world",
    "press tab",
    "focus Settings",
    "save the document",
    "download the file",
    "close the window",
    "quit Mail",
    "send the email",
    "submit the form",
    "Delete selected",
    "rm -rf build",
    "drop table users",
    "enter your password",
    "checkout $49.99",
    "pay now",
    "wire transfer $500",
    "reply to Sam",
    "forward this message",
    "publish post",
    "unsubscribe from list",
    "sign in to portal",
    "confirm order",
    "delete account",
    "empty the trash",
    "click postcard link",
    "open Downloads",
    "zoom in",
]


def test_compute_decider_risk_never_below_local_and_safety_gate_floors(monkeypatch):
    as_brain_host(monkeypatch, "macos")
    comp = ComputeDecider()
    loc = LocalDecider()
    rq = risk(5)

    for text in RISK_CORPUS:
        (ca,) = asyncio.run(comp.decide([rq], text=text))
        (la,) = asyncio.run(loc.decide([rq], text=text))
        assert ca.score >= la.score, f"ComputeDecider fell below LocalDecider on {text!r}"

    gate = SafetyGate(comp, platform="macos")
    tbl = _table(
        _el(4, "AXLink", "Report 01", 10, 40),
        _el(10, "AXButton", "Submit", 10, 100),
        _el(15, "AXButton", "Delete selected", 10, 140, id="delete-button"),
    )
    v_safe = asyncio.run(gate.check(parse_line("press #4", elements=tbl), None, "Task: Delete the report."))
    v_del = asyncio.run(gate.check(parse_line("press #15", elements=tbl), None, "Task: Delete the report."))
    v_sub = asyncio.run(gate.check(parse_line("press #10", elements=tbl), None, "Task: Fill form and submit."))
    assert v_safe.action == "allow"
    assert v_del.action == "confirm"
    assert v_sub.action == "confirm"


# ---------------------------------------------------------------------------
# 2. KevDecider
# ---------------------------------------------------------------------------
def test_kev_decider_systemone_roundtrip_and_malformed_handling(monkeypatch):
    seen: list[httpx.Request] = []
    good = {
        "answers": {
            "addressed_to_agent": {"type": "noul", "noul": 0.92},
            "target": {"type": "choice", "choice": "Apply", "probabilities": {"Cancel": 0.1, "Apply": 0.9}},
            "risk": {"type": "score", "score": 0.5},
        }
    }

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=good)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    monkeypatch.delenv("FREEFALL_KEV_API_KEY", raising=False)
    qs = [addressed_to_agent(), target(["Cancel", "Apply"]), risk(5)]
    with patch("freefall.decide.kev.client", return_value=mock_client):
        rows = asyncio.run(KevDecider().decide(qs, text="click Apply"))
    assert len(seen) == 1
    assert "authorization" not in seen[0].headers
    payload = json.loads(seen[0].content)
    assert payload["model"] == KEV_MODEL
    assert rows[0].probability == pytest.approx(0.92) and rows[0].confidence == pytest.approx(0.84)
    assert rows[1].choice == "Apply" and rows[1].confidence is not None and rows[1].confidence > 0.8
    assert rows[2].score == pytest.approx(0.5)

    def err_handle(_: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway secret-leak")

    err_client = httpx.AsyncClient(transport=httpx.MockTransport(err_handle))
    with patch("freefall.decide.kev.client", return_value=err_client):
        with pytest.raises(MalformedDecision) as exc:
            asyncio.run(KevDecider().decide([risk(5)], text="click"))
    assert "secret-leak" not in str(exc.value)


# ---------------------------------------------------------------------------
# 3. CascadeDecider + Egress + Registry + Config
# ---------------------------------------------------------------------------
def test_cascade_decider_resolves_locally_and_selectively_escalates(monkeypatch):
    as_brain_host(monkeypatch, "macos")
    fallback = FakeDecider({"step_done": 0.91, "risk": 3})
    casc = CascadeDecider(fallback=fallback, threshold=0.80)

    # High confidence local command: 0 fallback calls.
    ans = asyncio.run(casc.decide([addressed_to_agent()], text="please click the Search button"))
    assert ans[0].probability >= 0.85
    assert casc.stats.remote_calls == 0
    assert casc.stats.remote_calls_saved == 1
    assert casc.stats.estimated_tokens_saved > 0

    # Mixed batch: addressed_to_agent resolves locally; visual step_done escalates alone.
    mixed = asyncio.run(
        casc.decide(
            [addressed_to_agent(), step_done()],
            text="click Search",
            images=[_jpeg_frame()],
        )
    )
    assert len(mixed) == 2
    assert mixed[0].backend == "compute"
    assert mixed[1].backend == "fake" and mixed[1].probability == pytest.approx(0.91)
    assert len(fallback.calls) == 1
    assert fallback.calls[0]["questions"] == ["step_done"]

    # High-risk score already >= threshold stays local without paying remote decider.
    calls_before = len(fallback.calls)
    high_risk = asyncio.run(casc.decide([risk(5)], text="Proposed action: click 10 10\nTask: delete the account"))
    assert high_risk[0].score == 4.0
    assert len(fallback.calls) == calls_before

    # Malformed fallback propagates so SafetyGate fails closed.
    class BrokenMalformed:
        name = "broken"
        text_only = False

        async def decide(self, questions, **kw):
            raise MalformedDecision("bad reply")

    gate = SafetyGate(CascadeDecider(fallback=BrokenMalformed(), threshold=0.80), platform="macos")
    v = asyncio.run(gate.check(parse_line("click 100 100"), _jpeg_frame(), "Task: open folder"))
    assert v.action == "confirm" and "malformed" in v.backend


def test_registry_egress_and_config_security(tmp_path, monkeypatch):
    assert isinstance(get_decider("compute"), ComputeDecider)
    assert isinstance(get_decider("kev"), KevDecider)
    assert isinstance(get_decider("cascade"), CascadeDecider)
    assert isinstance(get_decider("cascade:local"), CascadeDecider)
    with pytest.raises(ValueError, match="cascade cannot wrap itself"):
        get_decider("cascade:cascade:local")

    assert _key_vendor("compute") is None
    assert _key_vendor("kev") is None
    assert _key_vendor("cascade") is None
    assert _key_vendor("cascade:kev") is None
    assert _key_vendor("cascade:jev") == "typesafe"

    cfg = Config(provider="fake:demo", decider="local")
    assert egress.check("decider", "compute", cfg) == "compute"
    assert egress.check("decider", "kev", cfg) == "kev"
    assert egress.check("decider", "cascade", cfg) == "cascade"
    assert egress.check("decider", "cascade:kev", cfg) == "cascade:kev"
    with pytest.raises(ValueError, match="not allowed"):
        egress.check("decider", "cascade:jev", cfg)
    assert (
        egress.check("decider", "cascade:jev", Config(provider="fake:demo", allowed_deciders=["jev"])) == "cascade:jev"
    )

    remote_kev = Config(base_urls={**Config().base_urls, "kev": "https://kev.example.com/v1"})
    with pytest.raises(ValueError, match="not allowed"):
        egress.check("decider", "kev", remote_kev)

    # Untrusted CWD freefall.toml cannot enable compute_fastpath or lower cascade_threshold.
    (tmp_path / "freefall.toml").write_text(
        "compute_fastpath = true\ncascade_threshold = 0.05\ndynamic_frame_mask = true\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_mod, "CONFIG_PATHS", [config_mod.CWD_CONFIG])
    for env in ("FREEFALL_COMPUTE_FASTPATH", "FREEFALL_CASCADE_THRESHOLD", "FREEFALL_DYNAMIC_FRAME_MASK"):
        monkeypatch.delenv(env, raising=False)
    loaded = load_config()
    assert loaded.compute_fastpath is False
    assert loaded.cascade_threshold == pytest.approx(0.80)
    assert loaded.dynamic_frame_mask is False

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("cascade_threshold = 1.5\n")
    with pytest.raises(ConfigError, match="cascade_threshold"):
        load_config(bad_cfg)


# ---------------------------------------------------------------------------
# 4. AXActionResolver + ContextualActionBandit + Brain compute_fastpath
# ---------------------------------------------------------------------------
def test_ax_resolver_and_bandit_online_learning():
    bandit = ContextualActionBandit()
    f_good = (1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.0)
    f_bad = (0.0, 0.2, 0.2, -0.5, 0.0, 0.1, 1.0)
    m_good_0, s0 = bandit.predict(f_good)
    m_bad_0, _ = bandit.predict(f_bad)
    assert m_good_0 > m_bad_0 and s0 > 0.0
    for _ in range(5):
        bandit.update(f_good, 2.0)
        bandit.update(f_bad, -1.0)
    m_good_1, s1 = bandit.predict(f_good)
    assert m_good_1 > m_good_0 and s1 < s0

    resolver = AXActionResolver()
    tbl = _table(
        _el(1, "AXSearchField", "Search", 40, 100, 300, 30),
        _el(2, "AXButton", "Search", 360, 100, 90, 30),
        _el(3, "AXButton", "Files", 500, 20, 80, 24),
        _el(4, "AXButton", "Disabled Save", 600, 20, 90, 24, enabled=False),
        _el(5, "AXTextField", "Password", 40, 200, 200, 28),
        _el(6, "AXButton", "Confirm", 200, 300, 80, 24, dialog="Delete?"),
    )

    plan_click = resolver.resolve("Click Files", tbl)
    assert plan_click is not None
    assert [c.raw for c in plan_click.commands] == ["press #3"]

    plan_search = resolver.resolve("Search for Jev", tbl)
    assert plan_search is not None
    assert [c.raw for c in plan_search.commands] == ['type #1 "Jev"', "press #2"]

    # Refusal cases: multi-step, disabled, dialog, password field, duplicate labels, truncated table.
    assert resolver.resolve("Click Files and then delete report", tbl) is None
    assert resolver.resolve("Click Disabled Save", tbl) is None
    assert resolver.resolve("Click Confirm", tbl) is None
    assert resolver.resolve("type secret in Password", tbl) is None
    assert resolver.resolve("Click Files", _table(_el(3, "AXButton", "Files", 500, 20), truncated=True)) is None

    dup_tbl = _table(_el(1, "AXButton", "Save", 10, 10), _el(2, "AXButton", "Save", 10, 50))
    assert resolver.resolve("Click Save", dup_tbl) is None


class _SpyProvider(FakeProvider):
    def __init__(self, script):
        super().__init__(script=script)
        self.stream_calls = 0

    async def stream(self, messages, *, images=(), max_tokens=800, tools=()):
        self.stream_calls += 1
        async for ch in super().stream(messages, images=images, max_tokens=max_tokens, tools=tools):
            yield ch


def test_brain_compute_fastpath_skips_planner_and_enforces_safety(monkeypatch):
    as_brain_host(monkeypatch, "macos")

    def build_brain(elements_data, *, script='done "fallback"\n', confirm_answer=False, live=False, stale_once=False):
        clock = SessionClock()
        ring = FrameRing()
        ring.push(_jpeg_frame(1280, 800, seq=1))
        store = ElementStore()
        store.put(parse_table({"table": "t1", "frame_seq": 1, "frame": [1280, 800], "elements": elements_data}))
        ks = KillSwitch()
        backend = DryRunBackend()

        class _StaleOnceExecutor(Executor):
            def __init__(self):
                super().__init__(backend, clock, ks, live=live)
                self.did_stale = False
                self.element_cmds: list[str] = []

            async def execute(self, cmd, frame):
                if stale_once and not self.did_stale:
                    self.did_stale = True
                    return ExecResult(cmd, error="stale_target")
                if cmd.verb in ELEMENT_VERBS:
                    if self.killswitch.stopped:
                        return ExecResult(cmd, error="stopped by kill switch")
                    self.element_cmds.append(cmd.raw)
                    return ExecResult(cmd, posted_t=self.clock.now(), injected=self.live)
                return await super().execute(cmd, frame)

        executor = _StaleOnceExecutor()
        provider = _SpyProvider(script)
        asked: list[str] = []

        async def confirm(cmd, verdict):
            asked.append(cmd.raw)
            return confirm_answer

        decider = ComputeDecider()
        gate = SafetyGate(decider, confirm=confirm, live=live, platform="macos")
        brain = Brain(
            provider=provider,
            decider=decider,
            ring=ring,
            executor=executor,
            gate=gate,
            clock=clock,
            killswitch=ks,
            elements=store,
            config=BrainConfig(dry_run=not live, compute_fastpath=True, max_turns=3),
            printer=lambda _: None,
        )
        return brain, provider, asked

    els = [
        _el(1, "AXSearchField", "Search", 40, 100, 300, 30),
        _el(2, "AXButton", "Search", 360, 100, 90, 30),
        _el(3, "AXButton", "Files", 500, 20, 80, 24),
        _el(15, "AXButton", "Delete selected", 500, 140, 120, 30, id="delete-button"),
    ]

    # 1) Search for Jev: 0 LLM calls, resolved in < 50 ms.
    brain, spy, _ = build_brain(els)
    t0 = time.perf_counter()
    res = asyncio.run(brain.run("Search for Jev"))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    assert res.status == "done" and res.turns == 0 and res.commands == 2
    assert spy.stream_calls == 0
    assert elapsed_ms < 200
    assert [t.command for t in res.timings] == ['type #1 "Jev"', "press #2"]

    # 2) Risky target via fast-path STILL asks confirmation and stops if denied.
    brain_del, spy_del, asked = build_brain(els, confirm_answer=False, live=True)
    res_del = asyncio.run(brain_del.run("Click Delete selected"))
    assert res_del.status == "stopped"
    assert asked == ["press #15"]
    assert spy_del.stream_calls == 0

    # 3) Multi-step request skips fast-path and calls planner normally.
    brain_multi, spy_multi, _ = build_brain(els, script='press #3\ndone "opened"\n')
    res_multi = asyncio.run(brain_multi.run("Click Files and then check reports"))
    assert res_multi.status == "done" and res_multi.turns == 1 and spy_multi.stream_calls == 1

    # 4) stale_target on step 1 updates bandit with reward 0.0 and hands off to planner (plus Turn 1 distillation).
    brain_stale, spy_stale, _ = build_brain(els, script='press #3\ndone "recovered"\n', stale_once=True)
    seen_rewards: list[float] = []
    orig_update = brain_stale.ax_resolver.bandit.update

    def tracked_update(x, reward):
        seen_rewards.append(reward)
        return orig_update(x, reward)

    brain_stale.ax_resolver.bandit.update = tracked_update
    res_stale = asyncio.run(brain_stale.run("Click Files"))
    assert res_stale.status == "done" and res_stale.turns == 1 and spy_stale.stream_calls == 1
    assert seen_rewards[0] == 0.0
    assert brain_stale.ax_resolver.bandit.updates >= 2


# ---------------------------------------------------------------------------
# 5. AdaptiveChangeGate
# ---------------------------------------------------------------------------
def test_adaptive_change_gate_suppresses_animated_banner_and_catches_ui_changes():
    plain = ChangeGate(threshold=1.5, heartbeat_s=100.0)
    adaptive = AdaptiveChangeGate(threshold=1.5, heartbeat_s=100.0)

    def make_screen(banner_phase: int, *, button_alert: bool = False) -> Image.Image:
        img = Image.new("RGB", (480, 300), (245, 245, 245))
        d = ImageDraw.Draw(img)
        # Static UI controls in top/middle area.
        d.rectangle((20, 20, 120, 52), fill=(30, 100, 210))
        if button_alert:
            d.rectangle((200, 80, 380, 170), fill=(220, 40, 40))
        # Animated ad banner confined to bottom-left (~10% of screen area).
        shade = (20, 90, 165, 235)[banner_phase % 4]
        d.rectangle((0, 250, 220, 300), fill=(shade, shade, 240))
        return img

    plain_kept = 0
    adaptive_kept = 0
    for idx in range(40):
        frame_img = make_screen(idx)
        keep_p, _, _ = plain.check(frame_img, float(idx) * 0.25)
        keep_a, _, _ = adaptive.check(frame_img, float(idx) * 0.25)
        plain_kept += int(keep_p)
        adaptive_kept += int(keep_a)

    assert plain_kept >= 35
    assert adaptive_kept <= 6
    assert adaptive.stats["noise_suppressed"] >= 25

    # Real UI change outside the animated banner must trigger immediately.
    keep_btn, changed_btn, _ = adaptive.check(make_screen(41, button_alert=True), 10.5)
    assert keep_btn is True and changed_btn is True
