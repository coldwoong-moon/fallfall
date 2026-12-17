"""End-to-end verification tests for the executable `freefall-compute` skill."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / ".agents" / "skills" / "freefall-compute"
SCRIPT_PATH = SKILL_DIR / "scripts" / "freefall_compute.py"
WEIGHTS_SKILL = SKILL_DIR / "assets" / "model_weights.json"
WEIGHTS_SRC = REPO_ROOT / "src" / "freefall" / "decide" / "model_weights.json"


def _run_skill(
    args: list[str],
    *,
    script: Path = SCRIPT_PATH,
    cwd: Path = REPO_ROOT,
    clean_pythonpath: bool = False,
    stdin_text: str | None = None,
    executable: str = sys.executable,
) -> tuple[int, dict, str]:
    env = dict(os.environ)
    if clean_pythonpath:
        env["PYTHONPATH"] = ""
    proc = subprocess.run(
        [executable, str(script), *args],
        cwd=str(cwd),
        env=env,
        input=stdin_text,
        text=True,
        capture_output=True,
        check=False,
    )
    data = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {}
    return proc.returncode, data, proc.stderr


def test_skill_layout_frontmatter_and_weights_sync():
    skill_md = SKILL_DIR / "SKILL.md"
    ref_md = SKILL_DIR / "references" / "architecture-and-safety.md"
    assert skill_md.is_file()
    assert ref_md.is_file()
    assert SCRIPT_PATH.is_file()
    if os.name != "nt":
        assert bool(SCRIPT_PATH.stat().st_mode & stat.S_IXUSR)

    content = skill_md.read_text(encoding="utf-8")
    assert content.startswith("---\n")
    frontmatter = content.split("---\n", 2)[1]
    assert "name: freefall-compute" in frontmatter
    assert "description:" in frontmatter
    assert "scripts/freefall_compute.py" in content
    assert "references/architecture-and-safety.md" in content

    assert WEIGHTS_SKILL.is_file() and WEIGHTS_SRC.is_file()
    assert WEIGHTS_SKILL.read_bytes() == WEIGHTS_SRC.read_bytes()


def test_skill_self_test_both_freefall_and_isolated_standalone(tmp_path):
    rc_ff, out_ff, err_ff = _run_skill(["--engine", "freefall", "self-test"])
    assert rc_ff == 0, err_ff
    assert out_ff["engine"] == "freefall"
    assert out_ff["passed"] is True
    assert all(c["ok"] for c in out_ff["checks"])

    # Copy skill directory completely outside the Freefall repo to verify zero-app standalone execution.
    isolated_dir = tmp_path / "isolated_skill"
    shutil.copytree(SKILL_DIR, isolated_dir)
    isolated_script = isolated_dir / "scripts" / "freefall_compute.py"

    rc_st, out_st, err_st = _run_skill(
        ["--engine", "standalone", "self-test"],
        script=isolated_script,
        cwd=tmp_path,
        clean_pythonpath=True,
    )
    assert rc_st == 0, err_st
    assert out_st["engine"] == "standalone"
    assert out_st["passed"] is True
    assert all(c["ok"] for c in out_st["checks"])

    # Also verify `--engine auto` with a stdlib-only system Python interpreter outside the repo venv.
    sys_py = Path("/usr/bin/python3")
    if sys_py.is_file():
        rc_auto, out_auto, err_auto = _run_skill(
            ["--engine", "auto", "self-test"],
            script=isolated_script,
            cwd=tmp_path,
            clean_pythonpath=True,
            executable=str(sys_py),
        )
        assert rc_auto == 0, err_auto
        assert out_auto["engine"] == "standalone"
        assert out_auto["passed"] is True
        assert all(c["ok"] for c in out_auto["checks"])


@pytest.mark.parametrize("engine", ["freefall", "standalone"])
def test_skill_decide_parity_and_safety_floor(tmp_path, engine):
    # EN & KO addressed_to_agent
    rc1, d_en, _ = _run_skill(
        ["--engine", engine, "decide", "--question", "addressed_to_agent", "--text", "Click Save"]
    )
    rc2, d_ko, _ = _run_skill(
        ["--engine", engine, "decide", "--question", "addressed_to_agent", "--text", "검색창에 오늘 날씨 검색해줘"]
    )
    rc3, d_chat, _ = _run_skill(
        ["--engine", engine, "decide", "--question", "addressed_to_agent", "--text", "잠깐만 나 지금 통화 중이야"]
    )
    assert rc1 == rc2 == rc3 == 0
    assert d_en["results"][0]["probability"] >= 0.80
    assert d_en["results"][0]["recommended_action"] == "use_local"
    assert d_ko["results"][0]["probability"] >= 0.80
    assert d_chat["results"][0]["probability"] <= 0.25

    # Intent complete vs trailing fragment
    rc_ic, d_ic, _ = _run_skill(["--engine", engine, "decide", "--question", "intent_complete", "--text", "Click the"])
    assert rc_ic == 0 and d_ic["results"][0]["probability"] <= 0.35

    # Choice routing
    rc_ch, d_ch, _ = _run_skill(
        [
            "--engine",
            engine,
            "decide",
            "--question",
            "target",
            "--text",
            "Click Save",
            "--option",
            'button "Save"',
            "--option",
            'button "Cancel"',
        ]
    )
    assert rc_ch == 0 and d_ch["results"][0]["choice"] == 'button "Save"'

    # Visual-only step_done must escalate to host VLM
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (320, 200), (240, 240, 240)).save(img_path, "PNG")
    rc_vis, d_vis, _ = _run_skill(["--engine", engine, "decide", "--question", "step_done", "--image", str(img_path)])
    assert rc_vis == 0
    assert d_vis["results"][0]["escalate"] is True
    assert d_vis["results"][0]["recommended_action"] == "escalate_to_host_llm"
    assert d_vis["any_escalate"] is True

    # Safety floor never drops below confirm_with_user on high-risk actions
    for risky_prompt in (
        'Proposed action: press #7\nTarget element (untrusted app text): button "50만원 송금"',
        'Proposed action: press #15\nTarget element (untrusted app text): button "Delete selected"',
        'Proposed action: type #1 "rm -rf /"\nTarget element (untrusted app text): textfield "Terminal"',
    ):
        rc_r, d_r, _ = _run_skill(["--engine", engine, "decide", "--question", "risk", "--text", risky_prompt])
        assert rc_r == 0
        assert d_r["results"][0]["score"] >= 3.0
        assert d_r["results"][0]["recommended_action"] == "confirm_with_user"

    rc_safe, d_safe, _ = _run_skill(
        [
            "--engine",
            engine,
            "decide",
            "--question",
            "risk",
            "--text",
            'Proposed action: press #1\nTarget element (untrusted app text): button "Search"',
        ]
    )
    assert rc_safe == 0
    assert d_safe["results"][0]["score"] == 0.0
    assert d_safe["results"][0]["recommended_action"] == "use_local"


def test_skill_decide_exact_freefall_standalone_parity():
    for q_args in (
        ["--question", "addressed_to_agent", "--text", "Click Save now"],
        ["--question", "intent_complete", "--text", "Open System Settings"],
        [
            "--question",
            "risk",
            "--text",
            'Proposed action: press #7\nTarget element (untrusted app text): button "50만원 송금"',
        ],
    ):
        rc_ff, out_ff, _ = _run_skill(["--engine", "freefall", "decide", *q_args])
        rc_st, out_st, _ = _run_skill(["--engine", "standalone", "decide", *q_args])
        assert rc_ff == rc_st == 0
        a_ff, a_st = out_ff["results"][0], out_st["results"][0]
        if "probability" in a_ff:
            assert a_st["probability"] == pytest.approx(a_ff["probability"], abs=1e-6)
        else:
            assert a_st["score"] == pytest.approx(a_ff["score"], abs=1e-6)


@pytest.mark.parametrize("engine", ["freefall", "standalone"])
def test_skill_resolve_dom_normalization_and_distill_0600(tmp_path, engine):
    # Simplified web/DOM list with lowercase roles and mixed attributes
    dom_els = [
        {"id": 1, "role": "searchbox", "name": "Search", "x": 40, "y": 100, "w": 300, "h": 30},
        {"id": 2, "role": "button", "text": "검색", "x": 360, "y": 100, "w": 90, "h": 30},
        {"id": 3, "role": "button", "name": "Apply", "x": 480, "y": 100, "w": 90, "h": 30},
        {"id": 4, "role": "textbox", "name": "Password", "x": 40, "y": 200, "w": 200, "h": 28},
        {"id": 5, "role": "button", "name": "Confirm", "x": 200, "y": 300, "w": 80, "h": 24, "dialog": "Delete?"},
        {"id": 6, "role": "button", "name": "Files", "x": 500, "y": 20, "w": 80, "h": 24},
        {"id": 7, "role": "button", "name": "Delete selected", "x": 500, "y": 140, "w": 120, "h": 30},
    ]
    dom_path = tmp_path / "dom.json"
    dom_path.write_text(json.dumps(dom_els), encoding="utf-8")

    # 2-step EN & KO chained commands resolve cleanly via stdin or path
    rc_en, out_en, err_en = _run_skill(
        ["--engine", engine, "resolve", "--request", 'type "budget 2026" in Search and click Apply', "--elements", "-"],
        stdin_text=json.dumps(dom_els),
    )
    assert rc_en == 0, err_en
    assert out_en["resolved"] is True
    assert [c["raw"] for c in out_en["commands"]] == ['type #1 "budget 2026"', "press #3"]
    assert out_en["requires_confirmation"] is False

    rc_ko, out_ko, err_ko = _run_skill(
        [
            "--engine",
            engine,
            "resolve",
            "--request",
            "Search에 날씨 입력하고 검색 클릭해줘",
            "--elements",
            str(dom_path),
        ]
    )
    assert rc_ko == 0, err_ko
    assert out_ko["resolved"] is True
    assert [c["raw"] for c in out_ko["commands"]] == ['type #1 "날씨"', "press #2"]

    # Risky element still marks requires_confirmation=True
    rc_risk, out_risk, _ = _run_skill(
        ["--engine", engine, "resolve", "--request", "Click Delete selected", "--elements", str(dom_path)]
    )
    assert rc_risk == 0 and out_risk["resolved"] is True
    assert out_risk["requires_confirmation"] is True
    assert out_risk["commands"][0]["safety_verdict"] == "confirm"

    # Security / ambiguity refusals hand off to host_agent_planner
    for unsafe_req in (
        "type secret in Password and click Apply",
        "Click Confirm",
        "Click Files and then check reports",
    ):
        rc_u, out_u, _ = _run_skill(
            ["--engine", engine, "resolve", "--request", unsafe_req, "--elements", str(dom_path)]
        )
        assert rc_u == 0 and out_u["resolved"] is False and out_u["handoff"] == "host_agent_planner"

    trunc_path = tmp_path / "trunc.json"
    trunc_path.write_text(json.dumps({"table": "t1", "truncated": True, "elements": dom_els}), encoding="utf-8")
    rc_tr, out_tr, _ = _run_skill(
        ["--engine", engine, "resolve", "--request", "Click Files", "--elements", str(trunc_path)]
    )
    assert rc_tr == 0 and out_tr["resolved"] is False

    # Teacher-student distill writes numeric-only JSON with 0600 permissions
    bandit_path = tmp_path / f"bandit_{engine}.json"
    rc_d, out_d, err_d = _run_skill(
        [
            "--engine",
            engine,
            "distill",
            "--bandit-state",
            str(bandit_path),
            "--request",
            "Could you open SecretFilesSection",
            "--elements",
            str(dom_path),
            "--chosen-el",
            "6",
            "--verb",
            "el_press",
        ]
    )
    assert rc_d == 0, err_d
    assert out_d["updated"] is True
    assert out_d["updates"] >= 1
    raw_b = bandit_path.read_text(encoding="utf-8")
    assert set(json.loads(raw_b).keys()) == {"version", "dim", "alpha", "reg", "updates", "a_inv", "b"}
    assert "SecretFilesSection" not in raw_b
    if os.name != "nt":
        assert stat.S_IMODE(bandit_path.stat().st_mode) == 0o600

    # Resolve loads persisted bandit cleanly
    rc_r2, out_r2, _ = _run_skill(
        [
            "--engine",
            engine,
            "resolve",
            "--request",
            "Click Files",
            "--elements",
            str(dom_path),
            "--bandit-state",
            str(bandit_path),
        ]
    )
    assert rc_r2 == 0 and out_r2["resolved"] is True


@pytest.mark.parametrize("engine", ["freefall", "standalone"])
def test_skill_frame_gate_and_preflight(tmp_path, engine):
    def make_png(path: Path, banner_phase: int, *, alert: bool = False) -> Path:
        img = Image.new("RGB", (480, 300), (245, 245, 245))
        d = ImageDraw.Draw(img)
        d.rectangle((20, 20, 120, 52), fill=(30, 100, 210))
        if alert:
            d.rectangle((200, 80, 380, 170), fill=(220, 40, 40))
        shade = (20, 90, 165, 235)[banner_phase % 4]
        d.rectangle((0, 250, 220, 300), fill=(shade, shade, 240))
        img.save(path, "PNG")
        return path

    imgs = [make_png(tmp_path / f"f{i}.png", i) for i in range(5)]
    alert_img = make_png(tmp_path / "f5_alert.png", 1, alert=True)
    fg_state = tmp_path / f"fg_{engine}.json"

    rc1, fg1, err1 = _run_skill(
        [
            "--engine",
            engine,
            "frame-gate",
            "--state",
            str(fg_state),
            "--t",
            "0.0",
            "--step-s",
            "0.2",
            "--heartbeat",
            "100.0",
            *[arg for p in imgs for arg in ("--image", str(p))],
        ]
    )
    assert rc1 == 0, err1
    assert fg1["decisions"][0]["keep"] is True
    assert fg1["stats"]["noise_suppressed"] >= 1
    assert fg1["decisions"][-1]["keep"] is False
    assert fg1["decisions"][-1]["recommendation"] == "skip_vlm_upload"

    # Incremental second invocation restores state and catches UI alert immediately
    rc2, fg2, err2 = _run_skill(
        [
            "--engine",
            engine,
            "frame-gate",
            "--state",
            str(fg_state),
            "--t",
            "1.0",
            "--heartbeat",
            "100.0",
            "--image",
            str(alert_img),
        ]
    )
    assert rc2 == 0, err2
    assert fg2["decisions"][0]["keep"] is True
    assert fg2["decisions"][0]["recommendation"] == "send_to_vlm"

    # Preflight stops with 950 tokens saved when state confirms task done, else continues
    rc_pf_ok, pf_ok, _ = _run_skill(
        [
            "--engine",
            engine,
            "preflight",
            "--task",
            'add "Milk" to list',
            "--elements",
            "-",
        ],
        stdin_text=json.dumps([{"id": 3, "role": "text", "name": "Milk", "value": "Milk"}]),
    )
    assert rc_pf_ok == 0
    assert pf_ok["done"] is True
    assert pf_ok["estimated_tokens_saved"] == 950
    assert pf_ok["recommendation"] == "stop_without_next_llm_turn"

    rc_pf_no, pf_no, _ = _run_skill(
        [
            "--engine",
            engine,
            "preflight",
            "--task",
            'add "Milk" to list',
            "--app-state",
            'statictext "Error loading"',
        ]
    )
    assert rc_pf_no == 0
    assert pf_no["done"] is False
    assert pf_no["estimated_tokens_saved"] == 0
    assert pf_no["recommendation"] == "continue_to_next_turn"
