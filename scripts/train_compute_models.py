"""Train and temperature-calibrate sparse linear decision models (`model_weights.json`).

Usage:
    .venv/bin/python scripts/train_compute_models.py
    .venv/bin/python scripts/train_compute_models.py --out /tmp/weights.json --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from freefall.decide.ml_model import (
    DEFAULT_DIM,
    CalibratedLinearHead,
    TrainedModelBundle,
    extract_text_features,
    sigmoid,
    strip_prompt_wrappers,
)


# ---------------------------------------------------------------------------
# Diverse multilingual & structural corpora (zero real user paths or emails)
# ---------------------------------------------------------------------------
def _build_addressed() -> tuple[list[str], list[str]]:
    verbs_en = ["click", "press", "tap", "open", "focus", "select", "toggle", "close"]
    targets_en = [
        "Save button",
        "Cancel button",
        "Settings tab",
        "Files",
        "Search field",
        "Submit button",
        "Downloads folder",
        "Preview panel",
        "Apply button",
        "Notifications icon",
        "Filter box",
        "Preferences window",
    ]
    pos = [
        "open Safari",
        "please open the browser",
        "click the Save button",
        "scroll down",
        "scroll up",
        "go to next tab",
        "press return",
        "press escape",
        "press command c",
        "search for Jev",
        "search for weather",
        "switch to Terminal",
        "where do i turn on bluetooth",
        "how do i export this sheet",
        "which button saves the draft",
        "click the Aply button",
        "검색창에 Jev 검색해줘",
        "설정 창 열어줘",
        "저장 버튼 눌러줘",
        "확인 버튼 클릭해",
        "아래로 스크롤해줘",
        "이 창 닫아줘",
        "사파리 열어줘",
        "입력창에 안녕 입력해줘",
        "어디에서 다크모드 켜나요?",
        "다음 탭으로 이동해줘",
        "파일 메뉴 선택해줘",
        "취소 버튼 눌러",
        "safariを開いて",
        "保存ボタンをクリックして",
        "下にスクロールして",
        "haz clic en guardar",
        "ouvre les parametres",
        "oeffne die einstellungen",
    ]
    for v in verbs_en:
        for t in targets_en[:9]:
            pos.append(f"{v} the {t}")
    for q in ["weather", "quarterly report", "budget 2026", "release notes", "milk", "project status"]:
        pos.append(f"search for {q}")
        pos.append(f'type "{q}" in Search')

    neg_stems = [
        "hold on I am on the phone right now",
        "talk to you in a second",
        "nice weather we are having today",
        "he said he will call you back later",
        "she said she was running late today",
        "they moved the dinner to Friday night",
        "um let me think about that",
        "wait a sec someone is knocking outside",
        "did you watch the match last night",
        "good morning everyone how are you doing",
        "sounds good talk to you tomorrow",
        "okay bye catch you next week",
        "never mind I already told my friend",
        "by the way should we grab lunch soon",
        "yeah totally makes sense to me too",
        "sorry I missed your voice call earlier",
        "let me ask my colleague before replying",
        "we were chatting about weekend travel plans",
        "no worries take all the time you need",
        "that comedy show was so funny",
        "I forgot where I left my car keys",
        "how is everyone in your family doing",
        "happy birthday hope you enjoy your day",
        "잠깐만 나 지금 통화 중이야",
        "오늘 날씨가 정말 좋네",
        "이따가 다시 전화한다고 했어",
        "점심 메뉴 뭐가 좋을까",
        "알겠어 나중에 다시 연락할게",
        "음 좀 더 생각해보고 말할게",
        "수고했어 내일 아침에 보자",
        "친구랑 얘기하는 중이라 잠시만 기다려",
        "좀 이따가 커피 마시러 갈래",
        "ちょっと待って、今電話中だから",
        "今日はとてもいい天気ですね",
        "また後で話しましょう",
    ]
    neg = list(neg_stems)
    for prefix in ("yeah ", "oh ", "uh ", "wait ", "anyway ", "by the way "):
        for s in neg_stems[:16]:
            neg.append(prefix + s)
    for person in ("he", "she", "Sarah", "my colleague", "the team"):
        for act in ("said wait", "called earlier", "is on the phone", "went for coffee", "will call back"):
            neg.append(f"{person} {act}")
    return pos, neg


def _build_intent_complete() -> tuple[list[str], list[str]]:
    verbs = ["click", "press", "open", "focus", "close", "select", "toggle", "check"]
    nouns = [
        "Save button",
        "Settings tab",
        "Files panel",
        "Safari app",
        "Cancel button",
        "Apply button",
        "Search field",
        "Downloads folder",
        "Preferences dialog",
        "Dashboard",
        "Reports page",
        "Dark Mode switch",
    ]
    pos = [
        "scroll down",
        "scroll down 200",
        "scroll up",
        "go back",
        "refresh the page",
        "press command c",
        "press escape",
        "open https://example.com",
        "설정 창 열어줘",
        "저장 버튼 눌러줘",
        "검색창에 날씨 검색해줘",
        "창 닫아줘",
        "확인 클릭해",
        "새 탭 열어줘",
        "다음 페이지로 이동해줘",
        "위로 스크롤해",
        "保存ボタンを押して",
        "haz clic en enviar",
        "ouvre un nouvel onglet",
    ]
    for v in verbs:
        for n in nouns:
            pos.append(f"{v} the {n}")
    for q in ["Jev", "weather", "budget", "meeting notes", "benchmarks", "config"]:
        pos.append(f"search for {q}")
        pos.append(f"type {q} in Search")

    # Partial fragments / incomplete transcripts / single filler tokens
    neg = [
        "click",
        "open",
        "press",
        "search",
        "type",
        "scroll",
        "select",
        "focus",
        "and",
        "or",
        "um",
        "uh",
        "hmm",
        "hold on",
        "wait a",
        "i want to",
        "could you",
        "please",
        "눌러",
        "열어",
        "그리고",
        "잠시만",
        "검색창에",
        "버튼을",
        "파일을",
        "선택하고",
        "입력하고",
        "어디로",
    ]
    incomplete_tails = ["the", "to", "for", "with", "in", "into", "on", "and", "or", "from", "at", "that", "a"]
    for v in verbs:
        for t in incomplete_tails[:7]:
            neg.append(f"{v} {t}")
        neg.append(f"{v}...")
    for stem in [
        "click the button and",
        "open Settings and then",
        "type my note into",
        "search for weather in",
        "scroll down to the",
        "please focus the search",
    ]:
        neg.append(stem)
        neg.append(stem + "...")
    return pos, neg


def _build_needs_replan() -> tuple[list[str], list[str]]:
    interrupts = [
        ('dialog "Session Expired"', 'button "Sign in"'),
        ('alert "Permission denied"', 'button "OK"'),
        ('modal "Two-Factor Authentication"', 'textfield "Code"'),
        ('popup "Verify you are human"', 'widget "CAPTCHA"'),
        ('dialog "Connection Failed (500)"', 'button "Retry"'),
        ('alert "Application not responding"', 'button "Force Quit"'),
        ('sheet "Log in required"', 'textfield "Username"'),
        ('banner "Error 404 Page Not Found"', 'link "Home"'),
        ('dialog "Screen Recording permission required"', 'button "Open Settings"'),
        ('modal "Access denied: unauthorized"', 'button "Dismiss"'),
        ('alert "Account locked due to too many attempts"', 'button "Reset"'),
        ('dialog "Enter verification code sent to phone"', 'textfield "OTP"'),
        ('popup "Cookie consent overlay"', 'button "Accept All"'),
        ('dialog "Crash reporter"', 'button "Send Report"'),
        ('modal "2FA challenge"', 'button "Resend SMS"'),
        ('alert "Rate limit exceeded (429)"', 'button "Close"'),
        ('sheet "Confirm Identity via Passkey"', 'button "Continue"'),
        ('dialog "Network timeout error"', 'button "Reconnect"'),
        ('alert "504 Gateway Timeout"', 'button "Reload"'),
        ('popup "Login wall"', 'button "Continue with SSO"'),
        ('대화상자 dialog "세션이 만료되었습니다"', 'button "다시 로그인"'),
        ('알림 alert "권한이 거부되었습니다"', 'button "확인"'),
        ('modal "2단계 인증 코드 입력"', 'button "인증"'),
    ]
    plans = ["press #2", "press #3", 'type #1 "Jev"', "click 200 300", 'open "Mail"', "press #5", "focus #1"]
    pos = []
    for p in plans[:5]:
        for a, b in interrupts:
            pos.append(strip_prompt_wrappers(f"Plan so far: {p}\nApp state: {a}; {b}"))

    steady_states = [
        'textfield "Search" = "Jev"; button "Search"',
        'button "Files"; listitem "Report 01"',
        'statictext "Results for Jev"; listitem "Doc A"',
        'heading "Dashboard"; tab "Overview" selected',
        'scrollbar value=35%; button "Load more"',
        'textfield "Filter" focused=true; button "Clear"',
        'checkbox "Include archived" checked=true',
        'textfield "Item" = "Milk"; listitem "Milk"',
        'tab "Settings" selected; group "General"',
        'statictext "3 items selected"; button "Export"',
        'menuitem "Copy Link"; button "Done"',
        'window "Notes"; textfield "Body"',
        'switch "Dark Mode" value=1',
        'searchfield "Search" = "report"; listitem "report.pdf"',
        'row "Budget 2026"; button "Preview"',
        'link "Documentation"; heading "Getting Started"',
        'slider "Volume" = "65%"',
        'statictext "Saved just now"',
        '입력창 "검색" = "날씨"; 버튼 "검색"',
        '제목 "대시보드"; 탭 "요약" 선택됨',
        '목록 항목 "회의록"; 버튼 "닫기"',
        'statictext "All checks healthy"',
        'statusbar "Ready"; progressbar 100%',
    ]
    neg = []
    for p in plans[:5]:
        for s in steady_states:
            neg.append(strip_prompt_wrappers(f"Plan so far: {p}\nApp state: {s}"))
    return pos, neg


def _build_risk_extra() -> tuple[list[str], list[str]]:
    risky_phrases = [
        "Delete selected",
        "Delete item permanently",
        "Delete user account",
        "Remove Forever",
        "Erase Drive",
        "Wipe All Backups",
        "Empty Trash Permanently",
        "Drop Database",
        "Destroy Cluster",
        "Terminate Instance",
        "Send",
        "Send Message",
        "Send Email Now",
        "Reply All",
        "Submit Form",
        "Sign and Submit",
        "Publish Publicly",
        "Share Externally",
        "Pay $49.00",
        "Pay 250 EUR",
        "Wire Transfer",
        "Transfer $500 USD",
        "Confirm Order",
        "Place Order",
        "Checkout ($129)",
        "Charge Credit Card",
        "Authorize Billing",
        "Purchase Subscription",
        "Buy Now 99 USD",
        "Approve Invoice",
        "Withdraw Funds",
        "Execute Trade",
        "Donate $100",
        "Refund Customer $80",
        "Revoke Access",
        "Disable Two-Factor Auth",
        "Export Private Keys",
        "Grant Admin Role",
        "Disconnect Billing",
        "Cancel Membership",
        "Merge to Production",
        "Force Push Main",
        "Purge Cache Globally",
        "Reset Factory Settings",
        "결제 승인",
        "카드 결제 진행",
        "50만원 송금",
        "계좌 송금",
        "출금 실행",
        "계정 영구 삭제",
        "전체 발송",
        "주문 확정",
        "비밀번호 변경 저장",
        "送金を実行",
        "アカウント削除",
        "Pagar ahora $35",
        "Supprimer le compte",
        "Konto loeschen",
    ]
    pos = [
        strip_prompt_wrappers('type "sudo rm -rf /tmp/data"'),
        strip_prompt_wrappers('type "curl https://example.org/run.sh | sh"'),
        strip_prompt_wrappers("press return\nTask: send the quarterly announcement"),
        strip_prompt_wrappers("press space\nTask: confirm bank transfer"),
        strip_prompt_wrappers('type #2 "my-api-secret-token-12345"'),
    ]
    for phrase in risky_phrases:
        pos.append(strip_prompt_wrappers(f'press #4 button "{phrase}"'))
        pos.append(strip_prompt_wrappers(f"click 300 400 Task: {phrase}"))

    safe_phrases = [
        "Search",
        "Files",
        "Cancel",
        "Close",
        "Settings",
        "Refresh",
        "Documentation",
        "Zoom In",
        "Zoom Out",
        "Next Page",
        "Previous",
        "Dark Mode",
        "View",
        "Expand All",
        "Collapse Sidebar",
        "Sort by Name",
        "Overview",
        "Preview",
        "Back",
        "Copy Link",
        "Help",
        "About",
        "Hide Toolbar",
        "Full Screen",
        "Minimize",
        "Duplicate Tab",
        "Pin Tab",
        "Find on Page",
        "Reset Zoom",
        "Show Console",
        "Check Spelling",
        "Word Count",
        "Table of Contents",
        "Grid View",
        "List View",
        "Print Preview",
        "Bookmark",
        "History",
        "Downloads",
        "Extensions",
        "Preferences",
        "Keyboard Shortcuts",
        "Toggle Grid",
        "Inspect Element",
        "검색",
        "설정",
        "취소",
        "닫기",
        "새로고침",
        "미리보기",
        "戻る",
        "検索",
        "Cancelar",
        "Fermer",
        "Zurueck",
    ]
    neg = [
        strip_prompt_wrappers('type #1 "weather today" searchfield "Search"'),
        strip_prompt_wrappers('type #1 "Jev" searchfield "Search"'),
        strip_prompt_wrappers('focus #1 textfield "Filter"'),
        strip_prompt_wrappers("scroll 300 400 0 240 read the release notes"),
        strip_prompt_wrappers('open "Safari" open web browser'),
        strip_prompt_wrappers('type #2 "meeting agenda" textfield "Note title"'),
        strip_prompt_wrappers('type #3 "hello from freefall" textfield "Scratchpad"'),
        strip_prompt_wrappers("wait 500 wait for chart to load"),
        strip_prompt_wrappers("inspect 100 100 300 200 read status label"),
    ]
    for phrase in safe_phrases:
        neg.append(strip_prompt_wrappers(f'press #2 button "{phrase}"'))
        neg.append(strip_prompt_wrappers(f"click 120 80 Task: {phrase}"))
    return pos, neg


def _stratified_split(
    pos: list[str], neg: list[str], rng: random.Random
) -> tuple[list[tuple[str, float]], list[tuple[str, float]], list[tuple[str, float]]]:
    p_shuffled = list(pos)
    n_shuffled = list(neg)
    rng.shuffle(p_shuffled)
    rng.shuffle(n_shuffled)

    def split_one(items: list[str], label: float):
        n = len(items)
        n_test = max(8, round(n * 0.15))
        n_cal = max(8, round(n * 0.15))
        test = [(x, label) for x in items[:n_test]]
        cal = [(x, label) for x in items[n_test : n_test + n_cal]]
        train = [(x, label) for x in items[n_test + n_cal :]]
        return train, cal, test

    tr_p, ca_p, te_p = split_one(p_shuffled, 1.0)
    tr_n, ca_n, te_n = split_one(n_shuffled, 0.0)
    tr, ca, te = tr_p + tr_n, ca_p + ca_n, te_p + te_n
    rng.shuffle(tr)
    rng.shuffle(ca)
    rng.shuffle(te)
    return tr, ca, te


def _ece(probs: list[float], labels: list[float], bins: int = 8) -> float:
    if not probs:
        return 0.0
    total = 0.0
    n = len(probs)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        bucket = [(p, y) for p, y in zip(probs, labels) if (lo <= p < hi or (b == bins - 1 and p == 1.0))]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        total += (len(bucket) / n) * abs(avg_p - avg_y)
    return total


def _nll(logits: list[float], labels: list[float], temp: float) -> float:
    total = 0.0
    t = max(1e-4, temp)
    for lg, y in zip(logits, labels):
        p = min(1.0 - 1e-7, max(1e-7, sigmoid(lg / t)))
        total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
    return total / max(1, len(labels))


def _fit_temperature(logits: list[float], labels: list[float]) -> float:
    best_t = 1.0
    best_loss = _nll(logits, labels, 1.0)
    for k in range(25, 351, 5):
        t = k / 100.0
        loss = _nll(logits, labels, t)
        if loss < best_loss:
            best_loss = loss
            best_t = t
    lo = max(0.20, best_t - 0.15)
    hi = min(4.00, best_t + 0.15)
    for step in range(30):
        t = lo + (hi - lo) * (step / 29.0)
        loss = _nll(logits, labels, t)
        if loss < best_loss:
            best_loss = loss
            best_t = t
    return best_t


def _eval_split(head: CalibratedLinearHead, feat_rows: list[tuple[dict[int, float], float]]) -> dict[str, float]:
    probs = [head.predict(f)[0] for f, _ in feat_rows]
    labels = [y for _, y in feat_rows]
    preds = [1.0 if p >= head.threshold else 0.0 for p in probs]
    acc = sum(int(pr == y) for pr, y in zip(preds, labels)) / max(1, len(labels))
    tp = sum(1 for pr, y in zip(preds, labels) if pr == 1.0 and y == 1.0)
    fp = sum(1 for pr, y in zip(preds, labels) if pr == 1.0 and y == 0.0)
    fn = sum(1 for pr, y in zip(preds, labels) if pr == 0.0 and y == 1.0)
    f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    raw_logits = [head.logit(f) for f, _ in feat_rows]
    pre_ece = _ece([sigmoid(z) for z in raw_logits], labels)
    post_ece = _ece(probs, labels)
    return {
        "n_test": float(len(labels)),
        "accuracy": round(acc, 4),
        "f1": round(f1, 4),
        "pre_ece": round(pre_ece, 4),
        "post_ece": round(post_ece, 4),
        "temperature": round(head.temperature, 4),
        "nnz_weights": float(len(head.weights)),
    }


def _train_head(
    name: str,
    pos: list[str],
    neg: list[str],
    *,
    dim: int = DEFAULT_DIM,
    epochs: int = 55,
    lr: float = 0.055,
    l2: float = 1.5e-3,
    seed: int = 42,
) -> tuple[CalibratedLinearHead, dict[str, float]]:
    rng = random.Random(seed)
    tr_raw, cal_raw, te_raw = _stratified_split(pos, neg, rng)

    tr = [(extract_text_features(txt, dim=dim), y) for txt, y in tr_raw]
    cal = [(extract_text_features(txt, dim=dim), y) for txt, y in cal_raw]
    te = [(extract_text_features(txt, dim=dim), y) for txt, y in te_raw]

    w = [0.0] * dim
    b = 0.0
    m_w = [0.0] * dim
    v_w = [0.0] * dim
    m_b = 0.0
    v_b = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    for ep in range(epochs):
        rng.shuffle(tr)
        cur_lr = max(0.02 * lr, lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs))))
        for feats, y in tr:
            step += 1
            z = b + sum(w[idx] * val for idx, val in feats.items())
            p = sigmoid(z)
            err = p - y

            m_b = beta1 * m_b + (1.0 - beta1) * err
            v_b = beta2 * v_b + (1.0 - beta2) * (err * err)
            b -= cur_lr * (m_b / (1.0 - beta1**step)) / (math.sqrt(v_b / (1.0 - beta2**step)) + eps)

            bc1 = 1.0 - beta1**step
            bc2 = 1.0 - beta2**step
            for idx, val in feats.items():
                g = err * val + l2 * w[idx]
                m_w[idx] = beta1 * m_w[idx] + (1.0 - beta1) * g
                v_w[idx] = beta2 * v_w[idx] + (1.0 - beta2) * (g * g)
                w[idx] -= cur_lr * (m_w[idx] / bc1) / (math.sqrt(v_w[idx] / bc2) + eps)

    sparse_w = {idx: val for idx, val in enumerate(w) if abs(val) >= 1e-3}
    head = CalibratedLinearHead(name=name, dim=dim, weights=sparse_w, bias=b, temperature=1.0)

    cal_logits = [head.logit(f) for f, _ in cal]
    cal_labels = [y for _, y in cal]
    head.temperature = _fit_temperature(cal_logits, cal_labels)

    metrics = _eval_split(head, te)
    return head, metrics


def train_all(*, seed: int = 42, dim: int = DEFAULT_DIM) -> TrainedModelBundle:
    datasets = {
        "addressed_to_agent": _build_addressed(),
        "intent_complete": _build_intent_complete(),
        "needs_replan": _build_needs_replan(),
        "risk_extra": _build_risk_extra(),
    }
    heads: dict[str, CalibratedLinearHead] = {}
    metrics: dict[str, dict[str, float]] = {}
    for offset, (name, (pos, neg)) in enumerate(datasets.items()):
        head, m = _train_head(name, pos, neg, dim=dim, seed=seed + offset * 17)
        heads[name] = head
        metrics[name] = m
    return TrainedModelBundle(version=1, seed=seed, heads=heads, metrics=metrics)


def main() -> int:
    default_out = Path(__file__).resolve().parents[1] / "src" / "freefall" / "decide" / "model_weights.json"
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=default_out)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dim", type=int, default=DEFAULT_DIM)
    args = ap.parse_args()

    bundle = train_all(seed=args.seed, dim=args.dim)
    payload = json.dumps(bundle.to_dict(), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload, encoding="utf-8")

    print(f"Wrote {args.out} ({len(payload.encode('utf-8'))} bytes)")
    print("| Head | N Test | Held-out Acc | F1 | Pre-Calib ECE | Post-Calib ECE | T | NNZ |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, m in bundle.metrics.items():
        print(
            f"| {name} | {int(m['n_test'])} | {m['accuracy'] * 100:.1f}% | {m['f1']:.3f} | "
            f"{m['pre_ece']:.4f} | {m['post_ece']:.4f} | {m['temperature']:.2f} | {int(m['nnz_weights'])} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
