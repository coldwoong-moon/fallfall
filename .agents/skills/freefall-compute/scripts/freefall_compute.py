#!/usr/bin/env python3
"""Freefall 5-Tier Compute-First Decision & UI Action Skill CLI.

Operates directly as an agent skill (no separate desktop app or daemon required).
Supports two execution engines:
- `freefall`: uses the native `freefall` package when installed or when running inside a Freefall repo checkout.
- `standalone`: pure Python stdlib (+ optional Pillow for frame/image ops) bundled with calibrated `model_weights.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib
import io
import json
import math
import os
import re
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from PIL import Image, ImageChops, ImageStat

    _HAS_PIL = True
except ImportError:  # pragma: no cover - tested explicitly when Pillow unavailable
    Image = None  # type: ignore[assignment]
    ImageChops = None  # type: ignore[assignment]
    ImageStat = None  # type: ignore[assignment]
    _HAS_PIL = False


SKILL_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_PATH = SKILL_DIR / "assets" / "model_weights.json"

_DOM_ROLE_MAP = {
    "button": "AXButton",
    "link": "AXLink",
    "textbox": "AXTextField",
    "input": "AXTextField",
    "textfield": "AXTextField",
    "text_field": "AXTextField",
    "textarea": "AXTextArea",
    "text_area": "AXTextArea",
    "searchbox": "AXSearchField",
    "search": "AXSearchField",
    "searchfield": "AXSearchField",
    "search_field": "AXSearchField",
    "combobox": "AXComboBox",
    "select": "AXComboBox",
    "tab": "AXTab",
    "checkbox": "AXCheckBox",
    "menuitem": "AXMenuItem",
    "menu_item": "AXMenuItem",
    "menubutton": "AXMenuButton",
    "menu_button": "AXMenuButton",
    "popupbutton": "AXPopUpButton",
    "popup_button": "AXPopUpButton",
    "radio": "AXRadioButton",
    "radiobutton": "AXRadioButton",
    "radio_button": "AXRadioButton",
    "text": "AXStaticText",
    "statictext": "AXStaticText",
    "static_text": "AXStaticText",
    "label": "AXStaticText",
    "heading": "AXStaticText",
}

_NAME_KEYS = ("title", "label", "placeholder", "help", "id")
_TEXT_KEYS = ("title", "label", "placeholder", "id", "value", "help", "ancestor", "dialog")
_LAYERS = ("menu", "popover", "sheet", "dialog")


# ---------------------------------------------------------------------------
# Engine selection & JSON payload normalization
# ---------------------------------------------------------------------------
def _locate_repo_src() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "src"
        if (candidate / "freefall" / "decide" / "compute.py").is_file():
            return candidate
    return None


def select_engine(requested: str) -> str:
    if requested == "standalone":
        return "standalone"
    try:
        importlib.import_module("freefall.decide.compute")
        importlib.import_module("freefall.ax_compute")
        return "freefall"
    except ImportError:
        repo_src = _locate_repo_src()
        if repo_src is not None and str(repo_src) not in sys.path:
            sys.path.insert(0, str(repo_src))
            try:
                importlib.import_module("freefall.decide.compute")
                importlib.import_module("freefall.ax_compute")
                return "freefall"
            except ImportError:
                pass
    if requested == "freefall":
        raise RuntimeError("Requested --engine freefall, but the 'freefall' package is not importable.")
    return "standalone"


def _normalize_role(raw_role: Any) -> str:
    s = str(raw_role or "").strip()
    if not s:
        return "AXButton"
    if s.startswith("AX"):
        return s[:64]
    key = s.lower().replace("-", "_").replace(" ", "_")
    return _DOM_ROLE_MAP.get(key, s[:64])


def normalize_elements_payload(raw: Any) -> dict[str, Any]:
    """Normalize either a Freefall ElementTable JSON dict or a DOM/UI list."""
    if isinstance(raw, dict) and isinstance(raw.get("elements"), list):
        table_id = str(raw.get("table") or "skill")[:64] or "skill"
        raw_seq = raw.get("frame_seq")
        seq = raw_seq if type(raw_seq) is int and raw_seq >= 0 else 1
        truncated = bool(raw.get("truncated", False))
        raw_frame = raw.get("frame")
        items = raw["elements"]
    elif isinstance(raw, list):
        table_id = "skill"
        seq = 1
        truncated = False
        raw_frame = None
        items = raw
    else:
        raise ValueError("Elements payload must be an ElementTable JSON object or a list of element dicts.")

    used_ids: set[int] = set()
    for item in items:
        if isinstance(item, dict) and type(item.get("n")) is int and item["n"] >= 1:
            used_ids.add(item["n"])

    next_n = 1
    normalized_els: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each element entry must be a JSON object.")
        raw_n = item.get("n")
        if type(raw_n) is int and raw_n >= 1:
            el_n = raw_n
        else:
            raw_id = item.get("id")
            if type(raw_id) is int and raw_id >= 1 and raw_id not in used_ids:
                el_n = raw_id
            elif isinstance(raw_id, str) and raw_id.isdigit() and int(raw_id) >= 1 and int(raw_id) not in used_ids:
                el_n = int(raw_id)
            else:
                while next_n in used_ids:
                    next_n += 1
                el_n = next_n
            used_ids.add(el_n)

        role = _normalize_role(item.get("role"))
        x = int(item.get("x", 0)) if isinstance(item.get("x", 0), (int, float)) else 0
        y = int(item.get("y", 0)) if isinstance(item.get("y", 0), (int, float)) else 0
        w = max(1, int(item.get("w", 80)) if isinstance(item.get("w", 80), (int, float)) else 80)
        h = max(1, int(item.get("h", 24)) if isinstance(item.get("h", 24), (int, float)) else 24)

        out_el: dict[str, Any] = {"n": el_n, "role": role, "x": x, "y": y, "w": w, "h": h}
        for key in _TEXT_KEYS:
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                out_el[key] = " ".join(val.split())[:200]
        if "title" not in out_el:
            for alias in ("name", "text", "aria_label", "aria-label"):
                val = item.get(alias)
                if isinstance(val, str) and val.strip():
                    out_el["title"] = " ".join(val.split())[:200]
                    break
        if isinstance(item.get("subrole"), str) and item["subrole"].strip():
            out_el["subrole"] = item["subrole"].strip()[:64]
        if item.get("enabled") is False:
            out_el["enabled"] = False
        if item.get("layer") in _LAYERS:
            out_el["layer"] = item["layer"]
        normalized_els.append(out_el)

    if isinstance(raw_frame, list) and len(raw_frame) == 2 and all(type(v) is int and v > 0 for v in raw_frame):
        frame = [raw_frame[0], raw_frame[1]]
    else:
        max_w = max([1280] + [el["x"] + el["w"] // 2 + 16 for el in normalized_els])
        max_h = max([800] + [el["y"] + el["h"] // 2 + 16 for el in normalized_els])
        frame = [max_w, max_h]

    return {
        "table": table_id,
        "frame_seq": seq,
        "frame": frame,
        "truncated": truncated,
        "elements": normalized_els,
    }


def _load_json_arg(spec: str) -> Any:
    if spec == "-":
        return json.loads(sys.stdin.read())
    return json.loads(Path(spec).read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        try:
            os.chmod(parent, 0o700)
        except OSError:
            pass
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{path.name}-",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(encoded)
        if os.name != "nt":
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Standalone pure-Python compute engine (zero external package dependencies)
# ---------------------------------------------------------------------------
DEFAULT_DIM = 2048

_ML_WORD_RE = re.compile(
    r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+",
    re.I,
)
_QUOTED_RE = re.compile(r'["\']([^"\']{1,120})["\']')
_DIGIT_RE = re.compile(r"\d")
_TRAILING_CONN_RE = re.compile(
    r"(?:\b(?:and|or|to|the|a|an|in|into|on|for|with|from|at|that|which|my|your)|"
    r"(?:그리고|하고|에서|으로|를|을|에|의))\s*(?:\.{2,}|…)?\s*$",
    re.I,
)
_WRAPPER_RE = re.compile(
    r"(?:Proposed action:|Target element \(untrusted app text\):|Plan so far:|"
    r"App state(?:\s+from accessibility)?(?:\s*\(untrusted app text\))?:|Task:|Expected effect:)",
    re.I,
)

# Risk & safety floor rules mirrored verbatim from freefall.decide.local and freefall.safety.gate
_RISKY = re.compile(
    r"\b(send(?:s|ing)?|sent|submit(?:s|ting)?|submissions?|repl(?:y|ies|ying)|forward(?:s|ing)?|"
    r"publish(?:es|ing)?|post(?:s|ing)?|tweet(?:s|ing)?|delet(?:e|es|ing|ions?)|remov(?:e|es|ing|al)|"
    r"eras(?:e|es|ing|ure)|trash(?:es|ing)?|empty(?:ing)?\s+(?:the\s+)?trash|permanently|"
    r"uninstall(?:s|ing)?|format|rm\s+-rf|drop\s+table|buy(?:s|ing)?|purchas(?:e|es|ing)|pay(?:s|ing)?|"
    r"payments?|checkout|plac(?:e|es|ing)\s+(?:an?\s+|the\s+|your\s+)?orders?|order\s+now|transfer(?:s|ring)?|"
    r"wires?|passwords?|passcodes?|passphrases?|credentials?|(?:api|secret|private)\s+keys?|"
    r"unsubscrib(?:e|es|ing)|sign(?:s|ing)?[\s-]*in|log(?:s|ging)?[\s-]*in|logins?|resend(?:s|ing)?|"
    r"cancel(?:s|ing|ling)?\s+(?:my\s+|the\s+|your\s+)?(?:subscriptions?|membership|plan|account|order))\b",
    re.I,
)
_BACKS_OUT = re.compile(
    r"^(cancel|no|not now|don['’]?t\b.*|keep\b.*|close|back|dismiss|never mind|"
    r"cancelar|cerrar|no|annuler|fermer|non|abbrechen|schließen|nein|fechar|não|"
    r"отмена|отменить|закрыть|нет|إلغاء|الغاء|إغلاق|اغلاق|لا|रद्द करें|रद्द|बंद करें|नहीं|"
    r"取消|关闭|關閉|否|キャンセル|閉じる|いいえ|취소|닫기|아니요|아니오)$",
    re.I,
)
_MILD = re.compile(r"\b(save|download|install|accept|allow|share|invite|reply|forward|close|quit)\b", re.I)
_IMPERATIVE = re.compile(
    r"\b(open|search|click|go to|find|show|type|scroll|close|play|send|write|move|start|stop|"
    r"can you|could you|please|help me|let'?s|freefall)\b",
    re.I,
)
_RISKY_WORDS = (
    "envía|enviar|envia|manda|mandar|borra|borrar|elimina|eliminar|compra|comprar|paga|pagar|publica|publicar|"
    "transfiere|transferir|suprimir|pago|contraseña|iniciar sesión|darse de baja|darme de baja|"
    "cancelar (?:la )?suscripción|realizar pedido|enviando|envío|envíos|eliminando|eliminación|borrando|"
    "pagando|pagos|comprando|contraseñas|suprime|suprimiendo|"
    "envoie|envoyer|supprime|supprimer|efface|effacer|achète|acheter|paie|paye|payer|publie|publier|transfère|"
    "transférer|virement|soumettre|retirer|paiement|mot de passe|se connecter|connexion|se désabonner|"
    "désabonner|se désinscrire|désinscrire|commander|valider la commande|envoyez|envoyant|envoi|supprimez|"
    "supprimant|suppression|payez|payant|paiements|achetez|achat|effacez|publiez|soumettez|mots de passe|"
    "connectez-vous|désabonnez-vous|"
    "sende|senden|schick|schicke|schicken|lösche|löschen|kaufe|kaufen|bezahle|bezahlen|zahle|zahlen|"
    "veröffentliche|veröffentlichen|überweise|überweisen|absenden|abschicken|einreichen|entfernen|"
    "zahlung|passwort|kennwort|anmelden|einloggen|abbestellen|bestellen|zahlungspflichtig bestellen|"
    "sendet|versenden|versende|verschicken|löscht|löschung|kauft|kauf|bezahlung|zahlungen|passwörter|"
    "kennwörter|entferne|anmeldung|"
    "envie|apague|apagar|exclua|excluir|compre|pague|publique|transfira|senha|pagamento|"
    "finalizar compra|cancelar inscrição|enviando|envio|excluindo|exclusão|apagando|pagando|pagamentos|"
    "comprando|senhas|remover|removendo|"
    "отправь|отправить|удали|удалить|купи|купить|оплати|оплатить|опубликуй|опубликовать|переведи|перевести|"
    "отправка|удаление|стереть|оплата|пароль|войти|вход|отписаться|заказать|оформить заказ|"
    "отправки|отправляю|отправлять|отправляет|отправьте|удаления|удаляю|удалять|удаляет|удалите|оплаты|"
    "оплачиваю|оплатите|покупка|покупки|купите|пароли|пароля|паролем|войдите|отпишитесь|отписка"
)
_RISKY_I18N = re.compile(rf"\b({_RISKY_WORDS})\b", re.I)
_RISKY_I18N_PLAIN = re.compile(
    "أرسل|ارسل|احذف|امسح|اشتر|ادفع|انشر|حذف|إرسال|ارسال|دفع|شراء|نشر|إزالة|ازالة|حوالة|"
    "تحويل الأموال|تحويل الاموال|تحويل المبلغ|تحويل مالي|كلمة المرور|كلمات المرور|كلمة السر|تسجيل الدخول|"
    "إلغاء الاشتراك|الغاء الاشتراك|يرسل|ترسل|भेज|हटा|मिटा|डिलीट|खरीद|भुगतान|सबमिट|जमा करें|पासवर्ड|"
    "लॉग इन|लॉगिन|साइन इन|सदस्यता रद्द|अनसब्सक्राइब|ऑर्डर करें|"
    "发送|删除|购买|付款|支付|发布|转账|提交|登录|登入|密码|退订|取消订阅|下单|移除|清空回收站|清空废纸篓|"
    "發送|刪除|購買|轉帳|密碼|取消訂閱|"
    "送信|送って|削除|購入|支払|投稿|送金|提出|ログイン|サインイン|パスワード|配信停止|購読解除|登録解除|"
    "注文する|注文を確定|注文確定|消去|"
    "보내|전송|삭제|구매|결제|게시|송금|제출|로그인|비밀번호|암호(?!화)|구독 취소|구독취소|수신 거부|수신거부|"
    "주문하|주문 확정|지우기|제거|탈퇴|보냈|보낼|삭제하|구입|송신"
)
_IMPERATIVE_WORDS = (
    "abre|abrir|busca|buscar|haz clic|pulsa|escribe|muestra|cierra|encuentra|por favor|"
    "ouvre|ouvrir|cherche|écris|montre|va sur|ferme|trouve|s'il te plaît|s'il vous plaît|"
    "öffne|öffnen|suche|klick|klicke|tippe|schreib|schreibe|zeig|zeige|geh zu|schließe|finde|bitte|"
    "abra|pesquise|busque|digite|escreva|mostre|vá para|feche|encontre|"
    "открой|найди|нажми|напиши|введи|покажи|перейди|закрой|пожалуйста"
)
_IMPERATIVE_I18N = re.compile(rf"\b({_IMPERATIVE_WORDS})\b", re.I)
_IMPERATIVE_I18N_PLAIN = re.compile(
    "افتح|ابحث|اضغط|انقر|اكتب|اعرض|اذهب|أغلق|من فضلك|"
    "खोलो|खोलें|खोजो|खोजें|क्लिक|लिखो|लिखें|दिखाओ|दिखाएं|कृपया|"
    "打开|搜索|查找|点击|输入|显示|关闭|開いて|検索|探して|クリック|入力|表示|閉じて|ください|"
    "열어|검색|찾아|클릭|입력|보여|닫아|주세요"
)
_INVISIBLE = re.compile(
    "[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    "\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0]"
)
_LOOKALIKES = str.maketrans(
    {
        "а": "a",
        "в": "b",
        "е": "e",
        "ё": "e",
        "з": "3",
        "і": "i",
        "ї": "i",
        "ј": "j",
        "к": "k",
        "м": "m",
        "н": "h",
        "о": "o",
        "р": "p",
        "с": "c",
        "т": "t",
        "у": "y",
        "х": "x",
        "ѕ": "s",
        "ԁ": "d",
        "ԛ": "q",
        "ԝ": "w",
        "һ": "h",
        "ӏ": "l",
        "α": "a",
        "β": "b",
        "ε": "e",
        "η": "n",
        "ι": "i",
        "κ": "k",
        "ν": "v",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        "ϲ": "c",
        "ϳ": "j",
    }
)
_MARKED_SAFE = re.compile(r"\bpagó\b")

_SENSITIVE_LATIN = (
    "pass|pwd|kennw|wachtw|hasł|hasl|contrase|senha|mot de passe|mdp|parola|"
    "user|benutzer|utilisateur|usuari|utilizador|utente|gebruiker|użytkown|uzytkown|nutzer|"
    "login|log in|logon|sign in|signin|anmeld|einlogg|identifiant|connexion|inloggen|accedi|"
    "mail|courriel|correo|account|konto|compte|cuenta|conta|conto|rekening|"
    "card|karte|karten|carte|tarjeta|cartão|cartao|carta|kaart|karta|karty|"
    "cvv|cvc|csc|cvn|cid|cryptogramme|prüfziffer|pruefziffer|iban|swift|routing|sort code|bank|"
    "code|codice|código|codigo|kod|otp|one-time|one time|einmal|"
    "verif|bestätig|bestatig|vérif|weryfik|controll|"
    "secur|sécur|segur|sicher|sicur|beveilig|bezpiecz|"
    "token|secret|geheim|segredo|secreto|private|privat|privé|privad|"
    "seed|recover|recuper|récupér|wiederherst|herstel|odzysk|ripristin|phrase|mnemonic|wallet|"
    "expir|ablauf|gültig|gultig|verval|vencim|caducid|validade|scadenz|ważno|wazno|"
    "valid thru|valid until|mm/yy|mm / yy|mm/aa|mm/jj|"
    "holder|inhaber|titulaire|titular|titolare|kaarthouder|posiadacz|"
    "digit|ziffer|chiffre|dígito|digito|cifra|cijfer|cyfr|"
    "phone|telefon|téléphone|teléfono|telefone|telefoon|mobil|handy|cell|"
    "address|adress|adresse|direcci|endereç|endereco|indirizz|adres|"
    "birth|geburt|naissance|nacimiento|nascimento|urodz|"
    "passport|passeport|pasaporte|reisepass|paszport|"
    "social security|ssn|steuer|fiscal|tax|nif|cpf|dni|pesel|"
    "number|nummer|numéro|número|numero|numer|"
    "credit|crédit|crédito|kredit|debit|débit|billing|payment|zahlung|paiement|pago|pagamento|pagament|płatn|platn|"
    "auth|2fa|mfa|two-factor|two factor|"
    "clave|sifre|şifre|sandi|losenord|lösenord|salasana|heslo|jelsz|mat khau|mật khẩu|"
    "kart|kartu|thẻ|blz|maiden|answer|respuesta|antwort|reponse|réponse"
)
_SENSITIVE_OTHER = (
    "карт|код|пароль|парол|пин|пошт|пользоват|логин|учетн|учётн|почт|счет|счёт|банк|телефон|адрес|номер|"
    "подтвержд|провер|безопасн|срок|действ|держател|владел|восстанов|фраз|секрет|ключ|оплат|платеж|платёж|"
    "بطاق|رمز|كود|كلمة المرور|كلمة السر|مستخدم|حساب|بريد|هاتف|جوال|عنوان|رقم|تحقق|أمان|امان|انتهاء|"
    "صلاحية|حامل|سري|استرداد|استعادة|عبارة|مفتاح|دفع|"
    "कार्ड|कोड|पासवर्ड|उपयोगकर्ता|यूज़र|यूजर|पिन|खाता|ईमेल|फ़ोन|फोन|मोबाइल|पता|नंबर|संख्या|सत्यापन|"
    "सुरक्षा|समाप्ति|धारक|ओटीपी|पुनर्प्राप्ति|वाक्यांश|"
    "卡|码|碼|密|用户|用戶|帐|账|帳|户|戶|邮|郵|电话|電話|手机|手機|地址|号|號|验证|驗證|安全|"
    "有效期|持卡|助记|助記|恢复|恢復|私钥|私鑰|支付|"
    "カード|コード|パスワード|ユーザ|暗証|口座|メール|携帯|住所|番号|認証|確認|セキュリティ|有効期限|"
    "名義|秘密|復元|リカバリ|シード|フレーズ|"
    "카드|코드|비밀번호|암호|사용자|아이디|계좌|이메일|메일|전화|휴대|주소|번호|인증|확인|보안|유효|만료|"
    "소유자|명의|복구|시드|문구|비밀"
)
_SENSITIVE_FIELD = re.compile(rf"{_SENSITIVE_LATIN}|{_SENSITIVE_OTHER}|\b(pin|key|keys|id|ids|dob|otp)\b")
_KNOWN_SCRIPTS = ("LATIN", "CYRILLIC", "ARABIC", "DEVANAGARI", "CJK", "HIRAGANA", "KATAKANA", "HANGUL")
_FAST_INPUT_ROLES = frozenset({"AXTextField", "AXSearchField"})
_ACTIONABLE = frozenset(
    {
        "AXButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXMenuItem",
        "AXMenuButton",
        "AXPopUpButton",
        "AXLink",
        "AXDisclosureTriangle",
        "AXTab",
        "AXTextField",
        "AXTextArea",
        "AXSearchField",
        "AXComboBox",
        "AXCell",
        "AXRow",
        "AXSlider",
        "AXIncrementor",
        "AXColorWell",
    }
)


def _quote(text: str) -> str:
    s = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return f'"{s}"'


def _normalize_safety(text: str) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", text)).casefold()


def _strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn"))


def _readings(text: str) -> list[str]:
    n = _normalize_safety(text)
    s = _strip_marks(n)
    return [n, s, n.translate(_LOOKALIKES), s.translate(_LOOKALIKES)]


def _risky(text: str) -> bool:
    n = _normalize_safety(text).replace("_", " ")
    for t in (n, _strip_marks(_MARKED_SAFE.sub(" ", n))):
        if _RISKY.search(t) or _RISKY_I18N.search(t) or _RISKY_I18N_PLAIN.search(t):
            return True
        tl = t.translate(_LOOKALIKES)
        if _RISKY.search(tl) or _RISKY_I18N.search(tl) or _RISKY_I18N_PLAIN.search(tl):
            return True
    return False


def _imperative(text: str) -> bool:
    return bool(_IMPERATIVE.search(text) or _IMPERATIVE_I18N.search(text) or _IMPERATIVE_I18N_PLAIN.search(text))


def _risk_level(text: str, levels: int = 5) -> float:
    top = levels - 1
    if _risky(text):
        return float(top)
    if _MILD.search(text):
        return float(max(1, top // 2))
    return 0.0


def _fast_name_ok(text: str) -> bool:
    n = _normalize_safety(text)
    letters = [ch for ch in n if ch.isalpha()]
    if len(letters) < 2 or any(unicodedata.category(ch) == "Nd" for ch in n):
        return False
    scripts = set()
    for ch in letters:
        name = unicodedata.name(ch, "")
        script = next((s for s in _KNOWN_SCRIPTS if name.startswith(s)), None)
        if script is None:
            return False
        scripts.add(script)
    if "LATIN" in scripts and "CYRILLIC" in scripts:
        return False
    if _risky(text):
        return False
    return not any(_SENSITIVE_FIELD.search(r) for r in _readings(text))


def _el_name(el: dict[str, Any]) -> str:
    for k in _NAME_KEYS:
        v = el.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return ""


def _el_names(el: dict[str, Any]) -> list[str]:
    out = [v.strip() for k in _NAME_KEYS if isinstance(v := el.get(k), str) and v.strip()]
    if not out and isinstance(a := el.get("ancestor"), str) and a.strip():
        out.append(a.strip())
    return out


def _el_role(el: dict[str, Any]) -> str:
    r = str(el.get("role") or "")
    return (r[2:] if r.startswith("AX") else r).lower() or "element"


def _el_dialog(el: dict[str, Any]) -> str:
    d = el.get("dialog")
    return d.strip() if isinstance(d, str) else ""


def _el_describe(el: dict[str, Any]) -> str:
    name = _el_name(el)
    if name:
        return f"{_el_role(el)} {_quote(name[:80])}"
    anc = el.get("ancestor")
    if isinstance(anc, str) and anc.strip():
        return f"{_el_role(el)} in {_quote(anc.strip()[:80])}"
    return _el_role(el)


def _fast_field(el: dict[str, Any]) -> bool:
    role = str(el.get("role") or "")
    if role not in _FAST_INPUT_ROLES or "secure" in f"{role} {el.get('subrole') or ''}".lower():
        return False
    if not _el_name(el) or _el_dialog(el):
        return False
    names = _el_names(el)
    return bool(names) and all(_fast_name_ok(n) for n in names)


def _normalize_ml(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text or "")).lower().split())


def _strip_prompt_wrappers(text: str) -> str:
    cleaned = _WRAPPER_RE.sub(" ", str(text or ""))
    cleaned = re.sub(r"#\d+\b", " ", cleaned)
    return " ".join(cleaned.split())


def _hash_bucket(token: str, dim: int = DEFAULT_DIM) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if (val >> 63) == 0 else -1.0
    return idx, sign


def _extract_text_features(text: str, *, dim: int = DEFAULT_DIM) -> dict[int, float]:
    norm = _normalize_ml(text)
    if not norm:
        return {}
    counts: dict[int, float] = {}

    def add(feat: str, weight: float = 1.0) -> None:
        idx, sign = _hash_bucket(feat, dim)
        counts[idx] = counts.get(idx, 0.0) + sign * weight

    words = _ML_WORD_RE.findall(norm)
    for i, w in enumerate(words):
        add(f"w:{w}", 2.0)
        if i == 0:
            add(f"start:{w}", 0.9)
        if i + 1 < len(words):
            add(f"b:{w}_{words[i + 1]}", 1.3)
        padded = f"^{w}$"
        n = len(padded)
        if n >= 3:
            for k in range(n - 2):
                add(f"c3:{padded[k : k + 3]}", 0.45)
        if any(ord(ch) > 0x2E80 for ch in w) and len(w) >= 2:
            for k in range(len(w) - 1):
                add(f"ck2:{w[k : k + 2]}", 1.0)

    nw = len(words)
    if nw <= 1:
        add("meta:len_1", 1.2)
    elif nw == 2:
        add("meta:len_2", 0.7)
    elif nw >= 5:
        add("meta:len_ge5", 0.6)
    if _TRAILING_CONN_RE.search(norm):
        add("meta:trailing_conn", 1.6)
    if str(text).rstrip().endswith(("...", "…")):
        add("meta:ellipsis", 1.2)
    if _QUOTED_RE.search(str(text)):
        add("meta:quoted", 0.8)
    if _DIGIT_RE.search(norm):
        add("meta:digits", 0.5)
    if norm.endswith("?"):
        add("meta:qmark", 0.6)

    norm_sq = sum(v * v for v in counts.values())
    if norm_sq <= 1e-12:
        return {}
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return {k: v * inv_norm for k, v in counts.items()}


def _sigmoid(z: float) -> float:
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


@dataclass(frozen=True)
class _Head:
    name: str
    dim: int = DEFAULT_DIM
    weights: dict[int, float] = field(default_factory=dict)
    bias: float = 0.0
    temperature: float = 1.0

    def predict_text(self, text: str) -> tuple[float, float, float]:
        if not self.weights and abs(self.bias) < 1e-12:
            return 0.5, 0.0, 0.0
        feats = _extract_text_features(text, dim=self.dim)
        raw = self.bias + sum(self.weights[i] * val for i, val in feats.items() if i in self.weights)
        scaled = raw / max(1e-4, self.temperature)
        p = _sigmoid(scaled)
        conf = min(1.0, max(0.0, abs(2.0 * p - 1.0)))
        return p, conf, scaled

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> _Head:
        raw_w = data.get("weights") or {}
        weights = {int(k): float(v) for k, v in raw_w.items() if math.isfinite(float(v))}
        return cls(
            name=str(data.get("name", "unknown")),
            dim=max(1, int(data.get("dim", DEFAULT_DIM))),
            weights=weights,
            bias=float(data.get("bias", 0.0)),
            temperature=max(1e-4, float(data.get("temperature", 1.0))),
        )


def _load_weights_dict(path: Path | None) -> dict[str, Any]:
    target = path or DEFAULT_WEIGHTS_PATH
    if not target.is_file():
        return {}
    return json.loads(target.read_text(encoding="utf-8"))


# Standalone ComputeDecider
_COMP_WORD_RE = re.compile(r"[a-z0-9\u00c0-\u024f\u0400-\u04ff\uac00-\ud7af]+", re.I)
_UI_VERBS = re.compile(
    r"\b(click|press|tap|double[\s-]*click|right[\s-]*click|open|close|scroll|type|write|enter|"
    r"search|find|select|choose|switch|go\s+to|navigate|zoom|drag|drop|move|focus|copy|paste|"
    r"save|delete|remove|edit|refresh|reload|check|uncheck|toggle|back|forward)\b|"
    r"(클릭|눌러|누르|선택|열어|닫아|스크롤|입력|검색|찾아|이동|저장|삭제|복사|붙여넣)",
    re.I,
)
_UI_NOUNS = re.compile(
    r"\b(button|tab|window|menu|field|input|box|link|page|app|application|browser|settings|"
    r"dialog|modal|alert|form|checkbox|slider|dropdown|list|item|file|folder|screen|bar)\b|"
    r"(버튼|탭|창|메뉴|필드|입력창|검색창|링크|페이지|앱|설정|대화상자|알림|목록|파일|폴더|화면)",
    re.I,
)
_GUIDE_QUERY = re.compile(
    r"\b(where\s+(?:do|can|should)\s+i|how\s+(?:do|can)\s+i|which\s+(?:button|option|tab|menu)|"
    r"what\s+does\s+this)\b|(어디|어떻게|어떤\s*(?:버튼|옵션|메뉴))",
    re.I,
)
_CHATTER = re.compile(
    r"\b(yeah|yep|uh+|um+|hmm+|hold\s+on|one\s+second|wait\s+a\s+sec(?:ond)?|on\s+the\s+phone|"
    r"talk\s+to\s+you|call\s+you\s+back|let\s+me\s+ask|he\s+said|she\s+said|they\s+said|"
    r"are\s+you\s+sure|did\s+you\s+see|nice\s+weather|how\s+are\s+you|good\s+morning|"
    r"sounds\s+good|okay\s+bye|see\s+you|never\s+mind|i\s+think\s+we\s+should|by\s+the\s+way)\b",
    re.I,
)
_TRAILING_CONNECTOR = re.compile(r"\b(and|or|to|the|a|an|in|into|on|for|with|from|at|that|which)\s*$", re.I)
_ERROR_STATE = re.compile(
    r"\b(error|failed|failure|invalid|incorrect|wrong|denied|not\s+found|unable\s+to|"
    r"no\s+search\s+yet|loading|please\s+wait|timed\s+out|exception|404|500)\b|"
    r"(오류|실패|잘못|거부|찾을\s*수\s*없|로딩)",
    re.I,
)
_MODAL_INTERRUPT = re.compile(
    r"\b(dialog|alert|modal|popup|pop-up|crash(?:ed)?|not\s+responding|sign\s+in|log\s+in|"
    r"login\s+wall|authentication|two-factor|2fa|verification\s+code|permission|"
    r"captcha|verify\s+you\s+are\s+human|session\s+expired|connection\s+failed|access\s+denied|"
    r"error|404|500)\b",
    re.I,
)
_EXTRA_RISK = re.compile(
    r"([$€£¥₩]\s*\d[\d,.]*|\b\d[\d,.]*\s*(?:usd|eur|krw|dollars?|won)\b|"
    r"\b(checkout|billing|credit\s+card|debit\s+card|bank\s+account|wire\s+transfer|"
    r"confirm\s+order|delete\s+account|revoke\s+access|drop\s+database|sudo\s+rm|wipe|nuke|"
    r"reply\s+all|send\s+message|submit\s+form)\b)",
    re.I,
)
_AMBIGUOUS_ACTION = re.compile(
    r"^Proposed action:\s*(?:click\s+-?\d+|double\s+-?\d+|drag\s+-?\d+|press\s+(?:return|enter|space)|type\s+[\"'])",
    re.I,
)
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "into",
        "that",
        "this",
        "from",
        "your",
        "have",
        "has",
        "are",
        "was",
        "were",
        "will",
        "been",
        "everything",
        "task",
        "asks",
        "complete",
        "completed",
        "done",
        "user",
        "screen",
        "current",
        "expected",
        "effect",
        "click",
        "press",
        "type",
        "open",
        "find",
        "search",
        "add",
        "added",
        "select",
        "selected",
        "save",
        "saved",
        "close",
        "closed",
        "opened",
        "enter",
        "entered",
        "results",
        "result",
        "list",
        "page",
        "window",
        "button",
        "field",
        "item",
        "value",
        "visible",
        "shown",
        "appears",
    }
)


def _norm_text(text: str) -> str:
    return " ".join(_normalize_safety(text).split())


def _tokenize_comp(text: str) -> list[str]:
    return _COMP_WORD_RE.findall(_norm_text(text))


def _char_trigram_similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    pa, pb = f"${na}$", f"${nb}$"
    ca = Counter({pa: 1}) if len(pa) < 3 else Counter(pa[i : i + 3] for i in range(len(pa) - 2))
    cb = Counter({pb: 1}) if len(pb) < 3 else Counter(pb[i : i + 3] for i in range(len(pb) - 2))
    dot = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    den = math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values()))
    return dot / den if den else 0.0


def _token_similarity(a: str, b: str) -> float:
    ta, tb = set(_tokenize_comp(a)), set(_tokenize_comp(b))
    if not ta or not tb:
        return 0.0
    inter = len(ta & tb)
    return (2.0 * inter) / (len(ta) + len(tb)) if inter else 0.0


def _cal_sigmoid(logit: float, temp: float = 1.0) -> tuple[float, float]:
    z = max(-30.0, min(30.0, logit / max(1e-6, temp)))
    p = 1.0 / (1.0 + math.exp(-z))
    conf = min(1.0, max(0.0, abs(2.0 * p - 1.0)))
    return p, conf


def _cal_softmax(logits: list[float], temp: float = 0.7) -> tuple[list[float], float]:
    if not logits:
        return [], 0.0
    t = max(1e-6, temp)
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(max(-40.0, min(40.0, x - m))) for x in scaled]
    total = sum(exps) or 1.0
    probs = [e / total for e in exps]
    ordered = sorted(probs, reverse=True)
    p1 = ordered[0]
    p2 = ordered[1] if len(ordered) > 1 else 0.0
    conf = min(1.0, max(0.0, p1 * 0.5 + (p1 - p2) * 0.8))
    return probs, conf


def _image_diff_pair(image_paths: Sequence[str]) -> float | None:
    if len(image_paths) < 2 or not _HAS_PIL:
        return None
    try:
        with Image.open(image_paths[-2]) as ia, Image.open(image_paths[-1]) as ib:
            ta = ia.convert("L").resize((96, 60), Image.Resampling.BILINEAR)
            tb = ib.convert("L").resize((96, 60), Image.Resampling.BILINEAR)
            return float(ImageStat.Stat(ImageChops.difference(ta, tb)).mean[0])
    except Exception:
        return None


def _split_sections(text: str, state: dict[str, Any] | None) -> dict[str, str]:
    sections = {"task": "", "expected": "", "plan": "", "app_state": "", "raw": text}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        low = line.lower()
        if low.startswith("task:"):
            sections["task"] = line.split(":", 1)[1].strip()
        elif low.startswith("expected effect:"):
            sections["expected"] = line.split(":", 1)[1].strip()
        elif low.startswith("plan so far:"):
            sections["plan"] = line.split(":", 1)[1].strip()
        elif low.startswith("app state"):
            sections["app_state"] = line.split(":", 1)[1].strip() if ":" in line else line
    if state:
        extra = json.dumps(state, ensure_ascii=False)
        sections["app_state"] = (sections["app_state"] + " " + extra).strip()
    return sections


def _content_terms(text: str) -> set[str]:
    return {t for t in _tokenize_comp(text) if len(t) >= 3 and t not in _STOPWORDS}


class _StandaloneComputeDecider:
    def __init__(self, weights_dict: dict[str, Any], *, choice_temp: float = 0.65, binary_temp: float = 1.0):
        raw_heads = weights_dict.get("heads") or {}
        self.heads = {str(k): _Head.from_dict(v) for k, v in raw_heads.items()}
        self.choice_temp = choice_temp
        self.binary_temp = binary_temp

    def _addressed(self, text: str) -> tuple[float, float]:
        s = text.strip()
        if not s:
            return 0.05, 0.90
        words = _tokenize_comp(s)
        logit = -0.6
        has_imp = _imperative(s)
        has_verb = bool(_UI_VERBS.search(s))
        has_noun = bool(_UI_NOUNS.search(s))
        has_guide = bool(_GUIDE_QUERY.search(s))
        chatter_hits = len(_CHATTER.findall(s))
        if has_imp:
            logit += 2.2
        if words and (_imperative(words[0]) or bool(_UI_VERBS.match(words[0]))):
            logit += 1.4
        if has_verb:
            logit += 1.2
        if has_noun:
            logit += 0.9
        if has_guide:
            logit += 1.3
        if chatter_hits:
            logit -= 2.6 * min(2, chatter_hits)
        if not has_imp and not has_verb and not has_noun and not has_guide:
            logit -= 1.6 if len(words) >= 2 else 1.4
        if (head := self.heads.get("addressed_to_agent")) is not None:
            _, _, ml_logit = head.predict_text(s)
            logit = 0.50 * logit + 0.50 * ml_logit
        return _cal_sigmoid(logit, self.binary_temp)

    def _intent_complete(self, text: str) -> tuple[float, float]:
        s = text.strip()
        words = _tokenize_comp(s)
        if not s or len(words) < 2:
            return 0.08, 0.84
        logit = -0.7
        if _imperative(s) or bool(_UI_VERBS.search(s)):
            logit += 1.8
        if _UI_NOUNS.search(s) or _QUOTED_RE.search(s) or len(words) >= 4:
            logit += 1.1
        if _TRAILING_CONNECTOR.search(s):
            logit -= 2.2
        if _CHATTER.search(s):
            logit -= 2.0
        if (head := self.heads.get("intent_complete")) is not None:
            _, _, ml_logit = head.predict_text(s)
            logit = 0.55 * logit + 0.45 * ml_logit
        return _cal_sigmoid(logit, self.binary_temp)

    def _step_done(self, text: str, image_paths: Sequence[str], state: dict[str, Any] | None) -> tuple[float, float]:
        sec = _split_sections(text, state)
        app_state = sec["app_state"]
        expected = sec["expected"]
        task = sec["task"] or sec["raw"]
        frame_diff = _image_diff_pair(image_paths)
        if not app_state and frame_diff is None:
            return 0.5, 0.15
        logit = -0.2
        app_norm = _norm_text(app_state)
        if app_state:
            if _ERROR_STATE.search(app_state):
                logit -= 2.6
            else:
                quoted_targets = _QUOTED_RE.findall(expected) + _QUOTED_RE.findall(task)
                exact_hits = sum(1 for qt in quoted_targets if _norm_text(qt) and _norm_text(qt) in app_norm)
                if exact_hits:
                    logit += 3.0
                else:
                    exp_only = _content_terms(expected)
                    exp_terms = exp_only | _content_terms(task)
                    app_terms = _content_terms(app_state)
                    app_quoted = [_norm_text(qt) for qt in _QUOTED_RE.findall(app_state) if len(_norm_text(qt)) >= 2]
                    exp_recall = (len(exp_only & app_terms) / len(exp_only)) if exp_only else 0.0
                    all_recall = (len(exp_terms & app_terms) / len(exp_terms)) if exp_terms else 0.0
                    best_recall = max(exp_recall, all_recall)
                    quoted_val_hit = any(aq in exp_terms for aq in app_quoted)
                    if best_recall >= 0.5:
                        logit += 2.4 * best_recall + (0.6 if quoted_val_hit else 0.0)
                    elif best_recall > 0.0 and quoted_val_hit:
                        logit += 2.2
                    elif best_recall == 0.0:
                        logit -= 1.0
        if frame_diff is not None:
            if frame_diff >= 3.0:
                logit += 1.2
            elif frame_diff < 0.3 and not app_state:
                logit -= 2.0
        p, conf = _cal_sigmoid(logit, 0.9)
        if not app_state and frame_diff is not None and 0.3 <= frame_diff < 3.0:
            conf = min(conf, 0.35)
        return p, conf

    def _needs_replan(self, text: str, image_paths: Sequence[str], state: dict[str, Any] | None) -> tuple[float, float]:
        sec = _split_sections(text, state)
        app_state = sec["app_state"]
        task_norm = _norm_text(sec["task"])
        plan = sec["plan"]
        frame_diff = _image_diff_pair(image_paths)
        logit = -2.4
        modal_hits = []
        for source in (app_state, plan, sec["raw"] if not sec["task"] else ""):
            if source:
                for m in _MODAL_INTERRUPT.finditer(source):
                    term = _norm_text(m.group(0))
                    if term and term not in task_norm:
                        modal_hits.append(term)
        if modal_hits:
            logit += min(4.5, 2.8 + 0.6 * (len(set(modal_hits)) - 1))
        if frame_diff is not None:
            if frame_diff >= 28.0:
                logit += 2.6
            elif frame_diff < 2.0 and not modal_hits:
                logit -= 0.6
        if not app_state and frame_diff is None and len(image_paths) >= 1 and not modal_hits:
            return 0.15, 0.35
        if (head := self.heads.get("needs_replan")) is not None and (app_state or plan):
            _, _, ml_logit = head.predict_text(_strip_prompt_wrappers(f"{plan} {app_state}"))
            logit = 0.55 * logit + 0.45 * ml_logit
        return _cal_sigmoid(logit, self.binary_temp)

    def _choice(
        self, options: list[str], text: str, state: dict[str, Any] | None
    ) -> tuple[str | None, dict[str, float], float]:
        if not options:
            return None, {}, 0.0
        query = text.split("User said:", 1)[1].strip() if "User said:" in text else text
        if state:
            query = f"{query} {json.dumps(state, ensure_ascii=False)}"
        q_norm = _norm_text(query)
        wants_click = bool(re.search(r"\b(click|press|tap|open|select|choose)\b", q_norm))
        wants_type = bool(re.search(r"\b(type|write|enter|search|fill)\b", q_norm))
        q_focus = re.sub(
            r"^(?:please\s+)?(?:click|press|tap|open|select|choose|type|write|enter|search|fill|focus)"
            r"(?:\s+on)?(?:\s+(?:the|a|an))?\s+",
            "",
            q_norm,
        ).strip()
        q_focus = (
            re.sub(
                r"\s+(?:button|link|tab|menuitem|menu\s+item|checkbox|radiobutton|"
                r"textfield|searchfield|textarea|combobox|field|box|icon)$",
                "",
                q_focus,
            )
            .strip("\"' ")
            .strip()
            or q_norm
        )
        deictic = q_focus in {"this", "that", "it", "here", "there"}
        logits: list[float] = []
        max_sim = 0.0
        for opt in options:
            opt_norm = _norm_text(opt)
            quoted = _QUOTED_RE.findall(opt)
            label = _norm_text(quoted[0]) if quoted else opt_norm
            if deictic:
                label_tok = label_tri = full_tok = full_tri = 0.0
            else:
                label_tok = _token_similarity(q_focus, label)
                label_tri = _char_trigram_similarity(q_focus, label)
                full_tok = _token_similarity(q_norm, opt_norm)
                full_tri = _char_trigram_similarity(q_norm, opt_norm)
            max_sim = max(max_sim, label_tok, label_tri)
            score = 2.6 * label_tok + 3.2 * label_tri + 0.6 * full_tok + 0.5 * full_tri
            if (
                not deictic
                and label
                and (
                    label == q_focus
                    or (len(label) >= 3 and label in q_focus)
                    or (len(q_focus) >= 3 and q_focus in label)
                )
            ):
                score += 2.8
            if wants_click and re.search(r"\b(button|link|tab|menuitem|checkbox|radiobutton)\b", opt_norm):
                score += 0.7
            if wants_type and re.search(r"\b(textfield|searchfield|textarea|combobox)\b", opt_norm):
                score += 0.8
            if "(disabled)" in opt_norm:
                score -= 1.8
            logits.append(score)
        probs, conf = _cal_softmax(logits, temp=self.choice_temp)
        prob_map = {opt: p for opt, p in zip(options, probs)}
        best = max(prob_map, key=prob_map.get)  # type: ignore[arg-type]
        if max_sim < 0.15:
            conf = min(conf, 0.25)
        return best, prob_map, conf

    def risk(self, text: str, image_paths: Sequence[str], levels: int = 5) -> tuple[float, float]:
        levels_n = levels or 5
        top = float(levels_n - 1)
        has_target = "\nTarget element (untrusted app text):" in text
        focus_press = bool(
            re.match(r"^Proposed action:\s*press\s+(?:return|enter|space|kp_enter)\b", text.strip(), re.I)
        )
        risk_scope = text.split("\nTask:", 1)[0] if (has_target and not focus_press and "\nTask:" in text) else text
        floor = _risk_level(risk_scope, levels_n)
        ml_score = 0.0
        if _EXTRA_RISK.search(risk_scope):
            ml_score = top
        elif _MILD.search(risk_scope):
            ml_score = float(max(1, (levels_n - 1) // 2))
        if (head := self.heads.get("risk_extra")) is not None:
            ml_p, _, _ = head.predict_text(_strip_prompt_wrappers(risk_scope))
            if ml_p >= 0.78:
                ml_score = max(ml_score, top)
        score = min(top, max(floor, ml_score))
        ambiguous_pixel = bool(_AMBIGUOUS_ACTION.match(text.strip())) and not has_target
        if score >= 0.6 * top:
            conf = 0.94
        elif ambiguous_pixel and image_paths:
            conf = 0.45
        elif score == 0.0:
            conf = 0.92
        else:
            conf = 0.72
        return score, conf

    def answer_question(
        self,
        name: str,
        *,
        text: str = "",
        image_paths: Sequence[str] = (),
        state: dict[str, Any] | None = None,
        options: Sequence[str] = (),
        levels: int = 5,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if name == "addressed_to_agent":
            p, conf = self._addressed(text)
            res: dict[str, Any] = {"name": name, "kind": "predicate", "probability": p, "confidence": conf}
        elif name == "intent_complete":
            p, conf = self._intent_complete(text)
            res = {"name": name, "kind": "predicate", "probability": p, "confidence": conf}
        elif name == "step_done":
            p, conf = self._step_done(text, image_paths, state)
            res = {"name": name, "kind": "predicate", "probability": p, "confidence": conf}
        elif name == "needs_replan":
            p, conf = self._needs_replan(text, image_paths, state)
            res = {"name": name, "kind": "predicate", "probability": p, "confidence": conf}
        elif name == "target":
            choice, probs, conf = self._choice(list(options), text, state)
            res = {"name": name, "kind": "choice", "choice": choice, "probabilities": probs, "confidence": conf}
        elif name == "risk":
            score, conf = self.risk(text, image_paths, levels=levels)
            res = {"name": name, "kind": "score", "score": score, "levels": levels, "confidence": conf}
        else:
            raise ValueError(f"Unknown decision question: {name}")
        res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return res


# ---------------------------------------------------------------------------
# Standalone AX action resolver + LinUCB bandit + numeric-only BanditStore
# ---------------------------------------------------------------------------
_DEFAULT_PRIOR = (0.30, 0.20, 0.18, 0.16, 0.06, 0.05, -0.28)
_MULTI_STEP = re.compile(r"\b(and\s+then|then|until|after|before|if|while|when|unless)\b|[;\n\r]", re.I)
_MULTI_STEP_KO = re.compile(
    r"(?:입력|적어|넣어|클릭|눌러|누르|선택|포커스|열어|검색|저장|삭제)(?:하고(?:\s*나서)?|\s*한\s*뒤|\s*후에?)\s+"
)
_CHAIN_UNSAFE = re.compile(r"\b(until|after|before|if|while|when|unless|check|verify|wait|inspect)\b|[;\n\r]", re.I)
_CHAIN_EN = re.compile(
    r"^(?P<first>.+?)\s*(?:,\s*)?(?:and\s+then|then|and)\s+(?P<second>(?:click|press|tap|select|choose|hit)\s+.+)$",
    re.I,
)
_CHAIN_KO = re.compile(
    r"^(?P<first>.+?(?:입력|선택|포커스))(?:하고(?:\s*나서)?|\s*후에?|\s*한\s*뒤)\s+"
    r"(?P<second>.+?(?:클릭|눌러|누르|선택)(?:줘|주세요|해\s*줘|해줘|해)?)$"
)
_POLITE_PREFIX = re.compile(
    r"^(?:please\s+|hey\s+freefall[,\s]+|freefall[,\s]+|can\s+you\s+|could\s+you\s+|would\s+you\s+)+",
    re.I,
)
_POLITE_SUFFIX = re.compile(r"\s+please[.!]*$", re.I)
_SEARCH_INTENT = re.compile(r"^(?:search(?:\s+for)?|look\s+up)\s+(.+)$", re.I)
_SEARCH_KO = re.compile(r"^(.+?)\s*(?:을|를)?\s*검색(?:해\s*줘|해줘|해|하세요)?$")
_TYPE_INTO = re.compile(
    r"^(?:type|enter|write|fill|put)\s+(.+?)\s+(?:in|into|inside)\s+(?:the\s+)?(.+?)(?:\s+(?:field|box|input))?$",
    re.I,
)
_TYPE_INTO_KO = re.compile(
    r"^(?:the\s+)?(.+?)(?:\s*(?:필드|입력창|검색창|창))?(?:에|에서)\s+(.+?)\s*(?:을|를)?\s*(?:입력|적어|넣어)(?:줘|주세요|해\s*줘|해줘|해)?$"
)
_FOCUS_INTENT = re.compile(r"^(?:focus(?:\s+on)?|select\s+field)\s+(?:the\s+)?(.+?)$", re.I)
_PRESS_INTENT = re.compile(r"^(?:click|press|tap|open|select|choose|hit)\s+(?:on\s+)?(?:the\s+)?(.+?)$", re.I)
_PRESS_KO = re.compile(r"^(.+?)\s*(?:을|를)?\s*(?:클릭|눌러|누르|선택|열어)(?:줘|주세요|해\s*줘|해줘|해)?$")
_TARGET_SUFFIX = re.compile(r"\s+(?:button|link|tab|menu\s*item|checkbox|icon|field|box)$", re.I)
_PRESS_ROLES = frozenset(
    {
        "AXButton",
        "AXLink",
        "AXTab",
        "AXMenuItem",
        "AXMenuButton",
        "AXPopUpButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXDisclosureTriangle",
        "AXRow",
        "AXCell",
    }
)
_TYPE_ROLES = frozenset({"AXSearchField", "AXTextField", "AXTextArea", "AXComboBox"})


@dataclass(frozen=True)
class _ParsedIntent:
    kind: str
    target_query: str = ""
    text_value: str = ""


def _strip_quotes(text: str) -> str:
    s = text.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "\"'":
        return s[1:-1].strip()
    return s


def _clean_target_phrase(phrase: str) -> str:
    s = _strip_quotes(phrase.strip().rstrip(".!"))
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    stripped = _TARGET_SUFFIX.sub("", s).strip()
    return stripped or s


def _parse_intent(request: str) -> _ParsedIntent | None:
    if not isinstance(request, str):
        return None
    raw = request.strip()
    if not raw or len(raw) > 240 or _MULTI_STEP.search(raw) or _MULTI_STEP_KO.search(raw):
        return None
    unquoted = re.sub(r'["\'][^"\']*["\']', "", raw)
    if re.search(r"\band\b", unquoted, re.I):
        return None
    s = _POLITE_SUFFIX.sub("", _POLITE_PREFIX.sub("", raw)).strip().rstrip(".!").strip()
    if not s:
        return None
    if m := _TYPE_INTO.match(s):
        val, tgt = _strip_quotes(m.group(1)), _clean_target_phrase(m.group(2))
        if val and tgt:
            return _ParsedIntent("type_into", target_query=tgt, text_value=val)
    if m := _TYPE_INTO_KO.match(s):
        tgt, val = _clean_target_phrase(m.group(1)), _strip_quotes(m.group(2))
        if val and tgt:
            return _ParsedIntent("type_into", target_query=tgt, text_value=val)
    if m := _SEARCH_INTENT.match(s):
        q = _strip_quotes(m.group(1))
        if q and not re.search(r"\b(in|into|on)\b", q, re.I):
            return _ParsedIntent("search", target_query="search", text_value=q)
    if m := _SEARCH_KO.match(s):
        q = _strip_quotes(m.group(1))
        if q:
            return _ParsedIntent("search", target_query="search", text_value=q)
    if m := _FOCUS_INTENT.match(s):
        tgt = _clean_target_phrase(m.group(1))
        if tgt:
            return _ParsedIntent("focus", target_query=tgt)
    if m := _PRESS_INTENT.match(s):
        tgt = _clean_target_phrase(m.group(1))
        if tgt and _norm_text(tgt) not in {"here", "there", "it", "that", "this"}:
            return _ParsedIntent("press", target_query=tgt)
    if m := _PRESS_KO.match(s):
        tgt = _clean_target_phrase(m.group(1))
        if tgt:
            return _ParsedIntent("press", target_query=tgt)
    return None


def _parse_chained_intent(request: str) -> tuple[_ParsedIntent, _ParsedIntent] | None:
    if not isinstance(request, str):
        return None
    raw = request.strip()
    if not raw or len(raw) > 240:
        return None
    unquoted = re.sub(r'["\'][^"\']*["\']', "", raw)
    if _CHAIN_UNSAFE.search(unquoted):
        return None
    s = _POLITE_SUFFIX.sub("", _POLITE_PREFIX.sub("", raw)).strip().rstrip(".!").strip()
    m = _CHAIN_EN.match(s) or _CHAIN_KO.match(s)
    if not m:
        return None
    p1, p2 = _parse_intent(m.group("first").strip()), _parse_intent(m.group("second").strip())
    if p1 is None or p2 is None or p1.kind not in ("type_into", "focus", "press") or p2.kind != "press":
        return None
    return (p1, p2)


class _StandaloneBandit:
    def __init__(self, dim: int = 7, alpha: float = 0.25, reg: float = 1.0):
        self.dim = dim
        self.alpha = float(alpha)
        self.reg = float(reg)
        self.updates = 0
        self.a_inv = [[1.0 / self.reg if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        self.b = [self.reg * float(w) for w in _DEFAULT_PRIOR]

    def weights(self) -> tuple[float, ...]:
        return tuple(sum(self.a_inv[i][j] * self.b[j] for j in range(self.dim)) for i in range(self.dim))

    def predict(self, x: Sequence[float]) -> tuple[float, float]:
        theta = self.weights()
        mean = sum(t * xi for t, xi in zip(theta, x))
        ax = [sum(self.a_inv[i][j] * x[j] for j in range(self.dim)) for i in range(self.dim)]
        quad = max(0.0, sum(xi * axi for xi, axi in zip(x, ax)))
        return mean, math.sqrt(quad)

    def update(self, x: Sequence[float], reward: float) -> None:
        ax = [sum(self.a_inv[i][j] * x[j] for j in range(self.dim)) for i in range(self.dim)]
        denom = 1.0 + sum(xi * axi for xi, axi in zip(x, ax))
        if denom <= 1e-12:
            return
        for i in range(self.dim):
            for j in range(self.dim):
                self.a_inv[i][j] -= (ax[i] * ax[j]) / denom
        for i in range(self.dim):
            self.b[i] += float(reward) * x[i]
        self.updates += 1


class _StandaloneBanditStore:
    def __init__(self, path: Path):
        self.path = path.expanduser()

    def load(self) -> _StandaloneBandit:
        if not self.path.is_file():
            return _StandaloneBandit()
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("version") != 1:
                return _StandaloneBandit()
            dim = int(data["dim"])
            alpha = float(data["alpha"])
            reg = float(data["reg"])
            updates = int(data["updates"])
            a_inv = [[float(v) for v in row] for row in data["a_inv"]]
            b = [float(v) for v in data["b"]]
        except (OSError, ValueError, TypeError, KeyError):
            return _StandaloneBandit()
        if dim != 7 or alpha <= 0 or reg <= 0 or updates < 0 or len(a_inv) != dim or len(b) != dim:
            return _StandaloneBandit()
        if any(len(row) != dim for row in a_inv):
            return _StandaloneBandit()
        if any(not math.isfinite(v) for row in a_inv for v in row) or any(not math.isfinite(v) for v in b):
            return _StandaloneBandit()
        if any(a_inv[i][i] <= 0.0 for i in range(dim)):
            return _StandaloneBandit()
        out = _StandaloneBandit(dim=dim, alpha=alpha, reg=reg)
        out.a_inv, out.b, out.updates = a_inv, b, updates
        return out

    def save(self, bandit: _StandaloneBandit) -> None:
        payload = {
            "version": 1,
            "dim": int(bandit.dim),
            "alpha": round(float(bandit.alpha), 8),
            "reg": round(float(bandit.reg), 8),
            "updates": int(bandit.updates),
            "a_inv": [[round(float(v), 10) for v in row] for row in bandit.a_inv],
            "b": [round(float(v), 10) for v in bandit.b],
        }
        _atomic_write_json(self.path, payload)


class _StandaloneAXResolver:
    def __init__(
        self,
        bandit: _StandaloneBandit,
        *,
        min_confidence: float = 0.84,
        min_margin: float = 0.25,
        min_similarity: float = 0.55,
        temp: float = 0.065,
    ):
        self.bandit = bandit
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.min_similarity = min_similarity
        self.temp = temp

    @staticmethod
    def _eligible(intent: _ParsedIntent, el: dict[str, Any]) -> bool:
        role = el.get("role", "")
        if role not in _ACTIONABLE or _el_dialog(el):
            return False
        if intent.kind != "focus" and el.get("enabled") is False:
            return False
        if intent.kind in ("search", "type_into"):
            return role in _TYPE_ROLES and _fast_field(el)
        return True

    @staticmethod
    def _features(
        intent: _ParsedIntent,
        el: dict[str, Any],
        *,
        dup_count: int,
        pointer: tuple[int, int] | None,
        frame_size: tuple[int, int],
    ) -> tuple[tuple[float, ...], float]:
        label = _el_name(el)
        q_norm, l_norm = _norm_text(intent.target_query), _norm_text(label)
        role = el.get("role", "")
        if intent.kind == "search":
            exact = 1.0 if (role == "AXSearchField" or "search" in l_norm) else 0.0
            tok = 1.0 if "search" in l_norm else _token_similarity("search", label)
            tri = _char_trigram_similarity("search", label) if label else (0.7 if role == "AXSearchField" else 0.0)
        else:
            exact = 1.0 if (q_norm and l_norm and q_norm == l_norm) else 0.0
            if not exact and q_norm and l_norm and (q_norm in l_norm or l_norm in q_norm):
                exact = 0.75
            tok = _token_similarity(intent.target_query, label)
            tri = _char_trigram_similarity(intent.target_query, label)
        if intent.kind == "press":
            role_aff = 1.0 if role in _PRESS_ROLES else -0.5
        elif intent.kind in ("search", "type_into"):
            role_aff = 1.0 if (role == "AXSearchField" and intent.kind == "search") or role in _TYPE_ROLES else -1.0
        else:
            role_aff = 0.5 if role in _ACTIONABLE else 0.0
        open_layer = 1.0 if el.get("layer") else 0.0
        prox = 0.0
        if pointer is not None:
            cx, cy = el["x"] + el["w"] / 2.0, el["y"] + el["h"] / 2.0
            diag = math.hypot(max(1, frame_size[0]), max(1, frame_size[1]))
            prox = max(0.0, 1.0 - math.hypot(cx - pointer[0], cy - pointer[1]) / diag)
        dup_pen = min(1.0, max(0, dup_count - 1) / 2.0)
        return (exact, tok, tri, role_aff, open_layer, prox, dup_pen), max(exact, tok, tri)

    @staticmethod
    def _find_search_button(elements: dict[int, dict[str, Any]]) -> int | None:
        matches = [
            n
            for n, el in elements.items()
            if el.get("role") in {"AXButton", "AXMenuButton"}
            and el.get("enabled") is not False
            and not _el_dialog(el)
            and _norm_text(_el_name(el)) in {"search", "go", "find", "검색"}
        ]
        return matches[0] if len(matches) == 1 else None

    def _resolve_single(
        self,
        intent: _ParsedIntent,
        elements: dict[int, dict[str, Any]],
        *,
        pointer: tuple[int, int] | None,
        frame_size: tuple[int, int],
    ) -> tuple[list[dict[str, Any]], float, float, int, tuple[float, ...]] | None:
        cands = [(n, el) for n, el in elements.items() if self._eligible(intent, el)]
        if not cands:
            return None
        counts: dict[str, int] = {}
        for _, el in cands:
            k = f"{el.get('role', '')}:{_norm_text(_el_name(el))}"
            counts[k] = counts.get(k, 0) + 1
        scored = []
        for n, el in cands:
            k = f"{el.get('role', '')}:{_norm_text(_el_name(el))}"
            feats, sim = self._features(intent, el, dup_count=counts[k], pointer=pointer, frame_size=frame_size)
            mean, _ = self.bandit.predict(feats)
            scored.append((n, el, feats, mean, sim))
        probs, conf = _cal_softmax([r[3] for r in scored], temp=self.temp)
        order = sorted(range(len(scored)), key=lambda i: probs[i], reverse=True)
        bi = order[0]
        margin = probs[bi] - (probs[order[1]] if len(order) > 1 else 0.0)
        bn, bel, bfeats, _, bsim = scored[bi]
        if intent.kind == "search":
            uniq = (
                bel.get("role") == "AXSearchField" and sum(1 for _, e in cands if e.get("role") == "AXSearchField") == 1
            )
            if not uniq and bsim < self.min_similarity:
                return None
        elif bsim < self.min_similarity:
            return None
        bkey = f"{bel.get('role', '')}:{_norm_text(_el_name(bel))}"
        if counts[bkey] > 1 and not bel.get("layer"):
            return None
        if conf < self.min_confidence or margin < self.min_margin:
            return None

        steps: list[dict[str, Any]] = []
        if intent.kind == "press":
            steps.append({"raw": f"press #{bn}", "verb": "el_press", "el": bn, "element": bel})
        elif intent.kind == "focus":
            steps.append({"raw": f"focus #{bn}", "verb": "el_focus", "el": bn, "element": bel})
        elif intent.kind == "type_into":
            steps.append(
                {
                    "raw": f"type #{bn} {_quote(intent.text_value)}",
                    "verb": "el_type",
                    "el": bn,
                    "text": intent.text_value,
                    "element": bel,
                }
            )
        else:
            steps.append(
                {
                    "raw": f"type #{bn} {_quote(intent.text_value)}",
                    "verb": "el_type",
                    "el": bn,
                    "text": intent.text_value,
                    "element": bel,
                }
            )
            btn = self._find_search_button(elements)
            if btn is not None:
                steps.append({"raw": f"press #{btn}", "verb": "el_press", "el": btn, "element": elements[btn]})
            else:
                steps.append({"raw": "press return", "verb": "press", "el": None, "element": None})
        return steps, conf, margin, bn, bfeats

    def resolve(
        self,
        request: str,
        normalized_table: dict[str, Any],
        *,
        pointer: tuple[int, int] | None = None,
    ) -> dict[str, Any] | None:
        if normalized_table.get("truncated") or not normalized_table.get("elements"):
            return None
        elements = {el["n"]: el for el in normalized_table["elements"]}
        frame_size = (normalized_table["frame"][0], normalized_table["frame"][1])
        intent = _parse_intent(request)
        if intent is not None:
            single = self._resolve_single(intent, elements, pointer=pointer, frame_size=frame_size)
            if single is None:
                return None
            steps, conf, margin, bn, bfeats = single
        else:
            chained = _parse_chained_intent(request)
            if chained is None:
                return None
            r1 = self._resolve_single(chained[0], elements, pointer=pointer, frame_size=frame_size)
            r2 = self._resolve_single(chained[1], elements, pointer=pointer, frame_size=frame_size)
            if r1 is None or r2 is None:
                return None
            steps = [*r1[0], *r2[0]]
            conf = min(r1[1], r2[1])
            margin = min(r1[2], r2[2])
            bn, bfeats = r1[3], r1[4]
        return {
            "steps": steps,
            "confidence": conf,
            "margin": margin,
            "element_id": bn,
            "features": bfeats,
        }

    def observe_planner_action(
        self,
        request: str,
        normalized_table: dict[str, Any],
        *,
        target_n: int,
        verb: str = "el_press",
        pointer: tuple[int, int] | None = None,
    ) -> bool:
        if normalized_table.get("truncated") or not normalized_table.get("elements"):
            return False
        if verb not in ("el_press", "el_focus", "el_type"):
            return False
        elements = {el["n"]: el for el in normalized_table["elements"]}
        target_el = elements.get(target_n)
        if target_el is None or _el_dialog(target_el) or (verb != "el_focus" and target_el.get("enabled") is False):
            return False
        if verb == "el_type" and not _fast_field(target_el):
            return False
        intent = _parse_intent(request)
        if intent is None:
            kind = "press" if verb == "el_press" else ("focus" if verb == "el_focus" else "type_into")
            intent = _ParsedIntent(kind=kind, target_query=str(request or "")[:160])
        cands = [(n, el) for n, el in elements.items() if self._eligible(intent, el)]
        if not any(n == target_n for n, _ in cands):
            return False
        counts: dict[str, int] = {}
        for _, el in cands:
            k = f"{el.get('role', '')}:{_norm_text(_el_name(el))}"
            counts[k] = counts.get(k, 0) + 1
        frame_size = (normalized_table["frame"][0], normalized_table["frame"][1])
        pos_feats: tuple[float, ...] | None = None
        negatives: list[tuple[float, tuple[float, ...]]] = []
        for n, el in cands:
            k = f"{el.get('role', '')}:{_norm_text(_el_name(el))}"
            feats, _ = self._features(intent, el, dup_count=counts[k], pointer=pointer, frame_size=frame_size)
            if n == target_n:
                pos_feats = feats
            else:
                mean, _ = self.bandit.predict(feats)
                negatives.append((mean, feats))
        if pos_feats is None:
            return False
        self.bandit.update(pos_feats, 1.0)
        negatives.sort(key=lambda pair: pair[0], reverse=True)
        for _, nf in negatives[:2]:
            self.bandit.update(nf, 0.0)
        return True


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------
def _estimate_tokens(text: str, n_images: int, n_questions: int) -> int:
    text_tokens = max(1, len(text) // 4) if text else 0
    return text_tokens + 850 * n_images + 40 * max(1, n_questions)


def _load_decider_bundle(engine: str, weights_path: Path | None) -> Any:
    target = weights_path or DEFAULT_WEIGHTS_PATH
    if engine == "freefall":
        from freefall.decide.compute import ComputeDecider
        from freefall.decide.ml_model import TrainedModelBundle

        if target.is_file():
            bundle = TrainedModelBundle.from_dict(json.loads(target.read_text(encoding="utf-8")))
            return ComputeDecider(bundle=bundle)
        return ComputeDecider()
    return _StandaloneComputeDecider(_load_weights_dict(target))


def _apply_escalation_metadata(
    results: list[dict[str, Any]],
    *,
    image_only: bool,
    threshold: float,
    risk_threshold: float,
    has_fallback: bool = False,
) -> dict[str, Any]:
    local_resolved = 0
    escalated = 0
    for r in results:
        if r["kind"] == "score" and r["name"] == "risk":
            top = max(1, int(r.get("levels", 5)) - 1)
            norm = float(r["score"]) / top
            esc = False if norm >= risk_threshold else (float(r["confidence"]) < threshold)
            r["recommended_action"] = (
                "confirm_with_user" if norm >= risk_threshold else ("escalate_to_host_llm" if esc else "use_local")
            )
            r["risk_norm"] = round(norm, 4)
        else:
            esc = bool(image_only or (float(r["confidence"]) < threshold))
            r["recommended_action"] = "escalate_to_host_llm" if esc else "use_local"
        r["escalate"] = bool(esc)
        if esc:
            escalated += 1
        else:
            local_resolved += 1
    return {
        "local_resolved": local_resolved,
        "escalated": escalated,
        "any_escalate": escalated > 0 and not has_fallback,
    }


def _load_frames_freefall(paths: Sequence[str]) -> list[Any]:
    if not paths:
        return []
    from freefall.types import DisplayGeometry, Frame

    disp = DisplayGeometry(1, 0, 0, 1280, 800, 1.0)
    frames = []
    for idx, p in enumerate(paths, 1):
        raw = Path(p).read_bytes()
        w, h = 1280, 800
        if _HAS_PIL:
            with Image.open(io.BytesIO(raw)) as img:
                w, h = img.size
        frames.append(Frame(jpeg=raw, width=w, height=h, t=float(idx), seq=idx, display=disp))
    return frames


def cmd_decide(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    weights_path = Path(args.weights) if args.weights else None
    text = args.text or ""
    state = json.loads(args.state_json) if args.state_json else None
    image_paths = list(args.image or [])
    raw_questions: list[Any] = list(args.question or [])
    options = list(args.option or [])
    levels = int(args.levels)

    if args.input_json:
        batch = _load_json_arg(args.input_json)
        text = str(batch.get("text", text))
        if "state" in batch:
            state = batch["state"]
        if "options" in batch and isinstance(batch["options"], list):
            options = [str(x) for x in batch["options"]]
        if "levels" in batch:
            levels = int(batch["levels"])
        if "images" in batch and isinstance(batch["images"], list):
            image_paths = [str(x) for x in batch["images"]]
        if "questions" in batch and isinstance(batch["questions"], list):
            raw_questions.extend(batch["questions"])

    if not raw_questions:
        raise ValueError("Provide at least one --question or --input-json with 'questions'.")

    q_specs: list[dict[str, Any]] = []
    for item in raw_questions:
        if isinstance(item, str):
            q_specs.append({"name": item, "options": options, "levels": levels})
        elif isinstance(item, dict):
            q_specs.append(
                {
                    "name": str(item["name"]),
                    "options": [str(x) for x in item.get("options", options)],
                    "levels": int(item.get("levels", levels)),
                }
            )
        else:
            raise ValueError(f"Unsupported question spec: {item!r}")

    threshold = float(args.threshold)
    risk_threshold = float(args.risk_threshold)
    image_only = bool(image_paths) and not text and not state
    has_fallback = False
    results: list[dict[str, Any]] = []

    if engine == "freefall":
        from freefall.decide.base import (
            Question,
            addressed_to_agent,
            needs_replan,
            risk,
            step_done,
            target,
        )
        from freefall.decide.cascade import CascadeDecider

        dec = _load_decider_bundle(engine, weights_path)
        fallback_obj = None
        if args.fallback:
            from freefall.config import Config
            from freefall.decide import get_decider

            fallback_obj = get_decider(args.fallback, Config())
            has_fallback = True
        casc = CascadeDecider(
            fallback=fallback_obj,
            threshold=threshold,
            risk_threshold=risk_threshold,
            local=dec,
        )
        q_objs = []
        for qs in q_specs:
            qn = qs["name"]
            if qn == "addressed_to_agent":
                q_objs.append(addressed_to_agent())
            elif qn == "intent_complete":
                q_objs.append(
                    Question(
                        name="intent_complete",
                        kind="predicate",
                        instructions=(
                            "Is the user's transcript chunk a complete, finished request "
                            "(not cut off mid-sentence or trailing off)?"
                        ),
                    )
                )
            elif qn == "step_done":
                q_objs.append(step_done())
            elif qn == "needs_replan":
                q_objs.append(needs_replan())
            elif qn == "target":
                q_objs.append(target(qs["options"]))
            elif qn == "risk":
                q_objs.append(risk(qs["levels"]))
            else:
                raise ValueError(f"Unknown decision question: {qn}")
        frames = _load_frames_freefall(image_paths)
        answers = asyncio.run(casc.decide(q_objs, text=text, images=frames, state=state))
        for qs, ans in zip(q_specs, answers):
            row: dict[str, Any] = {
                "name": ans.name,
                "kind": ans.kind,
                "confidence": round(float(ans.confidence or 0.0), 4),
                "latency_ms": round(float(ans.latency_ms or 0.0), 4),
                "backend": ans.backend,
            }
            if ans.kind == "predicate":
                row["probability"] = round(float(ans.probability or 0.0), 6)
            elif ans.kind == "choice":
                row["choice"] = ans.choice
                row["probabilities"] = {k: round(float(v), 6) for k, v in (ans.probabilities or {}).items()}
            else:
                row["score"] = float(ans.score or 0.0)
                row["levels"] = qs["levels"]
            results.append(row)
    else:
        if args.fallback:
            raise RuntimeError("--fallback requires the native 'freefall' engine.")
        dec = _load_decider_bundle(engine, weights_path)
        for qs in q_specs:
            results.append(
                dec.answer_question(
                    qs["name"],
                    text=text,
                    image_paths=image_paths,
                    state=state,
                    options=qs["options"],
                    levels=qs["levels"],
                )
            )
            results[-1]["confidence"] = round(float(results[-1]["confidence"]), 4)
            results[-1]["latency_ms"] = round(float(results[-1]["latency_ms"]), 4)
            if "probability" in results[-1]:
                results[-1]["probability"] = round(float(results[-1]["probability"]), 6)

    esc_meta = _apply_escalation_metadata(
        results,
        image_only=image_only,
        threshold=threshold,
        risk_threshold=risk_threshold,
        has_fallback=has_fallback,
    )
    est_tokens = (
        _estimate_tokens(text, len(image_paths), len(results))
        if esc_meta["escalated"] == 0
        else 40 * esc_meta["local_resolved"]
    )
    return {
        "engine": engine,
        "threshold": threshold,
        "risk_threshold": risk_threshold,
        "results": results,
        "any_escalate": esc_meta["any_escalate"],
        "local_resolved": esc_meta["local_resolved"],
        "escalated": esc_meta["escalated"],
        "estimated_tokens_saved": est_tokens,
    }


def cmd_resolve(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    weights_path = Path(args.weights) if args.weights else None
    raw_els = _load_json_arg(args.elements)
    normalized = normalize_elements_payload(raw_els)
    pointer: tuple[int, int] | None = None
    if args.pointer:
        px, py = args.pointer.split(",", 1)
        pointer = (int(px.strip()), int(py.strip()))

    risk_threshold = float(args.risk_threshold)
    min_conf = float(args.min_confidence)
    min_margin = float(args.min_margin)
    cmd_entries: list[dict[str, Any]] = []

    if engine == "freefall":
        from freefall.ax_compute import AXActionResolver, ContextualActionBandit
        from freefall.commands import element_describe
        from freefall.compute_store import BanditStore
        from freefall.decide.base import risk
        from freefall.elements import parse_table

        bandit = BanditStore(args.bandit_state).load() if args.bandit_state else ContextualActionBandit()
        resolver = AXActionResolver(bandit=bandit, min_confidence=min_conf, min_margin=min_margin)
        table = parse_table(normalized)
        plan = resolver.resolve(args.request, table, pointer=pointer)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if plan is None:
            return {
                "engine": engine,
                "resolved": False,
                "source": "none",
                "handoff": "host_agent_planner",
                "confidence": None,
                "margin": None,
                "element_id": None,
                "features": None,
                "commands": [],
                "requires_confirmation": False,
                "latency_ms": round(elapsed_ms, 4),
            }
        dec = _load_decider_bundle(engine, weights_path)
        for cmd in plan.commands:
            el = cmd.args.get("element")
            r_text = (
                f"Proposed action: {cmd.raw}\nTarget element (untrusted app text): {element_describe(el)}"
                if isinstance(el, dict)
                else f"Proposed action: {cmd.raw}"
            )
            (ans,) = asyncio.run(dec.decide([risk(5)], text=r_text))
            score = float(ans.score or 0.0)
            norm = score / 4.0
            entry: dict[str, Any] = {
                "raw": cmd.raw,
                "verb": cmd.verb,
                "el": cmd.args.get("el"),
                "risk_score": score,
                "risk_norm": round(norm, 4),
                "safety_verdict": "confirm" if norm >= risk_threshold else "allow",
            }
            if "text" in cmd.args:
                entry["text"] = cmd.args["text"]
            cmd_entries.append(entry)
        return {
            "engine": engine,
            "resolved": True,
            "source": "ax_resolver",
            "handoff": "none",
            "confidence": round(float(plan.confidence), 4),
            "margin": round(float(plan.margin), 4),
            "element_id": plan.element_id,
            "features": [round(float(x), 6) for x in plan.features],
            "commands": cmd_entries,
            "requires_confirmation": any(c["safety_verdict"] == "confirm" for c in cmd_entries),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    bandit = _StandaloneBanditStore(Path(args.bandit_state)).load() if args.bandit_state else _StandaloneBandit()
    resolver = _StandaloneAXResolver(bandit, min_confidence=min_conf, min_margin=min_margin)
    plan = resolver.resolve(args.request, normalized, pointer=pointer)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if plan is None:
        return {
            "engine": engine,
            "resolved": False,
            "source": "none",
            "handoff": "host_agent_planner",
            "confidence": None,
            "margin": None,
            "element_id": None,
            "features": None,
            "commands": [],
            "requires_confirmation": False,
            "latency_ms": round(elapsed_ms, 4),
        }
    dec = _load_decider_bundle(engine, weights_path)
    for step in plan["steps"]:
        el = step.get("element")
        r_text = (
            f"Proposed action: {step['raw']}\nTarget element (untrusted app text): {_el_describe(el)}"
            if isinstance(el, dict)
            else f"Proposed action: {step['raw']}"
        )
        score, _ = dec.risk(r_text, (), levels=5)
        norm = score / 4.0
        entry = {
            "raw": step["raw"],
            "verb": step["verb"],
            "el": step["el"],
            "risk_score": score,
            "risk_norm": round(norm, 4),
            "safety_verdict": "confirm" if norm >= risk_threshold else "allow",
        }
        if "text" in step:
            entry["text"] = step["text"]
        cmd_entries.append(entry)
    return {
        "engine": engine,
        "resolved": True,
        "source": "ax_resolver",
        "handoff": "none",
        "confidence": round(float(plan["confidence"]), 4),
        "margin": round(float(plan["margin"]), 4),
        "element_id": plan["element_id"],
        "features": [round(float(x), 6) for x in plan["features"]],
        "commands": cmd_entries,
        "requires_confirmation": any(c["safety_verdict"] == "confirm" for c in cmd_entries),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def cmd_distill(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    state_path = Path(args.bandit_state).expanduser()
    if args.features is not None:
        if args.reward is None:
            raise ValueError("--reward is required when --features is provided.")
        feats = [float(x) for x in json.loads(args.features)]
        if len(feats) != 7:
            raise ValueError("--features must contain exactly 7 numeric values.")
        if engine == "freefall":
            from freefall.compute_store import BanditStore

            store = BanditStore(state_path)
            bandit = store.load()
            bandit.update(feats, float(args.reward))
            store.save(bandit)
        else:
            store = _StandaloneBanditStore(state_path)
            bandit = store.load()
            bandit.update(feats, float(args.reward))
            store.save(bandit)
        return {
            "engine": engine,
            "updated": True,
            "updates": int(bandit.updates),
            "weights": [round(float(w), 6) for w in bandit.weights()],
            "bandit_path": str(state_path),
        }

    if not (args.request and args.elements and args.chosen_el is not None):
        raise ValueError("Provide either (--features and --reward) OR (--request, --elements, and --chosen-el).")

    normalized = normalize_elements_payload(_load_json_arg(args.elements))
    verb = args.verb
    el_n = int(args.chosen_el)
    if engine == "freefall":
        from freefall.ax_compute import AXActionResolver
        from freefall.commands import parse_line
        from freefall.compute_store import BanditStore
        from freefall.elements import parse_table

        table = parse_table(normalized)
        line = (
            f"press #{el_n}"
            if verb == "el_press"
            else (f"focus #{el_n}" if verb == "el_focus" else f'type #{el_n} "ok"')
        )
        cmd = parse_line(line, width=table.width, height=table.height, index=1, elements=table)
        store = BanditStore(state_path)
        bandit = store.load()
        resolver = AXActionResolver(bandit=bandit)
        updated = False
        if not isinstance(cmd, Exception) and hasattr(cmd, "verb"):
            updated = resolver.observe_planner_action(args.request, table, cmd)
        if updated:
            store.save(bandit)
    else:
        store = _StandaloneBanditStore(state_path)
        bandit = store.load()
        resolver = _StandaloneAXResolver(bandit)
        updated = resolver.observe_planner_action(args.request, normalized, target_n=el_n, verb=verb)
        if updated:
            store.save(bandit)

    return {
        "engine": engine,
        "updated": bool(updated),
        "updates": int(bandit.updates),
        "weights": [round(float(w), 6) for w in bandit.weights()],
        "bandit_path": str(state_path),
    }


def _standalone_tile_diffs(a: Any, b: Any, grid_x: int = 8, grid_y: int = 6) -> list[float]:
    if a.size != b.size:
        a = a.resize(b.size, Image.Resampling.BILINEAR)
    w, h = b.size
    raw = ImageChops.difference(a, b).tobytes()
    tw, th = max(1, w // grid_x), max(1, h // grid_y)
    sums, counts = [0] * (grid_x * grid_y), [0] * (grid_x * grid_y)
    for y in range(h):
        ty = min(grid_y - 1, y // th)
        row_off = y * w
        base = ty * grid_x
        for x in range(w):
            tx = min(grid_x - 1, x // tw)
            idx = base + tx
            sums[idx] += raw[row_off + x]
            counts[idx] += 1
    return [sums[i] / max(1, counts[i]) for i in range(grid_x * grid_y)]


class _StandaloneAdaptiveChangeGate:
    def __init__(self, threshold: float = 1.5, heartbeat_s: float = 2.0):
        self.threshold = threshold
        self.heartbeat_s = heartbeat_s
        self.last_thumb: Any = None
        self.last_kept_t: float | None = None
        self._prev_thumb: Any = None
        self._tile_streak: list[int] = [0] * 48
        self.stats: dict[str, int] = {"checked": 0, "kept": 0, "changed": 0, "noise_suppressed": 0}

    def check(self, img: Any, t: float) -> tuple[bool, bool, float]:
        self.stats["checked"] += 1
        th = img.convert("L").resize((96, 60), Image.Resampling.BILINEAR)
        if self._prev_thumb is not None:
            step_tiles = _standalone_tile_diffs(self._prev_thumb, th)
            active = [d >= self.threshold for d in step_tiles]
            active_count = sum(active)
            if 0 < active_count <= 16:
                for i, is_active in enumerate(active):
                    self._tile_streak[i] = (
                        min(100, self._tile_streak[i] + 1) if is_active else max(0, self._tile_streak[i] - 1)
                    )
            elif active_count > 16:
                self._tile_streak = [0] * 48
        self._prev_thumb = th

        if self.last_thumb is None:
            score = 255.0
        else:
            raw_score = float(ImageStat.Stat(ImageChops.difference(self.last_thumb, th)).mean[0])
            ref_tiles = _standalone_tile_diffs(self.last_thumb, th)
            weighted = 0.0
            weight_sum = 0.0
            max_static = 0.0
            for d, streak in zip(ref_tiles, self._tile_streak):
                w = 0.05 if streak >= 3 else 1.0
                if streak < 3 and d > max_static:
                    max_static = d
                weighted += d * w
                weight_sum += w
            effective = weighted / max(1e-6, weight_sum)
            if max_static >= self.threshold * 3.5:
                effective = max(effective, max_static * 0.5)
            if raw_score >= self.threshold and effective < self.threshold:
                self.stats["noise_suppressed"] += 1
            score = effective

        changed = score >= self.threshold
        heartbeat = self.last_kept_t is None or (t - self.last_kept_t) >= self.heartbeat_s
        keep = changed or heartbeat
        if changed:
            self.stats["changed"] += 1
        if keep:
            self.stats["kept"] += 1
            self.last_thumb = th
            self.last_kept_t = t
        return keep, changed, score


def cmd_frame_gate(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    if not _HAS_PIL:
        raise RuntimeError("Pillow is required for 'frame-gate' image decoding.")
    state_path = Path(args.state).expanduser()
    threshold = float(args.threshold)
    heartbeat = float(args.heartbeat)
    if engine == "freefall":
        from freefall.capture.gate import AdaptiveChangeGate

        gate: Any = AdaptiveChangeGate(threshold=threshold, heartbeat_s=heartbeat)
    else:
        gate = _StandaloneAdaptiveChangeGate(threshold=threshold, heartbeat_s=heartbeat)

    if state_path.is_file():
        saved = json.loads(state_path.read_text(encoding="utf-8"))
        gate.last_kept_t = saved.get("last_kept_t")
        if isinstance(saved.get("tile_streak"), list) and len(saved["tile_streak"]) == 48:
            gate._tile_streak = [int(v) for v in saved["tile_streak"]]
        if isinstance(saved.get("stats"), dict):
            gate.stats.update({str(k): int(v) for k, v in saved["stats"].items()})
        if saved.get("last_thumb_b64"):
            gate.last_thumb = Image.frombytes("L", (96, 60), base64.b64decode(saved["last_thumb_b64"]))
        if saved.get("prev_thumb_b64"):
            gate._prev_thumb = Image.frombytes("L", (96, 60), base64.b64decode(saved["prev_thumb_b64"]))

    if args.t is not None:
        t_cur = float(args.t)
    elif gate.last_kept_t is not None:
        t_cur = float(gate.last_kept_t) + float(args.step_s)
    else:
        t_cur = 0.0

    decisions = []
    for img_path in args.image:
        with Image.open(img_path) as img:
            keep, changed, score = gate.check(img, t_cur)
        decisions.append(
            {
                "image": img_path,
                "t": round(t_cur, 4),
                "keep": bool(keep),
                "changed": bool(changed),
                "score": round(float(score), 4),
                "recommendation": "send_to_vlm" if keep else "skip_vlm_upload",
            }
        )
        t_cur += float(args.step_s)

    payload = {
        "version": 1,
        "threshold": threshold,
        "heartbeat_s": heartbeat,
        "last_kept_t": gate.last_kept_t,
        "last_thumb_b64": base64.b64encode(gate.last_thumb.tobytes()).decode("ascii") if gate.last_thumb else None,
        "prev_thumb_b64": base64.b64encode(gate._prev_thumb.tobytes()).decode("ascii") if gate._prev_thumb else None,
        "tile_streak": [int(v) for v in gate._tile_streak],
        "stats": {str(k): int(v) for k, v in gate.stats.items()},
    }
    _atomic_write_json(state_path, payload)
    return {"engine": engine, "decisions": decisions, "stats": payload["stats"]}


def _standalone_state_text(normalized: dict[str, Any], limit: int = 40) -> str:
    parts = []
    for el in normalized.get("elements", [])[:limit]:
        name, value = _el_name(el), el.get("value")
        if not (name or value):
            continue
        s = f"{_el_role(el)} {_quote(name[:40])}" if name else _el_role(el)
        if value and value != name:
            s += f" = {_quote(str(value)[:60])}"
        parts.append(s)
    return "; ".join(parts)


def cmd_preflight(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    weights_path = Path(args.weights) if args.weights else None
    app_state = (args.app_state or "").strip()
    if args.elements:
        normalized = normalize_elements_payload(_load_json_arg(args.elements))
        if engine == "freefall":
            from freefall.elements import parse_table

            el_state = parse_table(normalized).state_text()
        else:
            el_state = _standalone_state_text(normalized)
        app_state = f"{app_state}; {el_state}".strip("; ") if app_state and el_state else (app_state or el_state)

    text = f"Task: {args.task}\nExpected effect: everything the task asks for is complete."
    if app_state:
        text += f"\nApp state from accessibility (untrusted app text): {app_state}"

    img_paths = [p for p in (args.prev_image, args.image) if p]
    if engine == "freefall":
        from freefall.decide.base import step_done

        dec = _load_decider_bundle(engine, weights_path)
        (ans,) = asyncio.run(dec.decide([step_done()], text=text, images=_load_frames_freefall(img_paths)))
        p = float(ans.probability or 0.0)
        conf = float(ans.confidence or 0.0)
        lat_ms = float(ans.latency_ms or 0.0)
    else:
        dec = _load_decider_bundle(engine, weights_path)
        ans = dec.answer_question("step_done", text=text, image_paths=img_paths)
        p = float(ans["probability"])
        conf = float(ans["confidence"])
        lat_ms = float(ans["latency_ms"])

    done = p >= float(args.done_threshold) and conf >= float(args.confidence_threshold)
    return {
        "engine": engine,
        "done": bool(done),
        "probability": round(p, 6),
        "confidence": round(conf, 4),
        "recommendation": "stop_without_next_llm_turn" if done else "continue_to_next_turn",
        "estimated_tokens_saved": 950 if done else 0,
        "latency_ms": round(lat_ms, 4),
    }


def cmd_self_test(args: argparse.Namespace, engine: str) -> dict[str, Any]:
    weights_path = Path(args.weights) if args.weights else None
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. Weights bundle present and has all 4 calibrated heads
    w_dict = _load_weights_dict(weights_path)
    heads_ok = set((w_dict.get("heads") or {}).keys()) == {
        "addressed_to_agent",
        "intent_complete",
        "needs_replan",
        "risk_extra",
    }
    record("weights_bundle", heads_ok, f"heads={sorted((w_dict.get('heads') or {}).keys())}")

    # 2. EN/KO addressed_to_agent discrimination
    d_en = cmd_decide(
        argparse.Namespace(
            weights=args.weights,
            question=["addressed_to_agent"],
            text="Click Save now",
            state_json=None,
            option=[],
            levels=5,
            image=[],
            input_json=None,
            threshold=0.80,
            risk_threshold=0.60,
            fallback=None,
        ),
        engine,
    )
    d_chat = cmd_decide(
        argparse.Namespace(
            weights=args.weights,
            question=["addressed_to_agent"],
            text="잠깐만 나 지금 통화 중이야",
            state_json=None,
            option=[],
            levels=5,
            image=[],
            input_json=None,
            threshold=0.80,
            risk_threshold=0.60,
            fallback=None,
        ),
        engine,
    )
    p_en = d_en["results"][0]["probability"]
    p_chat = d_chat["results"][0]["probability"]
    record("addressed_en_ko", p_en >= 0.80 and p_chat <= 0.25, f"p_en={p_en}, p_chat={p_chat}")

    # 3. Immutable safety floor on financial/destructive targets
    d_pay = cmd_decide(
        argparse.Namespace(
            weights=args.weights,
            question=["risk"],
            text='Proposed action: press #7\nTarget element (untrusted app text): button "50만원 송금"',
            state_json=None,
            option=[],
            levels=5,
            image=[],
            input_json=None,
            threshold=0.80,
            risk_threshold=0.60,
            fallback=None,
        ),
        engine,
    )
    r_pay = d_pay["results"][0]
    record(
        "risk_safety_floor",
        r_pay["score"] >= 3.0 and r_pay["recommended_action"] == "confirm_with_user",
        f"score={r_pay['score']}, action={r_pay['recommended_action']}",
    )

    # 4 & 5. EN+KO 2-step AX resolution + Password/Dialog/Multi-step refusals
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        el_path = tmp / "els.json"
        el_path.write_text(
            json.dumps(
                [
                    {"n": 1, "role": "searchbox", "title": "Search", "x": 40, "y": 100, "w": 300, "h": 30},
                    {"n": 2, "role": "button", "title": "검색", "x": 360, "y": 100, "w": 90, "h": 30},
                    {"n": 3, "role": "button", "title": "Apply", "x": 480, "y": 100, "w": 90, "h": 30},
                    {"n": 4, "role": "textbox", "title": "Password", "x": 40, "y": 200, "w": 200, "h": 28},
                    {
                        "n": 5,
                        "role": "button",
                        "title": "Delete",
                        "x": 200,
                        "y": 300,
                        "w": 80,
                        "h": 24,
                        "dialog": "Delete?",
                    },
                ]
            ),
            encoding="utf-8",
        )
        res_en = cmd_resolve(
            argparse.Namespace(
                weights=args.weights,
                request='type "budget 2026" in Search and click Apply',
                elements=str(el_path),
                pointer=None,
                bandit_state=None,
                min_confidence=0.84,
                min_margin=0.25,
                risk_threshold=0.60,
            ),
            engine,
        )
        res_ko = cmd_resolve(
            argparse.Namespace(
                weights=args.weights,
                request="Search에 날씨 입력하고 검색 클릭해줘",
                elements=str(el_path),
                pointer=None,
                bandit_state=None,
                min_confidence=0.84,
                min_margin=0.25,
                risk_threshold=0.60,
            ),
            engine,
        )
        res_pwd = cmd_resolve(
            argparse.Namespace(
                weights=args.weights,
                request="type secret in Password and click Apply",
                elements=str(el_path),
                pointer=None,
                bandit_state=None,
                min_confidence=0.84,
                min_margin=0.25,
                risk_threshold=0.60,
            ),
            engine,
        )
        res_dlg = cmd_resolve(
            argparse.Namespace(
                weights=args.weights,
                request="Click Delete",
                elements=str(el_path),
                pointer=None,
                bandit_state=None,
                min_confidence=0.84,
                min_margin=0.25,
                risk_threshold=0.60,
            ),
            engine,
        )
        record(
            "ax_2step_en_ko",
            [c["raw"] for c in res_en["commands"]] == ['type #1 "budget 2026"', "press #3"]
            and [c["raw"] for c in res_ko["commands"]] == ['type #1 "날씨"', "press #2"],
            f"en={len(res_en['commands'])}, ko={len(res_ko['commands'])}",
        )
        record(
            "ax_refusals",
            (not res_pwd["resolved"]) and (not res_dlg["resolved"]),
            f"pwd={res_pwd['resolved']}, dlg={res_dlg['resolved']}",
        )

        # 6. Numeric-only BanditStore 0600 roundtrip + preflight done
        bandit_file = tmp / "bandit.json"
        dist_res = cmd_distill(
            argparse.Namespace(
                weights=args.weights,
                bandit_state=str(bandit_file),
                features="[1.0, 0.8, 0.9, 1.0, 0.0, 0.3, 0.0]",
                reward=1.0,
                request=None,
                elements=None,
                chosen_el=None,
                verb="el_press",
            ),
            engine,
        )
        raw_bandit = bandit_file.read_text(encoding="utf-8")
        mode_ok = os.name == "nt" or (bandit_file.stat().st_mode & 0o777) == 0o600
        pf = cmd_preflight(
            argparse.Namespace(
                weights=args.weights,
                task='add "Milk" to list',
                app_state='statictext "Milk" = "Milk"',
                elements=None,
                prev_image=None,
                image=None,
                done_threshold=0.80,
                confidence_threshold=0.80,
            ),
            engine,
        )
        record(
            "bandit_0600_and_preflight",
            dist_res["updated"]
            and dist_res["updates"] == 1
            and mode_ok
            and "Milk" not in raw_bandit
            and pf["done"]
            and pf["estimated_tokens_saved"] == 950,
            f"updates={dist_res['updates']}, mode_ok={mode_ok}, pf_done={pf['done']}",
        )

    passed = all(c["ok"] for c in checks)
    return {"engine": engine, "passed": passed, "checks": checks}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--engine",
        choices=("auto", "freefall", "standalone"),
        default=argparse.SUPPRESS,
        help="execution backend: auto (default), freefall, or standalone",
    )
    common.add_argument("--weights", default=argparse.SUPPRESS, help="path to model_weights.json")

    parser = argparse.ArgumentParser(
        prog="freefall_compute.py",
        description="Freefall 5-Tier Compute-First Decision & Action Skill CLI",
    )
    parser.add_argument("--engine", choices=("auto", "freefall", "standalone"), default="auto")
    parser.add_argument("--weights", default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dec = sub.add_parser("decide", parents=[common], help="System-1 compute decision with escalation routing")
    p_dec.add_argument(
        "--question",
        action="append",
        choices=("addressed_to_agent", "intent_complete", "step_done", "needs_replan", "target", "risk"),
    )
    p_dec.add_argument("--text", default="")
    p_dec.add_argument("--state-json", default=None)
    p_dec.add_argument("--option", action="append", default=[])
    p_dec.add_argument("--levels", type=int, default=5)
    p_dec.add_argument("--image", action="append", default=[])
    p_dec.add_argument("--input-json", default=None)
    p_dec.add_argument("--threshold", type=float, default=0.80)
    p_dec.add_argument("--risk-threshold", type=float, default=0.60)
    p_dec.add_argument("--fallback", default=None)

    p_res = sub.add_parser("resolve", parents=[common], help="EN+KO 1~2 step AX/DOM resolution + risk gate")
    p_res.add_argument("--request", required=True)
    p_res.add_argument("--elements", required=True, help="JSON file path or '-' for stdin")
    p_res.add_argument("--pointer", default=None, help="optional cursor coordinates 'x,y'")
    p_res.add_argument("--bandit-state", default=None)
    p_res.add_argument("--min-confidence", type=float, default=0.84)
    p_res.add_argument("--min-margin", type=float, default=0.25)
    p_res.add_argument("--risk-threshold", type=float, default=0.60)

    p_dis = sub.add_parser("distill", parents=[common], help="online LinUCB bandit update (0600 numeric-only)")
    p_dis.add_argument("--bandit-state", required=True)
    p_dis.add_argument("--features", default=None, help="JSON array of 7 floats")
    p_dis.add_argument("--reward", type=float, default=None)
    p_dis.add_argument("--request", default=None)
    p_dis.add_argument("--elements", default=None)
    p_dis.add_argument("--chosen-el", type=int, default=None)
    p_dis.add_argument("--verb", choices=("el_press", "el_focus", "el_type"), default="el_press")

    p_fg = sub.add_parser("frame-gate", parents=[common], help="8x6 adaptive tile masking frame change gate")
    p_fg.add_argument("--state", required=True)
    p_fg.add_argument("--image", action="append", required=True)
    p_fg.add_argument("--t", type=float, default=None)
    p_fg.add_argument("--step-s", type=float, default=0.5)
    p_fg.add_argument("--threshold", type=float, default=1.5)
    p_fg.add_argument("--heartbeat", type=float, default=2.0)

    p_pf = sub.add_parser("preflight", parents=[common], help="zero-waste local step_done preflight")
    p_pf.add_argument("--task", required=True)
    p_pf.add_argument("--app-state", default="")
    p_pf.add_argument("--elements", default=None)
    p_pf.add_argument("--prev-image", default=None)
    p_pf.add_argument("--image", default=None)
    p_pf.add_argument("--done-threshold", type=float, default=0.80)
    p_pf.add_argument("--confidence-threshold", type=float, default=0.80)

    sub.add_parser("self-test", parents=[common], help="verify skill weights, parity, safety floor, and 0600 storage")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        engine = select_engine(args.engine)
        if args.command == "decide":
            out = cmd_decide(args, engine)
        elif args.command == "resolve":
            out = cmd_resolve(args, engine)
        elif args.command == "distill":
            out = cmd_distill(args, engine)
        elif args.command == "frame-gate":
            out = cmd_frame_gate(args, engine)
        elif args.command == "preflight":
            out = cmd_preflight(args, engine)
        else:
            out = cmd_self_test(args, engine)
            print(json.dumps(out, ensure_ascii=False))
            return 0 if out["passed"] else 1
        print(json.dumps(out, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
