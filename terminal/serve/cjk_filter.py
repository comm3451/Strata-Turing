"""Opt-in CJK (Hanzi / Japanese Kana) logit_bias filter for Korean sessions.

Keeps model weights and sampling parameters untouched while hard-excluding
Hanzi and Japanese Kana token IDs (-100.0 -> -inf in the engine sampler) when
the active conversation is Korean. Default mode is "off" so default behavior
stays byte-identical to upstream Strata.
"""
from __future__ import annotations

import re
from typing import Any

from serve import logit_bias as bias_api

VALID_MODES = ("off", "auto", "on")

# Explicit requests where the user wants Japanese, Chinese, or Hanja output.
_ALLOW_CJK_RE = re.compile(
    r"(?:일본어|일어|중국어|중문|한자|가타카나|히라가나|"
    r"\b(?:japanese|chinese|kanji|hanja|hiragana|katakana|mandarin)\b)",
    re.IGNORECASE,
)

# Client-injected reminders (e.g., Claude Code) inside role="user" turns are not human text.
_SYSTEM_REMINDER_RE = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL | re.IGNORECASE)


def normalize_mode(value: Any, default: str = "off") -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, str):
        v = value.strip().lower()
        if v in VALID_MODES:
            return v
        if v in ("1", "true", "yes"):
            return "on"
        if v in ("0", "false", "no", ""):
            return "off"
    raise ValueError(f'cjk_filter must be one of "off", "auto", "on", not {value!r}')


def is_hangul(cp: int) -> bool:
    return (
        0xAC00 <= cp <= 0xD7A3   # Hangul Syllables
        or 0x1100 <= cp <= 0x11FF  # Hangul Jamo
        or 0x3130 <= cp <= 0x318F  # Hangul Compatibility Jamo
        or 0xA960 <= cp <= 0xA97F  # Hangul Jamo Extended-A
        or 0xD7B0 <= cp <= 0xD7FF  # Hangul Jamo Extended-B
    )


def is_hanzi(cp: int) -> bool:
    return (
        0x3400 <= cp <= 0x4DBF     # CJK Unified Ideographs Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= cp <= 0x2CEAF  # CJK Extensions B-F
        or 0x2F800 <= cp <= 0x2FA1F  # CJK Compatibility Ideographs Supplement
    )


def is_kana(cp: int) -> bool:
    return (
        0x3041 <= cp <= 0x3096     # Hiragana
        or 0x3099 <= cp <= 0x309F  # Hiragana voicing/iteration marks
        or 0x30A1 <= cp <= 0x30FA  # Katakana
        or 0x30FC <= cp <= 0x30FF  # Katakana prolonged sound mark / iteration
        or 0x31F0 <= cp <= 0x31FF  # Katakana Phonetic Extensions
        or 0xFF66 <= cp <= 0xFF9F  # Halfwidth Katakana
    )


def is_cjk_only_punct(cp: int) -> bool:
    return cp in (0x3001, 0x3002)  # 、 。


def has_hangul(text: str) -> bool:
    return any(is_hangul(ord(c)) for c in text)


def has_hanzi_or_kana(text: str) -> bool:
    return any(is_hanzi(ord(c)) or is_kana(ord(c)) for c in text)


def _partial_is_cjk_only(raw: bytes) -> bool:
    """Return True if an incomplete UTF-8 byte sequence can only belong to Hanzi/Kana.

    UTF-8 is self-synchronizing:
      - Bytes 0xE4..0xE9 ONLY appear as the lead byte of U+4000..U+9FFF (CJK Hanzi).
        They NEVER occur in Hangul (0xEA..0xED), Jamo (0xE1 / 0xE3 0x84..0x86),
        ASCII, Latin, symbols/box-drawing (0xE2), or emoji (0xF0).
      - Two-byte sequences 0xE3 0x81..0x83 ONLY lead U+3040..U+30FF (Hiragana/Katakana),
        never Hangul Jamo (0xE3 0x84..0x86).
    Never bans raw 0xE3 alone or 0x80..0xBF continuation bytes.
    """
    for b in raw:
        if 0xE4 <= b <= 0xE9:
            return True
    for i in range(len(raw) - 1):
        if raw[i] == 0xE3 and 0x81 <= raw[i + 1] <= 0x83:
            return True
    return False


def _token_raw_bytes(tok: Any, i: int) -> bytes | None:
    tb = getattr(tok, "token_bytes", None)
    if callable(tb):
        try:
            return tb(i)
        except (KeyError, IndexError, ValueError):
            return None
    tokens = getattr(tok, "tokens", None)
    if tokens is not None and i < len(tokens):
        t = tokens[i]
        return t if isinstance(t, bytes) else str(t).encode("utf-8", errors="ignore")
    return None


def build_ban_map(tok: Any) -> dict[int, float]:
    """Build {token_id: -100.0} for Hanzi/Kana tokens without touching Hangul or specials."""
    tokens = getattr(tok, "tokens", None)
    if not tokens:
        return {}
    n_vocab = len(tokens)
    token_types = getattr(tok, "token_types", None)
    special_ids = set((getattr(tok, "special_ids", None) or {}).values())

    banned: dict[int, float] = {}
    for i in range(n_vocab):
        if i in special_ids:
            continue
        if token_types is not None and i < len(token_types) and token_types[i] in (3, 4):
            continue
        raw = _token_raw_bytes(tok, i)
        if not raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            if _partial_is_cjk_only(raw):
                banned[i] = -100.0
            continue
        if has_hangul(text):
            continue
        if any(is_hanzi(ord(c)) or is_kana(ord(c)) or is_cjk_only_punct(ord(c)) for c in text):
            banned[i] = -100.0
    # Safety: never ban the whole vocabulary
    if len(banned) >= n_vocab:
        return {}
    # Prime logit_bias cache once at startup so requests pay ~0 ms
    if banned:
        bias_api.engine_key(banned)
    return banned


def _extract_human_text(msg: dict) -> str:
    """Extract plain user text from OpenAI or Anthropic message dicts, ignoring tool_result and system reminders."""
    content = msg.get("content")
    text = ""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype == "tool_result":
                    continue
                if itype in ("text", "input_text", None) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        text = "\n".join(parts)
    if "<system-reminder>" in text.lower():
        text = _SYSTEM_REMINDER_RE.sub("", text)
    return text


def request_mode(req: dict | None, default_mode: str) -> str:
    if isinstance(req, dict):
        for key in ("cjk_filter", "ko_output_policy"):
            if key in req and req[key] is not None:
                return normalize_mode(req[key], default_mode)
    return default_mode


def should_apply(default_mode: str, messages: list[dict] | None, req: dict | None = None) -> bool:
    mode = request_mode(req, default_mode)
    if mode == "off":
        return False
    if mode == "on":
        return True
    # mode == "auto"
    if not messages:
        return False

    human_turns: list[str] = []
    last_assistant = ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "user":
            txt = _extract_human_text(msg).strip()
            if txt:
                human_turns.append(txt)
                if len(human_turns) >= 3:
                    break
        elif role == "assistant" and not last_assistant:
            txt = _extract_human_text(msg).strip()
            if txt:
                last_assistant = txt

    if not human_turns:
        return has_hangul(last_assistant) and not has_hanzi_or_kana(last_assistant)

    latest = human_turns[0]
    # If the latest human turn contains Hanzi/Kana or explicitly asks for Japanese/Chinese/Hanja, back off.
    if has_hanzi_or_kana(latest) or _ALLOW_CJK_RE.search(latest):
        return False
    if has_hangul(latest):
        return True
    # Short English/command follow-up (e.g. "ok", "continue", "fix it") in an active Korean conversation.
    if any(has_hangul(t) for t in human_turns[1:]) or has_hangul(last_assistant):
        return True
    return False


def merge_bias(ban_map: dict[int, float], user_bias: Any, vocab_size: int | None = None) -> dict[int, float]:
    """Return ban_map directly when user_bias is empty (O(1) cache hit), or merge with user precedence."""
    if not user_bias:
        return ban_map
    norm = bias_api.normalize(user_bias, vocab_size)
    if not norm:
        return ban_map
    merged = dict(ban_map)
    merged.update(norm)
    return merged
