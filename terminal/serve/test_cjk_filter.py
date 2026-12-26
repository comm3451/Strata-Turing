import json
import sys
import time
from pathlib import Path
import unittest
import urllib.request

from serve import cjk_filter
from serve import logit_bias as bias_api
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve


class _FakeTok:
    """Minimal byte-level tokenizer stand-in for deterministic unit tests."""

    def __init__(self, entries: list[tuple[bytes, int]], special_ids: dict[str, int] | None = None):
        self._raw = [b for b, _ in entries]
        self.tokens = [b.decode("latin1") for b in self._raw]
        self.token_types = [ty for _, ty in entries]
        self.special_ids = special_ids or {}

    def token_bytes(self, i: int) -> bytes:
        return self._raw[i]


class _RecordingEngine(MockEngine):
    """MockEngine that reports logit_bias capability and records each request's sampling dict."""

    def __init__(self, tokenizer, script: str = "ok", *, supports_bias: bool = True):
        super().__init__(tokenizer, script, max_context=4096)
        self.info = {"logit_bias": 1} if supports_bias else {}
        self.last_sampling: dict | None = None

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_sampling = dict(sampling or {})
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings)


def _post_json(port: int, path: str, body: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read())


class CjkFilterUnitTests(unittest.TestCase):
    def test_normalize_mode(self):
        self.assertEqual(cjk_filter.normalize_mode(None), "off")
        self.assertEqual(cjk_filter.normalize_mode(None, "auto"), "auto")
        self.assertEqual(cjk_filter.normalize_mode(False), "off")
        self.assertEqual(cjk_filter.normalize_mode(True), "on")
        for raw, want in [
            ("off", "off"), ("OFF", "off"), ("0", "off"), ("false", "off"), ("", "off"),
            ("auto", "auto"), (" AUTO ", "auto"),
            ("on", "on"), ("1", "on"), ("true", "on"), ("yes", "on"),
        ]:
            self.assertEqual(cjk_filter.normalize_mode(raw), want)
        for bad in ("strict", "2", 123, ["auto"]):
            with self.assertRaises(ValueError):
                cjk_filter.normalize_mode(bad)

    def test_should_apply_modes_and_overrides(self):
        ko = [{"role": "user", "content": "이 크래시 원인 분석해줘"}]
        en = [{"role": "user", "content": "Explain why find_classes crashes"}]
        self.assertFalse(cjk_filter.should_apply("off", ko))
        self.assertTrue(cjk_filter.should_apply("on", en))
        self.assertTrue(cjk_filter.should_apply("auto", ko))
        self.assertFalse(cjk_filter.should_apply("auto", en))
        # Per-request overrides
        self.assertFalse(cjk_filter.should_apply("auto", ko, {"cjk_filter": "off"}))
        self.assertFalse(cjk_filter.should_apply("auto", ko, {"ko_output_policy": "off"}))
        self.assertTrue(cjk_filter.should_apply("off", en, {"cjk_filter": "on"}))
        self.assertTrue(cjk_filter.should_apply("off", ko, {"ko_output_policy": "auto"}))

    def test_auto_backoff_for_explicit_cjk_requests(self):
        cases = [
            "このエラーの意味を教えて",
            "다음 문장을 일본어로 번역해줘: 안녕하세요",
            "중국어로 감사합니다가 뭐야?",
            "特定完了 이 표현 뜻이 뭐야?",
            "이 문장을 한자로 써줘",
            "Please translate this to Japanese: hello",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(cjk_filter.should_apply("auto", [{"role": "user", "content": text}]))

    def test_auto_survives_agent_tool_loops_and_system_reminders(self):
        # Simulates a long Claude Code / Anthropic session where the user asked in Korean,
        # followed by many English tool results and injected <system-reminder> blocks.
        msgs = [
            {"role": "user", "content": "find_classes() 크래시 지점 찾아줘"},
            {"role": "assistant", "content": "확인해보겠습니다."},
        ]
        for i in range(6):
            msgs.append({"role": "tool", "content": f"[mod] GameAssembly base=7ffc33590000 step={i}"})
            msgs.append({
                "role": "user",
                "content": f"<system-reminder>File src/vm.cpp line {i} read. Do not mention Japanese or Chinese.</system-reminder>",
            })
        self.assertTrue(cjk_filter.should_apply("auto", msgs))

        # Raw Anthropic list-content tool_result turn
        raw_anthropic = [
            {"role": "user", "content": [{"type": "text", "text": "메모리 오프셋 확인해줘"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "읽어보겠습니다."}]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "size=0x400 SizeOfHeaders"},
                    {"type": "text", "text": "<system-reminder>tool finished</system-reminder>"},
                ],
            },
        ]
        self.assertTrue(cjk_filter.should_apply("auto", raw_anthropic))

        # Short English follow-up after Korean turn
        followup = [
            {"role": "user", "content": "SizeOfImage 오프셋 고쳐줘"},
            {"role": "assistant", "content": "수정안을 준비했습니다."},
            {"role": "user", "content": "go ahead"},
        ]
        self.assertTrue(cjk_filter.should_apply("auto", followup))

    def test_build_ban_map_preserves_hangul_and_specials(self):
        entries = [
            (b"hello", 1),                       # 0: ASCII -> keep
            ("한글".encode("utf-8"), 1),          # 1: Hangul -> keep
            ("ㄱㄴㅋㅋ".encode("utf-8"), 1),       # 2: Jamo -> keep
            ("特定".encode("utf-8"), 1),          # 3: Hanzi -> BAN
            ("あります".encode("utf-8"), 1),       # 4: Hiragana -> BAN
            ("カタカナ".encode("utf-8"), 1),       # 5: Katakana -> BAN
            ("。".encode("utf-8"), 1),            # 6: CJK period -> BAN
            (b"\xe4\xb8", 1),                    # 7: partial Hanzi (0xE4..) -> BAN
            (b"\xe3\x81", 1),                    # 8: partial Hiragana (0xE3 0x81) -> BAN
            (b"\xe3", 1),                        # 9: raw 0xE3 (shared with Jamo) -> keep
            (b"\xe3\x84", 1),                    # 10: partial Jamo (0xE3 0x84) -> keep
            (b"\xea\xb0", 1),                    # 11: partial Hangul (0xEA..) -> keep
            (b"\x80", 1),                        # 12: continuation byte -> keep
            ("🚀".encode("utf-8"), 1),           # 13: emoji -> keep
            ("特定".encode("utf-8"), 3),          # 14: CONTROL special -> keep
            ("特定".encode("utf-8"), 4),          # 15: USER_DEFINED special -> keep
            ("한자特定".encode("utf-8"), 1),       # 16: mixed Hangul+Hanzi -> keep
            ("特".encode("utf-8"), 1),            # 17: special_ids entry -> keep
        ]
        tok = _FakeTok(entries, special_ids={"eos": 17})
        ban = cjk_filter.build_ban_map(tok)
        self.assertEqual(set(ban.keys()), {3, 4, 5, 6, 7, 8})
        self.assertTrue(all(v == -100.0 for v in ban.values()))

    def test_merge_bias_identity_and_user_precedence(self):
        ban = {3: -100.0, 4: -100.0}
        self.assertIs(cjk_filter.merge_bias(ban, None, 10), ban)
        self.assertIs(cjk_filter.merge_bias(ban, {}, 10), ban)
        merged = cjk_filter.merge_bias(ban, {"3": 2.5, "9": -5.0}, 10)
        self.assertEqual(merged, {3: 2.5, 4: -100.0, 9: -5.0})
        self.assertEqual(ban, {3: -100.0, 4: -100.0})


class CjkFilterHttpTests(unittest.TestCase):
    def _make_tok(self):
        # ByteTokenizer encodes single bytes 0..255 + special tokens; attach a minimal
        # .tokens list + token_bytes() with extra Hanzi/Kana token IDs for ban_map testing.
        tok = ByteTokenizer()
        base = 256
        self.hanzi_id = base
        self.kana_id = base + 1
        tok.tokens = [bytes([i]).decode("latin1") for i in range(base)] + ["特定", "な"]

        def token_bytes(i: int) -> bytes:
            if i == self.hanzi_id:
                return "特定".encode("utf-8")
            if i == self.kana_id:
                return "な".encode("utf-8")
            return bytes([i]) if i < base else tok.tokens[i].encode("utf-8")

        tok.token_bytes = token_bytes
        return tok

    def test_default_off_is_byte_identical(self):
        tok = self._make_tok()
        engine = _RecordingEngine(tok, "ok", supports_bias=True)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.assertEqual(svc.cjk_filter_mode, "off")
        httpd = serve(svc, port=0)
        try:
            _post_json(httpd.server_address[1], "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "한글로 답해줘"}],
                "max_tokens": 4,
            })
            self.assertNotIn("logit_bias", engine.last_sampling)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_auto_openai_and_anthropic_endpoints(self):
        tok = self._make_tok()
        engine = _RecordingEngine(tok, "ok", supports_bias=True)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        n_banned = svc.set_cjk_filter("auto")
        self.assertGreaterEqual(n_banned, 2)
        self.assertIn(self.hanzi_id, svc.cjk_ban_map)
        self.assertIn(self.kana_id, svc.cjk_ban_map)

        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            # 1. Korean OpenAI turn -> filter active
            _post_json(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "원인 분석해줘"}],
                "max_tokens": 4,
            })
            self.assertIn("logit_bias", engine.last_sampling)
            self.assertEqual(engine.last_sampling["logit_bias"][self.hanzi_id], -100.0)
            self.assertEqual(engine.last_sampling["logit_bias"][self.kana_id], -100.0)

            # 2. Pure English OpenAI turn -> filter off
            _post_json(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Explain SizeOfHeaders"}],
                "max_tokens": 4,
            })
            self.assertNotIn("logit_bias", engine.last_sampling)

            # 3. Korean turn asking for Japanese -> auto-backoff
            _post_json(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "이걸 일본어로 번역해줘"}],
                "max_tokens": 4,
            })
            self.assertNotIn("logit_bias", engine.last_sampling)

            # 4. Per-request override disables filter
            _post_json(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "원인 분석해줘"}],
                "max_tokens": 4,
                "cjk_filter": "off",
            })
            self.assertNotIn("logit_bias", engine.last_sampling)

            # 5. User logit_bias merges with user precedence
            _post_json(port, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "원인 분석해줘"}],
                "max_tokens": 4,
                "logit_bias": {str(self.hanzi_id): 1.5, "65": -2.0},
            })
            lb = engine.last_sampling["logit_bias"]
            self.assertEqual(lb[self.hanzi_id], 1.5)
            self.assertEqual(lb[self.kana_id], -100.0)
            self.assertEqual(lb[65], -2.0)

            # 6. Anthropic /v1/messages with Korean user -> tool_use -> tool_result + system-reminder
            _post_json(port, "/v1/messages", {
                "model": "qfn",
                "max_tokens": 4,
                "messages": [
                    {"role": "user", "content": "GameAssembly 크래시 지점 찾아줘"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "로그를 확인하겠습니다."},
                            {"type": "tool_use", "id": "tu_1", "name": "read_log", "input": {}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tu_1", "content": "[mod] base=7ffc size=400"},
                            {"type": "text", "text": "<system-reminder>tool output attached</system-reminder>"},
                        ],
                    },
                ],
            })
            self.assertIn("logit_bias", engine.last_sampling)
            self.assertEqual(engine.last_sampling["logit_bias"][self.hanzi_id], -100.0)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_unsupported_engine_fails_open(self):
        tok = self._make_tok()
        engine = _RecordingEngine(tok, "ok", supports_bias=False)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        svc.set_cjk_filter("auto")
        httpd = serve(svc, port=0)
        try:
            _post_json(httpd.server_address[1], "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "크래시 확인해줘"}],
                "max_tokens": 4,
            })
            self.assertNotIn("logit_bias", engine.last_sampling)
        finally:
            httpd.shutdown()
            httpd.server_close()


class RealQfnTokenizerTests(unittest.TestCase):
    """Validates ban_map against the actual local QFN tokenizer when present."""

    TOK_DIR = Path(__file__).resolve().parents[2] / ".turing/packs/iq3_s/tokenizer"

    @unittest.skipUnless((TOK_DIR / "vocab.json").exists(), "local QFN tokenizer not present")
    def test_qfn_vocab_zero_hangul_corruption_and_full_cjk_coverage(self):
        tools_dir = str(Path(__file__).resolve().parents[1] / "tools")
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import strata_tokenizer as ST

        vocab = json.loads((self.TOK_DIR / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (self.TOK_DIR / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((self.TOK_DIR / "token_type.json").read_text())
        tcfg = json.loads((self.TOK_DIR / "tokenizer.json").read_text(encoding="utf-8"))
        tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)

        t0 = time.perf_counter()
        ban = cjk_filter.build_ban_map(tok)
        build_ms = (time.perf_counter() - t0) * 1000.0

        # Expect ~59K Hanzi/Kana + partial UTF-8 lead tokens out of 248,320
        self.assertGreater(len(ban), 55000)
        self.assertLess(len(ban), 65000)

        # No special/control tokens banned
        for sp_name, sp_id in tok.special_tokens.items():
            self.assertNotIn(sp_id, ban, f"special token banned: {sp_name}")

        # Diverse Korean + technical code/log + rare Hangul + jamo + emoji samples: ZERO banned IDs
        ko_samples = [
            "crash 지점 특정 완료: 로그가 [vm] 스레드를 도메인에 attach 에서 끊기고 [cls] 가 안 찍힙니다.",
            "[mod] GameAssembly base=7ffc33590000 size=400 -> size=0x400. 이건 SizeOfImage가 아니라 SizeOfHeaders입니다.",
            "아홉 깩 훍 뷁 뜛 쀍 싺 읊다 닭고기 넓적하다 짧다 앉다 읽었다",
            "ㅋㅋㅋ ㅎㅎㅎ ㅠㅠㅠ ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ ㅏㅑㅓㅕㅗㅛㅜㅠㅡㅣ",
            '{"status": "ok", "offset": 0x50, "desc": "메모리 72GB + TITAN RTX 24GiB 🚀✅"}',
            "def find_classes(domain):\n    # 도메인에서 클래스 목록 조회\n    return [c for c in domain if c.valid]",
        ]
        for s in ko_samples:
            ids = tok.encode(s, parse_special=False)
            hit = [(i, tok.decode([i])) for i in ids if i in ban]
            self.assertEqual(hit, [], f"Korean sample hit banned tokens: {hit} in {s!r}")

        # Exact leaked Japanese/Chinese snippets from the user's report: 100% of Hanzi/Kana tokens MUST be banned
        leaked_samples = [
            "特定完了",
            "决定性な手がかりがもう一つあります",
            "ありがとうございます",
            "カタカナテスト",
        ]
        for s in leaked_samples:
            ids = tok.encode(s, parse_special=False)
            self.assertTrue(ids)
            unbanned = [(i, tok.decode([i])) for i in ids if i not in ban]
            self.assertEqual(unbanned, [], f"Leaked CJK sample had unbanned tokens: {unbanned} in {s!r}")

        # Cached engine_key lookup must be sub-millisecond
        t1 = time.perf_counter()
        key = bias_api.engine_key(ban)
        cached_ms = (time.perf_counter() - t1) * 1000.0
        self.assertTrue(key.startswith(" logit_bias="))
        self.assertLess(cached_ms, 5.0, f"Cached engine_key took {cached_ms:.2f} ms (build={build_ms:.1f} ms)")


if __name__ == "__main__":
    unittest.main()
