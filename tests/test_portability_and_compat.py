import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
TOOLKIT = ROOT / "baselines" / "memory_toolkits"
if str(TOOLKIT) not in sys.path:
    sys.path.insert(0, str(TOOLKIT))

from common.model_settings import (
    is_unsupported_thinking_param_error,
    strip_thinking_params,
    supports_thinking_params,
)
import cuehop_runtime


class PortabilityAndCompatTests(unittest.TestCase):
    def test_baseline_configs_have_no_internal_paths_or_urls(self):
        cfg_dir = TOOLKIT / "configs" / "cuehop"
        for name in ("A-MEM.json", "LangMem.json", "MemZero.json"):
            text = (cfg_dir / name).read_text(encoding="utf-8")
            self.assertNotIn("/root/", text, f"{name} still has /root/ path")
            self.assertNotIn("baidu-int.com", text, f"{name} still has internal URL")
            self.assertNotIn("DeepSeek", text, f"{name} still hardcodes DeepSeek model")
            data = json.loads(text)
            self.assertIsInstance(data, dict)

    def test_non_reasoning_openai_models_omit_thinking_params(self):
        for model in ("gpt-4o-mini", "openai:gpt-4o-mini", "openai/gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo"):
            self.assertFalse(supports_thinking_params(model), model)
            self.assertFalse(cuehop_runtime.should_send_reasoning_none(model), model)

        for model in ("DeepSeek-V4.1-Flash", "openai:DeepSeek-V4.1-Flash", "o3-mini", "gpt-5-mini", "model"):
            self.assertTrue(supports_thinking_params(model), model)
            self.assertTrue(cuehop_runtime.should_send_reasoning_none(model), model)

    def test_strip_thinking_params_preserves_other_extra_body_keys(self):
        req = {
            "model": "gpt-4o-mini",
            "reasoning_effort": "none",
            "extra_body": {"thinking": {"type": "disabled"}, "custom": 1},
        }
        self.assertTrue(strip_thinking_params(req))
        self.assertNotIn("reasoning_effort", req)
        self.assertEqual(req["extra_body"], {"custom": 1})

        req2 = {"model": "gpt-4o-mini", "extra_body": {"thinking": {"type": "disabled"}}}
        self.assertTrue(strip_thinking_params(req2))
        self.assertNotIn("extra_body", req2)

    def test_unsupported_param_error_detection(self):
        self.assertTrue(is_unsupported_thinking_param_error("Unrecognized request argument supplied: thinking"))
        self.assertTrue(is_unsupported_thinking_param_error("Unsupported parameter: 'reasoning_effort'"))
        self.assertFalse(is_unsupported_thinking_param_error("Invalid JSON in messages"))

    def test_llm_chat_with_tool_auto_strips_on_400_and_caches(self):
        from openai import APIStatusError
        from llm import controller as llm_ctrl

        llm_ctrl._UNSUPPORTED_THINKING_TARGETS.clear()
        calls = []
        ok_resp = NS(choices=[NS(message=NS(content='{"ok": true}'))])

        class Fake400(APIStatusError):
            def __init__(self):
                self.status_code = 400
                self.response = NS(text="Unsupported parameter: 'reasoning_effort' is not supported")

            def __str__(self):
                return self.response.text

        def fake_create(**req):
            calls.append(dict(req))
            if "reasoning_effort" in req or "extra_body" in req:
                raise Fake400()
            return ok_resp

        obj = llm_ctrl.LLM.__new__(llm_ctrl.LLM)
        obj._defer_retries = False
        obj.client = NS(chat=NS(completions=NS(create=fake_create)))
        obj.model = "custom-non-thinking-model"
        obj.trace = None

        res1 = obj.chat_with_tool(
            messages=[{"role": "user", "content": "hi"}],
            model="custom-non-thinking-model",
            use_tool=False,
            reasoning_effort="none",
            extra_body={"thinking": {"type": "disabled"}},
        )
        self.assertIs(res1, ok_resp)
        self.assertEqual(len(calls), 2)
        self.assertNotIn("reasoning_effort", calls[1])
        self.assertNotIn("extra_body", calls[1])

        # Second call to the same model skips the rejected params immediately.
        res2 = obj.chat_with_tool(
            messages=[{"role": "user", "content": "hi again"}],
            model="custom-non-thinking-model",
            use_tool=False,
            reasoning_effort="none",
            extra_body={"thinking": {"type": "disabled"}},
        )
        self.assertIs(res2, ok_resp)
        self.assertEqual(len(calls), 3)
        self.assertNotIn("reasoning_effort", calls[2])
        self.assertNotIn("extra_body", calls[2])
        llm_ctrl._UNSUPPORTED_THINKING_TARGETS.clear()


if __name__ == "__main__":
    unittest.main()
