import json
import unittest
from copy import deepcopy
from types import SimpleNamespace

from common.utils import extract_final_answer_fallback
from llm.controller import LLM


def completion(message):
    message = deepcopy(message)
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        model_dump=lambda: message, content=message.get("content")))])


class ParserFixTests(unittest.TestCase):
    def make_llm(self, replies):
        llm = LLM.__new__(LLM)
        llm.trace = None
        self.requests = []
        pending = iter(replies)

        def chat_with_tool(**kwargs):
            self.requests.append(deepcopy(kwargs))
            return completion(next(pending))

        llm.chat_with_tool = chat_with_tool
        return llm

    def test_01_standard_mode_answer_json(self):
        llm = self.make_llm([{"role": "assistant", "content":
            '{"mode":"answer","answer":"Paris","supports":["D1:1"]}'}])
        answer = llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"},
                                          tools=[{}], max_rounds=4)
        self.assertEqual(answer, ("Paris", ["D1:1"]))

    def test_02_json_answer_without_mode_or_nonstandard_mode(self):
        for content, expected in (
            ('{"answer":"France","reason":"Paris is in France."}', "France"),
            ('{"mode":"name","answer":"Greenland (the city of Nuuk)","reason":"..."}', "Greenland (the city of Nuuk)"),
        ):
            with self.subTest(content=content):
                llm = self.make_llm([{"role": "assistant", "content": content}])
                self.assertEqual(llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"},
                                                          tools=[{}], max_rounds=1), (expected, []))

    def test_03_forced_final_plain_text_or_markdown_is_kept(self):
        text = "Maria made a **painting of a castle on a hill** to remind her of her trip."
        llm = self.make_llm([{"role": "assistant", "content": text}])
        self.assertEqual(llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"},
                                                  tools=[{}], max_rounds=1), (text, []))
        # stop_after_tools path (forced=True)
        tool_call = {"id": "c1", "type": "function", "function": {"name": "q", "arguments": "{}"}}
        llm = self.make_llm([
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "assistant", "content": "- Rock climbing\n- fishing"},
        ])
        result = llm.chat_with_tools_once(
            system_prompt="original", user_obj={"question": "Q"}, tools=[{}], max_rounds=4,
            execute_tool=lambda calls: [{"role": "tool", "tool_call_id": "c1", "content": "ok"}],
            stop_after_tools=lambda round_id, results: True)
        self.assertEqual(result, ("- Rock climbing\n- fishing", []))
        self.assertIs(self.requests[-1].get("use_tool"), False)
        self.assertIsNot(self.requests[0].get("use_tool"), False)
        self.assertIn('ONLY valid JSON: {"mode": "answer", "answer": "...", "supports": [...]}',
                      self.requests[-1]["messages"][-1]["content"])

    def test_04_dsml_leak_and_empty_content_safely_refuse(self):
        for content in ("\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"query_topic_events\">...", ""):
            with self.subTest(content=content[:20]):
                llm = self.make_llm([{"role": "assistant", "content": content}])
                self.assertEqual(llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"},
                                                          tools=[{}], max_rounds=1),
                                 ("no information available", []))

    def test_05_explicit_json_refusal_is_preserved(self):
        llm = self.make_llm([{"role": "assistant", "content":
            '{"mode":"answer","answer":"no information available","supports":[]}'}])
        self.assertEqual(llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"},
                                                  tools=[{}], max_rounds=1),
                         ("no information available", []))

    def test_06_final_rounds_pass_use_tool_false(self):
        # round_id == max_rounds
        llm = self.make_llm([{"role": "assistant", "content": '{"mode":"answer","answer":"ok","supports":[]}'}])
        self.assertEqual(llm.chat_with_tools_once(system_prompt="original", user_obj={"question": "Q"},
                                                  tools=[{}], max_rounds=1), ("ok", []))
        self.assertIs(self.requests[0].get("use_tool"), False)
        # forced=True via stop_after_tools (zero_new_stop/zero_hit_guard path)
        tool_call = {"id": "c1", "type": "function", "function": {"name": "q", "arguments": "{}"}}
        llm = self.make_llm([
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            {"role": "assistant", "content": "final free text answer"},
        ])
        result = llm.chat_with_tools_once(
            system_prompt="original", user_obj={"question": "Q"}, tools=[{}], max_rounds=4,
            execute_tool=lambda calls: [{"role": "tool", "tool_call_id": "c1", "content": "ok"}],
            stop_after_tools=lambda round_id, results: True)
        self.assertEqual(result, ("final free text answer", []))
        self.assertIs(self.requests[0].get("use_tool"), None)
        self.assertIs(self.requests[1].get("use_tool"), False)

    def test_helper_rules(self):
        self.assertEqual(extract_final_answer_fallback('{"mode":"name","answer":"X","supports":["D1:1"]}'),
                         {"answer": "X", "supports": ["D1:1"]})
        self.assertEqual(extract_final_answer_fallback("```markdown\nAnswer here\n```"),
                         {"answer": "Answer here", "supports": []})
        self.assertEqual(extract_final_answer_fallback("<｜DSML｜ calls>"), 
                         {"answer": "no information available", "supports": []})
        self.assertEqual(extract_final_answer_fallback("   "),
                         {"answer": "no information available", "supports": []})


if __name__ == "__main__":
    unittest.main()
