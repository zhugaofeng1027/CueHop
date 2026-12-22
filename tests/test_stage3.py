import json
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest

import numpy as np

from agent.stage3 import LateStop, Stage3Policy, route_features
from agent.time_anchor import TimeAnchor
from llm.controller import LLM
from prompts.prompts import Prompts


def graph():
    return NS(raw_text={"D1": {f"D1:{i}": "Jon:row" for i in range(1, 7)}}, topic_dict={},
              episode_events={"D1:1-1": NS(origin="D1:1", time="2023-01-27",
                                           conversation_time="4:04 pm on 20 January, 2023")})


class Stage3Test(unittest.TestCase):
    def test_compact_anchor_initial_and_tool(self):
        a = TimeAnchor(graph(), compact=True)
        self.assertEqual(a.row("D1:1-1:Jon:hello"), "D1:1-1:[2023-01-20|evt:2023-01-27] Jon:hello")
        self.assertEqual(a.row("D1:1:Jon:hello"), "D1:1:[2023-01-20] Jon:hello")
        self.assertEqual(a.tool_output("query_event_context", '["D1:1:Jon:hello"]'),
                         '["D1:1:[2023-01-20] Jon:hello"]')
        self.assertEqual(a.initial({"key_tag_sentences": ["key:Jon,tag:home:['D1:1:Jon:hello']"]}),
                         {"key_tag_sentences": ["key:Jon,tag:home:['D1:1:[2023-01-20] Jon:hello']"]})

    def test_gate_inclusive_threshold_missing_and_low_coverage(self):
        ids = [f"D1:{i}" for i in range(1, 7)]
        rows = [f"{tid}:Jon:apple" for tid in ids]
        q = np.array([1., 0.])
        vectors = np.array([[1., y] for y in [.7, 0, .1, .2, .5, .8]])
        first = route_features("apple pear?", q, ids, rows, vectors)
        self.assertEqual(first[0][0], "D1:2")
        self.assertGreaterEqual(first[2], .03)
        self.assertEqual(first[3], .5)
        trace = NS(row={"interventions": []})
        agent = NS(memory=NS(get_tag_list=lambda _: ()))
        for question, n, route in [("apple pear", 6, "local"), ("apple pear plum", 6, "original"),
                                   ("apple pear", 4, "original")]:
            policy = Stage3Policy("v3_b_gate", question, graph(), None, trace)
            result = policy.rank("main", agent, q, {"keywords": []}, ids[:n], rows[:n], vectors[:n])
            self.assertEqual(trace.row["interventions"][-1]["route"], route)
            self.assertEqual(result is not None, route == "local")

    def test_late_stop_preserves_model_history_and_enters_original_final(self):
        trace = NS(row={"interventions": []})
        payload = {"question": "q", "key_sentences": ["D1:1-1:Jon:seen"]}
        observe = LateStop(graph(), payload, trace)
        sent = []
        tool_calls = [{"id": "t", "function": {"name": "query_event_context", "arguments": "{}"}}]
        assistant = {"role": "assistant", "tool_calls": tool_calls, "content": None}
        llm = LLM.__new__(LLM)
        llm.trace = None

        def chat(**request):
            sent.append(deepcopy(request))
            answer = {"role": "assistant", "content": '{"mode":"answer","answer":"ok","supports":[]}' }
            reply = answer if request["tool_choice"] == "none" else assistant
            return NS(choices=[NS(message=NS(model_dump=lambda: deepcopy(reply)))])

        llm.chat_with_tool = chat
        results = iter(["D1:1:Jon:already seeded", "D1:2:Jon:new turn", "no output", "D1:2:Jon:repeat"])
        answer, _ = llm.chat_with_tools_once(system_prompt="original", user_obj=payload, tools=[{}], max_rounds=8,
            execute_tool=lambda _: [{"role": "tool", "tool_call_id": "t", "content": json.dumps([next(results)])}],
            stop_after_tools=observe)
        self.assertEqual(answer, "ok")
        self.assertEqual([r["tool_choice"] for r in sent], ["auto"] * 4 + ["none"])
        self.assertEqual(sent[-1]["messages"][0]["content"], Prompts.ANSWER_SYSTEM_PROMPT_FINAL)
        self.assertEqual(sent[-1]["messages"][1:8], sent[-2]["messages"][1:])
        self.assertEqual(sum(m["role"] == "tool" for m in sent[-1]["messages"]), 4)
        self.assertEqual(trace.row["interventions"][0]["stagnant_rounds"], [3, 4])


if __name__ == "__main__":
    unittest.main()
