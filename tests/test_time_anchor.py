import ast
import json
import pickle
import re
import unittest
from copy import deepcopy
from functools import partial
from types import SimpleNamespace

from agent.time_anchor import TimeAnchor
from agent.tools import TOOLS, ToolBridge
from llm.controller import LLM
from memory.controller import MemoryController
from memory.system import EpisodeEvent, MemorySystem, Topic
from prompts.prompts import Prompts


class TimeAnchorTest(unittest.TestCase):
    def setUp(self):
        self.graph = MemorySystem()
        self.graph.raw_text = {"D1": {"D1:1": "Maya:Yesterday I left.", "D1:2": "Lee:Where?"}}
        self.graph.episode_events["D1:1-2"] = EpisodeEvent(
            "D1:1-2", "Maya:Yesterday I left.", "D1:1", time="2024-02-01", conv_time="2024-02-02")
        self.graph.topic_dict["D1:t1"] = Topic("D1:t1", "Travel")

    def test_initial_adds_metadata_without_changing_evidence_or_graph(self):
        payload = {"key_sentences": ["D1:1-2:Maya:Yesterday I left. D1:2 is a citation.", "D9:1:Unknown"],
                   "similar_sentence": ["Time:2024-02-01 D1:1-2:Maya:Yesterday I left."],
                   "key_tag_sentences": ["key:Maya,tag:Travel:['D1:1-2:Left']"],
                   "similar_topic": ["D1:t1:Travel"], "current_date": "2024-03-01", "question": "When?"}
        original = deepcopy(payload)
        graph_before = pickle.dumps(self.graph)
        result = TimeAnchor(self.graph).initial(payload)
        marker = "[graph metadata: "
        for key in ("key_sentences", "similar_sentence", "similar_topic"):
            restored = [re.sub(r"\[graph metadata: \{.*?\}\] ", "", row) for row in result[key]]
            self.assertEqual(restored, original[key])
        self.assertTrue(result["key_sentences"][0].startswith("D1:1-2:" + marker))
        self.assertTrue(result["similar_sentence"][0].startswith("Time:2024-02-01 D1:1-2:" + marker))
        self.assertEqual(result["key_sentences"][1], original["key_sentences"][1])
        self.assertEqual(result["key_sentences"][0].count(marker), 1)
        self.assertIn('"event_time": "2024-02-01"', result["key_sentences"][0])
        self.assertNotIn('"event_time"', result["similar_sentence"][0])
        self.assertIn('"conversation_time": "2024-02-02"', result["similar_topic"][0])
        tagged_row = ast.literal_eval(result["key_tag_sentences"][0].split(":", 3)[3])[0]
        self.assertTrue(tagged_row.startswith("D1:1-2:" + marker))
        self.assertIn('"speaker": "Maya"', tagged_row)
        self.assertEqual(result["current_date"], original["current_date"])
        self.assertEqual(result["question"], original["question"])
        self.assertEqual(payload, original)
        self.assertEqual(pickle.dumps(self.graph), graph_before)

    def test_tool_shapes_and_ambiguous_or_missing_metadata(self):
        self.graph.episode_events["D1:1-3"] = EpisodeEvent(
            "D1:1-3", "Maya:Left.", "D1:1", time=None, conv_time="2024-03-03")
        anchor = TimeAnchor(self.graph)
        rows = ["D1:2:Lee:Where?", "D8:1:Unknown"]
        result = json.loads(anchor.tool_output("query_event_context", json.dumps(rows)))
        self.assertTrue(result[0].startswith("D1:2:[graph metadata: "))
        self.assertTrue(result[0].endswith("Lee:Where?"))
        self.assertIn('"speaker": "Lee"', result[0])
        self.assertNotIn('"conversation_time"', result[0])
        self.assertNotIn('"event_time"', result[0])
        self.assertEqual(result[1], rows[1])
        for name in ("edges_by_tag", "query_personal_aspect", "query_topic_events"):
            self.assertIn('"speaker": "Maya"', anchor.tool_output(name, ["D1:1-2:Left."])[0])
        for name, output in (("query_event_keywords", '[{"key":"Travel"}]'),
                             ("query_conversation_time", "Conversation_time:D1:1-2:2024-02-02"),
                             ("edges_by_tag", {"error": "unavailable"}), ("query_topic_events", "[]")):
            self.assertEqual(anchor.tool_output(name, output), output)

    def test_invalid_and_fallback_event_dates_are_not_labeled_as_event_time(self):
        event = self.graph.episode_events["D1:1-2"]
        anchor = TimeAnchor(self.graph)
        for stamp in (None, "unknown", "2024-02-30", "2024-02-02"):
            with self.subTest(stamp=stamp):
                event.time = stamp
                row = anchor.row("D1:1-2:Maya:Yesterday I left.")
                self.assertNotIn('"event_time"', row)
                self.assertIn('"conversation_time": "2024-02-02"', row)
                self.assertIn('"speaker": "Maya"', row)

    def test_mocked_answer_loop_changes_only_evidence_and_adds_no_calls(self):
        tool_call = {"id": "context", "type": "function", "function": {
            "name": "query_event_context", "arguments": '{"event_id":"D1:1"}'}}
        payload = {"question": "When?", "key_sentences": ["D1:1-2:Maya:Yesterday I left."]}

        def run(annotate):
            llm = object.__new__(LLM)
            llm.trace = None
            requests = []
            replies = iter([{"role": "assistant", "content": "", "tool_calls": [tool_call]},
                            {"role": "assistant", "content": '{"mode":"answer","answer":"February 1",'
                                                               '"supports":["D1:1-2"]}'}])

            def complete(**request):
                requests.append(deepcopy(request))
                reply = next(replies)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(model_dump=lambda: reply))])

            llm.chat_with_tool = complete
            controller = MemoryController(self.graph, llm, dataset="locomo")
            execute = ToolBridge(controller).call
            initial = payload
            if annotate:
                anchor = TimeAnchor(self.graph)
                initial = anchor.initial(initial)
                execute = partial(execute, transform_output=anchor.tool_output)
            messages = [{"role": "system", "content": Prompts.ANSWER_SYSTEM_TOOL_PROMPT},
                        {"role": "user", "content": json.dumps(initial)}]
            answer = llm.chat_with_tools_once(first_messages=messages, tools=TOOLS, category=0,
                                              execute_tool=execute)
            return requests, answer

        baseline, answer = run(False)
        experiment, changed_answer = run(True)
        self.assertEqual(changed_answer, answer)
        self.assertEqual(len(experiment), len(baseline))
        self.assertEqual(len(experiment), 2)
        for before, after in zip(baseline, experiment):
            self.assertEqual({k: v for k, v in before.items() if k != "messages"},
                             {k: v for k, v in after.items() if k != "messages"})
            self.assertEqual(before["messages"][0], after["messages"][0])
        self.assertIn("graph metadata", experiment[0]["messages"][1]["content"])
        self.assertIn('"speaker": "Lee"', json.loads(experiment[1]["messages"][-1]["content"])[1])
        self.assertEqual(experiment[1]["messages"][-1]["tool_call_id"], "context")
