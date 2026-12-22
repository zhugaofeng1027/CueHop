import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from agent.completeness import followup, should_followup


def completion(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class CompletenessTest(unittest.TestCase):
    def setUp(self):
        self.question = "How many projects did I complete so far?"
        self.sessions = [{"date": f"2026-12-0{i}", "turns": []} for i in range(1, 6)]
        self.graph = SimpleNamespace(embeddings={}, raw_text={}, episode_events={})
        self.initial = {
            "key_sentences": ["D1:1-1:First project. The speaker mentioned D5:8 in passing."],
            "similar_sentence": ["Time:2026-12-01 D1:8-1:A second initial turn."],
            "key_tag_sentences": ["key:projects,tag:completion:['D1:9-1:Another initial turn.']"],
            "similar_topic": ["D1:t2:Project updates"],
            "retrieved": [{"id": "D1:10", "text": "Fourth initial turn."}],
            "current_date": "2026-12-06",
            "reference": "NOT IN THE DIAGNOSTIC",
        }
        self.tools = [str(["D2:2-1:Graph episode from a tool."]),
                      json.dumps(["D2:3:An original turn."]),
                      str(["D2:5:A persona fact."]),
                      "Conversation_time:D2:7-1:2026-12-02"]
        self.candidate = {"mode": "answer", "answer": "Two projects", "supports": ["D5:8"]}
        self.messages = [
            {"role": "system", "content": "not part of the evidence"},
            {"role": "user", "content": json.dumps(self.initial)},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "D5:8"}]},
            *[{"role": "tool", "content": content} for content in self.tools],
            {"role": "assistant", "content": json.dumps(self.candidate)},
        ]
        self.llm = Mock()
        self.llm.chat_with_tool.return_value = completion(json.dumps({
            "missing_angle": "More project completions", "queries": ["project completed"],
        }))
        self.encode = Mock(return_value=[[2, 0]])

    def add(self, event_id, score, origin=None, *, text=None):
        origin = origin or event_id.split("-")[0]
        self.graph.embeddings[event_id] = [score, (1 - score**2)**0.5]
        self.graph.episode_events[event_id] = SimpleNamespace(origin=origin, text="Rewritten, not original")
        for origin_id in origin.split(", "):
            self.graph.raw_text.setdefault(origin_id.split(":")[0], {})[origin_id] = text or f"User:raw {origin_id}"

    def run_followup(self, *, category="multi-session", dataset="LM"):
        return followup(self.llm, self.question, category, dataset, self.graph,
                        self.sessions, self.encode, self.messages)

    def test_local_gate_and_plus_exclusion(self):
        for question, category, dataset in [
            ("What did I do?", "1", "locomo"), ("What did I do?", 2, "locomo"),
            ("What did I do?", "knowledge-update", "longmemeval"),
            ("What did I do?", "temporal-reasoning", "longmemeval-s"),
            ("Which team did she join?", "multi-session", "LM"),
            ("Can you remind me when I bought it?", "single-session-user", "LM"),
            ("What progress did I make on the novel?", 4, "locomo"),
            ("How many projects are there?", 4, "locomo"),
        ]:
            with self.subTest(question=question, category=category, dataset=dataset):
                self.assertTrue(should_followup(question, category, dataset))
        self.assertFalse(should_followup("What is the name of my hamster?", "single-session-user", "LM"))
        self.assertFalse(should_followup(self.question, 5, "locomo"))
        self.add("D4:1-1", 0.9)
        for dataset in ("locomo-plus", "LoCoMo+", "Plus"):
            self.assertEqual(self.run_followup(dataset=dataset), [])
        self.llm.chat_with_tool.assert_not_called()
        self.encode.assert_not_called()

    def test_packs_full_evidence_and_deduplicates_by_origin(self):
        self.tools.append(str(["D2:4-1:One episode from two turns."]))
        self.messages.insert(-1, {"role": "tool", "content": self.tools[-1]})
        self.add("D2:4-1", 1, origin="D2:4, D2:6")
        for event_id in ("D1:1-2", "D1:8-2", "D1:9-2", "D1:10-2", "D2:3-1", "D2:5-1", "D2:6-1", "D2:7-2"):
            self.add(event_id, 1)
        self.add("D2:2-1", 1, origin="D4:1")
        self.add("D4:1-2", 1)
        self.add("D5:8-1", 0.90, text="User:Full original dialogue, with\nits second line.")
        self.add("D5:8-2", 0.89, text=self.graph.raw_text["D5"]["D5:8"])
        snapshot = deepcopy(self.messages)

        self.assertEqual(self.run_followup(), [{
            "id": "D5:8", "session_id": "D5", "session_date": "2026-12-05",
            "text": "User:Full original dialogue, with\nits second line.",
        }])
        self.assertEqual(self.messages, snapshot)
        self.llm.chat_with_tool.assert_called_once()
        request = self.llm.chat_with_tool.call_args.kwargs
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertEqual(request["max_retries"], 1)
        self.assertFalse(request["use_tool"])
        payload = json.loads(request["messages"][1]["content"])
        self.assertEqual(payload, {
            "question": self.question, "current_date": self.initial["current_date"],
            "candidate_answer": "Two projects", "tool_evidence": self.tools,
            "initial_evidence": [{k: v for k, v in self.initial.items() if k not in {"current_date", "reference"}}],
        })
        self.encode.assert_called_once_with(["project completed"], mode="query")

    def test_prefers_new_sessions_when_close_but_not_over_relevance(self):
        self.add("D1:12-1", 0.90)
        self.add("D1:13-1", 0.86)
        self.add("D3:1-1", 0.88)
        self.add("D4:1-1", 0.68)
        self.add("D5:1-1", 0.15)
        self.assertEqual([e["id"] for e in self.run_followup()], ["D3:1", "D1:12", "D1:13"])

    def test_bounds_queries_and_results_in_one_batch(self):
        for i in range(11, 20):
            self.add(f"D1:{i}-1", 1)
        for i in range(1, 10):
            self.add(f"D3:{i}-1", 0)
        self.llm.chat_with_tool.return_value = completion(json.dumps({
            "missing_angle": "a gap", "queries": [" first \n query ", "second", "ignored"],
        }))
        self.encode.return_value = [[2, 0], [0, 3]]
        result = self.run_followup()
        self.assertEqual([e["session_id"] for e in result], ["D1", "D3"] * 3)
        self.assertEqual(len({e["id"] for e in result}), 6)
        self.llm.chat_with_tool.assert_called_once()
        self.encode.assert_called_once_with(["first query", "second"], mode="query")

    def test_no_candidate_or_eligible_index_does_not_spend_calls(self):
        self.add("D1:1-2", 1)
        self.assertEqual(self.run_followup(), [])
        self.add("D3:1-1", 0.9)
        self.messages.pop()
        self.assertEqual(self.run_followup(), [])
        self.llm.chat_with_tool.assert_not_called()
        self.encode.assert_not_called()

    def test_no_gap_invalid_diagnostic_and_request_failure_are_noops(self):
        self.add("D3:1-1", 0.9)
        for output in ('{"missing_angle":null,"queries":[]}', 'invalid JSON',
                       '{"missing_angle":"gap","queries":[null, 10]}'):
            with self.subTest(output=output):
                self.llm.chat_with_tool.reset_mock()
                self.llm.chat_with_tool.return_value = completion(output)
                self.assertEqual(self.run_followup(), [])
                self.llm.chat_with_tool.assert_called_once()
        self.llm.chat_with_tool.side_effect = RuntimeError("unavailable")
        self.assertEqual(self.run_followup(), [])
        self.encode.assert_not_called()

    def test_low_relevance_and_invalid_query_vectors_return_empty(self):
        self.add("D3:1-1", 0.1)
        self.assertEqual(self.run_followup(), [])
        for vector in ([[float("nan"), 0]], [[0, 0]], [[1, 2, 3]], [[1, 0], [1, 0]]):
            with self.subTest(vector=vector):
                self.encode.return_value = vector
                self.assertEqual(self.run_followup(), [])


if __name__ == "__main__":
    unittest.main()
