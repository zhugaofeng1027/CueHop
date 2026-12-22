import json
import math
import unittest
from types import SimpleNamespace

from agent.anti_hub import baseline_entries_from_payload, retrieve_anti_hub
from memory.system import EpisodeEvent, MemorySystem


class OneShotLLM:
    def __init__(self, content='{"queries":["prior trip plans","longstanding dietary preferences"]}'):
        self.content = content
        self.calls = []
        self.client = self
        self.sdk_options = []

    def with_options(self, **kwargs):
        self.sdk_options.append(kwargs)
        return self

    def chat_with_tool(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def add(graph, event_id, vector, *keys, origin=None):
    origin = origin or event_id.split("-")[0]
    event = EpisodeEvent(event_id, f"user: evidence {event_id}", origin, vector, time="10 May 2023")
    graph.episode_events[event_id] = event
    for key in (*keys, "user"):
        graph.key_to_values[key].add((event_id, origin))
        graph.add_tag("tag", event_id, key)
    return event_id


def hits(*ids):
    return {"full_matches": [{"value_id": i, "value_text": f"explicit {i}"} for i in ids]}


class AntiHubTests(unittest.TestCase):
    def test_strong_graph_hit_keeps_baseline_and_penalizes_hub(self):
        graph = MemorySystem()
        direct = add(graph, "D1:1-1", [10, 0], "hub")
        duplicate = add(graph, "D1:1-2", [0.99, 0.1], "hub")
        hub = add(graph, "D1:2-1", [0.96, 0.28], "hub")
        rare = add(graph, "D1:3-1", [0.85, 0.53], "rare")
        # One edge spans two origins; repeated rewrites don't increase degree.
        add(graph, "D1:4-1", [0, 1], "hub", origin="D1:4, D1:5")
        add(graph, "D1:5-1", [0, 1], "hub", origin="D1:4")
        weak_partial = add(graph, "D1:6-1", [0, 1], "other")
        matches = hits(rare, duplicate, hub, direct)
        matches["partial_matches"] = [{"value_id": weak_partial, "matched_keys": 1}]
        opts = dict(k=2, llm=None)
        result = retrieve_anti_hub(graph, "Where was the trip?", [1, 0], matches, **opts)
        self.assertEqual(result.event_ids, [direct, rare])
        self.assertEqual(result.texts[0], f"{direct}:explicit {direct}")
        rows = result.metadata["selected"]
        self.assertEqual([row["channel"] for row in rows], ["direct", "penalized"])
        self.assertEqual([row["distinct_turn_degree"] for row in rows], [4, 1])
        self.assertAlmostEqual(rows[1]["score"], rows[1]["cosine"] / math.log(math.e + 0.5))
        self.assertEqual(result.metadata["angle_llm_calls"], 0)
        self.assertFalse(result.metadata["extra_retrieval"])
        self.assertEqual(result.metadata["direct_candidate_count"], 4)
        np_result = retrieve_anti_hub(graph, "Where was the trip?", [1, 0], matches, alpha=0, **opts)
        self.assertEqual(np_result.event_ids, [direct, hub])
        # The rare event can still win the penalized slot without a graph hit.
        matches["full_matches"] = hits(duplicate, hub, direct)["full_matches"]
        outside = retrieve_anti_hub(graph, "Where was the trip?", [1, 0], matches, **opts)
        self.assertEqual(outside.event_ids, [direct, rare])
        self.assertTrue(outside.metadata["extra_retrieval"])

    def test_empty_graph_matches_use_one_call_and_saved_vectors(self):
        graph = MemorySystem()
        angle_one = add(graph, "D1:1-1", [0, 1, 0])
        angle_two = add(graph, "D1:2-1", [0, 0, 1])
        duplicate = add(graph, "D1:3-1", [0, 0, 1], origin="D1:1, D1:2")
        add(graph, "D1:4-1", [-1, -1, -1])
        llm = OneShotLLM()
        embedded = []

        def encode(queries):
            embedded.append(queries)
            return [[0, 1, 0], [0, 0, 1]]

        question = "Where was the trip?"
        result = retrieve_anti_hub(graph, question, [1, 0, 0], hits(), k=4, llm=llm,
                                   model="test", embed_queries=encode)
        self.assertEqual(result.event_ids, [angle_one, angle_two])
        self.assertNotIn(duplicate, result.event_ids)
        self.assertEqual(result.metadata["triggers"], ["no_direct_candidates"])
        self.assertTrue(result.metadata["extra_retrieval"])
        self.assertEqual([i["source"] for i in result.metadata["selected"]], ["angle_1", "angle_2"])
        self.assertEqual(embedded, [result.metadata["angle_queries"]])
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0]["max_retries"], 1)
        self.assertEqual(llm.sdk_options, [{"max_retries": 0}])
        self.assertFalse(llm.calls[0]["use_tool"])
        self.assertEqual(json.loads(llm.calls[0]["messages"][1]["content"]), {"input": question})
        json.dumps(result.metadata, allow_nan=False)

    def test_intents_override_strong_graph_hit(self):
        graph = MemorySystem()
        a = add(graph, "D1:1-1", [1, 0])
        candidate = add(graph, "D1:3-1", [0, 1])
        for question, intent in (("Continue this dialogue naturally as A.", "continuation"),
                                 ("Did she cancel the plan?", "implicit"),
                                 ("Tell me about their hobbies.", "broad")):
            with self.subTest(intent=intent):
                llm = OneShotLLM()
                result = retrieve_anti_hub(graph, question, [1, 0], hits(a), k=2, llm=llm,
                                           embed_queries=lambda _: [[0, 1], [-1, 0]])
                self.assertEqual(result.metadata["triggers"], [intent])
                self.assertEqual(result.event_ids, [a, candidate])
                self.assertEqual(len(llm.calls), 1)

    def test_malformed_angles_do_not_retry_or_drop_direct_evidence(self):
        graph = MemorySystem()
        a = add(graph, "D1:1-1", [0, 1])
        fallback = add(graph, "D1:2-1", [1, 0])
        llm = OneShotLLM('{"queries":["past travel", "travel past"]}')
        result = retrieve_anti_hub(graph, "Where was the trip?", [1, 0], hits(a), k=2, llm=llm,
                                   embed_queries=lambda _: self.fail("must not embed invalid angles"))
        self.assertEqual(result.event_ids, [a, fallback])
        self.assertEqual(result.metadata["triggers"], ["low_direct_relevance"])
        self.assertEqual(result.metadata["angle_error"], "ValueError")
        self.assertEqual(len(llm.calls), 1)

    def test_final_temporal_payload_keeps_format_and_scope(self):
        graph = MemorySystem()
        a = add(graph, "D1:1-1", [0.8, 0.6])
        b = add(graph, "D1:2-1", [1, 0])
        outside = add(graph, "D2:3-1", [1, 0])
        original = f"Time:1 May 2023 {a}:original formatting"
        payload = {"similar_sentence": [original], "keys_candidates": ["keep this"]}
        field, entries = baseline_entries_from_payload(payload)
        result = retrieve_anti_hub(graph, "When was the trip?", [1, 0], k=2, llm=None,
                                   baseline_entries=entries, eligible_ids=[a, b])
        self.assertEqual(field, "similar_sentence")
        self.assertEqual(result.event_ids, [a, b])
        self.assertEqual(result.texts, [original, f"Time:10 May 2023 {b}:user: evidence {b}"])
        self.assertNotIn(outside, result.event_ids)
        self.assertEqual(payload, {"similar_sentence": [original], "keys_candidates": ["keep this"]})

    def test_empty_scope_and_zero_budget_do_not_call_llm(self):
        graph = MemorySystem()
        llm = OneShotLLM()
        result = retrieve_anti_hub(graph, "Continue this dialogue.", None, k=2, llm=llm)
        self.assertEqual(result.event_ids, [])
        add(graph, "D1:1-1", [1, 0])
        result = retrieve_anti_hub(graph, "Continue this dialogue.", None, k=0, llm=llm)
        self.assertEqual(result.event_ids, [])
        self.assertEqual(llm.calls, [])


if __name__ == "__main__":
    unittest.main()
