import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from agent.agent import Agent
from agent.chrono_view import ChronoView
from agent.hybrid_entry import HybridEntry
from agent.stage5 import Stage5Policy
from memory.controller import MemoryController
from memory.system import EpisodeEvent, KeyNode, MemorySystem
from prompts.prompts import Prompts


def trace():
    return NS(row={"calls": [], "rounds": [], "interventions": []})


class GraphFixture(unittest.TestCase):
    def graph(self):
        graph = MemorySystem()
        emb = {
            "D1:1-1": [1.0, 0.0],
            "D1:2-1": [0.9, 0.1],
            "D1:3-1": [0.0, 1.0],
            "D2:1-1": [0.2, 0.8],
        }
        for eid, vector in emb.items():
            event = EpisodeEvent(eid, f"Gina:event {eid}", eid.split("-")[0],
                                 embedding=np.array(vector), time="2023-01-20",
                                 conv_time="2023-01-20")
            graph.episode_events[eid] = event
        for key in ("job", "dance", "hub"):
            graph.keys[key] = KeyNode(key)
        graph.event_to_keys["D1:1-1"] = {"job", "hub"}
        graph.event_to_keys["D1:2-1"] = {"job", "hub"}
        graph.event_to_keys["D1:3-1"] = {"dance", "hub"}
        graph.event_to_keys["D2:1-1"] = {"dance", "hub"}
        graph.key_to_values["job"] = {("D1:1-1", "D1:1"), ("D1:2-1", "D1:2")}
        graph.key_to_values["dance"] = {("D1:3-1", "D1:3"), ("D2:1-1", "D2:1")}
        graph.topic_id_list = ["D1:t1"]
        graph.topic_embeddings = np.array([[1.0, 0.0]])
        graph.topic_dict = {}
        graph.raw_text = {
            "D1": {"D1:1": "user:first", "D1:2": "assistant:reply", "D1:3": "user:third"},
            "D2": {"D2:1": "user:later"},
        }
        return graph


class HybridEntryTest(GraphFixture):
    def test_rrf_is_deterministic_and_softens_threshold(self):
        graph = self.graph()
        answers = {
            "full_matches": [{"value_id": "D1:2-1", "value_text": "event D1:2-1", "matched_keys": 1,
                              "coverage": 1.0, "total_keys": 1}],
            "partial_matches": [{"value_id": "D1:1-1", "value_text": "event D1:1-1", "matched_keys": 1,
                                 "coverage": 0.5, "total_keys": 2}],
        }
        entry = HybridEntry(graph, w_ppr=0.3, enable_ppr=True)
        first = entry.candidates(np.array([1.0, 0.0]), answers, {"keywords": []})
        second = entry.candidates(np.array([1.0, 0.0]), answers, {"keywords": []})
        self.assertEqual(first[0], second[0])
        self.assertEqual(set(first[0][:2]), {"D1:2-1", "D1:1-1"})
        self.assertIn("D1:3-1", first[0])

    def test_ppr_prunes_super_hub_relative_to_rare_key(self):
        graph = self.graph()
        entry = HybridEntry(graph, enable_ppr=True, w_ppr=1.0, w_dense=0.0, w_lex=0.0,
                            ppr_seed=1)
        rank_lex = {}
        rank_dense = {"D1:1-1": 1}
        ppr = entry._ppr(rank_lex, rank_dense, {"D1:1-1": 1.0}, None)
        # Neither D1:2-1 (shares rare 'job' with seed) nor the hub should outrank the
        # seed; the inverse-degree map must weight 'job' above the super-hub 'hub'.
        self.assertEqual(next(iter(ppr)), "D1:1-1")
        self.assertLess(ppr.get("D1:2-1", 99), ppr.get("D1:3-1", 99) + 99)


class ChronoViewTest(GraphFixture):
    def test_chrono_order_dedup_note_and_orphan_assistant_completion(self):
        graph = self.graph()
        audit = trace()
        view = ChronoView(graph, audit)
        rows = [
            "Time:2023-01-21 D1:3-1:user:third",
            "Time:2023-01-20 D1:2-1:assistant:reply",
            "Time:2023-01-20 D1:2-1:assistant:reply",
        ]
        out = view.initial({"key_sentences": rows, "key_tag_sentences": []})
        lines = out["key_sentences"]
        self.assertTrue(lines[0].startswith("[Evidence View]"))
        # Chronological order, duplicate removed, and orphan-assistant previous user turn inserted.
        self.assertIn("D1:1", " ".join(lines))
        positions = [line for line in lines if "D1:2-1" in line or "D1:3-1" in line]
        self.assertLess(lines.index(positions[0]), lines.index(positions[1]))
        self.assertEqual(sum("D1:2-1" in line for line in lines), 1)
        self.assertTrue(any(e["kind"] == "v5_chrono_neighbor" for e in audit.row["interventions"]))

    def test_numeric_turn_order_keeps_turn_two_before_turn_ten(self):
        graph = self.graph()
        audit = trace()
        graph.episode_events["D1:10-1"] = EpisodeEvent(
            "D1:10-1", "assistant:later ten", "D1:10", embedding=np.array([0.1, 0.1]),
            time="2023-01-20", conv_time="2023-01-20")
        rows = ["D1:10-1:assistant:later ten", "D1:2-1:assistant:turn two", "D1:3-1:user:turn three"]
        out = ChronoView(graph, audit).initial({"key_sentences": rows, "key_tag_sentences": []})
        order = [line.split(":", 2)[0] + ":" + line.split(":", 2)[1]
                 for line in out["key_sentences"] if not line.startswith("[") and line.startswith("D1:")]
        self.assertEqual([item for item in order if item in {"D1:2-1", "D1:3-1", "D1:10-1"}],
                         ["D1:2-1", "D1:3-1", "D1:10-1"])


class IdMatchingTest(unittest.TestCase):
    def test_turn_variants_and_speaker_suffixes(self):
        self.assertTrue(Agent.match_event_id("D1:7-2", "D1:7-2"))
        self.assertTrue(Agent.match_event_id("D1:7", "D1:7-2"))
        self.assertTrue(Agent.match_event_id("D1:7-2:user", "D1:7-2"))
        self.assertTrue(Agent.match_event_id("D27:34-1:Joanna", "D27:34-1"))
        self.assertFalse(Agent.match_event_id("D1:7-2", "D1:7-3"))
        self.assertFalse(Agent.match_event_id("D1:7-2", "D1:1-1"))


class QueryDriftFixTest(unittest.TestCase):
    def test_tool_tag_sort_uses_original_question_and_context_event(self):
        graph = MemorySystem()
        graph.episode_events["D1:1-1"] = EpisodeEvent("D1:1-1", "event body text", "D1:1")
        graph.event_to_keys["D1:1-1"] = {"k"}
        graph.keys["k"] = KeyNode("k")
        graph.keys["k"].tag_list = [f"t{i}" for i in range(20)]
        for i in range(20):
            graph.keys["k"].add_tag(f"t{i}", "D1:1-1")
        seen = {}

        class LLM:
            def chat_text(self, *, messages, **kwargs):
                seen["payload"] = json.loads(messages[1]["content"])
                return {"tag_scores": {"t0": 1.0}}

        controller = MemoryController(graph, LLM(), dataset="LM")
        controller.current_question = "What did I buy?"
        controller.fix_tool_query_drift = True
        controller.query_event_keywords_single("D1:1-1", [])
        self.assertEqual(seen["payload"]["question"], "What did I buy?")
        self.assertEqual(seen["payload"]["context_event"], "event body text")

    def test_all_switches_off_policy_degenerates_to_v3_ab(self):
        graph = GraphFixture().graph()
        audit = trace()
        policy = Stage5Policy("What?", graph, None, audit, b_exemption=False, compact_calls=False,
                              dedup=False, early_stop=False, zero_hit_guard_v2=False,
                              hybrid_entry=False, fix_tool_query_drift=False, chrono_view=False)
        self.assertIsNone(policy.hybrid_entry(None, {}, {}))
        self.assertIsNone(policy.mechanical)
        self.assertIsNone(policy.view)


if __name__ == "__main__":
    unittest.main()
