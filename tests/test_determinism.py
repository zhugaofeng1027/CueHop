"""Hash-seed independence and stable tie-order for graph-retrieval candidates."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from memory.controller import MemoryController
from memory.system import EpisodeEvent, KeyNode, MemorySystem
from common.utils import topk_answers_by_similarity

ROOT = Path(__file__).resolve().parents[1]

# Same snippet for every seed: builds a graph where candidate order used to depend
# on hash-randomized set iteration, then prints the orders as JSON.
CROSS_SEED_SNIPPET = """
import json
from memory.system import MemorySystem, EpisodeEvent, KeyNode
from memory.controller import MemoryController
from common.utils import topk_answers_by_similarity
import numpy as np

m = MemorySystem()
for eid, text in (("D1:1-1", "a"), ("D1:2-1", "b"), ("D1:3-1", "c")):
    m.episode_events[eid] = EpisodeEvent(eid, "user:" + text, eid.split("-")[0])
for kid in ("alice", "bob"):
    m.keys[kid] = KeyNode(kid)
m.key_to_values["alice"] = {("D1:1-1", "D1:1"), ("D1:2-1", "D1:2"), ("D1:3-1", "D1:3")}
m.key_to_values["bob"] = {("D1:2-1", "D1:2")}
m.event_to_keys["D1:1-1"] = {"zeta", "alice"}
m.event_to_keys["D1:2-1"] = {"alice", "bob", "beta"}
m.event_to_keys["D1:3-1"] = {"alice", "alpha"}
c = MemoryController(m, None)
r = c.evaluate_relations_over_graph([{"id": "alice", "alternatives": []}, {"id": "bob", "alternatives": []}])
kw = json.loads(c.query_event_keywords("D1:2"))
ids, _, _, _ = topk_answers_by_similarity(np.array([1.0, 0.0]), np.ones((3, 2)),
    ["D1:2", "D1:1", "D3:1"], k=2, answer_texts=["x", "y", "z"])
print(json.dumps([[x["value_id"] for x in r["partial_matches"]], [k["key"] for k in kw], ids]))
"""


class DeterminismTest(unittest.TestCase):
    def graph(self):
        m = MemorySystem()
        for eid, text in (("D1:1-1", "a"), ("D1:2-1", "b"), ("D1:3-1", "c")):
            m.episode_events[eid] = EpisodeEvent(eid, "user:" + text, eid.split("-")[0])
        for kid in ("alice", "bob"):
            m.keys[kid] = KeyNode(kid)
        m.key_to_values["alice"] = {("D1:1-1", "D1:1"), ("D1:2-1", "D1:2"), ("D1:3-1", "D1:3")}
        m.key_to_values["bob"] = {("D1:2-1", "D1:2")}
        m.event_to_keys["D1:1-1"] = {"zeta", "alice"}
        m.event_to_keys["D1:2-1"] = {"alice", "bob", "beta"}
        m.event_to_keys["D1:3-1"] = {"alice", "alpha"}
        return m

    def controller(self):
        return MemoryController(self.graph(), None)

    def test_cross_seed_outputs_are_identical(self):
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        outputs = set()
        for seed in ("0", "1", "2"):
            result = subprocess.run([sys.executable, "-c", CROSS_SEED_SNIPPET], capture_output=True,
                                    text=True, cwd=ROOT, env={**env, "PYTHONHASHSEED": seed}, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr[-500:])
            outputs.add(result.stdout.strip())
        self.assertEqual(len(outputs), 1, f"outputs differ across hash seeds: {sorted(outputs)}")
        order, keywords, ids = json.loads(outputs.pop())
        self.assertEqual(order, ["D1:1-1", "D1:3-1"])  # full match D1:2-1 removed; ties by value_id
        self.assertEqual(keywords, ["alice", "beta", "bob"])
        self.assertEqual(ids, ["D1:1", "D1:2"])

    def test_tied_candidates_order_by_value_id(self):
        result = self.controller().evaluate_relations_over_graph(
            [{"id": "alice", "alternatives": []}, {"id": "bob", "alternatives": []}])
        self.assertEqual([x["value_id"] for x in result["full_matches"]], ["D1:2-1"])
        self.assertEqual([x["value_id"] for x in result["partial_matches"]], ["D1:1-1", "D1:3-1"])

    def test_topk_tie_breaks_by_id(self):
        ids, scores, _, _ = topk_answers_by_similarity(np.array([1.0, 0.0]), np.ones((4, 2)),
                                                       ["D1:3", "D1:1", "D1:2", "D2:1"], k=3,
                                                       answer_texts=["a", "b", "c", "d"])
        self.assertEqual(ids, ["D1:1", "D1:2", "D1:3"])
        self.assertEqual(scores, [1.0, 1.0, 1.0])

    def test_topk_prefers_higher_score_within_prefix(self):
        embs = np.array([[1.0, 0.0], [0.6, 0.0], [0.4, 0.0]])  # D1:1-7, D1:1-3, D1:2-1
        ids, scores, _, _ = topk_answers_by_similarity(np.array([1.0, 0.0]), embs,
                                                       ["D1:1-7", "D1:1-3", "D1:2-1"], k=2)
        self.assertEqual(ids, ["D1:1-7", "D1:2-1"])
        self.assertEqual(scores, [1.0, 0.4])

    def test_already_queried_key_does_not_skip_the_next_candidate(self):
        controller = self.controller()
        controller.queried_keyword.append("alice")  # hash order would put it first
        new, key_list = controller.query_event_keywords_single("D1:2-1", [])
        self.assertEqual([k["key"] for k in new], ["beta", "bob"])
        self.assertEqual(key_list, ["beta", "bob"])
        self.assertIn("alice", controller.queried_keyword)


if __name__ == "__main__":
    unittest.main()
