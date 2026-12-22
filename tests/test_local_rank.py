"""Offline tests for the free local-cosine rerankers used by probe 2."""

import unittest

import numpy as np

from agent import local_rank
from memory.controller import MemoryController
from memory.system import EpisodeEvent, KeyNode, MemorySystem


TABLE = {"dance studio": [1.0, 0.0], "jobs": [0.0, 1.0], "money": [0.7, 0.7],
         "hobby": [0.9, 0.1], **{f"filler {n}": [0.1, 0.9] for n in range(15)}}


def fake_encode(texts, mode="context"):
    return np.vstack([np.array(TABLE.get(t, [0.0, 0.0]), dtype=np.float32) for t in texts])


def question():
    return np.array([1.0, 0.0], dtype=np.float32)


class ScoreTextsTest(unittest.TestCase):
    def setUp(self):
        local_rank.set_encoder(fake_encode)
        local_rank._vectors.clear()

    def tearDown(self):
        local_rank.set_encoder(None)
        local_rank._vectors.clear()

    def test_scores_by_cosine_and_caches(self):
        scores = local_rank.score_texts(question(), ["dance studio", "jobs", "money"])
        self.assertAlmostEqual(scores["dance studio"], 1.0, places=6)
        self.assertAlmostEqual(scores["jobs"], 0.0, places=6)
        self.assertAlmostEqual(scores["money"], 0.7 / (0.7 ** 2 + 0.7 ** 2) ** 0.5, places=6)
        calls = []

        def counting_encode(texts, mode="context"):
            calls.append(list(texts))
            return fake_encode(texts, mode)

        local_rank.set_encoder(counting_encode)
        local_rank.score_texts(question(), ["dance studio", "hobby"])
        self.assertEqual(calls, [["hobby"]])  # only the uncached text is re-encoded

    def test_unembeddable_text_scores_nothing(self):
        scores = local_rank.score_texts(question(), ["dance studio", "unknown"])
        self.assertEqual(scores, {"dance studio": 1.0})

    def test_no_encoder_or_reference_is_empty(self):
        local_rank.set_encoder(None)
        self.assertEqual(local_rank.score_texts(question(), ["jobs"]), {})
        self.assertEqual(local_rank.score_texts(None, ["jobs"]), {})


class LocalSelectionTest(unittest.TestCase):
    def setUp(self):
        local_rank.set_encoder(fake_encode)
        local_rank._vectors.clear()

    def tearDown(self):
        local_rank.set_encoder(None)
        local_rank._vectors.clear()

    def embs(self, rows):
        return [np.asarray(row, dtype=np.float32) for row in rows]

    def test_finegrained_ranks_by_cosine_with_id_tiebreak(self):
        # 25 candidates: the first 21 ids pair with aligned embeddings, the last 4 are orthogonal.
        embs = self.embs([[1.0, 0.0]] * 21 + [[0.0, 1.0]] * 4)
        ids = [f"D1:{n}" for n in (30, 10, 5, 22, 3, 18, 7, 1, 25, 12, 2, 20, 9, 15, 4,
                                    28, 11, 6, 24, 17, 13, 8, 21, 14, 19)]
        texts = [f"text-{i}" for i in ids]
        first = local_rank.select_finegrained(None, "q", question(), texts, ids, embs)
        again = local_rank.select_finegrained(None, "q", question(), texts, ids, embs)
        top_ids, top_embs, top_texts = first
        self.assertEqual((first[0], first[2]), (again[0], again[2]))  # deterministic across calls
        self.assertEqual(len(top_ids), 20)  # K2
        orthogonal = {"D1:8", "D1:21", "D1:14", "D1:19"}
        self.assertFalse(orthogonal & set(top_ids))  # zero-cosine candidates cannot enter
        self.assertEqual(top_ids[:3], ["D1:1", "D1:10", "D1:11"])  # ties by id, lexicographic

    def test_sort_contract_empty_below_k2(self):
        embs = self.embs([[1.0, 0.0]] * 5)
        ids = [f"D1:{n}" for n in range(5)]
        self.assertEqual(local_rank.select_finegrained_sort(
            None, "q", question(), [f"t{n}" for n in range(5)], ids, embs), ([], [], []))

    def test_patch_context_swaps_and_restores(self):
        from agent.agent import Agent
        from memory.controller import MemoryController

        saved = (Agent.select_finegrained_sentence, Agent.select_key_tag,
                 MemoryController.query_event_keywords_single)
        with local_rank.patched_rankers():
            self.assertIs(Agent.select_finegrained_sentence, local_rank.select_finegrained)
            self.assertIs(MemoryController.query_event_keywords_single,
                          local_rank.query_event_keywords_single)
        self.assertIs(Agent.select_finegrained_sentence, saved[0])
        self.assertIs(Agent.select_key_tag, saved[1])
        self.assertIs(MemoryController.query_event_keywords_single, saved[2])


class TagRerankTest(unittest.TestCase):
    def setUp(self):
        local_rank.set_encoder(fake_encode)
        local_rank._vectors.clear()

    def tearDown(self):
        local_rank.set_encoder(None)
        local_rank._vectors.clear()

    def graph(self):
        m = MemorySystem()
        m.episode_events["D1:1-1"] = EpisodeEvent("D1:1-1", "user:dance", "D1:1",
                                                  embedding=np.array([1.0, 0.0]))
        m.episode_events["D1:2-1"] = EpisodeEvent("D1:2-1", "user:jobs", "D1:2",
                                                  embedding=np.array([0.0, 1.0]))
        key = KeyNode("alice")
        key.add_tag("dance studio", "D1:1-1")
        for n in range(15):  # 16 tags total: above TAG_MAX (15)
            key.add_tag(f"filler {n}", "D1:2-1")
        m.keys["alice"] = key
        m.add_tag("dance studio", "D1:1-1", "alice")
        return m

    def test_select_key_tag_fetches_only_strong_tags(self):
        from agent.agent import Agent

        graph = self.graph()
        agent = Agent(None, graph, MemoryController(graph, None))
        agent.memory_controller.question_emb = question()
        candidates, sentence_ids, sentences = local_rank.select_key_tag(
            agent, "q", {"keywords": [{"id": "alice"}]}, [])
        entry = next(c for c in candidates if c["key"] == "alice")
        self.assertEqual(entry["tags"][0], "dance studio")  # cosine 1.0
        self.assertEqual(entry["tags"][1], "filler 0")  # ties among fillers break by name
        self.assertEqual(len(entry["tags"]), 10)  # TAG_LIMIT
        self.assertEqual([i[:4] for i in sentence_ids], ["D1:1"])  # only the strong tag fetched an event
        self.assertEqual(len(sentences), 1)
        self.assertIn("D1:1-1", sentences[0])

    def test_controller_tool_side_uses_event_embedding(self):
        controller = MemoryController(self.graph(), None)
        new, key_list = local_rank.query_event_keywords_single(controller, "D1:1-1", [])
        self.assertEqual(new[0]["key"], "alice")
        self.assertEqual(new[0]["tags"][0], "dance studio")  # scored against the event embedding
        self.assertEqual(key_list, ["alice"])

    def test_already_queried_keys_are_skipped(self):
        controller = MemoryController(self.graph(), None)
        controller.queried_keyword.append("alice")
        new, key_list = local_rank.query_event_keywords_single(controller, "D1:1-1", [])
        self.assertEqual(new, [])
        self.assertEqual(key_list, [])


if __name__ == "__main__":
    unittest.main()
