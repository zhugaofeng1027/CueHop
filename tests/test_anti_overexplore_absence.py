import json
import unittest

from test_anti_overexplore import MODE, AntiOverexplore, AntiOverexploreTests, InferenceTrace, call, payload, session


class AbsenceGateTests(unittest.TestCase):
    def scenario(self, question, batches, seed=()):
        trace = InferenceTrace(dict(id="case", dataset="synthetic", category=2, question=question), MODE)
        policy = AntiOverexplore(sessions=[session("2023-01-01", *((f"D1:{i}", "I went hiking.")
                                                                  for i in range(1, 5)))], trace=trace)
        system = {"role": "system", "content": "Exact frozen prompt. "}
        messages = [system, {"role": "user", "content": json.dumps(dict(question=question, key_sentences=list(seed)))}]
        for number, (tool, content) in enumerate(batches, 1):
            messages, stop = AntiOverexploreTests.batch(policy, number, messages, (call(number, tool), content))
            self.assertEqual(messages[0], system)
            self.assertEqual("exploration_note" in payload(messages), stop)
            yield payload(messages), stop, trace.row["interventions"][-1]

    def test_missing_target_requires_consecutive_fresh_readable_distractors(self):
        runs = list(self.scenario("What is the name of my hamster?", [
            ("edges_by_tag", '["D1:1:Unrelated"]'),
            ("query_event_keywords", '[{"key":"hiking"}]'),
            ("edges_by_tag", '["D1:1:Duplicate"]'),
            ("query_topic_events", '[]'),
            ("edges_by_tag", '["D1:2:Unrelated"]'),
            ("query_event_context", '["D1:3:Unrelated"]'),
        ]))
        self.assertEqual([event["absence_stalled_rounds"] for _, _, event in runs], [1, 0, 0, 0, 1, 2])
        self.assertEqual([stop for _, stop, _ in runs], [False] * 5 + [True])
        data, _, event = runs[-1]
        self.assertFalse(event["target_seen"])
        self.assertEqual(event["reason"], "target_not_seen_after_unrelated_turns")
        self.assertEqual(data["exploration_note"], "Answer using the evidence collected so far. The search was not exhaustive.")

    def test_multihop_ambiguity_and_partial_attribute_evidence_do_not_stop(self):
        for question, seed, eligible, guard in (
            ("What is the name of my hamster?", ["D1:1:Its name is Peanut."], True, False),
            ("What is the name of the hamster that Jon adopted?", [], False, True),
            ("Which city have both Jean and John visited?", ["D1:1:Jean went there."], False, True),
            ("What is the name of my thing?", [], False, False),
        ):
            with self.subTest(question=question):
                for _, stop, event in self.scenario(question, [
                    ("edges_by_tag", '["D1:2:Unrelated"]'), ("edges_by_tag", '["D1:3:Unrelated"]'),
                ], seed):
                    self.assertFalse(stop)
                    self.assertEqual(event["absence_eligible"], eligible)
                    self.assertEqual(event["multihop_guard"], guard)

    def test_rewritten_target_mention_and_unreadable_results_interrupt_streak(self):
        runs = list(self.scenario("What is the name of my hamster?", [
            ("edges_by_tag", '["D1:1:Unrelated"]'),
            ("edges_by_tag", '["D1:9:Unknown turn"]'),
            ("edges_by_tag", '["D1:2:Unrelated"]'),
            ("edges_by_tag", '["D1:3-1:The hamsters slept."]'),
        ]))
        self.assertEqual([event["absence_stalled_rounds"] for _, _, event in runs], [1, 0, 1, 0])
        self.assertFalse(any(stop for _, stop, _ in runs))
        self.assertTrue(runs[-1][2]["target_seen"])
