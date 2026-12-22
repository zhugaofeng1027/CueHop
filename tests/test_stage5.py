import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from agent.stage5 import IncrementalTools, MechanicalCalls, Stage5Policy, event_ids, keywords, rank_values
from benchmarks import phase5
from prompts.prompts import Prompts


def trace():
    return NS(row={"calls": [], "rounds": [], "interventions": []})


class Stage5PolicyTests(unittest.TestCase):
    def test_no_keyword_cap_and_mixed_ranking_ids(self):
        data = keywords(dict(keywords=[[f"key{i}", "a", "b", "c", "d"] for i in range(14)],
                             question_time="12-01, 12-09"))
        self.assertEqual((len(data["keywords"]), data["question_time"]), (14, "12-01, 12-09"))
        self.assertEqual(data["keywords"][0]["alternatives"], ["a", "b", "c", "d"])
        ids = event_ids(["plus:011: evidence", "Time:2026-12-12 D1:1-1: evidence", "note: not an ID"])
        self.assertEqual(rank_values([2, "plus:011", 2], ids), ["D1:1-1", "plus:011"])
        with self.assertRaises(ValueError):
            rank_values([3], ids)

    def test_compact_keyword_and_tag_budgets_and_truncation_fallback(self):
        audit = trace()
        old = {"keywords": [], "question_time": ""}
        llm = NS(chat_text=Mock(return_value=old))

        def complete(**req):
            audit.row["calls"].append(req)
            finish = "length" if req["max_tokens"] == 1536 else "stop"
            return NS(choices=[NS(finish_reason=finish, message=NS(content='{"strong":[1],"weak":["tag:2"]}'))])

        llm.chat_with_tool = complete
        MechanicalCalls(audit).install(llm)

        def call(prompt, user):
            return llm.chat_text(messages=[{"role": "system", "content": prompt}, {"role": "user", "content": user}])

        self.assertEqual(call(Prompts.QUESTION_KEY_SYSTEM_PROMPT, "question"), old)
        self.assertEqual(call(Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT, json.dumps({"tags": ["one", "tag:2"]})),
                         {"tag_scores": {"one": 1, "tag:2": 0.5}})
        self.assertEqual([c["max_tokens"] for c in audit.row["calls"]], [1536, 1536, 1024])
        self.assertEqual(audit.row["interventions"][0]["reason"], "length")
        self.assertTrue(all(c["extra_body"] == {"thinking": {"type": "disabled"}} for c in audit.row["calls"]))

    def test_round_boundary_and_new_body(self):
        audit = trace()
        graph = NS(episode_events={})
        tool = IncrementalTools(graph, audit, {"key_sentences": ["D1:1: initial"]}, dedup=True, early_stop=True)
        audit.row["rounds"].append({})
        self.assertEqual(tool("query_event_context", ["D1:1: initial"]), ["D1:1: initial"])
        self.assertTrue(tool.stop(1, []))
        audit.row["rounds"].append({})
        self.assertEqual(tool("query_event_context", ["D1:1: initial"]), ["[already shown: D1:1]"])
        tool("query_event_context", ["D1:2: fresh body"])
        self.assertFalse(tool.stop(2, []))

    def test_metadata_tool_with_new_info_does_not_trigger_early_stop(self):
        audit = trace()
        tool = IncrementalTools(NS(episode_events={}), audit, {"key_sentences": []}, dedup=True, early_stop=True)
        audit.row["rounds"].append({})
        tool("query_event_keywords", '[{"key": "new-key", "tags": ["a"]}]')
        self.assertFalse(tool.stop(1, []))
        audit.row["rounds"].append({})
        tool("query_event_keywords", '[{"key": "new-key", "tags": ["a"]}]')
        self.assertTrue(tool.stop(2, []))

    def test_index_note_and_temporal_event_hook_are_case_local(self):
        audit = trace()
        graph = NS(raw_text={"D1": {"D1:1": "Sam:I bought one coffee cup."}}, episode_events={})
        ranker = NS(select=Mock(return_value=(["D1:1"], ["selected"], None)))
        policy = Stage5Policy('How many "teacups" did I buy?', graph, None, audit, bge=ranker,
                              bge_question="Original question", zero_hit_guard_v2=True)
        rows = ["Time:2026-12-12 D1:1: a coffee cup"]
        self.assertEqual(policy.rank_temporal_evidence(rows), ["selected"])
        ranker.select.assert_called_once_with("Original question", ["D1:1"], rows, audit)
        payload, hooks = policy.prepare(NS(tool_bridge=NS(call=Mock())), {"question": "Q"})
        self.assertEqual(next(iter(payload)), "memory_index_check")
        self.assertIn("do NOT assume a count of 0", payload["memory_index_check"])
        self.assertTrue(hooks["stop_after_tools"](1, []))
        self.assertFalse(any(i["kind"] == "v4_session_balance" for i in audit.row["interventions"]))


class Stage5SequenceTests(unittest.TestCase):
    def exercise(self, *, first_score, second_score, allow_full=False):
        cases = {q: {"answer": "ref", "category": "1", "dataset": "locomo"} for q in
                 ["normal", *sorted(phase5.EXPECTED_TRIGGERS), "one_abs", "two_abs", "three_abs"]}
        selected = dict(smoke1=["normal"], cat1=["normal"], regressions=[], abs=[q for q in cases if q.endswith("_abs")])

        def stats(score, steps, n=1):
            return dict(correct=score, steps_per_question=steps, traced=n, scored=n,
                        tokens_per_question=100, latency_per_question=15, truncation_fallbacks=0,
                        zero_hit_ids=sorted(phase5.EXPECTED_TRIGGERS))

        def fake_live(_work, _cache, arm, ids, **_opts):
            if arm == "v5a_base" and not allow_full:
                self.fail("Full inference must remain gated")
            self.assertEqual(_opts["guard"], arm not in phase5.ARMS)
            if arm == "v5a_base":
                self.assertEqual(ids, list(cases))
            result = {q: dict(prediction="prediction", n_steps=1, total_tokens=100) for q in ids}
            scored = {q: {"cuehop": dict(score=second_score, reason="reason")} for q in ids}
            return result, scored

        state = dict(smoke1={"v3_ab": stats(29, 1.2), "v4_route1": stats(22, 2.9)}, gates={}, full={}, splits={})
        summaries = [stats(first_score, 1.4), stats(first_score, 1.4), stats(7 * second_score, 1, 7)]
        summaries.append(stats(len(cases), 1, len(cases)))
        old = {"v3_ab": {q: {"cuehop": {"score": 0}} for q in cases}}
        with TemporaryDirectory() as directory, patch.object(phase5, "live", side_effect=fake_live) as calls, \
                patch.object(phase5, "summarize", side_effect=summaries), patch.object(phase5, "full_gate", return_value={"pass": True}):
            work = NS(root=Path(directory), cases=cases, graph_hash=lambda: "original")
            code = phase5.sequence(work, NS(), selected, old, state, Mock(), object())
        return code, [call.args[2] for call in calls.call_args_list]

    def test_smoke1_failure_stops_sequence(self):
        self.assertEqual(self.exercise(first_score=27, second_score=1), (3, list(phase5.ARMS)))

    def test_smoke2_failure_stops_sequence(self):
        self.assertEqual(self.exercise(first_score=28, second_score=0), (4, [*phase5.ARMS, "v5a_abs_smoke"]))

    def test_both_gates_pass_before_fresh_full_run(self):
        self.assertEqual(self.exercise(first_score=28, second_score=1, allow_full=True),
                         (0, [*phase5.ARMS, "v5a_abs_smoke", "v5a_base"]))

    def test_missing_graphs_do_not_reach_inference(self):
        archives = {arm: {} for arm in phase5.HISTORICAL}
        with TemporaryDirectory() as directory, patch.object(phase5, "ROOT", Path(directory)), \
                patch.object(phase5, "historical", return_value=({}, {}, "ns", archives, archives)), \
                patch.object(phase5, "selection", return_value=dict(smoke1=[], cat1=[], abs=[], regressions=[])), \
                patch.object(phase5, "preflight_graphs", return_value=dict(expected=141, missing={"h": "missing.pkl"})), \
                patch.object(phase5, "summarize", return_value={}), patch.object(phase5, "render", return_value="report"), \
                patch.object(phase5, "checked_workload") as workload, patch.object(phase5, "sequence") as sequence:
            root = Path(directory) / "result" / phase5.PACK
            root.mkdir(parents=True)
            self.assertEqual(phase5.main(["preflight"]), 2)
            self.assertEqual(json.loads((root / "v5a_summary.json").read_text())["status"], "blocked_preflight")
            workload.assert_not_called()
            sequence.assert_not_called()
