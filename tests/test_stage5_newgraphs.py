import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from benchmarks import phase5_newgraphs as rebuilt
from benchmarks import phase5
from benchmarks.mini import records
from benchmarks.phase5_graph_stream import BuildCallError, stream_object
from benchmarks.phase5_newgraphs_eval import _judge_cache
from benchmarks.stage4_judge import JudgeCache


class NewGraphBuildTests(unittest.TestCase):
    def test_stream_requires_complete_json_and_no_reasoning(self):
        def process(parts):
            events = [NS(usage=None, choices=[NS(delta=NS(content=content, reasoning_content=reason),
                                                 finish_reason=finish)]) for content, reason, finish in parts]
            create = Mock(return_value=nullcontext(events))
            obj = stream_object(NS(chat=NS(completions=NS(create=create))), "model", "test", "sys", "user")
            self.assertEqual(create.call_args.kwargs["reasoning_effort"], "none")
            self.assertTrue(create.call_args.kwargs["stream"])
            self.assertEqual(create.call_args.kwargs["response_format"], {"type": "json_object"})
            return obj

        self.assertEqual(process([('{"one":', None, None), ("1}", None, "stop")]), {"one": 1})
        self.assertEqual(process([('```json\n{"one":"brace } in a string"}\n```', None, "stop")]),
                         {"one": "brace } in a string"})
        with self.assertRaisesRegex(BuildCallError, "incomplete output"):
            process([('{"one":1}', None, "length")])
        with self.assertRaisesRegex(BuildCallError, "unexpectedly returned reasoning"):
            process([(None, "thinking", None)])
        with self.assertRaisesRegex(BuildCallError, "invalid JSON object"):
            process([("{", None, "stop")])
        with self.assertRaisesRegex(BuildCallError, "Extra data"):
            process([('{"one":1} {', None, "stop")])

    def test_fixed_inventory_and_isolation(self):
        if not (rebuilt.ROOT / "result" / rebuilt.PACK / "pack.json").is_file():
            self.skipTest("local pinned benchmark artifacts not present")
        work = rebuilt.NewWorkload()
        self.assertEqual(len(rebuilt.session_jobs(work)), 378)
        self.assertEqual(Counter(dataset for _, dataset, _ in work.sources.values()),
                         {"LM": 80, "locomo-plus": 60, "locomo": 1})
        for hid, (_, _, path) in work.sources.items():
            self.assertEqual(path.is_relative_to(work.root), hid != "conv-30")

    def test_first_failure_prevents_concurrent_fanout_and_freeze(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = NS(cache=root / "cache", preprocess=Mock(side_effect=RuntimeError("provider down")), graph=Mock())
            from benchmarks.mini import render
            from benchmarks.mini_data import fingerprint

            session = {"date": "2026-01-01", "turns": [{"id": "D1:1", "speaker": "user", "text": "Hello"}]}
            work = NS(root=root, runner=runner, meta={"chat": "m", "rewrite": "m", "embedding": "e"},
                      sources={"pilot": ([session], "LM", root / "graph.pkl")})
            jobs = {fingerprint(render(session)): (session, "LM")}
            with patch.object(rebuilt, "session_jobs", return_value=jobs), patch.object(rebuilt, "ThreadPoolExecutor") as pool:
                with self.assertRaisesRegex(RuntimeError, "provider down"):
                    rebuilt.build(work)
            pool.assert_not_called()
            runner.preprocess.assert_called_once()
            runner.graph.assert_not_called()
            self.assertFalse((root / "graph_inventory.json").exists())
            self.assertEqual(json.loads((root / "build_stream_json.json").read_text())["build_workers"], 48)

    def test_frozen_inventory_detects_changed_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "graph.pkl"
            path.write_bytes(b"local graph fixture")
            work = rebuilt.NewWorkload.__new__(rebuilt.NewWorkload)
            work.sources = {"case": ([], "LM", path)}
            with patch.object(rebuilt, "ROOT", root):
                work.frozen = work.inventory()
                self.assertTrue(work.graph_hash())
                path.write_bytes(b"other graph bytes!!")
                with self.assertRaisesRegex(ValueError, "bytes changed"):
                    work.graph_hash()


class SameGraphControlTests(unittest.TestCase):
    def test_same_answer_cache_preserves_original_and_reuses_local_retry(self):
        with TemporaryDirectory() as tmp:
            archive = Path(tmp)
            root = archive / "new"
            root.mkdir()
            original = JudgeCache(archive, "shared")
            original.put("q", "old", {"score": 1, "reason": "prior"}, "archive")
            work = NS(archive=archive, root=root)
            cache = _judge_cache(work, "shared", resume=False)
            self.assertEqual(cache.get("q", "old"), original.get("q", "old"))
            cache.put("q", "new", {"score": 0, "reason": "test"}, "new")
            self.assertIsNone(original.get("q", "new"))
            self.assertEqual(_judge_cache(work, "shared", resume=True).get("q", "new")["score"], 0)

    def test_control_policies_use_frozen_graph_and_disable_v5(self):
        case = dict(id="q", dataset="locomo", category=1, question="What?", query="What?", history="one")
        seen = {}

        def answer(_case, graph, _vector, *, trace, stage3, configure_llm):
            self.assertEqual(graph, "frozen")
            seen[trace.row["exp_mode"]] = (type(stage3).__name__, configure_llm is not None)
            trace.row["rounds"].append({})
            return "answer", []

        with TemporaryDirectory() as tmp, patch.object(phase5, "judge_subset", return_value={}) as judge:
            work = NS(root=Path(tmp), cases={"q": case}, meta={}, graph_hash=lambda: "exact-sha",
                      load=Mock(), graphs={"one": "frozen"}, vectors={"q": None},
                      runner=NS(cuehop=answer, encode=Mock()), prediction=lambda row: {"id": row["id"]},
                      old={"rag": {}})
            cache = NS(namespace="shared")
            for arm in phase5.HISTORICAL:
                phase5.live(work, cache, arm, ["q"], event_mode=arm, ranker=None, guard=False,
                            graph_hash="exact-sha", code="abc", control=arm)
                self.assertEqual(judge.call_args.args[-1], 32)
                self.assertEqual(records(work.root / arm / "traces.jsonl")["q"]["prediction"], "answer")
                manifest = json.loads((work.root / arm / "run.json").read_text())
                self.assertEqual(manifest["graph_snapshots"], "exact-sha")
                self.assertFalse(manifest["zero_new_stop"])
            self.assertEqual(seen, {"new_baseline": ("NoneType", False), "v3_ab": ("Stage3Policy", False),
                                    "v4_route1": ("Stage4Policy", True)})
