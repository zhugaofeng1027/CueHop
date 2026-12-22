import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from benchmarks.eval_diff import COST_RUN, METRICS, RACE_MODES, compare_run, main
from benchmarks.mini_data import PACK


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def score(qid, value, hit):
    return dict(id=qid, cuehop=dict(score=value, reason=f"judge: {value}", evidence_hit=hit),
                rag=dict(score=1 - value, reason="unused", evidence_hit=None))


def prediction(qid):
    return dict(id=qid, prediction=f"Answer for {qid}\nsecond line", support=["D1:1"])


def trace(qid, value, **overrides):
    return {"id": qid, **dict.fromkeys(METRICS, value), **overrides}


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class CompareRunTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.baseline, self.output = self.root / "baseline", self.root / "experiment"
        self.baseline.mkdir()
        self.output.mkdir()
        self.cases = [dict(id=qid, dataset=dataset, category=category) for qid, dataset, category in (
            ("a", "locomo", 1), ("b", "locomo", 2), ("c", "locomo-plus", "state"),
            ("d", "longmemeval", "temporal-reasoning"),
        )]
        write_jsonl(self.baseline / "scores.jsonl", [score("a", 0, False), score("b", 1, True),
                                                    score("c", 0, None), score("d", 0, True)])
        write_jsonl(self.output / "scores.jsonl", [score("d", 1, True), score("c", 0, None),
                                                  score("b", 0, False), score("a", 1, True)])
        predictions = [prediction(case["id"]) for case in self.cases]
        write_jsonl(self.baseline / "cuehop.jsonl", predictions)
        write_jsonl(self.output / "predictions.jsonl", reversed(predictions))
        self.traces = [trace("d", 7), trace("a", 1), trace("c", 5), trace("b", 3, prompt_tokens=None)]
        write_jsonl(self.output / "traces.jsonl", self.traces)

    def test_join_and_outcomes_without_baseline_traces(self):
        before = {p.name: p.read_bytes() for p in self.baseline.iterdir()}
        summary = compare_run(iter(self.cases), self.baseline, self.output)
        self.assertEqual(summary, json.loads((self.output / "summary.json").read_text()))
        self.assertEqual([summary["overall"][key] for key in ("n", "fixed", "regressed", "net")], [4, 2, 1, 1])
        self.assertEqual(summary["by_dataset"]["locomo"]["net"], 0)
        self.assertEqual(summary["by_category"]["locomo"]["1"]["fixed"], 1)
        transitions = summary["overall"]["evidence_hit_transitions"]
        self.assertEqual([transitions[key] for key in ("miss->hit", "hit->miss", "unannotated->unannotated")],
                         [1, 1, 1])
        cost = summary["cost"]
        self.assertEqual(cost["experiment"]["metrics"]["n_steps"], {"avg": 4, "n": 4})
        self.assertEqual(cost["experiment"]["metrics"]["prompt_tokens"], {"avg": 13 / 3, "n": 3})
        self.assertIsNone(cost["baseline"]["source"])
        self.assertIsNone(cost["comparable"]["metrics"]["latency_ms"]["delta"])
        self.assertEqual(cost["comparable"]["ids"], [])
        diff = read_tsv(self.output / "diff_vs_baseline.tsv")
        self.assertEqual([row["id"] for row in diff], list("abcd"))
        self.assertEqual(diff[0]["baseline_prediction"], prediction("a")["prediction"])
        self.assertEqual(diff[0]["experiment_reason"], "judge: 1")
        self.assertEqual(diff[0]["experiment_n_steps"], "1")
        self.assertEqual(diff[0]["baseline_n_steps"], "")
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.baseline.iterdir()})

    def test_cost_rerun_uses_matched_cases_and_does_not_rescore(self):
        rerun = self.root / "instrumented"
        rerun.mkdir()
        a = trace("a", 9, latency_sec=0.5)
        del a["latency_ms"]
        write_jsonl(rerun / "traces.jsonl", [trace("b", 11), a])
        (rerun / "scores.jsonl").write_text("not read", encoding="utf-8")
        summary = compare_run(self.cases, self.baseline, self.output, cost_baseline=rerun)
        self.assertEqual(summary["overall"]["net"], 1)
        cost = summary["cost"]
        self.assertEqual(cost["baseline"]["n"], 2)
        self.assertEqual(cost["comparable"]["ids"], ["a", "b"])
        self.assertEqual(cost["comparable"]["metrics"]["n_steps"],
                         {"n": 2, "baseline_avg": 10, "experiment_avg": 2, "delta": -8})
        self.assertEqual(cost["comparable"]["metrics"]["prompt_tokens"]["n"], 1)
        self.assertEqual(cost["comparable"]["metrics"]["latency_ms"]["baseline_avg"], 255.5)

    def test_saved_baseline_traces_and_write_guard(self):
        write_jsonl(self.baseline / "traces.jsonl", self.traces)
        summary = compare_run(self.cases, self.baseline, self.output)
        self.assertEqual(summary["cost"]["comparable"]["n"], 4)
        for path in (self.baseline, self.baseline / "child"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "inside the baseline"):
                compare_run(self.cases, self.baseline, path)

    def test_exact_ids_and_flat_trace_metrics(self):
        path = self.output / "traces.jsonl"
        for rows, error in (
            (self.traces[:-1], r"missing IDs: \['b'\]"),
            ([*self.traces[:-1], trace("foreign", 1)], r"unexpected IDs: \['foreign'\]"),
            ([*self.traces, self.traces[0]], "duplicate ID 'd'"),
            ([*self.traces[:-1], {"id": "b", "metrics": self.traces[-1]}], "missing flat metric 'n_steps'"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                write_jsonl(path, rows)
                compare_run(self.cases, self.baseline, self.output)
        self.assertFalse((self.output / "summary.json").exists())
        with self.assertRaisesRegex(ValueError, "duplicate ID 'a'"):
            compare_run([*self.cases, self.cases[0]], self.baseline, self.output)
        write_jsonl(path, self.traces)
        write_jsonl(self.output / "predictions.jsonl", [prediction("a")] * 2)
        with self.assertRaisesRegex(ValueError, r"predictions\.jsonl:2: duplicate ID 'a'"):
            compare_run(self.cases, self.baseline, self.output)
        write_jsonl(self.baseline / "scores.jsonl", [score("a", 0, True)])
        with self.assertRaisesRegex(ValueError, r"scores\.jsonl: ID mismatch .*missing IDs"):
            compare_run(self.cases, self.baseline, self.output)

    def test_cost_subset_rejects_unknown_and_duplicate_ids(self):
        path = self.root / "rerun.jsonl"
        for rows, error in (([trace("other", 1)], "unexpected IDs"),
                            ([trace("a", 1)] * 2, "duplicate ID")):
            write_jsonl(path, rows)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                compare_run(self.cases, self.baseline, self.output, cost_baseline=path)


class RaceCLITest(unittest.TestCase):
    def test_aggregate_default_four_modes_and_instrumented_rerun(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = [dict(id=f"{dataset}:{i}", dataset=dataset, category=category)
                     for dataset, n, category in (("locomo", 51, 1), ("longmemeval", 80, "multi-session"),
                                                   ("locomo-plus", 60, "state")) for i in range(n)]
            (root / "pack.json").write_text(json.dumps(dict(pack=PACK, cases=cases)), encoding="utf-8")
            baseline = root / "baseline"
            baseline.mkdir()
            ids = [case["id"] for case in cases]
            write_jsonl(baseline / "scores.jsonl", [score(qid, 0, False) for qid in ids])
            for mode, name in enumerate(RACE_MODES):
                output = root / name
                output.mkdir()
                write_jsonl(output / "scores.jsonl", [score(qid, i < mode, True) for i, qid in enumerate(ids)])
                write_jsonl(output / "predictions.jsonl", [prediction(qid) for qid in ids])
                write_jsonl(output / "traces.jsonl", [trace(qid, mode) for qid in ids])
            rerun = root / COST_RUN
            rerun.mkdir()
            write_jsonl(rerun / "traces.jsonl", [trace(ids[0], 4)])
            with redirect_stdout(StringIO()):
                main(["--pack-root", str(root)])
            rows = read_tsv(root / "race_summary.tsv")
            self.assertEqual([row["mode"] for row in rows], list(RACE_MODES))
            self.assertEqual([row["net"] for row in rows], list("0123"))
            self.assertEqual(rows[-1]["experiment_avg_n_llm_calls"], "3")
            self.assertEqual(rows[-1]["cost_comparable_n"], "1")
            self.assertEqual(rows[-1]["comparable_delta_latency_ms"], "-1")
            self.assertFalse((baseline / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
