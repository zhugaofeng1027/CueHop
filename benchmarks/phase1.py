"""Fixed, read-only mini-v1-191 inference experiments. Run via benchmarks.mini phase1."""

import argparse
import fcntl
import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, PACK, LEGACY_PACK, TOP_K, Runner, agent_dataset, append, hit, records, score_pair, write_json
from benchmarks.mini_data import fingerprint

MODES = ("baseline", "exp1_completeness", "exp2_anti_hub", "exp3_slot_verify", "exp4_constraint_pack")
VERIFY = "exp0_verify"
COST = "exp0_baseline_cost"


@contextmanager
def lock(path):
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"Another phase-1 prediction run holds {path}") from exc
        yield


class Workload:
    def __init__(self, workers):
        from common.model_settings import load_selection

        self.root = ROOT / "result" / PACK
        self.reference = self.root / "baseline"
        self.pack = json.loads((self.root / "pack.json").read_text())
        self.cases = {c["id"]: c for c in self.pack["cases"]}
        self.meta = json.loads((self.reference / "run.json").read_text())
        self.runner = Runner(ROOT / "result" / LEGACY_PACK / "cache", workers)
        config = self.runner.config
        _, judge, embedding = load_selection()
        expected = dict(pack=PACK, pack_hash=fingerprint(self.pack), cases=list(self.cases), chat=config.MODEL,
                        rewrite=config.RE_MODEL, judge=judge, embedding=str(embedding.relative_to(ROOT)),
                        top_k=TOP_K, fresh_locomo=False)
        if self.meta != expected or Counter(c["dataset"] for c in self.cases.values()) != {
                "locomo": 51, "longmemeval": 80, "locomo-plus": 60} or sum(
                    c["dataset"] == "longmemeval" and c["id"].endswith("_abs") for c in self.cases.values()) != 7:
            raise ValueError("Fixed pack, settings or question IDs differ from historical baseline")
        self.old = {name: records(self.reference / f"{name}.jsonl") for name in ("cuehop", "rag", "scores")}
        if any(rows.keys() != self.cases.keys() for rows in self.old.values()):
            raise ValueError("Historical baseline is incomplete or does not match the pack")
        if sum(r["cuehop"]["score"] for r in self.old["scores"].values()) != 151:
            raise ValueError("Unexpected historical baseline score (expected 151/191)")
        self.graphs = {}
        self.sources = {}
        for case in self.cases.values():
            hid = case["history"]
            if hid not in self.sources:
                sessions = self.pack["histories"][hid]
                dataset = agent_dataset(case)
                path = self.runner.saved_graph(hid, sessions, dataset)
                if not path.is_file():
                    raise FileNotFoundError(f"Required saved graph is missing: {hid} ({path})")
                self.sources[hid] = (sessions, dataset, path)
        self.vectors = {}

    def load(self, cases):
        histories = {c["history"] for c in cases}
        for hid in sorted(histories):
            if hid not in self.graphs:
                sessions, dataset, _ = self.sources[hid]
                self.graphs[hid] = self.runner.graph(hid, sessions, dataset, None, read_only=True)
        pending = [c for c in cases if c["id"] not in self.vectors]
        if pending:
            print(f"Encoding {len(pending)} queries with the local embedding model", flush=True)
            self.vectors.update(zip((c["id"] for c in pending),
                                    self.runner.encode([c["query"] for c in pending], "query")))

    def answer(self, case, mode, *, configure_llm=None, traced=True, alpha=0.5):
        graph = self.graphs[case["history"]]
        trace = InferenceTrace(case, mode) if traced else None
        policy = None
        if mode != "baseline":
            from agent.experiment_policy import ExperimentPolicy

            policy = ExperimentPolicy(mode, case, graph, self.sources[case["history"]][0],
                                      self.runner.encode, trace, alpha=alpha)
        prediction, support = self.runner.cuehop(case, graph, self.vectors[case["id"]], trace=trace, policy=policy,
                                                  configure_llm=configure_llm)
        if not isinstance(prediction, str) or not prediction.strip():
            raise ValueError(f"No valid answer for {case['id']}")
        support = support or []
        return trace.finalize(prediction, support) if traced else (prediction, support)

    def verify(self, workers):
        """Use live uninstrumented completions, then replay identical replies with tracing on."""
        selected = [c for split, count in (("locomo", 4), ("longmemeval", 3), ("locomo-plus", 3))
                    for c in [c for c in self.cases.values() if c["dataset"] == split][:count]]
        self.load(selected)

        def pair(case):
            calls = []

            def record(llm):
                original = llm.client.chat.completions.create

                def create(**req):
                    reply = original(**req)
                    calls.append((deepcopy(req), reply))
                    return reply

                llm.client.chat.completions.create = create

            plain = self.answer(case, "baseline", configure_llm=record, traced=False)
            cursor = iter(calls)

            def replay(llm):
                def create(**req):
                    original, reply = next(cursor)
                    if original != req:
                        raise RuntimeError(f"Tracing changed request for {case['id']}")
                    return reply

                llm.client.chat.completions.create = create

            row = self.answer(case, "baseline", configure_llm=replay)
            if next(cursor, None) is not None or plain != (row["prediction"], row["support"]):
                raise RuntimeError(f"Tracing changed inference for {case['id']}")
            row["live_baseline_match"] = plain[0] == self.old["cuehop"][case["id"]]["prediction"]
            return row

        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(pair, selected))
        result = dict(passed=len(rows), historical_exact_matches=sum(r["live_baseline_match"] for r in rows),
                      live_requests_replayed=sum(r["n_llm_calls"] for r in rows))
        write_json(self.root / VERIFY / "summary.json", result)
        print(f"Exp0 verification: {result}", flush=True)

    def predict(self, modes, workers, alpha, *, baseline_dir=COST, run_context=None, extra_code=()):
        outputs = {m: self.root / (baseline_dir if m == "baseline" else m) for m in modes}
        code = hashlib.sha256()
        for module in ("agent/agent.py", "agent/experiment_policy.py", "agent/anti_hub.py", "agent/completeness.py",
                       "agent/evidence_experiments.py", "llm/controller.py", "benchmarks/inference_trace.py",
                       "benchmarks/mini.py", "prompts/prompts.py", "memory/controller.py", "memory/system.py", *extra_code):
            code.update((ROOT / module).read_bytes())
        meta = {mode: dict(self.meta, **(run_context or {}), exp_mode=mode, readonly_graphs=True,
                           inference_code_sha256=code.hexdigest(),
                           graph_snapshots=fingerprint({hid: [str(path.relative_to(ROOT)), path.stat().st_size,
                                                              path.stat().st_mtime_ns]
                                                        for hid, (_, _, path) in self.sources.items()}),
                           **({"anti_hub_alpha": alpha} if mode == "exp2_anti_hub" else {})) for mode in modes}
        done = {}
        for mode, output in outputs.items():
            path = output / "run.json"
            if path.exists() and json.loads(path.read_text()) != meta[mode]:
                raise ValueError(f"Existing run uses different settings: {path}")
            write_json(path, meta[mode])
            done[mode] = records(output / "traces.jsonl")
            if not done[mode].keys() <= self.cases.keys():
                raise ValueError(f"Trace IDs do not match the fixed pack: {output}")
        cases = list(self.cases.values())
        random.Random(191).shuffle(cases)  # interleave histories and modes; never resample the pack
        jobs = [(mode, case) for case in cases for mode in modes if case["id"] not in done[mode]]
        pending = {case["id"]: case for _, case in jobs}
        print(f"{len(jobs)} predictions pending, up to {workers} total inference workers", flush=True)
        self.load(list(pending.values()))
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(self.answer, case, mode, alpha=alpha): (mode, case["id"]) for mode, case in jobs}
            for future in as_completed(futures):
                mode, case_id = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    failures.append((mode, case_id))
                    print(f"{mode} {case_id}: {type(exc).__name__}: {exc}", flush=True)
                    continue
                append(outputs[mode] / "traces.jsonl", row)
                done[mode][case_id] = row
                append(outputs[mode] / "predictions.jsonl", self.prediction(row))
                print(f"{mode}: {len(done[mode])}/{len(cases)} {case_id} ({row['latency_sec']:.1f}s)", flush=True)
        # Recover cleanly even if interrupted between the two append operations.
        for mode, output in outputs.items():
            path = output / "predictions.jsonl"
            present = records(path)
            if any(q not in done[mode] or row != self.prediction(done[mode][q]) for q, row in present.items()):
                raise ValueError(f"Predictions differ from source traces: {path}")
            for row in done[mode].values():
                if row["id"] not in present:
                    append(path, self.prediction(row))
        if failures:
            raise SystemExit(f"{len(failures)} inference jobs failed; rerun to resume.")

    @staticmethod
    def prediction(row):
        return {key: row[key] for key in ("id", "prediction", "support")}

    def judge(self, modes, workers, *, baseline_dir=COST):
        from benchmarks.eval_diff import compare_run

        cases = list(self.cases.values())
        pending = []
        for mode in modes:
            output = self.root / (baseline_dir if mode == "baseline" else mode)
            predictions = records(output / "predictions.jsonl")
            if predictions.keys() != self.cases.keys():
                raise ValueError(f"Incomplete predictions: {output}")
            path = output / "scores.jsonl"
            done = records(path)
            if not done.keys() <= self.cases.keys():
                raise ValueError(f"Unexpected score IDs: {output}")
            pending.extend((case, predictions[case["id"]], path) for case in cases if case["id"] not in done)

        def score(case, pred):
            values = {"cuehop": pred, "rag": self.old["rag"][case["id"]]}
            scores = score_pair(case, values)
            return dict(id=case["id"], **{m: {**s, "evidence_hit": hit(case, values[m])} for m, s in scores.items()})

        print(f"{len(pending)} paired Judge jobs pending, up to {workers} workers", flush=True)
        failures = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(score, case, pred): (path, case["id"]) for case, pred, path in pending}
            for future in as_completed(futures):
                path, case_id = futures[future]
                try:
                    append(path, future.result())
                except Exception as exc:
                    print(f"Judge {path.parent.name} {case_id}: {type(exc).__name__}: {exc}", flush=True)
                    failures += 1
        if failures:
            raise SystemExit(f"{failures} Judge jobs failed; rerun to resume.")
        cost = self.root / baseline_dir
        if "baseline" in modes:
            compare_run(cases, self.reference, cost)
        for mode in modes:
            if mode != "baseline":
                compare_run(cases, self.reference, self.root / mode,
                            cost_baseline=cost if (cost / "traces.jsonl").is_file() else None)
                if (cost / "scores.jsonl").is_file() and records(cost / "scores.jsonl").keys() == self.cases.keys():
                    # Keep the historical-baseline reports in the documented location.
                    # The same-session secondary control is written separately.
                    self.compare_live(cases, self.root / mode, cost, compare_run)

    @staticmethod
    def compare_live(cases, experiment, live, compare_run):
        output = experiment / "vs_live_baseline"
        output.mkdir(exist_ok=True)
        for name in ("predictions.jsonl", "scores.jsonl", "traces.jsonl"):
            ref = output / name
            if not ref.is_symlink():
                ref.symlink_to(Path("..") / name)
        compare_run(cases, live, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "verify", "run", "race", "judge"))
    parser.add_argument("--exp_mode", "--exp-mode", choices=MODES)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--judge-workers", type=int, default=24)
    parser.add_argument("--anti-hub-alpha", type=float, default=0.5)
    args = parser.parse_args(argv)
    if min(args.workers, args.judge_workers) < 1 or not 0 <= args.anti_hub_alpha < float("inf"):
        parser.error("Use positive worker counts and a finite, non-negative alpha")
    if (args.stage == "run") != (args.exp_mode is not None) and args.stage != "judge":
        parser.error("run requires exactly one --exp_mode; race schedules modes independently")
    work = Workload(args.workers)
    print(f"Fixed pack: {len(work.cases)} cases; {len(work.sources)} existing graph snapshots", flush=True)
    if args.stage == "preflight":
        return
    with lock(work.root / ".phase1.lock"):
        if args.stage == "verify":
            work.verify(args.workers)
            return
        verification = work.root / VERIFY / "summary.json"
        if args.stage in ("run", "race") and (not verification.is_file() or
                json.loads(verification.read_text()).get("passed") != 10):
            parser.error("Complete the 10-case Exp0 verification first (phase1 verify)")
        modes = (args.exp_mode,) if args.exp_mode else MODES
        if args.stage in ("run", "race"):
            work.predict(modes, args.workers, args.anti_hub_alpha)
        if args.stage in ("race", "judge"):
            work.judge(modes, args.judge_workers)
        if args.stage == "race":
            from benchmarks.eval_diff import main as summarize

            summarize([*MODES[1:], "--cost-baseline", str(work.root / COST)])


if __name__ == "__main__":
    main()
