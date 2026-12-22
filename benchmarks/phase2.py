"""Isolated Stage 2 runs on the fixed mini-v1-191 benchmark."""

import argparse
import hashlib
import inspect
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from functools import partial
from statistics import mean

from benchmarks.eval_diff import _write_tsv, compare_run
from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, agent_dataset, append, hit, records, score_pair, write_json
from benchmarks.mini_data import fingerprint
from benchmarks.phase1 import Workload, lock
from benchmarks.probe_roi import FROZEN, NEW_BASELINE, PROBE1
from benchmarks.stage1_ledger import BUCKETS, classify


A, B, C = MODES = ("v2a_time_anchor", "v2b_gated_rerank", "v2c_anti_overexplore")
ZERO = A + "_zero_step"
B_INITIAL = B + "_initial_revision"
B_REVISION = "pre_answer_margin_coverage_v2"
# Coarse cutoffs from the offline medians: .034/.067 margin, .286/.667 coverage.
B_MARGIN, B_COVERAGE = 0.05, 2 / 3
_CLOSED = re.compile(r"^(?:what|which|where|who)\b", re.I)
_COMPLEX = re.compile(r"\b(?:why|how|and|or|both|before|after|since|until|first|last|latest|earliest|"
                      r"currently|usually|typically|every|all|total|average|compare|prefer|recommend|"
                      r"would|should|plan|plans|planning|symbolize|represent|mean)\b", re.I)
TEMPORAL = {("locomo", 2): 16, ("longmemeval", "temporal-reasoning"): 14}
USAGE = ("prompt_tokens", "completion_tokens", "total_tokens")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_rows(path, ids):
    rows = records(path)
    if rows.keys() != ids:
        raise ValueError(f"Incomplete or mismatched case IDs: {path}")
    return rows


def snapshot_hash(work):
    entries = {}
    for hid, (_, _, path) in work.sources.items():
        stat = path.stat()
        entries[hid] = [str(path.relative_to(ROOT)), stat.st_size, stat.st_mtime_ns]
    return fingerprint(entries)


def add_usage(calls):
    result = {}
    for key in USAGE[:2]:
        values = [(call.get("usage") or {}).get(key) for call in calls]
        result[key] = sum(values) if all(type(v) is int for v in values) else None
    values = result.values()
    result["total_tokens"] = sum(values) if all(v is not None for v in values) else None
    return dict(n_llm_calls=len(calls), **result)


def phase_metrics(trace, *, first=None):
    calls = trace["calls"]
    if first is not None:
        # Historical prefix only (no prompt matching or estimated token lengths).
        buckets = {key: [i for i in indices if i < first] for key, indices in classify(trace).items()}
    elif not trace["rounds"] and len(calls) == 1:  # Saved Probe 1 trace format
        buckets = {"answer_round_1": [0]}
    else:
        buckets = classify(trace)
    return {bucket: add_usage([calls[i] for i in buckets.get(bucket, [])]) for bucket in BUCKETS}


def total_metrics(*metrics):
    result = {}
    for key in ("n_llm_calls", *USAGE):
        values = [m[key] for m in metrics]
        result[key] = sum(values) if None not in values else None
    return result


def with_cost(trace, base=None, *, keywords_only=False):
    actual = phase_metrics(trace)
    trace["phase_cost"] = {"measured": actual}
    if base is not None:
        first = base["rounds"][0]["llm_call_index"]
        reused = phase_metrics(base, first=first)
        if keywords_only:
            reused = {key: value if key == "question_key" else add_usage([]) for key, value in reused.items()}
        accounted = {key: total_metrics(actual[key], reused[key]) for key in BUCKETS}
        trace["phase_cost"].update(reused_new_baseline_prefix=reused, accounted=accounted)
        trace.update({f"estimated_{key}": val for key, val in total_metrics(*accounted.values()).items()})
    return trace


def avg(rows, key):
    values = [row.get(key) for row in rows]
    return mean(values) if values and None not in values else None


def closed_task(case):
    question = case["question"].strip()
    return ((case["dataset"], case["category"]) in {
                ("locomo", 4), ("longmemeval", "single-session-user"), ("longmemeval", "single-session-assistant")}
            and question.endswith("?") and "?" not in question[:-1]
            and bool(_CLOSED.match(question)) and not _COMPLEX.search(question))


def gated_answer(work, case, graph, vector, keywords, trace):
    """Dry-run retrieval before either paid ranker; change only this case's agent."""
    import numpy as np

    from agent import local_rank
    from benchmarks.v2_gate_features import replay_features
    from common import config
    from prompts.prompts import Prompts

    agent = work.runner.agent(graph, agent_dataset(case), trace=trace)
    agent.extract_question_keys = lambda _: deepcopy(keywords)
    anchor = case.get("question_date", "").split(" ")[0].replace("/", "-")
    question = f"Current date: {anchor}. {case['question']}" if case["dataset"] == "locomo-plus" else case["question"]
    decision = dict(rank_route="original_full", reason="closed_task_guard", keyword_source=NEW_BASELINE)
    tag_scores = {}
    if closed_task(case):
        decision["reason"] = "insufficient_confidence"
        try:
            sessions = work.sources[case["history"]][0]
            speakers = {turn["speaker"].casefold() for session in sessions for turn in session["turns"]}
            features = replay_features(case, graph, vector, deepcopy(keywords), speakers)
            margin, coverage = (features[k] for k in ("top1_minus_top5_cosine", "topk_nonstopword_coverage"))
            decision.update(cosine_margin=margin, nonstopword_coverage=coverage)
            if margin is not None and coverage is not None and margin >= B_MARGIN and coverage >= B_COVERAGE:
                # Prepare tags before committing the route, and keep the original fetch cutoff.
                tags_by_key = {key["id"]: tuple(graph.get_tag_list(key["id"])) for key in keywords["keywords"]}
                tags_by_key = {key: tags for key, tags in tags_by_key.items() if len(tags) > config.TAG_MAX}
                unique = list(dict.fromkeys(tag for tags in tags_by_key.values() for tag in tags))
                if unique:
                    ref = local_rank._unit(vector)
                    units = [local_rank._unit(v) for v in work.runner.encode(unique, "context")]
                    if ref is None or len(units) != len(unique) or any(v is None or v.shape != ref.shape for v in units):
                        raise ValueError("invalid local tag vectors")
                    scores = {tag: float(np.dot(ref, v)) for tag, v in zip(unique, units)}
                    tag_scores = {key: {tag: max(0, min(1, scores[tag])) for tag in tags}
                                  for key, tags in tags_by_key.items()}
                decision.update(rank_route="local_pre_answer", reason="margin_and_coverage")
        except (ValueError, RuntimeError, KeyError, TypeError, IndexError) as exc:
            decision.update(reason="local_preflight_failed", error_type=type(exc).__name__)
    trace.row["interventions"].append(decision)

    if decision["rank_route"] == "local_pre_answer":
        for name, ranker in (("select_finegrained_sentence", local_rank.select_finegrained),
                             ("select_finegrained_sentence_sort", local_rank.select_finegrained_sort)):
            def local_fine(question, emb, texts, ids, vectors, *, ranker=ranker):
                if len(ids) > config.K2:
                    trace.row["interventions"].append(dict(skipped_rerank="rank", pool_size=len(ids)))
                # The saved graph and query encoder already use L2-normalized BGE vectors.
                return ranker(agent, question, emb, texts, ids, vectors)
            setattr(agent, name, local_fine)
        original = agent.llm.chat_text

        def local_tags(**request):
            messages = request["messages"]
            if messages[0]["content"] == Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT:
                payload = json.loads(messages[1]["content"])
                scores = tag_scores[payload["keyword"]]
                if scores.keys() != set(payload["tags"]):
                    raise ValueError("Local pre-loop tag candidates changed after routing")
                trace.row["interventions"].append(dict(skipped_rerank="tag_sort_pre", pool_size=len(scores)))
                return {"tag_scores": scores}
            return original(**request)

        select_tags = agent.select_key_tag

        def pre_loop_tags(*args):
            agent.llm.chat_text = local_tags
            try:
                return select_tags(*args)
            finally:
                agent.llm.chat_text = original  # Tool-loop rankers are untouched.

        agent.select_key_tag = pre_loop_tags
    return agent.answer_question(question, case["category"], vector, lm_current_date=anchor or None)


class Stage2:
    def __init__(self, work, mode, zero):
        self.work, self.mode, self.zero = work, mode, zero
        self.output = work.root / (ZERO if zero else mode)
        self.cases = [c for c in work.cases.values() if not zero or (c["dataset"], c["category"]) in TEMPORAL]
        if zero and Counter((c["dataset"], c["category"]) for c in self.cases) != TEMPORAL:
            raise ValueError("Expected the exact 16 LoCoMo and 14 LongMemEval temporal cases")
        self.ids = {c["id"] for c in self.cases}
        self.base = work.root / NEW_BASELINE
        self.snapshots = snapshot_hash(work)
        base_run = json.loads((self.base / "run.json").read_text())
        if (any(base_run.get(k) != v for k, v in work.meta.items())
                or base_run.get("graph_snapshots") != self.snapshots
                or not base_run.get("readonly_graphs")):
            raise ValueError("Fixed workload or read-only graph snapshots differ from new_baseline")
        self.base_traces = require_rows(self.base / "traces.jsonl", work.cases.keys())
        self.base_scores = require_rows(self.base / "scores.jsonl", work.cases.keys())
        base_preds = require_rows(self.base / "predictions.jsonl", work.cases.keys())
        if any(Workload.prediction(t) != base_preds[qid] for qid, t in self.base_traces.items()):
            raise ValueError("new_baseline predictions do not match its traces")
        inputs = [self.base / f"{f}.jsonl" for f in ("traces", "scores", "predictions")]
        inputs.append(work.reference / "rag.jsonl")
        if mode in (A, C):
            path = work.root / FROZEN
            self.frozen = require_rows(path, work.cases.keys())
            for qid, row in self.frozen.items():
                trace = self.base_traces[qid]
                call = trace["calls"][trace["rounds"][0]["llm_call_index"]]
                if (row["model"], row["messages"]) != (call["model"], call["input"]):
                    raise ValueError(f"Frozen request differs from new_baseline: {qid}")
            inputs.append(path)
        if zero:
            self.probe = work.root / PROBE1
            self.probe_scores = require_rows(self.probe / "scores.jsonl", work.cases.keys())
            self.probe_traces = require_rows(self.probe / "traces.jsonl", work.cases.keys())
            self.probe_preds = require_rows(self.probe / "predictions.jsonl", work.cases.keys())
            for qid in self.ids:
                trace, row = self.probe_traces[qid], self.frozen[qid]
                if (trace["n_steps"] != 0 or len(trace["calls"]) != 1
                        or (trace["calls"][0]["model"], trace["calls"][0]["input"]) != (row["model"], row["messages"])
                        or Workload.prediction(trace) != self.probe_preds[qid]):
                    raise ValueError(f"Probe 1 is not the matching zero-step control: {qid}")
            inputs += [self.probe / f"{f}.jsonl" for f in ("traces", "scores", "predictions")]
        self.meta = dict(work.meta, exp_mode=mode, cases=[c["id"] for c in self.cases],
                         readonly_graphs=True, graph_snapshots=self.snapshots,
                         max_steps=0 if zero else None, inputs={str(p.relative_to(work.root)): digest(p) for p in inputs})
        if mode == A:
            self.meta["time_anchor_sha256"] = digest(ROOT / "agent/time_anchor.py")
        elif mode == B:
            from benchmarks.v2_gate_features import keyword_reply

            self.keywords = {qid: keyword_reply(trace) for qid, trace in self.base_traces.items()}
            self.meta.update(revision=B_REVISION, keyword_source=NEW_BASELINE,
                             gate=dict(cosine_margin=B_MARGIN, nonstopword_coverage=B_COVERAGE))

    def implementation(self):
        """Fail before scheduling if an owning implementation has not landed."""
        common = ["benchmarks/phase2.py", "benchmarks/phase1.py", "benchmarks/mini.py",
                  "benchmarks/inference_trace.py", "benchmarks/eval_diff.py", "benchmarks/stage1_ledger.py",
                  "llm/controller.py", "common/config.py", "common/utils.py", "prompts/prompts.py", "eval/judge.py",
                  "agent/tools.py", "memory/system.py"]
        if self.mode == A:
            from agent.time_anchor import TimeAnchor

            self.policy = TimeAnchor
            common += ["agent/time_anchor.py"]
        elif self.mode == C:
            from agent.anti_overexplore import AntiOverexplore

            self.policy = AntiOverexplore
            common += ["agent/anti_overexplore.py", "agent/evidence_experiments.py", "agent/completeness.py"]
        else:
            self.policy = gated_answer
            common += ["benchmarks/v2_gate_features.py", "agent/local_rank.py"]
        if not self.zero:
            common += ["agent/agent.py", "memory/controller.py", "llm/rag_utils.py"]
            if self.mode in (A, C):
                from llm.controller import LLM

                params = inspect.signature(LLM.chat_with_tools_once).parameters
                if "first_messages" not in params or (self.mode == C and "after_tools" not in params):
                    raise ValueError("Frozen tool-loop API is not ready")
        return fingerprint({name: digest(ROOT / name) for name in common})

    def load(self, cases):
        if self.zero:
            # No query embedding, retrieval, reranking, or tool execution in the pilot.
            for hid in sorted({case["history"] for case in cases}):
                sessions, dataset, _ = self.work.sources[hid]
                self.work.graphs[hid] = self.work.runner.graph(hid, sessions, dataset, None, read_only=True)
        else:
            self.work.load(cases)

    def answer(self, case):
        from common.utils import extract_json_from_content

        qid, hid = case["id"], case["history"]
        trace = InferenceTrace(case, self.mode)
        graph = self.work.graphs[hid]
        if self.mode == B:
            base = self.base_traces[qid]
            pred, support = self.policy(self.work, case, graph, self.work.vectors[qid], self.keywords[qid], trace)
        else:
            from agent.tools import TOOLS
            from llm.controller import LLM

            base = self.base_traces[qid]
            row = self.frozen[qid]
            messages = deepcopy(row["messages"])
            transform = after_tools = None
            if self.mode == A:
                anchor = self.policy(graph)
                index = next(i for i, msg in enumerate(messages) if msg["role"] == "user")
                initial = json.loads(messages[index]["content"])
                updated = anchor.initial(initial)
                if updated != initial:
                    messages[index]["content"] = json.dumps(updated, ensure_ascii=False)
                transform = anchor.tool_output
                trace.row["interventions"].append(dict(initial_annotated=initial != updated))
            if self.zero:
                llm = LLM(trace=trace)
                trace.round(1, messages)
                comp = llm.chat_with_tool(messages=messages, model=row["model"], tools=TOOLS,
                                          tool_choice="none", stream=False, parallel_tool_calls=True)
                if comp == "400" or not getattr(comp, "choices", None):
                    raise RuntimeError(f"Frozen zero-step request failed for {qid}")
                try:
                    parsed = extract_json_from_content(comp.choices[0].message.content or "")
                except (ValueError, AttributeError):
                    parsed = None
                if (isinstance(parsed, dict) and parsed.get("mode") == "answer"
                        and isinstance(parsed.get("answer"), str) and parsed["answer"].strip()):
                    pred, support = parsed["answer"], parsed.get("supports") or []
                else:
                    pred, support = "no information available", []
            else:
                agent = self.work.runner.agent(graph, agent_dataset(case), trace=trace)
                agent.memory_controller.question_emb = self.work.vectors[qid]
                key_calls = classify(base).get("question_key", [])
                if key_calls:
                    response = base["calls"][key_calls[-1]].get("response") or [{}]
                    keys = extract_json_from_content(response[0].get("content") or "")["keywords"]
                    agent.memory_controller.set_queried_keywords(keys)
                execute = agent.tool_bridge.call
                if transform is not None:
                    execute = partial(execute, transform_output=transform)
                if self.mode == C:
                    after_tools = self.policy(sessions=self.work.sources[hid][0],
                                              episode_events=graph.episode_events, trace=trace)
                pred, support = agent.llm.chat_with_tools_once(
                    first_messages=messages, model=row["model"], tools=TOOLS, category=case["category"],
                    execute_tool=execute, after_tools=after_tools,
                )
                support = graph.get_support_origin(support)
            first = trace.row["calls"][0]
            if (first["model"], first["input"]) != (row["model"], messages):
                raise RuntimeError(f"Frozen first request changed unexpectedly: {qid}")
        if not isinstance(pred, str) or not pred.strip():
            raise ValueError(f"No valid answer for {qid}")
        if any(not trace.row["calls"][r["llm_call_index"]].get("response") for r in trace.row["rounds"]):
            raise RuntimeError(f"Unsuccessful answer round for {qid}; retain it for retry, not judging")
        result = with_cost(trace.finalize(pred, support or []), base, keywords_only=self.mode == B)
        if self.zero and (result["n_steps"] != 0 or result["n_llm_calls"] != 1):
            raise RuntimeError(f"Zero-step case executed unexpected work: {qid}")
        return result

    def score(self, case, pred):
        values = {"cuehop": pred, "rag": self.work.old["rag"][case["id"]]}
        return dict(id=case["id"], **{arm: {**value, "evidence_hit": hit(case, values[arm])}
                                     for arm, value in score_pair(case, values).items()})

    def jobs(self, path, callback, workers, *args):
        done = records(path)
        if not done.keys() <= self.ids:
            raise ValueError(f"Unexpected case IDs: {path}")
        pending = [c for c in self.cases if c["id"] not in done]
        print(f"{self.output.name} {path.stem}: {len(pending)} pending; workers={workers}", flush=True)
        if path.stem == "traces":
            self.load(pending)
        failed = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(callback, c, *(rows[c["id"]] for rows in args)): c["id"] for c in pending}
            for future in as_completed(futures):
                qid = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    print(f"{path.stem} {qid}: {type(exc).__name__}: {exc}", flush=True)
                    failed += 1
                    continue
                append(path, row)
                done[qid] = row
                print(f"{path.stem}: {len(done)}/{len(self.cases)} {qid}", flush=True)
        if failed:
            raise SystemExit(f"{failed} {path.stem} jobs failed; rerun to resume")
        return done

    def pilot(self, scores, *, write_diff=False, predictions=None):
        rows = []
        groups = {}
        for dataset, category in TEMPORAL:
            ids = [c["id"] for c in self.cases if (c["dataset"], c["category"]) == (dataset, category)]
            pairs = [(self.probe_scores[i]["cuehop"]["score"], scores[i]["cuehop"]["score"]) for i in ids]
            before, after = map(sum, zip(*pairs))
            groups[dataset] = dict(category=category, n=len(ids), baseline_correct=before,
                                   experiment_correct=after, net=after-before,
                                   fixed=pairs.count((0, 1)), regressed=pairs.count((1, 0)))
            if write_diff:
                rows.extend(dict(id=i, dataset=dataset, category=category, baseline_score=a,
                                 experiment_score=b, score_delta=b-a,
                                 baseline_prediction=self.probe_preds[i]["prediction"],
                                 experiment_prediction=predictions[i]["prediction"])
                            for i, (a, b) in zip(ids, pairs))
        if write_diff:
            _write_tsv(self.output / "diff_vs_baseline.tsv", rows)
        return dict(baseline=PROBE1, by_dataset=groups, gate_passed=all(g["net"] > 0 for g in groups.values()),
                    overall={key: sum(g[key] for g in groups.values()) for key in
                             ("n", "baseline_correct", "experiment_correct", "fixed", "regressed", "net")})

    def report(self, scores, predictions, traces):
        baseline_traces = self.probe_traces if self.zero else self.base_traces
        if self.zero:
            summary = self.pilot(scores, write_diff=True, predictions=predictions)
        else:
            summary = compare_run(self.cases, self.base, self.output)
            summary["baseline"] = NEW_BASELINE
        trace_rows = list(traces.values())
        measured = [t["phase_cost"]["measured"] for t in trace_rows]
        baseline = [phase_metrics(baseline_traces[i]) for i in traces]

        def phase_avgs(rows):
            return {name: {key: avg([r[name] for r in rows], key) for key in ("n_llm_calls", *USAGE)}
                    for name in BUCKETS}

        summary["phase_cost"] = dict(measured=phase_avgs(measured), baseline=phase_avgs(baseline))
        if self.mode in (A, C):
            for key in ("reused_new_baseline_prefix", "accounted"):
                summary["phase_cost"][key] = phase_avgs([t["phase_cost"][key] for t in trace_rows])
        summary.update(exp_mode=self.mode, max_steps=self.meta["max_steps"],
                       avg_n_steps=avg(trace_rows, "n_steps"), avg_latency_s=avg(trace_rows, "latency_sec"),
                       avg_n_llm_calls=avg(trace_rows, "n_llm_calls"),
                       avg_estimated_n_llm_calls=avg(trace_rows, "estimated_n_llm_calls"),
                       avg_estimated_total_tokens=avg(trace_rows, "estimated_total_tokens"),
                       avg_measured_total_tokens=avg(trace_rows, "total_tokens"),
                       avg_total_tokens=avg(trace_rows, "estimated_total_tokens" if self.mode in (A, C) and not self.zero
                                            else "total_tokens"),
                       cost_scope=("Replay wall time and API usage exclude the frozen retrieval prefix; accounted calls "
                                   "and tokens add that prefix back. No historical prefix latency is available." if self.mode in
                                   (A, C) else "Live per-case inference; excludes batch graph loading, encoding, and Judge."))
        write_json(self.output / "summary.json", summary)
        print(json.dumps(summary["overall"], ensure_ascii=False), flush=True)
        if self.zero:
            print(f"A zero-step gate: {'PASS' if summary['gate_passed'] else 'FAIL'} {summary['by_dataset']}", flush=True)
        return summary

    def completion(self):
        summary = json.loads((self.output / "summary.json").read_text())
        for name in ("traces", "predictions", "scores"):
            require_rows(self.output / f"{name}.jsonl", self.ids)
        run = json.loads((self.output / "run.json").read_text())
        if any(run.get(k) != v for k, v in self.meta.items()):
            raise ValueError(f"Completed run does not match the current inputs: {self.output}")
        if summary["overall"]["n"] != len(self.ids) or not (self.output / "diff_vs_baseline.tsv").is_file():
            raise ValueError(f"Incomplete report: {self.output}")
        return summary

    def run(self, workers, judge_workers):
        path = self.output / "run.json"
        if path.exists() and json.loads(path.read_text()) != self.meta:
            raise ValueError(f"Existing run uses different settings: {path}")
        write_json(path, self.meta)
        traces = self.jobs(self.output / "traces.jsonl", self.answer, workers)
        path = self.output / "predictions.jsonl"
        predictions = records(path)
        if any(q not in traces or row != Workload.prediction(traces[q]) for q, row in predictions.items()):
            raise ValueError(f"Predictions disagree with source traces: {path}")
        for qid, row in traces.items():
            if qid not in predictions:
                predictions[qid] = Workload.prediction(row)
                append(path, predictions[qid])
        scores = self.jobs(self.output / "scores.jsonl", self.score, judge_workers, predictions)
        if snapshot_hash(self.work) != self.snapshots:
            raise ValueError("Read-only graph snapshot fingerprint changed during the run")
        return self.report(scores, predictions, traces)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="run", choices=("preflight", "run", "verify"))
    parser.add_argument("--exp_mode", "--exp-mode", choices=MODES, required=True)
    parser.add_argument("--max_steps", "--max-steps", type=int, choices=(0,))
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--judge-workers", type=int, default=32)
    args = parser.parse_args(argv)
    if min(args.workers, args.judge_workers) < 1 or (args.max_steps == 0 and args.exp_mode != A):
        parser.error("Positive concurrency required; --max_steps=0 is only supported for A")
    work = Workload(args.workers)
    mode, zero = args.exp_mode, args.max_steps == 0
    stage = Stage2(work, mode, zero)
    print(f"{stage.output.name}: {len(stage.cases)} fixed cases; {len(work.sources)} read-only snapshots", flush=True)
    if args.stage == "verify":
        print(json.dumps(stage.completion()["overall"], ensure_ascii=False), flush=True)
        return
    stage.meta["inference_code_sha256"] = stage.implementation()
    if args.stage == "preflight":
        print(f"Preflight passed: {stage.output}", flush=True)
        return
    with lock(work.root / ".phase2.lock"):
        if mode == A and not zero:
            pilot = Stage2(work, A, True)
            pilot.completion()
            if not pilot.pilot(records(pilot.output / "scores.jsonl"))["gate_passed"]:
                raise SystemExit("A full blocked: both zero-step temporal subsets must improve over Probe 1")
        elif mode != A:
            Stage2(work, MODES[MODES.index(mode)-1], False).completion()
        summary = stage.run(args.workers, args.judge_workers)
        if zero and not summary["gate_passed"]:
            raise SystemExit(3)


if __name__ == "__main__":
    main()
