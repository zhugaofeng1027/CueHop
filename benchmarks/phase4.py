"""Stage 4 live experiments on the fixed 191-question pack."""

import argparse
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, append, records, write_json
from benchmarks.phase1 import lock
from benchmarks.phase3 import LiveWorkload
from benchmarks.stage4_judge import judge_subset, prewarm


def select(cases, mode, smoke):
    rows = list(cases.values())
    if smoke and mode == "v4_route1":
        plus = [c for c in rows if c["dataset"] == "locomo-plus"]
        rows = plus + random.Random(191).sample([c for c in rows if c not in plus], 20)
    elif smoke:
        rows = [c for c in rows if c["id"].endswith("_abs") or
                (c["dataset"] == "locomo" and str(c["category"]) == "1") or
                (c["dataset"] == "longmemeval" and c["category"] == "multi-session")]
        if len(rows) != 27:
            raise ValueError("Unexpected route 2 smoke set")
    random.Random(191).shuffle(rows)
    return rows


def run(work, cache, mode, smoke):
    from agent.stage4 import Stage4Policy

    cases = select(work.cases, mode, smoke)
    output = work.root / (mode + ("_smoke" if smoke else ""))
    routes = dict(route1=mode in ("v4_route1", "v4_route12"),
                  route2=mode in ("v4_route2", "v4_route12"))
    graph_hash = work.graph_hash()
    code = hashlib.sha256()
    for path in ("agent/stage4.py", "agent/stage4_index.py", "agent/stage3.py", "agent/agent.py", "agent/time_anchor.py", "agent/tools.py",
                 "benchmarks/phase4.py", "benchmarks/stage4_judge.py", "benchmarks/inference_trace.py",
                 "benchmarks/mini.py", "llm/controller.py", "memory/controller.py", "memory/system.py"):
        code.update((ROOT / path).read_bytes())
    metadata = dict(**work.meta, exp_mode=mode, routes=routes, smoke=smoke, cases_selected=[c["id"] for c in cases],
                    inference_workers=48, judge_workers=32, readonly_graphs=True, graph_snapshots=graph_hash,
                    execution="live_full_question", code_sha256=code.hexdigest(), judge_namespace=cache.namespace)
    path = output / "run.json"
    if path.exists() and json.loads(path.read_text()) != metadata:
        raise ValueError(f"Cannot resume {output}: metadata differs")
    write_json(path, metadata)
    trace_path = output / "traces.jsonl"
    completed = records(trace_path)
    pending = [c for c in cases if c["id"] not in completed]
    print(f"{output.name}: {len(pending)} questions pending, up to 48 inference workers", flush=True)
    work.load(pending)

    def answer(case):
        trace = InferenceTrace(case, mode)
        graph = work.graphs[case["history"]]
        options = dict(route1=True, dedup=True) if routes["route1"] else {}
        if routes["route2"]:
            options["route2"] = True
        policy = Stage4Policy(case["query"], graph, work.runner.encode, trace, **options)
        answer, supports = work.runner.cuehop(case, graph, work.vectors[case["id"]], trace=trace,
            stage3=policy, configure_llm=policy.mechanical.install if policy.mechanical else None)
        row = trace.finalize(answer, supports or [])
        if not isinstance(answer, str) or not answer.strip() or row["total_tokens"] is None or not row["rounds"]:
            raise ValueError("Incomplete inference trace")
        return row

    failures = []
    with ThreadPoolExecutor(max_workers=48) as pool:
        jobs = {pool.submit(answer, c): c["id"] for c in pending}
        for result in as_completed(jobs):
            try:
                row = result.result()
            except Exception as exc:
                print(f"{jobs[result]}: {type(exc).__name__}: {exc}", flush=True)
                failures.append(jobs[result])
            else:
                append(trace_path, row)
                completed[row["id"]] = row
                print(f"{output.name}: {len(completed)}/{len(cases)} {row['id']} ({row['latency_sec']:.1f}s)", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} inference jobs failed; rerun to resume")
    if graph_hash != work.graph_hash():
        raise ValueError("Read-only graph inventory changed")
    predictions_path = output / "predictions.jsonl"
    present = records(predictions_path)
    predictions = {qid: work.prediction(row) for qid, row in completed.items()}
    if any(predictions.get(qid) != row for qid, row in present.items()):
        raise ValueError("Predictions differ from recorded traces")
    for qid in predictions.keys() - present.keys():
        append(predictions_path, predictions[qid])
    scores = judge_subset(cases, predictions, work.old["rag"], output, cache, 32)
    n = len(cases)
    plus = [c for c in cases if c["dataset"] == "locomo-plus"]
    abstentions = {c["id"] for c in cases if c["id"].endswith("_abs")}
    multihop = {c["id"] for c in cases if (c["dataset"] == "locomo" and str(c["category"]) == "1") or
                (c["dataset"] == "longmemeval" and c["category"] == "multi-session")}
    summary = dict(questions=n, correct=sum(row["cuehop"]["score"] for row in scores.values()),
                   plus_correct=sum(scores[c["id"]]["cuehop"]["score"] for c in plus), plus_n=len(plus),
                   abs_correct=sum(scores[q]["cuehop"]["score"] for q in abstentions),
                   multihop_correct=sum(scores[q]["cuehop"]["score"] for q in multihop),
                   normal_index_triggers=sum(any(i.get("kind") == "v4_index_check" and i["triggered"]
                       for i in row["interventions"]) for q, row in completed.items() if q not in abstentions),
                   tokens_per_question=sum(row["total_tokens"] for row in completed.values()) / n)
    write_json(output / "summary.json", summary)
    print(summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp_mode", required=True, choices=("v4_route1", "v4_route2", "v4_route12"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.exp_mode == "v4_route12":
        parser.error("Combine only after independent route validation")
    work = LiveWorkload(48)
    with lock(work.root / ".phase4.lock"):
        cache = prewarm(work.root, work.cases, work.old["rag"], work.meta)
        run(work, cache, args.exp_mode, args.smoke)


if __name__ == "__main__":
    main()
