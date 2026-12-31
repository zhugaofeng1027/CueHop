"""Full LoCoMo Cat1-4 MRAgent baseline runner (no v5 policy).

MRAgent is the original tool-calling graph agent: Runner.cuehop with stage3=None.
It reuses the full LoCoMo graphs already built for the v5_full run, answers all
1540 Cat1-4 questions with inference concurrency 48, and scores with the official
LoCoMo Judge at concurrency 32.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from benchmarks.full_locomo import (
    INFERENCE, JUDGE, SPLIT_ROOT, build_graphs, code_fingerprint, load_pack,
    read_selection, sha256_file, write_json,
)
from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import Runner, append, records
from benchmarks.rescore_locomo_official import score_one
from eval.evaluation import f1_score

OUT_ROOT = SPLIT_ROOT / "baselines-cat1-4"


def cat14_cases(pack):
    cases = [case for case in pack["cases"] if case["category"] != 5]
    assert len(cases) == 1540
    return cases


def check_manifest(output, meta):
    path = output / "run.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != meta:
            raise SystemExit(f"{path} bound to a different selection/configuration")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(path, meta)


def run_mragent(cases, graphs, vectors, runner, output):
    trace_path = output / "traces.jsonl"
    done = records(trace_path)
    ids = {case["id"] for case in cases}
    if not done.keys() <= ids:
        raise SystemExit("Existing traces contain ids outside Cat1-4 selection")
    pending = [case for case in cases if case["id"] not in done]
    print(f"[mragent] {len(pending)}/{len(cases)} pending; inference={INFERENCE}", flush=True)

    def answer(case):
        trace = InferenceTrace(case, "mragent")
        prediction, support = runner.cuehop(
            case, graphs[case["history"]], vectors[case["id"]],
            trace=trace, stage3=None, configure_llm=None)
        row = trace.finalize(prediction, support or [])
        if not isinstance(prediction, str) or not prediction.strip() or not row["rounds"]:
            raise ValueError(f"Incomplete inference trace: {case['id']}")
        return row

    for attempt in range(3):
        pending = [case for case in cases if case["id"] not in done]
        if not pending:
            break
        failures, started = [], perf_counter()
        with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
            jobs = {pool.submit(answer, case): case for case in pending}
            for job in as_completed(jobs):
                case = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(case["id"])
                    print(f"[mragent] {case['id']}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(trace_path, row)
                    done[case["id"]] = row
                    if len(done) % 25 == 0 or len(done) == len(cases):
                        print(f"[mragent] {len(done)}/{len(cases)}", flush=True)
        append(output / "inference_batches.jsonl", dict(
            pass_index=attempt, pending=len(pending), completed=len(pending) - len(failures),
            wall_sec=perf_counter() - started, failed=failures))
        if not failures:
            break
        print(f"[mragent] retrying {len(failures)} failed after pass {attempt + 1}", flush=True)
        if attempt < 2:
            time.sleep(10)
    if len(done) != len(cases):
        raise SystemExit(f"[mragent] incomplete: {len(done)}/{len(cases)}")

    pred_path = output / "mragent.jsonl"
    present = records(pred_path)
    predictions = {case["id"]: dict(id=case["id"], prediction=done[case["id"]]["prediction"],
                                    support=done[case["id"]]["support"]) for case in cases}
    for qid, row in predictions.items():
        if qid not in present:
            append(pred_path, row)
    return predictions, done


def run_judge(cases, predictions, output):
    path = output / "official_scores.jsonl"
    done = records(path)
    ids = {case["id"] for case in cases}
    if not done.keys() <= ids:
        raise SystemExit("Existing official scores contain ids outside Cat1-4 selection")
    for attempt in range(4):
        pending = [case for case in cases if case["id"] not in done]
        if not pending:
            break
        failures = []
        with ThreadPoolExecutor(max_workers=JUDGE) as pool:
            def score(case):
                qid = case["id"]
                s, reason = score_one(case["question"], case["answer"], predictions[qid]["prediction"])
                return dict(id=qid, mragent=dict(score=s, reason=reason))

            jobs = {pool.submit(score, case): case for case in pending}
            for job in as_completed(jobs):
                case = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(case["id"])
                    print(f"[judge] {case['id']}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(path, row)
                    done[case["id"]] = row
                    if len(done) % 100 == 0 or len(done) == len(cases):
                        print(f"[judge] {len(done)}/{len(cases)}", flush=True)
        if not failures:
            break
        print(f"[judge] retrying {len(failures)} failed after pass {attempt + 1}", flush=True)
        if attempt < 3:
            time.sleep(5)
    if len(done) != len(cases):
        raise SystemExit(f"[judge] incomplete: {len(done)}/{len(cases)}")
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="mragent")
    args = parser.parse_args()
    pack = load_pack()
    cases = cat14_cases(pack)
    output = OUT_ROOT / args.run_name
    meta = dict(
        benchmark="full-locomo-cat1-4", arm="mragent", cases=len(cases),
        pack_hash=pack["pack_hash"], dataset_sha256=pack["dataset_sha256"],
        inference_workers=INFERENCE, judge_workers=JUDGE,
        selection=read_selection(), code_sha256=code_fingerprint(),
        implementation="Runner.cuehop with stage3=None on the same full LoCoMo graphs",
    )
    check_manifest(output, meta)
    print(f"full-locomo Cat1-4 MRAgent run={args.run_name} cases={len(cases)} "
          f"inference={INFERENCE} judge={JUDGE}", flush=True)

    runner = Runner(SPLIT_ROOT / "cache", INFERENCE)
    graphs = build_graphs(pack, cases, runner)
    started = perf_counter()
    encoded = runner.encode([case["query"] for case in cases], "query")
    vectors = {case["id"]: encoded[i] for i, case in enumerate(cases)}
    print(f"Encoded {len(cases)} query vectors in {perf_counter() - started:.1f}s", flush=True)

    predictions, traces = run_mragent(cases, graphs, vectors, runner, output)
    scores = run_judge(cases, predictions, output)

    # Build combined summary with MRAgent F1 and trace stats.
    full_scores = records(SPLIT_ROOT / "full-v1" / "official_scores.jsonl")
    groups = defaultdict(list)
    for case in cases:
        groups["cat1-4"].append(case["id"])
        groups[f"cat{case['category']}"].append(case["id"])
    case_by_id = {case["id"]: case for case in cases}
    summary = {}
    for name, ids in sorted(groups.items()):
        out = Counter(n=len(ids))
        f1 = defaultdict(float)
        for qid in ids:
            case = case_by_id[qid]
            gold = str(case.get("answer", ""))
            scores_row = {
                "cuehop": full_scores[qid]["cuehop"]["score"],
                "rag": full_scores[qid]["rag"]["score"],
                "mragent": scores[qid]["mragent"]["score"],
            }
            preds = {
                "cuehop": full_scores[qid]["cuehop"]["prediction"],
                "rag": full_scores[qid]["rag"]["prediction"],
                "mragent": predictions[qid]["prediction"],
            }
            for arm in ("cuehop", "rag", "mragent"):
                out[f"{arm}_correct"] += scores_row[arm]
                f1[arm] += f1_score(str(preds[arm]), gold)
            for other in ("cuehop", "rag"):
                a, b = scores_row[other], scores_row["mragent"]
                if a and b:
                    out[f"{other}_mragent_both"] += 1
                elif a:
                    out[f"{other}_mragent_{other}_only"] += 1
                elif b:
                    out[f"{other}_mragent_mragent_only"] += 1
                else:
                    out[f"{other}_mragent_both_wrong"] += 1
        n = len(ids)
        result = dict(out)
        for arm in ("cuehop", "rag", "mragent"):
            result[f"{arm}_acc"] = result[f"{arm}_correct"] / n
            result[f"{arm}_f1"] = f1[arm] / n
        result["cuehop_minus_mragent_pp"] = 100 * (result["cuehop_acc"] - result["mragent_acc"])
        result["rag_minus_mragent_pp"] = 100 * (result["rag_acc"] - result["mragent_acc"])
        summary[name] = result

    trace_values = list(traces.values())
    def mean(key):
        vals = [r.get(key) for r in trace_values if isinstance(r.get(key), (int, float))]
        return sum(vals) / len(vals) if vals else None
    summary["mragent_trace_stats"] = dict(
        questions=len(trace_values), tokens_per_question=mean("total_tokens"),
        latency_sec_per_question=mean("latency_sec"), steps_per_question=mean("n_steps"),
        llm_calls_per_question=mean("n_llm_calls"), answer_rounds_per_question=mean("n_answer_rounds"))
    write_json(output / "summary_cat1_4.json", summary)
    print("\nFull LoCoMo Cat1-4 official Judge summary:", flush=True)
    print(f"{'group':8s} {'n':>5s} {'CueHop':>16s} {'RAG':>16s} {'MRAgent':>16s} {'Cue-MRA pp':>10s}", flush=True)
    for name in ("cat1-4", "cat1", "cat2", "cat3", "cat4"):
        st = summary[name]
        print(f"{name:8s} {st['n']:5d} "
              f"{st['cuehop_correct']:4d} ({st['cuehop_acc']:5.1%}) "
              f"{st['rag_correct']:4d} ({st['rag_acc']:5.1%}) "
              f"{st['mragent_correct']:4d} ({st['mragent_acc']:5.1%}) "
              f"{st['cuehop_minus_mragent_pp']:+9.2f}", flush=True)
    print(json.dumps(summary["mragent_trace_stats"], indent=2), flush=True)
    print(f"done: {output}", flush=True)


if __name__ == "__main__":
    main()
