"""ROI probes against the fixed-code clean baseline (Stage 1 follow-up).

Stages (each resumable by ID, each zero retrieval state shared with the race):
- new_baseline: full all-off pipeline on the determinism-fixed code; the sole
  comparison base for every follow-up experiment.
- probe1_no_explore: replay each question's frozen round-1 request (identical
  system prompt + candidate evidence) with tools attached but tool_choice="none"
  -> the model must hand in an answer without exploring.
- probe2_local_rank: the full pipeline with the three pre-loop LLM rerankers
  (fine-grained rank + both tag reranks) swapped for free local cosine ranking.
- diff: paired-judge both probes against the historical RAG arm, then diff each
  against new_baseline (fixed / regressed / net + cost, per dataset and category).
"""

import argparse
import hashlib
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, PACK, append, hit, records, score_pair, write_json
from benchmarks.phase1 import MODES, Workload, lock

NEW_BASELINE = "new_baseline"
PROBE1 = "probe1_no_explore"
PROBE2 = "probe2_local_rank"
PROBES = (PROBE1, PROBE2)
STAGES = ("new_baseline", "probe1", "probe2", "diff")
FROZEN = "frozen_new_baseline_round1.jsonl"


def probe_meta(work, mode, **extra):
    code = hashlib.sha256()
    for module in ("agent/agent.py", "agent/local_rank.py", "llm/controller.py", "benchmarks/inference_trace.py",
                   "benchmarks/mini.py", "prompts/prompts.py", "memory/controller.py", "memory/system.py"):
        code.update((ROOT / module).read_bytes())
    meta = {**{k: v for k, v in work.meta.items() if k != "exp_mode"}, "exp_mode": mode,
            "readonly_graphs": True, "inference_code_sha256": code.hexdigest()}
    meta.update(extra)
    return meta


def bind_meta(work, directory, mode, **extra):
    meta = probe_meta(work, mode, **extra)
    path = directory / "run.json"
    if path.exists() and json.loads(path.read_text()) != meta:
        raise ValueError(f"Existing run uses different settings: {path}")
    write_json(path, meta)


def judge_dir(work, cases, directory, workers):
    predictions = records(directory / "predictions.jsonl")
    if predictions.keys() != work.cases.keys():
        raise ValueError(f"Incomplete predictions: {directory}")
    path = directory / "scores.jsonl"
    done = records(path)
    if not done.keys() <= work.cases.keys():
        raise ValueError(f"Unexpected score IDs: {directory}")

    def score(case, pred):
        values = {"cuehop": pred, "rag": work.old["rag"][case["id"]]}
        scores = score_pair(case, values)
        return dict(id=case["id"], **{m: {**s, "evidence_hit": hit(case, values[m])} for m, s in scores.items()})

    pending = [(case, predictions[case["id"]]) for case in cases if case["id"] not in done]
    print(f"{directory.name}: {len(pending)} paired Judge jobs pending, up to {workers} workers", flush=True)
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(score, case, pred): case["id"] for case, pred in pending}
        for future in as_completed(futures):
            try:
                append(path, future.result())
            except Exception as exc:
                print(f"Judge {directory.name} {futures[future]}: {type(exc).__name__}: {exc}", flush=True)
                failures += 1
    if failures:
        raise SystemExit(f"{failures} Judge jobs failed; rerun to resume.")


def run_probe1(work, frozen_path, workers):
    from agent.tools import TOOLS
    from common.utils import extract_json_from_content
    from llm.controller import LLM

    output = work.root / PROBE1
    bind_meta(work, output, PROBE1, frozen_round1_from=NEW_BASELINE, tool_choice="none",
              probe="frozen round-1 request, no exploration")
    frozen = {row["id"]: row for row in map(json.loads, frozen_path.open(encoding="utf-8"))}
    if frozen.keys() != work.cases.keys():
        raise ValueError("Frozen round-1 requests do not cover the fixed pack exactly")
    done = records(output / "traces.jsonl")
    pending = [case for case in work.cases.values() if case["id"] not in done]
    print(f"{PROBE1}: {len(pending)} pending, up to {workers} workers", flush=True)

    def answer(case):
        row = frozen[case["id"]]
        llm = LLM(trace=InferenceTrace(case, PROBE1))
        comp = llm.chat_with_tool(messages=list(row["messages"]), model=row["model"],
                                  tools=TOOLS, tool_choice="none", stream=False, parallel_tool_calls=True)
        if comp == "400" or not getattr(comp, "choices", None):
            raise RuntimeError(f"Round-1 replay failed for {case['id']}")
        content = comp.choices[0].message.content or ""
        try:
            parsed = extract_json_from_content(content)
        except (ValueError, AttributeError):
            parsed = {}
        if (isinstance(parsed, dict) and parsed.get("mode") == "answer"
                and isinstance(parsed.get("answer"), str) and parsed["answer"].strip()):
            prediction, supports = parsed["answer"], parsed.get("supports") or []
        else:
            prediction, supports = "no information available", []  # loop-fallback semantics
        return llm.trace.finalize(prediction, supports)

    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(answer, case): case["id"] for case in pending}
        for future in as_completed(futures):
            try:
                trace = future.result()
            except Exception as exc:
                print(f"{PROBE1} {futures[future]}: {type(exc).__name__}: {exc}", flush=True)
                failures += 1
                continue
            append(output / "traces.jsonl", trace)
            append(output / "predictions.jsonl", {key: trace[key] for key in ("id", "prediction", "support")})
            print(f"{PROBE1}: {len(records(output / 'traces.jsonl'))}/191 {trace['id']} "
                  f"({trace['latency_sec']:.1f}s)", flush=True)
    if failures:
        raise SystemExit(f"{failures} probe1 jobs failed; rerun to resume.")


def run_probe2(work, workers):
    from agent.local_rank import patched_rankers, set_encoder

    output = work.root / PROBE2
    bind_meta(work, output, PROBE2, replaced_rankers=["select_finegrained_sentence",
              "select_finegrained_sentence_sort", "select_key_tag", "query_event_keywords_single"],
              probe="local cosine replaces pre-loop LLM rerankers")
    cases = list(work.cases.values())
    done = records(output / "traces.jsonl")
    pending = [case for case in cases if case["id"] not in done]
    print(f"{PROBE2}: {len(pending)} pending, up to {workers} workers", flush=True)
    work.load(pending)
    random.Random(191).shuffle(pending)

    def answer(case):
        trace = work.answer(case, "baseline", traced=True)
        trace["exp_mode"] = PROBE2
        return trace

    failures = 0
    set_encoder(work.runner.encode)
    with patched_rankers(), ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(answer, case): case["id"] for case in pending}
        for future in as_completed(futures):
            try:
                trace = future.result()
            except Exception as exc:
                print(f"{PROBE2} {futures[future]}: {type(exc).__name__}: {exc}", flush=True)
                failures += 1
                continue
            append(output / "traces.jsonl", trace)
            append(output / "predictions.jsonl", {key: trace[key] for key in ("id", "prediction", "support")})
            print(f"{PROBE2}: {len(records(output / 'traces.jsonl'))}/191 "
                  f"{trace['id']} ({trace['latency_sec']:.1f}s)", flush=True)
    if failures:
        raise SystemExit(f"{failures} probe2 jobs failed; rerun to resume.")


def summarize(work, cases):
    from benchmarks.eval_diff import compare_run

    base = work.root / NEW_BASELINE
    base_scores = records(base / "scores.jsonl")
    base_traces = records(base / "traces.jsonl")
    tokens = [t["total_tokens"] for t in base_traces.values() if t.get("total_tokens") is not None]
    latency = [t["latency_sec"] for t in base_traces.values() if t.get("latency_sec") is not None]
    rows = [dict(mode=NEW_BASELINE, correct=sum(r["cuehop"]["score"] for r in base_scores.values()),
                 n=len(cases), fixed="", regressed="", net="",
                 avg_total_tokens=round(statistics.mean(tokens)) if tokens else None,
                 avg_latency_s=round(statistics.mean(latency), 1) if latency else None)]
    for probe in PROBES:
        summary = compare_run(cases, base, work.root / probe, cost_baseline=base)
        overall = summary["overall"]
        metrics = summary["cost"]["comparable"]["metrics"]
        token_delta = metrics["total_tokens"]["experiment_avg"] - metrics["total_tokens"]["baseline_avg"]
        rows.append(dict(mode=probe, correct=overall["experiment_correct"], n=overall["n"],
                         fixed=overall["fixed"], regressed=overall["regressed"], net=overall["net"],
                         avg_total_tokens=round(metrics["total_tokens"]["experiment_avg"]),
                         avg_latency_s=round(metrics["latency_ms"]["experiment_avg"] / 1000, 1)))
        print(f"\n{probe} vs {NEW_BASELINE}: correct {overall['experiment_correct']}/{overall['n']} "
              f"(fixed {overall['fixed']}, regressed {overall['regressed']}, net {overall['net']}); "
              f"token delta {token_delta:+.0f}/question", flush=True)
        for dataset, group in summary["by_dataset"].items():
            if group["fixed"] or group["regressed"]:
                print(f"  {dataset}: {group['baseline_correct']}->{group['experiment_correct']} "
                      f"(fixed {group['fixed']}, regressed {group['regressed']}, net {group['net']})", flush=True)
        for dataset, groups in summary["by_category"].items():
            moving = {cat: g for cat, g in groups.items() if g["fixed"] or g["regressed"]}
            if moving:
                print(f"  {dataset} categories: " + "; ".join(
                    f"cat {cat} {g['baseline_correct']}->{g['experiment_correct']} "
                    f"(f{g['fixed']}/r{g['regressed']})" for cat, g in sorted(moving.items())), flush=True)
    with (work.root / "probe_roi_overview.tsv").open("w", encoding="utf-8", newline="") as stream:
        import csv

        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\noverview: {work.root / 'probe_roi_overview.tsv'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--judge-workers", type=int, default=32)
    parser.add_argument("--stages", default=",".join(STAGES))
    args = parser.parse_args(argv)
    stages = [s for s in args.stages.split(",") if s]
    if not stages or set(stages) - set(STAGES):
        parser.error(f"--stages must be a subset of {STAGES}")
    work = Workload(args.workers)
    print(f"Fixed pack: {len(work.cases)} cases; {len(work.sources)} existing graph snapshots", flush=True)
    cases = list(work.cases.values())
    frozen = work.root / FROZEN
    from benchmarks.stage1_ledger import freeze

    with lock(work.root / ".probe_roi.lock"):
        if "new_baseline" in stages:
            work.predict(("baseline",), args.workers, 0.5, baseline_dir=NEW_BASELINE)
            work.judge(("baseline",), args.judge_workers, baseline_dir=NEW_BASELINE)
        if "probe1" in stages:
            base_traces = work.root / NEW_BASELINE / "traces.jsonl"
            if not (work.root / NEW_BASELINE / "scores.jsonl").is_file():
                raise SystemExit("new_baseline must be judged before freezing its round-1 requests")
            freeze(records(base_traces), frozen)
            run_probe1(work, frozen, args.workers)
            judge_dir(work, cases, work.root / PROBE1, args.judge_workers)
        if "probe2" in stages:
            run_probe2(work, args.workers)
            judge_dir(work, cases, work.root / PROBE2, args.judge_workers)
        if "diff" in stages:
            missing = [name for name in (NEW_BASELINE, *PROBES)
                       if records(work.root / name / "scores.jsonl").keys() != work.cases.keys()]
            if missing:
                raise SystemExit(f"Judge these first: {missing}")
            summarize(work, cases)


if __name__ == "__main__":
    main()
