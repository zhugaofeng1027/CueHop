"""Full LoCoMo benchmark runner for the sealed v5_full CueHop policy and minimal RAG.

Covers all 10 LoCoMo conversations and all 1986 questions. Graph construction,
CueHop answering and the minimal RAG baseline reuse the same Runner code path as
the fixed mini-v1-191 experiments. Inference concurrency is 48 and the paired
Judge concurrency is 32. Every stage is resumable by question id.
"""

import argparse
import hashlib
import inspect
import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, Runner, append, hit, records, score_pair, write_json
from benchmarks.mini_data import fingerprint, loc_sessions
from benchmarks.phase5_v5 import ARMS, policy_config, recall_params
from benchmarks.stage4_judge import JudgeCache, checked

DATASET = "locomo"
SPLIT_ROOT = ROOT / "result" / "full-locomo"
INFERENCE, JUDGE = 48, 32
ARM = "v5_full"
MODULES = (
    "agent/agent.py", "agent/stage5.py", "agent/hybrid_entry.py", "agent/chrono_view.py",
    "agent/stage3.py", "agent/stage4.py", "agent/stage4_index.py", "agent/time_anchor.py",
    "benchmarks/full_locomo.py", "benchmarks/mini.py", "benchmarks/inference_trace.py",
    "benchmarks/stage4_judge.py", "benchmarks/mini_data.py", "llm/controller.py",
    "memory/controller.py", "memory/system.py", "common/config.py", "prompts/prompts.py",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_fingerprint():
    return fingerprint({path: sha256_file(ROOT / path) for path in MODULES})


def format_question(qa, qid):
    """Same LoCoMo question wrapper as Agent.question_format, with a deterministic cat-5 option order."""
    question = qa["question"]
    category = int(qa["category"])
    if category == 1:
        return question + " No extra explanations. "
    if category == 3:
        return question + " Give reasons with original text. "
    if category == 5:
        options = ["Not mentioned in the conversation", qa.get("adversarial_answer", "")]
        if int(hashlib.sha256(qid.encode("utf-8")).hexdigest(), 16) % 2:
            options.reverse()
        return question + " Select the correct answer: {} or {}. ".format(*options)
    return question


def load_pack():
    source = ROOT / "data" / "dataset_locomo.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 10:
        raise ValueError(f"Expected 10 LoCoMo conversations, got {len(raw) if isinstance(raw, list) else type(raw)}")
    histories, cases = {}, []
    for row in raw:
        sid = row["sample_id"]
        histories[sid] = loc_sessions(row["conversation"])
        for index, qa in enumerate(row["qa"], 1):
            qid = f"{sid}:{index:03d}"
            cases.append(dict(
                id=qid, dataset=DATASET, history=sid, category=int(qa["category"]),
                question=format_question(qa, qid), query=qa["question"],
                answer=qa.get("answer"), adversarial_answer=qa.get("adversarial_answer"),
                evidence=[str(item) for item in (qa.get("evidence") or [])],
            ))
    if len(cases) != 1986 or len(histories) != 10:
        raise ValueError(f"Unexpected full LoCoMo shape: {len(cases)} cases, {len(histories)} histories")
    pack = dict(cases=cases, histories=histories,
                pack_hash=fingerprint("full-locomo-v1", cases, {k: len(v) for k, v in histories.items()}),
                dataset_sha256=sha256_file(source), source=str(source.relative_to(ROOT)))
    return pack


def select_cases(pack, args):
    cases = pack["cases"]
    if args.histories:
        allowed = {name.strip() for name in args.histories.split(",") if name.strip()}
        unknown = allowed - set(pack["histories"])
        if unknown:
            raise SystemExit(f"Unknown histories: {sorted(unknown)}")
        cases = [case for case in cases if case["history"] in allowed]
    if args.ids:
        wanted = [item.strip() for item in args.ids.split(",") if item.strip()]
        index = {case["id"]: case for case in pack["cases"]}
        missing = [qid for qid in wanted if qid not in index]
        if missing:
            raise SystemExit(f"Unknown case ids: {missing}")
        cases = [index[qid] for qid in wanted]
    if args.limit is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive")
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("No cases selected")
    return cases


def manifest_for(pack, cases, cfg, args):
    return dict(
        benchmark="full-locomo", arm=ARM, config=cfg, hybrid_params=recall_params(),
        chat=read_selection()["chat"], judge=read_selection()["judge"], embedding=read_selection()["embedding"],
        pack_hash=pack["pack_hash"], dataset_sha256=pack["dataset_sha256"], cases_total=len(pack["cases"]),
        cases_selected=len(cases), case_ids_sha256=fingerprint([case["id"] for case in cases]),
        histories=sorted({case["history"] for case in cases}), inference_workers=INFERENCE,
        judge_workers=JUDGE, code_sha256=code_fingerprint(), execution="live_full_question",
    )


def read_selection():
    from common.model_settings import load_selection
    from common import config

    _, judge, embedding = load_selection()
    return dict(chat=config.MODEL, judge=judge, embedding=str(embedding))


def check_output(output, meta):
    manifest = output / "run.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing != meta:
            raise SystemExit(f"{output} is already bound to a different selection/configuration: {manifest}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(manifest, meta)


def make_policy(case, graph, encode, trace, cfg):
    from agent.stage5 import Stage5Policy

    params = recall_params()
    hybrid_config = dict(
        w_lex=float(params.get("w_lex", 1.0)),
        w_dense=float(params.get("w_dense", 1.0)),
        w_ppr=float(params.get("w_ppr", 0.6)),
        enable_ppr=cfg["ppr"],
    )
    return Stage5Policy(
        case["query"], graph, encode, trace, b_exemption=False,
        compact_calls=cfg["recall_1a"], bge=None, bge_question=case["question"],
        dedup=cfg["dedup"], early_stop=cfg["early_stop"], zero_hit_guard_v2=cfg["guard"],
        hybrid_entry=cfg["hybrid"], hybrid_config=hybrid_config,
        fix_tool_query_drift=cfg["fix_drift"], chrono_view=cfg["chrono"],
        strict_gate_coverage=cfg.get("strict_gate", False),
    )


def build_graphs(pack, cases, runner):
    needed = sorted({case["history"] for case in cases})
    graphs = {}

    def build_one(hid):
        return hid, runner.graph(hid, pack["histories"][hid], DATASET, model_pool)

    print(f"Building/loading {len(needed)} graphs: {needed}", flush=True)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=INFERENCE) as model_pool:
        for attempt in range(3):
            pending = [hid for hid in needed if hid not in graphs]
            if not pending:
                break
            failures = []
            with ThreadPoolExecutor(max_workers=min(len(pending), 10)) as history_pool:
                jobs = {history_pool.submit(build_one, hid): hid for hid in pending}
                for future in as_completed(jobs):
                    hid = jobs[future]
                    try:
                        _, graph = future.result()
                    except Exception as exc:
                        failures.append(hid)
                        print(f"graph failed: {hid} ({type(exc).__name__}: {exc})", flush=True)
                    else:
                        graphs[hid] = graph
                        print(f"graph ready: {hid} ({len(graph.episode_events)} events) "
                              f"[{len(graphs)}/{len(needed)}, {perf_counter() - started:.1f}s]", flush=True)
            if failures and attempt < 2:
                print(f"retrying {len(failures)} failed graph builds: {failures}", flush=True)
                import time
                time.sleep(10)
    if len(graphs) != len(needed):
        raise RuntimeError(f"Graph build incomplete: {sorted(set(needed) - set(graphs))}")
    return graphs


def run_cuehop(cases, graphs, vectors, runner, output, cfg):
    trace_path = output / "traces.jsonl"
    done = records(trace_path)
    ids = [case["id"] for case in cases]
    if not done.keys() <= set(ids):
        raise SystemExit("Existing traces contain ids outside this selection")
    pending = [case for case in cases if case["id"] not in done]
    print(f"[cuehop] {len(pending)}/{len(cases)} pending; inference={INFERENCE}, judge={JUDGE}", flush=True)

    def answer(case):
        trace = InferenceTrace(case, ARM)
        policy = make_policy(case, graphs[case["history"]], runner.encode, trace, cfg)
        configure = policy.mechanical.install if policy.mechanical is not None else None
        prediction, support = runner.cuehop(
            case, graphs[case["history"]], vectors[case["id"]], trace=trace,
            stage3=policy, configure_llm=configure)
        row = trace.finalize(prediction, support or [])
        if (not isinstance(prediction, str) or not prediction.strip()
                or row["total_tokens"] is None or not row["rounds"]):
            raise ValueError(f"Incomplete inference trace: {case['id']}")
        return row

    for attempt in range(3):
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
                    print(f"[cuehop] {case['id']}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(trace_path, row)
                    done[case["id"]] = row
                    print(f"[cuehop] {len(done)}/{len(cases)} {case['id']} "
                          f"({row['latency_sec']:.1f}s)", flush=True)
        append(output / "inference_batches.jsonl", dict(
            pass_index=attempt, pending=len(pending), completed=len(pending) - len(failures),
            wall_sec=perf_counter() - started, failed=failures))
        if not failures:
            pending = []
            break
        failed = set(failures)
        pending = [case for case in pending if case["id"] in failed]
        print(f"[cuehop] retrying {len(pending)} failed jobs after pass {attempt + 1}", flush=True)
        if attempt < 2:
            import time
            time.sleep(10)
    if pending:
        raise SystemExit(f"[cuehop] {len(pending)} failed jobs; rerun the same run name to resume")

    pred_path = output / "cuehop.jsonl"
    present = records(pred_path)
    predictions = {case["id"]: dict(id=case["id"], prediction=done[case["id"]]["prediction"],
                                    support=done[case["id"]]["support"]) for case in cases}
    if any(predictions.get(qid) != row for qid, row in present.items()):
        raise SystemExit("[cuehop] predictions differ from traces")
    for qid, row in predictions.items():
        if qid not in present:
            append(pred_path, row)
    return predictions, done


def run_rag(cases, pack, runner, vectors, output):
    path = output / "rag.jsonl"
    done = records(path)
    ids = [case["id"] for case in cases]
    if not done.keys() <= set(ids):
        raise SystemExit("Existing RAG predictions contain ids outside this selection")
    pending = [case for case in cases if case["id"] not in done]
    print(f"[rag] {len(pending)}/{len(cases)} pending", flush=True)
    indexes = {}
    for hid in sorted({case["history"] for case in pending}):
        print(f"[rag] indexing {hid}", flush=True)
        started = perf_counter()
        indexes[hid] = runner.rag_index(pack["histories"][hid])
        print(f"[rag] indexed {hid} in {perf_counter() - started:.1f}s", flush=True)

    for attempt in range(3):
        pending = [case for case in cases if case["id"] not in done]
        if not pending:
            break
        failures, started = [], perf_counter()

        def answer(case):
            prediction, support = runner.rag(case, indexes[case["history"]], vectors[case["id"]])
            if not isinstance(prediction, str) or not prediction.strip():
                raise ValueError("Empty RAG prediction")
            return dict(id=case["id"], prediction=prediction, support=support or [])

        with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
            jobs = {pool.submit(answer, case): case for case in pending}
            for job in as_completed(jobs):
                case = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(case["id"])
                    print(f"[rag] {case['id']}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(path, row)
                    done[case["id"]] = row
        append(output / "rag_batches.jsonl", dict(
            pass_index=attempt, pending=len(pending), completed=len(pending) - len(failures),
            wall_sec=perf_counter() - started, failed=failures))
        print(f"[rag] pass {attempt + 1}: {len(pending) - len(failures)}/{len(pending)} completed "
              f"in {perf_counter() - started:.1f}s", flush=True)
        if not failures:
            break
        if attempt < 2:
            import time
            time.sleep(10)
    if len(done) != len(cases):
        raise SystemExit(f"[rag] incomplete: {len(done)}/{len(cases)}")
    predictions = {case["id"]: done[case["id"]] for case in cases}
    print(f"[rag] complete {len(predictions)}/{len(cases)}", flush=True)
    return predictions


def run_judge(cases, cuehop, rag, output, pack_hash):
    from eval.judge import selected_judge_model

    judge_model = selected_judge_model()
    namespace = fingerprint("paired-judge-v1", pack_hash, judge_model, inspect.getsource(score_pair))
    cache = JudgeCache(output, namespace)
    path = output / "scores.jsonl"
    done = records(path)
    ids = [case["id"] for case in cases]
    if not done.keys() <= set(ids):
        raise SystemExit("Existing Judge scores contain ids outside this selection")

    def score(case):
        qid = case["id"]
        arms = dict(cuehop=cuehop[qid], rag=rag[qid])
        if case["category"] == 5:
            values = {}
            for key, value in arms.items():
                matched = "Not mentioned" in str(value["prediction"])
                values[key] = dict(
                    score=1 if matched else 0,
                    reason="Adversarial question scored by the official 'Not mentioned' rule.",
                    evidence_hit=hit(case, value))
            return dict(id=qid, judge_api=False, cache_hits=[], rule="adversarial_not_mentioned", **values)
        values = {key: cache.get(qid, value["prediction"]) for key, value in arms.items()}
        hits = [key for key in arms if values[key] is not None]
        if len(hits) != len(arms):
            scored = score_pair(case, arms)
            for key, value in arms.items():
                if values[key] is None:
                    values[key] = cache.put(qid, value["prediction"], scored[key],
                                            f"live:{output.name}:{key}")
        return dict(id=qid, judge_api=len(hits) != len(arms), cache_hits=hits,
                    **{key: dict(**checked(value), evidence_hit=hit(case, arms[key]))
                       for key, value in values.items()})

    for attempt in range(3):
        pending = [case for case in cases if case["id"] not in done]
        print(f"[judge] {len(pending)}/{len(cases)} pending; judge_workers={JUDGE}", flush=True)
        if not pending:
            break
        failures = []
        with ThreadPoolExecutor(max_workers=JUDGE) as pool:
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
        if not failures:
            break
        print(f"[judge] {len(failures)} failures after pass {attempt + 1}", flush=True)
        if attempt < 2:
            import time
            time.sleep(10)
    if len(done) != len(cases):
        raise SystemExit(f"[judge] incomplete: {len(done)}/{len(cases)}")
    summary = Counter(key for row in done.values() for key in row.get("cache_hits", []))
    write_json(output / "judge_cache_stats.json", dict(
        namespace=namespace, hit_models=dict(summary),
        judged_with_api=sum(row.get("judge_api", False) for row in done.values()),
        questions=len(done)))
    return done


def summarize(cases, scores, traces):
    groups = defaultdict(list)
    for case in cases:
        qid = case["id"]
        groups["overall"].append(qid)
        groups[f"locomo/{case['category']}"].append(qid)
        if case["category"] != 5:
            groups["locomo/non_adversarial"].append(qid)
        groups["locomo/all"].append(qid)

    def counters(ids):
        result = Counter(n=len(ids), cuehop_correct=0, rag_correct=0,
                         cuehop_only=0, rag_only=0, both_wrong=0, both_correct=0)
        for qid in ids:
            a = scores[qid]["cuehop"]["score"]
            b = scores[qid]["rag"]["score"]
            result["cuehop_correct"] += a
            result["rag_correct"] += b
            if a and b:
                result["both_correct"] += 1
            elif a:
                result["cuehop_only"] += 1
            elif b:
                result["rag_only"] += 1
            else:
                result["both_wrong"] += 1
        return dict(result)

    by_group = {name: counters(ids) for name, ids in sorted(groups.items())}
    trace_values = list(traces.values()) if traces else []
    trace_stats = {}
    if trace_values:
        def mean(key):
            values = [row.get(key) for row in trace_values if isinstance(row.get(key), (int, float))]
            return sum(values) / len(values) if values else None
        trace_stats = dict(
            questions=len(trace_values), tokens_per_question=mean("total_tokens"),
            prompt_tokens_per_question=mean("prompt_tokens"),
            completion_tokens_per_question=mean("completion_tokens"),
            latency_sec_per_question=mean("latency_sec"), steps_per_question=mean("n_steps"),
            llm_calls_per_question=mean("n_llm_calls"), answer_rounds_per_question=mean("n_answer_rounds"),
        )
    return dict(by_group=by_group, cuehop_trace_stats=trace_stats,
                cases_by_category=dict(Counter(case["category"] for case in cases)))


def print_report(summary):
    print("\nFull LoCoMo summary (acc = paired Judge; cat5 = official 'Not mentioned' rule):", flush=True)
    print(f"{'group':28s} {'n':>5s} {'CueHop':>10s} {'RAG':>10s} {'diff_pp':>9s}", flush=True)
    for name in sorted(summary["by_group"]):
        st = summary["by_group"][name]
        n = st["n"]
        cue, rag = st["cuehop_correct"], st["rag_correct"]
        print(f"{name:28s} {n:5d} {cue:4d} ({cue/n:5.1%}) {rag:4d} ({rag/n:5.1%}) "
              f"{100*(cue-rag)/n:+8.2f}", flush=True)
    print(json.dumps(summary.get("cuehop_trace_stats", {}), indent=2), flush=True)


def run_action(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    cfg = policy_config(ARM)
    output = SPLIT_ROOT / args.run_name
    meta = manifest_for(pack, cases, cfg, args)
    check_output(output, meta)
    print(f"full-locomo run={args.run_name} cases={len(cases)} histories={len(meta['histories'])} "
          f"inference={INFERENCE} judge={JUDGE}", flush=True)

    runner = Runner(SPLIT_ROOT / "cache", INFERENCE)
    graphs = build_graphs(pack, cases, runner)
    started = perf_counter()
    print(f"Encoding {len(cases)} query vectors locally", flush=True)
    encoded = runner.encode([case["query"] for case in cases], "query")
    vectors = {case["id"]: encoded[i] for i, case in enumerate(cases)}
    print(f"Encoded {len(cases)} query vectors in {perf_counter() - started:.1f}s", flush=True)

    preds_cuehop, traces = run_cuehop(cases, graphs, vectors, runner, output, cfg)
    preds_rag = run_rag(cases, pack, runner, vectors, output)
    scores = run_judge(cases, preds_cuehop, preds_rag, output, pack["pack_hash"])
    summary = summarize(cases, scores, traces)
    write_json(output / "summary.json", summary)
    print_report(summary)
    print(f"done: {output}", flush=True)


def preflight(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    free = shutil.disk_usage(SPLIT_ROOT.parent if SPLIT_ROOT.exists() else ROOT).free
    by_cat = dict(Counter(case["category"] for case in cases))
    report = dict(
        dataset=pack["source"], dataset_sha256=pack["dataset_sha256"], cases_total=len(pack["cases"]),
        histories_total=len(pack["histories"]), selected=len(cases),
        selected_by_category=by_cat, selected_by_history=dict(Counter(c["history"] for c in cases)),
        disk_free_gb=round(free / 1024 ** 3, 2), disk_ok=free >= 1024 ** 3,
        inference_workers=INFERENCE, judge_workers=JUDGE, config=policy_config(ARM),
        hybrid_params=recall_params(), code_sha256=code_fingerprint(), selection=read_selection(),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["disk_ok"]:
        raise SystemExit("Insufficient disk space")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "run", "report"))
    parser.add_argument("--run-name", default="full-v1")
    parser.add_argument("--histories", help="Comma-separated conversation ids, e.g. conv-30")
    parser.add_argument("--ids", help="Comma-separated case ids, e.g. conv-30:004,conv-30:080")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.action == "preflight":
        preflight(args)
    elif args.action == "run":
        run_action(args)
    else:
        pack = load_pack()
        cases = select_cases(pack, args)
        output = SPLIT_ROOT / args.run_name
        traces = records(output / "traces.jsonl") if (output / "traces.jsonl").exists() else {}
        summary = summarize(cases, records(output / "scores.jsonl"), traces)
        print_report(summary)


if __name__ == "__main__":
    main()
