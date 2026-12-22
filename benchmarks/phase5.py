"""Gated v5A experiment on the fixed mini-v1-191 pack."""

import argparse
import hashlib
import inspect
import json
import random
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from time import perf_counter

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import LEGACY_PACK, PACK, ROOT, Runner, agent_dataset, append, records, score_pair, write_json
from benchmarks.mini_data import fingerprint
from benchmarks.phase1 import lock
from benchmarks.phase3 import LiveWorkload, PACK_HASH
from benchmarks.phase5_report import render, summarize
from benchmarks.stage4_judge import JudgeCache, judge_subset, normalize

INFERENCE, JUDGE = 48, 32
HISTORICAL = ("new_baseline", "v3_ab", "v4_route1")
ARMS = ("v5a_1a_recall", "v5a_bge_event")
MODEL_DIR = ROOT / "bge-reranker-base"
EXPECTED_TRIGGERS = {"0862e8bf_abs", "0ddfec37_abs", "bc8a6e93_abs", "f685340e_abs"}


def historical(root):
    pack = json.loads((root / "pack.json").read_text())
    if fingerprint(pack) != PACK_HASH:
        raise ValueError("Pack fingerprint differs from the pinned 191 set")
    cases = {c["id"]: c for c in pack["cases"]}
    meta = json.loads((root / "baseline/run.json").read_text())
    namespace = fingerprint("paired-judge-v1", meta["pack_hash"], meta["judge"], inspect.getsource(score_pair))
    trace, score = {}, {}
    cache = root / "stage4_judge.sqlite3"
    with closing(sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True)) as db:
        for arm in HISTORICAL:
            path = root / arm
            if arm == "v4_route1" and json.loads((path / "run.json").read_text())["judge_namespace"] != namespace:
                raise ValueError("v4_route1 Judge namespace differs")
            trace[arm] = records(path / "traces.jsonl")
            pred = records(path / "predictions.jsonl")
            if trace[arm].keys() != cases.keys() or pred.keys() != cases.keys():
                raise ValueError(f"Incomplete historical run: {arm}")
            score[arm] = {}
            for qid, row in pred.items():
                if trace[arm][qid]["prediction"] != row["prediction"]:
                    raise ValueError(f"Historical prediction differs from trace: {arm}/{qid}")
                result = db.execute("SELECT score, reason FROM scores WHERE namespace=? AND question=? AND prediction=?",
                                    (namespace, qid, normalize(row["prediction"]))).fetchone()
                if result is None or result[0] not in (0, 1):
                    raise ValueError(f"Missing canonical Stage 4 score: {arm}/{qid}")
                score[arm][qid] = {"cuehop": dict(score=result[0], reason=result[1])}
    return pack, cases, namespace, trace, score


def selection(cases, trace, score):
    cat1 = [q for q, c in cases.items() if c["dataset"] == "locomo" and str(c["category"]) == "1"]
    abs_ids = [q for q in cases if q.endswith("_abs")]
    regressions = [q for q in cases if score["v3_ab"][q]["cuehop"]["score"] > score["v4_route1"][q]["cuehop"]["score"]]
    extra_steps = [q for q in cases if trace["v4_route1"][q]["n_steps"] - trace["v3_ab"][q]["n_steps"] >= 2]
    union = set(regressions + extra_steps + cat1)
    smoke1 = [q for q in cases if q in union]
    if tuple(map(len, (regressions, extra_steps, cat1, smoke1, abs_ids))) != (9, 27, 8, 42, 7):
        raise ValueError("Historical sample membership changed")
    return dict(smoke1=smoke1, abs=abs_ids, cat1=cat1, regressions=regressions, extra_steps=extra_steps)


def smoke1_gate(results):
    ab, r1 = results["v3_ab"], results["v4_route1"]
    # Fix the qualitative tolerances before any inference.
    correct_min = max(r1["correct"] + 2, ab["correct"] - 1)
    steps_max = min(ab["steps_per_question"] + 0.30, r1["steps_per_question"] - 0.30)
    checks = {arm: dict(score=results[arm]["correct"] >= correct_min,
                        steps=results[arm]["steps_per_question"] <= steps_max,
                        truncation=results[arm]["truncation_fallbacks"] <= 1) for arm in ARMS}
    recall, bge = (results[arm] for arm in ARMS)
    bge_preferred = ((bge["correct"] > recall["correct"] or
                     (bge["correct"] == recall["correct"] and bge["tokens_per_question"] < recall["tokens_per_question"]))
                     and bge["latency_per_question"] - recall["latency_per_question"] <= 5)
    winner = (ARMS[1] if bge_preferred and all(checks[ARMS[1]].values()) else
              ARMS[0] if all(checks[ARMS[0]].values()) else None)
    return winner, dict(checks=checks, correct_min=correct_min, steps_max=steps_max, truncation_max=1,
                        bge_preferred=bge_preferred)


def smoke2_gate(items):
    triggered = [row for row in items if row["triggered"]]
    return dict(unchanged_trigger_ids={row["id"] for row in triggered} == EXPECTED_TRIGGERS,
                triggered_correct=sum(row["score"] for row in triggered) >= 3,
                abs_correct=sum(row["score"] for row in items) >= 5,
                triggered_tokens=sum(row["tokens"] for row in triggered) <= 70000)


def full_gate(stats, splits):
    return dict(total=stats["correct"] >= 153, locomo_cat1=splits["locomo/1"]["correct"] >= 5,
                abs=splits["_abs"]["correct"] >= 5, plus=splits["locomo-plus"]["correct"] >= 51,
                tokens=stats["tokens_per_question"] <= 15000, latency=stats["latency_per_question"] <= 32,
                normal_zero_hit=not (set(stats["zero_hit_ids"]) - set(splits["_abs"]["ids"])))


def splits(cases, scores):
    groups = defaultdict(list)
    for q, c in cases.items():
        groups[c["dataset"]].append(q)
        groups[f'{c["dataset"]}/{c["category"]}'].append(q)
        if q.endswith("_abs"):
            groups["_abs"].append(q)
    return {name: dict(correct=sum(scores[q]["cuehop"]["score"] for q in ids), n=len(ids), ids=ids)
            for name, ids in sorted(groups.items())}


def preflight_graphs(pack, cases):
    runner = Runner(ROOT / "result" / LEGACY_PACK / "cache", INFERENCE)
    histories = {case["history"]: case for case in cases.values()}
    if len(histories) != 141:
        raise ValueError("Expected 141 original graph snapshots")
    paths = {hid: runner.saved_graph(hid, pack["histories"][hid], agent_dataset(c)) for hid, c in histories.items()}
    return {"expected": len(paths), "missing": {hid: str(path.relative_to(ROOT)) for hid, path in paths.items()
                                                if not path.is_file()}}


def code_fingerprint(extra=()):
    modules = ("agent/agent.py", "agent/stage3.py", "agent/stage4.py", "agent/stage4_index.py",
               "agent/stage5.py", "agent/time_anchor.py", "agent/tools.py", "benchmarks/phase5.py",
               "benchmarks/phase3.py", "benchmarks/phase1.py", "benchmarks/mini.py", "benchmarks/inference_trace.py",
               "benchmarks/stage4_judge.py", "benchmarks/phase5_report.py", "llm/controller.py",
               "memory/controller.py", "memory/system.py", "common/config.py", "common/utils.py", "prompts/prompts.py")
    return fingerprint({path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in (*modules, *extra)})


def live(work, cache, directory, ids, *, event_mode, ranker, guard, graph_hash, code, control=None):
    from agent.stage5 import Stage5Policy

    selected = list(ids)
    random.Random(191).shuffle(selected)
    cases = [work.cases[qid] for qid in selected]
    output = work.root / directory
    meta = dict(**work.meta, exp_mode=directory, cases_selected=selected, execution="live_full_question",
                inference_workers=INFERENCE, judge_workers=JUDGE, readonly_graphs=True, graph_snapshots=graph_hash,
                judge_namespace=cache.namespace, code_sha256=code, b_exemption=True, compact_calls=True,
                event_mode=event_mode, tool_dedup=True, zero_new_stop=True, zero_hit_guard_v2=guard)
    if control is not None:
        if control not in HISTORICAL or control != directory or guard or ranker is not None:
            raise ValueError("Invalid control configuration")
        meta.update(control=control, b_exemption=False, compact_calls=control == "v4_route1",
                    tool_dedup=control == "v4_route1", zero_new_stop=False)
    if output.resolve() != output:
        raise ValueError(f"Refusing a redirected output directory: {output}")
    manifest = output / "run.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != meta:
            raise ValueError(f"Cannot resume {directory}: metadata differs")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Cannot resume {directory}: nonempty directory without a manifest")
        write_json(manifest, meta)
    if work.graph_hash() != graph_hash:
        raise ValueError("Read-only graph inventory changed before inference")
    trace_path = output / "traces.jsonl"
    done = records(trace_path)
    if not done.keys() <= set(ids) or any(row.get("exp_mode") != directory for row in done.values()):
        raise ValueError(f"Unexpected trace rows: {directory}")
    pending = [case for case in cases if case["id"] not in done]
    print(f"{directory}: {len(pending)}/{len(cases)} pending; inference={INFERENCE}, Judge={JUDGE}", flush=True)
    work.load(pending)

    def answer(case):
        trace = InferenceTrace(case, directory)
        graph = work.graphs[case["history"]]
        policy, configure = None, None
        if control == "v3_ab":
            from agent.stage3 import Stage3Policy

            policy = Stage3Policy(control, case["query"], graph, work.runner.encode, trace)
        elif control == "v4_route1":
            from agent.stage4 import Stage4Policy

            policy = Stage4Policy(case["query"], graph, work.runner.encode, trace, route1=True, dedup=True)
            configure = policy.mechanical.install
        elif control is None:
            policy = Stage5Policy(case["query"], graph, work.runner.encode, trace, bge=ranker,
                                  bge_question=case["question"], zero_hit_guard_v2=guard)
            configure = policy.mechanical.install
        prediction, support = work.runner.cuehop(case, graph, work.vectors[case["id"]], trace=trace,
                                                  stage3=policy, configure_llm=configure)
        row = trace.finalize(prediction, support or [])
        if not isinstance(prediction, str) or not prediction.strip() or row["total_tokens"] is None or not row["rounds"]:
            raise ValueError("Incomplete inference trace")
        return row

    failures, started = [], perf_counter()
    with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
        jobs = {pool.submit(answer, case): case["id"] for case in pending}
        for job in as_completed(jobs):
            qid = jobs[job]
            try:
                row = job.result()
            except Exception as exc:
                failures.append(qid)
                print(f"{directory} {qid}: {type(exc).__name__}", flush=True)
            else:
                append(trace_path, row)
                done[qid] = row
                print(f"{directory}: {len(done)}/{len(cases)} {qid} ({row['latency_sec']:.1f}s)", flush=True)
    if pending:
        append(output / "inference_batches.jsonl", dict(pending=len(pending), completed=len(pending) - len(failures),
                                                        wall_sec=perf_counter() - started, failed=failures))
    if work.graph_hash() != graph_hash:
        raise ValueError("Read-only graph inventory changed during inference")
    if failures:
        raise RuntimeError(f"{directory}: {len(failures)} failed inference jobs; rerun the same sequence to resume")
    pred_path = output / "predictions.jsonl"
    present = records(pred_path)
    pred = {q: work.prediction(done[q]) for q in selected}
    if any(pred.get(q) != row for q, row in present.items()):
        raise ValueError(f"Predictions differ from traces: {directory}")
    for q, row in pred.items():
        if q not in present:
            append(pred_path, row)
    scores = judge_subset(cases, pred, work.old["rag"], output, cache, JUDGE)
    return done, scores


def sequence(work, cache, selected, old_scores, state, publish, ranker, *, code=None):
    graph_hash = work.graph_hash()
    code = code or code_fingerprint()

    def run(arm, ids, event_mode, *, guard=False):
        state.update(status="running", reason=f"正在执行 {arm}")
        publish()
        trace, scores = live(work, cache, arm, ids, event_mode=event_mode,
                             ranker=ranker if event_mode == ARMS[1] else None, guard=guard,
                             graph_hash=graph_hash, code=code)
        stats = summarize(trace, scores, ids, cat1=selected["cat1"], regressions=selected["regressions"])
        if stats["traced"] != len(ids) or stats["scored"] != len(ids):
            raise ValueError(f"Incomplete result: {arm}")
        write_json(work.root / arm / "summary.json", stats)
        return trace, scores, stats

    for arm in ARMS:
        _, _, state["smoke1"][arm] = run(arm, selected["smoke1"], arm)
    winner, state["gates"]["smoke1"] = smoke1_gate(state["smoke1"])
    state["winner"] = winner
    if not winner:
        state.update(status="stopped_smoke1", reason="冒烟 1 未过线；未运行冒烟 2 或 191 题全量。")
        return 3

    trace, scores, stats = run("v5a_abs_smoke", selected["abs"], winner, guard=True)
    items = []
    for q in selected["abs"]:
        row, grade = trace[q], scores[q]["cuehop"]
        items.append(dict(id=q, triggered=q in stats["zero_hit_ids"], prediction=row["prediction"],
                          reference=work.cases[q]["answer"], score=grade["score"], reason=grade["reason"],
                          steps=row["n_steps"], tokens=row["total_tokens"]))
    state["smoke2"] = dict(stats=stats, items=items)
    state["gates"]["smoke2"] = smoke2_gate(items)
    if not all(state["gates"]["smoke2"].values()):
        state.update(status="stopped_smoke2", reason="冒烟 2 未过线；未运行 191 题全量。")
        return 4

    _, scores, stats = run("v5a_base", list(work.cases), winner, guard=True)
    groups = splits(work.cases, scores)
    state["full"]["v5a_base"], state["splits"]["v5a_base"] = stats, groups
    state["gates"]["full"] = full_gate(stats, groups)
    before = old_scores["v3_ab"]
    delta = {q: scores[q]["cuehop"]["score"] - before[q]["cuehop"]["score"] for q in work.cases}
    state["flips"] = dict(fixed=[q for q in delta if delta[q] > 0], regressed=[q for q in delta if delta[q] < 0])
    passed = all(state["gates"]["full"].values())
    state.update(status="complete", reason="191 题端到端实跑完成；" + ("观察线全部达到。" if passed else "部分观察线未达到。"))
    return 0


def checked_workload(root, cases):
    work = LiveWorkload(INFERENCE)
    graph_hash = work.graph_hash()
    if work.cases != cases or len(work.sources) != 141:
        raise ValueError("Unexpected workload or graph inventory size")
    for arm in HISTORICAL:
        archived = json.loads((root / arm / "run.json").read_text())
        if not archived.get("readonly_graphs") or archived.get("graph_snapshots") != graph_hash:
            raise ValueError(f"Graph inventory does not match {arm}")
    for hid, (sessions, dataset, _) in work.sources.items():
        work.runner.graph(hid, sessions, dataset, None, read_only=True)
    if graph_hash != work.graph_hash():
        raise ValueError("Graph inventory changed while validating original snapshots")
    return work


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("sequence", "preflight"))
    args = cli.parse_args(argv)
    root = ROOT / "result" / PACK
    with lock(root / ".phase5.lock"):
        pack, cases, namespace, traces, scores = historical(root)
        selected = selection(cases, traces, scores)

        def baseline(arm, ids):
            return summarize(traces[arm], scores[arm], ids,
                             cat1=selected["cat1"], regressions=selected["regressions"])

        state = dict(status="preflight", selection=selected, winner=None, judge_namespace=namespace,
                     inference_workers=INFERENCE, judge_workers=JUDGE, smoke2=None, flips=None, gates={},
                     smoke1={**{arm: baseline(arm, selected["smoke1"]) for arm in HISTORICAL[1:]},
                             **dict.fromkeys(ARMS)},
                     full={**{arm: baseline(arm, list(cases)) for arm in HISTORICAL}, "v5a_base": None},
                     splits={arm: splits(cases, scores[arm]) for arm in HISTORICAL})

        def publish():
            write_json(root / "v5a_summary.json", state)
            (root / "v5a_report.md").write_text(render(state), encoding="utf-8")

        no_publish = args.action == "preflight" and (root / "v5a_summary.json").exists()
        try:
            state["graphs"] = preflight_graphs(pack, cases)
            missing = state["graphs"]["missing"]
            if missing:
                state.update(status="blocked_preflight", reason=f"原始只读底图缺失 {len(missing)}/141；未调用推理或 Judge。")
                return 2
            work = checked_workload(root, cases)
            if not (MODEL_DIR / "model.safetensors").is_file():
                raise FileNotFoundError(MODEL_DIR / "model.safetensors")
            if args.action == "preflight":
                state.update(status="preflight_passed", reason="141 份底图与历史指纹和正文一致；未调用推理或 Judge。")
                return 0

            from agent.stage5 import BGEEventRanker

            with lock(root / ".phase4.lock"):
                cache = JudgeCache(root, namespace)
                return sequence(work, cache, selected, scores, state, publish, BGEEventRanker(MODEL_DIR))
        except (Exception, SystemExit) as exc:
            state.update(status="interrupted", reason=str(exc))
            raise
        finally:
            if not no_publish:
                publish()
            print(f"{state['status']}: {state.get('reason', '')}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
