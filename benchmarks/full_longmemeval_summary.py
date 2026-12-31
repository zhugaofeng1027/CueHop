"""Summary, pairwise matrix, six-bucket tokens and mechanism audits for the
full LongMemEval-S runs.  Pure post-processing: no model or API calls."""

import argparse
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

from benchmarks.full_longmemeval import (
    ARM, CATEGORIES, DATA_SHA, INFERENCE, JUDGE, SPLIT_ROOT, code_fingerprint,
    load_pack, policy_config, read_selection, sha256_file, smoke_ids,
)
from benchmarks.mini import ROOT, records, write_json
from benchmarks.mini_data import fingerprint
from benchmarks.phase5_report import BUCKETS
from benchmarks.stage1_ledger import classify
from common.utils import extract_final_answer_fallback, extract_json_from_content


GROUPS = (
    ("overall", lambda c: True),
    ("answerable", lambda c: not c["is_abs"]),
    ("unanswerable_abs", lambda c: c["is_abs"]),
    ("single-session-user", lambda c: c["category"] == "single-session-user"),
    ("single-session-assistant", lambda c: c["category"] == "single-session-assistant"),
    ("single-session-preference", lambda c: c["category"] == "single-session-preference"),
    ("multi-session", lambda c: c["category"] == "multi-session"),
    ("temporal-reasoning", lambda c: c["category"] == "temporal-reasoning"),
    ("knowledge-update", lambda c: c["category"] == "knowledge-update"),
    ("non_preference", lambda c: c["category"] != "single-session-preference"),
)


def safe_records(path):
    path = Path(path)
    return records(path) if path.is_file() else {}


def safe_lines(path):
    path = Path(path)
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def mean(values):
    values = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return sum(values) / len(values) if values else None


def pct(num, den):
    return 100.0 * num / den if den else None


def fmt(value, kind="int"):
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value:.2f}%"
    if kind == "float":
        return f"{value:.2f}"
    if kind == "int":
        return f"{value:,.0f}"
    return str(value)


def arm_present(output, arm):
    return (output / arm / "predictions.jsonl").is_file() and (output / f"scores_{arm}.jsonl").is_file()


def load_arm(output, arm, case_ids):
    preds = safe_records(output / arm / "predictions.jsonl")
    scores = safe_records(output / f"scores_{arm}.jsonl")
    if not preds or not scores:
        return None
    missing = [qid for qid in case_ids if qid not in preds or qid not in scores]
    if missing:
        return dict(predictions=preds, scores=scores, missing=missing)
    return dict(predictions=preds, scores=scores, missing=[])


def group_scores(cases, score_map, groups=GROUPS):
    out = {}
    for name, predicate in groups:
        ids = [c["id"] for c in cases if predicate(c)]
        correct = sum(int(score_map[qid]["score"]) for qid in ids if qid in score_map)
        out[name] = dict(n=len(ids), correct=correct, acc=correct / len(ids) if ids else None)
    return out


def trace_stats(traces, ids):
    rows = [traces[qid] for qid in ids if qid in traces]
    def values(key, compute=None):
        vals = []
        for r in rows:
            v = compute(r) if compute else r.get(key)
            if isinstance(v, (int, float)) and math.isfinite(v):
                vals.append(v)
        return vals
    total_tokens = values("total_tokens", lambda r: r.get("total_tokens") if r.get("total_tokens") is not None else
                          ((r.get("prompt_tokens") or 0) + (r.get("completion_tokens") or 0)
                           if r.get("prompt_tokens") is not None and r.get("completion_tokens") is not None else None))
    return dict(
        questions=len(rows),
        steps_per_question=mean(values("n_steps")),
        calls_per_question=mean(values("n_llm_calls")),
        prompt_tokens_per_question=mean(values("prompt_tokens")),
        completion_tokens_per_question=mean(values("completion_tokens")),
        total_tokens_per_question=mean(total_tokens),
        latency_sec_per_question=mean(values("latency_sec")),
    )


def rag_stats(preds, ids):
    rows = [preds[qid] for qid in ids if qid in preds]
    return dict(
        questions=len(rows),
        steps_per_question=0.0,
        calls_per_question=1.0 if rows else None,
        prompt_tokens_per_question=mean([r.get("prompt_tokens") for r in rows]),
        completion_tokens_per_question=mean([r.get("completion_tokens") for r in rows]),
        total_tokens_per_question=mean([r.get("total_tokens") for r in rows]),
        latency_sec_per_question=mean([r.get("latency_sec") for r in rows]),
    )


def batch_wall(path):
    rows = safe_lines(path)
    return sum(r.get("wall_sec") or 0 for r in rows), len(rows)


def graph_build_stats(pack, cases, output):
    histories = {c["history"] for c in cases}
    usage = [r for r in safe_lines(SPLIT_ROOT / "graph_build_usage.jsonl")
             if r.get("history") in histories]
    walls = [r for r in safe_lines(SPLIT_ROOT / "graph_build_wall.jsonl")
             if r.get("history") in histories and r.get("status") == "built"]
    batches = safe_lines(SPLIT_ROOT / "graph_build_batches.jsonl")
    total_batches = [b for b in batches if b.get("completed", 0) > 0]
    prompt = sum(r.get("prompt_tokens") or 0 for r in usage
                 if isinstance(r.get("prompt_tokens"), int))
    completion = sum(r.get("completion_tokens") or 0 for r in usage
                     if isinstance(r.get("completion_tokens"), int))
    total = sum(r.get("total_tokens") or 0 for r in usage
                if isinstance(r.get("total_tokens"), int))
    tokens_complete = all(r.get("usage_complete") for r in usage) if usage else False
    return dict(
        histories_needed=len(histories),
        graphs_built_rows=len(walls),
        sessions_with_usage=len(usage),
        sessions_expected=sum(len(pack["histories"][h]) for h in histories),
        prompt_tokens=prompt if tokens_complete else None,
        completion_tokens=completion if tokens_complete else None,
        total_tokens=total if tokens_complete else None,
        usage_complete=tokens_complete,
        graph_bytes_total=sum(r.get("graph_bytes") or 0 for r in walls),
        session_cache_bytes_total=sum(r.get("session_cache_bytes") or 0 for r in walls),
        wall_clock_sec=sum(b.get("wall_sec") or 0 for b in total_batches),
        worker_wall_sec=sum(r.get("wall_sec") or 0 for r in walls),
        graph_mean_wall_sec=mean([r.get("wall_sec") for r in walls]),
        graph_max_wall_sec=max([r.get("wall_sec") for r in walls], default=None),
        batch_rows=len(total_batches),
    )


def token_bucket_stats(traces, ids):
    grouped = defaultdict(list)
    for qid in ids:
        tr = traces.get(qid)
        if tr is None:
            continue
        calls = tr.get("calls") or []
        rounds = tr.get("rounds") or []
        indices = [r for r in rounds if type(r.get("llm_call_index")) is int]
        safe_calls = [c if c.get("input") is not None else {**c, "input": []} for c in calls]
        labels = {i: name for name, bucket in classify(dict(calls=safe_calls, rounds=indices)).items()
                  for i in bucket}
        for r in indices:
            if r.get("answer_revision"):
                labels[r["llm_call_index"]] = "answer_round_later"
        for i, call in enumerate(calls):
            label = call.get("mechanical_kind") or labels.get(i)
            grouped[label if label in BUCKETS else "unbucketed"].append(call)

    def usage_stat(calls):
        prompt = completion = total = 0
        complete = True
        for call in calls:
            usage = call.get("usage") or {}
            p, c = usage.get("prompt_tokens"), usage.get("completion_tokens")
            t = usage.get("total_tokens")
            if isinstance(p, int):
                prompt += p
            else:
                complete = False
            if isinstance(c, int):
                completion += c
            else:
                complete = False
            if isinstance(t, int):
                total += t
            elif isinstance(p, int) and isinstance(c, int):
                total += p + c
            else:
                complete = False
        n = len(ids)
        return dict(n_llm_calls=len(calls),
                    calls_per_question=len(calls) / n if n else None,
                    prompt_tokens_per_question=(prompt / n) if complete and n else None,
                    completion_tokens_per_question=(completion / n) if complete and n else None,
                    total_tokens_per_question=(total / n) if complete and n else None)

    result = {bucket: usage_stat(grouped[bucket]) for bucket in (*BUCKETS, "unbucketed")}
    result["_total"] = usage_stat([c for b in result for c in grouped[b]])
    return result


def pairwise(cases, first_scores, second_scores, groups=GROUPS):
    out = {}
    for name, predicate in groups:
        ids = [c["id"] for c in cases if predicate(c)
               and c["id"] in first_scores and c["id"] in second_scores]
        counts = Counter(n=len(ids), both_correct=0, both_wrong=0,
                         mragent_only=0, cuehop_only=0)
        for qid in ids:
            a = int(first_scores[qid]["score"])
            b = int(second_scores[qid]["score"])
            if a and b:
                counts["both_correct"] += 1
            elif a:
                counts["cuehop_only"] += 1
            elif b:
                counts["mragent_only"] += 1
            else:
                counts["both_wrong"] += 1
        out[name] = dict(counts)
    return out


def final_call_content(trace):
    calls = trace.get("calls") or []
    for call in reversed(calls):
        responses = call.get("response") or []
        if responses:
            content = responses[-1].get("content")
            if isinstance(content, str):
                return content
    return ""


def parser_audit(traces, ids):
    sources = Counter()
    literal = Counter()
    rescued_ids, without_mode_ids, overwritten_ids, mismatch_ids = [], [], [], []
    literal_ids = []
    for qid in ids:
        trace = traces.get(qid)
        if trace is None:
            continue
        pred = trace.get("prediction")
        pred = pred.strip() if isinstance(pred, str) else pred
        raw = final_call_content(trace)
        parsed = None
        try:
            parsed = extract_json_from_content(raw)
        except Exception:
            parsed = None
        fallback = extract_final_answer_fallback(raw)
        has_json_answer = (isinstance(parsed, dict) and isinstance(parsed.get("answer"), str)
                           and bool(parsed["answer"].strip()))
        standard = has_json_answer and parsed.get("mode") == "answer"
        if standard and pred == parsed["answer"].strip():
            source = "json_standard"
        elif has_json_answer and pred == parsed["answer"].strip():
            source = "json_answer_without_mode"
            without_mode_ids.append(qid)
        elif (not raw.strip() or "<｜DSML｜" in raw):
            source = "safe_refusal_empty_or_dsml" if pred == "no information available" else "empty_or_dsml_other"
        elif parsed is None and pred == fallback.get("answer"):
            if pred == "no information available":
                source = "fallback_refusal_natural_text"
            else:
                source = "fallback_plain_text_rescued"
                rescued_ids.append(qid)
        elif pred == "no information available" and isinstance(parsed, dict):
            source = "json_refusal"
        elif pred == "no information available":
            source = "literal_no_info_other"
        else:
            source = "other_prediction_mismatch"
            mismatch_ids.append(qid)
        # Regression: the final round had a usable natural-language / JSON answer,
        # yet the recorded prediction became the literal refusal.
        usable_text = (bool(raw.strip()) and "<｜DSML｜" not in raw
                       and (fallback.get("answer") != "no information available"
                            or has_json_answer and parsed["answer"].strip() != "no information available"))
        if pred == "no information available" and usable_text and parsed is None:
            overwritten_ids.append(qid)
            source = "overwritten_natural_answer_regression"
        sources[source] += 1
        if pred == "no information available":
            literal[source] += 1
            literal_ids.append(qid)
    return dict(
        questions=len([q for q in ids if q in traces]),
        sources=dict(sources),
        literal_no_info_total=len(literal_ids),
        literal_no_info_sources=dict(literal),
        fallback_plain_text_rescued=sorted(rescued_ids),
        json_answer_without_mode=sorted(without_mode_ids),
        overwritten_natural_answer_regression=sorted(overwritten_ids),
        prediction_mismatch=sorted(mismatch_ids),
    )


def mechanism_audit(cases, cuehop_traces, mragent_traces, cuehop_scores, mragent_scores):
    case_by_id = {c["id"]: c for c in cases}
    abs_ids = [c["id"] for c in cases if c["is_abs"]]
    normal_ids = [c["id"] for c in cases if not c["is_abs"]]

    guard_ids = []
    guard_detail = {}
    for qid, trace in cuehop_traces.items():
        events = [e for e in (trace.get("interventions") or [])
                  if e.get("kind") == "v5_zero_hit_guard"]
        triggered = any(e.get("triggered") is True for e in events)
        guard_detail[qid] = dict(triggered=triggered, events=events)
        if triggered:
            guard_ids.append(qid)
    guard_set = set(guard_ids)

    def guard_summary(ids):
        triggered = [q for q in ids if q in guard_set]
        cue_correct = sum(int(cuehop_scores[q]["score"]) for q in triggered if q in cuehop_scores)
        mar_correct = sum(int(mragent_scores[q]["score"]) for q in triggered if q in mragent_scores)
        cue_tokens = mean([cuehop_traces[q].get("total_tokens") for q in triggered if q in cuehop_traces])
        mar_tokens = mean([mragent_traces[q].get("total_tokens") for q in triggered if q in mragent_traces])
        return dict(
            n=len(ids), triggered=len(triggered), trigger_rate=len(triggered) / len(ids) if ids else None,
            triggered_ids=sorted(triggered),
            triggered_cuehop_correct=cue_correct, triggered_mragent_correct=mar_correct,
            triggered_cuehop_tokens_mean=cue_tokens, triggered_mragent_tokens_mean=mar_tokens,
            token_delta_pct=pct(mar_tokens - cue_tokens, mar_tokens) if cue_tokens and mar_tokens else None,
        )

    normal_triggered = [q for q in normal_ids if q in guard_set]
    false_trigger_kills = [q for q in normal_triggered
                           if q in cuehop_scores and cuehop_scores[q]["score"] == 0]
    false_trigger_regressions = [q for q in normal_triggered
                                 if q in cuehop_scores and q in mragent_scores
                                 and cuehop_scores[q]["score"] < mragent_scores[q]["score"]]
    guard = dict(
        abs=guard_summary(abs_ids), answerable=guard_summary(normal_ids),
        false_trigger_ids=sorted(normal_triggered),
        false_trigger_rate=(len(normal_triggered) / len(normal_ids)) if normal_ids else None,
        false_trigger_wrong_ids=sorted(false_trigger_kills),
        false_trigger_regression_ids=sorted(false_trigger_regressions),
    )

    stop_ids, stop_steps = [], {}
    for qid, trace in cuehop_traces.items():
        events = [e for e in (trace.get("interventions") or []) if e.get("kind") == "v5_zero_new_stop"]
        if events:
            stop_ids.append(qid)
            stop_steps[qid] = events[0].get("step")
    deltas = []
    for qid in stop_ids:
        if qid in cuehop_scores and qid in mragent_scores:
            deltas.append(int(cuehop_scores[qid]["score"]) - int(mragent_scores[qid]["score"]))
    stop = dict(
        triggered=len(stop_ids), triggered_ids=sorted(stop_ids),
        mean_steps=mean([cuehop_traces[q].get("n_steps") for q in stop_ids]),
        mean_steps_at_stop=mean([stop_steps[q] for q in stop_ids]),
        delta_vs_mragent=sum(deltas), wins=sum(1 for d in deltas if d > 0),
        losses=sum(1 for d in deltas if d < 0), ties=sum(1 for d in deltas if d == 0),
    )
    return dict(zero_hit_guard=guard, zero_new_stop=stop)


def build_smoke_gate(pack, run_dir, cases, cuehop_scores, mragent_scores, pref):
    histories = {c["history"] for c in cases}
    walls = [r for r in safe_lines(SPLIT_ROOT / "graph_build_wall.jsonl")
             if r.get("history") in histories and r.get("status") == "built"]
    usage = [r for r in safe_lines(SPLIT_ROOT / "graph_build_usage.jsonl")
             if r.get("history") in histories]
    batches = [r for r in safe_lines(SPLIT_ROOT / "graph_build_batches.jsonl")
               if r.get("tag") == run_dir.name and r.get("completed", 0) > 0]
    disk_free = shutil.disk_usage(SPLIT_ROOT).free / 1024 ** 3
    graph_bytes = sum(r.get("graph_bytes") or 0 for r in walls)
    session_bytes = sum(r.get("session_cache_bytes") or 0 for r in walls)
    n_hist = len(histories)
    scale = 500 / n_hist if n_hist else 0
    est_graph_gb = (graph_bytes + session_bytes) * scale / 1024 ** 3
    sessions = sum(r.get("sessions") or 0 for r in walls)
    tokens = sum(r.get("total_tokens") or 0 for r in usage)
    wall_clock = sum(b.get("wall_sec") or 0 for b in batches)
    # Serialized BGE encode time per graph from consecutive ready timestamps
    ready_ts = sorted(r.get("ts") for r in safe_lines(SPLIT_ROOT / "disk_monitor.jsonl")
                      if r.get("history") in histories)
    deltas = [b - a for a, b in zip(ready_ts, ready_ts[1:]) if 5 <= (b - a) <= 400]
    encode_sec = (sum(deltas) / len(deltas)) if deltas else None
    session_wall_mean = mean([r.get("wall_sec") for r in usage])
    api_parallel_est = (sessions * session_wall_mean / INFERENCE) if session_wall_mean else None
    est_full_wall = None
    if encode_sec is not None:
        est_full_wall = max(500 * encode_sec, (api_parallel_est or 0) * scale)
    assistant_ids = [c["id"] for c in cases if c["category"] == "single-session-assistant"]
    assistant_ok = {qid: (cuehop_scores.get(qid, {}).get("score"),
                          mragent_scores.get(qid, {}).get("score")) for qid in assistant_ids}
    abs_ids = [c["id"] for c in cases if c["is_abs"]]
    normal_ids = [c["id"] for c in cases if not c["is_abs"]]
    return dict(
        histories=n_hist, sessions=sessions, usage_rows=len(usage),
        graph_bytes_total=graph_bytes, session_cache_bytes_total=session_bytes,
        graph_gb_per_sample=(graph_bytes + session_bytes) / n_hist / 1024 ** 3 if n_hist else None,
        estimated_500_graphs_gb=est_graph_gb,
        disk_free_gb=disk_free,
        estimated_share_of_free=est_graph_gb / disk_free if disk_free else None,
        disk_gate_ok=est_graph_gb <= 0.75 * disk_free,
        tokens_total=tokens, tokens_per_sample=tokens / n_hist if n_hist else None,
        estimated_500_tokens=tokens * scale,
        session_wall_mean_sec=session_wall_mean,
        encode_sec_per_graph_est=encode_sec,
        estimated_500_wall_sec=est_full_wall,
        wall_clock_sec=wall_clock,
        estimated_500_wall_hours=(est_full_wall or 0) / 3600,
        assistant_cases=assistant_ok,
        assistant_ok=all(v[0] == 1 for v in assistant_ok.values() if v[0] is not None) if assistant_ok else None,
        abs_ids=abs_ids, normal_ids=normal_ids,
    )


def build_report(run_name, write_top_level=False):
    pack = load_pack(verify_sha=False)
    output = SPLIT_ROOT / run_name
    if not output.exists():
        raise SystemExit(f"Run output not found: {output}")
    manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))
    selected_ids = None
    all_cases = pack["cases"]
    if manifest["cases_selected"] != len(pack["cases"]):
        # Recover selected cases by id hash is not invertible; use traces/predictions order.
        # The smoke slice is deterministic.
        if run_name == "smoke10":
            selected_ids = smoke_ids(pack)
        else:
            present = set()
            for arm in ("cuehop", "mragent", "rag"):
                present |= set(safe_records(output / arm / "predictions.jsonl"))
            selected_ids = [c["id"] for c in all_cases if c["id"] in present]
    else:
        selected_ids = [c["id"] for c in all_cases]
    cases = [c for c in all_cases if c["id"] in set(selected_ids)]
    case_by_id = {c["id"]: c for c in cases}

    arms = {}
    for arm in ("cuehop", "mragent", "rag", "a-mem", "mem0", "langmem"):
        loaded = load_arm(output, arm, selected_ids)
        if loaded:
            arms[arm] = loaded
    if "cuehop" not in arms:
        raise SystemExit(f"No CueHop predictions/scores in {output}")

    # scores map
    score_maps = {arm: {qid: row for qid, row in data["scores"].items()} for arm, data in arms.items()}
    table = {}
    for arm, data in arms.items():
        table[arm] = group_scores(cases, score_maps[arm])

    # Efficiency
    trace_arms = {}
    for arm in ("cuehop", "mragent"):
        traces = safe_records(output / arm / "traces.jsonl")
        if traces:
            trace_arms[arm] = trace_stats(traces, selected_ids)
            wall, batches = batch_wall(output / arm / "batches.jsonl")
            trace_arms[arm]["qa_wall_clock_sec"] = wall
            trace_arms[arm]["qa_batches"] = batches
    for ext in ("a-mem", "mem0", "langmem"):
        if ext in arms:
            rows = [arms[ext]["predictions"][qid] for qid in selected_ids if qid in arms[ext]["predictions"]]
            trace_arms[ext] = dict(
                questions=len(rows), steps_per_question=0.0,
                calls_per_question=1.0 if rows else None,
                prompt_tokens_per_question=mean([r.get("prompt_tokens") for r in rows]),
                completion_tokens_per_question=mean([r.get("completion_tokens") for r in rows]),
                total_tokens_per_question=mean([r.get("total_tokens") for r in rows]),
                latency_sec_per_question=mean([r.get("latency_sec") for r in rows]),
            )
    if "rag" in arms:
        rs = rag_stats(arms["rag"]["predictions"], selected_ids)
        index_rows = safe_lines(output / "rag" / "index_build.jsonl")
        rs["index_wall_sec"] = sum(r.get("wall_sec") or 0 for r in index_rows)
        rs["index_cached_histories"] = sum(bool(r.get("cached")) for r in index_rows)
        rs["index_histories"] = len(index_rows)
        rs["index_chunks_mean"] = mean([r.get("chunks") for r in index_rows])
        wall, batches = batch_wall(output / "rag" / "batches.jsonl")
        rs["qa_wall_clock_sec"] = wall
        rs["qa_batches"] = batches
        trace_arms["rag"] = rs
    eff = dict(arms=trace_arms)
    if "mragent" in trace_arms:
        mar = trace_arms["mragent"]
        for arm in ("cuehop", "rag"):
            if arm in trace_arms and trace_arms[arm].get("total_tokens_per_question") and mar.get("total_tokens_per_question"):
                trace_arms[arm]["total_tokens_delta_vs_mragent_pct"] = pct(
                    trace_arms[arm]["total_tokens_per_question"] - mar["total_tokens_per_question"],
                    mar["total_tokens_per_question"])
            if arm in trace_arms and trace_arms[arm].get("latency_sec_per_question") and mar.get("latency_sec_per_question"):
                trace_arms[arm]["latency_delta_vs_mragent_pct"] = pct(
                    trace_arms[arm]["latency_sec_per_question"] - mar["latency_sec_per_question"],
                    mar["latency_sec_per_question"])
    eff["graph_build"] = graph_build_stats(pack, cases, output)

    # Pairwise matrix and six buckets
    pair = None
    if "cuehop" in arms and "mragent" in arms:
        pair = pairwise(cases, score_maps["cuehop"], score_maps["mragent"])
    buckets = None
    if "cuehop" in arms:
        cue_tr = safe_records(output / "cuehop" / "traces.jsonl")
        buckets = {"cuehop": token_bucket_stats(cue_tr, selected_ids)}
        if "mragent" in arms:
            mar_tr = safe_records(output / "mragent" / "traces.jsonl")
            buckets["mragent"] = token_bucket_stats(mar_tr, selected_ids)

    # Mechanism audits
    cue_tr = safe_records(output / "cuehop" / "traces.jsonl")
    mar_tr = safe_records(output / "mragent" / "traces.jsonl")
    cue_scores = score_maps.get("cuehop", {})
    mar_scores = score_maps.get("mragent", {})
    mech = mechanism_audit(cases, cue_tr, mar_tr, cue_scores, mar_scores)
    parser = {"cuehop": parser_audit(cue_tr, selected_ids)}
    if mar_tr:
        parser["mragent"] = parser_audit(mar_tr, selected_ids)

    # Smoke gate
    smoke_gate = None
    if run_name == "smoke10":
        smoke_gate = build_smoke_gate(pack, output, cases, cue_scores, mar_scores, None)
        smoke_gate["normal_guard_triggers"] = len(mech["zero_hit_guard"]["false_trigger_ids"])
        smoke_gate["abs_guard_triggers"] = mech["zero_hit_guard"]["abs"]["triggered"]
        smoke_gate["abs_guard_ok"] = smoke_gate["abs_guard_triggers"] >= 1
        smoke_gate["parser_regressions"] = len(parser["cuehop"]["overwritten_natural_answer_regression"])
        if "mragent" in parser:
            smoke_gate["parser_regressions"] += len(parser["mragent"]["overwritten_natural_answer_regression"])
        smoke_gate["gate_ok"] = bool(
            smoke_gate["disk_gate_ok"]
            and smoke_gate["assistant_ok"]
            and smoke_gate["normal_guard_triggers"] == 0
            and smoke_gate["abs_guard_ok"]
            and smoke_gate["parser_regressions"] == 0
        )

    # Stage 3 estimates if present
    stage3 = None
    for path in (SPLIT_ROOT / "stage3_dryrun" / "estimates.json",
                 SPLIT_ROOT / "stage3_dryrun" / "estimates_table.json"):
        if path.is_file():
            stage3 = json.loads(path.read_text(encoding="utf-8"))
            break
    free_now = shutil.disk_usage(SPLIT_ROOT).free / 1024 ** 3
    disk_info = dict(df_free_gb=free_now, result_root=str(SPLIT_ROOT),
                     cache_manifest=str(SPLIT_ROOT / "graph_manifest.json"))

    summary = dict(
        run_name=run_name, generated_at=datetime.now().isoformat(timespec="seconds"),
        benchmark="full-longmemeval", n_cases=len(cases), config=policy_config(ARM),
        manifest=manifest, selection=read_selection(), code_sha256=code_fingerprint(),
        dataset_sha256=DATA_SHA, table=table, efficiency=eff,
        pairwise_cuehop_vs_mragent=pair, token_buckets=buckets,
        mechanism_audit=mech, parser_audit=parser, smoke_gate=smoke_gate,
        stage3_estimates=stage3, disk=disk_info,
    )
    write_json(output / "summary.json", summary)
    markdown = render_markdown(summary, cases)
    (output / "summary_report.md").write_text(markdown, encoding="utf-8")
    if write_top_level:
        write_json(SPLIT_ROOT / "summary_table.json", summary)
        (SPLIT_ROOT / "summary_report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return summary


def cell(group, name):
    row = group.get(name)
    if not row:
        return "—"
    return f"{row['correct']}/{row['n']} ({100*row['acc']:.1f}%)" if row.get("acc") is not None else f"—/{row['n']}"


def render_markdown(summary, cases):
    run_name = summary["run_name"]
    n = summary["n_cases"]
    lines = [f"# LongMemEval-S 主实验报告（run={run_name}, n={n}）", ""]
    lines.append(f"生成时间：{summary['generated_at']}；Chat：`{summary['selection']['chat']}`；"
                 f"Judge：`{summary['selection']['judge']}`；Embedding：`{Path(summary['selection']['embedding']).name}`；"
                 f"配置：`{ARM}`；代码指纹：`{summary['code_sha256'][:16]}`。")
    lines.append(f"数据 sha256：`{summary['dataset_sha256']}`；模型图共享缓存清单：`{summary['manifest']['pack_hash'][:16]}`。")
    lines.append("")

    if summary.get("smoke_gate"):
        g = summary["smoke_gate"]
        lines += ["## Stage 1 冒烟门槛", "",
                  f"- 单样本建图磁盘均值：{(g['graph_gb_per_sample'] or 0)*1024:.1f} MB；按 ×500 推算：{g['estimated_500_graphs_gb']:.2f} GB；"
                  f"当前可用 {g['disk_free_gb']:.2f} GB；占可用比例 {100*(g['estimated_share_of_free'] or 0):.2f}%"
                  f"（阈值 75%）：{'通过' if g['disk_gate_ok'] else '未通过'}",
                  f"- 建图 Token（{g['histories']} 题）：{fmt(g['tokens_total'])}；按 ×500 推算：{fmt(g['estimated_500_tokens'])}；"
                  f"估算单图 BGE 编码 {fmt(g.get('encode_sec_per_graph_est'), 'float')}s，"
                  f"×500 建图 wall 估算：{fmt(g.get('estimated_500_wall_hours'), 'float')}h",
                  f"- single-session-assistant 样本（{len(g['assistant_cases'])} 道）CueHop/MRAgent 得分：{g['assistant_cases']}；"
                  f"正常作答：{'通过' if g['assistant_ok'] else '未通过'}",
                  f"- 末轮解析器异常回退（自然语言答案被覆写为 no information available）：{g['parser_regressions']}（目标 0）",
                  f"- zero_hit_guard：正常可答题误触发 {g['normal_guard_triggers']}，_abs 触发 {g['abs_guard_triggers']}"
                  f"（{'通过' if g.get('abs_guard_ok') else '未触发，未通过'}）",
                  f"- 综合门槛：{'通过，可放行全量 500 题' if g['gate_ok'] else '未通过'}", ""]

    lines += ["## 全量主表", ""]
    header = "| Method | " + " | ".join([
        f"总体 (/{n}, %)", f"Answerable (/{summary['table']['cuehop']['answerable']['n']}, %)",
        f"Unanswerable _abs (/{summary['table']['cuehop']['unanswerable_abs']['n']}, %)",
        "single-session-user", "single-session-assistant", "single-session-preference",
        "multi-session", "temporal-reasoning", "knowledge-update",
        f"非偏好 (/{summary['table']['cuehop']['non_preference']['n']}, %)",
    ]) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join(["---:"] * 10) + " |")
    names = {"cuehop": "CueHop", "mragent": "MRAgent", "rag": "RAG",
             "a-mem": "A-MEM", "mem0": "Mem0", "langmem": "LangMem"}
    for arm in ("cuehop", "mragent", "rag", "a-mem", "mem0", "langmem"):
        if arm not in summary["table"]:
            continue
        t = summary["table"][arm]
        lines.append(f"| {names[arm]} | " + " | ".join([
            cell(t, "overall"), cell(t, "answerable"), cell(t, "unanswerable_abs"),
            cell(t, "single-session-user"), cell(t, "single-session-assistant"),
            cell(t, "single-session-preference"), cell(t, "multi-session"),
            cell(t, "temporal-reasoning"), cell(t, "knowledge-update"), cell(t, "non_preference"),
        ]) + " |")
    lines.append("")

    lines += ["## 效率", "",
              "| Arm | 探索步/题 | 调用/题 | Prompt Tok/题 | Comp Tok/题 | Total Tok/题 | Total Δ% vs MRAgent | 单题延迟(s) | 延迟 Δ% | QA wall(s) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("cuehop", "mragent", "rag", "a-mem", "mem0", "langmem"):
        st = summary["efficiency"]["arms"].get(arm)
        if not st:
            continue
        lines.append(f"| {names[arm]} | {fmt(st.get('steps_per_question'), 'float')} | "
                     f"{fmt(st.get('calls_per_question'), 'float')} | {fmt(st.get('prompt_tokens_per_question'))} | "
                     f"{fmt(st.get('completion_tokens_per_question'))} | {fmt(st.get('total_tokens_per_question'))} | "
                     f"{fmt(st.get('total_tokens_delta_vs_mragent_pct'), 'pct')} | "
                     f"{fmt(st.get('latency_sec_per_question'), 'float')} | "
                     f"{fmt(st.get('latency_delta_vs_mragent_pct'), 'pct')} | "
                     f"{fmt(st.get('qa_wall_clock_sec'), 'float')} |")
    gb = summary["efficiency"]["graph_build"]
    lines += ["", f"建图：{gb['histories_needed']} 个样本历史 / {gb['sessions_with_usage']} 个 session 实录；"
                  f"Prompt Tok {fmt(gb['prompt_tokens'])}，Comp Tok {fmt(gb['completion_tokens'])}，"
                  f"Total Tok {fmt(gb['total_tokens'])}；建图 wall time {gb['wall_clock_sec']:.1f}s（{gb['wall_clock_sec']/3600:.2f}h）；"
                  f"图缓存 {gb['graph_bytes_total']/1024**3:.2f} GB + session 缓存 {gb['session_cache_bytes_total']/1024**3:.2f} GB。",
              ""]
    if "rag" in summary["efficiency"]["arms"]:
        rs = summary["efficiency"]["arms"]["rag"]
        lines += [f"RAG 基线：索引历史 {rs.get('index_histories')} 个（缓存命中 {rs.get('index_cached_histories')}），"
                  f"索引构建总耗时 {rs.get('index_wall_sec'):.1f}s，平均 chunk 数 {fmt(rs.get('index_chunks_mean'), 'float')}；"
                  f"QA 阶段 wall time {rs.get('qa_wall_clock_sec'):.1f}s。", ""]

    if summary.get("pairwise_cuehop_vs_mragent"):
        lines += ["## CueHop vs MRAgent 逐题配对胜负矩阵", "",
                  "| 切片 | n | both_correct | both_wrong | mragent_only | cuehop_only |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, _ in GROUPS:
            row = summary["pairwise_cuehop_vs_mragent"].get(name)
            if row:
                lines.append(f"| {name} | {row['n']} | {row['both_correct']} | {row['both_wrong']} | "
                             f"{row['mragent_only']} | {row['cuehop_only']} |")
        lines.append("")

    if summary.get("token_buckets"):
        lines += ["## 六桶 Token 对比（每题均值）", "",
                  "| 桶 | CueHop 调用 | CueHop Prompt | CueHop Comp | CueHop Total | MRAgent 调用 | MRAgent Prompt | MRAgent Comp | MRAgent Total |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        cb = summary["token_buckets"].get("cuehop", {})
        mb = summary["token_buckets"].get("mragent", {})
        for bucket in (*BUCKETS, "unbucketed"):
            c = cb.get(bucket, {})
            m = mb.get(bucket, {})
            lines.append(f"| {bucket} | {fmt(c.get('calls_per_question'), 'float')} | "
                         f"{fmt(c.get('prompt_tokens_per_question'))} | {fmt(c.get('completion_tokens_per_question'))} | "
                         f"{fmt(c.get('total_tokens_per_question'))} | {fmt(m.get('calls_per_question'), 'float')} | "
                         f"{fmt(m.get('prompt_tokens_per_question'))} | {fmt(m.get('completion_tokens_per_question'))} | "
                         f"{fmt(m.get('total_tokens_per_question'))} |")
        lines.append("")

    if summary.get("mechanism_audit"):
        ma = summary["mechanism_audit"]
        g = ma["zero_hit_guard"]
        lines += ["## 核心机制审计", "", "### zero_hit_guard", "",
                  f"- _abs (/{g['abs']['n']})：触发 {g['abs']['triggered']} 题（{fmt(100*g['abs']['trigger_rate'] if g['abs']['trigger_rate'] is not None else None, 'pct')}），"
                  f"触发题 CueHop {g['abs']['triggered_cuehop_correct']}/{g['abs']['triggered']}，"
                  f"MRAgent {g['abs']['triggered_mragent_correct']}/{g['abs']['triggered']}，"
                  f"Token 降幅 {fmt(g['abs']['token_delta_pct'], 'pct')}（CueHop {fmt(g['abs']['triggered_cuehop_tokens_mean'])} vs MRAgent {fmt(g['abs']['triggered_mragent_tokens_mean'])}）",
                  f"- Answerable：误触发 {g['answerable']['triggered']}/{g['answerable']['n']}（误触发率 {fmt(100*g['answerable']['trigger_rate'] if g['answerable']['trigger_rate'] is not None else None, 'pct')}，目标 <1%）；"
                  f"误杀（触发且 CueHop 错）{len(g['false_trigger_wrong_ids'])}/{g['answerable']['n']}；"
                  f"触发且相对 MRAgent 退步：{len(g['false_trigger_regression_ids'])} 题",
                  f"- 正常题误触发 IDs：{g['false_trigger_ids']}", ""]
        s = ma["zero_new_stop"]
        lines += ["### zero_new_stop", "",
                  f"- 触发 {s['triggered']} 题；触发题平均步数 {fmt(s['mean_steps'], 'float')}（停于第 {fmt(s['mean_steps_at_stop'], 'float')} 步）；"
                  f"相对 MRAgent 同题净胜负：{s['delta_vs_mragent']:+d}（赢 {s['wins']} / 输 {s['losses']} / 平 {s['ties']}）", ""]
        for arm in ("cuehop", "mragent"):
            if arm not in summary["parser_audit"]:
                continue
            p = summary["parser_audit"][arm]
            lits = ", ".join(f"{k}:{v}" for k, v in sorted(p["literal_no_info_sources"].items())) or "无"
            lines += [f"### 末轮解析器审计（{names.get(arm, arm)}）", "",
                      f"- 来源分布：{p['sources']}",
                      f"- extract_final_answer_fallback 救回的纯文本答案：{len(p['fallback_plain_text_rescued'])} 题；"
                      f"缺 mode JSON 救回：{len(p['json_answer_without_mode'])} 题；"
                      f"自然语言答案被覆写为 no information available 的回归：{len(p['overwritten_natural_answer_regression'])} 题",
                      f"- 字面 `no information available` 共 {p['literal_no_info_total']} 题，分布：{lits}", ""]

    lines += ["## Stage 3 外部基线五样本 Dry-Run 估算与磁盘", ""]
    st3 = summary.get("stage3_estimates")
    if st3 and st3.get("estimates"):
        lines += [f"固定 5 样本：{', '.join(st3.get('selection', []))}；并发 {st3.get('workers')}；生成时间 {st3.get('generated_at')}。", "",
                  "| Method | 5样本调用 | 5样本 Total Tok | 单样本均值 Tok | 全量 Tok 估算 | 单样本耗时(s) | 全量 wall 估算(h, 同并发) | 单样本磁盘(MB) | 全量磁盘(GB) | 全量后剩余(GB) | 失败 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for method in ("LangMem", "A-MEM", "Mem0"):
            e = st3["estimates"].get(method)
            if not e:
                continue
            lines.append(
                f"| {method} | {fmt(e.get('api_calls'))} | {fmt(e.get('total_tokens'))} | "
                f"{fmt(e.get('per_sample_total_tokens'))} | {fmt(e.get('full_total_tokens'))} | "
                f"{fmt(e.get('per_sample_wall_sec'), 'float')} | {fmt(e.get('full_wall_hours'), 'float')} | "
                f"{fmt((e.get('per_sample_disk_bytes') or 0)/1e6, 'float')} | "
                f"{fmt(e.get('full_disk_gb'), 'float')} | {fmt(e.get('disk_free_after_full_gb'), 'float')} | "
                f"{len(e.get('failures') or [])} |")
        gate = st3.get("langmem_auto_gate") or {}
        lines += ["", f"LangMem 自动放行门槛：**{'通过' if gate.get('langmem_auto_gate_ok') else '未通过'}**"
                      f"（wall≤4h: {gate.get('wall_ok')}；Token≤1B: {gate.get('token_ok')}；剩余磁盘≥2.5GB: {gate.get('disk_ok')}）。"
                      "按指令，LangMem 全量未自动执行；A-MEM 与 Mem0 全量构建暂停，等待用户拍板。"]
        lines += [f"五样本 Dry-Run 后当前 `df` 可用空间：{st3.get('df_free_gb', summary['disk']['df_free_gb']):.2f} GB。"]
    else:
        lines.append("Stage 3 五样本 Dry-Run 估算尚未生成（待 Stage 2 汇总后执行）。")
    lines.append(f"当前 `df` 可用空间：{summary['disk']['df_free_gb']:.2f} GB；结果目录：`{summary['disk']['result_root']}`")
    lines.append("")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="full-v1")
    parser.add_argument("--top-level", action="store_true", help="Also write result/full-longmemeval/summary_report.md")
    args = parser.parse_args(argv)
    write_top = args.top_level or args.run_name == "full-v1"
    build_report(args.run_name, write_top_level=write_top)


if __name__ == "__main__":
    main()
