"""Restore Stage 2 summary metrics from completed canonical artifacts, entirely offline."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from statistics import mean

from benchmarks.mini import PACK, ROOT, records, write_json
from benchmarks.stage1_ledger import classify


BASE, A, B, C = ("new_baseline", "v2a_time_anchor", "v2b_gated_rerank", "v2c_anti_overexplore")
MODES = (BASE, A, B, C)
B_REVISION = "pre_answer_margin_coverage_v2"
PHASES = ("rank", "tag_sort_pre", "tag_sort_tool")
INPUTS = ("run.json", "predictions.jsonl", "scores.jsonl", "traces.jsonl")


def avg(values):
    values = list(values)
    return mean(values) if values and None not in values else None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def subset(ids, baseline, scores):
    ids = list(ids)
    pairs = [(baseline[i], scores[i]) for i in ids]
    return dict(n=len(ids), baseline_correct=sum(a for a, _ in pairs), experiment_correct=sum(b for _, b in pairs),
                fixed=pairs.count((0, 1)), regressed=pairs.count((1, 0)), net=sum(b - a for a, b in pairs), ids=ids)


def rates(traces):
    by_case = [classify(row) for row in traces.values()]
    result = {}
    for name, phases in (("pre_loop_any", PHASES[:2]), ("any", PHASES), *((p, (p,)) for p in PHASES)):
        counts = [sum(len(row.get(phase, ())) for phase in phases) for row in by_case]
        used = sum(n > 0 for n in counts)
        result[name] = dict(cases=used, n=len(counts), rate=used / len(counts), calls=sum(counts))
    return result


def load(root, mode, ids):
    directory = root / mode
    summary_path = directory / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    before = {name: sha256(directory / name) for name in INPUTS}
    run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    expected_mode = "baseline" if mode == BASE else mode
    if (run.get("exp_mode") != expected_mode or not run.get("readonly_graphs") or run.get("cases") != ids
            or (mode == B and run.get("revision") != B_REVISION)):
        raise ValueError(f"Not a canonical Stage 2 run: {directory}")
    traces, predictions, scores = [records(directory / f"{name}.jsonl") for name in ("traces", "predictions", "scores")]
    if any(rows.keys() != set(ids) for rows in (traces, predictions, scores)):
        raise ValueError(f"Incomplete or mismatched IDs in {directory}")
    if any({key: traces[i][key] for key in ("id", "prediction", "support")} != predictions[i] for i in ids):
        raise ValueError(f"Predictions disagree with traces in {directory}")
    scores = {i: scores[i]["cuehop"]["score"] for i in ids}
    if (summary["overall"]["n"] != len(ids) or summary["overall"]["experiment_correct"] != sum(scores.values())
            or not (directory / "diff_vs_baseline.tsv").is_file()):
        raise ValueError(f"Incomplete or inconsistent summary in {directory}")
    if any(sha256(directory / name) != digest for name, digest in before.items()):
        raise ValueError(f"Source artifacts changed while reading {directory}")
    return run, summary, traces, scores, before


def corrections(root, modes=MODES):
    pack_path = root / "pack.json"
    pack_hash = sha256(pack_path)
    cases = json.loads(pack_path.read_text(encoding="utf-8"))["cases"]
    ids = [c["id"] for c in cases]
    abs_ids = [c["id"] for c in cases if c["dataset"] == "longmemeval" and c["id"].endswith("_abs")]
    if len(ids) != 191 or len(set(ids)) != 191 or len(abs_ids) != 7:
        raise ValueError("Expected 191 unique cases, including seven official abstention IDs")
    base_run, base_summary, base_traces, base_scores, base_hashes = load(root, BASE, ids)
    result = {}
    for mode in modes:
        run, summary, traces, scores, hashes = (
            (base_run, base_summary, base_traces, base_scores, base_hashes) if mode == BASE else load(root, mode, ids)
        )
        for field in ("pack_hash", "graph_snapshots", "chat", "rewrite", "judge", "embedding"):
            if run.get(field) != base_run[field]:
                raise ValueError(f"Run and baseline differ on {field}: {root / mode}")
        new = dict(summary, _abs=subset(abs_ids, base_scores, scores), offline_augmentation={
            "version": 1, "pack_sha256": pack_hash, "baseline_sha256": base_hashes, "run_sha256": hashes,
        })
        if mode == B:
            route_events = [event for i in ids for event in traces[i]["interventions"] if event.get("keyword_source")]
            if (len(route_events) != len(ids) or any(event["keyword_source"] != BASE for event in route_events)
                    or any(sum(bool(e.get("keyword_source")) for e in traces[i]["interventions"]) != 1 for i in ids)):
                raise ValueError("Expected one frozen-keyword route event for every corrected B case")
            routes = Counter(event["rank_route"] for event in route_events)
            skipped = Counter(event["skipped_rerank"] for i in ids for event in traces[i]["interventions"]
                              if event.get("skipped_rerank"))
            actual = rates(traces)
            new.update(revision=B_REVISION, gate=run["gate"], actual_rerank_rate=actual["pre_loop_any"]["rate"],
                       rerank=dict(actual=actual, baseline=rates(base_traces), routes=dict(routes),
                                   skipped_pre_loop_operations={phase: skipped[phase] for phase in PHASES[:2]}))
            for i in ids:
                row = traces[i]
                reused = row["phase_cost"]["reused_new_baseline_prefix"]
                base_keys = classify(base_traces[i])["question_key"]
                keyword_tokens = sum(base_traces[i]["calls"][k]["usage"][key] for k in base_keys
                                     for key in ("prompt_tokens", "completion_tokens"))
                if (not base_keys or reused["question_key"]["total_tokens"] != keyword_tokens
                        or any(bucket["n_llm_calls"] or bucket["total_tokens"] for phase, bucket in reused.items()
                               if phase != "question_key")
                        or row["estimated_total_tokens"] != row["total_tokens"] + keyword_tokens):
                    raise ValueError(f"Invalid keyword-only token accounting for {i}")
            estimated = avg(row["estimated_total_tokens"] for row in traces.values())
            new.update(avg_total_tokens=estimated, avg_estimated_total_tokens=estimated,
                       avg_measured_total_tokens=avg(row["total_tokens"] for row in traces.values()),
                       cost_scope="Measured B excludes frozen keyword extraction; accounted tokens add only that saved "
                                  "keyword phase. Batch graph loading, query encoding and Judge are excluded. "
                                  "The frozen keyword latency is unavailable.")
        if mode == C:
            stops = {i: event for i in ids for event in traces[i]["interventions"] if event.get("early_stop")}
            explored = sum(traces[i]["n_steps"] > 0 for i in ids)
            high = [i for i in ids if 80_000 <= (base_traces[i]["total_tokens"] or 0) <= 180_000
                    and base_traces[i]["n_steps"] >= 2]
            new["stop_metrics"] = dict(
                n=len(ids), early_stop_count=len(stops), early_stop_rate=len(stops) / len(ids), explored_cases=explored,
                early_stop_rate_among_explored=len(stops) / explored if explored else None,
                average_stop_round=avg(event["round"] for event in stops.values()),
                average_baseline_steps=avg(base_traces[i]["n_steps"] for i in ids),
                average_experiment_steps=avg(traces[i]["n_steps"] for i in ids),
                by_reason=dict(Counter(event["reason"] for event in stops.values())),
                stopped_outcomes=subset(stops, base_scores, scores),
                abstention_stopped_outcomes=subset((i for i in abs_ids if i in stops), base_scores, scores),
            )
            new["high_cost"] = dict(subset(high, base_scores, scores),
                                    avg_baseline_total_tokens=avg(base_traces[i]["total_tokens"] for i in high),
                                    avg_estimated_total_tokens=avg(traces[i]["estimated_total_tokens"] for i in high),
                                    early_stop_count=sum(i in stops for i in high))
        result[root / mode / "summary.json"] = summary, new
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", action="append", choices=MODES, help="Repeat to select completed arms; default: all")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true", help="Atomically replace summaries after validation")
    action.add_argument("--check", action="store_true", help="Independently recompute and verify saved fields and hashes")
    args = parser.parse_args()

    def no_network(event, _):
        if event.startswith("socket."):
            raise RuntimeError(f"Network is disabled for Stage 2 augmentation: {event}")

    sys.addaudithook(no_network)
    try:
        pending = corrections(ROOT / "result" / PACK, args.mode or MODES)
        for path, (previous, new) in pending.items():
            if json.loads(path.read_text(encoding="utf-8")) != previous:
                raise ValueError(f"Summary changed while processing: {path}")
            if previous != new:
                if args.check:
                    raise ValueError(f"Summary does not match offline reconstruction: {path}")
                write_json(path, new)
            print(f"{'Verified' if args.check else 'Augmented'} {path}")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Stage 2 summary augmentation: {exc}\n")


if __name__ == "__main__":
    main()
