"""Validate and repair the invalid B diagnostic without paying to rerun unchanged cases."""

import argparse
import inspect
import json
import sys
from collections import Counter
from functools import partial

from benchmarks.eval_diff import _atomic_text
from benchmarks.mini import write_json
from benchmarks.phase2 import A, B, C, ROOT, Stage2, Workload, classify, digest, lock, require_rows, snapshot_hash
from benchmarks.phase2_augment import corrections


INVALID = B + "_invalid_typeerror_revision"
FILES = ("run.json", "traces.jsonl", "predictions.jsonl", "scores.jsonl", "summary.json", "diff_vs_baseline.tsv")


class LocalAnswerRequest(Exception):
    """The first local answer request was built; stop before any network call."""


def route(trace):
    events = [e for e in trace["interventions"] if e.get("keyword_source")]
    if len(events) != 1 or events[0]["keyword_source"] != "new_baseline":
        raise ValueError(f"Missing or non-frozen B routing provenance: {trace['id']}")
    return events[0]


def implementation(stage):
    from benchmarks import v2_gate_features
    from benchmarks.mini_data import fingerprint

    # A reverted offline module must fail here, not silently route to baseline again.
    inspect.signature(v2_gate_features.replay_features).bind(None, None, None, None, None)
    return fingerprint([stage.implementation(), digest(ROOT / "benchmarks/phase2_b_scoped.py")])


def audit(stage, diagnostic):
    """Re-execute retrieval and tool loops with recorded replies; never call Chat or Judge."""
    from openai.types.chat import ChatCompletion

    source_before = {name: digest(diagnostic / name) for name in FILES}
    old_run = json.loads((diagnostic / "run.json").read_text())
    if any(old_run.get(k) != v for k, v in stage.meta.items() if k != "inference_code_sha256"):
        raise ValueError("Diagnostic and repaired B disagree on fixed run inputs")
    traces, predictions, scores = [require_rows(diagnostic / f"{kind}.jsonl", stage.ids)
                                    for kind in ("traces", "predictions", "scores")]
    old_events = Counter((d["rank_route"], d["reason"], d.get("error_type")) for t in traces.values() for d in [route(t)])
    if old_events != {("original_full", "closed_task_guard", None): 171,
                      ("original_full", "local_preflight_failed", "TypeError"): 20}:
        raise ValueError(f"Unexpected diagnostic routes: {old_events}")
    old_correct = sum(r["cuehop"]["score"] for r in scores.values())
    if old_correct != 148 or any(Workload.prediction(traces[q]) != predictions[q] for q in traces):
        raise ValueError("Diagnostic scores or predictions do not match the archived run")

    active = True

    def block_network(event, _):
        if active and event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
            raise AssertionError(f"Network use during offline B audit: {event}")

    sys.addaudithook(block_network)
    try:
        stage.load(stage.cases)
        original_agent = stage.work.runner.agent
        switched, unchanged = {}, {}
        skipped = Counter()
        for case in stage.cases:
            qid = case["id"]
            old = traces[qid]
            consumed = 0

            def configure(llm):
                def create(**request):
                    nonlocal consumed
                    if route(llm.trace.row)["rank_route"] == "local_pre_answer":
                        if len(llm.trace.row["rounds"]) != 1 or consumed:
                            raise ValueError(f"Paid rerank before local answer: {qid}")
                        raise LocalAnswerRequest
                    if consumed >= len(old["calls"]):
                        raise ValueError(f"Extra fallback request on {qid}")
                    saved = old["calls"][consumed]
                    consumed += 1
                    if (request["model"], request["messages"]) != (saved["model"], saved["input"]):
                        raise ValueError(f"Fallback request differs from archived trace: {qid}, call {consumed}")
                    usage = saved["usage"]
                    return ChatCompletion.model_validate(dict(id="archived", model=saved["model"],
                        created=0, object="chat.completion", choices=[dict(index=i, message=m, finish_reason="stop")
                        for i, m in enumerate(saved["response"])], usage={**usage, "total_tokens": sum(usage.values())}))
                llm.client.chat.completions.create = create

            stage.work.runner.agent = partial(original_agent, configure_llm=configure)
            # Keep a handle to the trace for the intentional early unwind on local cases.
            policy = stage.policy
            observed = []

            def capture(work, case, graph, vector, keywords, trace):
                observed.append(trace.row)
                return policy(work, case, graph, vector, keywords, trace)

            stage.policy = capture
            try:
                replayed = stage.answer(case)
            except LocalAnswerRequest:
                row = observed[0]
                switched[qid] = route(row)
                skipped.update(e["skipped_rerank"] for e in row["interventions"] if "skipped_rerank" in e)
            else:
                decision = route(replayed)
                if decision["rank_route"] != "original_full" or decision["reason"] not in {
                        "closed_task_guard", "insufficient_confidence"}:
                    raise ValueError(f"Invalid fallback gate result: {qid}: {decision}")
                if consumed != len(old["calls"]) or any(replayed[key] != old[key] for key in (
                        "prediction", "support", "rounds", "n_steps", "phase_cost", "total_tokens")):
                    raise ValueError(f"Archived fallback trace does not replay exactly: {qid}")
                unchanged[qid] = decision
            finally:
                stage.policy = policy
                stage.work.runner.agent = original_agent
    finally:
        active = False
    if len(switched) != 11 or len(unchanged) != 180 or skipped != {"rank": 8, "tag_sort_pre": 10}:
        raise ValueError(f"Unexpected corrected gate outcome: switches={list(switched)}, skips={skipped}")
    if source_before != {name: digest(diagnostic / name) for name in FILES}:
        raise ValueError("Diagnostic artifacts changed during audit")
    report = dict(archived_source=INVALID, source_revision=old_run["revision"], source_correct=old_correct,
                  source_sha256=source_before, audited_cases=len(traces), rerun_ids=sorted(switched),
                  reused_ids=sorted(unchanged), audited_local_skips=dict(skipped),
                  reused_original_correct=sum(scores[i]["cuehop"]["score"] for i in unchanged),
                  switched_original_correct=sum(scores[i]["cuehop"]["score"] for i in switched))
    return report, switched, unchanged, traces, predictions, scores


def seed_reused(stage, unchanged, traces, predictions, scores):
    for name, source in (("traces", traces), ("predictions", predictions), ("scores", scores)):
        path = stage.output / f"{name}.jsonl"
        if path.exists():  # A started run may already have completed live rows.
            from benchmarks.mini import records

            existing = records(path)
        else:
            existing = {}
        for qid in unchanged:
            row = source[qid]
            if qid in existing and existing[qid] != row:
                raise ValueError(f"Reused row differs from its archived source: {path}, {qid}")
            existing[qid] = row
        with _atomic_text(path) as stream:
            for row in existing.values():
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "run", "verify"))
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--judge-workers", type=int, default=32)
    args = parser.parse_args()
    if min(args.workers, args.judge_workers) < 1:
        parser.error("Worker counts must be positive")
    work = Workload(args.workers)
    stage = Stage2(work, B, False)
    archived = work.root / INVALID
    with lock(work.root / ".phase2.lock"):
        if args.stage == "verify":
            summary = stage.completion()
            provenance = summary["scoped_replay"]
            scores = require_rows(stage.output / "scores.jsonl", stage.ids)
            for name in ("traces", "predictions", "scores"):
                final = require_rows(stage.output / f"{name}.jsonl", stage.ids)
                previous = require_rows(archived / f"{name}.jsonl", stage.ids)
                if any(final[i] != previous[i] for i in provenance["reused_ids"]):
                    raise ValueError(f"Reused {name} records changed")
            if sum(r["cuehop"]["score"] for r in scores.values()) != summary["overall"]["experiment_correct"]:
                raise ValueError("Summary does not match saved Judge scores")
            print(json.dumps(dict(overall=summary["overall"], scoped_replay=provenance)), flush=True)
            return
        for mode in (A, C):
            Stage2(work, mode, False).completion()
        stage.meta["inference_code_sha256"] = implementation(stage)
        audit_dir = archived if archived.exists() else stage.output
        report, switched, unchanged, traces, predictions, scores = audit(stage, audit_dir)
        if implementation(stage) != stage.meta["inference_code_sha256"] or snapshot_hash(work) != stage.snapshots:
            raise ValueError("Code or graph snapshots changed during audit")
        print(json.dumps(report), flush=True)
        if args.stage == "audit":
            return
        if not archived.exists():
            stage.output.rename(archived)
        stage.meta["scoped_replay"] = report
        meta_path = stage.output / "run.json"
        if meta_path.exists() and json.loads(meta_path.read_text()) != stage.meta:
            raise ValueError(f"Refusing to overwrite another B revision: {meta_path}")
        write_json(meta_path, stage.meta)
        seed_reused(stage, unchanged, traces, predictions, scores)
        original_answer = stage.answer

        def answer(case):
            result = original_answer(case)
            qid = case["id"]
            if route(result) != switched[qid] or any(classify(result).get(p) for p in ("rank", "tag_sort_pre")):
                raise ValueError(f"Live B no longer matches the audited local route: {qid}")
            return result

        stage.answer = answer
        # Preserve actual old trace rows byte-for-field; the manifest lists reconstructed routing separately.
        summary = stage.run(args.workers, args.judge_workers)
        final_scores = require_rows(stage.output / "scores.jsonl", stage.ids)
        report = {**report, "switched_final_correct": sum(final_scores[i]["cuehop"]["score"] for i in switched)}
        summary.update(scoped_replay=report)
        write_json(stage.output / "summary.json", summary)
        ((path, (_, enriched)),) = corrections(work.root, (B,)).items()
        enriched["rerank"]["routes"] = {"original_full": len(unchanged), "local_pre_answer": len(switched)}
        enriched["cost_scope"] += " Only 11 cases were freshly measured; unchanged-route traces and timings are archived."
        write_json(path, enriched)


if __name__ == "__main__":
    main()
