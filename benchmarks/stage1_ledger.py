"""Zero-API ledger for the frozen mini-v1-191 race traces.

Classifies every recorded LLM call of the same-batch all-off baseline
(exp0_baseline_cost) into pre-retrieval, first-answer and exploration buckets,
reports what a round-1 direct answer would have scored on the subset that chose
to do so, and dumps each question's frozen round-1 request so follow-up A/B runs
can resend the identical pre-loop candidate evidence without re-retrieving.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from benchmarks.mini import records
from benchmarks.mini_data import PACK, ROOT
from prompts.prompts import Prompts

BUCKETS = ("question_key", "rank", "tag_sort_pre", "other_pre", "answer_round_1",
           "answer_round_later", "tag_sort_tool", "unclassified")


def _system_lookup():
    names = ("QUESTION_KEY_SYSTEM_PROMPT", "ANSWER_SORT_PROMPT", "ANSWER_SORT_PROMPT2",
             "EVENT_KEYWORDS_SYSTEM_PROMPT", "ANSWER_SYSTEM_TOOL_PROMPT",
             "ANSWER_SYSTEM_TOOL_PROMPT_LM", "ANSWER_SYSTEM_TOOL_PROMPT3",
             "ANSWER_SYSTEM_PROMPT_FINAL")
    return {getattr(Prompts, name): name for name in names if hasattr(Prompts, name)}


def classify(trace):
    """Return {bucket: [call_index, ...]} for one trace row."""
    lookup = _system_lookup()
    round_indices = sorted(r["llm_call_index"] for r in trace["rounds"]
                           if not r.get("answer_revision"))
    first = round_indices[0] if round_indices else None
    buckets = defaultdict(list)
    for index, call in enumerate(trace["calls"]):
        system = (call["input"][0].get("content") or "") if call["input"] else ""
        kind = lookup.get(system, "unknown")
        if first is not None and index == first:
            bucket = "answer_round_1"
        elif first is not None and index in round_indices[1:]:
            bucket = "answer_round_later"
        elif first is None or index < first:
            bucket = {"QUESTION_KEY_SYSTEM_PROMPT": "question_key",
                      "ANSWER_SORT_PROMPT": "rank", "ANSWER_SORT_PROMPT2": "rank",
                      "EVENT_KEYWORDS_SYSTEM_PROMPT": "tag_sort_pre"}.get(kind, "other_pre")
        elif kind == "EVENT_KEYWORDS_SYSTEM_PROMPT":
            bucket = "tag_sort_tool"
        else:
            bucket = "unclassified"
        buckets[bucket].append(index)
    return buckets


def _tokens(call):
    usage = call.get("usage") or {}
    return usage.get("prompt_tokens"), usage.get("completion_tokens")


def ledger(traces, scores):
    totals = {b: [0, 0, 0] for b in BUCKETS}  # questions, calls, tokens
    first_answered = {}
    for qid, trace in traces.items():
        buckets = classify(trace)
        for bucket, indices in buckets.items():
            totals[bucket][0] += 1
            totals[bucket][1] += len(indices)
            totals[bucket][2] += sum(sum(t) for t in (_tokens(traces[qid]["calls"][i]) for i in indices))
        rounds = [r for r in trace["rounds"] if not r.get("answer_revision")]
        if len(rounds) == 1 and not trace["calls"][rounds[0]["llm_call_index"]].get("response", [{}])[0].get("tool_calls"):
            call = trace["calls"][rounds[0]["llm_call_index"]]
            content = (call.get("response") or [{}])[0].get("content") or ""
            try:
                from common.utils import extract_json_from_content

                parsed = extract_json_from_content(content)
            except (ValueError, AttributeError):
                parsed = {}
            first_answered[qid] = parsed.get("answer") if isinstance(parsed, dict) else None
    n = len(traces)
    print(f"questions: {n}; answered at round 1 with no tool call: {len(first_answered)}")
    print(f"{'bucket':<20}{'calls/q':>9}{'tokens/q':>10}{'prompt':>9}{'completion':>11}")
    for bucket in BUCKETS:
        questions, calls, tokens = totals[bucket]
        if not calls:
            continue
        prompt = sum(sum((_tokens(traces[qid]["calls"][i])[0] or 0) for i in classify(traces[qid]).get(bucket, []))
                     for qid in traces)
        print(f"{bucket:<20}{calls / n:>9.2f}{tokens / n:>10.0f}{prompt / n:>9.0f}{(tokens - prompt) / n:>11.0f}")
    if first_answered:
        direct = [qid for qid, answer in first_answered.items() if answer]
        correct = sum(scores[qid]["cuehop"]["score"] for qid in direct)
        print(f"round-1 direct answers: {len(direct)} scored {correct}/{len(direct)} "
              f"({correct / len(direct):.1%})")
        explored = [qid for qid in traces if qid not in first_answered]
        explored_correct = sum(scores[qid]["cuehop"]["score"] for qid in explored)
        print(f"explored further (rounds>=2 or round-1 tool calls): {len(explored)} "
              f"scored {explored_correct}/{len(explored)} ({explored_correct / len(explored):.1%})")


def freeze(traces, output):
    """Dump the exact round-1 request of each question (system + frozen evidence)."""
    rows = 0
    with output.open("w", encoding="utf-8") as stream:
        for qid, trace in sorted(traces.items()):
            rounds = [r for r in trace["rounds"] if not r.get("answer_revision")]
            if not rounds:
                raise ValueError(f"No answer round recorded for {qid}")
            call = trace["calls"][rounds[0]["llm_call_index"]]
            payload = json.loads(call["input"][1]["content"])
            if not isinstance(payload.get("question"), str) or not payload["question"].strip():
                raise ValueError(f"Round-1 payload has no question for {qid}")
            stream.write(json.dumps(dict(
                id=qid, dataset=trace["dataset"], category=trace["category"],
                model=call["model"], messages=call["input"],
                first_round_answered=len(rounds) == 1), ensure_ascii=False) + "\n")
            rows += 1
    print(f"frozen round-1 requests: {rows} -> {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-root", type=Path, default=ROOT / "result" / PACK)
    parser.add_argument("--baseline-dir", default="exp0_baseline_cost")
    args = parser.parse_args(argv)
    run = args.pack_root / args.baseline_dir
    traces = records(run / "traces.jsonl")
    scores = records(run / "scores.jsonl")
    if traces.keys() != scores.keys():
        raise ValueError("Baseline traces and scores cover different question sets")
    ledger(traces, scores)
    freeze(traces, args.pack_root / "frozen_first_answer.jsonl")


if __name__ == "__main__":
    main()
