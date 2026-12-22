"""Export only historical-baseline fixed/regressed cases, annotated with the live control."""

import argparse
import csv
from pathlib import Path

from benchmarks.inference_trace import turn_ids
from benchmarks.mini import records
from benchmarks.mini_data import PACK, ROOT
from common.utils import extract_json_from_content


MODES = ("exp1_completeness", "exp2_anti_hub", "exp3_slot_verify", "exp4_constraint_pack")
FIELDS = ("id", "dataset", "category", "outcome", "evidence_hit", "live_outcome", "intervention",
          "same_answer_as_history", "question", "reference_or_cue", "historical_answer", "live_answer",
          "pre_revision_draft", "experiment_answer", "judge_reason")


def read_diff(path):
    with path.open(encoding="utf-8", newline="") as stream:
        data = list(csv.DictReader(stream, delimiter="\t"))
    index = {row["id"]: row for row in data}
    if len(index) != 191 or len(data) != len(index):
        raise ValueError(f"Expected 191 distinct question IDs: {path}")
    return index


def compact(value, limit=320):
    value = " ".join((value or "").split())
    return value if len(value) <= limit else value[:limit - 1] + "…"


def annotate(mode, trace):
    events = trace["interventions"]
    aux = events[-1] if events else {}
    revisions = [i for i, step in enumerate(trace["rounds"]) if step.get("answer_revision")]
    draft = ""
    if revisions:
        prior_round = trace["rounds"][revisions[0] - 1]
        call = trace["calls"][prior_round["llm_call_index"]]
        if response := call.get("response"):
            try:
                draft = extract_json_from_content(response[0].get("content") or "").get("answer", "")
            except (ValueError, AttributeError):
                pass
    if mode == "exp1_completeness":
        ids = aux.get("added_turn_ids", [])
        stage = "followup:" + ",".join(ids) if ids else "checked_no_followup" if events else "not_triggered"
    elif mode == "exp2_anti_hub":
        stage = "anti_hub+angles_attempted" if aux.get("angle_llm_calls") else "anti_hub"
    elif mode == "exp3_slot_verify":
        stage = "mismatch_note" if aux.get("mismatch") else "audited_no_note" if events else "no_audit"
    else:
        stage = "+".join(part for part in (
            "pair:" + ",".join(aux["paired_turns"]) if aux.get("paired_turns") else "",
            "brief" if aux.get("brief") else "") if part) or "no_pair_or_brief"
    if revisions:
        # A brief can cite a budget or goal under facts, not just under the constraints label.
        round_ = trace["rounds"][revisions[0]]
        if mode == "exp4_constraint_pack":
            brief = round_["evidence_texts"].get("evidence_brief", [])
            if active := [entry for item in brief for entry in item["text"].get("User Active Constraints", [])]:
                stage += f"; active_constraints={','.join(turn_ids(active))}"
        stage += "; revised"
    return stage, draft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-root", type=Path, default=ROOT / "result" / PACK)
    args = parser.parse_args()
    dest = args.pack_root / "gemini_flips"
    dest.mkdir(exist_ok=True)
    for mode in MODES:
        run = args.pack_root / mode
        historical = read_diff(run / "diff_vs_baseline.tsv")
        live = read_diff(run / "vs_live_baseline" / "diff_vs_baseline.tsv")
        traces = records(run / "traces.jsonl")
        if historical.keys() != live.keys() or historical.keys() != traces.keys():
            raise ValueError(f"Case ID mismatch: {mode}")
        output = []
        for row in historical.values():
            if row["outcome"] not in ("fixed", "regressed"):
                continue
            qid = row["id"]
            new = live[qid]
            stage, draft = annotate(mode, traces[qid])
            output.append(dict(id=qid, dataset=row["dataset"], category=row["category"], outcome=row["outcome"],
                evidence_hit=row["evidence_hit_transition"], live_outcome=new["outcome"], intervention=stage,
                same_answer_as_history=int(row["baseline_prediction"] == row["experiment_prediction"]),
                question=compact(row["question"], 240), reference_or_cue=compact(row["reference"] or row["cue"]),
                historical_answer=compact(row["baseline_prediction"]), live_answer=compact(new["baseline_prediction"]),
                pre_revision_draft=compact(draft), experiment_answer=compact(row["experiment_prediction"]),
                judge_reason=compact(row["experiment_reason"], 240)))
        with (dest / f"{mode}_flips.tsv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(output)
        print(f"{mode}: {len(output)} rows")


if __name__ == "__main__":
    main()
