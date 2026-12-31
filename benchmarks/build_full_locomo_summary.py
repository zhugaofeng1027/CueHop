"""Build the final full LoCoMo Cat1-4 comparison table for CueHop/RAG/MRAgent/A-MEM/LangMem/Mem0."""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result" / "full-locomo" / "baselines-cat1-4"
FULL = ROOT / "result" / "full-locomo" / "full-v1"


def records(path):
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def main():
    cases = {}
    for row in json.loads((ROOT / "data" / "dataset_locomo.json").read_text()):
        sid = row["sample_id"]
        for i, qa in enumerate(row["qa"], 1):
            if int(qa["category"]) != 5:
                cases[f"{sid}:{i:03d}"] = qa
    assert len(cases) == 1540

    # Existing CueHop/RAG official scores.
    base_scores = records(FULL / "official_scores.jsonl")
    methods = {"CueHop": {}, "RAG": {}}
    for qid in cases:
        row = base_scores[qid]
        methods["CueHop"][qid] = row["cuehop"]["score"]
        methods["RAG"][qid] = row["rag"]["score"]

    # MRAgent official scores.
    mragent_scores = records(OUT / "mragent" / "official_scores.jsonl")
    if len(mragent_scores) == 1540:
        methods["MRAgent"] = {qid: mragent_scores[qid]["mragent"]["score"] for qid in cases}

    # A-MEM / LangMem / Mem0 scores.
    for name, slug in (("A-MEM", "a-mem"), ("LangMem", "langmem"), ("Mem0", "mem0")):
        path = OUT / slug / "scores.jsonl"
        scores = records(path)
        if len(scores) == 1540:
            methods[name] = {qid: scores[qid]["score"] for qid in cases}

    # Build per-category + overall table.
    cats = [1, 2, 3, 4]
    table = {}
    for name, scores in methods.items():
        table[name] = {}
        for cat in cats + ["all"]:
            ids = [qid for qid, qa in cases.items() if cat == "all" or int(qa["category"]) == cat]
            correct = sum(scores[qid] for qid in ids)
            table[name][cat] = dict(n=len(ids), correct=correct, acc=correct / len(ids))
        # paired vs CueHop
        if name != "CueHop":
            cue = methods["CueHop"]
            both = sum(1 for qid in cases if cue[qid] and scores[qid])
            cue_only = sum(1 for qid in cases if cue[qid] and not scores[qid])
            other_only = sum(1 for qid in cases if not cue[qid] and scores[qid])
            both_wrong = sum(1 for qid in cases if not cue[qid] and not scores[qid])
            table[name]["paired_vs_cuehop"] = dict(both=both, cuehop_only=cue_only, other_only=other_only,
                                                   both_wrong=both_wrong)

    order = [name for name in ("CueHop", "RAG", "MRAgent", "A-MEM", "LangMem", "Mem0") if name in table]
    header = "| Method | Cat1 | Cat2 | Cat3 | Cat4 | Cat1-4 |"
    print(header)
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name in order:
        cells = []
        for cat in cats + ["all"]:
            st = table[name][cat]
            cells.append(f"{st['correct']}/{st['n']} ({st['acc']:.2%})")
        print(f"| {name} | " + " | ".join(cells) + " |")
    out = {"order": order, "table": table, "missing": [n for n in ("MRAgent", "A-MEM", "LangMem", "Mem0") if n not in methods]}
    (OUT / "summary_table.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nmissing:", out["missing"])


if __name__ == "__main__":
    main()
