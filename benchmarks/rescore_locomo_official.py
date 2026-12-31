"""Official LoCoMo judge rescoring for full-locomo predictions (cat 1-4 LLM judge; cat 5 string rule).

Used to remove the paired-judge artifact on LoCoMo category 3 (open-ended
'give reasons' questions whose answer field is scored against the reference).
Inference and pair comparison are unchanged; this only adds official-style
per-arm scores, F1 and category tables.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmarks.full_locomo import SPLIT_ROOT, read_selection
from benchmarks.mini import append, records, write_json
from eval.evaluation import f1_score
from eval.judge import ACCURACY_PROMPT, _client

WORKERS = 32
JUDGE = read_selection()["judge"]


def score_one(question, gold, prediction):
    prompt = ACCURACY_PROMPT.format(question=question, gold_answer=gold, generated_answer=prediction)
    last = None
    for attempt in range(3):
        try:
            reply = _client().chat.completions.create(
                model=JUDGE, temperature=0.0, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}])
            payload = json.loads(reply.choices[0].message.content)
            label = str(payload.get("label", "")).strip().upper()
            if "CORRECT" in label and "WRONG" not in label:
                return 1, "CORRECT"
            if "WRONG" in label:
                return 0, "WRONG"
            raise ValueError(f"Unexpected label: {label!r}")
        except Exception as exc:
            last = exc
            if attempt < 2:
                time.sleep(1.5 ** attempt)
    raise RuntimeError(f"Judge failed: {type(last).__name__}: {last}")


def load_cases():
    raw = json.loads((Path("data/dataset_locomo.json")).read_text(encoding="utf-8"))
    cases = {}
    for row in raw:
        sid = row["sample_id"]
        for i, qa in enumerate(row["qa"], 1):
            cases[f"{sid}:{i:03}"] = qa
    return cases


def summarize(cases, scores):
    groups = defaultdict(list)
    for qid, qa in cases.items():
        groups["all"].append(qid)
        groups[f"locomo/{qa['category']}"].append(qid)
        if qa["category"] != 5:
            groups["non_adversarial"].append(qid)

    def stats(ids):
        out = Counter(n=len(ids), cuehop_correct=0, rag_correct=0,
                      cuehop_only=0, rag_only=0, both_wrong=0, both_correct=0)
        f1 = {"cuehop": 0.0, "rag": 0.0}
        for qid in ids:
            qa = cases[qid]
            a = scores[qid]["cuehop"]["score"]
            b = scores[qid]["rag"]["score"]
            out["cuehop_correct"] += a
            out["rag_correct"] += b
            if a and b:
                out["both_correct"] += 1
            elif a:
                out["cuehop_only"] += 1
            elif b:
                out["rag_only"] += 1
            else:
                out["both_wrong"] += 1
            if qa["category"] != 5:
                gold = str(qa.get("answer", ""))
                for arm, key in (("cuehop", "cue_prediction"), ("rag", "rag_prediction")):
                    f1[arm] += f1_score(str(scores[qid][arm]["prediction"]), gold)
        result = dict(out)
        n = result["n"]
        result["cuehop_acc"] = result["cuehop_correct"] / n
        result["rag_acc"] = result["rag_correct"] / n
        result["diff_pp"] = 100 * (result["cuehop_acc"] - result["rag_acc"])
        if all(cases[q]["category"] != 5 for q in ids):
            result["cuehop_f1"] = f1["cuehop"] / n
            result["rag_f1"] = f1["rag"] / n
        return result

    return {name: stats(ids) for name, ids in sorted(groups.items())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", default="full-v1")
    args = parser.parse_args()
    output = SPLIT_ROOT / args.run_name
    cases = load_cases()
    cuehop = records(output / "cuehop.jsonl")
    rag = records(output / "rag.jsonl")
    if set(cuehop) != set(cases) or set(rag) != set(cases):
        raise SystemExit("Predictions are not complete")
    path = output / "official_scores.jsonl"
    done = records(path)
    pending = [qid for qid in cases if qid not in done]
    print(f"official Judge: {len(pending)}/{len(cases)} pending, workers={WORKERS}", flush=True)

    def score(qid):
        qa = cases[qid]
        if qa["category"] == 5:
            def adv(row):
                matched = "Not mentioned" in str(row["prediction"])
                return dict(score=1 if matched else 0, reason="adversarial rule", prediction=row["prediction"])
            return dict(id=qid, cuehop=adv(cuehop[qid]), rag=adv(rag[qid]))
        values = {}
        for arm, rows in (("cuehop", cuehop), ("rag", rag)):
            s, reason = score_one(qa["question"], qa["answer"], rows[qid]["prediction"])
            values[arm] = dict(score=s, reason=reason, prediction=rows[qid]["prediction"])
        return dict(id=qid, **values)

    for attempt in range(4):
        pending = [qid for qid in cases if qid not in done]
        if not pending:
            break
        failures = []
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            jobs = {pool.submit(score, qid): qid for qid in pending}
            for job in as_completed(jobs):
                qid = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(qid)
                    print(f"judge {qid}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(path, row)
                    done[qid] = row
                    if len(done) % 100 == 0 or len(done) == len(cases):
                        print(f"official Judge: {len(done)}/{len(cases)}", flush=True)
        if failures:
            print(f"retrying {len(failures)} failed after pass {attempt + 1}", flush=True)
            time.sleep(5)
    if len(done) != len(cases):
        raise SystemExit(f"incomplete: {len(done)}/{len(cases)}")
    summary = summarize(cases, done)
    write_json(output / "summary_official.json", summary)
    print(f"\n{'group':18s} {'n':>5s} {'CueHop':>16s} {'RAG':>16s} {'diff_pp':>8s} {'F1 Cue':>8s} {'F1 RAG':>8s}", flush=True)
    for name in ("all", "non_adversarial", "locomo/1", "locomo/2", "locomo/3", "locomo/4", "locomo/5"):
        st = summary[name]
        f1c = f"{st['cuehop_f1']:.3f}" if "cuehop_f1" in st else "-"
        f1r = f"{st['rag_f1']:.3f}" if "rag_f1" in st else "-"
        print(f"{name:18s} {st['n']:5d} {st['cuehop_correct']:4d} ({st['cuehop_acc']:5.1%}) "
              f"{st['rag_correct']:4d} ({st['rag_acc']:5.1%}) {st['diff_pp']:+8.2f} {f1c:>8s} {f1r:>8s}", flush=True)


if __name__ == "__main__":
    main()
