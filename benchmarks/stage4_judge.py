"""Stage 4 opt-in cache for the unmodified paired Judge."""

import inspect
import json
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

from benchmarks.mini import append, hit, records, score_pair, write_json
from benchmarks.mini_data import fingerprint


def normalize(prediction):
    return " ".join(prediction.split())


def checked(result):
    score, reason = result["score"], result["reason"]
    if score not in (0, 1) or not isinstance(reason, str):
        raise ValueError("Invalid Judge score or reason")
    return dict(score=int(score), reason=reason)


class JudgeCache:
    def __init__(self, root, namespace):
        self.path = root / "stage4_judge.sqlite3"
        self.namespace = namespace
        with closing(self.connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS scores (namespace TEXT, question TEXT, prediction TEXT,"
                       " score INTEGER NOT NULL, reason TEXT NOT NULL, source TEXT NOT NULL,"
                       " PRIMARY KEY (namespace, question, prediction))")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def get(self, qid, prediction):
        with closing(self.connect()) as db:
            row = db.execute("SELECT score,reason,source FROM scores WHERE namespace=? AND question=? AND prediction=?",
                             (self.namespace, qid, normalize(prediction))).fetchone()
        return dict(zip(("score", "reason", "source"), row)) if row else None

    def put(self, qid, prediction, result, source):
        value = checked(result)
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO scores VALUES (?,?,?,?,?,?)",
                       (self.namespace, qid, normalize(prediction), value["score"], value["reason"], source))
        return self.get(qid, prediction)


def prewarm(root, cases, rag, metadata):
    cache = JudgeCache(root, fingerprint("paired-judge-v1", metadata["pack_hash"], metadata["judge"],
                                         inspect.getsource(score_pair)))
    candidates = {}
    historical = {}
    conflicts = []
    for mode in ("new_baseline", "v3_ab"):
        scores = records(root / mode / "scores.jsonl")
        predictions = records(root / mode / "predictions.jsonl")
        if scores.keys() != cases.keys() or predictions.keys() != cases.keys() or rag.keys() != cases.keys():
            raise ValueError(f"Incomplete Judge prewarm source: {mode}")
        historical[mode] = {}
        for qid, score in scores.items():
            for arm, row in (("cuehop", predictions[qid]), ("rag", rag[qid])):
                key = (qid, normalize(row["prediction"]))
                stored = dict(**checked(score[arm]), source=f"{mode}:{arm}")
                canonical = candidates.setdefault(key, stored)
                if canonical["score"] != stored["score"]:
                    conflicts.append(dict(id=qid, key_sha256=fingerprint(*key), kept=canonical, ignored=stored))
                if arm == "cuehop":
                    historical[mode][qid] = dict(original=stored["score"], canonical=canonical["score"])
    for (qid, prediction), canonical in candidates.items():
        if cache.put(qid, prediction, canonical, canonical["source"]) != canonical:
            raise ValueError(f"Existing Judge cache disagrees with the prewarm policy for {qid}")
    write_json(root / "stage4_judge_prewarm.json", dict(namespace=cache.namespace,
        keys=len(candidates), conflicts=conflicts, historical=historical))
    print(f"Judge prewarm: {len(candidates)} keys, {len(conflicts)} conflicting historical labels", flush=True)
    return cache


def judge_subset(cases, predictions, rag, directory, cache, workers):
    ids = {case["id"] for case in cases}
    if predictions.keys() != ids:
        raise ValueError("Incomplete predictions")
    path = directory / "scores.jsonl"
    done = records(path)
    if not done.keys() <= ids:
        raise ValueError("Unexpected Judge IDs")

    def score(case):
        qid = case["id"]
        arms = dict(cuehop=predictions[qid], rag=rag[qid])
        values = {key: cache.get(qid, value["prediction"]) for key, value in arms.items()}
        hits = [key for key in arms if values[key] is not None]
        if len(hits) != len(arms):
            scored = score_pair(case, arms)
            for key, value in arms.items():
                if values[key] is None:
                    values[key] = cache.put(qid, value["prediction"], scored[key], f"live:{directory.name}:{key}")
        return dict(id=qid, judge_api=len(hits) != len(arms), cache_hits=hits,
                    **{key: dict(**checked(value), evidence_hit=hit(case, arms[key])) for key, value in values.items()})

    pending = [case for case in cases if case["id"] not in done]
    print(f"{directory.name}: {len(pending)} Judge jobs pending, up to {workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        from concurrent.futures import as_completed

        jobs = {pool.submit(score, case): case["id"] for case in pending}
        failures = []
        for result in as_completed(jobs):
            try:
                row = result.result()
            except Exception as exc:
                print(f"Judge {jobs[result]}: {type(exc).__name__}", flush=True)
                failures.append(jobs[result])
            else:
                append(path, row)
                done[row["id"]] = row
    if failures:
        raise SystemExit(f"{len(failures)} Judge jobs failed; rerun to resume")
    summary = Counter(key for row in done.values() for key in row["cache_hits"])
    write_json(directory / "judge_cache_stats.json", dict(hits=dict(summary),
               judged_with_api=sum(row["judge_api"] for row in done.values()), questions=len(done)))
    return done
