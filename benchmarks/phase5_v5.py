"""Stage 0-2 runner for the v5 architecture experiments on the frozen 191 pack.

This runner is explicit about its graph provenance: because the original
historical graph snapshots are absent, it operates only on the isolated
rebuilt graph cache and labels its outputs as rebuilt-graph runs.  Historical
scores are still used only for the frozen smoke sample and paired references;
all new arms are independent end-to-end live runs.
"""

import argparse
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import (PACK, ROOT, Runner, agent_dataset, append, hit, raw_turns, records,
                             score_pair, write_json)
from benchmarks.mini_data import fingerprint
from benchmarks.stage4_judge import JudgeCache, judge_subset, normalize, checked
from common import config
from llm.rag_utils import get_embeddings
from memory.controller import MemoryController
from memory.system import MemorySystem


PACK_ROOT = ROOT / "result" / PACK
CACHE_NAME = "cache-cuehop-rebuild-191"
INFERENCE, JUDGE = 48, 32
HISTORICAL = ("new_baseline", "v3_ab", "v4_route1")
EXPECTED_SMOKE1 = 42
EXPECTED_TRIGGERS = ("0862e8bf_abs", "0ddfec37_abs", "bc8a6e93_abs", "f685340e_abs")
BGE_DIR = ROOT / "bge-reranker-base"
RECALL_FILE = PACK_ROOT / "stage05_recall.json"


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class RebuiltWorkload:
    def __init__(self, workers=INFERENCE):
        self.root = PACK_ROOT
        self.pack = json.loads((self.root / "pack.json").read_text())
        self.cases = {case["id"]: case for case in self.pack["cases"]}
        self.meta = json.loads((self.root / "baseline/run.json").read_text())
        self.runner = Runner(self.root / CACHE_NAME, workers)
        self.cache_dir = self.runner.cache
        self.sources = {}
        for case in self.cases.values():
            hid = case["history"]
            if hid in self.sources:
                continue
            sessions = self.pack["histories"][hid]
            dataset = agent_dataset(case)
            path = self.cache_dir / "graphs" / (fingerprint(dataset, sessions) + ".pkl")
            self.sources[hid] = (sessions, dataset, path)
        if len(self.sources) != 141:
            raise ValueError(f"Expected 141 unique histories, got {len(self.sources)}")
        missing = [hid for hid, (_, _, path) in self.sources.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing rebuilt graphs: {len(missing)}/141 ({missing[:5]})")
        self.old = {"rag": records(self.root / "baseline/rag.jsonl")}
        if self.old["rag"].keys() != self.cases.keys():
            raise ValueError("Frozen RAG reference is incomplete")
        self.graphs, self.vectors = {}, {}
        self._hash = None

    def graph_hash(self):
        if self._hash is None:
            inventory = {}
            for hid, (_, _, path) in self.sources.items():
                inventory[hid] = dict(path=str(path.relative_to(ROOT)), size=path.stat().st_size,
                                      sha256=file_sha256(path))
            self._hash = fingerprint(inventory)
            self.inventory = inventory
        return self._hash

    def load(self, cases):
        histories = sorted({c["history"] for c in cases})
        for hid in histories:
            if hid not in self.graphs:
                sessions, dataset, path = self.sources[hid]
                graph = MemorySystem.load(path)
                if graph.raw_text != raw_turns(sessions):
                    raise ValueError(f"Rebuilt graph dialogue mismatch: {hid}")
                if not graph.episode_events:
                    raise ValueError(f"Empty rebuilt graph: {hid}")
                self.graphs[hid] = graph
        pending = [c for c in cases if c["id"] not in self.vectors]
        if pending:
            print(f"Encoding {len(pending)} query vectors locally", flush=True)
            enc = self.runner.encode([c["query"] for c in pending], "query")
            self.vectors.update({c["id"]: enc[i] for i, c in enumerate(pending)})

    @staticmethod
    def prediction(row):
        return {key: row[key] for key in ("id", "prediction", "support")}


# ---------------------------------------------------------------- historical

def historical_bundle():
    """Load archived traces/scores using the canonical Stage 4 Judge cache."""
    pack = json.loads((PACK_ROOT / "pack.json").read_text())
    cases = {case["id"]: case for case in pack["cases"]}
    meta = json.loads((PACK_ROOT / "baseline/run.json").read_text())
    import inspect

    namespace = fingerprint("paired-judge-v1", meta["pack_hash"], meta["judge"],
                            inspect.getsource(score_pair))
    cache_path = PACK_ROOT / "stage4_judge.sqlite3"
    traces, scores = {}, {}
    with closing(sqlite3.connect(cache_path.as_uri() + "?mode=ro", uri=True)) as db:
        for arm in HISTORICAL:
            traces[arm] = records(PACK_ROOT / arm / "traces.jsonl")
            pred = records(PACK_ROOT / arm / "predictions.jsonl")
            if traces[arm].keys() != cases.keys() or pred.keys() != cases.keys():
                raise ValueError(f"Incomplete historical arm: {arm}")
            scores[arm] = {}
            for qid, row in pred.items():
                if traces[arm][qid]["prediction"] != row["prediction"]:
                    raise ValueError(f"Historical prediction mismatch: {arm}/{qid}")
                result = db.execute(
                    "SELECT score, reason FROM scores WHERE namespace=? AND question=? AND prediction=?",
                    (namespace, qid, normalize(row["prediction"]))).fetchone()
                if result is None or result[0] not in (0, 1):
                    raise ValueError(f"Missing canonical Judge score: {arm}/{qid}")
                scores[arm][qid] = {"cuehop": dict(score=result[0], reason=result[1])}
    return pack, cases, namespace, traces, scores


def selection_bundle(cases, traces, scores):
    from benchmarks.phase5 import selection

    selected = selection(cases, traces, scores)
    if len(selected["smoke1"]) != EXPECTED_SMOKE1:
        raise ValueError(f"Expected {EXPECTED_SMOKE1} smoke1 IDs")
    # The instruction asks for the Cat-1 subset and the v4_route1 extra-step set.
    extra_any = [q for q in cases
                 if traces["v4_route1"][q]["n_steps"] > traces["v3_ab"][q]["n_steps"]]
    selected["v4_extra_any"] = extra_any
    return selected


# ---------------------------------------------------------------- policy arms

ARMS = {
    "s1_entry_view": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                          recall_1a=False, event_rerank="none", dedup=False, early_stop=False, guard=False),
    "s1_full_1a": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                       recall_1a=True, event_rerank="llm_recall", dedup=True, early_stop=True, guard=False),
    "s1_full_bge": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                        recall_1a=True, event_rerank="bge_event", dedup=True, early_stop=True, guard=False),
    "v5_entry_view": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                          recall_1a=False, event_rerank="none", dedup=False, early_stop=False, guard=False),
    "v5_cascade_nodedup": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                               recall_1a=True, event_rerank="LLM_RECALL_OR_BGE", dedup=False, early_stop=False,
                               guard=False),
    "v5_cascade": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                       recall_1a=True, event_rerank="LLM_RECALL_OR_BGE", dedup=True, early_stop=True, guard=False),
    "v5_full": dict(hybrid=True, ppr=True, fix_drift=True, chrono=True,
                    recall_1a=True, event_rerank="LLM_RECALL_OR_BGE", dedup=True, early_stop=True, guard=True),
    "v5_slim": dict(hybrid=True, ppr=False, fix_drift=True, chrono=True,
                    recall_1a=True, event_rerank="LLM_RECALL_OR_BGE", dedup=True, early_stop=True, guard=True,
                    strict_gate=True),
    "v3_ab": dict(hybrid=False, ppr=False, fix_drift=False, chrono=False,
                  recall_1a=False, event_rerank="none", dedup=False, early_stop=False, guard=False),
}


def recall_params():
    if RECALL_FILE.is_file():
        data = json.loads(RECALL_FILE.read_text())
        return data.get("locked", {})
    return {}


def policy_config(arm, *, rerank_winner=None):
    cfg = dict(ARMS[arm])
    if cfg["event_rerank"] == "LLM_RECALL_OR_BGE":
        cfg["event_rerank"] = rerank_winner or "llm_recall"
    return cfg


def make_policy(work, case, trace, cfg, bge_ranker=None):
    from agent.stage5 import Stage5Policy

    params = recall_params()
    hybrid_config = dict(
        w_lex=float(params.get("w_lex", 1.0)),
        w_dense=float(params.get("w_dense", 1.0)),
        w_ppr=float(params.get("w_ppr", 0.6)),
        enable_ppr=cfg["ppr"],
    )
    bge = bge_ranker if cfg["event_rerank"] == "bge_event" else None
    return Stage5Policy(
        case["query"], work.graphs[case["history"]], work.runner.encode, trace,
        b_exemption=False,
        compact_calls=cfg["recall_1a"],
        bge=bge,
        bge_question=case["question"],
        dedup=cfg["dedup"],
        early_stop=cfg["early_stop"],
        zero_hit_guard_v2=cfg["guard"],
        hybrid_entry=cfg["hybrid"],
        hybrid_config=hybrid_config,
        fix_tool_query_drift=cfg["fix_drift"],
        chrono_view=cfg["chrono"],
        strict_gate_coverage=cfg.get("strict_gate", False),
    )


def code_fingerprint(extra=()):
    modules = ("agent/agent.py", "agent/stage5.py", "agent/hybrid_entry.py", "agent/chrono_view.py",
               "agent/stage3.py", "agent/stage4.py", "agent/stage4_index.py", "agent/time_anchor.py",
               "memory/controller.py", "memory/system.py", "llm/controller.py", "benchmarks/phase5_v5.py",
               "benchmarks/mini.py", "benchmarks/inference_trace.py", "benchmarks/stage4_judge.py",
               "benchmarks/phase5_report.py", "common/config.py", "prompts/prompts.py", *extra)
    return fingerprint({path: file_sha256(ROOT / path) for path in modules})


# ---------------------------------------------------------------- live runs

def run_arm(work, cache, arm, ids, *, cfg, bge_ranker=None, namespace=None, code=None, label=None):
    label = label or arm
    output = work.root / label
    meta = dict(arm=label, config=cfg, cases_selected=list(ids), execution="live_full_question",
                inference_workers=INFERENCE, judge_workers=JUDGE, graph_snapshots=work.graph_hash(),
                graph_source="rebuilt-isolated-v5", judge_namespace=namespace, code_sha256=code,
                hybrid_params=recall_params(),
                expected_sources={"pack_hash": work.meta["pack_hash"]})
    if output.resolve() != output:
        raise ValueError(f"Refusing redirected output: {output}")
    manifest = output / "run.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if existing != meta:
            raise ValueError(f"Resume metadata differs for {label}")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"Nonempty output directory without manifest: {label}")
        write_json(manifest, meta)
    trace_path = output / "traces.jsonl"
    done = records(trace_path)
    if not done.keys() <= set(ids) or any(row.get("exp_mode") != label for row in done.values()):
        raise ValueError(f"Unexpected existing traces for {label}")
    cases = [work.cases[qid] for qid in ids]
    pending = [c for c in cases if c["id"] not in done]
    print(f"[{label}] {len(pending)}/{len(cases)} pending; inference={INFERENCE}, Judge={JUDGE}", flush=True)
    work.load(pending)

    def answer(case):
        trace = InferenceTrace(case, label)
        cfg_local = dict(cfg)
        policy = make_policy(work, case, trace, cfg_local, bge_ranker)
        configure = policy.mechanical.install if policy.mechanical is not None else None
        prediction, support = work.runner.cuehop(
            case, work.graphs[case["history"]], work.vectors[case["id"]], trace=trace,
            stage3=policy, configure_llm=configure)
        row = trace.finalize(prediction, support or [])
        if (not isinstance(prediction, str) or not prediction.strip() or row["total_tokens"] is None
                or not row["rounds"]):
            raise ValueError(f"Incomplete inference trace: {case['id']}")
        return row

    for attempt in range(3):
        if not pending:
            break
        failures, started = [], perf_counter()
        with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
            jobs = {pool.submit(answer, case): case["id"] for case in pending}
            for job in as_completed(jobs):
                qid = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(qid)
                    print(f"[{label}] {qid}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(trace_path, row)
                    done[qid] = row
                    print(f"[{label}] {len(done)}/{len(cases)} {qid} ({row['latency_sec']:.1f}s)", flush=True)
        append(output / "inference_batches.jsonl", dict(
            pass_index=attempt, pending=len(pending), completed=len(pending) - len(failures),
            wall_sec=perf_counter() - started, failed=failures))
        if not failures:
            pending = []
            break
        failed = set(failures)
        pending = [c for c in pending if c["id"] in failed]
        print(f"[{label}] retrying {len(pending)} failed jobs after pass {attempt + 1}", flush=True)
        if attempt < 2:
            import time

            time.sleep(10)
    if pending:
        raise RuntimeError(f"[{label}] {len(pending)} failed jobs; rerun to resume")
    pred_path = output / "predictions.jsonl"
    present = records(pred_path)
    pred = {q: work.prediction(done[q]) for q in ids}
    if any(pred.get(q) != row for q, row in present.items()):
        raise ValueError(f"Predictions differ from traces: {label}")
    for qid, row in pred.items():
        if qid not in present:
            append(pred_path, row)
    scores = judge_subset(cases, pred, work.old["rag"], output, cache, JUDGE)
    return done, scores


def run_summary(traces, scores, ids, selected):
    from benchmarks.phase5 import summarize

    return summarize(traces, scores, ids, cat1=selected["cat1"], regressions=selected["regressions"])


# ---------------------------------------------------------------- preflight / recall

def preflight():
    work = RebuiltWorkload()
    free = shutil.disk_usage(PACK_ROOT).free
    report = dict(disk_free_gb=free / 1024 ** 3, disk_ok=free >= 2 * 1024 ** 3,
                  graphs=len(work.sources), pack_cases=len(work.cases),
                  pack_hash=work.meta["pack_hash"],
                  judge_cache=(PACK_ROOT / "stage4_judge.sqlite3").is_file(),
                  bge_model=(BGE_DIR / "model.safetensors").is_file(),
                  graph_hash=work.graph_hash(), graph_source="rebuilt-isolated-v5")
    # Read-only load/verification of every graph.
    verified = 0
    for hid, (sessions, dataset, path) in work.sources.items():
        graph = MemorySystem.load(path)
        if graph.raw_text != raw_turns(sessions) or not graph.episode_events:
            raise ValueError(f"Graph verification failed: {hid}")
        verified += 1
    report["verified_graphs"] = verified
    if not (report["disk_ok"] and report["judge_cache"] and report["bge_model"]
            and verified == 141 and len(work.cases) == 191):
        raise RuntimeError(f"Preflight failed: {report}")
    write_json(PACK_ROOT / "stage0_preflight.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def extract_question_keys(case_id):
    from benchmarks.phase5_report import _decode

    traces = records(PACK_ROOT / "new_baseline/traces.jsonl")
    trace = traces[case_id]
    from prompts.prompts import Prompts

    found = None
    for call in trace["calls"]:
        messages = call.get("input") or []
        if not messages or messages[0].get("role") != "system":
            continue
        if messages[0].get("content") != Prompts.QUESTION_KEY_SYSTEM_PROMPT:
            continue
        responses = call.get("response") or []
        decoded = _decode(responses[0].get("content")) if responses else None
        if isinstance(decoded, dict) and isinstance(decoded.get("keywords"), list):
            rows = []
            for row in decoded["keywords"]:
                if isinstance(row, dict) and isinstance(row.get("id"), str):
                    variants = row.get("alternatives") or []
                    if isinstance(variants, list):
                        rows.append({"id": row["id"], "alternatives": [v for v in variants if isinstance(v, str)]})
                elif isinstance(row, list) and row and isinstance(row[0], str):
                    rows.append({"id": row[0], "alternatives": [v for v in row[1:] if isinstance(v, str)]})
            stamp = decoded.get("question_time") or ""
            if rows:
                found = {"keywords": rows, "question_time": stamp if isinstance(stamp, str) else ""}
    if found is None:
        raise ValueError(f"No stored question keywords for {case_id}")
    return [found]


def hit_gold(graph, eids, gold):
    for eid in eids:
        event = graph.episode_events.get(eid)
        if event is None:
            continue
        origin = event.origin
        session = origin.split(":", 1)[0]
        for target in gold or ():
            target = str(target)
            if ":" in target:
                if origin == target or origin.startswith(target + "-"):
                    return True
            elif session == target:
                return True
    return False


def old_candidates(graph, qemb, answers, question_keys):
    controller = MemoryController(graph, None, dataset="locomo")
    controller.question_emb = qemb
    query_answers = controller.evaluate_relations_over_graph(question_keys["keywords"])
    ids, texts = [], []
    for match in query_answers.get("full_matches") or ():
        ids.append(match["value_id"])
        texts.append(match["value_id"] + ":" + match.get("value_text", ""))
    for match in query_answers.get("partial_matches") or ():
        if match.get("matched_keys", 0) >= 2:
            ids.append(match["value_id"])
            texts.append(match["value_id"] + ":" + match.get("value_text", ""))
    if len(ids) > config.K1:
        embs = np.vstack([graph.episode_events[eid].embedding for eid in ids])
        from common.utils import topk_answers_by_similarity

        top_ids, _, _, _ = topk_answers_by_similarity(qemb, embs, ids, k=config.K1, answer_texts=texts)
        ids = top_ids
    return ids, query_answers


def recall_action():
    from agent.hybrid_entry import HybridEntry
    from benchmarks.phase5 import splits as phase5_splits

    work = RebuiltWorkload()
    pack, cases, namespace, traces, scores = historical_bundle()
    selected = selection_bundle(cases, traces, scores)
    qids = list(cases)
    work.load([cases[q] for q in qids])
    variants = [
        ("old_matched_keys_ge_2", None),
        ("rrf_w_ppr_0.6", dict(w_lex=1.0, w_dense=1.0, w_ppr=0.6, enable_ppr=True)),
        ("rrf_w_ppr_0.3", dict(w_lex=1.0, w_dense=1.0, w_ppr=0.3, enable_ppr=True)),
        ("rrf_no_ppr", dict(w_lex=1.0, w_dense=1.0, w_ppr=0.0, enable_ppr=False)),
    ]
    subsets = defaultdict(list)
    for qid in qids:
        case = cases[qid]
        subsets["all"].append(qid)
        subsets[case["dataset"]].append(qid)
        if case["dataset"] == "locomo":
            subsets[f"locomo/{case['category']}"].append(qid)
        elif case["dataset"] == "longmemeval":
            subsets[f"lme/{case['category']}"].append(qid)
    subsets["v4_extra_any"] = selected["v4_extra_any"]
    subsets["v4_extra_ge2"] = selected["extra_steps"]

    results = {name: defaultdict(list) for name, _ in variants}
    for qid in qids:
        case = cases[qid]
        graph = work.graphs[case["history"]]
        qemb = work.vectors[qid]
        qkeys = extract_question_keys(qid)
        old_ids, query_answers = old_candidates(graph, qemb, None, qkeys[0])
        # query_answers already computed; reuse per variant
        gold = case.get("evidence") or []
        row = dict(id=qid, dataset=case["dataset"], category=case["category"], gold=gold)
        for name, params in variants:
            if params is None:
                ids = old_ids
            else:
                ids = HybridEntry(graph, **params).candidates(qemb, query_answers, qkeys[0])[0]
            h = hit_gold(graph, ids, gold)
            row[name] = h
            for subset, members in subsets.items():
                if qid in members:
                    results[name][subset].append(h)
    summary = {}
    for name, _ in variants:
        summary[name] = {subset: dict(recall=float(np.mean(values)), n=len(values))
                         for subset, values in sorted(results[name].items())}
    # Lock the best of the pre-declared PPR weights by full-set Recall@K1 only.
    candidates = [dict(w_lex=1.0, w_dense=1.0, w_ppr=w, enable_ppr=True) for w in (0.6, 0.3)]
    best = max(candidates, key=lambda item: (
        summary[f"rrf_w_ppr_{item['w_ppr']}"]["all"]["recall"],
        summary[f"rrf_w_ppr_{item['w_ppr']}"]["locomo-plus"]["recall"], item["w_ppr"]))
    locked = dict(best, selected_on="all_191_recall_at_K1")
    write_json(PACK_ROOT / "stage05_recall.json", dict(
        namespace=namespace, variants=summary, locked=locked, graph_snapshots=work.graph_hash(),
        subsets={k: len(v) for k, v in subsets.items()}))
    print("Stage 0.5 Recall@K1 (rebuilt frozen graphs):", flush=True)
    header = f"{'variant':24s}" + "".join(f"{s:>18s}" for s in ("all", "locomo", "locomo-plus", "longmemeval",
                                                                   "v4_extra_any"))
    print(header)
    for name, _ in variants:
        s = summary[name]
        print(f"{name:24s}" + "".join(f"{s.get(k, {}).get('recall', 0):18.4f}" for k in
                                         ("all", "locomo", "locomo-plus", "longmemeval", "v4_extra_any")))
    return summary


# ---------------------------------------------------------------- gates & sequence

def stats_for(traces, scores, ids, selected):
    return run_summary(traces, scores, ids, selected)


def smoke1_gate(state):
    ab, r1 = state["control_smoke"]["v3_ab"], state["control_smoke"]["v4_route1"]
    entry = state["smoke"]["s1_entry_view"]
    arms = {name: state["smoke"][name] for name in ("s1_full_1a", "s1_full_bge")}
    ab_correct = ab["correct"]; r1_correct = r1["correct"]
    entry_ok = (entry["correct"] >= ab_correct and entry["steps_per_question"] <= ab["steps_per_question"] + 0.30
                and entry["tokens_per_question"] <= ab["tokens_per_question"] * 1.05)
    correct_min = max(r1_correct + 2, ab_correct - 1)
    steps_max = ab["steps_per_question"]
    checks = {name: dict(score=stats["correct"] >= correct_min,
                         steps=stats["steps_per_question"] <= steps_max,
                         truncation=stats["truncation_fallbacks"] == 0,
                         tokens=stats["tokens_per_question"] < r1["tokens_per_question"],
                         ) for name, stats in arms.items()}
    llm, bge = arms["s1_full_1a"], arms["s1_full_bge"]
    bge_preferred = ((bge["correct"] > llm["correct"] or
                      (bge["correct"] == llm["correct"] and
                       bge["tokens_per_question"] <= llm["tokens_per_question"] - 800))
                     and bge["latency_per_question"] - llm["latency_per_question"] <= 5.0)
    if not entry_ok:
        winner = None
    elif all(checks["s1_full_bge"].values()) and bge_preferred:
        winner = "s1_full_bge"
    elif all(checks["s1_full_1a"].values()):
        winner = "s1_full_1a"
    elif all(checks["s1_full_bge"].values()):
        winner = "s1_full_bge"
    else:
        winner = None
    return dict(entry_ok=entry_ok, correct_min=correct_min, steps_max=steps_max,
                checks=checks, bge_preferred=bge_preferred, winner=winner)


def smoke2_gate(items, stats):
    triggered = [row for row in items if row["triggered"]]
    return dict(expected_triggers_present=({row["id"] for row in triggered} == set(EXPECTED_TRIGGERS)),
                triggered_correct=sum(row["score"] for row in triggered) >= 3,
                triggered_tokens=sum(row["tokens"] for row in triggered) <= 70000,
                abs_correct=sum(row["score"] for row in items) >= 5,
                zero_hit_triggered_ids=sorted(row["id"] for row in triggered))


def full_gate(stats, groups, normal_zero_hit=()):
    return dict(total=stats["correct"] >= 154,
                abs=groups.get("_abs", {}).get("correct", 0) >= 5,
                plus=groups.get("locomo-plus", {}).get("correct", 0) >= 51,
                normal_zero_hit=not set(normal_zero_hit))


def groups_for(cases, scores):
    from benchmarks.phase5 import splits

    return splits(cases, scores)


def sequence(args):
    from agent.stage5 import BGEEventRanker

    work = RebuiltWorkload()
    pack, cases, namespace, traces, scores = historical_bundle()
    selected = selection_bundle(cases, traces, scores)
    state = dict(status="running", graph_snapshots=work.graph_hash(), graph_source="rebuilt-isolated-v5",
                 selection={k: len(v) if isinstance(v, list) else v for k, v in selected.items()},
                 historical={arm: stats_for(traces[arm], scores[arm], list(cases), selected)
                             for arm in HISTORICAL},
                 historical_smoke={arm: stats_for(traces[arm], scores[arm], selected["smoke1"], selected)
                                   for arm in HISTORICAL[1:]},
                 control_smoke={}, control_provenance={},
                 smoke={}, smoke2=None, gates={}, full={}, groups={}, winner=None, rerank_winner=None,
                 flips={}, arm_configs={})
    fresh_smoke = {}
    for label, arm in (("v3_ab_rebuilt_smoke", "v3_ab"), ("v4_route1_rebuilt_smoke", "v4_route1")):
        trace_path, score_path = PACK_ROOT / label / "traces.jsonl", PACK_ROOT / label / "scores.jsonl"
        if trace_path.is_file() and score_path.is_file():
            tr, sc = records(trace_path), records(score_path)
            if set(selected["smoke1"]) <= set(tr) and set(selected["smoke1"]) <= set(sc):
                fresh_smoke[arm] = stats_for(tr, sc, selected["smoke1"], selected)
    for arm in ("v3_ab", "v4_route1"):
        if arm in fresh_smoke:
            state["control_smoke"][arm] = fresh_smoke[arm]
            state["control_provenance"][arm] = "fresh_same_rebuilt_graph_smoke1"
        else:
            state["control_smoke"][arm] = state["historical_smoke"][arm]
            state["control_provenance"][arm] = "historical_original_graphs"

    def publish():
        write_json(PACK_ROOT / "phase5_summary.json", state)
        (PACK_ROOT / "phase5_report.md").write_text(render_report(state), encoding="utf-8")

    ranker_box = [None]

    def ensure_ranker():
        if ranker_box[0] is None:
            ranker_box[0] = BGEEventRanker(BGE_DIR)
        return ranker_box[0]

    def run_selected(arm, ids, *, label=None, cfg=None):
        cfg = cfg or policy_config(arm, rerank_winner=state.get("rerank_winner"))
        ranker = ensure_ranker() if cfg["event_rerank"] == "bge_event" else None
        tr, sc = run_arm(work, cache, arm, ids, cfg=cfg, bge_ranker=ranker,
                         namespace=namespace, code=code, label=label or arm)
        stats = stats_for(tr, sc, ids, selected)
        state.setdefault("arm_configs", {})[label or arm] = cfg
        return tr, sc, stats

    cache = JudgeCache(PACK_ROOT, namespace)
    code = code_fingerprint()
    publish()

    # Stage 1A
    for arm in ("s1_entry_view", "s1_full_1a", "s1_full_bge"):
        state["status"] = f"stage1a:{arm}"; publish()
        _, _, stats = run_selected(arm, selected["smoke1"])
        state["smoke"][arm] = stats; publish()
    gate1 = smoke1_gate(state)
    state["gates"]["smoke1"] = gate1
    state["winner"] = gate1["winner"]
    state["rerank_winner"] = ("bge_event" if gate1["winner"] == "s1_full_bge" else "llm_recall")
    publish()
    if not gate1["winner"]:
        state.update(status="stopped_smoke1", reason="Stage 1A 门槛未通过，已停机。")
        publish()
        return 3

    # Stage 1B
    state["status"] = "stage1b"; publish()
    winner_cfg = dict(policy_config(state["winner"], rerank_winner=state["rerank_winner"]))
    winner_cfg["guard"] = True
    tr, sc = run_arm(work, cache, "v5_abs_smoke", selected["abs"], cfg=winner_cfg,
                     bge_ranker=ensure_ranker() if winner_cfg["event_rerank"] == "bge_event" else None,
                     namespace=namespace, code=code, label="s1_abs_smoke")
    stats = stats_for(tr, sc, selected["abs"], selected)
    items = []
    for qid in selected["abs"]:
        row, grade = tr[qid], sc[qid]["cuehop"]
        zero_events = [e for e in row.get("interventions", []) if e.get("kind") == "v5_zero_hit_guard"]
        triggered = any(e.get("triggered") for e in zero_events)
        items.append(dict(id=qid, triggered=triggered, prediction=row["prediction"],
                          reference=work.cases[qid]["answer"], score=grade["score"],
                          reason=grade["reason"], steps=row["n_steps"], tokens=row["total_tokens"]))
    state["smoke2"] = dict(stats=stats, items=items)
    gate2 = smoke2_gate(items, stats)
    state["gates"]["smoke2"] = gate2
    publish()
    if not (gate2["expected_triggers_present"] and gate2["triggered_correct"]
            and gate2["triggered_tokens"] and gate2["abs_correct"]):
        state.update(status="stopped_smoke2", reason="Stage 1B 门槛未通过，已停机。")
        publish()
        return 4

    # Stage 2
    order = [("v5_entry_view", False), ("v5_full", True)]
    if args.ablations:
        order = [("v5_entry_view", False), ("v5_cascade_nodedup", False),
                 ("v5_cascade", False), ("v5_full", True)]
    for arm, _ in order:
        state["status"] = f"stage2:{arm}"; publish()
        cfg = policy_config(arm, rerank_winner=state["rerank_winner"])
        ranker = ensure_ranker() if cfg["event_rerank"] == "bge_event" else None
        tr, sc = run_arm(work, cache, arm, list(cases), cfg=cfg, bge_ranker=ranker,
                         namespace=namespace, code=code)
        stats = stats_for(tr, sc, list(cases), selected)
        groups = groups_for(cases, sc)
        state["full"][arm] = stats
        state["groups"][arm] = groups
        state["arm_configs"] = state.get("arm_configs", {})
        state["arm_configs"][arm] = cfg
        if arm == "v5_full":
            normal_zero = [q for q in cases if not q.endswith("_abs")]
            triggered = stats.get("zero_hit_ids", [])
            state["gates"]["full"] = full_gate(stats, groups, set(triggered) & set(normal_zero))
        before = scores["v3_ab"]
        delta = {q: sc[q]["cuehop"]["score"] - before[q]["cuehop"]["score"] for q in cases}
        state["flips"][arm] = dict(fixed=[q for q in delta if delta[q] > 0],
                                   regressed=[q for q in delta if delta[q] < 0])
        publish()
    state.update(status="complete", reason="Stage 2 完成。")
    publish()
    return 0


def render_report(state):
    lines = ["# 阶段 5 实验报告（v5 底层机制重构）", ""]
    lines += [f"状态：{state.get('status')}", f"底图：{state.get('graph_source', 'rebuilt-isolated-v5')} ({state.get('graph_snapshots')})", ""]
    if state.get("reason"):
        lines += [f"说明：{state['reason']}", ""]
    lines += ["## 冒烟 1（固定 42 题）", "",
              "| 臂 | 正确 | Cat1 | 历史退步修复 | 步/题 | Token/题 | 秒/题 | 截断回退 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("v3_ab", "v4_route1"):
        st = state.get("control_smoke", {}).get(arm)
        if st:
            provenance = state.get("control_provenance", {}).get(arm, "")
            lines.append(f"| {arm}（{provenance}） | {st['correct']}/{st['questions']} | {st['cat1_correct']}/{st['cat1_n']} | "
                         f"{st['regressions_fixed']}/{st['regressions_n']} | {st['steps_per_question']:.2f} | "
                         f"{st['tokens_per_question']:,.0f} | {st['latency_per_question']:.1f} | {st['truncation_fallbacks']} |")
    for arm in ("s1_entry_view", "s1_full_1a", "s1_full_bge"):
        st = state.get("smoke", {}).get(arm)
        if st:
            lines.append(f"| {arm} | {st['correct']}/{st['questions']} | {st['cat1_correct']}/{st['cat1_n']} | "
                         f"{st['regressions_fixed']}/{st['regressions_n']} | {st['steps_per_question']:.2f} | "
                         f"{st['tokens_per_question']:,.0f} | {st['latency_per_question']:.1f} | {st['truncation_fallbacks']} |")
    lines += ["", "## 冒烟 2（7 道 _abs）", ""]
    if state.get("smoke2"):
        for item in state["smoke2"]["items"]:
            lines.append(f"- `{item['id']}` 触发={item['triggered']} 分={item['score']} 步={item['steps']} "
                         f"Token={item['tokens']} 预测：{item['prediction']} | Judge：{item['reason']}")
    else:
        lines.append("未运行。")
    lines += ["", "## 191 题全量", "",
              "| 臂 | 正确 | 准确率 | 步/题 | Token/题 | 秒/题 | 截断回退 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("new_baseline", "v3_ab", "v4_route1"):
        st = state.get("historical", {}).get(arm)
        if st:
            lines.append(f"| {arm} | {st['correct']}/{st['questions']} | {100*st['correct']/st['questions']:.2f}% | "
                         f"{st['steps_per_question']:.2f} | {st['tokens_per_question']:,.0f} | "
                         f"{st['latency_per_question']:.1f} | {st['truncation_fallbacks']} |")
    for arm, st in state.get("full", {}).items():
        lines.append(f"| {arm} | {st['correct']}/{st['questions']} | {100*st['correct']/st['questions']:.2f}% | "
                     f"{st['steps_per_question']:.2f} | {st['tokens_per_question']:,.0f} | "
                     f"{st['latency_per_question']:.1f} | {st['truncation_fallbacks']} |")
    lines += ["", "## 分组", ""]
    for arm, groups in state.get("groups", {}).items():
        lines.append(f"- {arm}：" + "，".join(f"{k} {v['correct']}/{v['n']}" for k, v in sorted(groups.items())))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- CLI

def build_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "recall", "sequence", "run"))
    cli.add_argument("--arm", choices=sorted(ARMS))
    cli.add_argument("--output-name")
    cli.add_argument("--ids", choices=("smoke1", "abs", "full"))
    cli.add_argument("--ablations", action="store_true")
    # Independent switches for ad-hoc runs / ablations.
    cli.add_argument("--enable_hybrid_entry", action="store_true")
    cli.add_argument("--enable_ppr", action="store_true")
    cli.add_argument("--fix_tool_query_drift", action="store_true")
    cli.add_argument("--enable_recall_1a", action="store_true")
    cli.add_argument("--event_rerank_mode", choices=("none", "llm_recall", "bge_event"), default="none")
    cli.add_argument("--enable_zero_hit_guard_v2", action="store_true")
    cli.add_argument("--enable_dedup_early_stop", action="store_true")
    cli.add_argument("--enable_chrono_view", action="store_true")
    cli.add_argument("--w_lex", type=float, default=None)
    cli.add_argument("--w_dense", type=float, default=None)
    cli.add_argument("--w_ppr", type=float, default=None)
    return cli


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.action == "preflight":
        preflight()
        return 0
    if args.action == "recall":
        recall_action()
        return 0
    if args.action == "run":
        if not args.ids:
            raise SystemExit("--ids is required for run")
        work = RebuiltWorkload()
        pack, cases, namespace, traces, scores = historical_bundle()
        selected = selection_bundle(cases, traces, scores)
        ids = {"smoke1": selected["smoke1"], "abs": selected["abs"], "full": list(cases)}[args.ids]
        if args.arm:
            cfg = policy_config(args.arm)
        else:
            cfg = dict(hybrid=args.enable_hybrid_entry, ppr=args.enable_ppr,
                       fix_drift=args.fix_tool_query_drift, chrono=args.enable_chrono_view,
                       recall_1a=args.enable_recall_1a, event_rerank=args.event_rerank_mode,
                       dedup=args.enable_dedup_early_stop, early_stop=args.enable_dedup_early_stop,
                       guard=args.enable_zero_hit_guard_v2)
        if args.arm and any(v is not None for v in (args.w_lex, args.w_dense, args.w_ppr)):
            rec = json.loads(RECALL_FILE.read_text()) if RECALL_FILE.is_file() else {}
            locked = dict(rec.get("locked", {}))
            for key in ("w_lex", "w_dense", "w_ppr"):
                val = getattr(args, key)
                if val is not None:
                    locked[key] = val
            write_json(RECALL_FILE, dict(rec, locked=locked, overridden_by_cli=True))
        ranker = None
        if cfg["event_rerank"] == "bge_event":
            from agent.stage5 import BGEEventRanker

            ranker = BGEEventRanker(BGE_DIR)
        cache = JudgeCache(PACK_ROOT, namespace)
        code = code_fingerprint()
        tr, sc = run_arm(work, cache, args.output_name or args.arm or "custom", ids, cfg=cfg,
                         bge_ranker=ranker, namespace=namespace, code=code,
                         label=args.output_name or args.arm or "custom")
        stats = stats_for(tr, sc, ids, selected)
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
        return 0
    return sequence(args)


if __name__ == "__main__":
    raise SystemExit(main())
