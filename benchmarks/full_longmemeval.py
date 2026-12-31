"""Full LongMemEval-S (500 questions) runner for CueHop (v5_full), MRAgent, RAG and the
official LongMemEval Judge.

Design points (per the frozen experiment execution sheet):
- All 500 LongMemEval-S samples use their complete conversation histories (23,867
  sessions in total), one read-only memory graph per sample.  CueHop and MRAgent
  share exactly the same 500 graph snapshots (verified by content hashes).
- Graph construction and every QA arm are resumable per sample id.
- Graph building records real API usage (prompt / completion / total tokens) and
  wall time per session, plus per-graph disk usage and remaining disk space.
- The forced final-round parser fix committed in 950885d is used identically by
  both CueHop and MRAgent (Runner.cuehop with stage3=v5_full policy or None).
- The official LongMemEval Judge templates from
  baselines/memory_toolkits/inference_utils/prompts.py are used unchanged with
  temperature=0 and a shared local cache.
"""

import argparse
import hashlib
import inspect
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from threading import Lock
from time import perf_counter

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, Runner, TOP_K, append, raw_turns, records, render, write_json
from benchmarks.mini_data import fingerprint
from benchmarks.phase5_v5 import policy_config, recall_params

DATASET = "longmemeval"
AGENT_DATASET = "LM"
SPLIT_ROOT = ROOT / "result" / "full-longmemeval"
DATA_PATH = ROOT / "data" / "dataset_LM.json"
DATA_SIZE = 275038753
DATA_SHA = "90406ae8a2df5ce809e0f8000727f12eb37006395d069eea3163dacda69f1aa7"
INFERENCE, JUDGE = 48, 32
ARM = "v5_full"
CATEGORIES = ("single-session-user", "single-session-assistant", "single-session-preference",
              "multi-session", "temporal-reasoning", "knowledge-update")
TOP_K_RAG = TOP_K
MIN_FREE_GB = 5.0
SMOKE_SEED = "cuehop-full-longmemeval-smoke10-v1"
MODULES = (
    "agent/agent.py", "agent/stage5.py", "agent/hybrid_entry.py", "agent/chrono_view.py",
    "agent/stage3.py", "agent/stage4.py", "agent/stage4_index.py", "agent/time_anchor.py",
    "benchmarks/full_longmemeval.py", "benchmarks/mini.py", "benchmarks/inference_trace.py",
    "benchmarks/mini_data.py", "benchmarks/phase5_v5.py", "benchmarks/phase5_graph_stream.py",
    "llm/controller.py", "memory/controller.py", "memory/system.py", "common/config.py",
    "prompts/prompts.py",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_fingerprint():
    return fingerprint({path: sha256_file(ROOT / path) for path in MODULES})


def read_selection():
    from common.model_settings import load_selection
    from common import config

    _, judge, embedding = load_selection()
    return dict(chat=config.MODEL, rewrite=config.RE_MODEL, judge=judge, embedding=str(embedding))


# ---------------------------------------------------------------- data pack

def sessions_from_conversation(conversation):
    """Return all dated sessions for one LongMemEval-S sample.

    Turn ids keep the source ``dia_id`` values (D{session}:{turn}); the
    ``qa.evidence`` annotations use the same ids.  Blank turns are skipped
    without renumbering so evidence ids remain aligned.
    """
    keys = sorted((k for k in conversation if re.fullmatch(r"session_\d+", k)),
                  key=lambda k: int(k.split("_")[1]))
    sessions = []
    for index, key in enumerate(keys, 1):
        if key != f"session_{index}":
            raise ValueError(f"Unexpected session ordering: {key} at {index}")
        date = conversation.get(f"{key}_date_time")
        if not isinstance(date, str) or not date.strip():
            raise ValueError(f"Missing date for {key}")
        turns = []
        for turn in conversation[key]:
            text = turn.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            turns.append({"id": turn["dia_id"], "speaker": turn["speaker"], "text": text})
        sessions.append({"date": date, "turns": turns})
    return sessions


def load_pack(verify_sha=True):
    path = DATA_PATH
    if not path.is_file():
        raise SystemExit(f"Missing dataset: {path}")
    if path.stat().st_size != DATA_SIZE:
        raise SystemExit(f"Unexpected dataset size: {path.stat().st_size} != {DATA_SIZE}")
    if verify_sha:
        digest = sha256_file(path)
        if digest != DATA_SHA:
            raise SystemExit(f"Unexpected dataset sha256: {digest}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 500:
        raise SystemExit(f"Expected 500 LongMemEval-S samples, got {len(raw) if isinstance(raw, list) else type(raw)}")
    histories, cases = {}, []
    for row in raw:
        sid = row["sample_id"]
        if sid in histories:
            raise SystemExit(f"Duplicate sample id: {sid}")
        qa_list = row.get("qa") or []
        if len(qa_list) != 1:
            raise SystemExit(f"Expected one qa per sample, got {len(qa_list)} for {sid}")
        qa = qa_list[0]
        meta = row["metadata"]
        qtype = meta["question_type"]
        if qa.get("category") and qa["category"] != qtype:
            raise SystemExit(f"Category mismatch for {sid}: {qa['category']} != {qtype}")
        sessions = sessions_from_conversation(row["conversation"])
        histories[sid] = sessions
        evidence = [str(item) for item in (qa.get("evidence") or [])]
        evidence_sessions = sorted({ev.split(":")[0] for ev in evidence})
        cases.append(dict(
            id=sid, dataset=DATASET, history=sid, category=qtype,
            question=qa["question"], query=qa["question"], answer=str(qa.get("answer", "")),
            question_date=meta.get("question_date"), evidence=evidence,
            evidence_sessions=evidence_sessions, is_abs=sid.endswith("_abs"),
            answer_session_ids=list(meta.get("answer_session_ids") or []),
        ))
    if len(cases) != 500:
        raise SystemExit(f"Expected 500 cases, got {len(cases)}")
    total_sessions = sum(len(v) for v in histories.values())
    if total_sessions != 23867:
        raise SystemExit(f"Expected 23867 sessions, got {total_sessions}")
    by_type = Counter(c["category"] for c in cases)
    expected = {"single-session-user": 70, "single-session-assistant": 56,
                "single-session-preference": 30, "multi-session": 133,
                "temporal-reasoning": 133, "knowledge-update": 78}
    if dict(by_type) != expected:
        raise SystemExit(f"Unexpected question type distribution: {dict(by_type)}")
    abs_count = sum(1 for c in cases if c["is_abs"])
    if abs_count != 30:
        raise SystemExit(f"Expected 30 _abs questions, got {abs_count}")
    history_hashes = {hid: fingerprint(sessions) for hid, sessions in histories.items()}
    pack = dict(
        cases=cases, histories=histories,
        pack_hash=fingerprint("full-longmemeval-v1", cases, history_hashes),
        dataset_sha256=DATA_SHA, source=str(DATA_PATH.relative_to(ROOT)),
        sessions_total=total_sessions, abs_count=abs_count,
    )
    return pack


def select_cases(pack, args):
    cases = pack["cases"]
    if getattr(args, "ids", None):
        wanted = [item.strip() for item in args.ids.split(",") if item.strip()]
        index = {c["id"]: c for c in cases}
        missing = [qid for qid in wanted if qid not in index]
        if missing:
            raise SystemExit(f"Unknown case ids: {missing}")
        cases = [index[qid] for qid in wanted]
    if getattr(args, "limit", None) is not None:
        if args.limit < 1:
            raise SystemExit("--limit must be positive")
        cases = cases[:args.limit]
    if not cases:
        raise SystemExit("No cases selected")
    return cases


def _guard_would_trigger(case, sessions):
    """True when zero_hit_guard's exact-term scan finds at least one absent target."""
    from agent.stage4_index import scan_targets, tokens

    targets = scan_targets(case["question"])
    if not targets:
        return False
    raw_words = []
    for session in sessions:
        for turn in session["turns"]:
            content = f"{turn['speaker']}:{turn['text']}"
            _, sep, text = content.partition(":")
            raw_words.append(tokens(text if sep else content))
    for target in targets:
        term = tokens(target)
        hit = any(words[i:i + len(term)] == term
                  for words in raw_words for i, word in enumerate(words) if word == term[0])
        if hit:
            return False
    return True


def smoke_ids(pack):
    """Deterministic 10-case smoke slice: all 6 types, >=2 _abs (guard-triggering), >=2 assistant."""
    cases = pack["cases"]
    order = {c["id"]: i for i, c in enumerate(cases)}

    def pick(pool, n):
        return sorted(pool, key=lambda c: fingerprint(SMOKE_SEED, c["id"]))[:n]

    non_abs = [c for c in cases if not c["is_abs"]]
    abs_cases = [c for c in cases if c["is_abs"]]
    chosen = []
    chosen += pick([c for c in non_abs if c["category"] == "single-session-assistant"], 2)
    for category in ("single-session-user", "single-session-preference", "multi-session",
                     "temporal-reasoning", "knowledge-update"):
        chosen += pick([c for c in non_abs if c["category"] == category], 1)
    chosen += pick(abs_cases, 2)
    selected_ids = {c["id"] for c in chosen}
    chosen += pick([c for c in non_abs if c["category"] == "temporal-reasoning"
                    and c["id"] not in selected_ids], 1)
    # Prefer two _abs cases on which zero_hit_guard actually has absent exact targets,
    # so the Stage 1 smoke really exercises the guard path (not just a no-op scan).
    triggering = [c for c in abs_cases
                  if _guard_would_trigger(c, pack["histories"][c["history"]])]
    if len(triggering) >= 2:
        chosen = [c for c in chosen if not c["is_abs"]]
        chosen += sorted(triggering, key=lambda c: fingerprint(SMOKE_SEED + "-abs", c["id"]))[:2]
    chosen = sorted({c["id"]: c for c in chosen}.values(), key=lambda c: order[c["id"]])
    if len(chosen) != 10:
        raise SystemExit(f"Smoke slice must have 10 cases, got {len(chosen)}")
    if len({c["category"] for c in chosen}) != 6:
        raise SystemExit("Smoke slice does not cover all 6 categories")
    if sum(c["is_abs"] for c in chosen) < 2 or sum(c["category"] == "single-session-assistant" for c in chosen) < 2:
        raise SystemExit("Smoke slice missing required _abs / assistant cases")
    return [c["id"] for c in chosen]


# ---------------------------------------------------------------- graph helpers

def history_key_maps(pack):
    """Map session cache key -> history id and history id -> [session keys]."""
    by_key, by_history = {}, {}
    for hid, sessions in pack["histories"].items():
        keys = []
        for session in sessions:
            key = fingerprint(render(session))
            by_key[key] = hid
            keys.append(key)
        by_history[hid] = keys
    return by_key, by_history


def graph_path(runner, hid, sessions):
    return runner.cache / "graphs" / (fingerprint(AGENT_DATASET, sessions) + ".pkl")


def session_cache_path(runner, key):
    return runner.cache / "sessions" / (key + ".json")


def load_graph(runner, pack, case, *, read_only=False):
    from memory.system import MemorySystem

    sessions = pack["histories"][case["history"]]
    path = graph_path(runner, case["history"], sessions)
    if not path.is_file():
        raise FileNotFoundError(f"Graph missing for {case['history']}: {path}")
    if read_only:
        # Never create or modify graph files for the shared read-only arm.
        graph = MemorySystem.load(path)
    else:
        graph = MemorySystem.load(path)
    if graph.raw_text != raw_turns(sessions):
        raise ValueError(f"Graph dialogue mismatch for {case['history']}")
    return graph


class RecordingRunner(Runner):
    """StreamGraphRunner-style no-thinking streaming graph builder with real usage recording.

    Uses the repo's validated v5A new-graph streaming settings
    (reasoning_effort="none", response_format=json_object, stream=True,
    max_tokens=32768, strict whole-response JSON parser) while keeping the exact
    original rewrite / keyword prompts and schemas.  Every built session appends
    the actual API usage (prompt / completion / total tokens) and wall time.
    """

    def __init__(self, cache, workers, *, usage_path, tag, history_by_key, disk_monitor_path):
        super().__init__(cache, workers)
        self.usage_path = Path(usage_path)
        self.disk_monitor_path = Path(disk_monitor_path)
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        self.disk_monitor_path.parent.mkdir(parents=True, exist_ok=True)
        self.tag = tag
        self.history_by_key = history_by_key
        self._usage_lock = Lock()
        self._existing = set()
        self._built = 0
        if self.usage_path.exists():
            for line in self.usage_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        self._existing.add(json.loads(line)["key"])
                    except Exception:
                        continue

    @staticmethod
    def _stream_object(client, model, stage, system, user, *, temperature=0.0,
                       max_tokens=None, wall_timeout=None):
        from benchmarks.phase5_graph_stream import STREAM_SPEC, BuildCallError, decode_object
        from common.model_settings import supports_thinking_params

        limit_tokens = max_tokens or STREAM_SPEC["max_tokens"]
        limit_wall = wall_timeout or STREAM_SPEC["wall_timeout"]
        started = perf_counter()
        content, finish, usage, visible = [], None, None, 0
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=temperature, top_p=1.0, seed=66,
                max_tokens=limit_tokens,
                stream=True, stream_options={"include_usage": True},
                response_format={"type": "json_object"},
            )
            if supports_thinking_params(model):
                kwargs["reasoning_effort"] = "none"
            with client.chat.completions.create(**kwargs) as stream:
                for chunk in stream:
                    if perf_counter() - started > limit_wall:
                        raise BuildCallError(f"{stage}: wall timeout, received {visible} characters")
                    if chunk.usage is not None:
                        usage = chunk.usage
                    for choice in chunk.choices:
                        delta = choice.delta
                        if getattr(delta, "reasoning_content", None):
                            raise BuildCallError(f"{stage}: gateway unexpectedly returned reasoning")
                        if delta.content:
                            content.append(delta.content)
                            visible += len(delta.content)
                        if choice.finish_reason:
                            finish = choice.finish_reason
        except BuildCallError:
            raise
        except Exception as exc:
            raise BuildCallError(f"{stage}: {type(exc).__name__}: {str(exc)[:200]}") from exc
        if finish != "stop" or not content:
            raise BuildCallError(f"{stage}: incomplete output ({finish}, {visible} characters)")
        obj = decode_object(stage, "".join(content))
        usage_dict = None
        if usage is not None:
            usage_dict = {field: getattr(usage, field, None)
                          for field in ("prompt_tokens", "completion_tokens", "total_tokens")}
            if usage_dict["total_tokens"] is None and all(
                    isinstance(usage_dict[k], int) for k in ("prompt_tokens", "completion_tokens")):
                usage_dict["total_tokens"] = usage_dict["prompt_tokens"] + usage_dict["completion_tokens"]
        return obj, usage_dict, perf_counter() - started

    def _build_session(self, text, path, dataset):
        import httpx
        from openai import OpenAI

        from agent.agent import Agent
        from benchmarks.phase5_graph_stream import STREAM_SPEC, BuildCallError
        from prompts.prompts import Prompts
        from prompts.schema import check_key_json, check_rewrite_json

        started = perf_counter()
        key = Path(path).stem
        checkpoint = self.cache / "rewrites" / path.name
        meta_path = self.cache / "rewrites" / (path.stem + ".usage.json")
        usage_parts = []
        rewrite = None
        sanitized = False

        def strict_problem(obj):
            if not isinstance(obj.get("topics"), dict):
                return "topics must be an object"
            if any(not isinstance(v, str) for v in obj.get("topics", {}).values()):
                return "topics values must be strings"
            ps = obj.get("personal_sentences")
            if not isinstance(ps, list):
                return "personal_sentences must be an array"
            for idx, item in enumerate(ps):
                if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                        or not isinstance(item.get("text"), str)):
                    return f"personal_sentences[{idx}] must be an object with string id/text"
            for idx, sentence in enumerate(obj.get("sentence", [])):
                if not isinstance(sentence.get("topic"), list):
                    return f"sentence[{idx}].topic must be an array"
            return None

        def sanitize(obj):
            cleaned = dict(obj)
            topics = cleaned.get("topics")
            cleaned["topics"] = ({k: v for k, v in topics.items() if isinstance(v, str)}
                                 if isinstance(topics, dict) else {})
            ps = cleaned.get("personal_sentences")
            cleaned["personal_sentences"] = ([item for item in ps
                                              if isinstance(item, dict)
                                              and isinstance(item.get("id"), str)
                                              and isinstance(item.get("text"), str)]
                                             if isinstance(ps, list) else [])
            for sentence in cleaned.get("sentence", []):
                if not isinstance(sentence.get("topic"), list):
                    sentence["topic"] = []
            return cleaned

        if checkpoint.is_file():
            try:
                candidate = json.loads(checkpoint.read_text(encoding="utf-8"))
            except Exception:
                candidate = None
            if isinstance(candidate, dict):
                okay, _ = check_rewrite_json(candidate, text)
                if okay and candidate.get("sentence") and strict_problem(candidate) is None:
                    rewrite = candidate
                    if meta_path.is_file():
                        try:
                            usage_parts.extend(json.loads(meta_path.read_text(encoding="utf-8"))
                                               .get("usage_parts", []))
                        except Exception:
                            pass
            if rewrite is None:
                checkpoint.unlink(missing_ok=True)
                meta_path.unlink(missing_ok=True)

        with OpenAI(api_key=self.config.API_KEY, base_url=self.config.API_BASE_URL,
                    timeout=httpx.Timeout(STREAM_SPEC["read_timeout"], connect=6),
                    max_retries=STREAM_SPEC["retries"]) as client:
            rewrite_max_tokens = (STREAM_SPEC["max_tokens"] if len(text) <= 24000
                                  else (65536 if len(text) <= 48000 else 98304))
            rewrite_wall = STREAM_SPEC["wall_timeout"] if len(text) <= 24000 else 1800
            if rewrite is None:
                last_err = ""
                rewrite_parts = []
                fallback_candidate = None
                for attempt in range(3):
                    system = Prompts.REWRITE_SYSTEM_PROMPT
                    if attempt:
                        system += "The previous run failed with the following error:" + last_err
                    try:
                        obj, usage, _ = self._stream_object(
                            client, self.config.MODEL, f"{key[:12]} rewrite",
                            system,
                            Prompts.extract_rewrite_prompt(json.dumps(text, ensure_ascii=False)),
                            temperature=0.0 if attempt == 0 else 1.0,
                            max_tokens=rewrite_max_tokens, wall_timeout=rewrite_wall)
                    except BuildCallError as exc:
                        last_err = str(exc)
                        continue
                    if usage is not None:
                        rewrite_parts.append(usage)
                    Agent._normalize_sentence_ids(obj)
                    okay, reason = check_rewrite_json(obj, text)
                    problem = strict_problem(obj) if okay and obj.get("sentence") else None
                    if okay and obj.get("sentence"):
                        fallback_candidate = obj
                    if okay and obj.get("sentence") and problem is None:
                        rewrite = obj
                        break
                    last_err = str(problem or reason or "invalid rewrite")
                if rewrite is None and fallback_candidate is not None:
                    rewrite = sanitize(fallback_candidate)
                    sanitized = True
                if rewrite is None:
                    raise BuildCallError(f"{key[:12]} rewrite: schema validation failed: {last_err}")
                usage_parts.extend(rewrite_parts)
                write_json(checkpoint, rewrite)
                write_json(meta_path, {"usage_parts": rewrite_parts})

            rows = [{k: row[k] for k in ("id", "text")} for row in rewrite["sentence"]]
            keys = None
            last_err = ""
            for attempt in range(3):
                system = Prompts.KEYWORD_SYSTEM_PROMPT
                if attempt:
                    system += "The previous run failed with the following error:" + last_err
                try:
                    obj, usage, _ = self._stream_object(
                        client, self.config.MODEL, f"{key[:12]} keywords",
                        system,
                        Prompts.extract_keyword_prompt(json.dumps(rows, ensure_ascii=False), "[]"),
                        temperature=0.0 if attempt == 0 else 0.5)
                except BuildCallError as exc:
                    last_err = str(exc)
                    continue
                if usage is not None:
                    usage_parts.append(usage)
                okay, reason = check_key_json(obj, rows)
                if not okay:
                    last_err = str(reason or "invalid keywords")
                    continue
                if Counter(row["sentence_id"] for row in obj.get("sentence", [])) != Counter(row["id"] for row in rows):
                    last_err = "invalid schema or incomplete sentence IDs"
                    continue
                keys = obj
                break
            if keys is None:
                raise BuildCallError(f"{key[:12]} keywords: invalid schema or incomplete sentence IDs: {last_err}")

        write_json(path, [rewrite, keys])
        wall = perf_counter() - started
        complete = (len(usage_parts) >= 2
                    and all(isinstance(u.get(k), int) for u in usage_parts
                            for k in ("prompt_tokens", "completion_tokens", "total_tokens")))
        prompt = sum(u["prompt_tokens"] for u in usage_parts
                     if isinstance(u.get("prompt_tokens"), int))
        completion = sum(u["completion_tokens"] for u in usage_parts
                         if isinstance(u.get("completion_tokens"), int))
        total = sum(u["total_tokens"] for u in usage_parts
                    if isinstance(u.get("total_tokens"), int))
        row = dict(
            key=key, history=self.history_by_key.get(key), dataset=dataset, tag=self.tag,
            prompt_tokens=prompt, completion_tokens=completion, total_tokens=total,
            n_calls=len(usage_parts), calls_recorded=len(usage_parts), usage_complete=complete,
            wall_sec=wall, session_chars=len(text), ts=time.time(),
            builder="stream_json_nothinking", max_tokens=STREAM_SPEC["max_tokens"],
            rewrite_max_tokens=rewrite_max_tokens, sanitized=sanitized,
        )
        with self._usage_lock:
            if key not in self._existing:
                append(self.usage_path, row)
                self._existing.add(key)
            self._built += 1
            built = self._built
        if built % 200 == 0:
            print(f"[graph] sessions built this process: {built}", flush=True)
        return rewrite, keys


class ReadOnlyRunner(Runner):
    """Runner whose graph() path refuses to build (MRAgent shares the cache)."""

    def graph(self, history, sessions, dataset, model_pool, *, read_only=False):
        if not read_only:
            raise RuntimeError("ReadOnlyRunner refuses to build graph snapshots")
        return super().graph(history, sessions, dataset, model_pool, read_only=True)


def disk_free_gb(path):
    return shutil.disk_usage(path).free / 1024 ** 3


def ensure_graphs(pack, cases, runner, *, tag, model_workers=INFERENCE, history_workers=16,
                  min_free_gb=MIN_FREE_GB, max_passes=10, read_only=False,
                  graph_manifest_path=None, graph_wall_path=None, graph_batch_path=None,
                  disk_monitor_path=None, keys_by_history=None):
    """Build (or verify) all graph snapshots needed by cases.

    Returns {history_id: graph_path}.  Graph objects are built one history at a
    time and immediately released so memory stays bounded.
    """
    needed = sorted({c["history"] for c in cases})
    paths = {hid: graph_path(runner, hid, pack["histories"][hid]) for hid in needed}
    if read_only:
        missing = [hid for hid, path in paths.items() if not path.is_file()]
        if missing:
            raise SystemExit(f"Read-only mode requires all graphs to exist; missing {len(missing)}: {missing[:5]}")
        if graph_manifest_path and Path(graph_manifest_path).is_file():
            manifest = json.loads(Path(graph_manifest_path).read_text(encoding="utf-8"))
            entries = manifest.get("graphs", {})
            bad = []
            for hid in needed:
                entry = entries.get(hid)
                if not entry:
                    bad.append((hid, "missing_manifest"))
                    continue
                path = paths[hid]
                if entry.get("name") != path.name or entry.get("size") != path.stat().st_size:
                    bad.append((hid, "path_or_size"))
                    continue
                if sha256_file(path) != entry.get("sha256"):
                    bad.append((hid, "sha256"))
            if bad:
                raise SystemExit(f"Shared graph manifest verification failed: {bad[:5]} ({len(bad)} total)")
        return paths

    graph_wall_path = Path(graph_wall_path or (SPLIT_ROOT / "graph_build_wall.jsonl"))
    graph_batch_path = Path(graph_batch_path or (SPLIT_ROOT / "graph_build_batches.jsonl"))
    disk_monitor_path = Path(disk_monitor_path or (SPLIT_ROOT / "disk_monitor.jsonl"))
    graph_wall_path.parent.mkdir(parents=True, exist_ok=True)
    lock = Lock()
    manifest_entries = {}
    if graph_manifest_path and Path(graph_manifest_path).is_file():
        try:
            manifest_entries = json.loads(Path(graph_manifest_path).read_text(encoding="utf-8")).get("graphs", {})
        except Exception:
            manifest_entries = {}

    def write_manifest():
        if not graph_manifest_path:
            return
        payload = dict(benchmark="full-longmemeval", version=1,
                       cache_root=str(runner.cache.relative_to(ROOT)),
                       graphs=dict(sorted(manifest_entries.items())),
                       updated_at=time.time(), code_sha256=code_fingerprint())
        write_json(Path(graph_manifest_path), payload)

    started_all = perf_counter()
    for attempt in range(max_passes):
        pending = [hid for hid in needed if not paths[hid].is_file()]
        if not pending:
            break
        if disk_free_gb(SPLIT_ROOT) < min_free_gb:
            raise SystemExit(f"Disk free below {min_free_gb} GB before graph build: "
                             f"{disk_free_gb(SPLIT_ROOT):.2f} GB")
        print(f"[graph] pass {attempt + 1}: {len(pending)}/{len(needed)} histories pending", flush=True)
        failures = []

        def build_one(hid):
            from memory.system import MemorySystem

            t0 = perf_counter()
            sessions = pack["histories"][hid]
            graph = runner.graph(hid, sessions, AGENT_DATASET, model_pool)
            events = len(graph.episode_events)
            path = paths[hid]
            if not path.is_file():
                raise RuntimeError(f"Graph snapshot was not saved: {path}")
            graph_bytes = path.stat().st_size
            keys = (keys_by_history or {}).get(hid) or []
            session_bytes = sum(session_cache_path(runner, key).stat().st_size
                                for key in keys if session_cache_path(runner, key).is_file())
            free = disk_free_gb(SPLIT_ROOT)
            wall = perf_counter() - t0
            if free < min_free_gb:
                raise RuntimeError(f"Disk guard tripped after {hid}: {free:.2f} GB free")
            row = dict(history=hid, status="built", tag=tag, events=events, sessions=len(sessions),
                       wall_sec=wall, graph_bytes=graph_bytes, session_cache_bytes=session_bytes,
                       disk_free_gb=free, ts=time.time(), graph_name=path.name,
                       graph_sha256=sha256_file(path))
            # graph object is intentionally dropped here
            del graph
            return row

        batch_started = perf_counter()
        with ThreadPoolExecutor(max_workers=model_workers) as model_pool, \
                ThreadPoolExecutor(max_workers=min(history_workers, len(pending))) as history_pool:
            jobs = {history_pool.submit(build_one, hid): hid for hid in pending}
            for job in as_completed(jobs):
                hid = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    msg = str(exc)
                    failures.append(hid)
                    print(f"[graph] {hid}: {type(exc).__name__}: {msg[:300]}", flush=True)
                    if "请求上限" in msg and "RPM" not in msg:
                        raise SystemExit(f"[graph] hard quota exceeded: {msg[:300]}")
                else:
                    with lock:
                        append(graph_wall_path, row)
                        append(disk_monitor_path, dict(ts=time.time(), event="graph_ready", history=hid,
                                                       free_gb=row["disk_free_gb"],
                                                       graph_bytes=row["graph_bytes"],
                                                       session_cache_bytes=row["session_cache_bytes"]))
                        manifest_entries[hid] = dict(name=row["graph_name"], size=row["graph_bytes"],
                                                     sha256=row["graph_sha256"], events=row["events"],
                                                     sessions=row["sessions"])
                        done = len([h for h in needed if paths[h].is_file()])
                    if done % 10 == 0 or done == len(needed):
                        print(f"[graph] ready {hid} ({row['events']} events, {row['wall_sec']:.1f}s, "
                              f"{row['graph_bytes']/1e6:.1f}MB) [{done}/{len(needed)}, "
                              f"disk free {row['disk_free_gb']:.1f}GB]", flush=True)
        batch_wall = perf_counter() - batch_started
        append(graph_batch_path, dict(tag=tag, pass_index=attempt, pending=len(pending),
                                      completed=len(pending) - len(failures), wall_sec=batch_wall,
                                      failed=failures, disk_free_gb=disk_free_gb(SPLIT_ROOT),
                                      ts=time.time()))
        write_manifest()
        if not failures:
            break
        print(f"[graph] retrying {len(failures)} failed histories after pass {attempt + 1}", flush=True)
        if attempt + 1 < max_passes:
            time.sleep(20)
    missing = [hid for hid in needed if not paths[hid].is_file()]
    if missing:
        raise SystemExit(f"[graph] incomplete: {len(missing)}/{len(needed)} missing ({missing[:5]})")
    write_manifest()
    print(f"[graph] all {len(needed)} graphs ready in {perf_counter() - started_all:.1f}s", flush=True)
    return paths


# ---------------------------------------------------------------- selection / manifest

def manifest_for(pack, cases, args, *, action):
    return dict(
        benchmark="full-longmemeval", action_family="full-longmemeval-v1", arm=ARM,
        config=policy_config(ARM), hybrid_params=recall_params(), selection=read_selection(),
        pack_hash=pack["pack_hash"], dataset_sha256=pack["dataset_sha256"],
        cases_total=len(pack["cases"]), cases_selected=len(cases),
        case_ids_sha256=fingerprint([c["id"] for c in cases]),
        histories=sorted({c["history"] for c in cases}),
        inference_workers=INFERENCE, judge_workers=JUDGE, code_sha256=code_fingerprint(),
    )


def check_output(output, meta):
    path = output / "run.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != meta:
            diff = {k: (existing.get(k), meta.get(k)) for k in set(existing) | set(meta)
                    if existing.get(k) != meta.get(k)}
            raise SystemExit(f"{output} is already bound to a different configuration: {path}; diff keys={list(diff)}")
    else:
        output.mkdir(parents=True, exist_ok=True)
        write_json(path, meta)


# ---------------------------------------------------------------- CueHop / MRAgent / RAG

def make_policy(case, graph, encode, trace, cfg):
    from agent.stage5 import Stage5Policy

    params = recall_params()
    hybrid_config = dict(
        w_lex=float(params.get("w_lex", 1.0)),
        w_dense=float(params.get("w_dense", 1.0)),
        w_ppr=float(params.get("w_ppr", 0.6)),
        enable_ppr=cfg["ppr"],
    )
    return Stage5Policy(
        case["query"], graph, encode, trace, b_exemption=False,
        compact_calls=cfg["recall_1a"], bge=None, bge_question=case["question"],
        dedup=cfg["dedup"], early_stop=cfg["early_stop"], zero_hit_guard_v2=cfg["guard"],
        hybrid_entry=cfg["hybrid"], hybrid_config=hybrid_config,
        fix_tool_query_drift=cfg["fix_drift"], chrono_view=cfg["chrono"],
        strict_gate_coverage=cfg.get("strict_gate", False),
    )


def encode_queries(runner, cases):
    started = perf_counter()
    print(f"Encoding {len(cases)} query vectors locally", flush=True)
    encoded = runner.encode([case["query"] for case in cases], "query")
    vectors = {case["id"]: encoded[i] for i, case in enumerate(cases)}
    print(f"Encoded {len(cases)} query vectors in {perf_counter() - started:.1f}s", flush=True)
    return vectors


def run_arm_traces(cases, pack, runner, output, *, arm, read_only):
    from memory.system import MemorySystem

    trace_path = output / arm / "traces.jsonl"
    pred_path = output / arm / "predictions.jsonl"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    done = records(trace_path)
    ids = [c["id"] for c in cases]
    if not done.keys() <= set(ids):
        raise SystemExit(f"Existing {arm} traces contain ids outside this selection")
    pending = [c for c in cases if c["id"] not in done]
    print(f"[{arm}] {len(pending)}/{len(cases)} pending; inference={INFERENCE}", flush=True)
    if not pending:
        predictions = {c["id"]: dict(id=c["id"], prediction=done[c["id"]]["prediction"],
                                     support=done[c["id"]]["support"]) for c in cases}
        present = records(pred_path)
        for qid, row in predictions.items():
            if qid not in present:
                append(pred_path, row)
        return predictions, done

    vectors = encode_queries(runner, pending)
    cfg = policy_config(ARM)

    def answer(case):
        sessions = pack["histories"][case["history"]]
        path = graph_path(runner, case["history"], sessions)
        if not path.is_file():
            raise FileNotFoundError(f"Graph missing for {case['history']}")
        graph = MemorySystem.load(path)
        if graph.raw_text != raw_turns(sessions):
            raise ValueError(f"Graph dialogue mismatch for {case['history']}")
        trace = InferenceTrace(case, ARM if arm == "cuehop" else "mragent")
        if arm == "cuehop":
            policy = make_policy(case, graph, runner.encode, trace, cfg)
            configure = policy.mechanical.install if policy.mechanical is not None else None
            prediction, support = runner.cuehop(
                case, graph, vectors[case["id"]], trace=trace,
                stage3=policy, configure_llm=configure)
        else:
            prediction, support = runner.cuehop(
                case, graph, vectors[case["id"]], trace=trace,
                stage3=None, configure_llm=None)
        row = trace.finalize(prediction, support or [])
        if (not isinstance(prediction, str) or not prediction.strip()
                or row["total_tokens"] is None or not row["rounds"]):
            raise ValueError(f"Incomplete {arm} inference trace: {case['id']}")
        del graph
        return row

    for attempt in range(4):
        pending = [c for c in cases if c["id"] not in done]
        if not pending:
            break
        failures, started = [], perf_counter()
        with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
            jobs = {pool.submit(answer, case): case for case in pending}
            for job in as_completed(jobs):
                case = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(case["id"])
                    msg = str(exc)
                    print(f"[{arm}] {case['id']}: {type(exc).__name__}: {msg[:300]}", flush=True)
                    if "请求上限" in msg and "RPM" not in msg:
                        raise SystemExit(f"[{arm}] hard quota exceeded: {msg[:300]}")
                else:
                    append(trace_path, row)
                    done[case["id"]] = row
                    print(f"[{arm}] {len(done)}/{len(cases)} {case['id']} "
                          f"({row['latency_sec']:.1f}s)", flush=True)
        append(output / arm / "batches.jsonl", dict(
            pass_index=attempt, pending=len(pending), completed=len(pending) - len(failures),
            wall_sec=perf_counter() - started, failed=failures))
        if not failures:
            break
        print(f"[{arm}] retrying {len(failures)} failed jobs after pass {attempt + 1}", flush=True)
        if attempt < 3:
            time.sleep(15)
    if len(done) != len(cases):
        raise SystemExit(f"[{arm}] incomplete: {len(done)}/{len(cases)}")

    predictions = {case["id"]: dict(id=case["id"], prediction=done[case["id"]]["prediction"],
                                    support=done[case["id"]]["support"]) for case in cases}
    present = records(pred_path)
    if any(predictions.get(qid) != row for qid, row in present.items()):
        raise SystemExit(f"[{arm}] predictions differ from traces")
    for qid, row in predictions.items():
        if qid not in present:
            append(pred_path, row)
    return predictions, done


# ---------------------------------------------------------------- RAG

def rag_chunks(sessions):
    return [(turn["id"], f"[{s['date']}] {turn['speaker']}: {turn['text']}")
            for s in sessions for turn in s["turns"]]


def rag_index_file(hid):
    return SPLIT_ROOT / "rag_index" / (hid + ".npy")


def build_rag_indexes(cases, pack, runner, output):
    import numpy as np

    (output / "rag").mkdir(parents=True, exist_ok=True)
    index_path = output / "rag" / "index_build.jsonl"
    done = records(index_path) if index_path.exists() else {}
    needed = sorted({c["history"] for c in cases})
    pending = [hid for hid in needed if hid not in done]
    print(f"[rag-index] {len(pending)}/{len(needed)} histories pending", flush=True)
    if not pending:
        return
    stats_rows = []
    started = perf_counter()
    for pos, hid in enumerate(pending, 1):
        sessions = pack["histories"][hid]
        chunks = rag_chunks(sessions)
        path = rag_index_file(hid)
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = perf_counter()
        if path.is_file():
            cached = True
            wall = 0.0
        else:
            index = runner.rag_index(sessions)
            matrix = index[1]
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("wb") as stream:
                np.save(stream, matrix)
            os.replace(tmp, path)
            cached = False
            wall = perf_counter() - t0
        row = dict(id=hid, chunks=len(chunks), wall_sec=wall, cached=cached,
                   bytes=path.stat().st_size, ts=time.time())
        append(index_path, row)
        done[hid] = row
        stats_rows.append(row)
        if pos % 25 == 0 or pos == len(pending):
            print(f"[rag-index] {pos}/{len(pending)} histories "
                  f"(last {hid}, {len(chunks)} chunks, {wall:.1f}s, total {perf_counter() - started:.1f}s)",
                  flush=True)
    print(f"[rag-index] built {len(pending)} indexes in {perf_counter() - started:.1f}s", flush=True)


def run_rag(cases, pack, runner, output):
    import numpy as np
    from llm.controller import LLM

    pred_path = output / "rag" / "predictions.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    done = records(pred_path)
    ids = [c["id"] for c in cases]
    if not done.keys() <= set(ids):
        raise SystemExit("Existing RAG predictions contain ids outside this selection")
    pending = [c for c in cases if c["id"] not in done]
    print(f"[rag] {len(pending)}/{len(cases)} pending", flush=True)
    if not pending:
        return {c["id"]: done[c["id"]] for c in cases}
    vectors = encode_queries(runner, pending)

    def answer(case):
        sessions = pack["histories"][case["history"]]
        chunks = rag_chunks(sessions)
        matrix = np.load(rag_index_file(case["history"]))
        if matrix.shape[0] != len(chunks):
            raise ValueError(f"RAG index shape mismatch for {case['history']}")
        scores = matrix @ vectors[case["id"]]
        selected = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))[:TOP_K_RAG]
        context = [{"id": chunks[i][0], "text": chunks[i][1]} for i in selected]
        trace = InferenceTrace(case, "rag")
        llm = LLM(trace=trace)
        response = llm.chat_with_tool(messages=[
            {"role": "system", "content": "Use the retrieved dated dialogue as evidence. For QA give a concise answer; if the evidence is absent, reply 'Not mentioned in the conversation'. For dialogue continuation, reply naturally as the requested speaker. Return only the answer."},
            {"role": "user", "content": json.dumps({"question": case["question"],
                "current_date": case.get("question_date"), "retrieved": context}, ensure_ascii=False)},
        ], use_tool=False)
        if not getattr(response, "choices", None):
            raise RuntimeError("RAG completion did not return choices")
        prediction = response.choices[0].message.content
        row = trace.finalize(prediction, [c["id"] for c in context])
        return dict(id=case["id"], prediction=prediction, support=row["support"],
                    prompt_tokens=row["prompt_tokens"], completion_tokens=row["completion_tokens"],
                    total_tokens=row["total_tokens"], latency_sec=row["latency_sec"],
                    n_chunks=len(chunks), top_k=TOP_K_RAG)

    for attempt in range(4):
        pending = [c for c in cases if c["id"] not in done]
        if not pending:
            break
        failures, started = [], perf_counter()
        with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
            jobs = {pool.submit(answer, case): case for case in pending}
            for job in as_completed(jobs):
                case = jobs[job]
                try:
                    row = job.result()
                except Exception as exc:
                    failures.append(case["id"])
                    print(f"[rag] {case['id']}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                else:
                    if not isinstance(row["prediction"], str) or not row["prediction"].strip():
                        failures.append(case["id"])
                        continue
                    append(pred_path, row)
                    done[case["id"]] = row
        append(output / "rag" / "batches.jsonl", dict(
            pass_index=attempt, pending=len(pending), completed=len(pending) - len(failures),
            wall_sec=perf_counter() - started, failed=failures))
        if not failures:
            break
        print(f"[rag] retrying {len(failures)} failed jobs after pass {attempt + 1}", flush=True)
        if attempt < 3:
            time.sleep(15)
    if len(done) != len(cases):
        raise SystemExit(f"[rag] incomplete: {len(done)}/{len(cases)}")
    return {c["id"]: done[c["id"]] for c in cases}


# ---------------------------------------------------------------- official Judge

_JUDGE_IMPORT_READY = False


def _judge_prompts():
    global _JUDGE_IMPORT_READY
    toolkit = ROOT / "baselines" / "memory_toolkits"
    if str(toolkit) not in sys.path:
        sys.path.insert(0, str(toolkit))
    from inference_utils.prompts import get_prompt
    return get_prompt


def judge_prompt_info(case):
    """Exact mapping from baselines/memory_toolkits/memories/datasets/longmemeval.py."""
    if "_abs" in case["id"]:
        return "longmemeval-abstention"
    mapping = {
        "normal": "exact-match",
        "single-session-user": "longmemeval-single-session-user",
        "temporal-reasoning": "longmemeval-temporal-reasoning",
        "knowledge-update": "longmemeval-knowledge-update",
        "single-session-preference": "longmemeval-single-session-preference",
    }
    return mapping.get(case["category"], "exact-match")


class OfficialJudgeCache:
    def __init__(self, path, namespace):
        self.path = Path(path)
        self.namespace = namespace
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS scores (
                namespace TEXT, qid TEXT, prompt_name TEXT, pred_sha TEXT,
                score INTEGER NOT NULL, response TEXT NOT NULL,
                PRIMARY KEY (namespace, qid, prompt_name, pred_sha))""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def get(self, qid, prompt_name, pred_sha):
        with closing(self.connect()) as db:
            row = db.execute("SELECT score, response FROM scores WHERE namespace=? AND qid=? "
                             "AND prompt_name=? AND pred_sha=?",
                             (self.namespace, qid, prompt_name, pred_sha)).fetchone()
        return dict(score=row[0], response=row[1]) if row else None

    def put(self, qid, prompt_name, pred_sha, score, response):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO scores VALUES (?,?,?,?,?,?)",
                       (self.namespace, qid, prompt_name, pred_sha, int(score), response))
        return self.get(qid, prompt_name, pred_sha)


def judge_one(case, prediction, *, model, cache):
    prompt_name = judge_prompt_info(case)
    get_prompt = _judge_prompts()
    template = get_prompt(prompt_name)
    prompt = template.substitute(question=case["question"], golden_answers=case["answer"],
                                 prediction=prediction)
    pred_sha = hashlib.sha256(prediction.encode("utf-8")).hexdigest()
    cached = cache.get(case["id"], prompt_name, pred_sha)
    if cached is not None:
        return dict(score=cached["score"], response=cached["response"], prompt_name=prompt_name,
                    cached=True)
    from eval.judge import _client

    last = None
    for attempt in range(4):
        try:
            reply = _client().chat.completions.create(
                model=model, temperature=0.0,
                messages=[{"role": "user", "content": prompt}])
            content = reply.choices[0].message.content or ""
            if not content.strip():
                raise ValueError("empty judge response")
            score = 1 if "yes" in content.lower() else 0
            stored = cache.put(case["id"], prompt_name, pred_sha, score, content)
            return dict(score=stored["score"], response=stored["response"],
                        prompt_name=prompt_name, cached=False)
        except Exception as exc:
            last = exc
            if attempt < 3:
                time.sleep(min(2 ** attempt, 8))
    raise RuntimeError(f"Judge failed for {case['id']}: {type(last).__name__}: {last}")


def run_official_judge(cases, output, arms, *, workers=JUDGE):
    from eval.judge import selected_judge_model

    model = selected_judge_model()
    namespace = fingerprint("lme-official-judge-v1", model)
    cache = OfficialJudgeCache(SPLIT_ROOT / "judge_cache.sqlite3", namespace)
    for arm in arms:
        pred_path = output / arm / "predictions.jsonl"
        preds = records(pred_path)
        if not preds:
            raise SystemExit(f"No predictions for arm {arm}: {pred_path}")
        missing_pred = [c["id"] for c in cases if c["id"] not in preds]
        if missing_pred:
            raise SystemExit(f"{arm} predictions missing {len(missing_pred)} cases")
        score_path = output / f"scores_{arm}.jsonl"
        done = records(score_path) if score_path.exists() else {}
        pending = [c for c in cases if c["id"] not in done]
        print(f"[judge:{arm}] {len(pending)}/{len(cases)} pending; workers={workers}", flush=True)

        def score(case):
            prediction = preds[case["id"]]["prediction"]
            result = judge_one(case, prediction, model=model, cache=cache)
            return dict(id=case["id"], arm=arm, score=result["score"],
                        prompt_name=result["prompt_name"], cached=result["cached"],
                        response=result["response"][:2000])

        for attempt in range(4):
            pending = [c for c in cases if c["id"] not in done]
            if not pending:
                break
            failures = []
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(score, case): case for case in pending}
                for job in as_completed(jobs):
                    case = jobs[job]
                    try:
                        row = job.result()
                    except Exception as exc:
                        failures.append(case["id"])
                        print(f"[judge:{arm}] {case['id']}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                    else:
                        append(score_path, row)
                        done[case["id"]] = row
                        if len(done) % 100 == 0 or len(done) == len(cases):
                            print(f"[judge:{arm}] {len(done)}/{len(cases)}", flush=True)
            if not failures:
                break
            print(f"[judge:{arm}] retrying {len(failures)} failed after pass {attempt + 1}", flush=True)
            if attempt < 3:
                time.sleep(10)
        if len(done) != len(cases):
            raise SystemExit(f"[judge:{arm}] incomplete: {len(done)}/{len(cases)}")


# ---------------------------------------------------------------- CLI

def preflight(args):
    free = shutil.disk_usage(SPLIT_ROOT if SPLIT_ROOT.exists() else ROOT).free
    pack = load_pack(verify_sha=True)
    report = dict(
        dataset=pack["source"], dataset_size=DATA_PATH.stat().st_size,
        dataset_sha256=pack["dataset_sha256"], cases_total=len(pack["cases"]),
        sessions_total=pack["sessions_total"], abs_count=pack["abs_count"],
        by_category=dict(Counter(c["category"] for c in pack["cases"])),
        by_abs_category=dict(Counter(c["category"] for c in pack["cases"] if c["is_abs"])),
        disk_free_gb=round(free / 1024 ** 3, 2), disk_ok=free >= 5 * 1024 ** 3,
        root_free_gb=round(shutil.disk_usage(Path("/")).free / 1024 ** 3, 2),
        inference_workers=INFERENCE, judge_workers=JUDGE,
        config=policy_config(ARM), hybrid_params=recall_params(),
        code_sha256=code_fingerprint(), selection=read_selection(),
        smoke_ids=smoke_ids(pack),
    )
    write_json(SPLIT_ROOT / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not report["disk_ok"]:
        raise SystemExit("Insufficient disk space")
    if report["root_free_gb"] < 5:
        raise SystemExit("Root filesystem free space is below 5 GB")


def write_manifest_additive(path, entries):
    existing = {}
    if Path(path).is_file():
        try:
            existing = json.loads(Path(path).read_text(encoding="utf-8")).get("graphs", {})
        except Exception:
            existing = {}
    existing.update(entries)
    write_json(path, dict(benchmark="full-longmemeval", version=1, graphs=dict(sorted(existing.items())),
                          updated_at=time.time(), code_sha256=code_fingerprint()))


def action_build(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    output = SPLIT_ROOT / args.run_name
    meta = manifest_for(pack, cases, args, action="build")
    check_output(output, meta)
    by_key, keys_by_history = history_key_maps(pack)
    runner = RecordingRunner(SPLIT_ROOT / "cache", INFERENCE,
                             usage_path=SPLIT_ROOT / "graph_build_usage.jsonl",
                             tag=args.run_name, history_by_key=by_key,
                             disk_monitor_path=SPLIT_ROOT / "disk_monitor.jsonl")
    print(f"[graph] cache root: {runner.cache}", flush=True)
    paths = ensure_graphs(
        pack, cases, runner, tag=args.run_name,
        model_workers=INFERENCE, history_workers=args.history_workers,
        min_free_gb=args.min_free_gb, max_passes=args.max_passes,
        read_only=False,
        graph_manifest_path=SPLIT_ROOT / "graph_manifest.json",
        keys_by_history=keys_by_history,
    )
    verify_manifest = dict(
        cache_root=str(runner.cache.relative_to(ROOT)),
        histories=len(paths), graph_bytes_total=sum(p.stat().st_size for p in paths.values()),
    )
    write_json(SPLIT_ROOT / "cache_info.json", verify_manifest)
    print(json.dumps(verify_manifest, ensure_ascii=False, indent=2), flush=True)


def action_cuehop(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    output = SPLIT_ROOT / args.run_name
    meta = manifest_for(pack, cases, args, action="cuehop")
    check_output(output, meta)
    runner = Runner(SPLIT_ROOT / "cache", INFERENCE)
    ensure_graphs(pack, cases, runner, tag=args.run_name, read_only=True,
                  graph_manifest_path=SPLIT_ROOT / "graph_manifest.json")
    run_arm_traces(cases, pack, runner, output, arm="cuehop", read_only=False)
    print(f"[cuehop] done: {output / 'cuehop'}", flush=True)


def action_mragent(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    output = SPLIT_ROOT / args.run_name
    meta = manifest_for(pack, cases, args, action="mragent")
    check_output(output, meta)
    runner = ReadOnlyRunner(SPLIT_ROOT / "cache", INFERENCE)
    paths = ensure_graphs(pack, cases, runner, tag=args.run_name, read_only=True,
                          graph_manifest_path=SPLIT_ROOT / "graph_manifest.json")
    write_json(output / "mragent" / "graph_reuse.json", dict(
        cache_root=str(runner.cache.relative_to(ROOT)),
        histories=len(paths), modes=["read_only"],
        graph_manifest=str((SPLIT_ROOT / "graph_manifest.json").relative_to(ROOT)),
        manifest_sha256=sha256_file(SPLIT_ROOT / "graph_manifest.json")
        if (SPLIT_ROOT / "graph_manifest.json").is_file() else None,
        code_sha256=code_fingerprint(), selection=read_selection(),
    ))
    run_arm_traces(cases, pack, runner, output, arm="mragent", read_only=True)
    print(f"[mragent] done: {output / 'mragent'}", flush=True)


def action_rag(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    output = SPLIT_ROOT / args.run_name
    meta = manifest_for(pack, cases, args, action="rag")
    check_output(output, meta)
    runner = Runner(SPLIT_ROOT / "cache", INFERENCE)
    build_rag_indexes(cases, pack, runner, output)
    run_rag(cases, pack, runner, output)
    print(f"[rag] done: {output / 'rag'}", flush=True)


def action_judge(args):
    pack = load_pack()
    cases = select_cases(pack, args)
    output = SPLIT_ROOT / args.run_name
    meta = manifest_for(pack, cases, args, action="judge")
    check_output(output, meta)
    if args.arms:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    else:
        arms = [a for a in ("cuehop", "mragent", "rag") if (output / a / "predictions.jsonl").is_file()]
    if not arms:
        raise SystemExit("No prediction arms found to judge")
    run_official_judge(cases, output, arms)


def action_all(args):
    action_build(args)
    action_cuehop(args)
    action_mragent(args)
    action_rag(args)
    action_judge(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("preflight", "smoke-ids", "build", "cuehop",
                                           "mragent", "rag", "judge", "all"))
    parser.add_argument("--run-name", default="full-v1")
    parser.add_argument("--ids", help="Comma-separated case ids")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--arms", help="Comma-separated arms for judge (default: all present)")
    parser.add_argument("--history-workers", type=int, default=16)
    parser.add_argument("--max-passes", type=int, default=10)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB)
    args = parser.parse_args(argv)
    if args.action == "preflight":
        preflight(args)
    elif args.action == "smoke-ids":
        pack = load_pack()
        ids = smoke_ids(pack)
        write_json(SPLIT_ROOT / "smoke10_ids.json", dict(ids=ids, seed=SMOKE_SEED))
        print(json.dumps(dict(ids=ids), ensure_ascii=False, indent=2))
    elif args.action == "build":
        action_build(args)
    elif args.action == "cuehop":
        action_cuehop(args)
    elif args.action == "mragent":
        action_mragent(args)
    elif args.action == "rag":
        action_rag(args)
    elif args.action == "judge":
        action_judge(args)
    elif args.action == "all":
        action_all(args)


if __name__ == "__main__":
    main()
