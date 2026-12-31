"""Stage 3 five-sample LongMemEval-S dry-run cost/resource estimator for
LangMem / A-MEM / Mem0 (MemZero).

On five deterministic representative samples per method it measures the actual
memory-construction API usage (prompt/completion/total tokens), wall time and
disk footprint.  Results are multiplied by 500/5 to produce the full-run
resource bill.  Stage 2 (CueHop/MRAgent/RAG) must be complete before running
this script.
"""

import argparse
import json
import os
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.full_longmemeval import (
    SPLIT_ROOT, load_pack, write_json, append, records,
)
from benchmarks.mini_data import fingerprint

# These helpers reuse the already validated CueHop runtime / provider setup and
# the toolkit's layer constructors from the LoCoMo baseline runner.
from benchmarks.full_locomo_memory_baselines import (
    CONFIG_DIR, INFERENCE, JUDGE, METHODS, TOP_K,
    configure_shared_embeddings, make_layer, warmup_layer, load_provider_env,
    _check_abort, _quota_exc,
)
from cuehop_runtime import (  # noqa: E402
    QuotaExceededError, abort_reason, clear_abort,
)

DRYRUN_ROOT = SPLIT_ROOT / "stage3_dryrun"
SAMPLE_SEED = "cuehop-lme-stage3-dryrun-v1"
DRYRUN_CATEGORIES = ("multi-session", "temporal-reasoning", "knowledge-update",
                     "single-session-preference", "single-session-assistant")

# ---------------------------------------------------------------- token counter

_LOCK = threading.Lock()
_COUNTER = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, calls=0)


def reset_counter():
    with _LOCK:
        for key in _COUNTER:
            _COUNTER[key] = 0


def counter_snapshot():
    with _LOCK:
        return dict(_COUNTER)


def _record_usage(response):
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    _record_usage_values(prompt, completion, total)


def _record_usage_values(prompt, completion=None, total=None):
    if isinstance(prompt, dict):
        usage = prompt
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
    if not any(isinstance(v, int) for v in (prompt, completion, total)):
        return
    if total is None and isinstance(prompt, int) and isinstance(completion, int):
        total = prompt + completion
    with _LOCK:
        _COUNTER["calls"] += 1
        if isinstance(prompt, int):
            _COUNTER["prompt_tokens"] += prompt
        if isinstance(completion, int):
            _COUNTER["completion_tokens"] += completion
        if isinstance(total, int):
            _COUNTER["total_tokens"] += total


def install_openai_usage_counter():
    """Count every openai chat.completions call made by the three layers."""
    import openai.resources.chat.completions as chats

    if getattr(chats.Completions, "_cuehop_usage_patched", False):
        return
    original = chats.Completions.create

    def create(self, *args, **kwargs):
        response = original(self, *args, **kwargs)
        _record_usage(response)
        return response

    chats.Completions.create = create
    chats.Completions._cuehop_usage_patched = True
    if hasattr(chats, "AsyncCompletions"):
        original_async = chats.AsyncCompletions.create

        async def acreate(self, *args, **kwargs):
            response = await original_async(self, *args, **kwargs)
            _record_usage(response)
            return response

        chats.AsyncCompletions.create = acreate
        chats.AsyncCompletions._cuehop_usage_patched = True
    # LangChain ChatOpenAI calls chat.completions.with_raw_response.create/parse,
    # bypassing Completions.create; wrap _generate to capture llm_output token_usage.
    try:
        from langchain_openai.chat_models.base import BaseChatOpenAI
        if not getattr(BaseChatOpenAI, "_cuehop_usage_patched", False):
            original_generate = BaseChatOpenAI._generate

            def wrapped_generate(self, messages, stop=None, run_manager=None, **kwargs):
                result = original_generate(self, messages, stop=stop, run_manager=run_manager, **kwargs)
                usage = (result.llm_output or {}).get("token_usage")
                if usage:
                    _record_usage_values(usage)
                return result

            BaseChatOpenAI._generate = wrapped_generate
            if hasattr(BaseChatOpenAI, "_agenerate"):
                original_agenerate = BaseChatOpenAI._agenerate

                async def wrapped_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                    result = await original_agenerate(self, messages, stop=stop, run_manager=run_manager, **kwargs)
                    usage = (result.llm_output or {}).get("token_usage")
                    if usage:
                        _record_usage_values(usage)
                    return result

                BaseChatOpenAI._agenerate = wrapped_agenerate
            BaseChatOpenAI._cuehop_usage_patched = True
    except Exception:
        pass


# ---------------------------------------------------------------- dataset helpers

def stage3_sample_ids(pack):
    cases = [c for c in pack["cases"] if not c["is_abs"]]
    chosen = []
    for category in DRYRUN_CATEGORIES:
        pool = [c for c in cases if c["category"] == category]
        ranked = sorted(pool, key=lambda c: fingerprint(SAMPLE_SEED, c["id"]))
        if not ranked:
            raise SystemExit(f"No case for category {category}")
        chosen.append(ranked[0])
    order = {c["id"]: i for i, c in enumerate(pack["cases"])}
    chosen = sorted(chosen, key=lambda c: order[c["id"]])
    return [c["id"] for c in chosen]


def make_trajectory(pack, case):
    from memories.datasets.base import Message, Session, Trajectory

    sessions = []
    for idx, session in enumerate(pack["histories"][case["history"]], 1):
        if not session["turns"]:
            continue
        dt = datetime.strptime(session["date"], "%Y/%m/%d (%a) %H:%M")
        messages = [Message(role=turn["speaker"], content=turn["text"], timestamp=dt)
                    for turn in session["turns"]]
        if not messages:
            continue
        sessions.append(Session(messages=messages, timestamp=dt,
                                metadata={"id": f"session_{idx}"}))
    if not sessions:
        raise ValueError(f"No non-empty sessions for {case['id']}")
    return Trajectory(sessions=sessions, metadata={"id": f"longmemeval_{case['id']}"})


def dir_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def add_message_with_retry(layer, message, timestamp, sample_id):
    last = None
    for attempt in range(4):
        _check_abort()
        try:
            layer.add_message({"role": message.role, "content": message.content}, timestamp=timestamp)
            _check_abort()
            return
        except Exception as exc:
            quota = _quota_exc(exc)
            if quota is not None:
                raise quota from exc
            last = exc
            if attempt < 3:
                time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"{sample_id}: add_message failed: {type(last).__name__}: {last}")


def build_sample(method, case, pack, output, cfg, layer=None, config=None):
    from memories.datasets.base import QuestionAnswerPair

    sample_id = case["id"]
    user_id = f"user_LongMemEval_{sample_id}"
    save_dir = output / "memory" / user_id
    result_path = output / "samples" / f"{method.replace('-', '_').lower()}_{sample_id}.json"
    if result_path.exists():
        print(f"[{method}] {sample_id}: dry-run result already present, skipping", flush=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    if layer is None:
        layer, config = make_layer(method, cfg, user_id, save_dir)
    trajectory = make_trajectory(pack, case)
    messages = [(session, message) for session in trajectory for message in session]
    total = len(messages)
    started = perf_counter()
    print(f"[{method}] {sample_id}: building over {total} messages / "
          f"{len(trajectory)} sessions", flush=True)

    if method == "LangMem":
        sessions_used = [(session, list(session)) for session in trajectory if len(session)]
        for index, (session, batch) in enumerate(sessions_used, 1):
            _check_abort()
            timestamp = session.get_string_timestamp()
            payload = [{"role": message.role,
                        "content": f"{message.content}\nTimestamp: {timestamp}"} for message in batch]
            last = None
            for attempt in range(4):
                try:
                    layer.add_messages(payload, message_level=False)
                    _check_abort()
                    last = None
                    break
                except Exception as exc:
                    quota = _quota_exc(exc)
                    if quota is not None:
                        raise quota from exc
                    last = exc
                    if attempt < 3:
                        time.sleep(min(2 ** attempt, 10))
            if last is not None:
                raise RuntimeError(f"{sample_id}: add_messages failed: {type(last).__name__}: {last}")
            if index % 10 == 0 or index == len(sessions_used):
                print(f"[{method}] {sample_id}: session {index}/{len(sessions_used)} "
                      f"({perf_counter() - started:.1f}s, {len(layer._memory_ids)} memories)", flush=True)
    else:
        analyses = None
        if method == "A-MEM":
            texts = [f"Speaker {message.role} says: {message.content}" for _, message in messages]
            analyses = [None] * len(messages)
            print(f"[{method}] {sample_id}: precomputing analysis for {total} messages", flush=True)

            def analyze_at(index):
                _check_abort()
                return index, layer.memory_layer.analyze_content(texts[index])

            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {pool.submit(analyze_at, i): i for i in range(len(messages))}
                done = 0
                for job in as_completed(jobs):
                    i = jobs[job]
                    try:
                        _, result = job.result()
                    except Exception as exc:
                        quota = _quota_exc(exc)
                        if quota is not None:
                            raise quota from exc
                        result = {"keywords": [], "context": "General", "tags": []}
                    analyses[i] = result
                    done += 1
                    if done % 100 == 0 or done == total:
                        print(f"[{method}] {sample_id}: analyzed {done}/{total} "
                              f"({perf_counter() - started:.1f}s)", flush=True)
        for index, (session, message) in enumerate(messages, 1):
            _check_abort()
            timestamp = session.get_string_timestamp()
            if method == "A-MEM":
                analysis = analyses[index - 1] or {}
                keywords = analysis.get("keywords") or []
                context = analysis.get("context") or "General"
                tags = analysis.get("tags") or []
                if keywords and tags and context != "General":
                    text = f"Speaker {message.role} says: {message.content}"
                    last = None
                    for attempt in range(4):
                        try:
                            layer.memory_layer.add_note(text, time=timestamp, keywords=keywords,
                                                        context=context, tags=tags)
                            _check_abort()
                            last = None
                            break
                        except Exception as exc:
                            quota = _quota_exc(exc)
                            if quota is not None:
                                raise quota from exc
                            last = exc
                            if attempt < 3:
                                time.sleep(min(2 ** attempt, 10))
                    if last is not None:
                        raise RuntimeError(f"{sample_id}: add_note failed: {type(last).__name__}: {last}")
                else:
                    add_message_with_retry(layer, message, timestamp, sample_id)
            else:
                add_message_with_retry(layer, message, timestamp, sample_id)
            if index % 100 == 0 or index == total:
                print(f"[{method}] {sample_id}: {index}/{total} messages "
                      f"({perf_counter() - started:.1f}s)", flush=True)

    if method == "A-MEM":
        layer.consolidate_memories()
    layer.save_memory()
    wall = perf_counter() - started
    disk = dir_bytes(save_dir)
    result = dict(method=method, sample_id=sample_id, category=case["category"],
                  sessions=len(trajectory), messages=total, wall_sec=wall,
                  disk_bytes=disk, save_dir=str(save_dir.relative_to(SPLIT_ROOT)))
    write_json(result_path, result)
    print(f"[{method}] {sample_id}: done {total} messages in {wall:.1f}s, "
          f"{disk/1e6:.2f} MB", flush=True)
    return result


def estimate_method(method, sample_results, disk_free_after, cfg):
    n = len(sample_results)
    if not n:
        return None
    avg_wall = sum(r["wall_sec"] for r in sample_results) / n
    avg_disk = sum(r["disk_bytes"] for r in sample_results) / n
    avg_tokens = sum(r.get("total_tokens", 0) for r in sample_results) / n
    scale = 500 / n
    estimate = dict(
        method=method, samples=n, concurrency=cfg["workers"],
        per_sample_wall_sec=avg_wall, per_sample_disk_bytes=avg_disk,
        per_sample_total_tokens=avg_tokens,
        full_wall_hours=avg_wall * scale / 3600,
        full_disk_gb=avg_disk * scale / 1024 ** 3,
        full_total_tokens=avg_tokens * scale,
        disk_free_after_dryrun_gb=disk_free_after / 1024 ** 3,
        disk_free_after_full_gb=(disk_free_after - avg_disk * scale) / 1024 ** 3,
        samples_detail=sample_results,
    )
    return estimate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=list(METHODS) + ["all"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--sample-ids", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    methods = list(METHODS) if args.method == "all" else [args.method]
    output = Path(args.output_dir) if args.output_dir else DRYRUN_ROOT
    output.mkdir(parents=True, exist_ok=True)
    pack = load_pack(verify_sha=False)
    if args.sample_ids:
        wanted = [item.strip() for item in args.sample_ids.split(",") if item.strip()]
        by_id = {c["id"]: c for c in pack["cases"]}
        missing = [qid for qid in wanted if qid not in by_id]
        if missing:
            raise SystemExit(f"Unknown sample ids: {missing}")
        cases = [by_id[qid] for qid in wanted]
    else:
        ids = stage3_sample_ids(pack)
        by_id = {c["id"]: c for c in pack["cases"]}
        cases = [by_id[qid] for qid in ids]
    write_json(output / "selection.json", dict(seed=SAMPLE_SEED, sample_ids=[c["id"] for c in cases],
                                               categories={c["id"]: c["category"] for c in cases}))
    install_openai_usage_counter()
    estimates = {}
    for method in methods:
        clear_abort()
        reset_counter()
        print(f"\n===== Stage3 dry-run: {method} over {len(cases)} samples "
              f"(workers={args.workers}) =====", flush=True)
        spec, cfg = json.loads((CONFIG_DIR / METHODS[method]["cfg_file"]).read_text()), None
        cfg = json.loads((CONFIG_DIR / METHODS[method]["cfg_file"]).read_text())
        configure_shared_embeddings(method)
        # Initialize layers sequentially (embedding/LLM clients), then build in parallel.
        prepared = {}
        for case in cases:
            sample_id = case["id"]
            user_id = f"user_LongMemEval_{sample_id}"
            save_dir = output / "memory" / user_id
            result_path = output / "samples" / f"{method.replace('-', '_').lower()}_{sample_id}.json"
            if result_path.exists():
                continue
            if method == "Mem0":
                import mem0.memory.main as mem0_main
                mem0_main.mem0_dir = str(save_dir / "mem0_home")
            layer, config = make_layer(method, cfg, user_id, save_dir)
            warmup_layer(method, layer)
            prepared[sample_id] = layer
        started = perf_counter()
        results = []
        failures = []

        def run_sample(case):
            return build_sample(method, case, pack, output, cfg, layer=prepared.get(case["id"]))

        with ThreadPoolExecutor(max_workers=min(args.workers, max(1, len(cases)))) as pool:
            jobs = {pool.submit(run_sample, case): case for case in cases}
            for job in as_completed(jobs):
                case = jobs[job]
                try:
                    result = job.result()
                except Exception as exc:
                    failures.append((case["id"], f"{type(exc).__name__}: {exc}"))
                    print(f"[{method}] {case['id']} FAILED: {type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
                else:
                    results.append(result)
        wall_total = perf_counter() - started
        tokens = counter_snapshot()
        if abort_reason():
            print(f"[{method}] QUOTA EXCEEDED: {abort_reason()[:300]}", flush=True)
        if failures:
            print(f"[{method}] {len(failures)} sample failures: {failures[:3]}", flush=True)
        # Attach measured token split proportionally? We only have aggregate tokens;
        # attribute the method's total tokens to each completed sample equally is
        # inaccurate, so store the aggregate alongside per-sample wall/disk.
        for result in results:
            result["total_tokens"] = tokens["total_tokens"] / max(1, len(results))
            result["prompt_tokens"] = tokens["prompt_tokens"] / max(1, len(results))
            result["completion_tokens"] = tokens["completion_tokens"] / max(1, len(results))
            result["api_calls"] = tokens["calls"] / max(1, len(results))
        disk_free = shutil.disk_usage(SPLIT_ROOT).free
        estimate = estimate_method(method, results, disk_free, {"workers": args.workers})
        if estimate is not None:
            estimate.update(wall_clock_sec=wall_total, api_calls=tokens["calls"],
                            prompt_tokens=tokens["prompt_tokens"],
                            completion_tokens=tokens["completion_tokens"],
                            total_tokens=tokens["total_tokens"],
                            failures=failures)
            # per-sample token fields above are averages; recompute estimate from aggregate too
            estimate["per_sample_total_tokens"] = tokens["total_tokens"] / max(1, len(results))
            estimate["full_total_tokens"] = tokens["total_tokens"] * 500 / max(1, len(results))
            estimate["full_wall_hours"] = (wall_total / max(1, len(results))) * 500 / 3600
            estimate["full_disk_gb"] = (sum(r["disk_bytes"] for r in results) / max(1, len(results))) * 500 / 1024 ** 3
            estimate["disk_free_after_full_gb"] = (disk_free - estimate["full_disk_gb"] * 1024 ** 3) / 1024 ** 3
            estimates[method] = estimate
            write_json(output / f"estimate_{method.replace('-', '_').lower()}.json", estimate)
        print(f"[{method}] dry-run token total: {tokens}", flush=True)
        print(json.dumps(estimate, ensure_ascii=False, indent=2) if estimate else "no estimate", flush=True)

    # LangMem auto-gate (only when all three methods or explicitly LangMem estimated)
    langmem = estimates.get("LangMem")
    gate = None
    if langmem:
        langmem_ok = (langmem["full_wall_hours"] <= 4.0
                      and langmem["disk_free_after_full_gb"] >= 2.5
                      and langmem["full_total_tokens"] <= 1_000_000_000)
        gate = dict(langmem_auto_gate_ok=langmem_ok,
                    wall_ok=langmem["full_wall_hours"] <= 4.0,
                    disk_ok=langmem["disk_free_after_full_gb"] >= 2.5,
                    token_ok=langmem["full_total_tokens"] <= 1_000_000_000)
        print(f"[Stage3] LangMem auto gate: {gate}", flush=True)
    combined = dict(
        selection=[c["id"] for c in cases], workers=args.workers,
        generated_at=datetime.now().isoformat(timespec="seconds"),
        estimates=estimates, langmem_auto_gate=gate,
        df_free_gb=shutil.disk_usage(SPLIT_ROOT).free / 1024 ** 3,
        note="A-MEM and Mem0 full runs are intentionally paused for user sign-off after this 5-sample dry-run.",
    )
    write_json(output / "estimates.json", combined)
    print(json.dumps(dict(selection=combined["selection"],
                          estimates={k: {kk: vv for kk, vv in v.items() if kk != "samples_detail"}
                                     for k, v in estimates.items()},
                          langmem_auto_gate=gate, df_free_gb=combined["df_free_gb"]),
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
