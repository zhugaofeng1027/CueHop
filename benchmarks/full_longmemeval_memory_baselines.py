"""Full LongMemEval-S (500 questions) external memory baselines: A-MEM / Mem0
(and optionally LangMem), following the toolkit's memory construction + flat
memory QA protocol.

Stages (all resumable per sample id):
  build : build memory for every sample from its full 53-session history and
          retrieve top-10 memories for the sample question
  qa    : answer all 500 questions with the same Chat model and the toolkit's
          official LongMemEval flat-memory prompt
  judge : score with the official LongMemEval Judge templates (temperature=0)
          using the shared Judge cache and the same 500 cases as CueHop/RAG.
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

from benchmarks.full_locomo_memory_baselines import load_config, resolve_embedding_path
from benchmarks.full_longmemeval import (
    SPLIT_ROOT, load_pack, run_official_judge, write_json, append, records,
)
from benchmarks.full_longmemeval_stage3_dryrun import (
    METHODS, CONFIG_DIR, TOP_K, INFERENCE, JUDGE,
    configure_shared_embeddings, make_layer, warmup_layer, make_trajectory,
    add_message_with_retry, dir_bytes, install_openai_usage_counter,
    reset_counter, counter_snapshot, _check_abort, _quota_exc,
)
from cuehop_runtime import QuotaExceededError, abort_reason, clear_abort

FULL_RUN = SPLIT_ROOT / "full-v1"
SLUGS = {"A-MEM": "a-mem", "LangMem": "langmem", "Mem0": "mem0"}


_MEM0_INIT_LOCK = threading.Lock()
_LAYER_INIT_LOCK = threading.Lock()


def preload_a_mem_embedding():
    """Populate Chroma's class-level ST embedding cache in the main thread."""
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
    SentenceTransformerEmbeddingFunction(model_name=str(resolve_embedding_path()))


def method_dir(method):
    return FULL_RUN / SLUGS[method]


def retrieval_path(method, sample_id):
    return method_dir(method) / "retrievals" / f"{sample_id}.json"


def sample_result_path(method, sample_id):
    return method_dir(method) / "samples" / f"{sample_id}.json"


def build_and_retrieve(method, case, pack, cfg, output, workers):
    """Build one sample's memory (inside a worker thread) and retrieve top-10."""
    from memories.datasets.base import QuestionAnswerPair

    sample_id = case["id"]
    user_id = f"user_LongMemEval_{sample_id}"
    save_dir = output / "memory" / user_id
    # A pending sample has no completed retrieval: remove any partial memory
    # left by an interrupted run before rebuilding it from scratch.
    if save_dir.exists():
        shutil.rmtree(save_dir, ignore_errors=True)
    with _LAYER_INIT_LOCK:
        if method == "Mem0":
            import mem0.memory.main as mem0_main
            mem0_main.mem0_dir = str(save_dir / "mem0_home")
            os.makedirs(mem0_main.mem0_dir, exist_ok=True)
        layer, config = make_layer(method, cfg, user_id, save_dir)
        warmup_layer(method, layer)
    trajectory = make_trajectory(pack, case)
    messages = [(session, message) for session in trajectory for message in session]
    total = len(messages)
    started = perf_counter()

    if method == "LangMem":
        for index, session in enumerate(trajectory, 1):
            _check_abort()
            batch = list(session)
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
            if index % 10 == 0 or index == len(trajectory):
                print(f"[{method}] {sample_id}: session {index}/{len(trajectory)} "
                      f"({perf_counter() - started:.1f}s)", flush=True)
    else:
        analyses = None
        if method == "A-MEM":
            texts = [f"Speaker {message.role} says: {message.content}" for _, message in messages]
            analyses = [None] * len(messages)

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
                    if done % 200 == 0 or done == total:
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
            if index % 200 == 0 or index == total:
                print(f"[{method}] {sample_id}: {index}/{total} messages "
                      f"({perf_counter() - started:.1f}s)", flush=True)

    if method == "A-MEM":
        layer.consolidate_memories()
    layer.save_memory()
    build_wall = perf_counter() - started
    disk = dir_bytes(save_dir)

    # Retrieve top-10 memories for the single question of this sample.
    found = layer.retrieve(case["question"], k=TOP_K)
    retrieved = []
    for item in found:
        content = item.get("used_content", item.get("content", ""))
        if content:
            retrieved.append(str(content))
    row = dict(
        id=case["id"], sample_id=sample_id, user_id=user_id, category=case["category"],
        question=case["question"], gold=case["answer"], evidence=case.get("evidence", []),
        retrieved=retrieved, n_retrieved=len(retrieved),
        build_wall_sec=build_wall, disk_bytes=disk, messages=total, sessions=len(trajectory),
        built_at=time.time(),
    )
    write_json(retrieval_path(method, case["id"]), row)
    write_json(sample_result_path(method, case["id"]), {
        "sample_id": sample_id, "category": case["category"], "sessions": len(trajectory),
        "messages": total, "build_wall_sec": build_wall, "disk_bytes": disk,
    })
    print(f"[{method}] {sample_id}: done {total} msgs, {len(retrieved)} memories, "
          f"{build_wall:.1f}s, {disk/1e6:.2f} MB", flush=True)
    return row


def stage_build(method, args, pack, cases, output):
    from benchmarks.full_longmemeval_stage3_dryrun import configure_shared_embeddings
    cfg = json.loads((CONFIG_DIR / METHODS[method]["cfg_file"]).read_text())
    configure_shared_embeddings(method)
    if method == "A-MEM":
        preload_a_mem_embedding()
    install_openai_usage_counter()
    reset_counter()
    pending = [c for c in cases if not retrieval_path(method, c["id"]).exists()]
    print(f"[{method}] build: {len(pending)}/{len(cases)} pending, workers={args.workers}", flush=True)
    if not pending:
        return
    started = perf_counter()
    failures = []

    def run(case):
        return build_and_retrieve(method, case, pack, cfg, output, args.workers)

    with ThreadPoolExecutor(max_workers=min(args.workers, len(pending))) as pool:
        jobs = {pool.submit(run, case): case for case in pending}
        for job in as_completed(jobs):
            case = jobs[job]
            try:
                job.result()
            except Exception as exc:
                quota = _quota_exc(exc)
                if quota is not None:
                    print(f"[{method}] QUOTA: {str(exc)[:300]}", flush=True)
                    for other in jobs:
                        other.cancel()
                    failures.append((case["id"], f"quota: {str(exc)[:200]}"))
                    break
                failures.append((case["id"], f"{type(exc).__name__}: {str(exc)[:200]}"))
                print(f"[{method}] {case['id']} FAILED: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                traceback.print_exc()
    wall = perf_counter() - started
    tokens = counter_snapshot()
    built = [c for c in cases if retrieval_path(method, c["id"]).exists()]
    disk_total = sum(json.loads(sample_result_path(method, c["id"]).read_text()).get("disk_bytes", 0)
                     for c in built if sample_result_path(method, c["id"]).is_file())
    summary = dict(method=method, slug=SLUGS[method], samples_total=len(cases),
                   samples_built=len(built), pending_before=len(pending),
                   wall_clock_sec=wall, api_calls=tokens["calls"],
                   prompt_tokens=tokens["prompt_tokens"],
                   completion_tokens=tokens["completion_tokens"],
                   total_tokens=tokens["total_tokens"],
                   disk_bytes_total=disk_total, failures=failures,
                   workers=args.workers, finished_at=datetime.now().isoformat(timespec="seconds"))
    write_json(output / f"build_summary_{len(built)}.json", summary)
    write_json(output / "build_summary.json", summary)
    print(f"[{method}] build summary: built {len(built)}/{len(cases)}, "
          f"tokens={tokens['total_tokens']}, wall={wall:.1f}s, failures={len(failures)}", flush=True)
    if abort_reason():
        raise SystemExit(f"[{method}] QUOTA EXCEEDED; completed samples checkpointed: {abort_reason()[:300]}")
    if len(built) < len(cases):
        raise SystemExit(f"[{method}] build incomplete: {len(built)}/{len(cases)}; rerun to resume")


def stage_qa(method, args, pack, cases, output):
    from inference_utils.prompts import get_prompt
    from openai import OpenAI
    import yaml

    slug = SLUGS[method]
    pred_path = output / "predictions.jsonl"
    done = records(pred_path) if pred_path.is_file() else {}
    rows = []
    for case in cases:
        path = retrieval_path(method, case["id"])
        if not path.is_file():
            raise SystemExit(f"[{method}] missing retrieval for {case['id']}: {path}")
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    pending = [r for r in rows if r["id"] not in done]
    print(f"[{method}] qa: {len(pending)}/{len(rows)} pending, workers={INFERENCE}", flush=True)
    if not pending:
        return
    template = get_prompt("question-answering")
    provider = yaml.safe_load((ROOT / "api_key.yaml").read_text())["qianfan"]
    chat_model = yaml.safe_load((ROOT / "model_config.yaml").read_text())["chat"]
    client = OpenAI(api_key=provider["apiKey"], base_url=provider["base_url"], timeout=600.0)

    def ask(row):
        context = "\n\n".join(f"### Memory {i + 1}:\n{text}"
                              for i, text in enumerate(row["retrieved"]))
        if not context:
            context = "[NO RETRIEVED MEMORIES]"
        prompt = template.substitute(question=row["question"], context=context)
        messages = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt}]
        started = perf_counter()
        last = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=chat_model, messages=messages, temperature=0.0)
                content = response.choices[0].message.content
                if not content or not content.strip():
                    raise ValueError("empty prediction")
                usage = response.usage
                return dict(
                    id=row["id"], prediction=content,
                    support=[], n_retrieved=row["n_retrieved"],
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                    total_tokens=getattr(usage, "total_tokens", None),
                    latency_sec=perf_counter() - started,
                )
            except Exception as exc:
                last = exc
                if attempt < 3:
                    time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"QA failed for {row['id']}: {type(last).__name__}: {last}")

    for attempt in range(4):
        pending = [r for r in rows if r["id"] not in done]
        if not pending:
            break
        failures = []
        with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
            jobs = {pool.submit(ask, row): row for row in pending}
            for job in as_completed(jobs):
                row = jobs[job]
                try:
                    result = job.result()
                except Exception as exc:
                    failures.append(row["id"])
                    print(f"[{method}] qa {row['id']}: {type(exc).__name__}: {str(exc)[:250]}", flush=True)
                else:
                    append(pred_path, result)
                    done[result["id"]] = result
                    if len(done) % 50 == 0 or len(done) == len(rows):
                        print(f"[{method}] qa {len(done)}/{len(rows)}", flush=True)
        if not failures:
            break
        print(f"[{method}] qa retrying {len(failures)} failures after pass {attempt + 1}", flush=True)
        if attempt < 3:
            time.sleep(15)
    if len(done) != len(rows):
        raise SystemExit(f"[{method}] qa incomplete: {len(done)}/{len(rows)}")


def stage_judge(method, args, pack, cases, output):
    slug = SLUGS[method]
    run_official_judge(cases, FULL_RUN, [slug])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=list(METHODS))
    parser.add_argument("--stage", choices=("all", "build", "qa", "judge"), default="all")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--sample-ids", default=None)
    args = parser.parse_args(argv)
    clear_abort()
    pack = load_pack(verify_sha=False)
    cases = pack["cases"]
    if args.sample_ids:
        wanted = {s.strip() for s in args.sample_ids.split(",") if s.strip()}
        by_id = {c["id"]: c for c in cases}
        missing = [q for q in wanted if q not in by_id]
        if missing:
            raise SystemExit(f"Unknown sample ids: {missing}")
        cases = [by_id[q] for q in wanted]
    output = method_dir(args.method)
    (output / "retrievals").mkdir(parents=True, exist_ok=True)
    (output / "samples").mkdir(parents=True, exist_ok=True)
    (output / "memory").mkdir(parents=True, exist_ok=True)
    write_json(output / "run.json", dict(
        method=args.method, slug=SLUGS[args.method], stage=args.stage,
        workers=args.workers, samples=len(cases), sample_ids=args.sample_ids,
        chat=yaml_chat(), judge=yaml_judge(), top_k=TOP_K,
        config=load_config(args.method)[1],
        started_at=datetime.now().isoformat(timespec="seconds"),
    ))
    print(f"[{args.method}] full LongMemEval-S {args.stage}: cases={len(cases)} workers={args.workers}", flush=True)
    if args.stage in ("all", "build"):
        stage_build(args.method, args, pack, cases, output)
        if args.stage == "build":
            return
    if args.stage in ("all", "qa"):
        stage_qa(args.method, args, pack, cases, output)
        if args.stage == "qa":
            return
    if args.stage in ("all", "judge"):
        stage_judge(args.method, args, pack, cases, output)
    print(f"[{args.method}] ALL DONE {datetime.now().isoformat(timespec='seconds')}", flush=True)


def yaml_chat():
    import yaml
    return yaml.safe_load((ROOT / "model_config.yaml").read_text())["chat"]


def yaml_judge():
    import yaml
    return yaml.safe_load((ROOT / "model_config.yaml").read_text())["judge"]


if __name__ == "__main__":
    main()
