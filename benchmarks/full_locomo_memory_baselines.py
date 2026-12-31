"""Run LightMem memory_toolkits A-MEM / LangMem / Mem0 (MemZero) on full LoCoMo Cat1-4.

Memory construction follows the toolkit's message-by-message protocol (one
sequential stream per conversation; 10 conversations in parallel). Retrieval
uses the toolkit layer's retrieve(query, k=10) and the toolkit LoCoMo flat-memory
QA prompt. Answers are generated with the CueHop Chat model (concurrency 48) and
scored with the same official LoCoMo Judge prompt as CueHop/RAG/MRAgent
(concurrency 32). Everything is resumable per conversation / question id.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET = ROOT / "data" / "dataset_locomo.json"
TOOLKIT = ROOT / "baselines" / "memory_toolkits"
if str(TOOLKIT) not in sys.path:
    sys.path.insert(0, str(TOOLKIT))
from cuehop_runtime import (  # noqa: E402
    QuotaExceededError, abort_reason, clear_abort, is_quota_error,
    is_unsupported_reasoning_param_error, mark_reasoning_unsupported,
    request_abort, should_send_reasoning_none,
)
CONFIG_DIR = TOOLKIT / "configs" / "cuehop"
OUT_ROOT = ROOT / "result" / "full-locomo" / "baselines-cat1-4"
INFERENCE, JUDGE = 48, 32
MEMORY_WORKERS = 10
TOP_K = 10


def _check_abort():
    reason = abort_reason()
    if reason:
        raise QuotaExceededError(reason)


def _quota_exc(exc):
    """Return a latched QuotaExceededError if exc is a hard quota failure, else None."""
    if isinstance(exc, QuotaExceededError) or is_quota_error(exc):
        return request_abort(exc)
    return None

METHODS = {
    "A-MEM": dict(slug="a-mem", toolkit_type="A-MEM", layer="AMEMLayer", config="AMEMConfig", cfg_file="A-MEM.json"),
    "LangMem": dict(slug="langmem", toolkit_type="LangMem", layer="LangMemLayer", config="LangMemConfig", cfg_file="LangMem.json"),
    "Mem0": dict(slug="mem0", toolkit_type="MemZero", layer="MemZeroLayer", config="MemZeroConfig", cfg_file="MemZero.json"),
}


def load_provider_env():
    provider = yaml.safe_load((ROOT / "api_key.yaml").read_text())["qianfan"]
    model = yaml.safe_load((ROOT / "model_config.yaml").read_text())["chat"]
    os.environ["OPENAI_API_KEY"] = provider["apiKey"]
    os.environ["OPENAI_API_BASE"] = provider["base_url"]
    os.environ["OPENAI_BASE_URL"] = provider["base_url"]
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
    os.environ.setdefault("MEM0_TELEMETRY", "False")
    os.environ.setdefault("CHROMA_TELEMETRY_IMPL", "none")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return model


CHAT_MODEL = load_provider_env()
_SHARED_LANGMEM_EMB = None
_SHARED_MEM0_ST = None
_EMBED_LOCK = threading.Lock()


def resolve_embedding_path():
    cfg_path = ROOT / "model_config.yaml"
    rel = "embedding"
    if cfg_path.is_file():
        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if isinstance(data.get("embedding"), str) and data["embedding"].strip():
            rel = data["embedding"].strip()
    path = Path(rel)
    return path if path.is_absolute() else (ROOT / path)


def resolve_embedding_dim(embedding_path, fallback=768):
    embedding_path = Path(embedding_path)
    for rel, key in (("1_Pooling/config.json", "word_embedding_dimension"), ("config.json", "hidden_size")):
        candidate = embedding_path / rel
        if candidate.is_file():
            try:
                value = json.loads(candidate.read_text(encoding="utf-8")).get(key)
                if isinstance(value, int) and value > 0:
                    return value
            except Exception:
                pass
    return fallback


def resolve_method_config(method, cfg):
    """Fill repo-local embedding path, active chat model, and API base URL at runtime."""
    resolved = dict(cfg)
    emb_path = resolve_embedding_path()
    emb_str = str(emb_path)
    emb_dim = resolve_embedding_dim(emb_path, fallback=resolved.get("retriever_dim")
                                    or resolved.get("embedding_model_dims") or 768)
    if method == "LangMem":
        resolved["retriever_name_or_path"] = f"huggingface:{emb_str}"
        resolved["retriever_dim"] = emb_dim
        resolved["llm_model"] = f"openai:{CHAT_MODEL}"
    elif method == "A-MEM":
        resolved["retriever_name_or_path"] = emb_str
        resolved["llm_model"] = CHAT_MODEL
        resolved["base_url"] = os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL", "")
    elif method == "Mem0":
        resolved["retriever_name_or_path"] = emb_str
        resolved["embedding_model_dims"] = emb_dim
        resolved["llm_model"] = CHAT_MODEL
    return resolved


def configure_shared_embeddings(method):
    """Load one embedding model in the main thread and reuse it across all layers.

    Creating SentenceTransformer models concurrently from 10 worker threads races
    in transformers' meta-tensor loader and also multiplies RAM by 10x.
    """
    global _SHARED_LANGMEM_EMB, _SHARED_MEM0_ST
    embedding_path = str(resolve_embedding_path())
    if method == "LangMem":
        from langchain_huggingface import HuggingFaceEmbeddings
        import langgraph.store.memory as langgraph_memory

        with _EMBED_LOCK:
            if _SHARED_LANGMEM_EMB is None:
                _SHARED_LANGMEM_EMB = HuggingFaceEmbeddings(model_name=embedding_path)
                _SHARED_LANGMEM_EMB.embed_documents(["warmup"])
        langgraph_memory.ensure_embeddings = lambda *args, **kwargs: _SHARED_LANGMEM_EMB
        return _SHARED_LANGMEM_EMB
    if method == "Mem0":
        from mem0.embeddings import huggingface as hf_mod
        from mem0.embeddings.base import EmbeddingBase
        import mem0.memory.main as mem0_main
        import mem0.memory.telemetry as mem0_telemetry

        # Mem0 instantiates a fresh PostHog client (with a background thread) on
        # every capture_event call, even with telemetry disabled; thousands of
        # leaked threads make long runs crawl. Telemetry is off anyway.
        mem0_telemetry.capture_event = lambda *args, **kwargs: None
        mem0_telemetry.capture_client_event = lambda *args, **kwargs: None
        mem0_main.capture_event = lambda *args, **kwargs: None

        if not getattr(hf_mod.HuggingFaceEmbedding, "_cuehop_shared", False):
            def patched_init(self, config=None):
                EmbeddingBase.__init__(self, config)
                if config.huggingface_base_url:
                    from openai import OpenAI
                    self.client = OpenAI(base_url=config.huggingface_base_url)
                    self.config.model = self.config.model or "tei"
                else:
                    self.config.model = self.config.model or "multi-qa-MiniLM-L6-cos-v1"
                    global _SHARED_MEM0_ST
                    with _EMBED_LOCK:
                        if _SHARED_MEM0_ST is None:
                            from sentence_transformers import SentenceTransformer
                            _SHARED_MEM0_ST = SentenceTransformer(
                                self.config.model, **self.config.model_kwargs)
                    self.model = _SHARED_MEM0_ST
                    self.config.embedding_dims = (
                        self.config.embedding_dims
                        or self.model.get_sentence_embedding_dimension())

            hf_mod.HuggingFaceEmbedding.__init__ = patched_init
            hf_mod.HuggingFaceEmbedding._cuehop_shared = True
        if _SHARED_MEM0_ST is None:
            from sentence_transformers import SentenceTransformer
            with _EMBED_LOCK:
                if _SHARED_MEM0_ST is None:
                    _SHARED_MEM0_ST = SentenceTransformer(embedding_path)
        from mem0.llms.openai import OpenAILLM
        if not getattr(OpenAILLM, "_cuehop_reasoning_none", False):
            orig_generate = OpenAILLM.generate_response

            def generate_response(self, messages, response_format=None, tools=None,
                                  tool_choice="auto", **kwargs):
                model_name = getattr(getattr(self, "config", None), "model", None) or CHAT_MODEL
                if should_send_reasoning_none(model_name):
                    kwargs.setdefault("reasoning_effort", "none")
                for attempt in range(5):
                    try:
                        return orig_generate(self, messages, response_format=response_format,
                                             tools=tools, tool_choice=tool_choice, **kwargs)
                    except Exception as exc:
                        if is_quota_error(exc):
                            request_abort(exc)
                            raise QuotaExceededError(str(exc)) from exc
                        status = getattr(exc, "status_code", None)
                        if (status == 400 and "reasoning_effort" in kwargs
                                and is_unsupported_reasoning_param_error(exc)):
                            mark_reasoning_unsupported(model_name)
                            kwargs.pop("reasoning_effort", None)
                            continue
                        if status == 429 and attempt < 4:
                            time.sleep(min(2 ** (attempt + 2), 60))
                            continue
                        raise

            OpenAILLM.generate_response = generate_response
            OpenAILLM._cuehop_reasoning_none = True
        return _SHARED_MEM0_ST
    return None


def warmup_layer(method, layer):
    if method == "A-MEM":
        layer.memory_layer.retriever.embedding_function(["warmup"])
    elif method == "Mem0":
        layer.memory_layer.embedding_model.embed("warmup")


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def records(path):
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"duplicate id {row['id']} in {path}")
                rows[row["id"]] = row
    return rows


def load_config(method):
    spec = METHODS[method]
    raw_cfg = json.loads((CONFIG_DIR / spec["cfg_file"]).read_text())
    return spec, resolve_method_config(method, raw_cfg)


def make_layer(method, cfg, user_id, save_dir):
    from memories import CONFIG_MAPPING, MEMORY_LAYERS_MAPPING

    spec = METHODS[method]
    toolkit_type = spec.get("toolkit_type", method)
    cfg = resolve_method_config(method, cfg)
    cfg["user_id"] = user_id
    cfg["save_dir"] = str(save_dir)
    config = CONFIG_MAPPING[toolkit_type](**cfg)
    return MEMORY_LAYERS_MAPPING[toolkit_type](config), config


def case_id(sample_id, q_index):
    return f"{sample_id}:{q_index + 1:03d}"


def build_one_trajectory(method, raw_row, trajectory, qa_pairs, cfg, output, max_messages=None,
                         layer=None, config=None):
    from memories.datasets.base import QuestionAnswerPair

    sample_id = raw_row["sample_id"]
    user_id = f"user_LoCoMo_locomo_{trajectory.metadata['id'].split('_')[-1]}"
    retrieval_path = output / "retrievals" / f"{sample_id}.json"
    if retrieval_path.exists():
        print(f"[{method}] {sample_id}: retrievals already present, skipping", flush=True)
        return sample_id, "cached"

    if layer is None:
        layer, config = make_layer(method, cfg, user_id, output / "memory" / user_id)
    messages = [(session, message) for session in trajectory for message in session]
    if max_messages is not None:
        messages = messages[:max_messages]
    total = len(messages)
    started = perf_counter()

    def add_with_retry(message, timestamp):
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

    if method == "LangMem":
        # LangMem's memory manager runs a structured memory update over a batch of
        # messages. Session-level batching keeps the same timestamped messages and
        # memory-update semantics while avoiding ~600 per-message manager calls per
        # conversation (which is infeasible with this chat model's latency).
        allowed_ids = {(id(session), id(message)) for session, message in messages}
        sessions_used = []
        for session in trajectory:
            batch = [message for message in session if (id(session), id(message)) in allowed_ids]
            if batch:
                sessions_used.append((session, batch))
        print(f"[{method}] {sample_id}: building memory over {total} messages in "
              f"{len(sessions_used)} session batches", flush=True)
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
            print(f"[{method}] {sample_id}: session {index}/{len(sessions_used)} "
                  f"({len(batch)} msgs, {perf_counter() - started:.1f}s, {len(layer._memory_ids)} memories)",
                  flush=True)
    else:
        analyses = None
        if method == "A-MEM":
            # A-MEM's analyze_content depends only on the message text; precompute it
            # concurrently, then replay add_note with the same metadata. This preserves
            # the note schema/evolution logic while avoiding a sequential analyze call.
            texts = [f"Speaker {message.role} says: {message.content}" for _, message in messages]
            analyses = [None] * len(messages)
            print(f"[{method}] {sample_id}: precomputing analysis for {total} messages", flush=True)

            def analyze_at(index):
                _check_abort()
                return index, layer.memory_layer.analyze_content(texts[index])

            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = {pool.submit(analyze_at, i): i for i in range(len(messages))}
                done_analysis = 0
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
                    done_analysis += 1
                    if done_analysis % 50 == 0 or done_analysis == total:
                        print(f"[{method}] {sample_id}: analyzed {done_analysis}/{total} "
                              f"({perf_counter() - started:.1f}s)", flush=True)
        print(f"[{method}] {sample_id}: building memory over {total} messages", flush=True)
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
                    add_with_retry(message, timestamp)
            else:
                add_with_retry(message, timestamp)
            if index % 50 == 0 or index == total:
                print(f"[{method}] {sample_id}: {index}/{total} messages "
                      f"({perf_counter() - started:.1f}s)", flush=True)

    if method == "A-MEM":
        layer.consolidate_memories()
    layer.save_memory()

    # Build retrievals for this conversation's Cat1-4 questions.
    raw_qa = raw_row["qa"]
    assert len(raw_qa) == len(qa_pairs), (sample_id, len(raw_qa), len(qa_pairs))
    retrievals = []
    for q_index, (qa_pair, raw_item) in enumerate(zip(qa_pairs, raw_qa)):
        category = int(raw_item["category"])
        assert int(qa_pair.metadata.get("category_id", -1)) == category
        if category == 5:
            continue
        found = layer.retrieve(qa_pair.question, k=TOP_K)
        used = []
        for item in found:
            content = item.get("used_content", item.get("content", ""))
            if content:
                used.append(str(content))
        retrievals.append(dict(
            id=case_id(sample_id, q_index),
            sample_id=sample_id,
            user_id=user_id,
            category=category,
            question=qa_pair.question,
            gold=str(raw_item.get("answer", "")),
            evidence=raw_item.get("evidence", []),
            retrieved=used,
        ))
    write_json(retrieval_path, retrievals)
    print(f"[{method}] {sample_id}: done {total} messages + {len(retrievals)} retrievals "
          f"in {perf_counter() - started:.1f}s", flush=True)
    return sample_id, "built"


def build_memories(method, args, output, raw, dataset):
    clear_abort()
    spec, cfg = load_config(method)
    selected = list(range(len(raw)))
    if args.sample_ids:
        wanted = {item.strip() for item in args.sample_ids.split(",") if item.strip()}
        selected = [i for i, row in enumerate(raw) if row["sample_id"] in wanted]
    trajectories = list(zip(dataset.trajectories, dataset.question_answer_pair_lists))
    failures = []
    configure_shared_embeddings(method)
    prepared = {}
    for i in selected:
        raw_row = raw[i]
        sample_id = raw_row["sample_id"]
        retrieval_path = output / "retrievals" / f"{sample_id}.json"
        if retrieval_path.exists():
            print(f"[{method}] {sample_id}: retrievals already present, skipping", flush=True)
            continue
        trajectory, qa_pairs = trajectories[i]
        user_id = f"user_LoCoMo_locomo_{trajectory.metadata['id'].split('_')[-1]}"
        save_dir = output / "memory" / user_id
        if method == "Mem0":
            import mem0.memory.main as mem0_main
            mem0_main.mem0_dir = str(save_dir / "mem0_home")
        layer, config = make_layer(method, cfg, user_id, save_dir)
        warmup_layer(method, layer)
        prepared[i] = (layer, config)
    print(f"[{method}] initialized {len(prepared)} layers sequentially; "
          f"building with workers={args.memory_workers}", flush=True)

    def run_index(i):
        raw_row = raw[i]
        trajectory, qa_pairs = trajectories[i]
        layer, config = prepared[i]
        return build_one_trajectory(method, raw_row, trajectory, qa_pairs, cfg, output,
                                    args.max_messages, layer=layer, config=config)

    if prepared:
        with ThreadPoolExecutor(max_workers=min(args.memory_workers, len(prepared))) as pool:
            jobs = {pool.submit(run_index, i): i for i in prepared}
            for job in as_completed(jobs):
                i = jobs[job]
                try:
                    job.result()
                except Exception as exc:
                    failures.append((i, f"{type(exc).__name__}: {exc}"))
                    print(f"[{method}] {raw[i]['sample_id']} FAILED: {type(exc).__name__}: {exc}", flush=True)
                    traceback.print_exc()
    if abort_reason():
        raise SystemExit(f"[{method}] QUOTA EXCEEDED (completed conversations are checkpointed): "
                         f"{abort_reason()[:300]}")
    if failures:
        raise SystemExit(f"[{method}] memory build failures: {failures}")


def load_retrievals(method, output, raw, args):
    selected = [row["sample_id"] for row in raw]
    if args.sample_ids:
        wanted = {item.strip() for item in args.sample_ids.split(",") if item.strip()}
        selected = [sid for sid in selected if sid in wanted]
    rows = []
    for sid in selected:
        path = output / "retrievals" / f"{sid}.json"
        if not path.exists():
            raise SystemExit(f"Missing retrievals for {sid}: {path}")
        rows.extend(json.loads(path.read_text()))
    if args.max_questions is not None:
        rows = rows[:args.max_questions]
    return rows


def answer_questions(rows, output):
    from inference_utils.prompts import get_prompt
    from openai import OpenAI

    clear_abort()
    template = get_prompt("locomo-question-answering-flat-memory-system")
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], base_url=os.environ["OPENAI_API_BASE"], timeout=600.0)
    pred_path = output / "predictions.jsonl"
    done = records(pred_path)
    pending = [row for row in rows if row["id"] not in done]
    print(f"[qa] {len(pending)}/{len(rows)} pending, workers={INFERENCE}", flush=True)

    def ask(row):
        _check_abort()
        context = "\n\n".join(f"### Memory {i + 1}:\n{text}" for i, text in enumerate(row["retrieved"]))
        if not context:
            context = "[NO RETRIEVED MEMORIES]"
        prompt = template.substitute(question=row["question"], context=context)
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        last = None
        for attempt in range(4):
            try:
                response = client.chat.completions.create(
                    model=CHAT_MODEL, messages=messages, temperature=0.0)
                content = response.choices[0].message.content
                if content and content.strip():
                    return dict(id=row["id"], prediction=content, category=row["category"],
                                question=row["question"], gold=row["gold"], user_id=row["user_id"])
                raise ValueError("empty prediction")
            except Exception as exc:
                quota = _quota_exc(exc)
                if quota is not None:
                    raise quota from exc
                last = exc
                if attempt < 3:
                    time.sleep(min(2 ** attempt, 10))
        raise RuntimeError(f"QA failed for {row['id']}: {type(last).__name__}: {last}")

    for attempt in range(3):
        pending = [row for row in rows if row["id"] not in done]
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
                    print(f"[qa] {row['id']}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(pred_path, result)
                    done[result["id"]] = result
                    if len(done) % 100 == 0 or len(done) == len(rows):
                        print(f"[qa] {len(done)}/{len(rows)}", flush=True)
        if abort_reason():
            raise SystemExit(f"[qa] QUOTA EXCEEDED (completed answers are checkpointed): "
                             f"{abort_reason()[:300]}")
        if not failures:
            break
        print(f"[qa] retrying {len(failures)} failures after pass {attempt + 1}", flush=True)
    if len(done) != len(rows):
        raise SystemExit(f"[qa] incomplete: {len(done)}/{len(rows)}")
    return done


def judge_predictions(rows, predictions, output):
    from eval.judge import ACCURACY_PROMPT, _client, selected_judge_model

    clear_abort()
    model = selected_judge_model()
    path = output / "scores.jsonl"
    done = records(path)
    pending = [row for row in rows if row["id"] not in done]
    print(f"[judge] {len(pending)}/{len(rows)} pending, workers={JUDGE}", flush=True)

    def judge(row):
        _check_abort()
        prediction = predictions[row["id"]]["prediction"]
        prompt = ACCURACY_PROMPT.format(question=row["question"], gold_answer=row["gold"],
                                        generated_answer=prediction)
        last = None
        for attempt in range(4):
            try:
                response = _client().chat.completions.create(
                    model=model, temperature=0.0, response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}])
                label = str(json.loads(response.choices[0].message.content).get("label", "")).strip().upper()
                if "CORRECT" in label and "WRONG" not in label:
                    score = 1
                elif "WRONG" in label:
                    score = 0
                else:
                    raise ValueError(f"unexpected label {label!r}")
                return dict(id=row["id"], category=row["category"], score=score, label=label)
            except Exception as exc:
                quota = _quota_exc(exc)
                if quota is not None:
                    raise quota from exc
                last = exc
                if attempt < 3:
                    time.sleep(min(1.5 ** attempt, 8))
        raise RuntimeError(f"judge failed for {row['id']}: {type(last).__name__}: {last}")

    for attempt in range(4):
        pending = [row for row in rows if row["id"] not in done]
        if not pending:
            break
        failures = []
        with ThreadPoolExecutor(max_workers=JUDGE) as pool:
            jobs = {pool.submit(judge, row): row for row in pending}
            for job in as_completed(jobs):
                row = jobs[job]
                try:
                    result = job.result()
                except Exception as exc:
                    failures.append(row["id"])
                    print(f"[judge] {row['id']}: {type(exc).__name__}: {exc}", flush=True)
                else:
                    append(path, result)
                    done[result["id"]] = result
                    if len(done) % 100 == 0 or len(done) == len(rows):
                        print(f"[judge] {len(done)}/{len(rows)}", flush=True)
        if abort_reason():
            raise SystemExit(f"[judge] QUOTA EXCEEDED (completed scores are checkpointed): "
                             f"{abort_reason()[:300]}")
        if not failures:
            break
        print(f"[judge] retrying {len(failures)} failures after pass {attempt + 1}", flush=True)
    if len(done) != len(rows):
        raise SystemExit(f"[judge] incomplete: {len(done)}/{len(rows)}")
    return done


def summarize(rows, predictions, scores, output, method):
    from eval.evaluation import f1_score

    groups = defaultdict(list)
    for row in rows:
        groups["cat1-4"].append(row)
        groups[f"cat{row['category']}"].append(row)
    summary = {"method": method, "total": len(rows), "groups": {}}
    for name, group in sorted(groups.items()):
        n = len(group)
        correct = sum(scores[row["id"]]["score"] for row in group)
        f1 = sum(f1_score(str(predictions[row["id"]]["prediction"]), row["gold"]) for row in group)
        summary["groups"][name] = dict(n=n, correct=correct, acc=correct / n if n else 0.0,
                                       f1=f1 / n if n else 0.0)
    write_json(output / "summary.json", summary)
    print(f"\n[{method}] Cat1-4 accuracy: {summary['groups']['cat1-4']['correct']}/{summary['groups']['cat1-4']['n']} "
          f"= {summary['groups']['cat1-4']['acc']:.2%}", flush=True)
    for name in sorted(summary["groups"]):
        st = summary["groups"][name]
        print(f"  {name}: {st['correct']}/{st['n']} = {st['acc']:.2%}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=list(METHODS))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--sample-ids", default=None, help="Comma-separated LoCoMo sample ids")
    parser.add_argument("--max-messages", type=int, default=None, help="Debug only: truncate messages per trajectory")
    parser.add_argument("--max-questions", type=int, default=None, help="Debug only: evaluate first N Cat1-4 questions")
    parser.add_argument("--memory-workers", type=int, default=MEMORY_WORKERS)
    parser.add_argument("--stage", choices=("all", "build", "qa", "judge"), default="all")
    args = parser.parse_args()

    spec, resolved_cfg = load_config(args.method)
    output = Path(args.output_dir) if args.output_dir else OUT_ROOT / spec["slug"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run.json", dict(
        method=args.method, layer_type=spec["layer"], slug=spec["slug"], chat=CHAT_MODEL,
        judge=yaml.safe_load((ROOT / "model_config.yaml").read_text())["judge"],
        top_k=TOP_K, memory_workers=args.memory_workers, inference_workers=INFERENCE,
        judge_workers=JUDGE, config=resolved_cfg,
        dataset_sha256=hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        sample_ids=args.sample_ids, max_messages=args.max_messages,
        langmem_batching="session" if args.method == "LangMem" else "message",
    ))

    if args.stage in ("all", "build"):
        from memories.datasets.locomo import LoCoMo
        raw = json.loads(DATASET.read_text())
        dataset = LoCoMo.read_raw_data(str(DATASET))
        print(f"[{args.method}] loaded LoCoMo: {len(dataset)} trajectories, {len(raw)} raw samples", flush=True)
        build_memories(args.method, args, output, raw, dataset)
        if args.stage == "build":
            return
    else:
        raw = json.loads(DATASET.read_text())

    rows = load_retrievals(args.method, output, raw, args)
    print(f"[{args.method}] loaded {len(rows)} Cat1-4 retrieval rows", flush=True)
    if args.stage in ("all", "qa"):
        predictions = answer_questions(rows, output)
        if args.stage == "qa":
            return
    else:
        predictions = records(output / "predictions.jsonl")
    if len(predictions) != len(rows):
        raise SystemExit(f"predictions incomplete: {len(predictions)}/{len(rows)}")
    scores = judge_predictions(rows, predictions, output)
    summarize(rows, predictions, scores, output, args.method)


if __name__ == "__main__":
    main()
