"""Explicitly authorized v5A rebuild in its own result tree."""

import argparse
import hashlib
import json
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmarks.mini import PACK, ROOT, agent_dataset, records, render, write_json
from benchmarks.mini_data import fingerprint
from benchmarks.phase1 import Workload, lock
from benchmarks.phase5 import INFERENCE, PACK_HASH
from benchmarks.phase5_graph_stream import STREAM_SPEC, BuildCallError, StreamGraphRunner

EXPERIMENT = "v5a_newgraphs"
CONV30_SHA = "523c76008654b335ac6cb793cfd1de23a3c83359d3ede2f63a6be011b438a218"
PROMPTS_SHA = "96ff02207f1c01da29532d1f988cb9fa2a324dc6b616558b20d0c5c4929a1152"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class NewWorkload(Workload):
    def __init__(self):
        from common.model_settings import load_selection

        self.archive = ROOT / "result" / PACK
        self.root = self.archive / EXPERIMENT
        if self.root.resolve() != self.root or self.archive.resolve() != self.archive:
            raise ValueError("Expected a local, isolated experiment directory")
        self.pack = json.loads((self.archive / "pack.json").read_text())
        self.cases = {case["id"]: case for case in self.pack["cases"]}
        self.meta = json.loads((self.archive / "baseline/run.json").read_text())
        self.runner = StreamGraphRunner(self.root / "cache_stream_json", INFERENCE)
        _, judge, embedding = load_selection()
        cfg = self.runner.config
        if (len(self.cases) != 191 or fingerprint(self.pack) != PACK_HASH or self.meta["pack_hash"] != PACK_HASH
                or self.meta["cases"] != list(self.cases)
                or (cfg.MODEL, cfg.RE_MODEL, judge, str(embedding.relative_to(ROOT))) != tuple(
                    self.meta[key] for key in ("chat", "rewrite", "judge", "embedding"))):
            raise ValueError("Pinned pack or model settings differ from historical configuration")
        if digest(ROOT / "prompts/prompts.py") != PROMPTS_SHA or not (embedding / "model.safetensors").is_file():
            raise ValueError("Original prompts or local embedding weights unavailable")
        self.sources = {}
        for case in self.cases.values():
            hid = case["history"]
            sessions, dataset = self.pack["histories"][hid], agent_dataset(case)
            path = self.runner.saved_graph(hid, sessions, dataset)
            if hid != "conv-30" and (not path.is_relative_to(self.root) or path.resolve() != path):
                raise ValueError(f"Graph path is not isolated: {hid}")
            self.sources[hid] = (sessions, dataset, path)
        if len(self.sources) != 141 or digest(self.sources["conv-30"][2]) != CONV30_SHA:
            raise ValueError("Expected 140 new histories and the unchanged conv-30")
        self.old = {"rag": records(self.archive / "baseline/rag.jsonl")}
        if self.old["rag"].keys() != self.cases.keys():
            raise ValueError("Frozen RAG reference is incomplete")
        self.graphs, self.vectors = {}, {}
        self.frozen = None

    def inventory(self):
        return {hid: dict(path=str(path.relative_to(ROOT)), size=path.stat().st_size, sha256=digest(path))
                for hid, (_, _, path) in self.sources.items()}

    def graph_hash(self):
        if self.frozen is None or self.inventory() != self.frozen:
            raise ValueError("Rebuilt inventory not frozen or graph bytes changed")
        return fingerprint(self.frozen)


def session_jobs(work):
    jobs = {}
    for hid, (sessions, dataset, _) in work.sources.items():
        if hid == "conv-30":
            continue
        for session in sessions:
            if session["turns"]:
                jobs.setdefault(fingerprint(render(session)), (session, dataset))
    if len(jobs) != 378:
        raise ValueError(f"Unexpected preprocessing inventory: {len(jobs)}")
    return jobs


def build(work):
    jobs = session_jobs(work)
    if work.runner.cache.resolve() != work.runner.cache:
        raise ValueError("Refusing a redirected rebuild cache")
    versions = {path: digest(ROOT / path) for path in (
        "benchmarks/mini.py", "agent/agent.py", "llm/controller.py", "memory/system.py", "common/config.py",
        "prompts/schema.py", "prompts/prompts.py", "llm/rag_utils.py", "benchmarks/phase5_newgraphs.py",
        "benchmarks/phase5_graph_stream.py")}
    spec = dict(pack_hash=PACK_HASH, chat=work.meta["chat"], rewrite=work.meta["rewrite"], embedding=work.meta["embedding"],
                builder_hash=fingerprint(versions), sessions=len(jobs), new_graphs=140, reused=["conv-30"],
                build_workers=INFERENCE, pilot_workers=8, stream=STREAM_SPEC)
    manifest = work.root / "build_stream_json.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != spec:
            raise ValueError("Refusing to resume a different build in the same directory")
    else:
        if work.runner.cache.exists() and any(work.runner.cache.iterdir()):
            raise ValueError("Existing build cache has no manifest")
        if shutil.disk_usage(work.root).free < 1024**3:
            raise RuntimeError("Less than 1 GiB free for isolated build")
        write_json(manifest, spec)
    frozen_path = work.root / "graph_inventory.json"
    if frozen_path.exists():
        work.frozen = json.loads(frozen_path.read_text())["graphs"]
        print(f"Reusing 141 frozen graphs: {work.graph_hash()}", flush=True)
        return

    session_root = work.runner.cache / "sessions"
    if session_root.resolve() != session_root:
        raise ValueError("Refusing a redirected session directory")
    pending = [(key, *job) for key, job in jobs.items() if not (session_root / (key + ".json")).is_file()]
    print(f"Session preprocessing: {len(jobs) - len(pending)}/{len(jobs)} cached, up to {INFERENCE} workers", flush=True)
    completed = len(jobs) - len(pending)

    def batch(pool, items):
        nonlocal completed
        futures = {pool.submit(work.runner.preprocess, session, dataset): key for key, session, dataset in items}
        failures = []
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append(futures[future])
                reason = str(exc) if isinstance(exc, BuildCallError) else type(exc).__name__
                print(f"Session {futures[future][:12]} failed: {reason}", flush=True)
            else:
                completed += 1
                print(f"Sessions {completed}/{len(jobs)}", flush=True)
        if failures:
            raise BuildCallError(f"{len(failures)} session failures; stopped before next batch. Valid checkpoints retained.")

    def assemble(hid, source, pool):
        sessions, dataset, path = source
        if not path.is_file():
            work.runner.graph(hid, sessions, dataset, pool)
        graph = work.runner.graph(hid, sessions, dataset, None, read_only=True)
        if not graph.episode_events:
            raise BuildCallError(f"Graph has no events: {hid}")

    pilot_id, pilot_source = next((hid, source) for hid, source in work.sources.items() if hid != "conv-30")
    pilot_sessions = {fingerprint(render(s)) for s in pilot_source[0] if s["turns"]}
    single = [item for item in pending if item[0] in pilot_sessions]
    pending = [item for item in pending if item[0] not in pilot_sessions]
    print(f"Single-graph gate {pilot_id}: {len(single)} uncached sessions", flush=True)
    for key, session, dataset in single:
        print(f"Single-graph session {key[:12]}: {len(render(session))} characters", flush=True)
        work.runner.preprocess(session, dataset)
        completed += 1
        print(f"Sessions {completed}/{len(jobs)}", flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        assemble(pilot_id, pilot_source, pool)
    print(f"Single-graph gate passed: {pilot_id}, graph saved and raw dialogue verified", flush=True)

    sorted_items = sorted(pending, key=lambda item: len(render(item[1])))
    mid = len(sorted_items) // 2
    small = (sorted_items[-4:] + sorted_items[max(0, mid - 2):mid + 2]) if len(sorted_items) >= 12 else sorted_items
    sample = {item[0] for item in small}
    pending = [item for item in pending if item[0] not in sample]
    with ThreadPoolExecutor(max_workers=8) as pool:
        print(f"Small-batch gate: {len(small)} uncached sessions, up to 8 workers", flush=True)
        batch(pool, small)
    print("Small-batch gate passed; full session preprocessing may use 48 workers", flush=True)
    with ThreadPoolExecutor(max_workers=INFERENCE) as pool:
        for offset in range(0, len(pending), INFERENCE):
            batch(pool, pending[offset:offset + INFERENCE])
        for i, (hid, (sessions, dataset, path)) in enumerate(work.sources.items(), 1):
            assemble(hid, (sessions, dataset, path), pool)
            print(f"Graphs {i}/{len(work.sources)} {hid}", flush=True)
    work.frozen = work.inventory()
    snapshot = work.graph_hash()
    write_json(frozen_path, dict(graph_snapshots=snapshot, generations=dict(rebuilt=140, reused=1), graphs=work.frozen))
    print(f"Frozen 141 graphs: {snapshot}", flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "build", "sequence"))
    action = cli.parse_args(argv).action
    work = NewWorkload()
    if action == "preflight":
        print(f"Rebuild preflight: {len(session_jobs(work))} unique sessions, 140 new graphs, conv-30 unchanged")
        return 0
    work.root.mkdir(exist_ok=True)
    with lock(work.root / ".rebuild.lock"):
        build(work)
        if action == "sequence":
            from benchmarks.phase5_newgraphs_eval import evaluate

            return evaluate(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
