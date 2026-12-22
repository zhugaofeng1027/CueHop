"""Evaluate v5A against fresh controls on the same frozen rebuilt graphs."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmarks import phase5
from benchmarks.mini import write_json
from benchmarks.mini_data import fingerprint
from benchmarks.stage4_judge import JudgeCache, checked


def _judge_cache(work, namespace, *, resume):
    source = work.archive / "stage4_judge.sqlite3"
    dest = work.root / source.name
    if dest.resolve() != dest or (dest.exists() and dest.samefile(source)):
        raise ValueError(f"Refusing a redirected Judge cache: {dest}")
    if not dest.is_file():
        if resume:
            raise ValueError(f"Cannot resume without the original local Judge cache: {dest}")
        # The builder holds the rebuild lock. SQLite backup takes a consistent
        # snapshot without writing to the shared database or replacing a retry's cache.
        with NamedTemporaryFile(dir=work.root, prefix=".judge-backup-", delete=False) as stream:
            tmp = Path(stream.name)
        try:
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
                with closing(sqlite3.connect(tmp)) as dst:
                    src.backup(dst)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return JudgeCache(work.root, namespace)


def evaluate(work):
    """Run or resume the isolated evaluation after the builder freezes the inventory."""
    from agent.stage5 import BGEEventRanker

    graph_hash = work.graph_hash()
    code = phase5.code_fingerprint(("benchmarks/phase5_newgraphs.py", "benchmarks/phase5_newgraphs_eval.py"))
    pack, cases, namespace, archived_traces, archived_scores = phase5.historical(work.archive)
    if pack != work.pack or cases != work.cases or work.old["rag"].keys() != cases.keys():
        raise ValueError("Rebuilt evaluation must use the archived pack and frozen RAG reference")
    selected = phase5.selection(cases, archived_traces, archived_scores)
    provenance = {
        arm: {"run": str(path), "graph_snapshots": json.loads(path.read_text())["graph_snapshots"]}
        for arm in phase5.HISTORICAL
        for path in (work.archive / arm / "run.json",)
    }
    spec = dict(pack_hash=work.meta["pack_hash"], selection=selected, selection_provenance=provenance,
                comparison="same_graph_fresh_controls", graph_snapshots=graph_hash, code_sha256=code,
                judge_namespace=namespace, frozen_rag_sha256=fingerprint(work.old["rag"]))
    manifest = work.root / "evaluation.json"
    summary_path, report_path = (work.root / name for name in ("v5a_summary.json", "v5a_report.md"))
    for path in (manifest, summary_path, report_path):
        if path.resolve() != path:
            raise ValueError(f"Refusing a redirected evaluation artifact: {path}")
    resume = manifest.exists()
    if resume and json.loads(manifest.read_text()) != spec:
        raise ValueError("Cannot resume rebuilt evaluation: manifest differs")
    if not resume and any((work.root / arm).exists() for arm in (
            *phase5.HISTORICAL, *phase5.ARMS, "v5a_abs_smoke", "v5a_base")):
        raise ValueError("Cannot resume rebuilt evaluation: arm output exists without an evaluation manifest")

    cache = _judge_cache(work, namespace, resume=resume)
    for qid, row in work.old["rag"].items():
        value = cache.get(qid, row["prediction"])
        if value is None:
            raise ValueError(f"Missing canonical Stage 4 Judge grade for frozen RAG: {qid}")
        checked(value)
    if not resume:
        write_json(manifest, spec)

    state = dict(**spec, status="preflight", winner=None,
                 inference_workers=phase5.INFERENCE, judge_workers=phase5.JUDGE,
                 smoke1=dict.fromkeys((*phase5.HISTORICAL, *phase5.ARMS)), smoke2=None,
                 full=dict.fromkeys((*phase5.HISTORICAL, "v5a_base")), splits={}, flips=None, gates={},
                 regressions_fixed_definition="Correct on the fixed nine-question archival regression shortlist; "
                                              "not a change relative to a fresh control.")

    def publish():
        write_json(summary_path, state)
        report = phase5.render(state).replace("历史退步修复", "历史退步清单内答对")
        notes = ["## 对照与选集来源", "",
                 f"三组对照与 v5A 使用同一份冻结底图：`{graph_hash}`。",
                 "历史结果仅用于冻结 42 题、7 题和退步清单；门槛比较与全量翻转使用新跑分数。",
                 "`regressions_fixed` 指在固定的 9 道历史退步题中答对的题数，不代表相对新对照的改善。",
                 "RAG 预测及其标准 Judge 评分保持不变。", ""]
        notes.extend(f"- `{arm}`：`{row['run']}`（历史底图 `{row['graph_snapshots']}`）"
                     for arm, row in provenance.items())
        report_path.write_text(report + "\n" + "\n".join(notes) + "\n", encoding="utf-8")

    try:
        # Loading offline checks the model and tokenizer configs before any control inference.
        ranker = BGEEventRanker(phase5.MODEL_DIR)
        ids = list(cases)
        fresh_scores = {}
        for arm in phase5.HISTORICAL:
            state.update(status="running", reason=f"正在执行同底图对照 {arm}")
            publish()
            traces, scores = phase5.live(work, cache, arm, ids, event_mode=arm, ranker=None,
                                         guard=False, graph_hash=graph_hash, code=code, control=arm)
            full = phase5.summarize(traces, scores, ids, cat1=selected["cat1"], regressions=selected["regressions"])
            if (traces.keys() != cases.keys() or scores.keys() != cases.keys()
                    or full["traced"] != len(ids) or full["scored"] != len(ids)):
                raise ValueError(f"Incomplete same-graph control: {arm}")
            write_json(work.root / arm / "summary.json", full)
            state["full"][arm] = full
            state["smoke1"][arm] = phase5.summarize(traces, scores, selected["smoke1"], cat1=selected["cat1"],
                                                    regressions=selected["regressions"])
            state["splits"][arm] = phase5.splits(cases, scores)
            fresh_scores[arm] = scores

        if work.graph_hash() != graph_hash:
            raise ValueError("Frozen graph inventory changed before the v5A sequence")
        return phase5.sequence(work, cache, selected, fresh_scores, state, publish, ranker, code=code)
    except (Exception, SystemExit) as exc:
        state.update(status="interrupted", reason=str(exc))
        raise
    finally:
        publish()
