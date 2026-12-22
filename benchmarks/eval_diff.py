"""Compare saved CueHop inference runs on the mini-v1-191 workload, without judging.

Each experiment directory has scores.jsonl (the mini judge format; only the
CueHop arm is compared, not the RAG control),
predictions.jsonl (id, prediction, support), and traces.jsonl (id and flat
METRICS fields). Latency can be provided as latency_ms, latency_s, or
latency_sec; reports use milliseconds. Use null for an unavailable
measurement, not zero.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from benchmarks.mini_data import PACK, ROOT


METRICS = ("n_steps", "n_llm_calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms")
RACE_MODES = ("exp1_completeness", "exp2_anti_hub", "exp3_slot_verify", "exp4_constraint_pack")
COST_RUN = "exp0_baseline_cost"
EVIDENCE = {True: "hit", False: "miss", None: "unannotated"}
TRANSITIONS = tuple(f"{before}->{after}" for before in EVIDENCE.values() for after in EVIDENCE.values())
OUTCOMES = {
    (0, 0): "both_wrong", (0, 1): "fixed", (1, 0): "regressed", (1, 1): "both_correct",
}


def _index(rows, source):
    indexed = {}
    for line, row in rows:
        qid = row.get("id") if isinstance(row, dict) else None
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f"{source}:{line}: expected a nonempty string id")
        if qid in indexed:
            raise ValueError(f"{source}:{line}: duplicate ID {qid!r}")
        indexed[qid] = row
    return indexed


def _records(path, expected, *, subset=False):
    def rows(stream):
        for line, text in enumerate(stream, 1):
            if text.strip():
                try:
                    yield line, json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line}: {exc.msg}") from exc

    with path.open(encoding="utf-8") as stream:
        indexed = _index(rows(stream), path)
    missing = sorted(expected - indexed.keys()) if not subset else []
    unexpected = sorted(indexed.keys() - expected)
    if missing or unexpected:
        raise ValueError(f"{path}: ID mismatch (missing IDs: {missing}; unexpected IDs: {unexpected})")
    return indexed


def _scores(path, expected):
    scores = {}
    for qid, row in _records(path, expected).items():
        value = row.get("cuehop")
        if (not isinstance(value, dict) or value.get("score") not in (0, 1)
                or not isinstance(value.get("reason"), str) or "evidence_hit" not in value
                or (value["evidence_hit"] is not None and not isinstance(value["evidence_hit"], bool))):
            raise ValueError(f"{path}: invalid CueHop judge result for ID {qid!r}")
        scores[qid] = {**value, "score": int(value["score"])}
    return scores


def _predictions(path, expected):
    rows = _records(path, expected)
    for qid, row in rows.items():
        if not isinstance(row.get("prediction"), str) or "support" not in row:
            raise ValueError(f"{path}: invalid prediction for ID {qid!r}")
    return rows


def _traces(path, expected, *, subset=False):
    traces = {}
    for qid, row in _records(path, expected, subset=subset).items():
        metrics = {}
        for metric in METRICS:
            keys = (metric, "latency_s", "latency_sec") if metric == "latency_ms" else (metric,)
            key = next((key for key in keys if key in row), metric)
            if key not in row:
                raise ValueError(f"{path}: missing flat metric {metric!r} for ID {qid!r}")
            value = row[key]
            if value is not None:
                if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                        or (metric != "latency_ms" and int(value) != value)):
                    raise ValueError(f"{path}: invalid {key!r} for ID {qid!r}: {value!r}")
                if key in ("latency_s", "latency_sec"):
                    value *= 1000
                    if not math.isfinite(value):
                        raise ValueError(f"{path}: latency overflows milliseconds for ID {qid!r}")
            metrics[metric] = value
        traces[qid] = metrics
    return traces


def _outcomes(rows):
    n = len(rows)
    outcomes = Counter(row["outcome"] for row in rows)
    evidence = Counter(row["evidence_hit_transition"] for row in rows)
    before = outcomes["regressed"] + outcomes["both_correct"]
    after = outcomes["fixed"] + outcomes["both_correct"]
    return dict(n=n, baseline_correct=before, experiment_correct=after,
                baseline_accuracy=before / n, experiment_accuracy=after / n,
                **{key: outcomes[key] for key in OUTCOMES.values()}, net=after - before,
                evidence_hit_transitions={key: evidence[key] for key in TRANSITIONS})


def _average(values):
    return mean(values) if values else None


def _cost_summary(ids, experiment, baseline, baseline_path):
    def averages(traces):
        result = {}
        for metric in METRICS:
            values = [row[metric] for row in traces.values() if row[metric] is not None]
            result[metric] = dict(n=len(values), avg=_average(values))
        return dict(n=len(traces), metrics=result)

    # Trace coverage and measured coverage differ when an instrument reports null.
    common = [qid for qid in ids if qid in baseline and qid in experiment]
    paired = {}
    for metric in METRICS:
        pairs = [(baseline[qid][metric], experiment[qid][metric]) for qid in common
                 if baseline[qid][metric] is not None and experiment[qid][metric] is not None]
        before = _average([a for a, _ in pairs])
        after = _average([b for _, b in pairs])
        paired[metric] = dict(n=len(pairs), baseline_avg=before, experiment_avg=after,
                              delta=_average([b - a for a, b in pairs]))
    return dict(experiment=averages(experiment),
                baseline=dict(source=str(baseline_path) if baseline_path else None, **averages(baseline)),
                comparable=dict(n=len(common), ids=common, metrics=paired))


@contextmanager
def _atomic_text(path):
    # Replace rather than truncate: an existing output link must not modify another run.
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _write_tsv(path, rows):
    with _atomic_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def compare_run(cases, baseline: Path, output: Path, *, cost_baseline: Path | None = None):
    """Write summary.json and diff_vs_baseline.tsv into output; return the summary.

    Scores and experiment artifacts must match the supplied cases exactly. The
    optional cost_baseline is an instrumented rerun directory or trace file;
    only it may cover a strict subset of these IDs, and its scores are never used.
    Without that override, use the original baseline's traces if available.
    """
    baseline, output = baseline.resolve(), output.resolve()
    if output.is_relative_to(baseline):
        raise ValueError(f"Refusing to write reports inside the baseline: {output}")
    cases = _index(enumerate(cases, 1), "cases")
    if not cases:
        raise ValueError("No cases to compare")
    ids = cases.keys()
    before = _scores(baseline / "scores.jsonl", ids)
    after = _scores(output / "scores.jsonl", ids)
    predictions = _predictions(output / "predictions.jsonl", ids)
    baseline_predictions_path = next((baseline / name for name in ("predictions.jsonl", "cuehop.jsonl")
                                      if (baseline / name).exists()), None)
    baseline_predictions = _predictions(baseline_predictions_path, ids) if baseline_predictions_path else {}
    experiment_traces_path = output / "traces.jsonl"
    experiment_traces = _traces(experiment_traces_path, ids)

    baseline_traces_path = baseline / "traces.jsonl"
    if cost_baseline is not None:
        baseline_traces_path = (cost_baseline / "traces.jsonl" if cost_baseline.is_dir()
                                else cost_baseline).resolve()
    elif not baseline_traces_path.exists():
        baseline_traces_path = None
    if baseline_traces_path is not None and baseline_traces_path.samefile(experiment_traces_path):
        raise ValueError("Cost baseline and experiment must not use the same trace file")
    baseline_traces = (_traces(baseline_traces_path, ids, subset=cost_baseline is not None)
                       if baseline_traces_path is not None else {})

    rows, datasets = [], defaultdict(list)
    categories = defaultdict(lambda: defaultdict(list))
    for qid, case in cases.items():
        dataset, category = case["dataset"], case["category"]
        a, b = before[qid], after[qid]
        ea, eb = EVIDENCE[a["evidence_hit"]], EVIDENCE[b["evidence_hit"]]
        row = dict(id=qid, dataset=dataset, category=category,
                   outcome=OUTCOMES[a["score"], b["score"]], score_delta=b["score"] - a["score"],
                   evidence_hit_transition=f"{ea}->{eb}", question=case.get("question"),
                   reference=case.get("answer"), cue=case.get("cue"),
                   gold_evidence=json.dumps(case.get("evidence", []), ensure_ascii=False))
        for prefix, score, prediction, trace in (
            ("baseline", a, baseline_predictions.get(qid), baseline_traces.get(qid, {})),
            ("experiment", b, predictions[qid], experiment_traces[qid]),
        ):
            row.update({f"{prefix}_{key}": score[key] for key in ("score", "reason", "evidence_hit")})
            row[f"{prefix}_prediction"] = prediction["prediction"] if prediction else None
            row[f"{prefix}_support"] = json.dumps(prediction["support"], ensure_ascii=False) if prediction else None
            row.update({f"{prefix}_{metric}": trace.get(metric) for metric in METRICS})
        rows.append(row)
        datasets[dataset].append(row)
        categories[dataset][str(category)].append(row)

    summary = dict(overall=_outcomes(rows), by_dataset={key: _outcomes(group) for key, group in datasets.items()},
                   by_category={key: {cat: _outcomes(group) for cat, group in groups.items()}
                                for key, groups in categories.items()},
                   fixed_ids=[row["id"] for row in rows if row["outcome"] == "fixed"],
                   regressed_ids=[row["id"] for row in rows if row["outcome"] == "regressed"],
                   net_gain=sum(row["score_delta"] for row in rows),
                   cost=_cost_summary(ids, experiment_traces, baseline_traces, baseline_traces_path))
    _write_tsv(output / "diff_vs_baseline.tsv", rows)
    with _atomic_text(output / "summary.json") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    return summary


def _race_row(mode, summary):
    row = dict(mode=mode, **summary["overall"])
    for dataset, group in summary["by_dataset"].items():
        row[f"{dataset}_correct"] = group["experiment_correct"]
    evidence = row.pop("evidence_hit_transitions")
    row.update({f"evidence_{key}": value for key, value in evidence.items()})
    cost = summary["cost"]
    row["cost_baseline_source"] = cost["baseline"]["source"]
    for group in ("experiment", "baseline", "comparable"):
        row[f"cost_{group}_n"] = cost[group]["n"]
        for metric, measures in cost[group]["metrics"].items():
            row.update({f"{group}_{stat}_{metric}": value for stat, value in measures.items()})
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("modes", nargs="*", metavar="MODE",
                        help="four distinct experiment directory names (default: the four Stage 1 modes)")
    parser.add_argument("--pack-root", type=Path, default=ROOT / "result" / PACK,
                        help="directory containing pack.json and the saved runs")
    parser.add_argument("--baseline", type=Path, help="saved baseline directory (default: baseline in pack root)")
    parser.add_argument("--cost-baseline", type=Path,
                        help=f"instrumented baseline directory or traces JSONL (uses {COST_RUN} if available)")
    args = parser.parse_args(argv)
    root = args.pack_root.resolve()
    baseline = (args.baseline or root / "baseline").resolve()
    cost_baseline = args.cost_baseline
    if cost_baseline is None and (root / COST_RUN / "traces.jsonl").is_file():
        cost_baseline = root / COST_RUN
    try:
        if root.is_relative_to(baseline):
            raise ValueError(f"Refusing to write the race summary inside the baseline: {root}")
        cost_dir = None
        if cost_baseline is not None:
            cost_path = cost_baseline.resolve()
            cost_dir = cost_path if cost_path.is_dir() else cost_path.parent
        modes = args.modes or RACE_MODES
        if len(modes) != 4 or len(set(modes)) != 4 or any(
                Path(mode).name != mode or mode in (".", "..") for mode in modes):
            raise ValueError("Specify four distinct mode directory names under the pack root")
        paths = [(root / mode).resolve() for mode in modes]
        if len(set(paths)) != 4 or any(path.is_relative_to(baseline) or path == cost_dir for path in paths):
            raise ValueError("The four modes must be distinct runs, separate from the baselines")
        with (root / "pack.json").open(encoding="utf-8") as stream:
            pack = json.load(stream)
        cases = pack.get("cases", [])
        if (pack.get("pack") != PACK or Counter(c["dataset"] for c in cases) !=
                {"locomo": 51, "longmemeval": 80, "locomo-plus": 60}
                or any(c["dataset"] == "locomo" and c["category"] == 5 for c in cases)):
            raise ValueError(f"Expected the fixed 191-case {PACK} manifest in {root}")
        race = [_race_row(mode, compare_run(cases, baseline, path, cost_baseline=cost_baseline))
                for mode, path in zip(modes, paths)]
        _write_tsv(root / "race_summary.tsv", race)
        # Accuracy uses the frozen baseline; cost is the instrumented rerun on identical IDs.
        frozen = {"mode": "baseline", "experiment_correct": race[0]["baseline_correct"],
                  "n": race[0]["n"], "experiment_accuracy": race[0]["baseline_accuracy"]}
        scores = _scores(baseline / "scores.jsonl", {c["id"] for c in cases})
        for dataset in ("locomo", "longmemeval", "locomo-plus"):
            frozen[f"{dataset}_correct"] = sum(scores[c["id"]]["score"] for c in cases if c["dataset"] == dataset)
        for metric in ("n_steps", "total_tokens", "latency_ms"):
            frozen[f"experiment_avg_{metric}"] = race[0][f"baseline_avg_{metric}"]
        cols = ("mode", "experiment_correct", "n", "experiment_accuracy", "locomo_correct",
                "longmemeval_correct", "locomo-plus_correct", "fixed", "regressed", "net",
                "experiment_avg_n_steps", "experiment_avg_total_tokens", "experiment_avg_latency_ms")
        _write_tsv(root / "race_overview.tsv", [{col: row.get(col) for col in cols} for row in [frozen, *race]])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(root / "race_summary.tsv")


if __name__ == "__main__":
    main()
