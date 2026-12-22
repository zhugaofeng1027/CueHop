"""Publish the canonical Stage 2 report from saved artifacts, without model calls."""

import argparse
import fcntl
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from benchmarks.mini import PACK, ROOT, records, write_json
from benchmarks.stage1_ledger import classify
from benchmarks.phase2_report import render as render_markdown


MODES = BASE, A, B, C = ("new_baseline", "v2a_time_anchor", "v2b_gated_rerank", "v2c_anti_overexplore")
B_REVISION = "pre_answer_margin_coverage_v2"


def read_summary(directory, n):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if summary["overall"]["n"] != n:
        raise ValueError(f"Incomplete summary in {directory}")
    return summary


def require_rows(directory, name, ids):
    path = directory / f"{name}.jsonl"
    rows = records(path)
    if rows.keys() != ids:
        raise ValueError(f"Incomplete or mismatched IDs in {path}: {len(rows)}/{len(ids)} rows")
    return rows


def avg(rows, key):
    values = [row.get(key) for row in rows]
    return mean(values) if values and None not in values else None


PHASES = {
    'pre_loop_any': ('rank', 'tag_sort_pre'),
    'rank': ('rank',),
    'tag_sort_pre': ('tag_sort_pre',),
    'tag_sort_tool': ('tag_sort_tool',),
    'any': ('rank', 'tag_sort_pre', 'tag_sort_tool'),
}


def outcome(base, scores, ids):
    ids = list(ids)
    pairs = [(base[i], scores[i]) for i in ids]
    before, after = sum(a for a, _ in pairs), sum(b for _, b in pairs)
    return dict(n=len(ids), baseline_correct=before, experiment_correct=after,
                fixed=pairs.count((0, 1)), regressed=pairs.count((1, 0)), net=after-before, ids=ids)


def rates(traces):
    classified = [classify(row) for row in traces.values()]
    result = {}
    for name, phases in PHASES.items():
        calls = [sum(len(row.get(phase, ())) for phase in phases) for row in classified]
        cases = sum(n > 0 for n in calls)
        result[name] = dict(cases=cases, n=len(calls), rate=cases/len(calls), calls=sum(calls))
    return result


def augment_b(summary, base, traces, meta):
    routes = Counter()
    skipped = dict.fromkeys(PHASES['pre_loop_any'], 0)
    for i, row in traces.items():
        decisions = [event for event in row['interventions'] if 'rank_route' in event]
        if len(decisions) != 1 or decisions[0].get('keyword_source') != BASE:
            raise ValueError(f'Invalid corrected B route for {i}')
        routes[decisions[0]['rank_route']] += 1
        for event in row['interventions']:
            if phase := event.get('skipped_rerank'):
                skipped[phase] += 1
        reused = row['phase_cost']['reused_new_baseline_prefix']
        measured, keywords = row['total_tokens'], reused['question_key']['total_tokens']
        expected = measured + keywords if None not in (measured, keywords) else None
        if (row['estimated_total_tokens'] != expected
                or any(v['n_llm_calls'] for phase, v in reused.items() if phase != 'question_key')):
            raise ValueError(f'Invalid keyword-only token accounting for {i}')
    actual = rates(traces)
    rows = traces.values()
    accounted = avg(rows, 'estimated_total_tokens')
    summary.update(revision=meta['revision'], gate=meta['gate'],
                   rerank=dict(baseline=rates(base), actual=actual, routes=dict(routes),
                               skipped_pre_loop_operations=skipped),
                   actual_rerank_rate=actual['pre_loop_any']['rate'],
                   avg_total_tokens=accounted, avg_estimated_total_tokens=accounted,
                   avg_measured_total_tokens=avg(rows, 'total_tokens'),
                   cost_scope='Measured live inference excludes frozen keyword extraction, batch graph loading, query encoding, and Judge. '
                              'Accounted calls and tokens add only saved keyword extraction; no historical prefix latency is available.')
    for key in ('accounted', 'reused_new_baseline_prefix'):
        phases = next(iter(rows))['phase_cost'][key]
        summary['phase_cost'][key] = {
            phase: {metric: avg((row['phase_cost'][key][phase] for row in rows), metric) for metric in metrics}
            for phase, metrics in phases.items()
        }


def stop_metrics(traces, baseline, scores, base_scores, abs_ids):
    stops = {}
    for i in sorted(traces):
        row = traces[i]
        events = [event for event in row['interventions'] if event.get('early_stop')]
        if len(events) > 1 or events and not 1 <= events[0]['round'] <= row['n_steps']:
            raise ValueError(f'Invalid C stop record for {i}')
        if events:
            stops[i] = events[0]
    n = len(stops)
    explored = sum(row['n_steps'] > 0 for row in traces.values())
    return dict(n=len(traces), early_stop_count=n, early_stop_rate=n/len(traces), explored_cases=explored,
                early_stop_rate_among_explored=n/explored if explored else None,
                average_stop_round=avg(stops.values(), 'round'),
                average_baseline_steps=avg(baseline.values(), 'n_steps'),
                average_experiment_steps=avg(traces.values(), 'n_steps'),
                by_reason=dict(Counter(event['reason'] for event in stops.values())),
                stopped_outcomes=outcome(base_scores, scores, stops),
                abstention_stopped_outcomes=outcome(base_scores, scores, (i for i in abs_ids if i in stops)))


def build_summaries(root):
    from benchmarks.mini_data import fingerprint

    pack = json.loads((root / 'pack.json').read_text(encoding='utf-8'))
    cases = pack['cases']
    ids = [c['id'] for c in cases]
    abs_ids = [c['id'] for c in cases if c['dataset'] == 'longmemeval' and c['id'].endswith('_abs')]
    if len(ids) != 191 or len(set(ids)) != 191 or len(abs_ids) != 7:
        raise ValueError('Expected the fixed 191-case pack with seven abstention IDs')
    summaries, scores, traces = {}, {}, {}
    meta = {mode: json.loads((root / mode / 'run.json').read_text(encoding='utf-8')) for mode in MODES}
    if meta[B].get('revision') != B_REVISION or meta[B].get('keyword_source') != BASE:
        raise ValueError('Expected the canonical corrected B run with frozen baseline keywords')
    pack_hash = fingerprint(pack)
    for mode in MODES:
        d, m = root / mode, meta[mode]
        if (m.get('pack_hash') != pack_hash or m.get('cases') != ids or not m.get('readonly_graphs')
                or m.get('max_steps') is not None or m.get('exp_mode') != ('baseline' if mode == BASE else mode)
                or any(m.get(k) != meta[BASE].get(k) for k in ('graph_snapshots', 'chat', 'rewrite', 'judge', 'embedding'))):
            raise ValueError(f'Invalid canonical manifest in {d}')
        summaries[mode] = read_summary(d, len(ids))
        if not (d / 'diff_vs_baseline.tsv').is_file():
            raise ValueError(f'Missing completion diff in {d}')
        preds = require_rows(d, 'predictions', set(ids))
        traces[mode] = require_rows(d, 'traces', set(ids))
        if any(preds[i] != {k: t[k] for k in ('id', 'prediction', 'support')} for i, t in traces[mode].items()):
            raise ValueError(f'Predictions and traces disagree in {d}')
        scores[mode] = {i: row['cuehop']['score'] for i, row in require_rows(d, 'scores', set(ids)).items()}
        if sum(scores[mode].values()) != summaries[mode]['overall']['experiment_correct']:
            raise ValueError(f'Scores and summary disagree in {d}')
        summaries[mode]['_abs'] = outcome(scores[BASE], scores[mode], abs_ids)
    augment_b(summaries[B], traces[BASE], traces[B], meta[B])
    summaries[C]['stop_metrics'] = stop_metrics(traces[C], traces[BASE], scores[C], scores[BASE], abs_ids)
    pilot = A + '_zero_step'
    summaries[pilot] = read_summary(root / pilot, 30)
    summaries[pilot]['_abs'] = outcome({}, {}, ())
    return summaries


def block_network(event, args):
    if event.startswith('socket.'):
        raise RuntimeError(f'Offline report cannot use networking: {event}')


def publish(root, wait=False):
    with (root / '.phase2.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        summaries = build_summaries(root)
        report = render_markdown(root, augmented_summaries=summaries)
        for mode, summary in summaries.items():
            path = root / mode / 'summary.json'
            if json.loads(path.read_text(encoding='utf-8')) != summary:
                write_json(path, summary)
        target = root / 'phase2_report.md'
        if not target.is_file() or target.read_text(encoding='utf-8') != report:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=root, delete=False) as stream:
                tmp = Path(stream.name)
                try:
                    stream.write(report)
                    stream.close()
                    tmp.replace(target)
                finally:
                    tmp.unlink(missing_ok=True)
        return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Augment canonical summaries and publish Markdown')
    parser.add_argument('--wait', action='store_true', help='Wait for the runner lock; never start inference')
    args = parser.parse_args()
    if args.wait and not args.write:
        parser.error('--wait requires --write')
    sys.addaudithook(block_network)
    root = ROOT / 'result' / PACK
    try:
        if args.write:
            print(publish(root, wait=args.wait))
        else:
            print(render_markdown(root, augmented_summaries=build_summaries(root)), end='')
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f'Phase 2 report not generated: {exc}\n')


if __name__ == '__main__':
    main()
