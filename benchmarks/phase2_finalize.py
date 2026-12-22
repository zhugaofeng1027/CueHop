"""Offline summary repair and publication for the canonical Stage 2 runs."""

import argparse
import json
from collections import Counter
from statistics import mean

from benchmarks.mini import PACK, ROOT, records, write_json
from benchmarks.phase2_report import MODES, render
from benchmarks.stage1_ledger import classify

BASE, A, B, C = MODES
ROOT = ROOT / 'result' / PACK


def avg(rows, key):
    values = [row.get(key) for row in rows]
    return mean(values) if values and None not in values else None


def load(root, mode, ids):
    directory = root / mode
    summary = json.loads((directory / 'summary.json').read_text())
    traces, scores, predictions = (records(directory / f'{name}.jsonl')
                                   for name in ('traces', 'scores', 'predictions'))
    if (summary['overall']['n'] != len(ids) or not (directory / 'diff_vs_baseline.tsv').is_file()
            or any(rows.keys() != set(ids) for rows in (traces, scores, predictions))):
        raise ValueError(f'Incomplete canonical run: {directory}')
    for i in ids:
        if traces[i]['prediction'] != predictions[i]['prediction']:
            raise ValueError(f'Trace/prediction mismatch: {directory} / {i}')
    scores = {i: scores[i]['cuehop']['score'] for i in ids}
    if sum(scores.values()) != summary['overall']['experiment_correct']:
        raise ValueError(f'Score/summary mismatch: {directory}')
    return summary, traces, scores


def outcomes(before, after, ids):
    pairs = [(before[i], after[i]) for i in ids]
    fixed, regressed = pairs.count((0, 1)), pairs.count((1, 0))
    return dict(ids=ids, n=len(ids), baseline_correct=sum(a for a, _ in pairs),
                experiment_correct=sum(b for _, b in pairs), fixed=fixed,
                regressed=regressed, net=fixed-regressed)


def rerank_rates(rows):
    buckets = ('rank', 'tag_sort_pre', 'tag_sort_tool')
    calls = [classify(row) for row in rows]
    rates = {}
    for key, phases in [('pre_loop_any', buckets[:2]), ('any', buckets), *((b, (b,)) for b in buckets)]:
        counts = [sum(len(call.get(p, [])) for p in phases) for call in calls]
        used = sum(n > 0 for n in counts)
        rates[key] = dict(cases=used, n=len(counts), rate=used/len(counts), calls=sum(counts))
    return rates


def augment(root, modes):
    cases = json.loads((root / 'pack.json').read_text())['cases']
    ids = [c['id'] for c in cases]
    abs_ids = [c['id'] for c in cases if c['dataset'] == 'longmemeval' and c['id'].endswith('_abs')]
    if len(ids) != 191 or len(set(ids)) != 191 or len(abs_ids) != 7:
        raise ValueError('Unexpected fixed pack')
    _, base_traces, base_scores = load(root, BASE, ids)
    updates = {}
    for mode in modes:
        summary, traces, scores = load(root, mode, ids)
        summary['_abs'] = outcomes(base_scores, scores, abs_ids)
        interventions = [event for i in ids for event in traces[i]['interventions']]
        if mode == B:
            meta = json.loads((root / B / 'run.json').read_text())
            if meta.get('revision') != 'pre_answer_margin_coverage_v2' or meta.get('keyword_source') != BASE:
                raise ValueError('Not the corrected keyword-frozen B run')
            routes = Counter(e['rank_route'] for e in interventions if e.get('keyword_source') == BASE)
            if sum(routes.values()) != len(ids):
                raise ValueError('Missing B route decisions')
            actual = rerank_rates(traces.values())
            accounted = avg(traces.values(), 'estimated_total_tokens')
            if accounted is None:
                raise ValueError('Missing B accounted token usage; refusing measured-token substitution')
            summary.update(revision=meta['revision'], gate=meta['gate'], avg_total_tokens=accounted,
                           avg_estimated_total_tokens=accounted, avg_measured_total_tokens=avg(traces.values(), 'total_tokens'),
                           cost_scope='Latency excludes frozen keyword extraction; accounted tokens restore its historical usage.',
                           actual_rerank_rate=actual['pre_loop_any']['rate'], rerank=dict(
                               actual=actual, baseline=rerank_rates(base_traces.values()), routes=dict(routes),
                               skipped_pre_loop_operations={p: sum(e.get('skipped_rerank') == p for e in interventions)
                                                            for p in ('rank', 'tag_sort_pre')}))
        if mode == C:
            stops = {i: e for i in ids for e in traces[i]['interventions'] if e.get('early_stop')}
            explored = sum(traces[i]['n_steps'] > 0 for i in ids)
            summary['stop_metrics'] = dict(
                n=len(ids), early_stop_count=len(stops), early_stop_rate=len(stops)/len(ids), explored_cases=explored,
                early_stop_rate_among_explored=len(stops)/explored if explored else None,
                average_stop_round=avg(stops.values(), 'round'), by_reason=dict(Counter(e['reason'] for e in stops.values())),
                average_baseline_steps=avg(base_traces.values(), 'n_steps'), average_experiment_steps=avg(traces.values(), 'n_steps'),
                stopped_outcomes=outcomes(base_scores, scores, list(stops)),
                abstention_stopped_outcomes=outcomes(base_scores, scores, [i for i in abs_ids if i in stops]))
            high = [i for i in ids if 80_000 <= (base_traces[i].get('total_tokens') or 0) <= 180_000
                    and base_traces[i]['n_steps'] >= 2]
            summary['high_cost'] = dict(**outcomes(base_scores, scores, high),
                baseline_avg_tokens=avg((base_traces[i] for i in high), 'total_tokens'),
                experiment_avg_accounted_tokens=avg((traces[i] for i in high), 'estimated_total_tokens'),
                early_stop_count=sum(i in stops for i in high))
        updates[mode] = summary
    for mode, summary in updates.items():
        write_json(root / mode / 'summary.json', summary)
        assert json.loads((root / mode / 'summary.json').read_text()) == summary
        print(f'Verified augmented {mode}: {summary["overall"]["n"]} cases')
    return updates


def publish(root):
    summaries = augment(root, (A, B, C))
    b, c = summaries[B], summaries[C]
    high, stop = c['high_cost'], c['stop_metrics']
    a_gate = json.loads((root / (A + '_zero_step') / 'summary.json').read_text())['gate_passed']
    details = [
        '## 方法、执行顺序与判据', '',
        '- 固定 191 题、只读图快照和原成对 Judge。各臂独立与 `new_baseline` 比较。',
        f'- A 对冻结首轮证据及后续工具结果补时间锚点。零步两个时间子集均须严格提升：{"通过" if a_gate else "未通过"}。',
        '- B 冻结关键词，封闭题在余弦间隔 ≥ 0.05 且非停用词覆盖率 ≥ 2/3 时用本地首答前排序；不改变工具循环重排。',
        '- C 从冻结首轮请求重放，去重压缩证据，连续两批满足停滞或保守缺失条件时提前停止。',
        '- 原定 A 零步 → A 全量 → B → C；实际 A 零步（初版和修订版）→ A 全量 → B 初版 → C → 修正 B。'
        '初版 B 已归档；原补跑启动器因缺少 `refresh-summary` 退出，修正 B 随后单独启动，未重跑 C。', '',
        '**延迟：** A/C 仅测冻结首轮请求后的重放，不含冻结检索前缀；B 测冻结关键词后的实时检索、重排和答题，不含关键词抽取。'
        '各臂均不含批量图加载、查询编码和 Judge；不可据此计算端到端加速。',
        f'**B Token/题：** 实测 {b["avg_measured_total_tokens"]:,.0f}；计入历史关键词抽取 {b["avg_total_tokens"]:,.0f}（主表口径）。', '',
        '## B 实际 LLM 重排', '', '比例按至少记录一次对应调用的题计算，不是路由比例。', '',
        '| 阶段 | 基线题数 · 比例 · 调用数 | B 题数 · 比例 · 调用数 |', '|---|---:|---:|',
    ]
    for key in ('pre_loop_any', 'rank', 'tag_sort_pre', 'tag_sort_tool', 'any'):
        cells = [f'{r["cases"]}/{r["n"]} · {r["rate"]:.1%} · {r["calls"]}'
                 for r in (b['rerank'][arm][key] for arm in ('baseline', 'actual'))]
        details.append(f'| `{key}` | ' + ' | '.join(cells) + ' |')
    for key in ('routes', 'skipped_pre_loop_operations'):
        details.append(f'\n- `{key}`：' + '、'.join(f'`{k}` {v}' for k, v in sorted(b['rerank'][key].items())))
    details += ['', '## C 成本与提前停止', '',
        f'- 高消耗子集（基线 80k–180k Token 且至少两步，{high["n"]} 题）：平均 '
        f'{high["baseline_avg_tokens"]:,.0f} → {high["experiment_avg_accounted_tokens"]:,.0f} Token/题（加回冻结前缀），'
        f'得分 {high["baseline_correct"]} → {high["experiment_correct"]}，退步 {high["regressed"]} 题，提前停止 {high["early_stop_count"]} 题。',
        f'- 提前停止 {stop["early_stop_count"]}/{stop["n"]}（{stop["early_stop_rate"]:.1%}）；'
        f'有探索的题中 {stop["early_stop_count"]}/{stop["explored_cases"]}；'
        f'平均停止轮次 {stop["average_stop_round"]}；原因：{stop["by_reason"]}。',
        f'- 提前停止的官方缺失题 {stop["abstention_stopped_outcomes"]["n"]} 道。',
    ]
    path = root / 'phase2_report.md'
    path.write_text(render(root) + '\n' + '\n'.join(details) + '\n', encoding='utf-8')
    print(path)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--completed-ac', action='store_true', help='Repair A and C only; do not inspect B or publish')
    args = cli.parse_args()
    if args.completed_ac:
        augment(ROOT, (A, C))
    else:
        publish(ROOT)
