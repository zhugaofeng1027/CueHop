"""Build the Stage 4 handoff from saved artifacts; never run inference or Judge."""

import argparse
import json
import math
import random
from collections import defaultdict
from os import fstat
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmarks.mini_data import PACK, ROOT, SPLITS
from benchmarks.phase3_report import table
from benchmarks.stage1_ledger import classify


MODES = BASE, AB, R1, R2, R12 = (
    'new_baseline', 'v3_ab', 'v4_route1', 'v4_route2', 'v4_route12',
)
BUCKETS = ('question_key', 'rank', 'tag_sort_pre', 'answer_round_1',
           'answer_round_later', 'tag_sort_tool')
TOKENS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
METRICS = ('n_steps', 'n_llm_calls', *TOKENS, 'latency_sec')
FILES = ('predictions', 'scores', 'traces')


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        if default is not None:
            return default
        raise


def records(path, expected, extract, notes):
    rows = {}
    try:
        stream = path.open('rb')
    except FileNotFoundError:
        notes.append(f'{path.name} 缺失')
        return rows
    with stream:
        # Bound the read to this file's size at open; a live append can be partial.
        remaining = fstat(stream.fileno()).st_size
        while remaining and (line := stream.readline(remaining)):
            remaining -= len(line)
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                if not line.endswith(b'\n'):
                    notes.append(f'{path.name} 末行未写完，已忽略')
                    break
                raise
            qid = row['id']
            if qid not in expected or qid in rows:
                raise ValueError(f'{path}: unexpected or duplicate ID {qid}')
            rows[qid] = extract(row)
    return rows


def measured(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def sum_known(values):
    values = list(values)
    return sum(values) if None not in values else None


def trace_data(row):
    calls = row['calls']
    labels = {i: key for key, indices in classify(row).items() for i in indices}
    grouped = defaultdict(list)
    for i, call in enumerate(calls):
        grouped[call.get('mechanical_kind') or labels[i]].append(call)
    ledger = {}
    for key, entries in grouped.items():
        usage = {k: sum_known(measured((c.get('usage') or {}).get(k)) for c in entries)
                 for k in TOKENS[:2]}
        ledger[key] = dict(n_llm_calls=len(entries), **usage, total_tokens=sum_known(usage.values()))
    metrics = {k: measured(row.get(k)) for k in METRICS}
    metrics['n_llm_calls'] = len(calls)
    for key in TOKENS:
        metrics[key] = sum_known(bucket[key] for bucket in ledger.values())
    return dict(prediction=row.get('prediction'), metrics=metrics, ledger=ledger,
                checks=[e for e in row.get('interventions', []) if e.get('kind') == 'v4_index_check'])


def score_data(row):
    grade = row['cuehop']
    if type(grade['score']) is not int or grade['score'] not in (0, 1):
        raise ValueError(f"{row['id']}: expected a binary Judge score")
    return grade


def load_run(root, name, ids, historical, namespace):
    directory = root / name
    notes = []
    expected = set(ids)
    pred, scores, traces = (records(directory / f'{file}.jsonl', expected, extract, notes)
                            for file, extract in zip(FILES, (lambda row: row['prediction'],
                                                            score_data, trace_data)))
    for qid in pred.keys() & traces.keys():
        if pred[qid] != traces[qid]['prediction']:
            raise ValueError(f'{directory}: prediction differs from trace for {qid}')
    common = pred.keys() & scores.keys()
    original = {i: scores[i]['score'] for i in common} if name in (BASE, AB) else {}
    if name in (BASE, AB):
        canonical = {}
        for i in common & historical.keys():
            entry = historical[i]
            if entry['original'] != original[i] or entry['canonical'] not in (0, 1):
                raise ValueError(f'{directory}: invalid prewarm labels for {i}')
            canonical[i] = entry['canonical']
        if common - canonical.keys():
            notes.append('预热历史映射不全，未用历史原分填补统一口径')
    else:
        saved_namespace = read_json(directory / 'run.json', {}).get('judge_namespace')
        if namespace and saved_namespace and saved_namespace != namespace:
            notes.append('Judge 命名空间与预热不一致，统一口径分数不计入')
            canonical = {}
        else:
            canonical = {i: scores[i]['score'] for i in common}
            if common and not (namespace and saved_namespace):
                notes.append('无法核对 Judge 命名空间；展示路线保存的缓存 Judge 分数')
    missing = {file: sorted(expected - rows.keys()) for file, rows in
               zip((*FILES, 'canonical'), (pred, scores, traces, canonical))}
    return dict(ids=ids, predictions=pred, scores=scores, traces=traces, original=original,
                canonical=canonical, missing=missing, notes=notes)


def result(scores, ids, expected=None):
    available = [scores[i] for i in ids if i in scores]
    n = len(available)
    return dict(expected=len(ids) if expected is None else expected, n=n, correct=sum(available) if n else None,
                accuracy=sum(available) / n if n else None)


def costs(run, ids):
    traces = run['traces']
    rows = [traces[i]['metrics'] for i in ids if i in traces]
    totals = {k: sum_known(r[k] for r in rows) if rows else None for k in METRICS}
    return dict(n=len(rows), expected=len(ids), totals=totals,
                per_case={k: v / len(rows) if v is not None else None for k, v in totals.items()})


def compare(before, after, ids):
    a, b = before['canonical'], after['canonical']
    scored = [i for i in ids if i in a and i in b]
    fixed = [i for i in scored if a[i] < b[i]]
    regressed = [i for i in scored if a[i] > b[i]]
    traced = [i for i in ids if i in before['traces'] and i in after['traces']]
    old, new = costs(before, traced), costs(after, traced)
    return dict(expected=len(ids), n=len(scored), before=result(a, scored, len(ids)),
                after=result(b, scored, len(ids)),
                fixed=len(fixed) if scored else None, regressed=len(regressed) if scored else None,
                net=len(fixed) - len(regressed) if scored else None, fixed_ids=fixed, regressed_ids=regressed,
                cost_n=len(traced), cost_before=old, cost_after=new,
                delta_rate={k: new['totals'][k] / v - 1 if v and new['totals'][k] is not None else None
                            for k, v in old['totals'].items()})


def ledger(run):
    rows = [trace['ledger'] for trace in run['traces'].values()]
    keys = sorted({key for row in rows for key in row} - set(BUCKETS))
    metrics = ('n_llm_calls', *TOKENS)
    totals = {key: {m: sum_known(row.get(key, {}).get(m, 0) for row in rows) if rows else None
                    for m in metrics} for key in (*BUCKETS, *keys)}
    return dict(n=len(rows), expected=len(run['ids']), buckets={k: totals[k] for k in BUCKETS},
                residual={k: totals[k] for k in keys})


def answer(run, qid):
    return dict(prediction=run['predictions'].get(qid), original=run['original'].get(qid),
                canonical=run['canonical'].get(qid), saved_reason=run['scores'].get(qid, {}).get('reason'))


def audit(run, reference, cases):
    rows = []
    counts = dict(checks=0, triggered=0, normal_trigger=0, abstention_trigger=0,
                  triggered_correct=0, suspected_false_kill=0, pending_trigger=0, invalid_checks=0)
    for qid in run['ids']:
        checks = run['traces'].get(qid, {}).get('checks', [])
        if not checks:
            continue
        before, after = reference['canonical'].get(qid), run['canonical'].get(qid)
        counts['checks'] += len(checks)
        counts['invalid_checks'] += sum(type(e.get('triggered')) is not bool or
                                        not isinstance(e.get('targets'), dict) or
                                        any(type(n) is not int or n < 0 for n in e['targets'].values())
                                        for e in checks)
        triggered = any(e.get('triggered') is True for e in checks)
        category = 'not_triggered'
        if triggered:
            counts['triggered'] += 1
            is_abs = qid.endswith('_abs')
            counts['abstention_trigger' if is_abs else 'normal_trigger'] += 1
            if before == 1 and after == 0 and not is_abs:
                category = 'suspected_false_kill'
            elif after == 1:
                category = 'triggered_correct'
            else:
                category = 'pending_trigger'
            counts[category] += 1
        rows.append(dict(id=qid, question=cases[qid]['question'], dataset=cases[qid]['dataset'],
                         category=cases[qid]['category'], abstention=qid.endswith('_abs'),
                         classification=category, checks=checks, v3_ab=answer(reference, qid),
                         current=answer(run, qid)))
    return dict(traced=len(run['traces']), expected=len(run['ids']), checked_questions=len(rows),
                **counts, rows=rows)


def summarize(root):
    pack = read_json(root / 'pack.json')
    cases = {c['id']: c for c in pack['cases']}
    if len(cases) != len(pack['cases']):
        raise ValueError('Duplicate ID in pack.json')
    ids = list(cases)
    groups = {key: [i for i in ids if cases[i]['dataset'] == key] for key in SPLITS}
    groups['abs'] = [i for i in groups['longmemeval'] if i.endswith('_abs')]
    groups['multihop'] = [i for i, c in cases.items()
                         if (c['dataset'] == 'locomo' and str(c['category']) == '1') or
                         (c['dataset'] == 'longmemeval' and c['category'] == 'multi-session')]
    types = defaultdict(list)
    for i, case in cases.items():
        types[case['dataset'], str(case['category'])].append(i)
    cache = read_json(root / 'stage4_judge_prewarm.json', {})
    history = cache.get('historical', {})
    runs = {m: load_run(root, m, ids, history.get(m, {}), cache.get('namespace')) for m in MODES}
    plus = groups['locomo-plus']
    smoke_ids = {
        R1: plus + random.Random(191).sample([i for i in ids if i not in plus], 20),
        R2: [i for i in ids if i in groups['abs'] or i in groups['multihop']],
    }

    def overview(run):
        selected = run['ids']
        return dict(expected=len(selected), status='complete' if not any(run['missing'].values()) else
                    'partial' if any(run[k] for k in FILES) else 'missing',
                    original=result(run['original'], selected) if run is runs[BASE] or run is runs[AB] else None,
                    canonical=result(run['canonical'], selected), costs=costs(run, selected),
                    groups={k: result(run['canonical'], [i for i in selected if i in group])
                            for k, group in groups.items()},
                    vs_baseline=compare(runs[BASE], run, selected), vs_v3_ab=compare(runs[AB], run, selected),
                    missing=run['missing'], notes=run['notes'])

    smoke = dict(route1b=dict(status='not_run', reason='Hugging Face 不通（任务说明）'))
    route2_audits = {}
    for label, mode in (('route1a', R1), ('route2', R2)):
        name = f'{mode}_smoke'
        selected = smoke_ids[mode]
        run = load_run(root, name, selected, {}, cache.get('namespace'))
        references = {m: {k: result(runs[m]['canonical'], [i for i in selected if i in group])
                          for k, group in {'overall': selected, **groups}.items()} for m in (BASE, AB)}
        smoke[label] = dict(mode=name, **overview(run), ledger=ledger(run), references=references)
        if mode == R2:
            route2_audits[name] = audit(run, runs[AB], cases)
    route2_audits.update({m: audit(runs[m], runs[AB], cases) for m in (R2, R12)})

    def case_row(i, modes):
        return dict(id=i, question=cases[i]['question'], dataset=cases[i]['dataset'],
                    category=cases[i]['category'], reference=cases[i]['answer'],
                    arms={m: answer(runs[m], i) for m in modes})

    main = {m: overview(run) for m, run in runs.items()}
    flips = {m: {direction: [case_row(i, (AB, m) if m != AB else (AB,))
                             for i in main[m]['vs_v3_ab'][f'{direction}_ids']]
                 for direction in ('fixed', 'regressed')} for m in MODES}
    return dict(pack=pack.get('pack', PACK), questions=len(ids),
                judge_cache=dict(available=bool(cache), namespace=cache.get('namespace'),
                                 keys=cache.get('keys'), conflicts=cache.get('conflicts')),
                smoke=smoke, main=main,
                categories=[dict(dataset=d, category=k, scores={m: result(r['canonical'], subset)
                                 for m, r in runs.items()}) for (d, k), subset in sorted(types.items())],
                ledger={m: ledger(run) for m, run in runs.items()},
                abstention=[case_row(i, MODES) for i in groups['abs']],
                route2_audit=route2_audits, flips_vs_v3_ab=flips)


def render(s):
    def score(r):
        if r is None:
            return '不适用'
        if not r['expected']:
            return '不在选集'
        if not r['n']:
            return f"缺失（0/{r['expected']} 已评分）"
        partial = f"（已评分 {r['n']}/{r['expected']}）" if r['n'] < r['expected'] else ''
        return f"{r['correct']}/{r['n']}{partial}"

    def pct(value, signed=False):
        return '—' if value is None else format(value, '+.2%' if signed else '.2%')

    def flips(c):
        if not c['n']:
            return f"缺失（0/{c['expected']} 配对）"
        return f"{c['fixed']} / {c['regressed']} / {c['net']:+d}（{c['n']}/{c['expected']} 配对）"

    def number(v):
        return '—' if v is None else f'{v:,}' if isinstance(v, int) else f'{v:,.2f}'

    def deltas(c):
        return [*(pct(c['delta_rate'][k], True) for k in (*TOKENS, 'latency_sec')),
                f"{c['cost_n']}/{c['expected']}"]

    def progress(row):
        return ' / '.join(f"{row['expected'] - len(row['missing'][k])}/{row['expected']}" for k in FILES)

    def notes(row):
        return '；'.join(row['notes']) or '—'

    def answer_cell(a):
        if a['prediction'] is None:
            return '缺失'
        return f"统一 {number(a['canonical'])} / 原 {number(a['original'])}：{a['prediction']}"

    def ledger_table(ledgers):
        table(lines, ['臂', 'Trace', '桶', '调用', '输入 Token', '输出 Token', '总 Token'],
              [(m, f"{row['n']}/{row['expected']}", key, *(number(v[k]) for k in ('n_llm_calls', *TOKENS)))
               for m, row in ledgers.items() for key, v in
               [*row['buckets'].items(), *((f'账外：{k}', v) for k, v in row['residual'].items())]])

    cache = s['judge_cache']
    lines = [f"# 阶段 4 回传：{s['pack']}（{s['questions']} 题）", '',
             '只读取现有产物，不调用 API。历史原分来自保存的 Judge；历史统一分取预热 canonical，'
             '路线统一分取该路线保存的缓存 Judge scores；不以历史原分补缺。',
             f"预热：{'可用' if cache['available'] else '缺失'}；键数 {number(cache['keys'])}；"
             f"冲突数 {number(len(cache['conflicts']) if cache['conflicts'] is not None else None)}。", '',
             '部分结果仅代表已覆盖题目。翻转只配对两臂都有统一分的题；成本 Δ% 只配对两臂都有 trace 的同题。'
             'Token 为推理调用实测，秒为 trace 延迟（不含 Judge），不是同批墙钟加速。', '',
             '## 冒烟对比', '', f"路线 1B：未跑，{s['smoke']['route1b']['reason']}。"]
    delta_headers = ['输入 Token Δ%', '输出 Token Δ%', '总 Token Δ%', '秒 Δ%', '成本配对']
    smokes = {m: s['smoke'][k] for m, k in (('1A', 'route1a'), ('路线 2', 'route2'))}
    table(lines, ['冒烟', '预测/评分/Trace', '统一分', 'LoCoMo-Plus', 'abs', '多跳组', '参照', '参照同选集分',
                  '参照→本臂（已配对）',
                  'Fixed / Regressed / Net', *delta_headers, '备注'],
          [(m, progress(row), score(row['canonical']), score(row['groups']['locomo-plus']),
            score(row['groups']['abs']), score(row['groups']['multihop']), reference,
            score(row['references'][reference]['overall']),
            f"{score(c['before'])} → {score(c['after'])}",
            flips(c), *deltas(c), notes(row))
           for m, row in smokes.items() for reference, c in
           [(BASE, row['vs_baseline']), (AB, row['vs_v3_ab'])]])
    lines.extend(['', '## 五行主表', '', f'整包五臂；翻转和 Δ% 均相对 `{BASE}`。步数和调用为本臂已记录 trace 的题均。'])
    table(lines, ['臂', '预测/评分/Trace', '历史原分', '统一分 / 正确数', 'Acc', *SPLITS, 'abs',
                  'Fixed / Regressed / Net', '步/题', '调用/题', *delta_headers, '备注'],
          [(m, progress(row), score(row['original']), score(row['canonical']), pct(row['canonical']['accuracy']),
            *(score(row['groups'][k]) for k in (*SPLITS, 'abs')), flips(row['vs_baseline']),
            *(number(row['costs']['per_case'][k]) for k in METRICS[:2]), *deltas(row['vs_baseline']), notes(row))
           for m, row in s['main'].items()])
    lines.extend(['', '## 分题型'])
    table(lines, ['集合', '题型', *MODES], [(r['dataset'], r['category'], *(score(r['scores'][m]) for m in MODES))
                                          for r in s['categories']])
    lines.extend(['', '## 6 桶账', '', '实测总量；`mechanical_kind` 优先于旧提示分类。账外项若出现则单列，不丢弃。'])
    ledger_table({**s['ledger'], **{row['mode']: row['ledger'] for row in smokes.values()}})
    lines.extend(['', '## abs 逐题'])
    table(lines, ['ID', '问题', '参考答案', *MODES],
          [(r['id'], r['question'], r['reference'], *(answer_cell(r['arms'][m]) for m in MODES))
           for r in s['abstention']])
    lines.extend(['', '## 路线 2：正常触发与误杀', '', '按题去重，任一 index check 的 `triggered=true` 即触发。'
                  '正常题触发指非官方 abs 题触发（与冒烟门槛同口径），不表示触发正确；'
                  '非 abs 触发且较 v3_ab 从对到错计疑似误杀。'
                  '其余触发（含缺分或无法判定）待审；这不是对干预因果性的判定。'])
    table(lines, ['臂', 'Trace', '有检查题', '检查事件', '触发题', '正常题触发', 'abs 触发',
                  '触发后判对', '疑似误杀', '待审', '异常事件'],
          [(m, f"{r['traced']}/{r['expected']}", *(r[k] if r['traced'] else '—' for k in
            ('checked_questions', 'checks', 'triggered', 'normal_trigger', 'abstention_trigger',
             'triggered_correct', 'suspected_false_kill', 'pending_trigger', 'invalid_checks')))
           for m, r in s['route2_audit'].items()])
    for m, audit_row in s['route2_audit'].items():
        lines.extend(['', f'### {m} 审计行'])
        if not audit_row['rows']:
            lines.append('无已记录检查。')
            continue
        table(lines, ['ID', '问题', '分类', '检查（targets / triggered）', AB, '本臂'],
              [(r['id'], r['question'], r['classification'], json.dumps(r['checks'], ensure_ascii=False),
                answer_cell(r['v3_ab']), answer_cell(r['current'])) for r in audit_row['rows']])
    lines.extend(['', '## 各臂较 v3_ab 翻转'])
    for m, row in s['main'].items():
        lines.extend(['', f"### {m}：{flips(row['vs_v3_ab'])}"])
        changes = [(k, r) for k, items in s['flips_vs_v3_ab'][m].items() for r in items]
        if changes:
            table(lines, ['方向', 'ID', '题型', AB, m],
                  [(k, r['id'], f"{r['dataset']}/{r['category']}", answer_cell(r['arms'][AB]),
                    answer_cell(r['arms'][m])) for k, r in changes])
    return '\n'.join(lines) + '\n'


def publish(path, text):
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack-root', type=Path, default=ROOT / 'result' / PACK)
    args = parser.parse_args(argv)
    root = args.pack_root.resolve()
    summary = summarize(root)
    markdown = render(summary)
    payload = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    for name, text in (('phase4_report.md', markdown), ('phase4_summary.json', payload)):
        publish(root / name, text)
        print(root / name)


if __name__ == '__main__':
    main()
