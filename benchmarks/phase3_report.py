"""Publish Phase 3 comparisons from saved artifacts and static prompt signatures only."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from prompts.prompts import Prompts


MODES = BASE, A, B, AB, ABC = (
    'new_baseline', 'v3_a_compact', 'v3_b_gate', 'v3_ab', 'v3_abc',
)
GATED = (B, AB, ABC)
RUN_CONTRACT = dict(execution='live_full_question', comparison_baseline=BASE,
                    readonly_graphs=True, inference_workers=48, judge_workers=32, concurrent_modes=1)
FINE_RERANK_PROMPTS = (Prompts.ANSWER_SORT_PROMPT, Prompts.ANSWER_SORT_PROMPT2)
FINAL_INSTRUCTION = 'This is the final round. You must select the answer mode and output the final answer only.'
METRICS = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'n_llm_calls',
           'latency_sec', 'n_steps', 'first_prompt_tokens')


def require(condition, where, message):
    if not condition:
        raise ValueError(f'{where}: {message}')


def count(value):
    return type(value) is int and value >= 0


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def records(path, ids):
    rows = {}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                i = row['id']
                require(i in ids and i not in rows, path, f'unexpected or duplicate ID {i}')
                rows[i] = row
    require(rows.keys() == ids, path, f'missing IDs: {sorted(ids - rows.keys())}')
    return rows


def system_prompt(call):
    messages = call.get('input') or []
    return messages[0].get('content') if messages and messages[0].get('role') == 'system' else None


def validate_keyword_call(call, first_answer_index, case, where):
    question = case['question']
    if case['dataset'] == 'locomo-plus':
        anchor = case.get('question_date', '').split(' ')[0].replace('/', '-')
        question = f'Current date: {anchor}. {question}'
    expected = Prompts.extract_question_key_prompt(json.dumps(question, ensure_ascii=False))
    messages = call.get('input') or []
    require(first_answer_index > 0 and system_prompt(call) == Prompts.QUESTION_KEY_SYSTEM_PROMPT and
            len(messages) == 2 and messages[1] == {'role': 'user', 'content': expected},
            where, 'first inference call is not live keyword extraction for this case')


def validate_stop_history(stop, calls, rounds, where):
    require(len(rounds) >= 2, where, 'late stop is missing a final answer round')
    trigger, final = rounds[-2:]
    require(trigger['round'] == stop['round'] and final['round'] == stop['round'] + 1 and
            final['llm_call_index'] == len(calls) - 1 and trigger.get('tool_calls') and
            trigger.get('tool_results') and not final.get('tool_calls'),
            where, 'late stop is not followed by exactly one final answer round')
    trigger_call = calls[trigger['llm_call_index']]
    final_call = calls[final['llm_call_index']]
    prior, messages = trigger_call.get('input') or [], final_call.get('input') or []
    reply = trigger_call.get('response') or []
    require(prior and reply and system_prompt(final_call) == Prompts.ANSWER_SYSTEM_PROMPT_FINAL and
            messages[1:-1] == prior[1:] + reply[:1] + trigger['tool_results'] and
            messages[-1].get('role') == 'user' and messages[-1].get('content', '').strip() == FINAL_INSTRUCTION,
            where, 'late-stop final request does not retain the full history and triggering tool batch')


def load_run(root, mode, cases, pack_hashes, baseline_settings=None):
    directory = root / mode
    ids = set(cases)
    settings = read_json(directory / 'run.json')
    if 'cases' in settings:
        require(len(settings['cases']) == len(ids) and set(settings['cases']) == ids,
                directory, 'run.json cases differ from pack')
    require(settings.get('pack', 'mini-v1-191') == 'mini-v1-191', directory, 'wrong pack')
    if 'pack_hash' in settings:
        require(settings['pack_hash'] in pack_hashes, directory, 'wrong pack hash')
    require(settings.get('readonly_graphs', True) is True, directory, 'graphs not read-only')
    expected_mode = 'baseline' if mode == BASE else mode
    require(settings.get('exp_mode', expected_mode) == expected_mode, directory, 'wrong exp_mode')
    if mode != BASE:
        for key, expected in RUN_CONTRACT.items():
            actual = settings.get(key)
            require(type(actual) is type(expected) and actual == expected, directory,
                    f'{key} must be {expected!r}, got {actual!r}')
        graph_hash = (baseline_settings or {}).get('graph_snapshots')
        require(isinstance(graph_hash, str) and bool(graph_hash) and settings.get('graph_snapshots') == graph_hash,
                directory, 'graph_snapshots missing or differs from new_baseline')
    if baseline_settings is not None:
        for key in ('chat', 'rewrite', 'judge', 'embedding', 'top_k', 'fresh_locomo'):
            if key in settings and key in baseline_settings:
                require(settings[key] == baseline_settings[key], directory, f'{key} differs from baseline')

    prediction, score, trace = (records(directory / f'{name}.jsonl', ids)
                                for name in ('predictions', 'scores', 'traces'))
    rows = {}
    for i, case in cases.items():
        t = trace[i]
        where = f'{directory} / {i}'
        pred, grade = prediction[i]['prediction'], score[i]['cuehop']['score']
        require(isinstance(pred, str) and pred == t['prediction'], where, 'prediction mismatch')
        require(type(grade) is int and grade in (0, 1), where, 'non-binary score')
        for key in ('dataset', 'category', 'question'):
            require(t.get(key, case[key]) == case[key], where, f'{key} mismatch')
        if 'exp_mode' in t and 'exp_mode' in settings:
            require(t['exp_mode'] == settings['exp_mode'], where, 'exp_mode differs from run.json')

        calls, rounds = t['calls'], t['rounds']
        require(bool(rounds) and bool(calls), where, 'missing answer rounds or calls')
        indices = [r['llm_call_index'] for r in rounds]
        require(all(count(j) and j < len(calls) for j in indices) and indices == sorted(set(indices)),
                where, 'invalid answer call indices')
        if mode != BASE:
            validate_keyword_call(calls[0], indices[0], case, where)
        pre_answer = [system_prompt(c) for c in calls[:indices[0]]] if mode == BASE else []
        usage = {}
        for key in ('prompt_tokens', 'completion_tokens'):
            values = [(call.get('usage') or {}).get(key) for call in calls]
            require(all(map(count, values)), where, f'missing or invalid measured {key}')
            usage[key] = sum(values)
        totals = dict(**usage, total_tokens=sum(usage.values()), n_llm_calls=len(calls))
        for key, value in totals.items():
            require(count(t.get(key)) and t[key] == value, where, f'{key} disagrees with calls')
        latency, steps = t['latency_sec'], t['n_steps']
        require(finite(latency) and latency >= 0 and count(steps), where, 'invalid latency or steps')
        attempts = [call.get('wrapper_attempts') for call in calls]
        require(all(v is None or count(v) for v in attempts), where, 'invalid wrapper_attempts')

        events = t['interventions']
        gates = [e for e in events if e.get('kind') == 'v3_gate']
        stops = [e for e in events if e.get('kind') == 'v3_late_stop']
        require(bool(gates) == (mode in GATED), where, 'missing or unexpected gate decisions')
        require(len(stops) <= int(mode == ABC), where, 'unexpected late-stop events')
        for g in gates:
            require(g['route'] in ('local', 'original') and all(isinstance(g[k], str) for k in ('path', 'reason')),
                    where, 'invalid gate route, path or reason')
            require(all(count(g[k]) for k in ('skipped_fine', 'skipped_tag')) and
                    (g['route'] == 'local' or not (g['skipped_fine'] or g['skipped_tag'])),
                    where, 'invalid skipped-call counts')
            require(g['top1_minus_top5_margin'] is None or finite(g['top1_minus_top5_margin']),
                    where, 'invalid gate margin')
            coverage = g['non_stopword_coverage']
            require(coverage is None or (finite(coverage) and 0 <= coverage <= 1), where, 'invalid gate coverage')
        if stops:
            s = stops[0]
            require(s['reason'] == 'two_batches_without_new_turns' and
                    all(count(s[k]) for k in ('round', 'step', 'seen_turns')) and
                    isinstance(s['stagnant_rounds'], list) and len(s['stagnant_rounds']) == 2 and
                    all(map(count, s['stagnant_rounds'])), where, 'invalid late-stop event')
            validate_stop_history(s, calls, rounds, where)
        rows[i] = dict(**totals, latency_sec=latency, n_steps=steps, score=grade, prediction=pred,
                       first_prompt_tokens=calls[indices[0]]['usage']['prompt_tokens'],
                       gates=gates, stop=stops[0] if stops else None,
                       pre_answer_fine=sum(p in FINE_RERANK_PROMPTS for p in pre_answer),
                       pre_answer_tag=pre_answer.count(Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT),
                       wrapper_attempts=sum(attempts) if None not in attempts else None)
    return rows, settings


def aggregate(rows, ids):
    n = len(ids)
    totals = {key: sum(rows[i][key] for i in ids) for key in METRICS}
    attempts = [rows[i]['wrapper_attempts'] for i in ids]
    totals['wrapper_attempts'] = None if None in attempts else sum(attempts)
    correct = sum(rows[i]['score'] for i in ids)
    return dict(n=n, correct=correct, accuracy=correct / n if n else None, totals=totals,
                per_case={k: v / n if n and v is not None else None for k, v in totals.items()})


def compare(runs, before, after, ids):
    old, new = runs[before], runs[after]
    fixed = [i for i in ids if old[i]['score'] < new[i]['score']]
    regressed = [i for i in ids if old[i]['score'] > new[i]['score']]
    lhs, rhs = aggregate(old, ids), aggregate(new, ids)
    deltas = {k: rhs['totals'][k]-lhs['totals'][k] for k in METRICS}
    return dict(before_mode=before, after_mode=after, before=lhs, after=rhs,
                fixed=len(fixed), regressed=len(regressed), net=len(fixed)-len(regressed),
                fixed_ids=fixed, regressed_ids=regressed, delta_totals=deltas,
                total_token_change_rate=deltas['total_tokens']/lhs['totals']['total_tokens']
                if lhs['totals']['total_tokens'] else None)


def gate_stats(rows, baseline, ids):
    events = [e for i in ids for e in rows[i]['gates']]
    local = sum(any(e['route'] == 'local' for e in rows[i]['gates']) for i in ids)
    routes = dict(local=local, original=len(ids) - local)
    result = dict(n=len(ids), routes=routes, decision_count=len(events),
                  decisions_by_route=dict(Counter(e['route'] for e in events)),
                  route_rates={k: v/len(ids) if ids else None for k, v in routes.items()},
                  by_path=dict(Counter(e['path'] for e in events)),
                  by_reason=dict(Counter(e['reason'] for e in events)))
    result.update({k: sum(e[k] for e in events) for k in ('skipped_fine', 'skipped_tag')})
    result['skipped_total'] = result['skipped_fine'] + result['skipped_tag']
    reference = {k: sum(baseline[i][f'pre_answer_{k}'] for i in ids) for k in ('fine', 'tag')}
    reference['total'] = sum(reference.values())
    result['baseline_observed_pre_answer_rerank_calls'] = reference
    result['skipped_sites_per_baseline_observed_rerank_call'] = {
        k: result[f'skipped_{k}']/v if v else None for k, v in reference.items()}
    return result


def paired_cases(runs, cases, ids, modes):
    return [dict(id=i, dataset=cases[i]['dataset'], category=cases[i]['category'],
                 **{m: {k: runs[m][i][k] for k in ('score', 'prediction', 'total_tokens', 'n_steps', 'n_llm_calls')}
                    for m in modes}) for i in ids]


def summarize(cases, runs, settings):
    ids = list(cases)
    splits = defaultdict(list)
    categories = defaultdict(list)
    for i, c in cases.items():
        splits[c['dataset']].append(i)
        categories[c['dataset'], '全部'].append(i)
        categories[c['dataset'], str(c['category'])].append(i)
    abs_ids = [i for i in splits['longmemeval'] if i.endswith('_abs')]
    require(len(abs_ids) == 7, 'pack.json', 'expected seven official abstention IDs')
    tail = sorted((i for i in ids if runs[BASE][i]['total_tokens'] >= 80_000),
                  key=lambda i: -runs[BASE][i]['total_tokens'])
    proxy = [i for i in ids if i not in abs_ids and runs[BASE][i]['n_steps'] >= 2]
    triggered = [i for i in ids if runs[ABC][i]['stop']]

    def comparisons(group):
        return {**{m: compare(runs, BASE, m, group) for m in MODES[1:]},
                'abc_vs_ab': compare(runs, AB, ABC, group)}

    flips = {}
    for before, after in ((BASE, AB), (BASE, ABC), (AB, ABC)):
        comp = compare(runs, before, after, ids)
        flips[f'{after}_vs_{before}'] = {
            label: [dict(row, same_exact_prediction=row[before]['prediction'] == row[after]['prediction'])
                    for row in paired_cases(runs, cases, comp[f'{label}_ids'], (before, after))]
            for label in ('fixed', 'regressed')}

    first = {name: dict(n=len(group), baseline_total=sum(runs[BASE][i]['first_prompt_tokens'] for i in group),
                        a_total=sum(runs[A][i]['first_prompt_tokens'] for i in group))
             for name, group in [('全量', ids), *sorted(splits.items())]}
    for row in first.values():
        row['delta_total'] = row['a_total'] - row['baseline_total']
        row['delta_per_case'] = row['delta_total'] / row['n']

    return dict(schema_version=1, pack='mini-v1-191', n=len(ids), modes=list(MODES),
                settings={m: {k: v for k, v in settings[m].items() if k != 'cases'} for m in MODES},
                overall={m: aggregate(runs[m], ids) for m in MODES}, comparisons=comparisons(ids),
                categories=[dict(dataset=d, category=c, scores={m: aggregate(runs[m], categories[d, c]) for m in MODES})
                            for d, c in sorted(categories, key=lambda k: (k[0], k[1] != '全部', k[1]))],
                flips=flips, first_round_prompt_tokens=first,
                gate={m: dict(overall=gate_stats(runs[m], runs[BASE], ids),
                              by_dataset={d: gate_stats(runs[m], runs[BASE], group)
                                          for d, group in sorted(splits.items())},
                              events=[dict(e, id=i, decision_index=j) for i in ids
                                      for j, e in enumerate(runs[m][i]['gates'])]) for m in GATED},
                abc_late_stop=dict(n=len(triggered), rate=len(triggered)/len(ids),
                                   explored_cases=sum(runs[ABC][i]['n_steps'] > 0 or bool(runs[ABC][i]['stop']) for i in ids),
                                   comparisons=comparisons(triggered),
                                   cases=[dict(row, event=runs[ABC][row['id']]['stop']) for row in
                                          paired_cases(runs, cases, triggered, (BASE, AB, ABC))]),
                baseline_tail=dict(threshold_tokens=80_000, ids=tail, comparisons=comparisons(tail),
                                   cases=paired_cases(runs, cases, tail, (BASE, AB, ABC))),
                abstention=dict(ids=abs_ids, comparisons=comparisons(abs_ids),
                                cases=paired_cases(runs, cases, abs_ids, MODES)),
                multihop_proxy=dict(definition='baseline n_steps >= 2, excluding official _abs', ids=proxy,
                                    comparisons=comparisons(proxy),
                                    abc_triggered_ids=[i for i in triggered if i in proxy]),
                measurement=dict(tokens='sum of recorded API prompt_tokens + completion_tokens',
                                 calls='recorded logical inference calls, not wrapper retries',
                                 latency='trace latency_sec; service and execution scopes not controlled by report'))


def table(lines, headers, rows):
    def cell(value):
        return str(value).replace('|', r'\|').replace('\r\n', '\n').replace('\r', '\n').replace('\n', '<br>')

    lines.extend(['', '| ' + ' | '.join(headers) + ' |', '| ' + ' | '.join(['---'] * len(headers)) + ' |'])
    lines.extend('| ' + ' | '.join(map(cell, row)) + ' |' for row in rows)


def render(summary):
    s = summary
    lines = ['# 阶段 3 对照：mini-v1-191', '',
             '固定 191 题；只读取存量 pack、预测、Judge 标签与推理 trace，不调用 API、不建图。'
             '`new_baseline` 仅作历史配对对照；不拼接历史调用、不加回估计成本。',
             '', 'A＝紧凑时间锚点（首轮证据和工具回包）；B＝首答前重排门控；AB＝两者组合；ABC＝AB 加后期停止。'
             '主比较以历史基线为参照，ABC 同时与 AB 配对。', '', '## 全量主表',
             '', 'Token 为推理 trace 中 API 实测输入＋输出；调用数为逻辑推理调用，不重复计 wrapper 重试，'
             '也不含未进入推理 trace 的 Judge、向量编码等调用。']

    def score(row):
        return f"{row['correct']}/{row['n']}" if row['n'] else '—（0 题）'

    def changes(c):
        return f"{c['fixed']} / {c['regressed']} / {c['net']:+d}"

    def token_change(c):
        before, after = (c[k]['totals']['total_tokens'] for k in ('before', 'after'))
        rate = c['total_token_change_rate']
        pct = '' if rate is None else f'；{rate:+.1%}'
        return f'{before:,} → {after:,}（{after-before:+,}{pct}）'

    plus = next(c['scores'] for c in s['categories'] if (c['dataset'], c['category']) == ('locomo-plus', '全部'))
    main = []
    for m in MODES:
        row = s['overall'][m]
        totals, avg = row['totals'], row['per_case']
        c = s['comparisons'].get(m)
        abs_c = s['abstention']['comparisons'][A if m == BASE else m]
        attempts = totals['wrapper_attempts']
        main.append((m, score(row), score(plus[m]), score(abs_c['before' if m == BASE else 'after']),
                     changes(c) if c else '—', f"{totals['prompt_tokens']:,} / {totals['completion_tokens']:,}",
                     f"{totals['total_tokens']:,} / {avg['total_tokens']:,.0f}",
                     f"{totals['n_llm_calls']:,} / {avg['n_llm_calls']:.2f}",
                     '—' if attempts is None else f'{attempts:,}', f"{avg['latency_sec']:.2f}", f"{avg['n_steps']:.2f}"))
    table(lines, ['模式', '总分', 'Plus', '_abs', 'Fixed / Regressed / Net（vs 基线）',
                  '实测输入 / 输出 Token 总计', '实测 Token 总计 / 题均', '推理调用总计 / 题均',
                  '记录的 wrapper 尝试总计', '实测秒/题', '探索步/题'], main)
    ab = s['comparisons']['abc_vs_ab']
    lines.extend(['', f"ABC vs AB：Fixed / Regressed / Net = {changes(ab)}；实测 Token 总差 "
                  f"{token_change(ab)}，推理调用总差 {ab['delta_totals']['n_llm_calls']:+,}。",
                  '', '**延迟可比性：** 各臂是实时整题推理计时，不是 Stage 2 的冻结前缀重放；'
                  '`latency_sec` 不含批量图加载、预计算查询向量或 Judge。四个实验臂虽记录了相同的并发设置，'
                  '但独立批次（包括历史基线）的实际并发、服务负载和重试条件可能不同，'
                  '不能把题均秒数差当作端到端加速。',
                  '', '## 分基准 / 分题型（沿用 Stage 2 分组）'])
    table(lines, ['基准', '题型', *MODES],
          [(r['dataset'], r['category'], *(score(r['scores'][m]) for m in MODES)) for r in s['categories']])

    lines.extend(['', '## A 首轮提示输入差', '',
                  '按 `rounds[0].llm_call_index` 读取对应调用的 API `prompt_tokens`。'
                  '这是两臂首轮输入的实测净差，不是字符估算，也不代表缓存折扣后的费用。'])
    table(lines, ['分组', '题数', '基线输入 Token', 'A 输入 Token', 'A−基线总差', '题均差'],
          [(name, r['n'], f"{r['baseline_total']:,}", f"{r['a_total']:,}", f"{r['delta_total']:+,}",
            f"{r['delta_per_case']:+,.1f}") for name, r in s['first_round_prompt_tokens'].items()])

    lines.extend(['', '## B / AB / ABC 门控', '',
                  '路由按题计：任一决策走本地即为 Local；全走原路径才为 Original。'
                  '跳过数累加所有决策记录的细粒度 / 标签调用位置。', '',
                  '参考比＝实验臂实际跳过位置数 ÷ 历史基线同分组实测首答前 LLM 重排调用数。'
                  '分母只计细粒度排序和标签排序，不计关键词抽取、工具轮重排或重试。'
                  '这是两批记录的总量比，既不是同题反事实节省率，也不是总推理调用差。'])
    gate_rows = []
    for m, gate in s['gate'].items():
        for name, r in [('全量', gate['overall']), *gate['by_dataset'].items()]:
            reference = r['baseline_observed_pre_answer_rerank_calls']['total']
            ratio = r['skipped_sites_per_baseline_observed_rerank_call']['total']
            gate_rows.append((m, name, *(f"{r['routes'][k]}/{r['n']}（{r['route_rates'][k]:.1%}）"
                                         for k in ('local', 'original')),
                              r['skipped_fine'], r['skipped_tag'], r['skipped_total'], reference,
                              '—' if ratio is None else f'{ratio:.1%}'))
    table(lines, ['模式', '分组', 'Local', 'Original', '跳过细粒度', '跳过标签', '跳过合计',
                  '历史基线实测首答前重排调用', '参考比'], gate_rows)
    table(lines, ['模式', '决策数', '路径计数', '原因计数'],
          [(m, r['overall']['decision_count'], json.dumps(r['overall']['by_path'], ensure_ascii=False),
            json.dumps(r['overall']['by_reason'], ensure_ascii=False)) for m, r in s['gate'].items()])

    stop = s['abc_late_stop']
    stopped_vs_ab = stop['comparisons']['abc_vs_ab']
    lines.extend(['', '## ABC 后期早停', '',
                  f"触发 {stop['n']}/{s['n']}（{stop['rate']:.1%}）；在已探索题中为 "
                  f"{stop['n']}/{stop['explored_cases']}。触发子集 AB→ABC 得分 "
                  f"{score(stopped_vs_ab['before'])} → {score(stopped_vs_ab['after'])}；"
                  f"Fixed / Regressed / Net：{changes(stopped_vs_ab)}。"
                  '已核对触发后的末轮请求保留此前消息及触发轮工具回包。'
                  '下表是观察到的触发，不是反事实节省。'])
    table(lines, ['ID', '_abs', '轮/步', '已见 turn 数', '停滞轮', '原因', '分数 基线→AB→ABC', '实测 Token AB→ABC'],
          [(r['id'], '是' if r['id'].endswith('_abs') else '否', f"{e['round']}/{e['step']}", e['seen_turns'],
            ', '.join(map(str, e['stagnant_rounds'])), e['reason'],
            ' → '.join(str(r[m]['score']) for m in (BASE, AB, ABC)),
            f"{r[AB]['total_tokens']:,} → {r[ABC]['total_tokens']:,}")
           for r in stop['cases'] for e in (r['event'],)] or [('无', *(['—'] * 7))])

    for key, title in [('baseline_tail', '基线实测 ≥80,000 Token 尾部'), ('abstention', '官方 `_abs`'),
                       ('multihop_proxy', '多跳风险代理')]:
        group = s[key]
        lines.extend(['', f'## {title}（{len(group["ids"])} 题）'])
        if key == 'multihop_proxy':
            lines.extend(['', '沿用 Stage 2：历史基线探索至少两步，排除官方 `_abs`。这不是人工标注的多跳题；'
                          '退步及其与触发重叠均为观察，不能归因于门控、早停或任一单项改动。'])
        table(lines, ['比较', '得分变化', 'Fixed / Regressed / Net', '实测 Token 总计变化', '退步 ID'],
              [(f"{c['before_mode']} → {c['after_mode']}", f"{score(c['before'])} → {score(c['after'])}",
                changes(c), token_change(c), '、'.join(c['regressed_ids']) or '无')
               for c in group['comparisons'].values()])
        if key == 'baseline_tail':
            triggered_ids = {t['id'] for t in stop['cases']}
            table(lines, ['ID', '实测 Token 基线→AB→ABC', '探索步 基线→AB→ABC', '分数 基线→AB→ABC', 'ABC 早停'],
                  [(r['id'], *(' → '.join(f"{r[m][field]:,}" for m in (BASE, AB, ABC))
                               for field in ('total_tokens', 'n_steps', 'score')),
                    '是' if r['id'] in triggered_ids else '否') for r in group['cases']]
                  or [('无', '—', '—', '—', '—')])
        elif key == 'abstention':
            table(lines, ['ID', *MODES], [(r['id'], *(r[m]['score'] for m in MODES)) for r in group['cases']])
        else:
            lines.extend(['', '代理子集内 ABC 实际触发 ID：' + ('、'.join(group['abc_triggered_ids']) or '无') + '。'])
            triggered = set(group['abc_triggered_ids'])
            for key in (ABC, 'abc_vs_ab'):
                c = group['comparisons'][key]
                overlap = [i for i in c['regressed_ids'] if i in triggered]
                lines.append(f"- 相对 `{c['before_mode']}` 的 ABC 退步中，"
                             f"{len(overlap)}/{c['regressed']} 道触发早停：{'、'.join(overlap) or '无'}。")

    lines.extend(['', '## AB / ABC 修复与退步实录', '',
                  '按保存的 Judge 标签统计，不重判；预测完全相同时仍保留原始分数变化。'])
    for before, after in ((BASE, AB), (BASE, ABC), (AB, ABC)):
        lines.extend(['', f'### {after} vs {before}'])
        flips = s['flips'][f'{after}_vs_{before}']
        table(lines, ['变化', 'ID', '分数', '对照预测', '实验预测', '预测逐字相同'],
              [(label, r['id'], f"{r[before]['score']} → {r[after]['score']}", r[before]['prediction'],
                r[after]['prediction'], '是' if r['same_exact_prediction'] else '否')
               for label in ('fixed', 'regressed') for r in flips[label]] or [('无', '—', '—', '—', '—', '—')])
    return '\n'.join(lines) + '\n'


def report(root: Path) -> Path:
    """Validate a completed result directory, write both reports, print and return the Markdown path."""
    root = root.resolve()
    pack_data = (root / 'pack.json').read_bytes()
    pack = json.loads(pack_data)
    cases = {row['id']: row for row in pack['cases']}
    require(pack.get('pack') == 'mini-v1-191' and len(pack['cases']) == len(cases) == 191,
            root / 'pack.json', 'expected 191 unique mini-v1-191 IDs')
    require({c['dataset'] for c in cases.values()} == {'locomo', 'longmemeval', 'locomo-plus'},
            root / 'pack.json', 'unexpected datasets')
    # Historical run.json uses mini_data.fingerprint(pack); some runners use a file digest.
    pack_hash = hashlib.sha256(json.dumps([pack], ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
    pack_file_sha256 = hashlib.sha256(pack_data).hexdigest()
    runs, settings = {}, {}
    for mode in MODES:
        runs[mode], settings[mode] = load_run(root, mode, cases, (pack_hash, pack_file_sha256), settings.get(BASE))
    summary = summarize(cases, runs, settings)
    summary['pack_hash'] = pack_hash
    summary['pack_file_sha256'] = pack_file_sha256
    markdown = render(summary)
    data = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path = root / 'phase3_report.md'
    (root / 'phase3_summary.json').write_text(data, encoding='utf-8')
    path.write_text(markdown, encoding='utf-8')
    print(path)
    return path
