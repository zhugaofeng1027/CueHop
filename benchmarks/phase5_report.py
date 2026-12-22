"""Stage 5 summaries and Markdown from recorded inference and Judge data only."""

import json
import math
import re
from collections import Counter, defaultdict

from benchmarks.phase3_report import table
from benchmarks.stage1_ledger import classify


BUCKETS = ('question_key', 'rank', 'tag_sort_pre', 'answer_round_1',
           'answer_round_later', 'tag_sort_tool')
TOKEN_FIELDS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
FALLBACKS = ('v5_mechanical_fallback', 'v4_mechanical_fallback')


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _sum(values):
    values = list(values)
    return None if None in values else sum(values)


def _mean(values):
    values = list(values)
    total = _sum(values)
    return total / len(values) if values and total is not None else None


def _share(part, total):
    return part / total if part is not None and total else None


def _decode(text):
    if not isinstance(text, str):
        return text
    text = text.strip()
    # Legacy chat_text accepted fenced JSON and prose before a final JSON object.
    text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I).strip()
    try:
        return json.loads(text)
    except ValueError:
        final = re.search(r'(?:assistantfinal|\bfinal)\s*(?=[{\[])', text, re.I)
        if final:
            text = text[final.end():]
        start = re.search(r'[{\[]', text)
        if start:
            try:
                return json.JSONDecoder().raw_decode(text, start.start())[0]
            except ValueError:
                pass
    return None


def _keyword_stats(trace, calls, labels, events):
    annotation = trace.get('v5_keywords')
    if isinstance(annotation, dict) and _number(annotation.get('count')) is not None:
        return annotation['count'], annotation.get('question_time')

    # The returned fallback/retry is the effective result, not the failed compact call.
    failed = {e.get('call') for kind in FALLBACKS for e in events[kind]}
    for i in reversed(range(len(calls))):
        if labels[i] != 'question_key' or i in failed:
            continue
        responses = calls[i].get('response') or []
        decoded = _decode(responses[0].get('content')) if responses else None
        keys = decoded.get('keywords') if isinstance(decoded, dict) else decoded
        stamp = decoded.get('question_time') if isinstance(decoded, dict) else None
        if isinstance(keys, list):
            # Stage 4 validates the first 12 slots and sanitizes dates.
            if (isinstance(decoded, dict) and calls[i].get('mechanical_kind') == 'question_key'
                    and (trace.get('exp_mode') or '').startswith('v4_')):
                keys = [p for p in keys[:12] if isinstance(p, list) and p and
                        all(isinstance(x, str) and x.strip() for x in p)]
                if not re.fullmatch(r'(?:\d{4}-)?\d{2}-\d{2},\s*(?:\d{4}-)?\d{2}-\d{2}', str(stamp)):
                    stamp = ''
            return len(keys), stamp
    return None, None


def _first_evidence(rounds, calls):
    first = next((r for r in rounds if not r.get('answer_revision')), None)
    if first is None:
        return None
    evidence = first.get('evidence_texts')
    i = first.get('llm_call_index')
    if evidence is None and type(i) is int and 0 <= i < len(calls):
        messages = calls[i].get('input') or []
        evidence = _decode(next((m.get('content') for m in messages if m.get('role') == 'user'), None))
    if not isinstance(evidence, dict):
        return None
    values = evidence.get('key_sentences')
    return len(values) if isinstance(values, list) else int(values is not None)


def _group_tokens(entries, observed):
    usage = {key: _sum(_number((c.get('usage') or {}).get(key)) for c in entries) if observed else None
             for key in TOKEN_FIELDS[:2]}
    return dict(n_llm_calls=len(entries), **usage, total_tokens=_sum(usage.values()))


def _count(value):
    return len(value) if isinstance(value, (list, tuple)) else _number(value)


def summarize(traces, scores, ids, *, cat1, regressions):
    """Aggregate selected IDs only; missing measurements are not treated as zero."""
    ids = list(dict.fromkeys(ids))
    cat1, regressions = set(cat1), set(regressions)
    selected_cat1 = [i for i in ids if i in cat1]
    selected_regressions = [i for i in ids if i in regressions]
    grades = {}
    for qid in ids:
        grade = ((scores.get(qid) or {}).get('cuehop') or {}).get('score')
        if type(grade) is int and grade in (0, 1):
            grades[qid] = grade

    steps, tokens, latencies = [], [], []
    keyword_counts, key_sentences, question_time_nonempty = [], [], 0
    fallback_counts, fallback_reasons = Counter(), Counter()
    truncation_fallbacks = 0
    early_stop_steps, zero_hit_ids = {}, []
    exemptions = defaultdict(lambda: dict(matched=0, applied=0))
    bge_events = []
    grouped = defaultdict(list)
    call_rows = 0

    for qid in ids:
        trace = traces.get(qid)
        if trace is None:
            continue
        calls, rounds = trace.get('calls') or [], trace.get('rounds') or []
        events = defaultdict(list)
        for e in trace.get('interventions') or []:
            events[e.get('kind')].append(e)

        steps.append(_number(trace.get('n_steps')))
        latency = _number(trace.get('latency_sec'))
        latencies.append(latency if latency is not None else _number(trace.get('latency_s')))
        token_total = _number(trace.get('total_tokens'))
        if token_total is None:
            token_total = _sum(_number(trace.get(k)) for k in TOKEN_FIELDS[:2])
        if token_total is None and calls:
            token_total = _group_tokens(calls, True)['total_tokens']
        tokens.append(token_total)

        indices = [r for r in rounds if type(r.get('llm_call_index')) is int]
        safe_calls = [c if c.get('input') is not None else {**c, 'input': []} for c in calls]
        labels = {i: name for name, bucket in classify(dict(calls=safe_calls, rounds=indices)).items() for i in bucket}
        for r in indices:
            if r.get('answer_revision'):
                labels[r['llm_call_index']] = 'answer_round_later'
        for i, call in enumerate(calls):
            labels[i] = call.get('mechanical_kind') or labels[i]
            grouped[labels[i] if labels[i] in BUCKETS else 'unbucketed'].append(call)
        call_rows += isinstance(trace.get('calls'), list)

        count, stamp = _keyword_stats(trace, calls, labels, events)
        if count is not None:
            keyword_counts.append(count)
            question_time_nonempty += bool(stamp.strip() if isinstance(stamp, str) else stamp)
        first = _first_evidence(rounds, calls)
        if first is not None:
            key_sentences.append(first)

        for kind in FALLBACKS:
            fallback_counts[kind] += len(events[kind])
            for e in events[kind]:
                reason = e.get('reason') or 'unknown'
                fallback_reasons[reason] += 1
                truncation_fallbacks += kind == 'v5_mechanical_fallback' and reason == 'length'
        bge_events.extend(events['v5_bge_event'])
        if events['v5_zero_new_stop']:
            early_stop_steps[qid] = events['v5_zero_new_stop'][0].get('step')
        checks = events['v5_zero_hit_guard'] or events['v4_index_check']
        if any(e.get('triggered') is True for e in checks):
            zero_hit_ids.append(qid)
        dataset = exemptions[trace.get('dataset') or 'unknown']
        dataset['matched'] += len(events['v5_b_exemption'])
        dataset['applied'] += sum(e.get('applied') is True for e in events['v5_b_exemption'])

    wait, compute = (_sum(_number(e.get(k)) for e in bge_events) for k in ('wait_sec', 'compute_sec'))
    bge_time, trace_time = _sum((wait, compute)), _sum(latencies)
    return dict(
        questions=len(ids), traced=len(steps), scored=len(grades),
        correct=sum(grades.values()),
        cat1_correct=sum(grades.get(i, 0) for i in selected_cat1), cat1_n=len(selected_cat1),
        cat1_scored=sum(i in grades for i in selected_cat1),
        regressions_fixed=sum(grades.get(i, 0) for i in selected_regressions), regressions_n=len(selected_regressions),
        regressions_scored=sum(i in grades for i in selected_regressions),
        steps_per_question=_mean(steps), tokens_per_question=_mean(tokens), latency_per_question=_mean(latencies),
        keyword_questions=len(keyword_counts), avg_keyword_count=_mean(keyword_counts),
        question_time_nonempty=question_time_nonempty,
        first_round_questions=len(key_sentences), first_round_key_sentences_mean=_mean(key_sentences),
        truncation_fallbacks=truncation_fallbacks, mechanical_fallbacks=sum(fallback_counts.values()),
        fallback_counts=dict(fallback_counts), fallbacks_by_reason=dict(fallback_reasons),
        bge=dict(events=len(bge_events), wait_sec=wait, compute_sec=compute,
                 candidates=_sum(_count(e.get('candidates')) for e in bge_events),
                 selected=_sum(_count(e.get('selected')) for e in bge_events),
                 wait_share=_share(wait, bge_time), compute_share=_share(compute, bge_time),
                 wait_latency_share=_share(wait, trace_time), compute_latency_share=_share(compute, trace_time)),
        early_stop_ids=list(early_stop_steps), early_stop_steps=early_stop_steps,
        gate_exemptions_by_dataset=dict(sorted(exemptions.items())), zero_hit_ids=zero_hit_ids,
        token_buckets={b: _group_tokens(grouped[b], call_rows > 0) for b in BUCKETS},
        token_bucket_questions=call_rows, unbucketed_tokens=_group_tokens(grouped['unbucketed'], call_rows > 0),
    )


def _fmt(value):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return '是' if value else '否'
    if isinstance(value, float):
        return f'{value:,.2f}'
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return str(value)


def _ratio(correct, n):
    return _fmt(correct) if n is None else f'{_fmt(correct) if n else "—"}/{n}'


def _subset_score(stats, correct, subset):
    expected = stats.get(f'{subset}_n')
    scored = stats.get(f'{subset}_scored', expected)
    partial = f'（已评 {scored}/{expected}）' if expected is not None and scored != expected else ''
    return _ratio(stats.get(correct), scored) + partial


def _ids(values):
    return '、'.join(map(str, values)) or '无'


def _has_run(stats):
    return bool(stats) and not (stats.get('traced') == 0 and stats.get('scored') == 0)


def render(summary):
    """Render the runner's selected arms, gates and audit rows without rerunning anything."""
    selection = summary.get('selection') or {}
    winner = summary.get('winner')
    status, reason = summary.get('status'), summary.get('reason')
    lines = ['# 阶段 5 实验报告', '', f'状态：{_fmt(status)}；胜出臂：{winner or "未选出"}。']
    if reason:
        lines.append(f'说明：{reason}')
    if summary.get('graph_origin') == 'rebuilt':
        lines.extend(['', '本轮为重建底图实验：140 份新图 + 原 conv-30。所有对照与候选共用同一冻结清单。',
                      '旧图评分只用于固定冒烟样本；「历史退步修复」列指这 9 道旧退步题在本轮的答对数。'])
    lines.extend(['', '## 验收门槛', '', '按 runner 输出展示，不重算门槛。'])
    gates = summary.get('gates') or {}
    if gates:
        table(lines, ['门槛', '结果'], [(k, _fmt(v)) for k, v in gates.items()])
    else:
        lines.append('未评估。')

    lines.extend(['', '## 样本选择', ''])
    if selection:
        table(lines, ['选集', '题数 / 值'], [(k, _fmt(_count(selection[k])) if isinstance(selection[k], (list, tuple))
                                            else _fmt(selection[k]))
                                           for k in ('smoke1', 'abs', 'cat1', 'regressions', 'extra_steps') if k in selection])
    else:
        lines.append('未提供。')

    diagnostics = []

    def runs(title, arms):
        lines.extend(['', f'## {title}'])
        rows = []
        for mode, stats in arms.items():
            if not _has_run(stats):
                rows.append((mode, '未运行', *(['—'] * 8)))
                continue
            diagnostics.append((f'{title} / {mode}', stats))
            expected = stats.get('questions')
            coverage = ' / '.join(_ratio(stats.get(k), expected) for k in ('traced', 'scored'))
            rows.append((mode, coverage, _ratio(stats.get('correct'), stats.get('scored', expected)),
                         _subset_score(stats, 'cat1_correct', 'cat1'),
                         _subset_score(stats, 'regressions_fixed', 'regressions'),
                         *(_fmt(stats.get(k)) for k in ('steps_per_question', 'tokens_per_question',
                                                       'latency_per_question', 'truncation_fallbacks', 'mechanical_fallbacks'))))
        if rows:
            table(lines, ['臂', 'Trace / 评分覆盖', '正确', 'Cat1 正确', '历史退步修复', '步/题', 'Token/题',
                          '秒/题', '截断回退', '全部机械回退'], rows)
        else:
            lines.extend(['', '未运行。'])

    runs('冒烟 1（Smoke 1）', summary.get('smoke1') or {})
    smoke2 = summary.get('smoke2') or {}
    runs('冒烟 2（Smoke 2）', {'abs': smoke2['stats']} if smoke2.get('stats') else {})
    if items := smoke2.get('items'):
        fields = ('id', 'triggered', 'prediction', 'reference', 'score', 'reason', 'steps', 'tokens')
        table(lines, ['ID', '触发', '预测', '参考答案', '得分', '判分理由', '步数', 'Token'],
              [tuple(_fmt(item.get(k)) for k in fields) for item in items])

    full = summary.get('full') or {}
    runs('全量', full)
    if full and not _has_run(full.get('v5a_base')):
        lines.extend(['', '胜出臂全量：未运行；上表保留已有对照结果。'])
    lines.extend(['', '## 全量分组'])
    splits = summary.get('splits') or {}
    if splits:
        table(lines, ['臂', '分组', '正确/题数'], [(mode, label, _ratio(row.get('correct'), row.get('n')))
                                                  for mode, groups in splits.items() for label, row in (groups or {}).items()])
    else:
        lines.extend(['', '未提供。'])

    lines.extend(['', '## 全量翻转', ''])
    flips = summary.get('flips') or {}
    if flips and (flips.get('fixed') or flips.get('regressed') or _has_run(full.get('v5a_base'))):
        for key, label in (('fixed', '修复'), ('regressed', '退步')):
            values = flips.get(key) or []
            lines.append(f'- {label}（{len(values)}）：{_ids(values)}')
    else:
        lines.append('未提供。')

    lines.extend(['', '## Trace 诊断', '',
                  '题均成本以已记录的 trace 为分母；缺实测值时显示「—」。秒数不含 Judge，不代表批次墙钟。'
                  '首轮仅计 `key_sentences`；历史回退无已知原因时不计为截断。'])
    if not diagnostics:
        lines.extend(['', '无已运行臂。'])
        return '\n'.join(lines) + '\n'

    table(lines, ['臂', '关键词均值 / 样本', '非空 question_time', '首轮 key_sentences 均值 / 样本',
                  '回退分类', '回退原因', '早停 ID（步）', '零命中触发 ID'],
          [(name, _ratio(stats.get('avg_keyword_count'), stats.get('keyword_questions')),
            _ratio(stats.get('question_time_nonempty'), stats.get('keyword_questions')),
            _ratio(stats.get('first_round_key_sentences_mean'), stats.get('first_round_questions')),
            _fmt(stats.get('fallback_counts')), _fmt(stats.get('fallbacks_by_reason')),
            _ids(f'{i}（{_fmt((stats.get("early_stop_steps") or {}).get(i))}）' for i in stats.get('early_stop_ids', [])),
            _ids(stats.get('zero_hit_ids') or [])) for name, stats in diagnostics])

    lines.extend(['', '### BGE 与门控豁免', '',
                  'BGE 占比以累计等待＋计算为分母；延迟占比以累计 trace 延迟为分母。'
                  '豁免按题计：匹配指命中语言规则，应用指原 B 门控本会返回本地路径、但被豁免覆盖。'])

    def pct(value):
        return f'{value:.1%}' if value is not None else '—'

    table(lines, ['臂', 'BGE 事件', '候选 / 选中', '累计等待 / 计算（秒）', '等待 / 计算占比', '占 trace 延迟'],
          [(name, _fmt(bge.get('events')), *(' / '.join(fmt(bge.get(k)) for k in (a, b)) for fmt, a, b in
            ((_fmt, 'candidates', 'selected'), (_fmt, 'wait_sec', 'compute_sec'), (pct, 'wait_share', 'compute_share'),
             (pct, 'wait_latency_share', 'compute_latency_share')))) for name, stats in diagnostics
           for bge in (stats.get('bge') or {},)])
    table(lines, ['臂', '数据集', '匹配', '应用'],
          [(name, dataset, _fmt(counts.get('matched')), _fmt(counts.get('applied')))
           for name, stats in diagnostics for dataset, counts in (stats.get('gate_exemptions_by_dataset') or {}).items()])

    lines.extend(['', '### 六桶 Token 账', '', '按实测输入／输出 Token 汇总；紧凑调用标记优先，无法归类的调用单列。'])
    ledger = []
    for name, stats in diagnostics:
        buckets = stats.get('token_buckets') or {}
        residual = stats.get('unbucketed_tokens') or {}
        if residual.get('n_llm_calls'):
            buckets = {**buckets, '账外': residual}
        for key, row in buckets.items():
            ledger.append((name, _ratio(stats.get('token_bucket_questions'), stats.get('traced')), key,
                           *(_fmt(row.get(k)) for k in ('n_llm_calls', *TOKEN_FIELDS))))
    if ledger:
        table(lines, ['臂', '调用账覆盖', '桶', '调用数', '输入 Token', '输出 Token', '总 Token'], ledger)
    else:
        lines.extend(['', '无调用账。'])
    return '\n'.join(lines) + '\n'
