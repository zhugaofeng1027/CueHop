"""Read saved Stage 2 artifacts; no model, embedding or network clients."""
import argparse
import itertools
import json
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / 'result' / 'mini-v1-191'
BASE, A, C = 'new_baseline', 'v2a_time_anchor', 'v2c_anti_overexplore'
SPLITS = ('locomo', 'longmemeval', 'locomo-plus')
EXAMPLES = ('conv-30:005', 'plus:208', 'plus:295', 'plus:299', 'plus:337')
PREFIX = re.compile(r'\[graph metadata: \{[^\n]*?\}\]')


def records(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    assert len(rows) == len({r['id'] for r in rows}) == 191, path
    return {r['id']: r for r in rows}


def first(t):
    return t['calls'][t['rounds'][0]['llm_call_index']]


def pre_calls(t):
    from prompts.prompts import Prompts
    rank_prompts = (Prompts.ANSWER_SORT_PROMPT, Prompts.ANSWER_SORT_PROMPT2, Prompts.EVENT_KEYWORDS_SYSTEM_PROMPT)
    return sum(bool(c['input']) and c['input'][0]['content'] in rank_prompts
               for c in t['calls'][:t['rounds'][0]['llm_call_index']])


def render(root):
    traces = {m: records(root / m / 'traces.jsonl') for m in (BASE, A, C)}
    scores = {m: records(root / m / 'scores.jsonl') for m in (BASE, A, C, 'probe2_local_rank')}
    feature = records(root / 'v2_gate_features' / 'features.jsonl')
    ids = list(traces[BASE])
    assert all(set(rows) == set(ids) for rows in (*traces.values(), *scores.values(), feature))
    b, a, c = (traces[m] for m in (BASE, A, C))
    bs, aa, cs = (scores[m] for m in (BASE, A, C))
    out = ['# 阶段 2 · 三项纯离线补数', '', '只读存量 trace、Judge 标签与 BGE 特征；无推理、Judge、向量编码或建图。', '',
           '## ① A：Token 账与独有修复', '',
           'Token 均为每题平均；A 加回同题冻结检索成本。首答输入差取 API 返回的 `prompt_tokens`，不是缓存折扣后的费用；首答输出、首答后成本分别列出，后者含后续答题及工具重排。', '',
           '| 基准 / 题型 | n | 步数：基线→A（Δ） | Token：基线→A（Δ） | 首答输入 Δ | 首答输出 Δ | 首答后 Δ |',
           '|---|---:|---:|---:|---:|---:|---:|']

    def fmt_delta(x, y, digits=0):
        return f'{x:,.{digits}f} → {y:,.{digits}f}（{y-x:+,.{digits}f}）'

    def costs(group):
        old, new = (mean(t[i][key] for i in group) for t, key in ((b, 'total_tokens'), (a, 'estimated_total_tokens')))
        steps = [mean(t[i]['n_steps'] for i in group) for t in (b, a)]
        p, q = [mean(first(a[i])['usage'][k] - first(b[i])['usage'][k] for i in group)
                for k in ('prompt_tokens', 'completion_tokens')]
        assert all(sum(x['total_tokens'] for x in a[i]['phase_cost']['reused_new_baseline_prefix'].values()) ==
                   sum(sum(x['usage'].values()) for x in b[i]['calls'][:b[i]['rounds'][0]['llm_call_index']]) for i in group)
        return f'{fmt_delta(*steps, 2)} | {fmt_delta(old, new)} | {p:+,.0f} | {q:+,.0f} | {new-old-p-q:+,.0f}'

    groups = [('全量', ids)]
    for ds in SPLITS:
        split = [i for i in ids if b[i]['dataset'] == ds]
        groups.append((ds, split))
        groups.extend((f'{ds} / {cat}', [i for i in split if str(b[i]['category']) == cat])
                      for cat in sorted({str(b[i]['category']) for i in split}))
    out.extend(f'| {name} | {len(g)} | {costs(g)} |' for name, g in groups)
    out += ['', '时间题确实省钱：LoCoMo cat 2 每题少 0.50 步、1,912 Token；LME temporal 少 0.71 步、2,514 Token。',
            '全量首答输入多 565 Token/题，首答后少 456，首答输出多 17，合计约多 127。最大正向子集开销是 LME multi-session（+11,695/题）和 single-session-user（+9,732/题），主因是后续轮次，不是前缀。Plus 多 950/题，其中首答输入 +706、首答后 +249；Plus value 涨幅最高（+2,131/题），过半来自后续。新增输入是可测的首答前缀净成本，但之后重复携带前缀、调用路径和模型输出无法用现有日志严格拆成因果份额。']
    lengths = [len(m.group()) for t in a.values() for m in PREFIX.finditer(first(t)['input'][1]['content'])]
    out += ['', f'首答 191 份请求共 {len(lengths):,} 个锚定前缀；单条中位数 {median(lengths):.0f} 字符，最大 {max(lengths)} 字符（字符不是 Token）。', '',
            '| ID | evidence_hit 基线→A | Judge 指出的修复 |', '|---|---|---|']
    out += ['', '下列仅展示前缀实际格式；样例行不一定是促成修复的关键证据。冻结首答候选没有新增 turn；三个未命中→命中的 Plus 题换成了返回正确支持的路径，另两题的二值命中原本为真，改的是回答如何使用事实。无法仅凭单次样本将涨分归因于日期或说话人字段。']
    for i in EXAMPLES:
        x, y = bs[i]['cuehop'], aa[i]['cuehop']
        assert (x['score'], y['score']) == (0, 1)
        hit = lambda s: {True: '命中', False: '未命中', None: '无标注'}[s['evidence_hit']]
        reason = y['reason'].replace('|', r'\|')
        out.append(f'| `{i}` | {hit(x)} → {hit(y)} | {reason} |')
    for i in EXAMPLES:
        rows = json.loads(first(a[i])['input'][1]['content'])
        samples = [v for k in ('key_sentences', 'similar_sentence') for v in rows.get(k, [])
                   if PREFIX.search(v) and '"speaker"' in v]
        if samples:
            chosen = next((v for v in samples if any(re.match(rf'^(?:Time:.*? )?{re.escape(s)}(?:-\d+)?:', v)
                                                       for s in a[i]['support'])), samples[0])
            out += ['', f'`{i}` 首答实录示例（正文可截断）：`{chosen[:240]}`']
    return out, traces, scores, feature


def gate_table(out, traces, scores, features):
    b = traces[BASE]
    ids = list(b)
    gold = lambda mode, i: scores[mode][i]['cuehop']['score']
    probe = 'probe2_local_rank'
    regress = {i for i in ids if gold(BASE, i) > gold(probe, i)}
    assert len(regress) == 17
    buckets = {ds: {i for i in ids if b[i]['dataset'] == ds} for ds in SPLITS}
    calls = {i: pre_calls(b[i]) for i in ids}
    assert sum(calls.values()) == 322
    out += ['', '## ② B：离线门槛权衡', '',
            '用 **new_baseline 冻结关键词**对应的 BGE 特征路由；缺失特征不切走。切走题借用整条 probe2 的历史判分，所以漏损是同包风险代理，不是新门控的因果分数；原 probe2 的关键词和后续工具也可能不同。分母是 322 次实际首答前 LLM 重排；仅计拟切走题中原有调用，不把原本无重排的题算作节省。命名实体为存量词面代理，非 NER；短问句要求单问号、无换行且 ≤12 英文词；Plus 默认保留的策略保证代理零放过。', '',
            '| 路由规则 | 全量切走 | LoCoMo | LME | Plus | 可跳过重排 | 漏损 /17（Plus） |', '|---|---:|---:|---:|---:|---:|---:|']

    def at(f, key, n):
        return f.get(key) is not None and f[key] >= n

    def display(n, d):
        return f'{n}/{d} ({n/d:.1%})'

    results = []
    for protect in (False, True):
        for m, v in itertools.product((.01, .02, .03, .05), (.33, .50, .67)):
            results.append((f'间隔≥{m:.2f} + 覆盖≥{v:.2f}' + ('；保护 Plus' if protect else ''),
                            lambda f, r, m=m, v=v: at(f, 'top1_minus_top5_cosine', m) and at(f, 'topk_nonstopword_coverage', v), protect))
        for x in (.60, .65, .70, .75):
            results.append((f'Top-1≥{x:.2f}' + ('；保护 Plus' if protect else ''), lambda f, r, x=x: at(f, 'top1_cosine', x), protect))
        results.extend((label + ('；保护 Plus' if protect else ''), fn, protect) for label, fn in (
            ('短单问句', lambda f, r: r['question'].count('?') == 1 and '\n' not in r['question'] and len(re.findall(r"[A-Za-z]+", r['question'])) <= 12),
            ('有命名实体代理', lambda f, r: f.get('query_entity_count', 0) > 0)))
    candidates = []
    for label, rule, protect in results:
        selected = {i for i in ids if (not protect or i not in buckets['locomo-plus']) and rule(features[i]['baseline_features'], features[i])}
        misses = selected & regress
        plus = len(misses & buckets['locomo-plus'])
        saving = sum(calls[i] for i in selected)
        candidates.append((label, len(selected), len(misses), plus, saving))
        cells = [display(len(selected), 191)] + [display(len(selected & buckets[k]), len(buckets[k])) for k in SPLITS]
        out.append(f'| {label} | ' + ' | '.join(cells) + f' | {display(saving, 322)} | {len(misses)}（{plus}） |')
    out += ['', '**建议留给独立验收的档位：margin ≥0.03、coverage ≥0.50，Plus 全保留。** 切走 109/191（57.1%），拟省 131/322（40.7%）次；漏 `ba358f49_abs`、`ba61f0b9` 两道，前者在历史两臂答案文本相同却被判成不同分，仍照原标签计入。',
            '对照：不保留 Plus 的同阈值仅多切 1 道 Plus，历史零漏损并不等于 Plus 已验证安全；margin 放到 0.02 可多切到 116/191（60.7%，略超标称 60%）但再漏 `conv-30:079`；收紧到 0.05 只切 96/191（50.3%），没有少漏。所有档位均为同包回看，不是外部验证。']


def stops(out, traces, scores):
    b, c = traces[BASE], traces[C]
    ids = sorted(i for i, t in c.items() if any(e.get('early_stop') for e in t['interventions']))
    assert len(ids) == 11
    out += ['', '## ③ C：早停题与证据板回看', '', '| ID | `_abs` | 早停轮 | 判分基线→C | 计账 Token 基线→C（Δ） |', '|---|---|---:|---:|---:|']
    for i in ids:
        event, = [e for e in c[i]['interventions'] if e.get('early_stop')]
        x, y = b[i]['total_tokens'], c[i]['estimated_total_tokens']
        g = lambda m: scores[m][i]['cuehop']['score']
        out.append(f'| `{i}` | {"是" if i.endswith("_abs") else "否"} | {event["round"]} | {g(BASE)}→{g(C)} | {x:,} → {y:,}（{y-x:+,}） |')
    out += ['', '### 四道没有早停的退步题', '',
            '按 trace 的原始 `tool_results` 查是否召回，再按最后一轮 `calls[].input` 查模型实际看见了什么。四题均未早停；证据板移除了较老的 assistant / tool 消息（包括已记录的中间推理），只留最新一组和板内文本；**不等于四题都是丢草稿或打乱时间排序所致**。', '',
            '| ID | 基线→C | 对照结论 |', '|---|---|---|',
            '| `67e0d0f2` | 20 → 12 | **未召回另一半。** 基线第 1 轮查 topic 得到 `D1:5` 的“previous 8 edX courses”，与 `D3:9` 的 12 门 Coursera 相加；C 首轮、后续工具和最后证据板都没有 `D1:5`，只保留了 12 门这一半，不是去重删除了 8 门。 |',
            '| `9d25d4e0` | 3 → 2 | **未召回第三件。** 基线第 5 轮查 `D4:t1` 得到 `D4:1`（“I got my engagement ring a month ago”），第 6 轮补查日期；C 只查到同会话的 `D4:3/4/5` 等库存上下文，没查回 `D4:1`，最后只数了 `D1:1` 和 `D3:1`。 |',
            '| `f9e8c073` | Five sessions → 无信息 | **两条计数都保留，末轮输出格式失败。** `D2:5` 的三次和较晚 `D4:7` 的五次在最终板上保持相对顺序；C 末轮识别了两者，却输出 DSML 工具调用文本而非答案 JSON，触发“无信息”回退。基线有末轮专用提示和单独查时回包，不能把差异单归因于证据板。 |',
            '| `gpt4_ab202e7f` | 5 → 4 | **第五项原文仍在，归类不同。** C 最后的 `D5:1` 仍写明获赠 espresso machine 并把旧 coffee maker 捐给 Goodwill；基线查 `Coffee Maker` 标签时用 `user` 作键，C 用 `coffee maker` 作键查空，但最终仍明确考虑了这次升级，只把另外四个明确的更换或修理计入。 |']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    lines, traces, scores, features = render(ROOT)
    gate_table(lines, traces, scores, features)
    stops(lines, traces, scores)
    text = '\n'.join(lines) + '\n'
    if args.write:
        (ROOT / 'phase2_supplement.md').write_text(text, encoding='utf-8')
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
