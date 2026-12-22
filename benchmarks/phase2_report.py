"""Generate a read-only-data Stage 2 comparison once all four runs are complete."""

import argparse
import json
from collections import defaultdict
from statistics import mean

from benchmarks.mini import PACK, ROOT, records


MODES = ("new_baseline", "v2a_time_anchor", "v2b_gated_rerank", "v2c_anti_overexplore")
BASE, A, B, C = MODES
B_REVISION = "pre_answer_margin_coverage_v2"


def render(root, *, augmented_summaries=None):
    cases = json.loads((root / "pack.json").read_text())["cases"]
    ids = [c["id"] for c in cases]
    expected = set(ids)
    if len(ids) != 191 or len(expected) != 191:
        raise ValueError("Expected the fixed 191-question pack")
    groups = defaultdict(list)
    for c in cases:
        groups[c["dataset"], "全部"].append(c["id"])
        groups[c["dataset"], str(c["category"])].append(c["id"])
    abstentions = [c["id"] for c in cases if c["dataset"] == "longmemeval" and c["id"].endswith("_abs")]
    if len(abstentions) != 7:
        raise ValueError("Expected seven official abstention IDs")
    scores, traces, summaries = {}, {}, {}
    for mode in MODES:
        directory = root / mode
        summaries[mode] = (augmented_summaries[mode] if augmented_summaries is not None
                           else json.loads((directory / "summary.json").read_text(encoding="utf-8")))
        if summaries[mode]["overall"]["n"] != len(ids):
            raise ValueError(f"Incomplete summary: {mode}")
        if mode == B and summaries[mode].get("revision") != B_REVISION:
            raise ValueError("Canonical B must be the corrected margin/coverage run")
        raw_scores = records(directory / "scores.jsonl")
        traces[mode] = records(directory / "traces.jsonl")
        predictions = records(directory / "predictions.jsonl")
        if any(rows.keys() != expected for rows in (raw_scores, traces[mode], predictions)):
            raise ValueError(f"Incomplete or mismatched question IDs: {mode}")
        scores[mode] = {i: r["cuehop"]["score"] for i, r in raw_scores.items()}

    baseline = scores[BASE]
    flips = {}
    lines = ["# 阶段 2 对照：mini-v1-191", "", "## 方法与执行顺序", "",
             "固定 191 题、只读图快照；沿用历史 RAG 预测和成对 Judge。A/B/C 不叠加，全量结果分别与全关 `new_baseline` 配对比较。",
             "- A：冻结首轮候选证据，给首轮证据及后续工具结果补充时间锚点。零步门槛对照 Probe 1，禁止工具。",
             "- B：冻结基线关键词；仅在封闭题通过相似度间隔及覆盖率门槛时用本地排序替代首答前重排，不改工具循环内重排。",
             "- C：从冻结首轮请求开始，合并和去重已检索证据；连续两批满足词面停滞或保守缺失条件时提前结束探索。",
             "- 原定 A 零步 → A 全量 → B → C；实际为 A 零步（初版及修订版）→ A 全量 → B 初版 → C → 修正 B。"
             "B 初版未覆盖首答前所需重排，已归档；下表只使用 C 之后执行的修正版 B。",
             "", "## 全量结果", "",
             "| 模式 | 总分 | Plus | _abs | Fixed / Regressed / Net | 计入冻结成本 Token/题 | 实测 Token/题 | 实测秒/题 | 探索步/题 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]

    def avg(mode, key):
        values = [t.get(key) for t in traces[mode].values()]
        return mean(values) if all(v is not None for v in values) else None

    def fmt(value, fmt_spec):
        return '—' if value is None else format(value, fmt_spec)

    def score(mode, group):
        return f"{sum(scores[mode][i] for i in group)}/{len(group)}" if group else "—"

    for mode in MODES:
        fixed = [i for i in ids if baseline[i] == 0 and scores[mode][i] == 1]
        regressed = [i for i in ids if baseline[i] == 1 and scores[mode][i] == 0]
        flips[mode] = fixed, regressed
        delta = f"{len(fixed)} / {len(regressed)} / {len(fixed)-len(regressed):+d}"
        measured = avg(mode, "total_tokens")
        token = measured if mode == BASE else avg(mode, "estimated_total_tokens")
        latency = avg(mode, "latency_sec")
        lines.append(f"| {mode} | {score(mode, ids)} | {score(mode, groups['locomo-plus', '全部'])} | "
                     f"{score(mode, abstentions)} | {delta} | {fmt(token, ',.0f')} | {fmt(measured, ',.0f')} | "
                     f"{fmt(latency, '.1f')} | {fmt(avg(mode, 'n_steps'), '.2f')} |")

    lines.extend(["", "**延迟口径：** A/C 只测从冻结首轮请求开始的重放延迟，不含冻结检索前缀；"
                  "B 测冻结关键词后的实时流程，含检索、重排和答题，不含关键词抽取。"
                  "基线测完整单题推理；各组均不含批量图加载、查询编码和 Judge。"
                  "没有历史前缀延迟，各批次服务时延也可能不同，不能据此推算端到端加速。",
                  "**Token 口径：** A/C 加回基线检索前缀的历史用量，B 只加回历史关键词抽取用量；"
                  "这些是计账估计，并非该次运行的实际消耗。`—` 表示缺少数据或分母为零。",
                  "", "## 分基准 / 分题型", "", "| 基准 | 题型 | " + " | ".join(MODES) + " |",
                  "|---|---|---:|---:|---:|---:|"])
    for (dataset, category), group in sorted(groups.items(), key=lambda item: (
            item[0][0], item[0][1] != "全部", item[0][1])):
        lines.append(f"| {dataset} | {category} | " + " | ".join(score(m, group) for m in MODES) + " |")

    lines.extend(["", "## 分数变化（题目 ID）", ""])
    for mode in MODES[1:]:
        fixed, regressed = flips[mode]
        lines.extend([f"- `{mode}` fixed：{'、'.join(fixed) or '无'}",
                      f"- `{mode}` regressed：{'、'.join(regressed) or '无'}"])
    lines.extend(["", "## 官方缺失题", "", "| 题目 | " + " | ".join(MODES) + " |",
                  "|---|---:|---:|---:|---:|"])
    for i in abstentions:
        lines.append(f"| {i} | " + " | ".join(str(scores[m][i]) for m in MODES) + " |")
    lines.extend(["", "## 判据与诊断结果", "", "### A：时间锚定", ""])
    pilot_dir = root / (A + "_zero_step")
    pilot = json.loads((pilot_dir / "summary.json").read_text())
    plain = records(root / "probe1_no_explore" / "scores.jsonl")
    zero = records(pilot_dir / "scores.jsonl")
    temporal = (groups["locomo", "2"], groups["longmemeval", "temporal-reasoning"])
    if zero.keys() != set(temporal[0] + temporal[1]) or plain.keys() != expected:
        raise ValueError("Incomplete or mismatched A zero-step inputs")
    improvements = []
    for label, group in zip(("LoCoMo cat 2", "LongMemEval temporal"), temporal):
        before, after = (sum(rows[i]["cuehop"]["score"] for i in group) for rows in (plain, zero))
        improvements.append(after > before)
        lines.append(f"- {label}：零步 {before}/{len(group)} → {after}/{len(group)}；"
                     f"全量 {score(BASE, group)} → {score(A, group)}。")
    passed = all(improvements)
    if pilot["gate_passed"] != passed:
        raise ValueError("A zero-step gate disagrees with saved scores")
    lines.append(f"- 零步放行判据（两个时间子集均严格提升）：{'通过' if passed else '未通过'}。")

    def comparison(mode, group):
        if not group:
            return "—（0 题）"
        delta = sum(scores[mode][i] - baseline[i] for i in group)
        return f"{score(BASE, group)} → {score(mode, group)}（{delta:+d}）"

    rerank = summaries[B]["rerank"]
    gate = summaries[B]["gate"]
    plus = groups["locomo-plus", "全部"]
    lines.extend(["", "### B：修正后的门控重排", "",
                  f"- 门槛：间隔 ≥ {gate['cosine_margin']:g}；覆盖率 ≥ {gate['nonstopword_coverage']:.2%}。",
                  f"- 准确率对照：全量 {comparison(B, ids)}；Plus {comparison(B, plus)}；"
                  f"官方缺失题 {comparison(B, abstentions)}。",
                  "- 实际重排率按至少记录一次该类 LLM 调用的题计数，不是路由命中率；调用数不重复计 API 重试。",
                  "", "| LLM 重排阶段 | Baseline：题数 / 比例 / 调用数 | B：题数 / 比例 / 调用数 |",
                  "|---|---:|---:|"])
    for key, label in (("pre_loop_any", "首答前任一项"), ("rank", "首答前细粒度排序"),
                       ("tag_sort_pre", "首答前标签排序"), ("tag_sort_tool", "工具循环标签排序"),
                       ("any", "任一阶段")):
        cells = [f"{r['cases']}/{r['n']} · {r['rate']:.1%} · {r['calls']}"
                 for r in (rerank["baseline"][key], rerank["actual"][key])]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    pre_base, pre_b = (rerank[arm]["pre_loop_any"]["rate"] for arm in ("baseline", "actual"))
    lines.extend(["", f"- 首答前 LLM 重排率变化：{100 * (pre_b - pre_base):+.1f} 个百分点。"])
    for label, counts in (("路由题数", rerank["routes"]), ("实际跳过的首答前操作数", rerank["skipped_pre_loop_operations"])):
        lines.append(f"- {label}：" + ("、".join(f"`{k}` {v}" for k, v in sorted(counts.items())) or "无") + "。")

    high = [i for i in ids if 80_000 <= (traces[BASE][i].get('total_tokens') or 0) <= 180_000
            and traces[BASE][i]['n_steps'] >= 2]
    multihop = [i for i in ids if i not in abstentions and traces[BASE][i]['n_steps'] >= 2]
    stop = summaries[C]["stop_metrics"]
    stopped = stop["stopped_outcomes"]["ids"]
    abs_stopped = stop["abstention_stopped_outcomes"]["ids"]
    lines.extend(["", "### C：抑制过度探索", "",
                  f"- 准确率对照：全量 {comparison(C, ids)}；Plus {comparison(C, plus)}；"
                  f"官方缺失题 {comparison(C, abstentions)}。",
                  f"- 提前停止：{stop['early_stop_count']}/{stop['n']}（{stop['early_stop_rate']:.1%}）；"
                  f"在实际探索题中为 {stop['early_stop_count']}/{stop['explored_cases']}"
                  f"（{fmt(stop['early_stop_rate_among_explored'], '.1%')}）；"
                  f"平均停止轮次 {fmt(stop['average_stop_round'], '.2f')}。",
                  f"- 停止原因：{'、'.join(f'`{k}` {v}' for k, v in sorted(stop['by_reason'].items())) or '无'}。",
                  f"- 停止题得分：{comparison(C, stopped)}；其中官方缺失题：{comparison(C, abs_stopped)}。",
                  f"- 基线 80k–180k Token（含边界）且至少两步的题：{len(high)} 道，{comparison(C, high)}。"
                  f"其中 C 退步 {sum(i in flips[C][1] for i in high)} 道："
                  f"{'、'.join(i for i in high if i in flips[C][1]) or '无'}。",
                  f"- 基线至少两步的非缺失题（代理指标，不等同于人工标注的多跳题）："
                  f"{comparison(C, multihop)}，其中退步 {sum(i in flips[C][1] for i in multihop)} 道。"])
    if high:
        b_avg = mean(traces[BASE][i]["total_tokens"] for i in high)
        c_values = [traces[C][i].get("estimated_total_tokens") for i in high]
        c_avg = mean(c_values) if None not in c_values else None
        saving = 1 - c_avg / b_avg if c_avg is not None else None
        stop_count = sum(i in stopped for i in high)
        lines.extend(["", f"高消耗子集平均 Token/题：{b_avg:,.0f} → {fmt(c_avg, ',.0f')}（计入冻结前缀；"
                      f"降幅 {fmt(saving, '.1%')}）。提前停止 {stop_count}/{len(high)} 道。",
                      "", "| 高消耗题 | Baseline Token | C 计账 Token | 探索步变化 | 提前停止 | 分数变化 |",
                      "|---|---:|---:|---:|---|---:|"])
        for i in sorted(high, key=lambda i: -traces[BASE][i]["total_tokens"]):
            pre, post = traces[BASE][i], traces[C][i]
            lines.append(f"| {i} | {pre['total_tokens']:,} | {fmt(post.get('estimated_total_tokens'), ',.0f')} | "
                         f"{pre['n_steps']} → {post['n_steps']} | {'是' if i in stopped else '否'} | "
                         f"{baseline[i]} → {scores[C][i]} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Write result/mini-v1-191/phase2_report.md")
    args = parser.parse_args()
    root = ROOT / "result" / PACK
    report = render(root)
    if args.write:
        (root / "phase2_report.md").write_text(report, encoding="utf-8")
    else:
        print(report, end="")
