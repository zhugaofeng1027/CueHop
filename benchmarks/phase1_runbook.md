# 阶段 1：mini-v1-191 推理期赛马

从仓库根目录运行。这里只读取已存盘的 141 份历史图及其索引；任何图缺失或与题包不匹配都会中止，不会重建。原 `baseline/`、原版答题 Prompt、模型配置及 `score_pair` 判分口径保持不变。

```bash
.venv/bin/python -m benchmarks.mini phase1 preflight
.venv/bin/python -m benchmarks.mini phase1 verify --workers 10
.tools/bin/tmux -L cuehop-phase1 new-session -d -s mini-v1-191 -n race \
  'cd /root/ComateProjects/CueHop && bash -o pipefail -c "bash benchmarks/run_phase1.sh 48 32 2>&1 | tee -a result/mini-v1-191/phase1-race.log"'
.tools/bin/tmux -L cuehop-phase1 attach -t mini-v1-191
```

`verify` 用同一批真实响应对比关闭和开启追踪时的行为（包括完整模型请求和证据 ID），并另报与历史预测的逐字匹配数。`race` 把四种互斥 `exp_mode` 和一个全关对照交错提交，共用推理并发上限和一份本地编码器。脚本的两个参数分别设置推理和 Judge 并发；两阶段独立限流。如需单跑一种，例如：

```bash
.venv/bin/python -m benchmarks.mini phase1 run --exp_mode exp1_completeness --workers 32
.venv/bin/python -m benchmarks.mini phase1 judge --exp_mode exp1_completeness --judge-workers 24
```

API 失败时用相同参数重跑，已成功落盘的题按 ID 跳过。正式判分复用历史 RAG 预测及原版成对 Judge。每个实验目录包含 `predictions.jsonl`、`traces.jsonl`、`scores.jsonl`、`summary.json` 和 `diff_vs_baseline.tsv`，主报告用历史 151/191 作准确率对照；`exp0_baseline_cost/` 是同批次全关对照，不覆盖历史基线，因为模型服务实时输出可能波动。各实验的 `vs_live_baseline/` 是补充对照。全部完成后生成 `race_summary.tsv` 和 `race_overview.tsv`。

后续 A/B 用的冻结资产：`frozen_first_answer.jsonl` 保存每题第 1 轮答题请求（系统提示 + 冻结的前置候选证据，191 行），由 `python -m benchmarks.stage1_ledger` 从同批基线轨迹生成；该命令同时输出按桶拆分的 Token 分账与「首轮直接答」子集统计，全部离线、零 API 调用。图检索候选顺序已修复为确定性（`PYTHONHASHSEED` 无关），测试见 `tests/test_determinism.py`。
