"""Stage 3: run complete live questions on saved graphs, then paired Judge."""

import argparse
import hashlib
import json

from benchmarks.inference_trace import InferenceTrace
from benchmarks.mini import ROOT, PACK
from benchmarks.mini_data import fingerprint
from benchmarks.phase1 import Workload, lock
from benchmarks.probe_roi import judge_dir

MODES = ("v3_a_compact", "v3_b_gate", "v3_ab", "v3_abc")
PACK_HASH = "025a032c566450d19bcab608e663fb89b670eabb0ecbb742ee1c5372c1aff09a"


class LiveWorkload(Workload):
    def __init__(self, workers):
        super().__init__(workers)
        base = json.loads((self.root / "new_baseline" / "run.json").read_text())
        graph_hash = self.graph_hash()
        if self.meta["pack_hash"] != PACK_HASH or any(base.get(k) != v for k, v in self.meta.items()):
            raise ValueError("Settings do not match new_baseline and the pinned 191-question pack")
        if base.get("graph_snapshots") != graph_hash or len(self.sources) != 141:
            raise ValueError("Saved graph snapshots are not identical to the determinism-fixed control")
        prompt_hash = hashlib.sha256((ROOT / "prompts/prompts.py").read_bytes()).hexdigest()
        if prompt_hash != "96ff02207f1c01da29532d1f988cb9fa2a324dc6b616558b20d0c5c4929a1152":
            raise ValueError("Answer Prompt module differs from the original")

    def graph_hash(self):
        return fingerprint({hid: [str(path.relative_to(ROOT)), path.stat().st_size, path.stat().st_mtime_ns]
                            for hid, (_, _, path) in self.sources.items()})

    def answer(self, case, mode, *, alpha):
        from agent.stage3 import Stage3Policy

        graph = self.graphs[case["history"]]
        trace = InferenceTrace(case, mode)
        policy = Stage3Policy(mode, case["query"], graph, self.runner.encode, trace)
        answer, supports = self.runner.cuehop(case, graph, self.vectors[case["id"]], trace=trace, stage3=policy)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("No valid answer string")
        row = trace.finalize(answer, supports or [])
        if row["total_tokens"] is None or not row["rounds"]:
            raise ValueError("Incomplete live trace or missing API token usage")
        return row


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "run", "sequence", "report"))
    cli.add_argument("--exp_mode", choices=MODES)
    cli.add_argument("--workers", type=int, default=48)
    cli.add_argument("--judge-workers", type=int, default=32)
    args = cli.parse_args(argv)
    if args.action == "run" and not args.exp_mode:
        cli.error("run requires --exp_mode")
    if args.action != "run" and args.exp_mode:
        cli.error("--exp_mode is only used by run")
    if args.action == "report":
        from benchmarks.phase3_report import report

        report(ROOT / "result" / PACK)
        return
    if (args.workers, args.judge_workers) != (48, 32):
        cli.error("Stage 3 pins inference/Judge concurrency to 48/32")
    work = LiveWorkload(args.workers)
    print(f"Stage 3: {len(work.cases)} fixed questions, {len(work.sources)} read-only snapshots", flush=True)
    if args.action == "preflight":
        return
    with lock(work.root / ".phase3.lock"):
        graph_hash = work.graph_hash()
        for mode in (args.exp_mode,) if args.exp_mode else MODES:
            work.predict((mode,), args.workers, .5, run_context={
                "execution": "live_full_question", "comparison_baseline": "new_baseline",
                "inference_workers": args.workers, "judge_workers": args.judge_workers, "concurrent_modes": 1,
                "answer_prompt_sha256": hashlib.sha256((ROOT / "prompts/prompts.py").read_bytes()).hexdigest(),
                "judge_sha256": hashlib.sha256((ROOT / "eval/judge.py").read_bytes()).hexdigest(),
            }, extra_code=("agent/stage3.py", "agent/time_anchor.py", "agent/tools.py", "common/utils.py",
                          "common/config.py", "llm/rag_utils.py", "eval/judge.py", "benchmarks/phase3.py",
                          "benchmarks/phase1.py", "benchmarks/probe_roi.py"))
            judge_dir(work, list(work.cases.values()), work.root / mode, args.judge_workers)
            if work.graph_hash() != graph_hash:
                raise ValueError("Read-only graph inventory changed during the run")
        if args.action == "sequence":
            from benchmarks.phase3_report import report

            report(work.root)


if __name__ == "__main__":
    main()
