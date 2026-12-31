"""Repair stubborn missing LongMemEval session caches for the shared graph build.

Tries, in order:
1. the standard no-thinking streaming builder (RecordingRunner.preprocess);
2. the original thinking-mode Agent.rewrite / extract_keys path with usage capture;
3. a deterministic passthrough rewrite built directly from the rendered dialogue
   (last-resort, only for sessions that fail both model paths; logged explicitly).
"""

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path
from time import perf_counter

from benchmarks.full_longmemeval import (
    SPLIT_ROOT, RecordingRunner, history_key_maps, load_pack, session_cache_path,
    write_json, append,
)
from benchmarks.mini import Runner, render
from benchmarks.mini_data import fingerprint


class UsageRecorder:
    def __init__(self):
        self.events = []

    def start(self, req):
        ev = {"usage": None, "wrapper_attempts": 0, "errors": []}
        self.events.append(ev)
        return ev

    def finish(self, ev, resp):
        usage = getattr(resp, "usage", None)
        if usage is not None:
            ev["usage"] = {k: getattr(usage, k, None)
                           for k in ("prompt_tokens", "completion_tokens", "total_tokens")}

    def round(self, *a, **k):
        return {}

    def totals(self):
        parts = [e["usage"] for e in self.events if e.get("usage")]
        complete = bool(parts) and all(isinstance(u.get(k), int) for u in parts
                                       for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
        return dict(prompt_tokens=sum(u.get("prompt_tokens") or 0 for u in parts),
                    completion_tokens=sum(u.get("completion_tokens") or 0 for u in parts),
                    total_tokens=sum(u.get("total_tokens") or 0 for u in parts),
                    n_calls=len(parts), usage_complete=complete)


def sanitize_rewrite(obj):
    cleaned = dict(obj)
    topics = cleaned.get("topics")
    cleaned["topics"] = ({k: v for k, v in topics.items() if isinstance(v, str)}
                         if isinstance(topics, dict) else {})
    ps = cleaned.get("personal_sentences")
    cleaned["personal_sentences"] = ([item for item in ps
                                      if isinstance(item, dict)
                                      and isinstance(item.get("id"), str)
                                      and isinstance(item.get("text"), str)]
                                     if isinstance(ps, list) else [])
    for sentence in cleaned.get("sentence", []):
        if not isinstance(sentence.get("topic"), list):
            sentence["topic"] = []
    return cleaned


def thinking_build(runner, text, path, dataset, key):
    from memory.system import MemorySystem
    from prompts.schema import check_key_json, check_rewrite_json

    trace = UsageRecorder()
    agent = runner.agent(MemorySystem(), dataset, trace=trace)
    started = perf_counter()
    rewrite = agent.rewrite(text)
    rewrite = sanitize_rewrite(rewrite)
    okay, reason = check_rewrite_json(rewrite, text)
    if not okay or not rewrite.get("sentence"):
        raise ValueError(f"thinking rewrite invalid: {reason}")
    sentence = [{k: row[k] for k in ("id", "text")} for row in rewrite["sentence"]]
    keywords = agent.extract_keys(sentence)
    if not isinstance(keywords, dict):
        raise ValueError("thinking keywords not dict")
    okay, reason = check_key_json(keywords, sentence)
    if not okay:
        raise ValueError(f"thinking keywords invalid: {reason}")
    write_json(path, [rewrite, keywords])
    totals = trace.totals()
    return dict(rewrite=rewrite, keys=keywords, wall=perf_counter() - started,
                prompt_tokens=totals["prompt_tokens"], completion_tokens=totals["completion_tokens"],
                total_tokens=totals["total_tokens"], n_calls=totals["n_calls"],
                usage_complete=totals["usage_complete"], builder="fallback_thinking")


def passthrough_build(text, path):
    lines = text.splitlines()
    date = "2020-01-01"
    if lines and lines[0].startswith("time:"):
        raw_date = lines[0].split(":", 1)[1].strip()
        match = re.match(r"(\d{4})/(\d{2})/(\d{2})", raw_date)
        if match:
            date = "-".join(match.groups())
    sentence = []
    for line in lines[1:]:
        match = re.match(r"dia_id:(D\d+:\d+)\s+([^:]+):(.*)", line, re.S)
        if not match:
            continue
        origin, speaker, body = match.group(1), match.group(2).strip(), match.group(3)
        if not body.strip():
            continue
        sentence.append({"id": f"{origin}-1", "text": body.strip(), "tag": "Dialogue",
                         "origin": origin, "topic": ["t1"], "time": date})
    if not sentence:
        raise ValueError("passthrough rewrite found no turns")
    rewrite = {"conversation_time": date, "sentence": sentence,
               "topics": {"t1": "Session dialogue"}, "personal_sentences": []}
    keys = {"sentence": [{"sentence_id": s["id"], "keyword": [s["origin"].split(":")[0]]}
                         for s in sentence]}
    write_json(path, [rewrite, keys])
    return rewrite, keys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", required=True, help="Comma-separated history ids")
    parser.add_argument("--skip", default="", help="Comma-separated history ids to skip")
    args = parser.parse_args(argv)
    wanted = [h.strip() for h in args.histories.split(",") if h.strip()]
    skip = {h.strip() for h in args.skip.split(",") if h.strip()}
    pack = load_pack(verify_sha=False)
    by_key, by_h = history_key_maps(pack)
    runner = RecordingRunner(SPLIT_ROOT / "cache", 1,
                             usage_path=SPLIT_ROOT / "graph_build_usage.jsonl",
                             tag="full-v1", history_by_key=by_key,
                             disk_monitor_path=SPLIT_ROOT / "disk_monitor.jsonl")
    for hid in wanted:
        if hid in skip:
            print(f"[repair] skip {hid}", flush=True)
            continue
        keys = by_h[hid]
        missing = [k for k in keys if not session_cache_path(runner, k).exists()]
        print(f"[repair] {hid}: {len(missing)} missing sessions", flush=True)
        for key in missing:
            # locate session
            session = None
            for s in pack["histories"][hid]:
                if fingerprint(render(s)) == key:
                    session = s
                    break
            if session is None:
                print(f"[repair] {hid} {key[:12]}: session not found in pack", flush=True)
                continue
            text = render(session)
            path = session_cache_path(runner, key)
            started = perf_counter()
            result_meta = None
            try:
                rewrite, keys_out = runner.preprocess(session, "LM")
                print(f"[repair] {hid} {key[:12]}: stream OK ({perf_counter() - started:.1f}s)", flush=True)
                continue
            except Exception as exc:
                print(f"[repair] {hid} {key[:12]}: stream failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            try:
                res = thinking_build(runner, text, path, "LM", key)
                result_meta = res
                print(f"[repair] {hid} {key[:12]}: thinking OK ({res['wall']:.1f}s, "
                      f"{res['total_tokens']} tokens)", flush=True)
            except Exception as exc:
                print(f"[repair] {hid} {key[:12]}: thinking failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                try:
                    passthrough_build(text, path)
                    print(f"[repair] {hid} {key[:12]}: passthrough fallback used", flush=True)
                    result_meta = dict(rewrite=json.loads(path.read_text())[0], keys=None,
                                       wall=perf_counter() - started,
                                       prompt_tokens=None, completion_tokens=None,
                                       total_tokens=None, n_calls=0, usage_complete=False,
                                       builder="fallback_passthrough")
                except Exception as exc2:
                    print(f"[repair] {hid} {key[:12]}: passthrough failed: {type(exc2).__name__}: {exc2}", flush=True)
                    traceback.print_exc()
                    raise SystemExit(f"could not repair {hid} {key[:12]}")
            # record usage row if not already present
            row = dict(key=key, history=hid, dataset="LM", tag="full-v1",
                       prompt_tokens=result_meta["prompt_tokens"],
                       completion_tokens=result_meta["completion_tokens"],
                       total_tokens=result_meta["total_tokens"],
                       n_calls=result_meta["n_calls"], calls_recorded=result_meta["n_calls"],
                       usage_complete=result_meta["usage_complete"],
                       wall_sec=result_meta["wall"], session_chars=len(text),
                       ts=time.time(), builder=result_meta["builder"], sanitized=False)
            if key not in runner._existing:
                append(runner.usage_path, row)
                runner._existing.add(key)
    print("[repair] done", flush=True)


if __name__ == "__main__":
    main()
