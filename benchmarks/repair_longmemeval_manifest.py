"""Rebuild the shared graph manifest from on-disk snapshots (crash-safe helper).

The graph builder writes manifest entries after each completed pass; if a build
process is interrupted mid-pass, already-saved graph files can be missing from
the manifest.  This read-only scanner re-hashes every graph for the selected
samples and restores the manifest without touching graph files.
"""

import argparse
import json
import time
from pathlib import Path

from benchmarks.full_longmemeval import (
    AGENT_DATASET, ROOT, SPLIT_ROOT, code_fingerprint, graph_path, load_pack,
    select_cases, sha256_file, write_json,
)
from benchmarks.mini import Runner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", default=None)
    parser.add_argument("--run-name", default="")
    args = parser.parse_args(argv)
    pack = load_pack(verify_sha=False)
    cases = select_cases(pack, args)
    runner = Runner(SPLIT_ROOT / "cache", 1)
    manifest_path = SPLIT_ROOT / "graph_manifest.json"
    existing = {}
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8")).get("graphs", {})
        except Exception:
            existing = {}
    entries = dict(existing)
    missing_graphs = []
    for hid in sorted({c["history"] for c in cases}):
        sessions = pack["histories"][hid]
        path = graph_path(runner, hid, sessions)
        if not path.is_file():
            missing_graphs.append(hid)
            continue
        size = path.stat().st_size
        prev = entries.get(hid) or {}
        if prev.get("name") == path.name and prev.get("size") == size:
            continue
        entries[hid] = dict(name=path.name, size=size, sha256=sha256_file(path),
                            events=prev.get("events"), sessions=len(sessions),
                            repaired_at=time.time())
        print(f"[manifest] added/repaired {hid} ({size/1e6:.1f} MB)", flush=True)
    write_json(manifest_path, dict(
        benchmark="full-longmemeval", version=1,
        cache_root=str(runner.cache.relative_to(ROOT)),
        graphs=dict(sorted(entries.items())), updated_at=time.time(),
        code_sha256=code_fingerprint(), repaired=True,
    ))
    print(f"[manifest] {len(entries)} entries, cache_root={runner.cache}, missing={len(missing_graphs)}", flush=True)
    if missing_graphs:
        raise SystemExit(f"Graphs missing for {len(missing_graphs)} histories: {missing_graphs[:5]}")


if __name__ == "__main__":
    main()
