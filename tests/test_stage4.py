import json
from types import SimpleNamespace

from agent.stage4 import TurnDedup, indices
from agent.stage4_index import balanced, focus_queries, hits, local_rows, scan_targets
from benchmarks.stage4_judge import JudgeCache


def test_normalized_cache_is_first_write_and_preserves_reason(tmp_path):
    cache = JudgeCache(tmp_path, "v4")
    cache.put("q", " a \n b ", {"score": 1, "reason": "first"}, "new_baseline")
    assert cache.put("q", "a b", {"score": 0, "reason": "other"}, "v3_ab") == {
        "score": 1, "reason": "first", "source": "new_baseline"}
    assert cache.get("other", "a b") is None
    assert JudgeCache(tmp_path, "other").get("q", "a b") is None


def test_incremental_dedup_does_not_drop_different_bodies_or_same_batch():
    trace = SimpleNamespace(row={"rounds": [{}], "interventions": []})
    graph = SimpleNamespace(episode_events={"D1:3-1": SimpleNamespace(origin="D1:3")})
    dedup = TurnDedup(graph, trace)
    body = "D1:3-1:[2025-12-11] new information"
    assert dedup("edges_by_tag", [body, body]) == [body, body]
    trace.row["rounds"].append({})
    distinct = "D1:3-1:another fact about the same turn"
    assert json.loads(dedup("query_event_context", json.dumps([body, distinct]))) == [
        "[already shown: D1:3]", distinct]
    assert dedup("query_conversation_time", [body]) == [body]


def test_route_scan_and_balanced_selection_are_question_only():
    turns = {f"D{i}": {f"D{i}:{j}": "Sam: I tried HAMSTERS and table tennis." for j in range(1, 7)}
             for i in range(1, 4)}
    rows = list(local_rows(SimpleNamespace(raw_text=turns)))
    assert scan_targets("What is the name of my hamster?") == ["hamster"]
    assert scan_targets("Sam: What is the name of my hamster?") == []
    assert hits(rows, "hamster") == 18
    assert hits(rows, "ham") == 0
    assert hits(rows, "table tennis") == 18
    assert len(focus_queries("What did both table tennis and hamsters have in common?")) == 2
    selected = balanced("Which hamsters did I like?", rows)
    assert len(selected) == 8 and sum(row[0] == "D1" for row in selected) <= 4
    assert indices([True, 1, 3, 1, 9], 3) == [0, 2]
